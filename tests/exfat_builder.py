# -*- coding: utf-8 -*-
"""Minimal, spec-conformant exFAT image builder for tests and verification.

This is *test infrastructure*, not part of the pyfatfs package.  It
produces exFAT images that can be read by :mod:`pyfatfs.ExFat` and are
accepted by ``fsck.exfat``/``mkfs.exfat`` layout conventions.

It supports:

* configurable sector/cluster size and cluster count;
* Unicode (UTF-16LE) names spanning multiple 0xC1 name entries;
* contiguous (``NoFatChain`` flag 0x02) and FAT-chained (including
  order-scrambled / fragmented) regular files;
* nested directories;
* root system entries (volume label, allocation bitmap, up-case table);
* correct directory-entry-set and boot-sector checksums;
* streaming construction of very large files from a pattern callback
  (used by the RSS verification scenario).
"""

import math
import os
import struct

from pyfatfs.ExFat import dentry_set_checksum

DENTRY_SIZE = 32

ENTRY_BITMAP = 0x81
ENTRY_UPCASE = 0x82
ENTRY_VOLUME_LABEL = 0x83
ENTRY_FILE = 0x85
ENTRY_STREAM = 0xC0
ENTRY_NAME = 0xC1

ATTR_READ_ONLY = 0x0001
ATTR_HIDDEN = 0x0002
ATTR_SYSTEM = 0x0004
ATTR_VOLUME_ID = 0x0008
ATTR_DIRECTORY = 0x0010
ATTR_ARCHIVE = 0x0020

EOC = 0xFFFFFFFF
FIRST_CLUSTER = 2

CHECKSUM_SECTOR = 11
BACKUP_BOOT_SECTOR = 12
BACKUP_CHECKSUM_SECTOR = 23
FAT_OFFSET_SECTORS = 24


def exfat_checksum32(data: bytes, checksum: int = 0) -> int:
    """32-bit rotating checksum used for boot sectors and the up-case table."""
    for b in data:
        checksum = ((((checksum & 1) << 31) | (checksum >> 1)) + b) & \
            0xFFFFFFFF
    return checksum


def exfat_name_hash(name: str) -> int:
    """Compute the StreamExtension NameHash.

    The builder's up-case table decompresses to an identity mapping, so
    each UTF-16 code unit is hashed in little-endian byte order with
    the spec's 15-bit rotation.
    """
    checksum = 0
    for unit in utf16_units(name):
        lo = unit & 0xFF
        hi = (unit >> 8) & 0xFF
        checksum = (((checksum << 15) | (checksum >> 1)) + lo) & 0xFFFF
        checksum = (((checksum << 15) | (checksum >> 1)) + hi) & 0xFFFF
    return checksum


def dos_date_time(year=2026, month=12, day=10, hour=12, minute=0, second=0):
    date = ((year - 1980) << 9) | (month << 5) | day
    time = (hour << 11) | (minute << 5) | (second // 2)
    return date, time


def utf16_units(text: str):
    """Return the list of UTF-16 code units for ``text``."""
    raw = text.encode("utf-16-le")
    return list(struct.unpack(f"<{len(raw) // 2}H", raw))


def build_file_set(name: str, attr: int, first_cluster: int, size: int,
                   contiguous: bool, *, valid_size: int = None,
                   mtime=None) -> bytes:
    """Build the 32-byte-aligned file/stream/name entry set."""
    units = utf16_units(name)
    name_len = len(units)
    name_entries = math.ceil(name_len / 15) if name_len else 1
    padded = units + [0] * (name_entries * 15 - name_len)

    # --- 0x85 File entry ---------------------------------------------------
    file_de = bytearray(DENTRY_SIZE)
    file_de[0] = ENTRY_FILE
    file_de[1] = 1 + name_entries  # num_ext
    attr_le = struct.pack("<H", attr)
    file_de[4:6] = attr_le
    if mtime is None:
        mdate, mtime = dos_date_time()
    cdate, ctime = mdate, mtime
    adate, atime = mdate, mtime
    struct.pack_into("<H", file_de, 8, ctime)
    struct.pack_into("<H", file_de, 10, cdate)
    struct.pack_into("<H", file_de, 12, mtime)
    struct.pack_into("<H", file_de, 14, mdate)
    struct.pack_into("<H", file_de, 16, atime)
    struct.pack_into("<H", file_de, 18, adate)
    file_de[22] = 0x80  # creation timezone valid (UTC-ish)
    file_de[23] = 0x80
    file_de[24] = 0x80

    # --- 0xC0 Stream extension --------------------------------------------
    stream_de = bytearray(DENTRY_SIZE)
    stream_de[0] = ENTRY_STREAM
    stream_de[1] = 0x03 if contiguous else 0x01  # flags
    stream_de[2] = 0
    stream_de[3] = name_len & 0xFF
    struct.pack_into("<H", stream_de, 4, exfat_name_hash(name))
    struct.pack_into("<Q", stream_de, 8,
                     size if valid_size is None else valid_size)
    struct.pack_into("<I", stream_de, 16, 0)  # reserved3
    struct.pack_into("<I", stream_de, 20, first_cluster)
    struct.pack_into("<Q", stream_de, 24, size)

    # --- 0xC1 File name entries -------------------------------------------
    name_des = []
    for i in range(name_entries):
        nd = bytearray(DENTRY_SIZE)
        nd[0] = ENTRY_NAME
        nd[1] = 0
        chunk = padded[i * 15:(i + 1) * 15]
        struct.pack_into("<15H", nd, 2, *chunk)
        name_des.append(bytes(nd))

    slots = [bytes(file_de), bytes(stream_de), *name_des]
    checksum = dentry_set_checksum(slots)
    struct.pack_into("<H", file_de, 2, checksum)
    slots[0] = bytes(file_de)
    return b"".join(slots)


def build_volume_label_entry(label: str) -> bytes:
    units = utf16_units(label)[:11]
    de = bytearray(DENTRY_SIZE)
    de[0] = ENTRY_VOLUME_LABEL
    de[1] = len(units)
    raw = struct.pack(f"<{len(units)}H", *units)
    de[2:2 + len(raw)] = raw
    return bytes(de)


def build_bitmap_entry(start_cluster: int, size: int) -> bytes:
    de = bytearray(DENTRY_SIZE)
    de[0] = ENTRY_BITMAP
    struct.pack_into("<I", de, 20, start_cluster)
    struct.pack_into("<Q", de, 24, size)
    return bytes(de)


def build_upcase_entry(start_cluster: int, size: int,
                       checksum: int = 0) -> bytes:
    de = bytearray(DENTRY_SIZE)
    de[0] = ENTRY_UPCASE
    struct.pack_into("<I", de, 4, checksum)
    struct.pack_into("<I", de, 20, start_cluster)
    struct.pack_into("<Q", de, 24, size)
    return bytes(de)


class FileNode:
    def __init__(self, name, path, attr, size, contiguous, chain):
        self.name = name
        self.path = path
        self.attr = attr
        self.size = size
        self.contiguous = contiguous
        self.chain = chain  # cluster numbers in logical (read) order
        self.is_dir = bool(attr & ATTR_DIRECTORY)
        self.children = []  # FileNode for directories


class ExFatImageBuilder:
    """Build an exFAT image file at ``path``."""

    def __init__(self, path: str, cluster_size: int = 4096,
                 sector_size: int = 512, cluster_count: int = None,
                 image_size: int = None, label: str = "CAMCARD"):
        self.path = path
        self.sector_size = sector_size
        self.bps_shift = int(round(math.log2(sector_size)))
        self.cluster_size = cluster_size
        self.spc = cluster_size // sector_size
        self.spc_shift = int(round(math.log2(self.spc)))
        self.label = label

        if cluster_count is None:
            if image_size is None:
                image_size = 64 * 1024 * 1024
            total_sectors = image_size // sector_size
            # FAT entries for clusters 0..cluster_count+1
            c = max(16, (total_sectors - FAT_OFFSET_SECTORS) // self.spc - 4)
            cluster_count = c
        self.cluster_count = int(cluster_count)
        self.max_cluster = self.cluster_count + FIRST_CLUSTER - 1

        self.fat_sectors = math.ceil(
            ((self.cluster_count + 2) * 4) / sector_size)
        self.fat_offset = FAT_OFFSET_SECTORS
        self.heap_offset = self.fat_offset + self.fat_sectors
        if self.heap_offset % self.spc:
            self.heap_offset += self.spc - (self.heap_offset % self.spc)

        self.total_bytes = (self.heap_offset +
                            self.cluster_count * self.spc) * sector_size
        if image_size and image_size > self.total_bytes:
            self.total_bytes = image_size

        self._fat = [0] * (self.cluster_count + 2)
        self._fat[0] = 0xFFFFFFF8
        self._fat[1] = EOC
        self._bitmap = bytearray(math.ceil(self.cluster_count / 8))
        self._used = set()
        self._cursor = FIRST_CLUSTER

        self.root = FileNode("", "/", ATTR_DIRECTORY, 0, False, [])
        self._nodes_by_path = {"/": self.root}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._fp = open(path, "w+b")
        self._fp.truncate(self.total_bytes)

    # -- allocation ---------------------------------------------------------

    def _mark_used(self, clusters):
        for c in clusters:
            if not (FIRST_CLUSTER <= c <= self.max_cluster):
                raise ValueError(f"cluster {c} out of range "
                                 f"2..{self.max_cluster}")
            if c in self._used:
                raise ValueError(f"cluster {c} already allocated")
            self._used.add(c)
            bit = c - FIRST_CLUSTER
            self._bitmap[bit // 8] |= 1 << (bit % 8)

    def allocate(self, n: int, contiguous: bool = False,
                 scramble: bool = False):
        """Allocate ``n`` clusters; return the logical chain order."""
        if n == 0:
            return []
        if contiguous:
            start = self._cursor
            clusters = list(range(start, start + n))
            if clusters[-1] > self.max_cluster:
                raise ValueError("not enough contiguous clusters")
            self._mark_used(clusters)
            self._cursor = start + n
            chain = clusters
            # Real contiguous streams set NoFatChain; still link the FAT
            # for consistency with the bitmap/FAT comparison tools.
            for i, c in enumerate(chain):
                self._fat[c] = chain[i + 1] if i + 1 < len(chain) else EOC
            return chain

        # Allocate a numerical run, then optionally scramble chain order so
        # that FAT traversal jumps across clusters (fragmented file).
        start = self._cursor
        run = list(range(start, start + n))
        if run[-1] > self.max_cluster:
            raise ValueError("not enough clusters")
        self._mark_used(run)
        self._cursor = start + n
        if scramble and n > 1:
            # Deterministic pseudo-shuffle (Fisher-Yates with fixed seed).
            order = list(range(n))
            seed = 0x1234567
            for i in range(n - 1, 0, -1):
                seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
                j = seed % (i + 1)
                order[i], order[j] = order[j], order[i]
            chain = [run[i] for i in order]
        else:
            chain = run
        for i, c in enumerate(chain):
            self._fat[c] = chain[i + 1] if i + 1 < len(chain) else EOC
        return chain

    def cluster_offset(self, cluster: int) -> int:
        return (self.heap_offset * self.sector_size +
                (cluster - FIRST_CLUSTER) * self.cluster_size)

    def write_cluster_bytes(self, cluster: int, data: bytes,
                            offset_in_cluster: int = 0):
        self._fp.seek(self.cluster_offset(cluster) + offset_in_cluster)
        written = self._fp.write(data)
        if written != len(data):
            raise OSError("short write to image")

    # -- tree construction --------------------------------------------------

    def _ensure_dir(self, path: str) -> FileNode:
        path = "/" + path.strip("/")
        if path in self._nodes_by_path:
            return self._nodes_by_path[path]
        parts = [p for p in path.split("/") if p]
        cur = self.root
        cur_path = ""
        for part in parts:
            cur_path += "/" + part
            if cur_path in self._nodes_by_path:
                cur = self._nodes_by_path[cur_path]
                continue
            node = FileNode(part, cur_path, ATTR_DIRECTORY | ATTR_ARCHIVE,
                            0, False, [])
            cur.children.append(node)
            self._nodes_by_path[cur_path] = node
            cur = node
        return cur

    def add_file(self, path: str, data: bytes, *,
                 contiguous: bool = True, fragmented: bool = False,
                 attr: int = ATTR_ARCHIVE, name: str = None) -> FileNode:
        """Add a file with in-memory ``data``."""
        parent_path = os.path.dirname(path) or "/"
        base = os.path.basename(path)
        parent = self._ensure_dir(parent_path)
        n_clusters = math.ceil(len(data) / self.cluster_size) if data else 0
        # An empty file has no allocation and must not claim the
        # NoFatChain/contiguous flag.
        use_contig = bool(contiguous and not fragmented and n_clusters > 0)
        chain = self.allocate(n_clusters, contiguous=use_contig,
                              scramble=fragmented)
        node = FileNode(name or base, path if path.startswith("/")
                        else "/" + path, attr, len(data), use_contig, chain)
        parent.children.append(node)
        self._nodes_by_path[node.path] = node

        # Write data into clusters in chain (logical) order.
        if data:
            for i, c in enumerate(chain):
                chunk = data[i * self.cluster_size:(i + 1) *
                             self.cluster_size]
                if chunk:
                    self.write_cluster_bytes(c, chunk)
        return node

    def add_pattern_file(self, path: str, size: int,
                         pattern_fn=None, *, fragmented: bool = False,
                         contiguous: bool = True,
                         attr: int = ATTR_ARCHIVE) -> FileNode:
        """Add a large file whose bytes are produced per cluster.

        ``pattern_fn(cluster_index, offset, length) -> bytes`` generates
        each cluster chunk; the default pattern is a repeating deterministic
        sequence so callers can verify every byte.
        """
        parent_path = os.path.dirname(path) or "/"
        base = os.path.basename(path)
        parent = self._ensure_dir(parent_path)
        n_clusters = math.ceil(size / self.cluster_size)
        use_contig = contiguous and not fragmented
        chain = self.allocate(n_clusters, contiguous=use_contig,
                              scramble=fragmented)
        node = FileNode(base, path if path.startswith("/")
                        else "/" + path, attr, size, use_contig, chain)
        parent.children.append(node)
        self._nodes_by_path[node.path] = node

        if pattern_fn is None:
            def pattern_fn(i, off, length):
                # Deterministic pseudo-random-ish byte stream.
                out = bytearray(length)
                base_val = (i * self.cluster_size + off) & 0xFFFFFFFF
                for j in range(length):
                    pos = base_val + j
                    out[j] = (pos * 1103515245 + 12345 + (pos >> 8)) & 0xFF
                return bytes(out)

        for i, c in enumerate(chain):
            off = 0
            remaining = min(self.cluster_size, size - i * self.cluster_size)
            while remaining > 0:
                chunk_len = min(64 * 1024, remaining)
                chunk = pattern_fn(i, off, chunk_len)
                self.write_cluster_bytes(c, chunk, offset_in_cluster=off)
                off += chunk_len
                remaining -= chunk_len
        return node

    # -- finalisation -------------------------------------------------------

    def _build_boot_sector(self, root_cluster: int) -> bytes:
        boot = bytearray(self.sector_size)
        boot[0:3] = b"\xEB\x76\x90"
        boot[3:11] = b"EXFAT   "
        struct.pack_into("<Q", boot, 0x40, 0)          # partition offset
        struct.pack_into("<Q", boot, 0x48,
                         self.total_bytes // self.sector_size)
        struct.pack_into("<I", boot, 0x50, self.fat_offset)
        struct.pack_into("<I", boot, 0x54, self.fat_sectors)
        struct.pack_into("<I", boot, 0x58, self.heap_offset)
        struct.pack_into("<I", boot, 0x5C, self.cluster_count)
        struct.pack_into("<I", boot, 0x60, root_cluster)
        struct.pack_into("<I", boot, 0x64, 0xCAFE1234)
        struct.pack_into("<H", boot, 0x68, 0x0100)   # revision 1.00
        struct.pack_into("<H", boot, 0x6A, 0)         # volume flags
        boot[0x6C] = self.bps_shift
        boot[0x6D] = self.spc_shift
        boot[0x6E] = 1                               # num fats
        boot[0x6F] = 0x80                            # drive select
        boot[0x70] = 0                               # percent in use
        struct.pack_into("<H", boot, 0x1FE, 0xAA55)
        return bytes(boot)

    def build(self):
        """Write the complete image."""
        fp = self._fp
        if fp is None:
            raise RuntimeError("builder already finalised")

        # --- Reserve special clusters: bitmap, up-case table -------------
        # The bitmap content is written only after every cluster has been
        # allocated so its bits reflect the final allocation map.
        bitmap_clusters = math.ceil(len(self._bitmap) / self.cluster_size)
        bm_chain = self.allocate(bitmap_clusters, contiguous=True)

        # Minimal identity up-case table (5836 bytes like mkfs.exfat).
        upcase_blob = struct.pack("<2918H", *range(2918))
        uc_checksum = exfat_checksum32(upcase_blob)
        uc_clusters = math.ceil(len(upcase_blob) / self.cluster_size)
        uc_chain = self.allocate(uc_clusters, contiguous=True)
        for i, c in enumerate(uc_chain):
            chunk = upcase_blob[i * self.cluster_size:(i + 1) *
                                self.cluster_size]
            self.write_cluster_bytes(c, chunk)

        # --- Assign directory clusters and serialise directory sets ------
        # Root gets the system entries first.
        root_system = b"".join([
            build_volume_label_entry(self.label),
            build_bitmap_entry(bm_chain[0], len(self._bitmap)),
            build_upcase_entry(uc_chain[0], len(upcase_blob),
                               checksum=uc_checksum),
        ])

        # Allocate directory chains bottom-up so child dirs exist before
        # parents are serialised.  Only actual directories are processed;
        # file nodes already own their data chains from add_file().
        dir_nodes = [n for n in self._nodes_by_path.values()
                     if n is not self.root and n.is_dir]
        # Deepest first.
        dir_nodes.sort(key=lambda n: n.path.count("/"), reverse=True)
        for node in dir_nodes:
            sets = b"".join(
                build_file_set(
                    ch.name, ch.attr,
                    ch.chain[0] if ch.chain else 0,
                    ch.size, ch.contiguous)
                for ch in node.children)
            packed_slots = sets
            n_cl = max(1, math.ceil(len(sets) / self.cluster_size))
            chain = self.allocate(n_cl, contiguous=False, scramble=False)
            node.chain = chain
            # Directory DataLength is its allocated (cluster-rounded) size.
            node.size = n_cl * self.cluster_size
            packed = packed_slots + b"\x00" * (n_cl * self.cluster_size -
                                               len(sets))
            for i, c in enumerate(chain):
                self.write_cluster_bytes(
                    c, packed[i * self.cluster_size:(i + 1) *
                              self.cluster_size])

        # Root directory set (its children include all top-level nodes).
        root_sets = b"".join(
            build_file_set(
                ch.name, ch.attr,
                ch.chain[0] if ch.chain else 0,
                ch.size, ch.contiguous)
            for ch in self.root.children)
        root_payload = root_system + root_sets
        root_clusters = max(1, math.ceil(len(root_payload) /
                                         self.cluster_size))
        root_chain = self.allocate(root_clusters, contiguous=False)
        root_cluster = root_chain[0]
        packed = root_payload + b"\x00" * (root_clusters *
                                           self.cluster_size -
                                           len(root_payload))
        for i, c in enumerate(root_chain):
            self.write_cluster_bytes(
                c, packed[i * self.cluster_size:(i + 1) *
                          self.cluster_size])

        # --- Write FAT -----------------------------------------------------
        fat_blob = b"".join(struct.pack("<I", e & 0xFFFFFFFF)
                            for e in self._fat)
        fat_blob = fat_blob + b"\x00" * (self.fat_sectors *
                                         self.sector_size - len(fat_blob))
        self._fp.seek(self.fat_offset * self.sector_size)
        self._fp.write(fat_blob[:self.fat_sectors * self.sector_size])

        # --- Write allocation bitmap (final allocation map) --------------
        bitmap_blob = bytes(self._bitmap)
        bitmap_padded = bitmap_blob + b"\x00" * (
            len(bm_chain) * self.cluster_size - len(bitmap_blob))
        for i, c in enumerate(bm_chain):
            self.write_cluster_bytes(
                c, bitmap_padded[i * self.cluster_size:(i + 1) *
                                 self.cluster_size])

        # --- Write boot sector + checksums + backup -----------------------
        boot = self._build_boot_sector(root_cluster)
        self._fp.seek(0)
        self._fp.write(boot)

        # Main boot checksum over sectors 0..10.
        checksum = 0
        for sec in range(CHECKSUM_SECTOR):
            if sec == 0:
                buf = boot
                is_boot = True
            else:
                buf = b"\x00" * self.sector_size
                is_boot = False
            checksum = self._boot_checksum_step(buf, checksum, is_boot)
        csec = struct.pack(f"<{self.sector_size // 4}I",
                           *([checksum] * (self.sector_size // 4)))
        self._fp.seek(CHECKSUM_SECTOR * self.sector_size)
        self._fp.write(csec)

        # Backup boot at sector 12 + its checksum at 23.
        self._fp.seek(BACKUP_BOOT_SECTOR * self.sector_size)
        self._fp.write(boot)
        bchecksum = 0
        for sec in range(CHECKSUM_SECTOR):
            buf = boot if sec == 0 else b"\x00" * self.sector_size
            bchecksum = self._boot_checksum_step(buf, bchecksum,
                                                 is_boot=(sec == 0))
        self._fp.seek(BACKUP_CHECKSUM_SECTOR * self.sector_size)
        self._fp.write(struct.pack(f"<{self.sector_size // 4}I",
                                   *([bchecksum] *
                                     (self.sector_size // 4))))

        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._fp.close()
        self._fp = None
        return self.path

    @staticmethod
    def _boot_checksum_step(buf: bytes, checksum: int,
                            is_boot: bool) -> int:
        for index in range(len(buf)):
            if is_boot and index in (106, 107, 112):
                continue
            checksum = ((((checksum & 1) << 31) | (checksum >> 1)) +
                        buf[index]) & 0xFFFFFFFF
        return checksum
