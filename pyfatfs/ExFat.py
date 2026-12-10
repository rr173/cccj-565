# -*- coding: utf-8 -*-

"""Read-only exFAT volume support.

This module implements the subset of the exFAT specification required to
browse directories and read regular files from untrusted camera cards or
disk images.

Design goals:

* No whole-FAT or whole-file materialisation: FAT entries are read on
  demand through a small sector cache and file contents are streamed into
  caller-provided buffers, keeping resident memory independent of the
  volume/file size.
* Every address (boot geometry, directory clusters, FAT chain entries and
  file data clusters) is validated against the volume boundaries before it
  is used.  Metadata that cannot be reconciled with the on-disk data raises
  :class:`~pyfatfs._exceptions.ExFatError` naming the affected object and
  the reason.
* Read-only by design; no state is written back to the source.

The on-disk structures follow the exFAT specification and are compatible
with ``exfatprogs``/the Linux kernel exFAT driver.
"""

import errno
import io
import os
import struct
import threading

from collections import OrderedDict

from pyfatfs.DosDateTime import DosDateTime
from pyfatfs._exceptions import ExFatError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: OEM name stored in the boot sector, exactly as written by formatters
EXFAT_OEM_NAME = b"EXFAT   "

#: Boot sector signature at offset 0x1FE
BOOT_SIGNATURE = 0xAA55

#: Directory entry size in bytes
DENTRY_SIZE = 32

#: Entry types (first byte of a 32-byte directory entry)
ENTRY_DELETED_MAX = 0x7F          # any type < 0x80 marks a deleted/free entry
ENTRY_INVALID = 0x80
ENTRY_ALLOCATION_BITMAP = 0x81
ENTRY_UPCASE_TABLE = 0x82
ENTRY_VOLUME_LABEL = 0x83
ENTRY_FILE = 0x85
ENTRY_VOLUME_GUID = 0xA0
ENTRY_PADDING = 0xA1
ENTRY_ACL_TABLE = 0xA2
ENTRY_STREAM_EXTENSION = 0xC0
ENTRY_FILE_NAME = 0xC1
ENTRY_ACL = 0xC2
ENTRY_VENDOR_EXTENSION = 0xE0
ENTRY_VENDOR_ALLOCATION = 0xE1

#: File/directory attributes (16-bit, same bit positions as FAT)
ATTR_READ_ONLY = 0x0001
ATTR_HIDDEN = 0x0002
ATTR_SYSTEM = 0x0004
ATTR_VOLUME_ID = 0x0008
ATTR_DIRECTORY = 0x0010
ATTR_ARCHIVE = 0x0020

#: Stream extension ``GeneralSecondaryFlags`` bits
STREAM_FLAG_ALLOCATION_POSSIBLE = 0x01
STREAM_FLAG_NO_FAT_CHAIN = 0x02

#: Special FAT cluster values (full 32-bit exFAT entries)
FAT_FREE = 0x00000000
FAT_RESERVED1 = 0x00000001
FAT_BAD = 0xFFFFFFF7
FAT_EOC_MIN = 0xFFFFFFF8
FAT_EOC_MAX = 0xFFFFFFFF
FIRST_DATA_CLUSTER = 2

#: Boot sector field offsets
OFF_JMP_BOOT = 0x00
OFF_OEM_NAME = 0x03
OFF_PARTITION_OFFSET = 0x40
OFF_VOLUME_LENGTH = 0x48
OFF_FAT_OFFSET = 0x50
OFF_FAT_LENGTH = 0x54
OFF_CLUSTER_HEAP_OFFSET = 0x58
OFF_CLUSTER_COUNT = 0x5C
OFF_ROOT_CLUSTER = 0x60
OFF_VOLUME_SERIAL = 0x64
OFF_FS_REVISION = 0x68
OFF_VOLUME_FLAGS = 0x6A
OFF_BYTES_PER_SECTOR_SHIFT = 0x6C
OFF_SECTORS_PER_CLUSTER_SHIFT = 0x6D
OFF_NUM_FATS = 0x6E
OFF_BOOT_SIGNATURE = 0x1FE

#: Bounds for the shift fields (kernel enforces the same limits)
MIN_SECTOR_SHIFT = 9    # 512 bytes
MAX_SECTOR_SHIFT = 12   # 4096 bytes
MAX_CLUSTER_BYTES = 1 << 25  # 32 MiB

#: Maximum number of FAT sectors cached (each holds sector_size entries)
FAT_SECTOR_CACHE_MAX = 16


def _u8(buf: bytes, off: int) -> int:
    return buf[off]


def _u16le(buf: bytes, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _u32le(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _u64le(buf: bytes, off: int) -> int:
    return struct.unpack_from("<Q", buf, off)[0]


def dentry_set_checksum(slots) -> int:
    """Calculate the 16-bit checksum of a file directory-entry set.

    ``slots`` is the ordered list of raw 32-byte entries: the ``0x85``
    file entry first (its checksum field at bytes 2..3 is excluded from
    the rotation), followed by the stream extension and file name entries.

    The algorithm is the one used by the exFAT specification,
    exfatprogs and the Linux kernel.
    """
    checksum = 0

    def _feed(data: bytes, primary: bool):
        nonlocal checksum
        # The first two bytes (type and num_ext) are always included.
        # For the primary entry the checksum field (bytes 2 and 3) is
        # skipped; secondary entries are hashed in full.
        indexes = range(0, 2) if primary else range(0, DENTRY_SIZE)
        for i in indexes:
            checksum = (((checksum << 15) | (checksum >> 1)) +
                        data[i]) & 0xFFFF
        if primary:
            for i in range(4, DENTRY_SIZE):
                checksum = (((checksum << 15) | (checksum >> 1)) +
                            data[i]) & 0xFFFF

    for idx, slot in enumerate(slots):
        _feed(slot, primary=(idx == 0))
    return checksum


def detect_exfat(source, offset: int = 0) -> bool:
    """Return whether ``source`` is an exFAT volume.

    ``source`` may be a path/PathLike or a seekable binary file-like
    object.  Only the OEM name is inspected.  Any inability to open or
    read the source yields ``False`` so that the regular FAT parser can
    produce its own, existing error behaviour.  For file-like objects the
    read position is restored.
    """
    if hasattr(source, "read") and hasattr(source, "seek"):
        fp = source
        try:
            old_pos = fp.tell()
            fp.seek(int(offset))
            head = fp.read(11)
            fp.seek(old_pos)
        except OSError:
            return False
        return len(head) == 11 and head[OFF_OEM_NAME:OFF_OEM_NAME + 8] == \
            EXFAT_OEM_NAME

    path = os.fspath(source)
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    try:
        with open(path, "rb") as fp:
            fp.seek(int(offset))
            head = fp.read(11)
    except OSError:
        return False
    return len(head) == 11 and head[OFF_OEM_NAME:OFF_OEM_NAME + 8] == \
        EXFAT_OEM_NAME


# ---------------------------------------------------------------------------
# Entry / directory model
# ---------------------------------------------------------------------------

class ExFatEntry:
    """A directory or regular file entry of an exFAT volume.

    The attribute set mirrors the small surface of
    :class:`pyfatfs.FATDirectoryEntry` used by :class:`pyfatfs.PyFatFS`
    so that path resolution and metadata handling stay familiar.
    """

    def __init__(self,
                 volume: "ExFatVolume",
                 name: str,
                 attr: int,
                 first_cluster: int,
                 filesize: int,
                 contiguous: bool = False,
                 valid_data_length: int = 0,
                 mtime=None,
                 ctime=None,
                 atime=None,
                 is_root: bool = False,
                 location: str = None):
        self._volume = volume
        self.name = name
        self.attr = int(attr) & 0xFFFF
        self.first_cluster = int(first_cluster)
        self.filesize = int(filesize)
        self.contiguous = bool(contiguous)
        self.valid_data_length = int(valid_data_length)
        self._mtime = mtime
        self._ctime = ctime
        self._atime = atime
        self.is_root = is_root
        #: Human-readable location used in error messages (path or cluster)
        self.location = location
        self._parent: "ExFatEntry" = None
        self._children = None

    # -- type predicates ----------------------------------------------------

    def is_directory(self) -> bool:
        """Whether this entry is a directory (root always is)."""
        return self.is_root or bool(self.attr & ATTR_DIRECTORY)

    def is_special(self) -> bool:
        """exFAT has no ``.``/``..`` entries; kept for interface parity."""
        return False

    def is_volume_id(self) -> bool:
        """Volume labels are represented as separate system entries."""
        return bool(self.attr & ATTR_VOLUME_ID) and not self.is_directory()

    def is_read_only(self) -> bool:
        return bool(self.attr & ATTR_READ_ONLY)

    # -- naming -------------------------------------------------------------

    def get_long_name(self) -> str:
        """Return the Unicode (UTF-16) file name."""
        return self.name

    def get_short_name(self) -> str:
        """exFAT has no 8.3 alias; the full name is the short name too."""
        return self.name

    def __repr__(self) -> str:
        return self.name if not self.is_root else "/"

    def __str__(self) -> str:
        return self.__repr__()

    # -- timestamps ---------------------------------------------------------

    def get_mtime(self):
        return self._mtime or DosDateTime(1980, 1, 1)

    def get_ctime(self):
        return self._ctime or DosDateTime(1980, 1, 1)

    def get_atime(self):
        return self._atime or DosDateTime(1980, 1, 1)

    # -- hierarchy / path resolution ---------------------------------------

    def _add_parent(self, parent: "ExFatEntry") -> None:
        self._parent = parent

    def get_parent_dir(self) -> "ExFatEntry":
        if self._parent is None:
            raise ExFatError("Cannot query parent directory of exFAT root",
                             errno=errno.ENOENT, obj="/")
        return self._parent

    def get_full_path(self) -> str:
        parts = []
        node = self
        while node is not None and not node.is_root:
            parts.append(node.name)
            node = node._parent
        if not parts:
            return "/"
        return "/" + "/".join(reversed(parts))

    def get_entries(self):
        """Return ``(directories, files, specials)`` for this directory."""
        if not self.is_directory():
            raise ExFatError(f"'{self.get_full_path()}' is not a directory",
                             errno=errno.ENOTDIR, obj=self.get_full_path())

        if self._children is None:
            self._children = self._volume.parse_directory(self)
            for child in self._children:
                child._add_parent(self)

        dirs = []
        files = []
        for child in self._children:
            if child.is_directory():
                dirs.append(child)
            else:
                files.append(child)
        return dirs, files, []

    def _search_entry(self, name: str) -> "ExFatEntry":
        dirs, files, _ = self.get_entries()
        candidates = dirs + files
        # Exact match first (names are preserved as stored).
        for entry in candidates:
            if entry.get_long_name() == name:
                return entry
        # exFAT volumes are case-insensitive: fall back to a unique
        # case-insensitive match for callers that do not know the exact
        # casing (e.g. a typed path).
        lowered = name.lower()
        matches = [e for e in candidates
                   if e.get_long_name().lower() == lowered]
        if len(matches) == 1:
            return matches[0]
        raise ExFatError(f"Cannot find entry '{name}' in directory "
                         f"'{self.get_full_path()}'",
                         errno=errno.ENOENT,
                         obj=f"{self.get_full_path()}/{name}")

    def get_entry(self, path: str) -> "ExFatEntry":
        """Resolve a ``/``-separated path relative to this directory."""
        entry = self
        for segment in [p for p in path.split("/") if p not in ("", ".")]:
            if segment == "..":
                parent = entry._parent
                if parent is not None:
                    entry = parent
                continue
            if not entry.is_directory():
                raise ExFatError(
                    f"Path component '{segment}' is inside a non-directory "
                    f"entry '{entry.get_full_path()}'",
                    errno=errno.ENOTDIR, obj=path)
            entry = entry._search_entry(segment)
        return entry


# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------

class ExFatVolume:
    """Parse and provide read access to one exFAT volume."""

    def __init__(self,
                 filename: str = None,
                 fp: io.IOBase = None,
                 offset: int = 0):
        """Open an exFAT volume from a path or a seekable binary file.

        :param filename: Path to the volume/image file
        :param fp: Already opened binary file-like object (used when
                   ``filename`` is not given)
        :param offset: Byte offset of the volume inside ``filename``/``fp``
                       (for partition images embedded in a disk image)
        """
        self._offset = int(offset)
        # Re-entrant: get_fat_entry() holds the lock while calling
        # read_at(), which takes the same lock for the positional I/O.
        self._lock = threading.RLock()
        self._fat_cache = OrderedDict()

        if fp is not None:
            if not getattr(fp, "readable", lambda: False)():
                raise ExFatError("Given file pointer is not readable",
                                 errno=errno.EACCES)
            if not getattr(fp, "seekable", lambda: False)():
                raise ExFatError("Given file pointer is not seekable",
                                 errno=errno.EINVAL)
            self._fp = fp
            self._owns_fp = False
        elif filename is not None:
            try:
                # Unbuffered FileIO: every positional read is exact and
                # our own sector cache/FAT logic controls buffering.
                self._fp = open(os.fspath(filename), "rb", buffering=0)
            except OSError as ex:
                raise ExFatError(f"Cannot open exFAT volume '{filename}': "
                                 f"{ex}", errno=ex.errno) from ex
            self._owns_fp = True
            self.filename = os.fspath(filename)
        else:
            raise ExFatError("Either filename or fp must be provided")

        self.filename = filename if filename is not None else getattr(
            fp, "name", "<file-like>")

        # Geometry, filled by _parse_boot_sector
        self.sector_size = 0
        self.sector_shift = 0
        self.sectors_per_cluster = 0
        self.cluster_size = 0
        self.volume_sectors = 0
        self.volume_bytes = 0
        self.fat_offset_sectors = 0
        self.fat_length_sectors = 0
        self.fat_start = 0
        self.fat_bytes = 0
        self.heap_offset_sectors = 0
        self.heap_start = 0
        self.cluster_count = 0
        self.max_cluster = FIRST_DATA_CLUSTER - 1
        self.root_cluster = 0
        self.volume_serial = 0
        self.volume_flags = 0
        self.num_fats = 1

        self.root_dir = None
        self.initialized = False

        self._parse_boot_sector()
        self.root_dir = ExFatEntry(
            self, name="/", attr=ATTR_DIRECTORY,
            first_cluster=self.root_cluster, filesize=0,
            contiguous=False, is_root=True, location="<root>")
        self.initialized = True

    # -- low-level positional I/O ------------------------------------------

    def close(self) -> None:
        """Close the underlying file handle if this volume opened it."""
        if self._owns_fp and self._fp is not None:
            try:
                self._fp.close()
            except OSError:
                pass
        self._fp = None

    def _source_size(self) -> int:
        """Return the total size of the underlying source in bytes."""
        fp = self._fp
        try:
            return os.fstat(fp.fileno()).st_size
        except (OSError, AttributeError, io.UnsupportedOperation):
            pass
        try:
            cur = fp.tell()
            end = fp.seek(0, io.SEEK_END)
            fp.seek(cur)
            return int(end)
        except (OSError, ValueError):
            return -1

    def read_at(self, address: int, size: int) -> bytes:
        """Read exactly ``size`` bytes at volume-relative ``address``.

        The partition ``offset`` configured for this volume is added.
        A short read (truncated source) is reported as corruption.
        """
        if size < 0:
            raise ExFatError(f"Invalid read size {size}")
        if size == 0:
            return b""
        fp = self._fp
        if fp is None:
            raise ExFatError("Volume has been closed")
        with self._lock:
            try:
                fp.seek(self._offset + address)
                chunks = []
                remaining = size
                while remaining > 0:
                    chunk = fp.read(remaining)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                data = b"".join(chunks)
            except OSError as ex:
                raise ExFatError(
                    f"I/O error while reading {size} bytes at volume offset "
                    f"{address:#x}: {ex}", errno=ex.errno) from ex
        if len(data) != size:
            raise ExFatError(
                f"Truncated volume: requested {size} bytes at offset "
                f"{address:#x}, only {len(data)} bytes available; the volume "
                f"boundary does not match the source file",
                errno=errno.EIO)
        return data

    # -- boot sector --------------------------------------------------------

    def _parse_boot_sector(self) -> None:
        boot = self.read_at(0, 512)

        if len(boot) < 512:
            raise ExFatError("exFAT boot sector is shorter than 512 bytes; "
                             "not an exFAT volume", errno=errno.EINVAL)

        oem = boot[OFF_OEM_NAME:OFF_OEM_NAME + 8]
        if oem != EXFAT_OEM_NAME:
            raise ExFatError(
                f"OEM name in boot sector is {oem!r}, expected "
                f"{EXFAT_OEM_NAME!r}; not an exFAT volume",
                errno=errno.EINVAL)

        signature = _u16le(boot, OFF_BOOT_SIGNATURE)
        if signature != BOOT_SIGNATURE:
            raise ExFatError(
                f"Invalid boot signature {signature:#06x} at 0x1FE, expected "
                f"{BOOT_SIGNATURE:#06x}; volume boundary cannot be trusted",
                errno=errno.EINVAL)

        jmp0 = boot[OFF_JMP_BOOT]
        if jmp0 not in (0xEB, 0xE9):
            raise ExFatError(
                f"Invalid jump instruction byte {jmp0:#04x} in exFAT boot "
                f"sector", errno=errno.EINVAL)

        sector_shift = _u8(boot, OFF_BYTES_PER_SECTOR_SHIFT)
        cluster_shift = _u8(boot, OFF_SECTORS_PER_CLUSTER_SHIFT)
        if not (MIN_SECTOR_SHIFT <= sector_shift <= MAX_SECTOR_SHIFT):
            raise ExFatError(
                f"BytesPerSectorShift={sector_shift} is outside the valid "
                f"range {MIN_SECTOR_SHIFT}..{MAX_SECTOR_SHIFT}",
                errno=errno.EINVAL)
        sector_size = 1 << sector_shift
        if cluster_shift > 25 - sector_shift:
            raise ExFatError(
                f"SectorsPerClusterShift={cluster_shift} would produce a "
                f"cluster larger than {MAX_CLUSTER_BYTES} bytes",
                errno=errno.EINVAL)
        sectors_per_cluster = 1 << cluster_shift
        cluster_size = sector_size * sectors_per_cluster
        if cluster_size > MAX_CLUSTER_BYTES:
            raise ExFatError(
                f"Cluster size {cluster_size} exceeds the maximum "
                f"{MAX_CLUSTER_BYTES} bytes", errno=errno.EINVAL)

        volume_sectors = _u64le(boot, OFF_VOLUME_LENGTH)
        fat_offset = _u32le(boot, OFF_FAT_OFFSET)
        fat_length = _u32le(boot, OFF_FAT_LENGTH)
        heap_offset = _u32le(boot, OFF_CLUSTER_HEAP_OFFSET)
        cluster_count = _u32le(boot, OFF_CLUSTER_COUNT)
        root_cluster = _u32le(boot, OFF_ROOT_CLUSTER)

        if volume_sectors == 0:
            raise ExFatError("VolumeLength is zero", errno=errno.EINVAL)
        volume_bytes = volume_sectors * sector_size

        source_size = self._source_size()
        if source_size >= 0 and self._offset + volume_bytes > source_size:
            raise ExFatError(
                f"Volume declares {volume_bytes} bytes but source at offset "
                f"{self._offset} is only {max(0, source_size - self._offset)} "
                f"bytes; volume boundary exceeds the available data",
                errno=errno.EINVAL)

        if fat_offset == 0 or fat_length == 0:
            raise ExFatError("FAT offset/length must be non-zero",
                             errno=errno.EINVAL)
        fat_start = fat_offset * sector_size
        fat_bytes = fat_length * sector_size
        if fat_start + fat_bytes > volume_bytes:
            raise ExFatError(
                f"FAT region (sectors {fat_offset}.."
                f"{fat_offset + fat_length}) extends beyond the volume "
                f"end ({volume_sectors} sectors)",
                errno=errno.EINVAL)

        if cluster_count == 0:
            raise ExFatError("ClusterCount is zero", errno=errno.EINVAL)
        heap_start = heap_offset * sector_size
        heap_sectors = cluster_count * sectors_per_cluster
        heap_end = heap_start + heap_sectors * sector_size
        if heap_end > volume_bytes:
            raise ExFatError(
                f"Cluster heap (offset sector {heap_offset}, {cluster_count} "
                f"clusters of {sectors_per_cluster} sectors) ends at sector "
                f"{heap_end // sector_size}, beyond volume length "
                f"{volume_sectors}", errno=errno.EINVAL)
        if heap_offset < fat_offset + fat_length:
            raise ExFatError(
                "Cluster heap overlaps the FAT region; geometry is "
                "inconsistent", errno=errno.EINVAL)

        if not (FIRST_DATA_CLUSTER <= root_cluster <= cluster_count + 1):
            raise ExFatError(
                f"Root directory cluster {root_cluster} is outside the "
                f"cluster heap (valid 2..{cluster_count + 1})",
                errno=errno.EINVAL)

        self.sector_size = sector_size
        self.sector_shift = sector_shift
        self.sectors_per_cluster = sectors_per_cluster
        self.cluster_size = cluster_size
        self.volume_sectors = volume_sectors
        self.volume_bytes = volume_bytes
        self.fat_offset_sectors = fat_offset
        self.fat_length_sectors = fat_length
        self.fat_start = fat_start
        self.fat_bytes = fat_bytes
        self.heap_offset_sectors = heap_offset
        self.heap_start = heap_start
        self.cluster_count = cluster_count
        self.max_cluster = cluster_count + 1
        self.root_cluster = root_cluster
        self.volume_serial = _u32le(boot, OFF_VOLUME_SERIAL)
        self.volume_flags = _u16le(boot, OFF_VOLUME_FLAGS)
        self.num_fats = _u8(boot, OFF_NUM_FATS) or 1

    # -- cluster / FAT addressing ------------------------------------------

    def cluster_to_offset(self, cluster: int) -> int:
        """Return the volume-relative byte address of a cluster."""
        if not isinstance(cluster, int) or cluster < FIRST_DATA_CLUSTER or \
                cluster > self.max_cluster:
            raise ExFatError(
                f"Cluster number {cluster!r} is outside the cluster heap "
                f"(valid 2..{self.max_cluster})", errno=errno.EINVAL)
        return self.heap_start + (cluster - FIRST_DATA_CLUSTER) * \
            self.cluster_size

    def read_cluster(self, cluster: int) -> bytes:
        """Read a full cluster of ``cluster_size`` bytes."""
        return self.read_at(self.cluster_to_offset(cluster),
                            self.cluster_size)

    def read_cluster_slice(self, cluster: int, offset_in_cluster: int,
                           size: int) -> bytes:
        """Read ``size`` bytes from ``offset_in_cluster`` in a cluster."""
        end = offset_in_cluster + size
        if offset_in_cluster < 0 or end > self.cluster_size:
            raise ExFatError(
                f"Cluster slice [{offset_in_cluster}:{end}] outside cluster "
                f"{cluster} (size {self.cluster_size})",
                errno=errno.EINVAL)
        return self.read_at(self.cluster_to_offset(cluster) +
                            offset_in_cluster, size)

    def _read_fat_sector(self, sector_index: int) -> bytes:
        """Read one sector of the FAT (cached, LRU bounded)."""
        cache = self._fat_cache
        cached = cache.get(sector_index)
        if cached is not None:
            cache.move_to_end(sector_index)
            return cached

        address = self.fat_start + sector_index * self.sector_size
        data = self.read_at(address, self.sector_size)
        cache[sector_index] = data
        cache.move_to_end(sector_index)
        while len(cache) > FAT_SECTOR_CACHE_MAX:
            cache.popitem(last=False)
        return data

    def get_fat_entry(self, cluster: int) -> int:
        """Return the raw 32-bit FAT entry for ``cluster``.

        Unlike FAT12/16/32 there is no high-nibble masking on exFAT.
        """
        with self._lock:
            if cluster < 0 or cluster * 4 + 4 > self.fat_bytes:
                raise ExFatError(
                    f"FAT entry for cluster {cluster} lies outside the FAT "
                    f"region ({self.fat_bytes} bytes)", errno=errno.EINVAL)
            byte_offset = cluster * 4
            sector_index = byte_offset // self.sector_size
            in_sector = byte_offset % self.sector_size
            sector = self._read_fat_sector(sector_index)
            if in_sector + 4 > len(sector):
                raise ExFatError(
                    f"FAT entry for cluster {cluster} crosses sector "
                    f"boundary", errno=errno.EIO)
            return _u32le(sector, in_sector)

    def iter_cluster_chain(self, first_cluster: int, contiguous: bool):
        """Yield the clusters of a stream's allocation.

        For ``contiguous`` streams (``GeneralSecondaryFlags`` bit 1 set)
        clusters are the consecutive run starting at ``first_cluster`` and
        the FAT is not consulted.  Otherwise the FAT chain is followed.

        Every cluster is bounds-checked and cycles are detected.  Raises
        :class:`ExFatError` as soon as allocation metadata cannot be
        reconciled with the volume geometry.
        """
        if first_cluster == 0:
            # Empty stream; no clusters.
            return
        if first_cluster == FAT_BAD:
            raise ExFatError("Stream starts at a BAD cluster marker "
                             "0xFFFFFFF7", errno=errno.EIO)
        if FAT_EOC_MIN <= first_cluster <= FAT_EOC_MAX:
            return
        if not (FIRST_DATA_CLUSTER <= first_cluster <= self.max_cluster):
            raise ExFatError(
                f"Stream first cluster {first_cluster} is outside the "
                f"cluster heap (valid 2..{self.max_cluster})",
                errno=errno.EINVAL)

        # Compact per-cluster visited map (one byte per cluster) instead of
        # a Python set, so cycle detection stays memory-bounded even for
        # files spanning hundreds of thousands of small clusters.
        visited = bytearray(self.cluster_count + 2)
        cluster = first_cluster
        while True:
            if cluster == FAT_FREE:
                raise ExFatError(
                    f"FAT chain reaches FREE cluster 0 while following "
                    f"chain starting at {first_cluster}; allocation is "
                    f"broken", errno=errno.EIO)
            if cluster == FAT_BAD:
                raise ExFatError(
                    f"FAT chain reaches BAD cluster 0xFFFFFFF7 (from chain "
                    f"starting at {first_cluster})", errno=errno.EIO)
            if FAT_EOC_MIN <= cluster <= FAT_EOC_MAX:
                return
            if not (FIRST_DATA_CLUSTER <= cluster <= self.max_cluster):
                raise ExFatError(
                    f"FAT chain from cluster {first_cluster} references "
                    f"cluster {cluster} outside the heap (valid 2.."
                    f"{self.max_cluster}); refusing to read outside the "
                    f"volume", errno=errno.EINVAL)
            if visited[cluster]:
                raise ExFatError(
                    f"FAT chain from cluster {first_cluster} contains a "
                    f"cycle at cluster {cluster}; file data cannot be read "
                    f"safely", errno=errno.EIO)
            visited[cluster] = 1
            yield cluster

            if contiguous:
                cluster += 1
                # Bounds are checked at the top of the next iteration;
                # a run running past the heap raises there.
            else:
                cluster = self.get_fat_entry(cluster)

    # -- directory parsing --------------------------------------------------

    def _iter_directory_slots(self, directory: ExFatEntry):
        """Yield raw 32-byte directory slots in logical order.

        The directory's cluster chain is treated as one contiguous logical
        byte stream; entry sets may cross cluster boundaries (the cluster
        size is always a multiple of 32).
        """
        chain = self.iter_cluster_chain(directory.first_cluster,
                                        directory.contiguous)
        try:
            first = next(chain)
        except StopIteration:
            return

        cluster_index = 0
        while True:
            cluster_data = self.read_cluster(first)
            for off in range(0, self.cluster_size, DENTRY_SIZE):
                yield cluster_data[off:off + DENTRY_SIZE]

            try:
                first = next(chain)
            except StopIteration:
                return
            cluster_index += 1
            if cluster_index > self.cluster_count + 1:
                # Defensive: the cycle guard in the chain iterator already
                # prevents loops, this is unreachable in practice.
                raise ExFatError("Directory chain exceeded cluster count",
                                 errno=errno.EIO)

    def parse_directory(self, directory: ExFatEntry):
        """Parse all user entries of a directory.

        System entries (allocation bitmap, up-case table, volume label,
        GUID/ACL tables and padding) are recognised and skipped.  Malformed
        entry sets raise :class:`ExFatError` identifying the directory.

        The entry-set checksum is *not* enforced here: structural
        consistency (entry types, counts, cluster ranges and chain
        traversal) is what guarantees safe reads, and lightweight image
        builders may omit checksum calculation.
        """
        dir_path = directory.get_full_path() if not directory.is_root else "/"
        entries = []
        slot_iter = iter(self._iter_directory_slots(directory))
        slot_index = 0

        while True:
            try:
                slot = next(slot_iter)
            except StopIteration:
                break

            entry_type = slot[0]

            if entry_type == 0x00:
                # End of directory marker; remaining slots are unused.
                break

            if entry_type < ENTRY_INVALID:
                # Deleted entry (high bit cleared on the whole set).
                slot_index += 1
                continue

            if entry_type in (ENTRY_ALLOCATION_BITMAP,
                              ENTRY_UPCASE_TABLE,
                              ENTRY_VOLUME_LABEL,
                              ENTRY_VOLUME_GUID,
                              ENTRY_PADDING,
                              ENTRY_ACL_TABLE):
                # Single-slot system/metadata entries, not user objects.
                slot_index += 1
                continue

            if entry_type == ENTRY_FILE:
                num_ext = slot[1]
                first_slot = slot_index
                if num_ext < 2:
                    raise ExFatError(
                        f"Directory '{dir_path}': file entry at slot "
                        f"{first_slot} declares {num_ext} secondary entries "
                        f"(need at least a stream extension and one name "
                        f"entry); directory file set is inconsistent",
                        errno=errno.EIO, obj=dir_path)

                set_slots = [slot]
                for _ in range(num_ext):
                    try:
                        nxt = next(slot_iter)
                    except StopIteration:
                        raise ExFatError(
                            f"Directory '{dir_path}': file set starting at "
                            f"slot {first_slot} is truncated (declares "
                            f"{num_ext} secondary entries but directory ends)",
                            errno=errno.EIO, obj=dir_path) from None
                    set_slots.append(nxt)
                    slot_index += 1

                stream_slot = set_slots[1]
                if stream_slot[0] != ENTRY_STREAM_EXTENSION:
                    raise ExFatError(
                        f"Directory '{dir_path}': expected stream extension "
                        f"entry (0xC0) after file entry at slot "
                        f"{first_slot}, found type {stream_slot[0]:#04x}",
                        errno=errno.EIO, obj=dir_path)

                name_slots = set_slots[2:]
                for i, ns in enumerate(name_slots):
                    if ns[0] != ENTRY_FILE_NAME:
                        raise ExFatError(
                            f"Directory '{dir_path}': expected file name "
                            f"entry (0xC1) at set position {i + 2}, found "
                            f"type {ns[0]:#04x}",
                            errno=errno.EIO, obj=dir_path)

                entry = self._build_entry_from_set(
                    dir_path, first_slot, set_slots)
                if entry is not None:
                    entries.append(entry)
                slot_index += 1
                continue

            if entry_type in (ENTRY_STREAM_EXTENSION, ENTRY_FILE_NAME,
                              ENTRY_ACL):
                raise ExFatError(
                    f"Directory '{dir_path}': orphan secondary entry of type "
                    f"{entry_type:#04x} at slot {slot_index} without a "
                    f"preceding file entry; directory file set is broken",
                    errno=errno.EIO, obj=dir_path)

            # Unknown primary entry (e.g. vendor extensions on exotic
            # volumes).  Skip the single slot rather than misparsing the
            # following entries; standard camera volumes never use these.
            slot_index += 1

        return entries

    @staticmethod
    def _decode_name(stream_slot: bytes, name_slots,
                     raise_on_error: bool = True) -> str:
        """Decode the UTF-16LE name from the stream + name entries."""
        name_len = stream_slot[3]
        raw = b"".join(ns[2:DENTRY_SIZE] for ns in name_slots)
        max_chars = len(name_slots) * 15
        if name_len > 0:
            if name_len > max_chars:
                if raise_on_error:
                    raise ExFatError(
                        f"Stream extension declares name length {name_len} "
                        f"but {len(name_slots)} name entries provide only "
                        f"{max_chars} UTF-16 characters", errno=errno.EIO)
                name_len = max_chars
            raw = raw[:name_len * 2]
        else:
            # Fall back to NUL termination / padding stripping.
            cut = raw.find(b"\x00\x00")
            if cut >= 0:
                raw = raw[:cut]

        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError as ex:
            if raise_on_error:
                raise ExFatError(
                    f"File name is not valid UTF-16LE: {ex}",
                    errno=errno.EIO) from ex
            return raw.decode("utf-16-le", errors="replace")

    def _build_entry_from_set(self, dir_path: str, first_slot: int,
                              set_slots) -> ExFatEntry:
        file_slot = set_slots[0]
        stream_slot = set_slots[1]
        name_slots = set_slots[2:]

        name = self._decode_name(stream_slot, name_slots)
        if not name:
            raise ExFatError(
                f"Directory '{dir_path}': file set at slot {first_slot} has "
                f"an empty name", errno=errno.EIO, obj=dir_path)

        attr = _u16le(file_slot, 4)
        flags = stream_slot[1]
        valid_size = _u64le(stream_slot, 8)
        first_cluster = _u32le(stream_slot, 20)
        data_length = _u64le(stream_slot, 24)
        contiguous = bool(flags & STREAM_FLAG_NO_FAT_CHAIN)

        obj_path = f"{dir_path.rstrip('/')}/{name}" if dir_path != "/" \
            else f"/{name}"

        # Cross-field consistency checks that do not require walking the
        # chain yet.
        if data_length > self.cluster_count * self.cluster_size:
            raise ExFatError(
                f"'{obj_path}': declared length {data_length} bytes exceeds "
                f"the whole cluster heap "
                f"({self.cluster_count * self.cluster_size} bytes)",
                errno=errno.EINVAL, obj=obj_path)
        if valid_size > data_length:
            raise ExFatError(
                f"'{obj_path}': ValidDataLength {valid_size} is greater "
                f"than DataLength {data_length}", errno=errno.EIO,
                obj=obj_path)

        if data_length > 0:
            if not (FIRST_DATA_CLUSTER <= first_cluster <= self.max_cluster):
                raise ExFatError(
                    f"'{obj_path}': first cluster {first_cluster} is outside "
                    f"the cluster heap (valid 2..{self.max_cluster})",
                    errno=errno.EINVAL, obj=obj_path)
            needed_clusters = (data_length + self.cluster_size - 1) // \
                self.cluster_size
            if contiguous and first_cluster + needed_clusters - 1 > \
                    self.max_cluster:
                raise ExFatError(
                    f"'{obj_path}': contiguous allocation from cluster "
                    f"{first_cluster} for {needed_clusters} clusters runs "
                    f"past the heap end ({self.max_cluster})",
                    errno=errno.EINVAL, obj=obj_path)
        # Note: a zero-length stream may still carry a (unused) first
        # cluster pointer from a lenient formatter; reading returns EOF
        # immediately and no cluster is ever dereferenced, so this is safe.

        mtime = self._dos_datetime(file_slot, 12, 14)
        ctime = self._dos_datetime(file_slot, 8, 10)
        atime = self._dos_datetime(file_slot, 16, 18)

        return ExFatEntry(
            self, name=name, attr=attr, first_cluster=first_cluster,
            filesize=data_length, contiguous=contiguous,
            valid_data_length=valid_size, mtime=mtime, ctime=ctime,
            atime=atime, location=obj_path)

    @staticmethod
    def _dos_datetime(file_slot: bytes, time_off: int,
                      date_off: int) -> DosDateTime:
        try:
            date = DosDateTime.deserialize_date(_u16le(file_slot, date_off))
            tm = DosDateTime.deserialize_time(_u16le(file_slot, time_off))
            return date.combine(date, tm)
        except (ValueError, OverflowError):
            return DosDateTime(1980, 1, 1)

    # -- convenience --------------------------------------------------------

    def open_file(self, entry: ExFatEntry) -> "ExFatIO":
        """Open a regular file entry for sequential/random reading."""
        return ExFatIO(self, entry)

    def __repr__(self) -> str:
        return (f"<ExFatVolume filename={self.filename!r} "
                f"cluster_size={self.cluster_size} "
                f"clusters={self.cluster_count}>")


# ---------------------------------------------------------------------------
# Streaming file object
# ---------------------------------------------------------------------------

class ExFatIO(io.RawIOBase):
    """Read-only, seekable binary stream over an :class:`ExFatEntry`.

    Data is produced cluster by cluster according to the entry's declared
    length and allocation (contiguous run or FAT chain).  No whole-file
    buffer is kept; ``readinto`` writes directly into the caller buffer.
    """

    def __init__(self, volume: ExFatVolume, entry: ExFatEntry):
        super().__init__()
        self.volume = volume
        self.entry = entry
        self.name = str(entry.get_full_path())
        self.mode = None
        self._lock = threading.Lock()
        self._pos = 0
        self._chain = None
        self._cur_cluster = None
        self._clu_offset = 0
        self._reset_chain()

    def __repr__(self) -> str:
        return f"<ExFatIO fs={self.volume!r} path={self.name!r}>"

    # -- chain state --------------------------------------------------------

    def _reset_chain(self) -> None:
        """(Re)start cluster traversal at the file's first cluster."""
        self._chain = self.volume.iter_cluster_chain(
            self.entry.first_cluster, self.entry.contiguous)
        self._cur_cluster = None
        self._clu_offset = 0
        if self.entry.filesize > 0 and self.entry.first_cluster != 0:
            try:
                self._cur_cluster = next(self._chain)
            except StopIteration:
                self._cur_cluster = None

    def _advance_cluster(self) -> None:
        """Move to the next cluster of the chain."""
        try:
            self._cur_cluster = next(self._chain)
        except StopIteration:
            raise ExFatError(
                f"'{self.name}': cluster chain ended before the declared "
                f"length of {self.entry.filesize} bytes was read; "
                f"allocation and file size disagree", errno=errno.EIO,
                obj=self.name) from None
        self._clu_offset = 0

    # -- IOBase API ---------------------------------------------------------

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Seek within the declared file length.

        Positions are clamped to ``[0, filesize]`` (matching the existing
        FAT ``FatIO`` behaviour).  Seeking backwards restarts the chain
        walk; repeated seeks to the same position yield the same bytes.
        """
        with self._lock:
            if self.closed:
                raise ValueError("seek on closed ExFatIO")
            if whence == io.SEEK_SET:
                target = int(offset)
            elif whence == io.SEEK_CUR:
                target = self._pos + int(offset)
            elif whence == io.SEEK_END:
                target = self.entry.filesize + int(offset)
            else:
                raise ValueError(f"Invalid whence {whence}")

            target = max(0, min(target, self.entry.filesize))
            self._pos = target
            self._reset_chain()

            if target == self.entry.filesize:
                # Position at/after the final byte: no cluster needed until
                # a read (which will return EOF).
                if self.entry.filesize % self.volume.cluster_size == 0 and \
                        self.entry.filesize > 0:
                    self._cur_cluster = None
                return target

            cluster_index = target // self.volume.cluster_size
            # Advance the chain to the cluster containing target.  Note
            # that _advance_cluster() resets the in-cluster offset, so the
            # target offset is assigned only after the walk below.
            for i in range(cluster_index + 1):
                if i == 0:
                    if self._cur_cluster is None:
                        try:
                            self._cur_cluster = next(self._chain)
                        except StopIteration:
                            raise ExFatError(
                                f"'{self.name}': cannot seek to offset "
                                f"{target}; chain has no clusters",
                                errno=errno.EIO, obj=self.name) from None
                else:
                    self._advance_cluster()
            self._clu_offset = target % self.volume.cluster_size
            return target

    def read(self, size: int = -1):
        """Read up to ``size`` bytes; ``size < 0`` reads to EOF."""
        if size is None or size < 0:
            size = self.entry.filesize - self._pos
        if size == 0:
            return b""
        buf = bytearray(size)
        read_count = self.readinto(buf)
        return bytes(buf[:read_count])

    def readinto(self, buffer) -> int:  # noqa: D401
        """Read bytes directly into ``buffer`` (must be writable)."""
        with self._lock:
            if self.closed:
                raise ValueError("readinto on closed ExFatIO")
            buffer = memoryview(buffer)
            requested = len(buffer)
            remaining_file = self.entry.filesize - self._pos
            to_read = min(requested, max(0, remaining_file))
            if to_read == 0:
                return 0

            written = 0
            cs = self.volume.cluster_size
            while written < to_read:
                if self._cur_cluster is None:
                    # Should only happen after a seek to EOF; guard anyway.
                    self._reset_chain()
                    if self._cur_cluster is None:
                        break
                if self._clu_offset >= cs:
                    self._advance_cluster()
                    continue

                room = cs - self._clu_offset
                want = min(to_read - written, room)
                chunk = self.volume.read_cluster_slice(
                    self._cur_cluster, self._clu_offset, want)
                if len(chunk) != want:
                    raise ExFatError(
                        f"'{self.name}': short cluster read at cluster "
                        f"{self._cur_cluster}", errno=errno.EIO,
                        obj=self.name)
                buffer[written:written + want] = chunk
                written += want
                self._pos += want
                self._clu_offset += want

            return written

    def close(self) -> None:
        with self._lock:
            self._chain = None
            self._cur_cluster = None
        super().close()
