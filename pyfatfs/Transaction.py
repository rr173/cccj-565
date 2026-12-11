# -*- coding: utf-8 -*-

"""Crash-safe, atomic multi-file updates for FAT12/16/32 volumes.

The regular :mod:`pyfatfs` interfaces mutate file data, directory entries and
the file allocation table as independent writes.  If a process dies (or the
underlying device is cut off) halfway through a multi-file update, reopening
the volume can expose a mixture of old and new content, or directory entries
that point at partially written clusters.

This module implements *recoverable transactions* on top of the existing,
on-disk compatible FAT structures:

* All changes of a transaction are first staged on a private, in-memory copy
  of the whole volume.  Readers using the live filesystem therefore only ever
  observe the fully old or the fully new state, never a mixture.
* When committing, the staged changes are serialised into a *journal* written
  to ordinary, free data clusters that are linked only by the journal.  A
  single, checksummed anchor sector inside the otherwise unused boot-code area
  is the *only* place that makes a journal reachable.  The anchor is written
  last, so reaching a committed journal is an atomic, single-sector event.
* On open, any committed journal is replayed and any unconfirmed journal
  (missing anchor, corrupt checksum, never marked committed) is discarded;
  all clusters owned solely by such journals are released again.  Orphaned
  metadata clusters from a crash before the anchor was linked are reclaimed by
  scanning the data region for the well-known metadata magic.  A volume
  without an anchor behaves exactly as before.
* A persisted generation counter plus a per-generation set of touched paths
  provides optimistic concurrency control: two transactions started against
  the same old state both succeed when they touch disjoint paths, while an
  update conflicting with an already committed path fails explicitly instead
  of silently overwriting it.

None of the on-disk additions (anchor in boot code, journal/superblock in
plain data clusters) change how an existing reader interprets the FAT, the
root directory or any regular directory entry, so ordinary read/write
behaviour of existing FAT volumes is preserved.
"""

import errno
import io
import posixpath
import struct
import threading
import zlib

from io import BytesIO

from pyfatfs.PyFatFS import PyFatBytesIOFS
from pyfatfs._exceptions import PyFATException, TransactionError, \
    TransactionConflictError

# ---------------------------------------------------------------------------
# On-disk constants
# ---------------------------------------------------------------------------

#: Anchor magic, ASCII "FATJ".
ANCHOR_MAGIC = b"FATJ"
#: Offset of the anchor inside the boot sector.  Bytes 90..509 are boot code
#: on every FAT variant and are never inspected by the BPB parser.
ANCHOR_OFFSET = 0x180
#: Anchor body layout (everything covered by the trailing checksum).
ANCHOR_BODY_LAYOUT = "<4sBBLLL"
ANCHOR_BODY_SIZE = struct.calcsize(ANCHOR_BODY_LAYOUT)
#: Full anchor layout including the CRC32 trailer.
ANCHOR_LAYOUT = ANCHOR_BODY_LAYOUT + "L"
ANCHOR_SIZE = struct.calcsize(ANCHOR_LAYOUT)

#: Anchor structure layout version understood by this implementation.
ANCHOR_VERSION = 1
#: Anchor state: no metadata linked (volume never used transactions).
ANCHOR_STATE_CLEAR = 0
#: Anchor state: the referenced journal is fully written and committed.
ANCHOR_STATE_COMMITTED = 1
#: Anchor state: no journal pending; superblock stays linked for OCC history.
ANCHOR_STATE_CLEAN = 2
#: Anchor state: the referenced metadata chain is a committed defragment plan.
ANCHOR_STATE_DEFRAG = 3

#: Magic at the start of every metadata cluster, ASCII "PXJM".
META_MAGIC = b"PXJM"
#: Metadata cluster header layout: magic, type, explicit next cluster,
#: payload length.  Both cluster numbers and lengths are 32-bit: a 128 MiB
#: FAT32 volume formatted with 512-byte clusters has data cluster numbers
#: above 65535, so the next-cluster field must not be a 16-bit H.
META_HEADER_LAYOUT = "<4sBLL"
META_HEADER_SIZE = struct.calcsize(META_HEADER_LAYOUT)
#: Metadata cluster type: journal cluster.
META_TYPE_JOURNAL = 1
#: Metadata cluster type: superblock cluster.
META_TYPE_SUPERBLOCK = 2
#: Metadata cluster type: defragmentation plan cluster.
META_TYPE_DEFRAG_PLAN = 3
#: End-of-chain marker for the explicit next-cluster pointer in the header.
META_NEXT_NONE = 0

#: Journal header written in the first journal cluster, after its meta header.
JOURNAL_HEADER_LAYOUT = "<LLL"
JOURNAL_HEADER_SIZE = struct.calcsize(JOURNAL_HEADER_LAYOUT)
#: Journal states persisted inside the journal itself.
JOURNAL_STATE_COMMITTED = 1

#: Framed operation record: type, payload length, CRC32 of the payload.
RECORD_LAYOUT = "<BLL"
RECORD_HEADER_SIZE = struct.calcsize(RECORD_LAYOUT)

#: Operation: create missing parent directories (best effort, idempotent).
OP_MAKEDIRS = 1
#: Operation: recursively remove a directory tree (idempotent).
OP_REMOVETREE = 2
#: Operation: remove a single file (idempotent).
OP_REMOVE = 3
#: Operation: write a complete file (creates or replaces it).
OP_WRITE = 4

#: Global commit lock, serialising commits performed within one process.
_COMMIT_LOCK = threading.RLock()

# Process global crash-injection points.  Keys are the names accepted by
# :func:`set_crash_point`; values are exceptions raised once at that point.
_crash_points = {}

# Scratch/in-memory volumes created by this module must not themselves run
# mount recovery.  The flag is thread-local because recovery can run while
# other threads keep using unrelated filesystems.
_recovery_inhibited = threading.local()


def set_crash_point(name: str, exception: Exception = None) -> None:
    """Inject a failure at an internal crash point (test support only).

    The next time the code reaches ``name``, the given exception (or a
    :class:`RuntimeError` when none is given) is raised and the one-shot
    injection is cleared.  Crash points never affect normal operation while
    unset.
    """
    _crash_points[name] = RuntimeError(f"Injected crash at {name}") \
        if exception is None else exception


def clear_crash_points() -> None:
    """Remove every installed crash injection."""
    _crash_points.clear()


def _crash(name: str) -> None:
    if name in _crash_points:
        exc = _crash_points.pop(name)
        raise exc


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Anchor (single-sector atomic pointer stored in boot code)
# ---------------------------------------------------------------------------

class Anchor:
    """In-memory representation of the boot-sector anchor."""

    def __init__(self, state: int = ANCHOR_STATE_CLEAR,
                 generation: int = 0, journal_cluster: int = 0,
                 superblock_cluster: int = 0):
        """Initialise an anchor with its on-disk fields."""
        self.state = state
        self.generation = generation
        self.journal_cluster = journal_cluster
        self.superblock_cluster = superblock_cluster

    def is_active(self) -> bool:
        """Return whether the anchor references any metadata."""
        return self.journal_cluster != 0 or \
            self.superblock_cluster != 0

    def pack(self) -> bytes:
        """Serialise the anchor, appending the checksum."""
        body = struct.pack(ANCHOR_BODY_LAYOUT, ANCHOR_MAGIC, ANCHOR_VERSION,
                           self.state, self.generation, self.journal_cluster,
                           self.superblock_cluster)
        return body + struct.pack("<L", _crc32(body))

    @staticmethod
    def parse(sector: bytes):
        """Parse an anchor from a raw boot sector.

        :returns: A populated :class:`Anchor`, or ``None`` when the sector
                  does not carry a valid, checksummed anchor.
        """
        if len(sector) < ANCHOR_OFFSET + ANCHOR_SIZE:
            return None
        raw = sector[ANCHOR_OFFSET:ANCHOR_OFFSET + ANCHOR_SIZE]
        try:
            magic, version, state, generation, journal_cluster, \
                sb_cluster, crc = struct.unpack(ANCHOR_LAYOUT, raw)
        except struct.error:
            return None
        if magic != ANCHOR_MAGIC or version != ANCHOR_VERSION:
            return None
        if _crc32(raw[:ANCHOR_BODY_SIZE]) != crc:
            return None
        return Anchor(state=state, generation=generation,
                      journal_cluster=journal_cluster,
                      superblock_cluster=sb_cluster)


def _read_boot_sector(pf) -> bytes:
    fp = pf._PyFat__fp
    with pf._PyFat__lock:
        pf._PyFat__seek(0)
        return fp.read(pf.bpb_header["BPB_BytsPerSec"])


def _write_anchor(pf, anchor: Anchor) -> None:
    """Rewrite the full boot sector with an updated anchor.

    The whole sector is rewritten (BPB first, anchor last within the sector)
    so the checksummed anchor itself is only made durable together with a
    valid boot sector; a torn write cannot expose a half-written anchor.
    """
    sector_size = pf.bpb_header["BPB_BytsPerSec"]
    sector = bytearray(_read_boot_sector(pf).ljust(sector_size, b"\0"))
    packed = anchor.pack()
    sector[ANCHOR_OFFSET:ANCHOR_OFFSET + ANCHOR_SIZE] = packed
    with pf._PyFat__lock:
        pf._PyFat__seek(0)
        pf._PyFat__fp.write(bytes(sector))
        _fsync(pf)

        # Keep the FAT32 backup boot sector identical.  The anchor lives in
        # boot-code space, but a copied backup avoids ordinary FAT tools
        # reporting a primary/backup boot-sector mismatch.  The primary sector
        # remains the only recovery pointer.
        if pf.fat_type == getattr(pf, "FAT_TYPE_FAT32", 32) and \
                "BPB_BkBootSec" in pf.bpb_header:
            backup_address = pf.bpb_header["BPB_BkBootSec"] * sector_size
            pf._PyFat__seek(backup_address)
            pf._PyFat__fp.write(bytes(sector))
            _fsync(pf)


def _clear_anchor_bytes(pf) -> None:
    """Erase the anchor magic, leaving the surrounding boot code intact."""
    sector = bytearray(_read_boot_sector(pf))
    sector[ANCHOR_OFFSET:ANCHOR_OFFSET + 4] = b"\0\0\0\0"
    with pf._PyFat__lock:
        pf._PyFat__seek(0)
        pf._PyFat__fp.write(bytes(sector))
        _fsync(pf)

        if pf.fat_type == getattr(pf, "FAT_TYPE_FAT32", 32) and \
                "BPB_BkBootSec" in pf.bpb_header:
            backup_address = pf.bpb_header["BPB_BkBootSec"] * \
                pf.bpb_header["BPB_BytsPerSec"]
            pf._PyFat__seek(backup_address + ANCHOR_OFFSET)
            pf._PyFat__fp.write(b"\0\0\0\0")
            _fsync(pf)


def _fsync(pf) -> None:
    """Best-effort durability barrier, harmless for in-memory streams."""
    fp = pf._PyFat__fp
    flush = getattr(fp, "flush", None)
    if callable(flush):
        flush()
    fsync = getattr(fp, "fsync", None)
    if callable(fsync):
        try:
            fsync()
        except (OSError, io.UnsupportedOperation):
            # BytesIO and friends do not support fsync.
            pass


# ---------------------------------------------------------------------------
# Metadata cluster chains (journal & superblock storage)
# ---------------------------------------------------------------------------

def _read_chain(pf, first_cluster: int) -> bytes:
    """Read and reassemble the payload of a metadata cluster chain.

    Each cluster starts with :data:`META_HEADER_LAYOUT`; its explicit next
    cluster pointer is preferred over the (not yet flushed) FAT while the
    journal is being written.
    """
    if first_cluster == 0:
        return b""
    chunks = []
    seen = set()
    cluster = first_cluster
    cluster_sz = pf.bytes_per_cluster
    while cluster not in seen and cluster != META_NEXT_NONE:
        seen.add(cluster)
        address = pf.get_data_cluster_address(cluster)
        with pf._PyFat__lock:
            pf._PyFat__seek(address)
            raw = pf._PyFat__fp.read(cluster_sz)
        if len(raw) < META_HEADER_SIZE or raw[:4] != META_MAGIC:
            raise TransactionError("Corrupt transaction metadata cluster "
                                   f"{cluster} on volume.",
                                   errno=errno.EIO)
        _, _, next_cluster, payload_len = \
            struct.unpack(META_HEADER_LAYOUT, raw[:META_HEADER_SIZE])
        chunks.append(raw[META_HEADER_SIZE:
                          META_HEADER_SIZE + payload_len])
        if next_cluster == META_NEXT_NONE:
            break
        cluster = next_cluster
    return b"".join(chunks)


def _allocate_metadata_chain(pf, data: bytes, meta_type: int) -> int:
    """Allocate clusters and write ``data`` as a metadata chain.

    The clusters are erased on allocation and chained through both the FAT
    (so a normal mount sees them as allocated, never reusing them) and the
    explicit header pointer.

    :returns: First cluster of the new chain.
    """
    cluster_sz = pf.bytes_per_cluster
    capacity = cluster_sz - META_HEADER_SIZE
    if capacity <= 0:
        raise TransactionError("Cluster too small to hold transaction "
                               "metadata.", errno=errno.ENOSPC)
    needed = max(1, (len(data) + capacity - 1) // capacity)
    clusters = pf.allocate_bytes(needed * cluster_sz, erase=True)
    first = clusters[0]
    for idx, cluster in enumerate(clusters):
        start = idx * capacity
        end = min(start + capacity, len(data))
        payload = data[start:end]
        next_cluster = clusters[idx + 1] if idx + 1 < len(clusters) \
            else META_NEXT_NONE
        header = struct.pack(META_HEADER_LAYOUT, META_MAGIC, meta_type,
                             next_cluster, len(payload))
        block = header + payload
        block += b"\0" * (cluster_sz - len(block))
        address = pf.get_data_cluster_address(cluster)
        with pf._PyFat__lock:
            pf._PyFat__seek(address)
            pf._PyFat__fp.write(block)
    # Make the allocations durable before any caller links the chain in.
    pf.flush_fat()
    _fsync(pf)
    return first


def _iter_chain_clusters(pf, first_cluster: int):
    """Yield every cluster number reachable through explicit headers."""
    seen = set()
    cluster = first_cluster
    while cluster not in seen and cluster != META_NEXT_NONE:
        seen.add(cluster)
        yield cluster
        try:
            address = pf.get_data_cluster_address(cluster)
            with pf._PyFat__lock:
                pf._PyFat__seek(address)
                raw = pf._PyFat__fp.read(META_HEADER_SIZE)
            if len(raw) < META_HEADER_SIZE or raw[:4] != META_MAGIC:
                return
            _, _, next_cluster, _ = struct.unpack(META_HEADER_LAYOUT, raw)
        except (PyFATException, struct.error, OSError):
            return
        if next_cluster == META_NEXT_NONE:
            return
        cluster = next_cluster


def _free_chain(pf, first_cluster: int) -> None:
    """Release a metadata chain back to the free pool."""
    if first_cluster == 0:
        return
    to_free = list(_iter_chain_clusters(pf, first_cluster))
    free_value = pf.FAT_CLUSTER_VALUES[pf.fat_type]["FREE_CLUSTER"]
    for cluster in to_free:
        if 0 < cluster < len(pf.fat):
            pf.fat[cluster] = free_value
    if to_free:
        pf.first_free_cluster = min(min(to_free), pf.first_free_cluster)
        pf.flush_fat()


def _reclaim_orphan_metadata(pf, linked) -> None:
    """Free metadata clusters the anchor no longer (or never) referenced.

    Needed when a crash happened after metadata clusters were allocated but
    before the anchor was committed: the FAT marks them allocated, yet no
    directory entry or anchor can ever reach them.  Candidate clusters are
    validated by their magic header, so regular user data is never touched.
    """
    cluster_vals = pf.FAT_CLUSTER_VALUES[pf.fat_type]
    min_clus = cluster_vals["MIN_DATA_CLUSTER"]
    max_clus = min(cluster_vals["MAX_DATA_CLUSTER"], len(pf.fat) - 1)
    free_value = cluster_vals["FREE_CLUSTER"]
    reachable = set()
    for first in linked:
        if first:
            reachable.update(_iter_chain_clusters(pf, first))

    # Defrag plans written but never linked by a valid anchor also reserve a
    # contiguous data run.  Release those reservations before the generic
    # PXJM metadata sweep frees the plan clusters themselves.
    try:
        from pyfatfs.Defragment import reclaim_orphan_defrag_reservations
        reclaim_orphan_defrag_reservations(pf, reachable)
    except Exception:
        # Orphan cleanup must not prevent ordinary metadata recovery; the
        # volume remains valid and a later defrag can still make progress.
        pass

    orphans = []
    for cluster in range(min_clus, max_clus + 1):
        if cluster in reachable or pf.fat[cluster] == free_value:
            continue
        try:
            address = pf.get_data_cluster_address(cluster)
            with pf._PyFat__lock:
                pf._PyFat__seek(address)
                raw = pf._PyFat__fp.read(META_HEADER_SIZE)
        except (PyFATException, OSError):
            continue
        if len(raw) >= META_HEADER_SIZE and raw[:4] == META_MAGIC:
            orphans.append(cluster)

    for cluster in orphans:
        for member in _iter_chain_clusters(pf, cluster):
            if 0 < member < len(pf.fat):
                pf.fat[member] = free_value
    if orphans:
        pf.first_free_cluster = min(min(orphans), pf.first_free_cluster)
        pf.flush_fat()


# ---------------------------------------------------------------------------
# Operation records
# ---------------------------------------------------------------------------

def _encode_path(path: str) -> bytes:
    return path.encode("utf-8")


def _decode_path(raw: bytes) -> str:
    return raw.decode("utf-8")


def _pack_record(op_type: int, payload: bytes) -> bytes:
    return struct.pack(RECORD_LAYOUT, op_type, len(payload),
                       _crc32(payload)) + payload


def _unpack_records(blob: bytes):
    """Yield ``(op_type, payload)`` tuples from framed records."""
    offset = 0
    while offset < len(blob):
        if len(blob) - offset < RECORD_HEADER_SIZE:
            raise TransactionError("Truncated transaction record header.",
                                   errno=errno.EIO)
        op_type, payload_len, crc = struct.unpack(
            RECORD_LAYOUT, blob[offset:offset + RECORD_HEADER_SIZE])
        offset += RECORD_HEADER_SIZE
        if len(blob) - offset < payload_len:
            raise TransactionError("Truncated transaction record payload.",
                                   errno=errno.EIO)
        payload = blob[offset:offset + payload_len]
        offset += payload_len
        if _crc32(payload) != crc:
            raise TransactionError("Checksum mismatch on transaction "
                                   "record.", errno=errno.EIO)
        yield op_type, payload


# ---------------------------------------------------------------------------
# Superblock (generation + committed path history)
# ---------------------------------------------------------------------------

class Superblock:
    """Persisted optimistic-concurrency metadata.

    ``history`` maps a committed generation to the sorted list of touched
    paths of that generation.  It is bounded to :data:`HISTORY_LIMIT` most
    recent generations; older entries cannot conflict with any transaction
    still open in practice and the volume generation itself always advances.
    """

    HISTORY_LIMIT = 64

    def __init__(self, generation: int = 0, history=None):
        """Initialise the superblock from a generation and path history."""
        self.generation = generation
        self.history = history if history is not None else {}

    def pack(self) -> bytes:
        """Serialise the superblock to a self-delimiting byte string."""
        out = [struct.pack("<L", self.generation),
               struct.pack("<L", len(self.history))]
        for gen in sorted(self.history):
            paths = self.history[gen]
            out.append(struct.pack("<L", gen))
            out.append(struct.pack("<L", len(paths)))
            for path in paths:
                raw = _encode_path(path)
                out.append(struct.pack("<H", len(raw)))
                out.append(raw)
        return b"".join(out)

    @staticmethod
    def unpack(blob: bytes) -> "Superblock":
        """Deserialise a superblock previously produced by :meth:`pack`."""
        offset = 0

        def take(fmt):
            nonlocal offset
            size = struct.calcsize(fmt)
            if offset + size > len(blob):
                raise TransactionError("Truncated transaction superblock.",
                                       errno=errno.EIO)
            values = struct.unpack(fmt, blob[offset:offset + size])
            offset += size
            return values

        generation = take("<L")[0]
        count = take("<L")[0]
        history = {}
        for _ in range(count):
            gen = take("<L")[0]
            path_count = take("<L")[0]
            paths = []
            for _ in range(path_count):
                path_len = take("<H")[0]
                if offset + path_len > len(blob):
                    raise TransactionError("Truncated superblock path.",
                                           errno=errno.EIO)
                paths.append(_decode_path(blob[offset:offset + path_len]))
                offset += path_len
            history[gen] = paths
        return Superblock(generation=generation, history=history)

    def remember(self, generation: int, paths) -> None:
        """Record the touched paths of a committed generation.

        Entries beyond :data:`HISTORY_LIMIT` are pruned oldest-first so the
        superblock cannot grow without bound.
        """
        self.history[generation] = sorted(paths)
        if len(self.history) > self.HISTORY_LIMIT:
            for stale in sorted(self.history)[:-self.HISTORY_LIMIT]:
                del self.history[stale]


# ---------------------------------------------------------------------------
# Logical diffing of two filesystem snapshots
# ---------------------------------------------------------------------------

def _list_files(fs) -> set:
    files = set()
    for root, _dirs, walk_files in fs.walk("/"):
        for entry in walk_files:
            files.add(_join_walk_path(root, entry))
    return files


def _list_dirs(fs) -> set:
    dirs = set()
    for root, walk_dirs, _files in fs.walk("/"):
        for entry in walk_dirs:
            dirs.add(_join_walk_path(root, entry))
    return dirs


def _join_walk_path(root, info) -> str:
    """Build a normalised absolute path from a ``walk`` result tuple."""
    return posixpath.normpath(posixpath.join(root, info.name))


def _read_file(fs, path: str) -> bytes:
    with fs.openbin(path, "rb") as handle:
        return handle.read()


def diff_filesystems(old_fs, new_fs):
    """Compute the logical operation set between two volume snapshots.

    :returns: Tuple ``(records, touched_paths)`` where ``records`` is a list
              of ``(op_type, payload)`` tuples sufficient to transform
              ``old_fs`` into ``new_fs`` and ``touched_paths`` lists every
              path affected by the change.
    """
    old_files = _list_files(old_fs)
    new_files = _list_files(new_fs)
    old_dirs = _list_dirs(old_fs)
    new_dirs = _list_dirs(new_fs)

    records = []
    touched = set()

    # Removals first: drop files and directory trees that disappeared.
    for path in sorted(old_files - new_files):
        records.append((OP_REMOVE, _encode_path(path)))
        touched.add(path)

    for path in sorted(old_dirs - new_dirs, reverse=True):
        records.append((OP_REMOVETREE, _encode_path(path)))
        touched.add(path)

    # Writes for added or modified files.
    for path in sorted(new_files):
        if path not in old_files or \
                _read_file(new_fs, path) != _read_file(old_fs, path):
            payload = _encode_path(path) + b"\0" + _read_file(new_fs, path)
            records.append((OP_WRITE, payload))
            touched.add(path)

    # Create any directories still missing after file writes.
    for path in sorted(new_dirs - old_dirs):
        records.append((OP_MAKEDIRS, _encode_path(path)))
        touched.add(path)

    return records, touched


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def _apply_operations(fs, operations) -> None:
    """Apply a list of ``(op_type, payload)`` tuples to a live filesystem.

    Every operation is idempotent, so replay is safe to restart after a crash
    that interrupted a previous replay attempt.
    """
    for op_type, payload in operations:
        if op_type == OP_MAKEDIRS:
            path = _decode_path(payload)
            fs.makedirs(path, recreate=True)
        elif op_type == OP_REMOVETREE:
            path = _decode_path(payload)
            if fs.exists(path):
                fs.removetree(path)
        elif op_type == OP_REMOVE:
            path = _decode_path(payload)
            if fs.exists(path):
                fs.remove(path)
        elif op_type == OP_WRITE:
            sep = payload.index(b"\0")
            path = _decode_path(payload[:sep])
            data = payload[sep + 1:]
            parent = posixpath.dirname(path)
            if parent and not fs.exists(parent):
                fs.makedirs(parent, recreate=True)
            fs.create(path, wipe=True)
            with fs.openbin(path, "wb") as handle:
                handle.write(data)
        else:
            raise TransactionError(f"Unknown transaction operation "
                                   f"type {op_type}.", errno=errno.EINVAL)


def _replay_records(fs, blob: bytes) -> None:
    """Unframe journal bytes and apply the contained operations."""
    _apply_operations(fs, list(_unpack_records(blob)))


# ---------------------------------------------------------------------------
# Mount-time recovery
# ---------------------------------------------------------------------------

def _snapshot_stream(pf) -> BytesIO:
    """Capture the whole backing stream of ``pf`` in memory."""
    fp = pf._PyFat__fp
    with pf._PyFat__lock:
        position = fp.tell()
        fp.seek(pf._PyFat__fp_offset)
        data = fp.read()
        fp.seek(position)
    return BytesIO(data)


def _write_back_stream(pf, image: BytesIO) -> None:
    """Overwrite the backing volume with an in-memory image."""
    fp = pf._PyFat__fp
    image.seek(0)
    data = image.read()
    with pf._PyFat__lock:
        fp.seek(pf._PyFat__fp_offset)
        fp.write(data)
        fp.truncate(pf._PyFat__fp_offset + len(data))


def _reload_volume_state(pf) -> None:
    """Re-parse FAT and root directory from the current backing stream."""
    pf._parse_fat()
    pf.parse_root_dir()


def _open_scratch(pf):
    """Open an independent in-memory copy of the current volume.

    Recovery is inhibited for the scratch mount through a thread-local flag,
    otherwise it would try to recover the very journal being processed.
    """
    image = _snapshot_stream(pf)
    setattr(_recovery_inhibited, "flag", True)
    try:
        scratch = PyFatBytesIOFS(image, encoding=pf.encoding,
                                 offset=0, lazy_load=pf.lazy_load, utc=False)
    finally:
        setattr(_recovery_inhibited, "flag", False)
    return scratch.fs, scratch


def _recover_locked(pf) -> None:
    """Recovery logic, run while holding the global commit lock."""
    anchor = Anchor.parse(_read_boot_sector(pf))
    if anchor is not None and \
            anchor.state == ANCHOR_STATE_DEFRAG and anchor.journal_cluster:
        from pyfatfs.Defragment import recover_defrag_anchor
        recover_defrag_anchor(pf, anchor)
        return

    if anchor is None or not anchor.is_active():
        # No transaction metadata linked.  Nothing can be partially visible
        # through a journal, but reclaim any orphaned metadata left behind by
        # a crash before the anchor was written.
        _reclaim_orphan_metadata(pf, [])
        return

    journal_blob = None
    superblock = None
    committed = False
    new_generation = anchor.generation

    if anchor.superblock_cluster:
        try:
            superblock = Superblock.unpack(
                _read_chain(pf, anchor.superblock_cluster))
        except TransactionError:
            superblock = None

    if anchor.journal_cluster:
        try:
            journal_blob = _read_chain(pf, anchor.journal_cluster)
            state, _base_gen, new_generation = struct.unpack(
                JOURNAL_HEADER_LAYOUT,
                journal_blob[:JOURNAL_HEADER_SIZE])
            committed = state == JOURNAL_STATE_COMMITTED
        except (TransactionError, struct.error):
            journal_blob = None
            committed = False

    if committed and journal_blob is not None:
        _recover_committed(pf, anchor, journal_blob, superblock,
                           new_generation)
    else:
        # Unconfirmed / torn / garbage journal: nothing of it may become
        # visible.  Release its clusters, keep (or rebuild) the superblock.
        _recover_aborted(pf, anchor, superblock)


def _recover_committed(pf, anchor, journal_blob, superblock,
                       new_generation) -> None:
    """Replay a committed journal and retire it safely."""
    records = journal_blob[JOURNAL_HEADER_SIZE:]

    # Replay onto an isolated in-memory copy first so a failure while
    # replaying cannot leave the live volume half-modified.
    scratch_pf, scratch_fs = _open_scratch(pf)
    try:
        _replay_records(scratch_fs, records)
        image = _snapshot_stream(scratch_pf)
    finally:
        scratch_fs.close()

    journal_cluster = anchor.journal_cluster
    sb_cluster = anchor.superblock_cluster

    # Publish the recovered image.  The anchor still points at the journal,
    # so a crash anywhere below simply restarts the replay on next mount.
    _write_back_stream(pf, image)
    _reload_volume_state(pf)
    _fsync(pf)
    _crash("after_replay_writeback")

    # The journal is fully applied; free it and publish a clean anchor that
    # keeps the superblock (generation history) reachable.
    _free_chain(pf, journal_cluster)
    if superblock is None:
        superblock = Superblock(generation=new_generation)
    elif superblock.generation < new_generation:
        superblock.generation = new_generation
    clean_anchor = Anchor(state=ANCHOR_STATE_CLEAN,
                          generation=new_generation,
                          journal_cluster=0,
                          superblock_cluster=sb_cluster)
    _write_anchor(pf, clean_anchor)
    _crash("after_replay_anchor_clean")
    _fsync(pf)

    # Reclaim anything orphaned before this journal was linked.
    _reclaim_orphan_metadata(pf, [sb_cluster])


def _recover_aborted(pf, anchor, superblock) -> None:
    """Discard an unconfirmed journal without touching user data."""
    if anchor.journal_cluster:
        _free_chain(pf, anchor.journal_cluster)
    pf.flush_fat()

    if anchor.superblock_cluster and superblock is not None:
        # Keep the OCC history; just detach the dead journal.
        clean_anchor = Anchor(state=ANCHOR_STATE_CLEAN,
                              generation=anchor.generation,
                              journal_cluster=0,
                              superblock_cluster=anchor.superblock_cluster)
        _write_anchor(pf, clean_anchor)
        _reclaim_orphan_metadata(
            pf, [anchor.superblock_cluster])
    else:
        if anchor.superblock_cluster:
            _free_chain(pf, anchor.superblock_cluster)
        pf.flush_fat()
        _clear_anchor_bytes(pf)
        _reclaim_orphan_metadata(pf, [])
    _fsync(pf)


def recover_on_open(pf) -> None:
    """Run crash recovery once after a writable volume has been parsed."""
    if pf.is_read_only or pf._PyFat__fp_offset != 0:
        return
    if getattr(_recovery_inhibited, "flag", False):
        return
    with _COMMIT_LOCK:
        _recover_locked(pf)


def load_superblock(pf) -> Superblock:
    """Load the persisted superblock, or return a fresh empty one."""
    anchor = Anchor.parse(_read_boot_sector(pf))
    if anchor is not None and anchor.superblock_cluster:
        try:
            sb = Superblock.unpack(
                _read_chain(pf, anchor.superblock_cluster))
            if anchor.generation > sb.generation:
                sb.generation = anchor.generation
            return sb
        except TransactionError:
            pass
    generation = anchor.generation if anchor is not None else 0
    return Superblock(generation=generation)


def _paths_overlap(a: set, b: set) -> bool:
    """Return whether two touched-path sets conflict.

    Two sets conflict when any path is equal to, or contained in, a path of
    the other set (e.g. ``/a`` and ``/a/b``).
    """
    for left in a:
        for right in b:
            if left == right or left.startswith(right + "/") or \
                    right.startswith(left + "/"):
                return True
    return False


# ---------------------------------------------------------------------------
# Public transaction API
# ---------------------------------------------------------------------------

class Transaction:
    """An atomic, recoverable group of file modifications.

    Instances are created through :meth:`PyFatFS.transaction` and behave like
    a context manager.  The object exposes the regular :class:`fs.base.FS`
    operations on a private snapshot; nothing staged here is visible to other
    readers until :meth:`commit` succeeds, and :meth:`rollback` (or simply
    leaving the context without committing) discards all staged changes.
    """

    def __init__(self, owner_fs):
        """Open a transaction against the given :class:`PyFatFS` volume."""
        self._owner = owner_fs
        self._pf = owner_fs.fs
        if self._pf.is_read_only:
            raise TransactionError("Cannot open a transaction on a "
                                   "read-only filesystem.",
                                   errno=errno.EROFS)
        if self._pf._PyFat__fp_offset != 0:
            raise TransactionError("Transactions are only supported for "
                                   "full-volume images (offset=0).",
                                   errno=errno.EINVAL)
        self._shadow = None
        self._base_image = None
        self._base_generation = 0
        self._superblock = None
        self._closed = False
        self._committed = False
        self._begin()

    def _begin(self) -> None:
        with _COMMIT_LOCK:
            anchor = Anchor.parse(_read_boot_sector(self._pf))
            if anchor is not None and anchor.state in (
                    ANCHOR_STATE_COMMITTED, ANCHOR_STATE_DEFRAG) and \
                    anchor.journal_cluster:
                # A committed journal/plan must have been replayed at open;
                # refuse rather than stacking work on an unrecovered volume.
                raise TransactionError(
                    "Volume has an unreplayed transaction journal or "
                    "defragmentation plan; reopen the volume to run "
                    "recovery first.", errno=errno.EBUSY)
            self._superblock = load_superblock(self._pf)
            self._base_generation = self._superblock.generation
            self._base_image = _snapshot_stream(self._pf)
            setattr(_recovery_inhibited, "flag", True)
            try:
                self._shadow = PyFatBytesIOFS(
                    BytesIO(self._base_image.getvalue()),
                    encoding=self._pf.encoding,
                    lazy_load=self._pf.lazy_load, utc=False)
            finally:
                setattr(_recovery_inhibited, "flag", False)

    # -- FS-like passthrough API -------------------------------------------

    @property
    def fs(self):
        """The private, writable snapshot used to stage changes."""
        if self._closed:
            raise TransactionError("Transaction has already been closed.")
        return self._shadow

    def writefile(self, path: str, data) -> None:
        """Stage creation or full replacement of a file."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        parent = posixpath.dirname(path)
        if parent and not self._shadow.exists(parent):
            self._shadow.makedirs(parent, recreate=True)
        self._shadow.create(path, wipe=True)
        with self._shadow.openbin(path, "wb") as handle:
            handle.write(data)

    def remove(self, path: str) -> None:
        """Stage removal of a single file."""
        self._shadow.remove(path)

    def removetree(self, path: str) -> None:
        """Stage recursive removal of a directory tree."""
        self._shadow.removetree(path)

    def makedirs(self, path: str) -> None:
        """Stage creation of a directory (including parents)."""
        self._shadow.makedirs(path, recreate=True)

    # -- Commit / rollback --------------------------------------------------

    def _check_conflict(self, touched) -> None:
        """Raise if a committed generation overlaps this transaction."""
        base = self._base_generation
        for generation, paths in self._superblock.history.items():
            if generation <= base:
                continue
            if _paths_overlap(set(paths), touched):
                raise TransactionConflictError(
                    "Transaction conflicts with generation %d already "
                    "committed on the volume; re-open a transaction and "
                    "re-apply the changes." % generation,
                    errno=errno.EEXIST)

    def commit(self) -> int:
        """Atomically publish all staged changes.

        :returns: The new, monotonically increasing volume generation.
        :raises TransactionConflictError: Another transaction committed an
                 overlapping path first.
        """
        if self._closed:
            raise TransactionError("Transaction has already been closed.")
        if self._committed:
            return self._superblock.generation

        with _COMMIT_LOCK:
            # Re-load committed state in case another committer ran first.
            self._superblock = load_superblock(self._pf)
            current_generation = self._superblock.generation

            setattr(_recovery_inhibited, "flag", True)
            try:
                base_fs = PyFatBytesIOFS(
                    BytesIO(self._base_image.getvalue()),
                    encoding=self._pf.encoding,
                    lazy_load=self._pf.lazy_load, utc=False)
            finally:
                setattr(_recovery_inhibited, "flag", False)
            try:
                records, touched = diff_filesystems(base_fs, self._shadow)
            finally:
                base_fs.close()

            if not records:
                # Nothing to do: just close the shadow.
                self._committed = True
                self._close_shadow()
                return current_generation

            self._check_conflict(touched)

            new_generation = current_generation + 1
            self._superblock.generation = new_generation
            self._superblock.remember(new_generation, touched)

            # Build the journal payload: header + framed records.
            journal = struct.pack(JOURNAL_HEADER_LAYOUT,
                                  JOURNAL_STATE_COMMITTED,
                                  self._base_generation, new_generation)
            for op_type, payload in records:
                journal += _pack_record(op_type, payload)

            # 1. Persist journal + superblock in free clusters.  They are
            #    unreachable until the anchor lands, so a crash here leaves
            #    only orphaned, reclaimed clusters and the old volume state.
            journal_cluster = _allocate_metadata_chain(
                self._pf, journal, META_TYPE_JOURNAL)
            _crash("after_journal_write")
            sb_cluster = _allocate_metadata_chain(
                self._pf, self._superblock.pack(), META_TYPE_SUPERBLOCK)
            _crash("after_superblock_write")

            # 2. Publish the anchor *before* touching any live file data.
            #    From this instant the journal is the committed source of
            #    truth: a crash while applying the operations below makes the
            #    next mount replay the journal forward instead of exposing a
            #    half-modified volume.  The exclusive write lock keeps every
            #    in-process reader out for the whole publish window.
            anchor = Anchor(state=ANCHOR_STATE_COMMITTED,
                            generation=new_generation,
                            journal_cluster=journal_cluster,
                            superblock_cluster=sb_cluster)
            with self._pf.rw_lock.write_lock():
                _write_anchor(self._pf, anchor)
                _crash("after_anchor_commit")

                # 3. Apply the logical operations to the live volume.  Any
                #    failure here is recoverable: the anchor still links the
                #    fully checksummed journal.
                _apply_operations(self._owner, records)
                _fsync(self._pf)
                _crash("after_replay_live")

                # 4. Retire the journal while keeping the superblock linked.
                #    A crash in here re-enters recovery on the next open,
                #    which idempotently replays and then cleans up.
                _free_chain(self._pf, journal_cluster)
                clean_anchor = Anchor(state=ANCHOR_STATE_CLEAN,
                                      generation=new_generation,
                                      journal_cluster=0,
                                      superblock_cluster=sb_cluster)
                _write_anchor(self._pf, clean_anchor)
                _crash("after_anchor_clean_commit")
                _reclaim_orphan_metadata(self._pf, [sb_cluster])
                _fsync(self._pf)

            self._committed = True
            self._close_shadow()
            return new_generation

    def rollback(self) -> None:
        """Discard every staged change; the volume remains untouched."""
        if not self._closed and not self._committed:
            self._close_shadow()

    def _close_shadow(self) -> None:
        if self._shadow is not None:
            try:
                self._shadow.close()
            except PyFATException:
                pass
            self._shadow = None
            self._closed = True

    # -- Context manager ----------------------------------------------------

    def __enter__(self):
        """Return the transaction itself as the context variable."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Roll back uncommitted work; never swallow exceptions."""
        if not self._committed:
            self.rollback()
        else:
            self._close_shadow()
        return False
