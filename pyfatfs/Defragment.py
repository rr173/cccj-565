# -*- coding: utf-8 -*-

"""Online contiguous relocation of one ordinary FAT file.

The public entry point is :func:`defragment_file`, exposed as
:meth:`pyfatfs.PyFatFS.PyFatFS.defragment_file`.

The implementation uses the same checksummed anchor/metadata-cluster recovery
protocol as :mod:`pyfatfs.Transaction`, but records a compact defragmentation
plan in a dedicated metadata chain.  The plan is made reachable by the boot
sector anchor only after the complete plan has been persisted.  The actual
cluster copy and directory-entry switch are idempotent, so a crash at any
point is reconciled on the next writable open:

* before the anchor is linked, the old allocation remains authoritative and
  any reserved destination run is reclaimed as an orphan;
* after the anchor is linked, recovery completes the same plan;
* once the directory entry points at the contiguous run, replaying the plan
  only releases the previous chain and performs cleanup.
"""

import errno
import struct

from pyfatfs._exceptions import DefragmentationError, PyFATException
from pyfatfs.FSInfo import FSInfo


#: Plan format version.
PLAN_VERSION = 1
#: Magic at the start of a serialized defragmentation plan.
PLAN_MAGIC = b"DFP1"
#: Header: magic, version, path length, file size, cluster count, old first,
#: new first and old-chain length.
PLAN_HEADER_LAYOUT = "<4sHIIIIII"
PLAN_HEADER_SIZE = struct.calcsize(PLAN_HEADER_LAYOUT)


class DefragmentPlan:
    """The immutable relocation plan persisted in a metadata chain."""

    def __init__(self, path, file_size, cluster_count, old_chain,
                 new_chain, moved=True):
        """Create a plan with the source chain and contiguous destination."""
        self.path = path
        self.file_size = int(file_size)
        self.cluster_count = int(cluster_count)
        self.old_chain = [int(c) for c in old_chain]
        self.new_chain = [int(c) for c in new_chain]
        self.old_first = self.old_chain[0] if self.old_chain else 0
        self.new_start = self.new_chain[0] if self.new_chain else 0
        self.moved = bool(moved)


def _transaction_module():
    """Import Transaction lazily to keep module import cycles simple."""
    from pyfatfs import Transaction as Tx
    return Tx


def _is_fat32(pf) -> bool:
    return getattr(pf, "fat_type", None) == pf.FAT_TYPE_FAT32


def maximum_data_cluster(pf) -> int:
    """Return the highest valid data cluster number implied by the BPB."""
    sectors_per_cluster = pf.bpb_header["BPB_SecPerClus"]
    total_sectors = pf._get_total_sectors()
    data_sectors = total_sectors - pf.first_data_sector
    # Data clusters are numbered 2..(1 + data_sectors / spc).
    return 1 + (data_sectors // sectors_per_cluster)


def cluster_count_for_size(pf, size: int) -> int:
    """Return the number of clusters occupied by a file of ``size`` bytes."""
    if size <= 0:
        return 0
    return (int(size) + pf.bytes_per_cluster - 1) // pf.bytes_per_cluster


def refresh_fsinfo(pf) -> None:
    """Rewrite the FAT32 FSInfo free-count hint from the authoritative FAT.

    pyfatfs's ordinary allocation paths do not maintain FSInfo; a defragment
    changes many allocations and is a natural point to publish an accurate
    hint.  The FAT remains the source of truth and drivers tolerate a stale
    FSInfo, but updating it keeps third-party FAT checkers quiet.
    """
    if not _is_fat32(pf) or "BPB_FSInfo" not in pf.bpb_header:
        return

    values = pf.FAT_CLUSTER_VALUES[pf.fat_type]
    min_cluster = values["MIN_DATA_CLUSTER"]
    max_cluster = maximum_data_cluster(pf)
    free_value = values["FREE_CLUSTER"]

    free_count = 0
    next_free = 0xFFFFFFFF
    for cluster in range(min_cluster, max_cluster + 1):
        if pf.fat[cluster] == free_value:
            free_count += 1
            if next_free == 0xFFFFFFFF:
                next_free = cluster

    fsinfo_blob = bytes(FSInfo(free_count=free_count, next_free=next_free))
    sector_size = pf.bpb_header["BPB_BytsPerSec"]
    fsinfo_sector = pf.bpb_header["BPB_FSInfo"]
    addresses = [fsinfo_sector * sector_size]
    backup_boot_sector = pf.bpb_header.get("BPB_BkBootSec")
    if backup_boot_sector:
        addresses.append(
            (backup_boot_sector + fsinfo_sector) * sector_size)

    Tx = _transaction_module()
    with pf._PyFat__lock:
        for address in addresses:
            pf._PyFat__seek(address)
            pf._PyFat__fp.write(fsinfo_blob)
    Tx._fsync(pf)


def chain_is_contiguous(chain, count: int) -> bool:
    """Return whether chain has exactly ``count`` consecutive clusters."""
    if len(chain) != count or count <= 0:
        return False
    return all(chain[i + 1] == chain[i] + 1
               for i in range(count - 1))


def find_contiguous_free_run(pf, count: int):
    """Find the first free run of ``count`` consecutive data clusters.

    Returns a list of cluster numbers, or ``None`` when no such run exists.
    """
    if count <= 0:
        return []

    values = pf.FAT_CLUSTER_VALUES[pf.fat_type]
    min_cluster = values["MIN_DATA_CLUSTER"]
    max_cluster = min(values["MAX_DATA_CLUSTER"],
                      len(pf.fat) - 1,
                      maximum_data_cluster(pf))
    free_value = values["FREE_CLUSTER"]

    run_start = None
    run_length = 0
    for cluster in range(min_cluster, max_cluster + 1):
        if pf.fat[cluster] == free_value:
            if run_length == 0:
                run_start = cluster
            run_length += 1
            if run_length >= count:
                return list(range(run_start, run_start + count))
        else:
            run_start = None
            run_length = 0
    return None


def largest_free_run(pf) -> int:
    """Return the length of the largest contiguous free cluster run."""
    values = pf.FAT_CLUSTER_VALUES[pf.fat_type]
    min_cluster = values["MIN_DATA_CLUSTER"]
    max_cluster = min(values["MAX_DATA_CLUSTER"],
                      len(pf.fat) - 1,
                      maximum_data_cluster(pf))
    free_value = values["FREE_CLUSTER"]

    largest = 0
    current = 0
    for cluster in range(min_cluster, max_cluster + 1):
        if pf.fat[cluster] == free_value:
            current += 1
            largest = max(largest, current)
        else:
            current = 0
    return largest


def make_plan(pf, path: str, entry) -> DefragmentPlan:
    """Validate ``entry`` and build a relocation plan without mutating it."""
    if entry.is_directory() or entry.is_special():
        raise DefragmentationError(
            f"Cannot defragment '{path}': it is not a regular file.",
            errno=errno.EISDIR)
    if entry.is_volume_id():
        raise DefragmentationError(
            f"Cannot defragment volume label '{path}'.",
            errno=errno.EINVAL)

    size = entry.filesize
    count = cluster_count_for_size(pf, size)
    if count == 0:
        return DefragmentPlan(path, size, 0, [], [], moved=False)

    first_cluster = entry.get_cluster()
    if first_cluster < pf.FAT_CLUSTER_VALUES[pf.fat_type][
            "MIN_DATA_CLUSTER"]:
        raise DefragmentationError(
            f"File '{path}' has no valid first cluster.",
            errno=errno.EIO)

    try:
        old_chain = list(pf.get_cluster_chain(first_cluster))
    except PyFATException as exc:
        raise DefragmentationError(
            f"Cannot read the cluster chain of '{path}': {exc}",
            errno=errno.EIO) from exc

    if len(old_chain) != count:
        raise DefragmentationError(
            f"File '{path}' cluster chain has {len(old_chain)} clusters "
            f"but its size requires {count}.",
            errno=errno.EIO)

    if chain_is_contiguous(old_chain, count):
        return DefragmentPlan(
            path, size, count, old_chain, old_chain, moved=False)

    new_chain = find_contiguous_free_run(pf, count)
    if new_chain is None:
        largest = largest_free_run(pf)
        raise DefragmentationError(
            f"Not enough contiguous free clusters to defragment '{path}': "
            f"need {count} clusters ({count * pf.bytes_per_cluster} bytes), "
            f"largest free run is {largest} clusters "
            f"({largest * pf.bytes_per_cluster} bytes).",
            errno=errno.ENOSPC)

    return DefragmentPlan(path, size, count, old_chain, new_chain, moved=True)


def encode_plan(plan: DefragmentPlan) -> bytes:
    """Serialize a plan into a checksummed-record-independent byte string."""
    path_bytes = plan.path.encode("utf-8")
    header = struct.pack(
        PLAN_HEADER_LAYOUT, PLAN_MAGIC, PLAN_VERSION, len(path_bytes),
        plan.file_size, plan.cluster_count, plan.old_first,
        plan.new_start, len(plan.old_chain))
    old_chain = b"".join(struct.pack("<I", cluster)
                         for cluster in plan.old_chain)
    return header + path_bytes + old_chain


def decode_plan(blob: bytes) -> DefragmentPlan:
    """Decode a plan produced by :func:`encode_plan`."""
    if len(blob) < PLAN_HEADER_SIZE:
        raise DefragmentationError("Truncated defragmentation plan.",
                                   errno=errno.EIO)

    magic, version, path_len, file_size, count, old_first, new_start, \
        old_count = struct.unpack(PLAN_HEADER_LAYOUT,
                                  blob[:PLAN_HEADER_SIZE])
    if magic != PLAN_MAGIC or version != PLAN_VERSION:
        raise DefragmentationError("Invalid defragmentation plan header.",
                                   errno=errno.EIO)

    offset = PLAN_HEADER_SIZE
    if offset + path_len > len(blob):
        raise DefragmentationError("Truncated defragmentation plan path.",
                                   errno=errno.EIO)
    path = blob[offset:offset + path_len].decode("utf-8")
    offset += path_len

    chain_bytes = old_count * 4
    if offset + chain_bytes > len(blob):
        raise DefragmentationError("Truncated defragmentation plan chain.",
                                   errno=errno.EIO)
    old_chain = list(struct.unpack(
        f"<{old_count}I", blob[offset:offset + chain_bytes])) \
        if old_count else []

    new_chain = list(range(new_start, new_start + count)) if count else []
    if old_first and old_chain and old_chain[0] != old_first:
        raise DefragmentationError("Defragmentation plan old-chain mismatch.",
                                   errno=errno.EIO)
    return DefragmentPlan(path, file_size, count, old_chain, new_chain,
                          moved=True)


def _eoc_max(pf) -> int:
    return pf.FAT_CLUSTER_VALUES[pf.fat_type]["END_OF_CLUSTER_MAX"]


def _ensure_new_chain_links(pf, plan: DefragmentPlan) -> None:
    """Mark the destination run as one contiguous FAT chain."""
    free_value = pf.FAT_CLUSTER_VALUES[pf.fat_type]["FREE_CLUSTER"]
    eoc = _eoc_max(pf)

    for index, cluster in enumerate(plan.new_chain):
        wanted = plan.new_chain[index + 1] \
            if index + 1 < len(plan.new_chain) else eoc
        current = pf.fat[cluster]
        if current != free_value and current != wanted:
            raise DefragmentationError(
                f"Destination cluster {cluster} is already allocated to "
                f"another chain (FAT entry {current:#x}).",
                errno=errno.EIO)
        pf.fat[cluster] = wanted


def _copy_plan_data(pf, plan: DefragmentPlan) -> None:
    """Copy logical file clusters from the old chain to the new run."""
    cluster_size = pf.bytes_per_cluster
    Tx = _transaction_module()

    for index, source_cluster in enumerate(plan.old_chain):
        destination_cluster = plan.new_chain[index]
        data = pf.read_cluster_contents(source_cluster)
        if len(data) != cluster_size:
            raise DefragmentationError(
                f"Short read of source cluster {source_cluster}: "
                f"{len(data)} bytes.", errno=errno.EIO)

        address = pf.get_data_cluster_address(destination_cluster)
        with pf._PyFat__lock:
            pf._PyFat__seek(address)
            pf._PyFat__fp.write(data)

        # Read back through the same engine to catch a failed/short write
        # before the directory entry is published.
        verify = pf.read_cluster_contents(destination_cluster)
        if verify != data:
            raise DefragmentationError(
                f"Verification failed while copying cluster {index}.",
                errno=errno.EIO)

    Tx._fsync(pf)


def _publish_directory_entry(pf, plan: DefragmentPlan) -> None:
    """Point the target directory entry at the new contiguous first cluster."""
    entry = pf.root_dir.get_entry(plan.path)
    if entry.get_cluster() == plan.new_start:
        return

    entry.set_cluster(plan.new_start)
    parent = entry.get_parent_dir()
    pf.update_directory_entry(parent)
    pf.flush_fat()
    _transaction_module()._fsync(pf)


def _release_old_chain(pf, plan: DefragmentPlan) -> None:
    """Return the plan's original clusters to the free pool."""
    free_value = pf.FAT_CLUSTER_VALUES[pf.fat_type]["FREE_CLUSTER"]
    changed = False
    new_set = set(plan.new_chain)

    for cluster in plan.old_chain:
        if cluster in new_set:
            continue
        if 0 < cluster < len(pf.fat) and pf.fat[cluster] != free_value:
            pf.fat[cluster] = free_value
            changed = True

    if changed:
        pf.first_free_cluster = min(
            pf.first_free_cluster, min(plan.old_chain))
        pf.flush_fat()
        _transaction_module()._fsync(pf)
    else:
        # Ensure stream cursors observe the completed layout even if no FAT
        # flush was needed on an idempotent recovery replay.
        pf.cluster_layout_version += 1


def apply_plan(pf, plan: DefragmentPlan) -> dict:
    """Apply a plan to a live engine, reconciling interrupted replays.

    The function is idempotent: if the directory entry already names the
    contiguous destination, the copy/publication steps are skipped and the old
    chain is released.
    """
    entry = pf.root_dir.get_entry(plan.path)
    if entry.is_directory() or entry.is_special():
        raise DefragmentationError(
            f"Defragmentation target '{plan.path}' is no longer a file.",
            errno=errno.EISDIR)

    current_first = entry.get_cluster()
    destination_ready = (
        plan.cluster_count > 0 and
        current_first == plan.new_start and
        all(pf.fat[cluster] == (plan.new_chain[i + 1]
                                if i + 1 < len(plan.new_chain)
                                else _eoc_max(pf))
            for i, cluster in enumerate(plan.new_chain))
    )

    if plan.cluster_count > 0 and not destination_ready:
        _ensure_new_chain_links(pf, plan)
        _copy_plan_data(pf, plan)
        _publish_directory_entry(pf, plan)
    elif plan.cluster_count > 0:
        # The switch was already published; make sure the FAT run links are
        # complete before releasing the previous allocation.
        _ensure_new_chain_links(pf, plan)
        pf.flush_fat()

    _release_old_chain(pf, plan)
    pf.cluster_layout_version += 1
    return result_for_plan(plan, moved=True)


def result_for_plan(plan: DefragmentPlan, moved: bool = None) -> dict:
    """Build the public result mapping."""
    if moved is None:
        moved = plan.moved
    return {
        "path": plan.path,
        "moved": moved,
        "contiguous": True,
        "file_size": plan.file_size,
        "cluster_count": plan.cluster_count,
        "old_first_cluster": plan.old_first,
        "first_cluster": plan.new_start if moved else plan.old_first,
        "old_chain": list(plan.old_chain),
        "cluster_chain": list(plan.new_chain if moved else plan.old_chain),
    }


def defragment_file(fs, path: str) -> dict:
    """Defragment ``path`` on a writable :class:`PyFatFS` instance."""
    Tx = _transaction_module()
    pf = getattr(fs, "fs", fs)

    if getattr(pf, "is_read_only", True):
        raise PyFATException("Filesystem has been opened read-only; not able "
                             "to defragment a file.", errno=errno.EROFS)
    if getattr(pf, "_PyFat__fp_offset", 0) != 0:
        raise PyFATException("Defragmentation is only supported for "
                             "full-volume images (offset=0).",
                             errno=errno.EINVAL)
    if not _is_fat32(pf):
        raise PyFATException("Online defragmentation is only supported on "
                             "FAT32 volumes.", errno=errno.EINVAL)

    if hasattr(fs, "validatepath"):
        path = fs.validatepath(path)
    path = str(path)

    with Tx._COMMIT_LOCK:
        anchor = Tx.Anchor.parse(Tx._read_boot_sector(pf))
        if anchor is not None and \
                anchor.state == Tx.ANCHOR_STATE_COMMITTED and \
                anchor.journal_cluster:
            raise Tx.TransactionError(
                "Volume has an unreplayed transaction journal; reopen the "
                "volume to run recovery first.", errno=errno.EBUSY)

        if anchor is not None and \
                anchor.state == Tx.ANCHOR_STATE_DEFRAG and \
                anchor.journal_cluster:
            # A crash injection or failed in-process attempt can leave the
            # defrag anchor.  Converge it before starting another operation.
            recover_defrag_anchor(pf, anchor)
            anchor = Tx.Anchor.parse(Tx._read_boot_sector(pf))

        with pf.rw_lock.write_lock():
            if hasattr(fs, "_get_dir_entry"):
                entry = fs._get_dir_entry(path)
            else:
                entry = pf.root_dir.get_entry(path)

            plan = make_plan(pf, path, entry)
            if plan is None or not plan.moved:
                if plan is None:
                    plan = DefragmentPlan(path, entry.filesize, 0, [], [],
                                          moved=False)
                return result_for_plan(plan, moved=False)

            # Claim the chosen run in the in-memory FAT before allocating the
            # small plan metadata chain, so metadata allocation cannot consume
            # part of the destination.
            _ensure_new_chain_links(pf, plan)

            plan_blob = encode_plan(plan)
            plan_cluster = Tx._allocate_metadata_chain(
                pf, plan_blob, Tx.META_TYPE_DEFRAG_PLAN)
            Tx._crash("after_defrag_plan_write")

            superblock_cluster = anchor.superblock_cluster \
                if anchor is not None else 0
            defrag_anchor = Tx.Anchor(
                state=Tx.ANCHOR_STATE_DEFRAG,
                generation=anchor.generation if anchor is not None else 0,
                journal_cluster=plan_cluster,
                superblock_cluster=superblock_cluster)
            Tx._write_anchor(pf, defrag_anchor)
            Tx._crash("after_defrag_anchor")

            apply_plan(pf, plan)
            Tx._crash("after_defrag_apply")

            # The relocation is published and old clusters are free.  Retire
            # the plan chain and write a clean anchor while retaining the
            # transaction superblock's OCC history when present.
            Tx._free_chain(pf, plan_cluster)
            clean_state = Tx.ANCHOR_STATE_CLEAN \
                if superblock_cluster else Tx.ANCHOR_STATE_CLEAR
            clean_anchor = Tx.Anchor(
                state=clean_state,
                generation=defrag_anchor.generation,
                journal_cluster=0,
                superblock_cluster=superblock_cluster)
            Tx._write_anchor(pf, clean_anchor)
            Tx._crash("after_defrag_anchor_clean")

            Tx._reclaim_orphan_metadata(
                pf, [superblock_cluster] if superblock_cluster else [])
            refresh_fsinfo(pf)
            Tx._fsync(pf)
            pf.cluster_layout_version += 1

            return result_for_plan(plan, moved=True)


def recover_defrag_anchor(pf, anchor) -> None:
    """Recover a volume whose boot anchor points at a defrag plan."""
    Tx = _transaction_module()

    plan = None
    if anchor.journal_cluster:
        try:
            plan_blob = Tx._read_chain(pf, anchor.journal_cluster)
            plan = decode_plan(plan_blob)
        except (DefragmentationError, PyFATException, struct.error):
            plan = None

    if plan is None:
        # The plan itself is unreadable/corrupt.  Treat the anchor as an
        # unconfirmed metadata reference and release its chain.
        superblock = None
        if anchor.superblock_cluster:
            try:
                superblock = Tx.Superblock.unpack(
                    Tx._read_chain(pf, anchor.superblock_cluster))
            except Tx.TransactionError:
                superblock = None
        Tx._recover_aborted(pf, anchor, superblock)
        return

    with pf.rw_lock.write_lock():
        apply_plan(pf, plan)
        Tx._crash("after_defrag_recovery_apply")

    if anchor.journal_cluster:
        Tx._free_chain(pf, anchor.journal_cluster)

    superblock_cluster = anchor.superblock_cluster or 0
    clean_state = Tx.ANCHOR_STATE_CLEAN \
        if superblock_cluster else Tx.ANCHOR_STATE_CLEAR
    clean_anchor = Tx.Anchor(
        state=clean_state, generation=anchor.generation,
        journal_cluster=0, superblock_cluster=superblock_cluster)
    Tx._write_anchor(pf, clean_anchor)
    Tx._crash("after_defrag_recovery_anchor_clean")
    Tx._reclaim_orphan_metadata(
        pf, [superblock_cluster] if superblock_cluster else [])
    refresh_fsinfo(pf)
    Tx._fsync(pf)


def reclaim_orphan_defrag_reservations(pf, linked_clusters) -> None:
    """Release destination runs from plans never linked by the anchor.

    A crash between persisting the plan metadata and writing the anchor can
    leave both the plan chain and its reserved destination run allocated.  The
    ordinary metadata orphan scan releases the PXJM plan clusters; this helper
    first decodes those plans and releases the data run they reserved.
    """
    Tx = _transaction_module()
    linked = {int(c) for c in (linked_clusters or []) if c}
    values = pf.FAT_CLUSTER_VALUES[pf.fat_type]
    min_cluster = values["MIN_DATA_CLUSTER"]
    max_cluster = min(values["MAX_DATA_CLUSTER"],
                      len(pf.fat) - 1,
                      maximum_data_cluster(pf))
    free_value = values["FREE_CLUSTER"]

    released = []
    for cluster in range(min_cluster, max_cluster + 1):
        if pf.fat[cluster] == free_value:
            continue
        try:
            address = pf.get_data_cluster_address(cluster)
            with pf._PyFat__lock:
                pf._PyFat__seek(address)
                header = pf._PyFat__fp.read(Tx.META_HEADER_SIZE)
            if len(header) < Tx.META_HEADER_SIZE or \
                    header[:4] != Tx.META_MAGIC:
                continue
            _magic, meta_type, _next, _length = struct.unpack(
                Tx.META_HEADER_LAYOUT, header)
            if meta_type != Tx.META_TYPE_DEFRAG_PLAN:
                continue

            try:
                plan = decode_plan(Tx._read_chain(pf, cluster))
            except (DefragmentationError, PyFATException, struct.error):
                continue

            # A linked plan is handled by the committed-defrag recovery path.
            if cluster in linked or plan.new_start in linked:
                continue

            try:
                entry = pf.root_dir.get_entry(plan.path)
                published = entry.get_cluster() == plan.new_start
            except PyFATException:
                published = False
            if published:
                # The switch was published; the plan is not an unconfirmed
                # reservation even if its anchor reference was lost.
                continue

            for destination in plan.new_chain:
                if min_cluster <= destination <= max_cluster and \
                        pf.fat[destination] != free_value:
                    pf.fat[destination] = free_value
                    released.append(destination)
        except (OSError, PyFATException):
            continue

    if released:
        pf.first_free_cluster = min(pf.first_free_cluster, min(released))
        pf.flush_fat()


def defragment(fs, path: str) -> dict:
    """Short module-level alias for :func:`defragment_file`."""
    return defragment_file(fs, path)


def defrag(fs, path: str) -> dict:
    """Short module-level alias for :func:`defragment_file`."""
    return defragment_file(fs, path)
