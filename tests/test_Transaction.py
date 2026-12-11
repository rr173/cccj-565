# -*- coding: utf-8 -*-

"""Tests for crash-safe, atomic multi-file transactions.

Covers the requirements of the recoverable multi-file update feature across
FAT12, FAT16 and FAT32:

* atomic commits that survive a reopen with the complete new file set,
* rollback and unconfirmed operations leaving no partial state,
* reader isolation while an update is in flight,
* optimistic concurrency for disjoint and conflicting paths,
* recovery after a simulated process exit (crash injection) at every internal
  commit/recovery step, including torn anchor and journal sectors,
* continued ordinary read/write behaviour and a successful follow-up update
  after recovery.
"""
import errno
import threading
from io import BytesIO
from unittest import mock

import pytest

from pyfatfs.PyFat import PyFat
from pyfatfs.PyFatFS import PyFatBytesIOFS
from pyfatfs import Transaction as Tx
from pyfatfs._exceptions import PyFATException, TransactionError, \
    TransactionConflictError


# ---------------------------------------------------------------------------
# Volume construction helpers
# ---------------------------------------------------------------------------

def _make_image(fat_type, size_mb=None):
    """Build a fresh, empty FAT image of the given type as a BytesIO."""
    pf = PyFat()
    if size_mb is None:
        size_mb = 15 if fat_type == PyFat.FAT_TYPE_FAT12 else 33
    part_sz = 1024 * 1024 * size_mb
    image = BytesIO(b'\0' * part_sz)
    pf._PyFat__fp = image
    with mock.patch('pyfatfs.PyFat.PyFat._PyFat__set_fp', mock.Mock()):
        with mock.patch('pyfatfs.PyFat.open'):
            pf.mkfs("/unused.img", fat_type=fat_type,
                    label=f"FAT{fat_type}TX", size=part_sz)
            pf.flush_fat()
    image.seek(0)
    return BytesIO(image.read())


def _open(image):
    """Open a copy of an image so the original bytes stay reusable."""
    return PyFatBytesIOFS(BytesIO(image.getvalue()), encoding='UTF-8')


def _snapshot(fs):
    """Capture the current backing bytes of an open filesystem."""
    return BytesIO(fs.fs._PyFat__fp.getvalue())


def _all_files(fs):
    found = set()
    for root, _dirs, files in fs.walk("/"):
        for info in files:
            found.add("/".join([root.rstrip("/"), info.name]).replace(
                "//", "/"))
    return found


ALL_FAT_TYPES = [PyFat.FAT_TYPE_FAT12, PyFat.FAT_TYPE_FAT16,
                 PyFat.FAT_TYPE_FAT32]


# ---------------------------------------------------------------------------
# Basic commit semantics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_commit_publishes_complete_group(fat_type):
    """A committed group is fully visible, including replaced and new files."""
    fs = _open(_make_image(fat_type))
    fs.writetext("/base.txt", "base")
    fs.writetext("/keep.txt", "keep")

    with fs.transaction() as t:
        t.writefile("/a.txt", b"alpha")
        t.writefile("/d/b.txt", b"beta")
        t.writefile("/base.txt", b"base-new")
        generation = t.commit()

    assert generation == 1
    assert fs.readtext("/a.txt") == "alpha"
    assert fs.readtext("/d/b.txt") == "beta"
    assert fs.readtext("/base.txt") == "base-new"
    assert fs.readtext("/keep.txt") == "keep"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_commit_survives_reopen(fat_type):
    """Reopening after commit yields the complete new state."""
    fs = _open(_make_image(fat_type))
    with fs.transaction() as t:
        t.writefile("/a.txt", b"alpha")
        t.writefile("/d/b.txt", b"beta")
        t.commit()
    image = _snapshot(fs)
    fs.close()

    reopened = _open(image)
    assert reopened.readtext("/a.txt") == "alpha"
    assert reopened.readtext("/d/b.txt") == "beta"
    sb = Tx.load_superblock(reopened.fs)
    assert sb.generation == 1
    assert set(sb.history[1]) == {"/a.txt", "/d/b.txt", "/d"}


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_rollback_leaves_no_trace(fat_type):
    """An uncommitted transaction changes nothing on the live volume."""
    fs = _open(_make_image(fat_type))
    fs.writetext("/base.txt", "base")

    t = fs.transaction()
    t.writefile("/ghost.txt", b"boo")
    t.makedirs("/ghostdir")
    assert t.fs.exists("/ghost.txt")
    t.rollback()

    assert not fs.exists("/ghost.txt")
    assert not fs.exists("/ghostdir")
    assert fs.readtext("/base.txt") == "base"

    image = _snapshot(fs)
    fs.close()
    reopened = _open(image)
    assert not reopened.exists("/ghost.txt")
    assert reopened.readtext("/base.txt") == "base"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_context_without_commit_auto_rolls_back(fat_type):
    """Leaving a with-block without commit() discards the staged work."""
    fs = _open(_make_image(fat_type))
    with fs.transaction() as t:
        t.writefile("/tmp.txt", b"x")
    assert not fs.exists("/tmp.txt")


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_empty_transaction_is_noop(fat_type):
    """A transaction with no staged changes commits without side effects."""
    fs = _open(_make_image(fat_type))
    before = _snapshot(fs).getvalue()
    t = fs.transaction()
    assert t.commit() == 0
    after = _snapshot(fs).getvalue()
    assert before == after


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_file_removal_and_directory_tree(fat_type):
    """Removals and directory trees round-trip through commit and reopen."""
    fs = _open(_make_image(fat_type))
    fs.writetext("/rm.txt", "gone")
    fs.makedirs("/tree/sub", recreate=True)
    fs.writetext("/tree/keep.txt", "k")
    fs.writetext("/tree/sub/deep.txt", "d")

    with fs.transaction() as t:
        t.remove("/rm.txt")
        t.removetree("/tree/sub")
        t.commit()

    assert not fs.exists("/rm.txt")
    assert not fs.exists("/tree/sub")
    assert fs.readtext("/tree/keep.txt") == "k"

    reopened = _open(_snapshot(fs))
    assert not reopened.exists("/rm.txt")
    assert not reopened.exists("/tree/sub")
    assert reopened.readtext("/tree/keep.txt") == "k"


# ---------------------------------------------------------------------------
# Reader isolation and shadow semantics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_shadow_is_isolated_from_live_volume(fat_type):
    """Staged changes are invisible until commit and see a stable snapshot."""
    fs = _open(_make_image(fat_type))
    fs.writetext("/live.txt", "live")
    t = fs.transaction()
    t.writefile("/shadow.txt", b"shadow")

    assert not fs.exists("/shadow.txt")
    assert t.fs.exists("/shadow.txt")

    # A change made directly on the live FS after the snapshot is not seen.
    fs.writetext("/late.txt", "late")
    assert not t.fs.exists("/late.txt")
    t.rollback()
    assert fs.exists("/late.txt")
    assert not fs.exists("/shadow.txt")


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_reader_never_sees_mixed_state(fat_type):
    """Concurrent readers only observe complete pre/post update states."""
    fs = _open(_make_image(fat_type))
    fs.writetext("/v.txt", "v0")
    observed = set()
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                observed.add(fs.readtext("/v.txt"))
            except Exception as ex:  # pragma: no cover - failure signal
                observed.add(f"ERROR:{type(ex).__name__}")

    thread = threading.Thread(target=reader)
    thread.start()
    for i in range(15):
        with fs.transaction() as t:
            t.writefile("/v.txt", b"v1")
            t.writefile(f"/s{i}.txt", b"x")
            t.commit()
        with fs.transaction() as t:
            t.writefile("/v.txt", b"v0")
            t.remove(f"/s{i}.txt")
            t.commit()
    stop.set()
    thread.join()

    assert observed <= {"v0", "v1"}


def test_readwrite_lock_excludes_during_write():
    """The RW lock grants concurrent reads but blocks them across a write."""
    from pyfatfs._locking import ReadWriteLock
    rw = ReadWriteLock()
    rw.acquire_read()
    rw.acquire_read()  # concurrent readers allowed
    rw.release_read()

    rw.acquire_write()
    # Same writer re-enters read acquisition without self-deadlock.
    rw.acquire_read()
    rw.release_read()

    acquired = threading.Event()

    def other_reader():
        rw.acquire_read()
        acquired.set()
        rw.release_read()

    other = threading.Thread(target=other_reader)
    other.start()
    assert not acquired.wait(0.2)
    rw.release_write()
    assert acquired.wait(1.0)
    other.join()


# ---------------------------------------------------------------------------
# Optimistic concurrency control
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_disjoint_path_transactions_both_commit(fat_type):
    """Two transactions from one base, disjoint paths, both succeed."""
    fs = _open(_make_image(fat_type))
    t1 = fs.transaction()
    t2 = fs.transaction()
    t1.writefile("/a.txt", b"one")
    t2.writefile("/b.txt", b"two")
    assert t1.commit() == 1
    assert t2.commit() == 2
    assert fs.readtext("/a.txt") == "one"
    assert fs.readtext("/b.txt") == "two"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_same_path_conflict_is_rejected(fat_type):
    """A conflicting path never silently overwrites committed content."""
    fs = _open(_make_image(fat_type))
    t1 = fs.transaction()
    t2 = fs.transaction()
    t1.writefile("/c.txt", b"first")
    t2.writefile("/c.txt", b"second")
    t1.commit()
    with pytest.raises(TransactionConflictError) as exc:
        t2.commit()
    assert exc.value.errno == errno.EEXIST
    assert fs.readtext("/c.txt") == "first"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_nested_path_conflict_is_rejected(fat_type):
    """A file and a containing directory count as overlapping paths."""
    fs = _open(_make_image(fat_type))
    t1 = fs.transaction()
    t2 = fs.transaction()
    t1.writefile("/dir/x.txt", b"x")
    t2.makedirs("/dir")
    t1.commit()
    with pytest.raises(TransactionConflictError):
        t2.commit()
    assert fs.readtext("/dir/x.txt") == "x"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_transaction_after_conflict_sees_latest_state(fat_type):
    """A fresh transaction after a rejected one works against current data."""
    fs = _open(_make_image(fat_type))
    t1 = fs.transaction()
    t2 = fs.transaction()
    t1.writefile("/c.txt", b"first")
    t2.writefile("/c.txt", b"second")
    t1.commit()
    with pytest.raises(TransactionConflictError):
        t2.commit()

    t3 = fs.transaction()
    assert t3.fs.readtext("/c.txt") == "first"
    t3.writefile("/z.txt", b"later")
    t3.commit()
    assert fs.readtext("/z.txt") == "later"
    assert fs.readtext("/c.txt") == "first"


def test_concurrent_threaded_disjoint_commits():
    """Many threaded disjoint transactions all land on the reopened volume."""
    fs = _open(_make_image(PyFat.FAT_TYPE_FAT16))
    errors = []

    def worker(index):
        try:
            for n in range(5):
                with fs.transaction() as t:
                    t.writefile(f"/w{index}/f{n}.txt",
                                f"{index}-{n}".encode())
                    t.commit()
        except Exception as ex:  # pragma: no cover - failure path
            errors.append(ex)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors

    reopened = _open(_snapshot(fs))
    for i in range(6):
        for n in range(5):
            assert reopened.readtext(f"/w{i}/f{n}.txt") == f"{i}-{n}"


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------

# Commit-time injection points and whether recovery must land old or new.
COMMIT_CRASH_POINTS = [
    ("after_journal_write", "backward"),
    ("after_superblock_write", "backward"),
    ("after_anchor_commit", "forward"),
    ("after_replay_live", "forward"),
    ("after_anchor_clean_commit", "forward"),
]
RECOVERY_CRASH_POINTS = ["after_replay_writeback",
                         "after_replay_anchor_clean"]


def _stage_crashed_commit(image, point):
    """Open ``image`` and crash at ``point`` during a sample transaction."""
    fs = _open(image)
    Tx.set_crash_point(point)
    try:
        with fs.transaction() as t:
            t.writefile("/a.txt", b"alpha")
            t.writefile("/d/b.txt", b"beta")
            t.writefile("/base.txt", b"base-new")
            t.commit()
    except RuntimeError:
        # Expected: the injected crash unwinds the commit.
        pass
    finally:
        Tx.clear_crash_points()
    crashed = _snapshot(fs)
    fs.close()
    return crashed


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
@pytest.mark.parametrize("point,direction", COMMIT_CRASH_POINTS)
def test_recovery_after_commit_crash(fat_type, point, direction):
    """Recovery matches whether the commit had been confirmed on disk."""
    image = _make_image(fat_type)
    base = _open(image)
    base.writetext("/base.txt", "base-old")
    base.writetext("/keep.txt", "keep")
    pre = _snapshot(base)
    base.close()

    crashed = _stage_crashed_commit(pre, point)
    recovered = _open(crashed)

    if direction == "forward":
        assert recovered.readtext("/a.txt") == "alpha"
        assert recovered.readtext("/d/b.txt") == "beta"
        assert recovered.readtext("/base.txt") == "base-new"
    else:
        assert not recovered.exists("/a.txt")
        assert not recovered.exists("/d/b.txt")
        assert recovered.readtext("/base.txt") == "base-old"

    # Unrelated files survive and no half files exist.
    assert recovered.readtext("/keep.txt") == "keep"
    for path in ("/a.txt", "/d/b.txt", "/base.txt", "/keep.txt"):
        if recovered.exists(path):
            data = recovered.readbytes(path)
            assert len(data) == recovered.getsize(path)

    # A follow-up update must succeed after recovery.
    with recovered.transaction() as t:
        t.writefile("/post.txt", b"post")
        t.commit()
    assert recovered.readtext("/post.txt") == "post"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
@pytest.mark.parametrize("point", RECOVERY_CRASH_POINTS)
def test_recovery_crash_converges_on_reopen(fat_type, point):
    """A second crash during recovery still converges to the new state."""
    image = _make_image(fat_type)
    base = _open(image)
    base.writetext("/base.txt", "base-old")
    pre = _snapshot(base)
    base.close()

    # First leave a confirmed journal behind.
    committed = _stage_crashed_commit(pre, "after_anchor_commit")

    # Crash while the first recovery attempt replays it.
    Tx.set_crash_point(point)
    mid = None
    try:
        first = _open(committed)
        mid = _snapshot(first)
        first.close()
    except RuntimeError:
        mid = mid if mid is not None else committed
    finally:
        Tx.clear_crash_points()

    final = _open(mid)
    assert final.readtext("/a.txt") == "alpha"
    assert final.readtext("/d/b.txt") == "beta"
    assert final.readtext("/base.txt") == "base-new"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_torn_anchor_is_treated_as_unconfirmed(fat_type):
    """A corrupted anchor checksum rolls the volume back, still usable."""
    image = _make_image(fat_type)
    committed = _stage_crashed_commit(image, "after_anchor_commit")
    torn = bytearray(committed.getvalue())
    # Flip the final CRC byte of the anchor.
    torn[Tx.ANCHOR_OFFSET + Tx.ANCHOR_SIZE - 1] ^= 0xFF

    recovered = _open(BytesIO(bytes(torn)))
    assert not recovered.exists("/a.txt")
    with recovered.transaction() as t:
        t.writefile("/after.txt", b"ok")
        t.commit()
    assert recovered.readtext("/after.txt") == "ok"


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_torn_journal_leaves_no_partial_state(fat_type):
    """Corruption inside a committed journal never exposes half files."""
    image = _make_image(fat_type)
    base = _open(image)
    base.writetext("/keep.txt", "keep")
    pre = _snapshot(base)
    base.close()

    committed = _stage_crashed_commit(pre, "after_anchor_commit")
    raw = bytearray(committed.getvalue())
    anchor = Tx.Anchor.parse(bytes(raw[:512]))
    probe_fs = _open(committed)
    address = probe_fs.fs.get_data_cluster_address(
        anchor.journal_cluster) + 17

    raw[address] ^= 0x5A
    recovered = _open(BytesIO(bytes(raw)))
    assert recovered.readtext("/keep.txt") == "keep"
    # Either fully new or fully old; never a half-written file.
    if recovered.exists("/a.txt"):
        assert recovered.readtext("/a.txt") == "alpha"
    else:
        assert not recovered.exists("/d/b.txt")


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_orphan_metadata_is_reclaimed(fat_type):
    """Clusters written before the anchor are reclaimed on the next open."""
    image = _make_image(fat_type)
    crashed = _stage_crashed_commit(image, "after_journal_write")

    before = _open(image)
    after = _open(crashed)
    free_value = PyFat.FAT_CLUSTER_VALUES[fat_type]["FREE_CLUSTER"]
    # The orphaned journal cluster must be free again after recovery.
    orphaned = [c for c in range(2, len(after.fs.fat))
                if after.fs.fat[c] != free_value]
    baseline = [c for c in range(2, len(before.fs.fat))
                if before.fs.fat[c] != free_value]
    assert orphaned == baseline


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_repeated_interleaved_updates(fat_type):
    """Many interleaved, overlapping and disjoint commits all accumulate."""
    fs = _open(_make_image(fat_type))
    for i in range(12):
        with fs.transaction() as t:
            t.writefile(f"/f{i}.txt", str(i).encode())
            if i > 0:
                t.writefile(f"/f{i - 1}.txt", f"rewritten-{i}".encode())
            t.commit()

    # A disjoint transaction opened against the current state commits even
    # while another disjoint transaction is still open from the same base.
    t_main = fs.transaction()
    t_other = fs.transaction()
    t_main.writefile("/main.txt", b"m")
    t_other.writefile("/other.txt", b"o")
    t_main.commit()
    t_other.commit()

    reopened = _open(_snapshot(fs))
    for i in range(12):
        expected = f"rewritten-{i + 1}" if i < 11 else "11"
        assert reopened.readtext(f"/f{i}.txt") == expected
    assert reopened.readtext("/main.txt") == "m"
    assert reopened.readtext("/other.txt") == "o"
    assert Tx.load_superblock(reopened.fs).generation == 14


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------

class _ReadOnlyBytesIO(BytesIO):
    """BytesIO reporting itself as non-writable."""

    def writable(self):
        return False


def test_transaction_rejected_on_read_only_volume():
    """A read-only volume cannot open a transaction."""
    stream = _ReadOnlyBytesIO(_make_image(PyFat.FAT_TYPE_FAT16).getvalue())
    fs = PyFatBytesIOFS(stream)
    assert fs.fs.is_read_only
    with pytest.raises(TransactionError) as exc:
        fs.transaction()
    assert exc.value.errno == errno.EROFS


def test_superblock_history_is_bounded():
    """The committed path history is pruned to a fixed window."""
    fs = _open(_make_image(PyFat.FAT_TYPE_FAT16))
    limit = Tx.Superblock.HISTORY_LIMIT
    for i in range(limit + 5):
        with fs.transaction() as t:
            t.writefile(f"/f{i}.txt", str(i).encode())
            t.commit()
    sb = Tx.load_superblock(fs.fs)
    assert len(sb.history) == limit
    assert sb.generation == limit + 5


def test_anchor_roundtrip_and_crc():
    """Anchor serialisation is stable and rejects tampered bytes."""
    anchor = Tx.Anchor(state=Tx.ANCHOR_STATE_COMMITTED, generation=7,
                       journal_cluster=12, superblock_cluster=34)
    packed = anchor.pack()
    parsed = Tx.Anchor.parse(b"\0" * Tx.ANCHOR_OFFSET + packed)
    assert parsed.state == anchor.state
    assert parsed.generation == 7
    assert parsed.journal_cluster == 12
    assert parsed.superblock_cluster == 34

    tampered = bytearray(packed)
    tampered[-1] ^= 0x01
    assert Tx.Anchor.parse(b"\0" * Tx.ANCHOR_OFFSET + bytes(tampered)) \
        is None


def test_record_framing_detects_corruption():
    """A CRC mismatch in a journal record raises a transaction error."""
    blob = Tx._pack_record(Tx.OP_REMOVE, b"/x.txt")
    tampered = blob[:-1] + bytes([blob[-1] ^ 0xFF])
    with pytest.raises(TransactionError):
        list(Tx._unpack_records(tampered))


def test_ordinary_read_write_behaviour_unchanged():
    """Legacy non-transactional APIs keep working alongside transactions."""
    fs = _open(_make_image(PyFat.FAT_TYPE_FAT16))
    fs.writetext("/legacy.txt", "one")
    fs.makedirs("/legacydir", recreate=True)
    fs.touch("/legacydir/inner.txt")
    assert fs.readtext("/legacy.txt") == "one"
    assert "inner.txt" in fs.listdir("/legacydir")

    with fs.transaction() as t:
        t.writefile("/txn.txt", b"two")
        t.commit()

    # Legacy API still works after a transaction and survives a reopen.
    fs.writetext("/legacy.txt", "three")
    reopened = _open(_snapshot(fs))
    assert reopened.readtext("/legacy.txt") == "three"
    assert reopened.readtext("/txn.txt") == "two"
    assert "inner.txt" in reopened.listdir("/legacydir")


@pytest.mark.parametrize("fat_type", ALL_FAT_TYPES)
def test_both_fat_copies_stay_consistent(fat_type):
    """A multi-cluster commit keeps every FAT mirror identical."""
    fs = _open(_make_image(fat_type))
    payload = b"P" * 4096
    with fs.transaction() as t:
        for i in range(40):
            t.writefile(f"/big/f{i}.dat", payload + bytes([i & 0xFF]))
        t.commit()
    image = _snapshot(fs)
    fs.close()

    holder = _open(image)
    pf = holder.fs
    sec = pf.bpb_header["BPB_BytsPerSec"]
    fat_sz = pf._fat_size
    rsvd = pf.bpb_header["BPB_RsvdSecCnt"]
    fp = pf._PyFat__fp
    with pf._PyFat__lock:
        fp.seek(rsvd * sec)
        first = fp.read(fat_sz * sec)
        fp.seek((rsvd + fat_sz) * sec)
        second = fp.read(fat_sz * sec)
    assert first == second


def test_disk_full_during_commit_leaves_old_state():
    """An allocation failure mid-commit never publishes a partial update."""
    fs = _open(_make_image(PyFat.FAT_TYPE_FAT16))
    fs.writetext("/keep.txt", "keep")
    t = fs.transaction()
    t.writefile("/new.txt", b"fresh")

    # Simulate the device running out of space while the journal is written,
    # i.e. after the changes were staged but before the anchor is committed.
    with mock.patch.object(Tx, "_allocate_metadata_chain",
                           side_effect=PyFATException("no space",
                                                      errno=errno.ENOSPC)):
        with pytest.raises(PyFATException) as exc:
            t.commit()
    assert exc.value.errno == errno.ENOSPC

    # The live volume is untouched and still fully usable.
    assert not fs.exists("/new.txt")
    assert fs.readtext("/keep.txt") == "keep"
    reopened = _open(_snapshot(fs))
    assert not reopened.exists("/new.txt")
    assert reopened.readtext("/keep.txt") == "keep"
    with reopened.transaction() as follow:
        follow.writefile("/small.txt", b"ok")
        follow.commit()
    assert reopened.readtext("/small.txt") == "ok"
