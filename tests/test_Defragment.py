# -*- coding: utf-8 -*-

"""Tests for online single-file FAT32 defragmentation."""

import errno
from io import BytesIO
from pathlib import Path

import pytest

from pyfatfs import Transaction as Tx
from pyfatfs import PyFATException
from pyfatfs.Defragment import largest_free_run, maximum_data_cluster
from pyfatfs.PyFat import PyFat
from pyfatfs.PyFatFS import PyFatBytesIOFS, PyFatFS


IMAGE_SIZE = 33 * 1024 * 1024
PAYLOAD = bytes((i * 37 + 11) & 0xFF for i in range(3000))
TARGET = "/dir/firmware.bin"


def build_fragmented_image(path, payload=PAYLOAD, *, fragmented=True,
                           target=TARGET):
    """Build a FAT32 image containing a deliberately scrambled target.

    The target is first written normally (and therefore allocated a contiguous
    chain).  Its clusters are then permuted in the FAT and their contents are
    reordered so following the chain still yields ``payload`` but the physical
    allocation is no longer contiguous.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")

    formatter = PyFat()
    formatter.mkfs(str(path), fat_type=PyFat.FAT_TYPE_FAT32,
                   label="FIRMWARE", size=IMAGE_SIZE)
    formatter.close()

    fs = PyFatFS(str(path), encoding="UTF-8")
    pf = fs.fs
    parent, name = target.rsplit("/", 1)
    fs.makedirs(parent, recreate=True)
    fs.writebytes(target, payload)

    entry = fs._get_dir_entry(target)
    chain = list(pf.get_cluster_chain(entry.get_cluster()))
    old_chain = list(chain)

    if fragmented and len(chain) > 1:
        scrambled = list(reversed(chain))
        blocks = [pf.read_cluster_contents(cluster) for cluster in chain]

        for index, cluster in enumerate(scrambled):
            address = pf.get_data_cluster_address(cluster)
            with pf._PyFat__lock:
                pf._PyFat__seek(address)
                pf._PyFat__fp.write(blocks[index])

        eoc = pf.FAT_CLUSTER_VALUES[pf.fat_type]["END_OF_CLUSTER_MAX"]
        for index, cluster in enumerate(scrambled):
            pf.fat[cluster] = scrambled[index + 1] \
                if index + 1 < len(scrambled) else eoc
        pf.flush_fat()

        entry.set_cluster(scrambled[0])
        pf.update_directory_entry(entry.get_parent_dir())
        pf.flush_fat()
        old_chain = scrambled

    return fs, target, payload, old_chain


def chain_for(fs, path):
    """Return the current FAT cluster chain for ``path``."""
    entry = fs._get_dir_entry(path)
    return list(fs.fs.get_cluster_chain(entry.get_cluster()))


def assert_contiguous_chain(chain, count):
    """Assert that ``chain`` is exactly ``count`` consecutive clusters."""
    assert len(chain) == count
    assert chain == list(range(chain[0], chain[0] + count))


def open_bytes_image(data):
    """Open either raw image bytes or an existing ``BytesIO`` image."""
    stream = data if isinstance(data, BytesIO) else BytesIO(data)
    return PyFatBytesIOFS(stream, encoding="UTF-8")


# ---------------------------------------------------------------------------
# Basic functional behaviour
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("length", [513, 1536, 3000, 4097])
def test_defragment_makes_one_file_contiguous(tmp_path, length):
    """A fragmented target is relocated and remains byte-for-byte identical."""
    payload = bytes((i * 53 + length) & 0xFF for i in range(length))
    image = tmp_path / "firmware.img"
    fs, target, payload, old_chain = build_fragmented_image(
        image, payload=payload)
    pf = fs.fs
    cluster_count = (length + pf.bytes_per_cluster - 1) // \
        pf.bytes_per_cluster

    assert not _is_contiguous(old_chain)
    before_size = image.stat().st_size

    result = fs.defragment_file(target)

    assert result["moved"] is True
    assert result["path"] == target
    assert result["file_size"] == length
    assert result["cluster_count"] == cluster_count
    assert result["old_chain"] == old_chain

    new_chain = chain_for(fs, target)
    assert_contiguous_chain(new_chain, cluster_count)
    assert result["first_cluster"] == new_chain[0]
    assert result["cluster_chain"] == new_chain

    # The complete logical content and declared length are unchanged.
    assert fs.getsize(target) == length
    assert fs.readbytes(target) == payload

    # Every old cluster is free again in both FAT mirrors.
    free_value = pf.FAT_CLUSTER_VALUES[pf.fat_type]["FREE_CLUSTER"]
    for cluster in old_chain:
        assert pf.fat[cluster] == free_value
    assert _both_fats_equal(pf)

    # Image capacity and on-disk file size are untouched.
    assert image.stat().st_size == before_size == IMAGE_SIZE

    fs.close()

    reopened = PyFatFS(str(image), encoding="UTF-8")
    try:
        assert reopened.readbytes(target) == payload
        reopened_chain = chain_for(reopened, target)
        assert_contiguous_chain(reopened_chain, cluster_count)
        assert _both_fats_equal(reopened.fs)
    finally:
        reopened.close()


def test_already_contiguous_file_is_noop(tmp_path):
    """Defragmenting an already contiguous file reports no move."""
    image = tmp_path / "contiguous.img"
    payload = b"continuous-firmware-image" * 200
    fs, target, data, before_chain = build_fragmented_image(
        image, payload=payload, fragmented=False)
    try:
        assert data == payload
        assert _is_contiguous(before_chain)

        result = fs.defragment_file(target)

        assert result["moved"] is False
        assert result["cluster_chain"] == before_chain
        assert chain_for(fs, target) == before_chain
        assert fs.readbytes(target) == payload
    finally:
        fs.close()

    reopened = PyFatFS(str(image), encoding="UTF-8")
    try:
        assert reopened.readbytes(target) == payload
        assert chain_for(reopened, target) == before_chain
    finally:
        reopened.close()


def test_aliases_and_low_level_api(tmp_path):
    """All public naming variants and the PyFat method are available."""
    image = tmp_path / "alias.img"
    fs, target, payload, _old = build_fragmented_image(image)
    try:
        result = fs.defragment(target)
        assert result["moved"] is True
        assert chain_for(fs, target) == result["cluster_chain"]
        assert fs.readbytes(target) == payload

        # A second call through the short alias is a no-op.
        second = fs.defrag(target)
        assert second["moved"] is False

        # The low-level PyFat entry point accepts the same path.
        third = fs.fs.defragment_file(target)
        assert third["moved"] is False
    finally:
        fs.close()


def test_long_filename_and_nested_path(tmp_path):
    """Long names and nested directories survive relocation and reopen."""
    image = tmp_path / "lfn.img"
    target = "/firmware directory/firmware package.bin"
    payload = bytes(range(256)) * 20
    fs, actual_target, data, old_chain = build_fragmented_image(
        image, payload=payload, target=target)
    try:
        assert actual_target == target
        assert not _is_contiguous(old_chain)
        result = fs.defragment_file(target)
        assert result["moved"] is True
        chain = chain_for(fs, target)
        assert_contiguous_chain(chain, len(old_chain))
        assert fs.readbytes(target) == payload
    finally:
        fs.close()

    reopened = PyFatFS(str(image), encoding="UTF-8")
    try:
        assert reopened.readbytes(target) == payload
        assert_contiguous_chain(chain_for(reopened, target), len(old_chain))
    finally:
        reopened.close()


# ---------------------------------------------------------------------------
# Open handles and transaction interleaving
# ---------------------------------------------------------------------------

def test_open_read_handle_survives_defrag_and_interleaved_transactions(
        tmp_path):
    """Retained handle and disjoint old-base transactions all survive."""
    image = tmp_path / "interleaved.img"
    fs, target, payload, old_chain = build_fragmented_image(image)

    handle = fs.openbin(target, "rb")
    try:
        prefix = handle.read(999)
        assert prefix == payload[:999]
        handle.seek(123)
        assert handle.tell() == 123

        # Both transactions start from the pre-defragmentation volume state.
        tx1 = fs.transaction()
        tx1.writefile("/dir/a.txt", b"alpha-" + b"A" * 100)
        tx2 = fs.transaction()
        tx2.writefile("/dir/b.txt", b"beta-" + b"B" * 100)

        assert tx1.commit() == 1

        result = fs.defragment_file(target)
        new_chain = result["cluster_chain"]
        assert result["moved"] is True
        assert_contiguous_chain(new_chain, len(old_chain))

        # The retained handle continues at its old logical offset and can be
        # seeked back to the original offsets after the relocation.
        chunk = handle.read(500)
        assert chunk == payload[123:623]
        assert handle.tell() == 623

        handle.seek(0)
        assert handle.read(len(payload)) == payload

        # The second transaction was opened against the old allocation snapshot
        # but touches a disjoint file; its commit must not rewrite firmware.
        assert tx2.commit() == 2

        assert fs.readbytes("/dir/a.txt") == b"alpha-" + b"A" * 100
        assert fs.readbytes("/dir/b.txt") == b"beta-" + b"B" * 100
        assert fs.readbytes(target) == payload

        final_chain = chain_for(fs, target)
        assert final_chain == new_chain
        assert_contiguous_chain(final_chain, len(old_chain))

        handle.seek(2000)
        assert handle.read(300) == payload[2000:2300]
        handle.seek(len(payload))
        assert handle.read() == b""
    finally:
        handle.close()
        fs.close()

    # All confirmed transaction changes and the confirmed relocation survive
    # a fresh writable open.
    reopened = PyFatFS(str(image), encoding="UTF-8")
    try:
        assert reopened.readbytes("/dir/a.txt") == b"alpha-" + b"A" * 100
        assert reopened.readbytes("/dir/b.txt") == b"beta-" + b"B" * 100
        assert reopened.readbytes(target) == payload
        reopened_chain = chain_for(reopened, target)
        assert reopened_chain == new_chain
        assert_contiguous_chain(reopened_chain, len(old_chain))

        superblock = Tx.load_superblock(reopened.fs)
        assert superblock.generation == 2
        assert superblock.history[1] == ["/dir/a.txt"]
        assert superblock.history[2] == ["/dir/b.txt"]

        with reopened.transaction() as tx:
            tx.writefile("/dir/c.txt", b"gamma")
            generation = tx.commit()
        assert generation == 3
        assert reopened.readbytes("/dir/c.txt") == b"gamma"

        # Another defrag on the recovered, already-contiguous file succeeds.
        again = reopened.defragment_file(target)
        assert again["moved"] is False
    finally:
        reopened.close()


def test_transaction_commits_before_and_after_defrag_accumulate(tmp_path):
    """Transactions on either side of defrag both remain committed."""
    image = tmp_path / "order.img"
    fs, target, payload, _old = build_fragmented_image(image)

    with fs.transaction() as tx:
        tx.writefile("/dir/before.txt", b"before")
        assert tx.commit() == 1

    result = fs.defragment_file(target)
    assert result["moved"] is True

    with fs.transaction() as tx:
        tx.writefile("/dir/after.txt", b"after")
        assert tx.commit() == 2

    assert fs.readbytes("/dir/before.txt") == b"before"
    assert fs.readbytes("/dir/after.txt") == b"after"
    assert fs.readbytes(target) == payload
    assert_contiguous_chain(chain_for(fs, target), 6)
    fs.close()

    reopened = PyFatFS(str(image))
    assert reopened.readbytes("/dir/before.txt") == b"before"
    assert reopened.readbytes("/dir/after.txt") == b"after"
    assert reopened.readbytes(target) == payload
    assert_contiguous_chain(chain_for(reopened, target), 6)
    reopened.close()


# ---------------------------------------------------------------------------
# Space exhaustion
# ---------------------------------------------------------------------------

def test_missing_contiguous_run_reports_enospc_without_changes(
        tmp_path, monkeypatch):
    """A missing run raises ENOSPC and leaves the image bytes untouched."""
    image = tmp_path / "nospace.img"
    fs, target, payload, old_chain = build_fragmented_image(image)
    before_bytes = image.read_bytes()

    def no_run(pf, count):
        return None

    monkeypatch.setattr(
        "pyfatfs.Defragment.find_contiguous_free_run", no_run)

    with pytest.raises(PyFATException) as exc_info:
        fs.defragment_file(target)
    assert exc_info.value.errno == errno.ENOSPC

    # The failed planning phase did not persist a partial relocation.
    assert image.read_bytes() == before_bytes
    assert chain_for(fs, target) == old_chain
    assert fs.readbytes(target) == payload

    # The same instance and a reopened volume remain usable.
    fs.writetext("/dir/usable.txt", "still usable")
    assert fs.readtext("/dir/usable.txt") == "still usable"
    fs.close()

    reopened = PyFatFS(str(image))
    assert reopened.readbytes(target) == payload
    assert reopened.readtext("/dir/usable.txt") == "still usable"
    assert chain_for(reopened, target) == old_chain
    reopened.close()


def test_scanner_respects_actual_free_run_boundaries(tmp_path):
    """The run scanner uses BPB cluster bounds and current FAT allocation."""
    image = tmp_path / "runs.img"
    fs, target, _payload, old_chain = build_fragmented_image(image)
    pf = fs.fs
    free_value = pf.FAT_CLUSTER_VALUES[pf.fat_type]["FREE_CLUSTER"]
    eoc = pf.FAT_CLUSTER_VALUES[pf.fat_type]["END_OF_CLUSTER_MAX"]
    max_cluster = maximum_data_cluster(pf)

    # Leave only clusters 10 and 11 free; mark every later data cluster as a
    # occupied EOC entry.  The target needs six consecutive clusters.
    for cluster in range(12, max_cluster + 1):
        pf.fat[cluster] = eoc
    pf.fat[10] = free_value
    pf.fat[11] = free_value
    pf.flush_fat()

    assert largest_free_run(pf) == 2

    with pytest.raises(PyFATException) as exc_info:
        fs.defragment_file(target)
    assert exc_info.value.errno == errno.ENOSPC
    assert chain_for(fs, target) == old_chain
    fs.close()


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------

CRASH_POINTS = [
    ("after_defrag_plan_write", "old"),
    ("after_defrag_anchor", "new"),
    ("after_defrag_apply", "new"),
    ("after_defrag_anchor_clean", "new"),
]


@pytest.mark.parametrize("point,expected", CRASH_POINTS)
def test_defrag_crash_recovery(tmp_path, point, expected):
    """Every injection point converges to old rollback or new completion."""
    image = tmp_path / f"crash-{point}.img"
    fs, target, payload, old_chain = build_fragmented_image(image)
    fs.close()
    base = image.read_bytes()

    stream = BytesIO(base)
    crashed_fs = PyFatBytesIOFS(stream, encoding="UTF-8")
    Tx.set_crash_point(point)
    try:
        with pytest.raises(RuntimeError):
            crashed_fs.defragment_file(target)
    finally:
        Tx.clear_crash_points()
    crashed_bytes = stream.getvalue()
    crashed_fs.close()

    recovered = open_bytes_image(crashed_bytes)
    try:
        assert recovered.readbytes(target) == payload
        chain = chain_for(recovered, target)
        count = len(old_chain)

        if expected == "old":
            # The anchor was never linked; the plan reservation is reclaimed
            # and the original fragmented allocation remains authoritative.
            assert chain == old_chain
            free_value = recovered.fs.FAT_CLUSTER_VALUES[
                recovered.fs.fat_type]["FREE_CLUSTER"]
            for cluster in range(old_chain[0] + count,
                                 old_chain[0] + count + 6):
                # Destination run chosen by the deterministic helper starts at
                # the first free cluster after the directory/target layout.
                if cluster not in old_chain:
                    assert recovered.fs.fat[cluster] == free_value
        else:
            assert_contiguous_chain(chain, count)
            free_value = recovered.fs.FAT_CLUSTER_VALUES[
                recovered.fs.fat_type]["FREE_CLUSTER"]
            for cluster in old_chain:
                assert recovered.fs.fat[cluster] == free_value

        # Confirmed transaction machinery and another defrag still work.
        with recovered.transaction() as tx:
            tx.writefile("/dir/post-crash.txt", b"post")
            assert tx.commit() == 1
        assert recovered.readbytes("/dir/post-crash.txt") == b"post"

        if expected == "old":
            # An unconfirmed attempt may leave the original fragmented state;
            # a subsequent online defrag must then complete successfully.
            again = recovered.defragment_file(target)
            assert again["moved"] is True
            chain = chain_for(recovered, target)
            assert_contiguous_chain(chain, count)
        else:
            again = recovered.defragment_file(target)
            assert again["moved"] is False
            assert chain_for(recovered, target) == chain
    finally:
        recovered.close()


def test_torn_defrag_anchor_is_unconfirmed_and_rolls_back(tmp_path):
    """A checksum-invalid anchor causes orphan rollback and remains usable."""
    image = tmp_path / "torn-anchor.img"
    fs, target, payload, old_chain = build_fragmented_image(image)
    fs.close()
    base = image.read_bytes()

    stream = BytesIO(base)
    crashed_fs = open_bytes_image(stream)
    Tx.set_crash_point("after_defrag_anchor")
    try:
        with pytest.raises(RuntimeError):
            crashed_fs.defragment_file(target)
    finally:
        Tx.clear_crash_points()
    crashed_bytes = stream.getvalue()
    crashed_fs.close()

    torn = bytearray(crashed_bytes)
    torn[Tx.ANCHOR_OFFSET + Tx.ANCHOR_SIZE - 1] ^= 0xFF

    recovered = open_bytes_image(bytes(torn))
    try:
        assert recovered.readbytes(target) == payload
        assert chain_for(recovered, target) == old_chain
        with recovered.transaction() as tx:
            tx.writefile("/dir/after-torn.txt", b"ok")
            tx.commit()
        assert recovered.readbytes("/dir/after-torn.txt") == b"ok"
    finally:
        recovered.close()


@pytest.mark.parametrize("recovery_point", [
    "after_defrag_recovery_apply",
    "after_defrag_recovery_anchor_clean",
])
def test_crash_during_defrag_recovery_converges(tmp_path, recovery_point):
    """A second crash during recovery is retried to the completed result."""
    image = tmp_path / f"recovery-{recovery_point}.img"
    fs, target, payload, _old = build_fragmented_image(image)
    fs.close()
    base = image.read_bytes()

    staged_stream = BytesIO(base)
    staged = open_bytes_image(staged_stream)
    Tx.set_crash_point("after_defrag_anchor")
    try:
        with pytest.raises(RuntimeError):
            staged.defragment_file(target)
    finally:
        Tx.clear_crash_points()
    committed_crash = staged_stream.getvalue()
    staged.close()

    recovery_stream = BytesIO(committed_crash)
    Tx.set_crash_point(recovery_point)
    try:
        with pytest.raises(RuntimeError):
            PyFatBytesIOFS(recovery_stream, encoding="UTF-8")
    finally:
        Tx.clear_crash_points()
    mid_image = recovery_stream.getvalue()

    final = open_bytes_image(mid_image)
    try:
        assert final.readbytes(target) == payload
        chain = chain_for(final, target)
        assert_contiguous_chain(chain, 6)
        with final.transaction() as tx:
            tx.writefile("/dir/final.txt", b"final")
            assert tx.commit() == 1
        assert final.readbytes("/dir/final.txt") == b"final"
    finally:
        final.close()


@pytest.mark.parametrize("point,expected", [
    ("after_defrag_plan_write", "old"),
    ("after_defrag_anchor", "new"),
])
def test_defrag_crash_preserves_previously_committed_transaction(
        tmp_path, point, expected):
    """Defrag recovery must not lose an earlier confirmed transaction."""
    image = tmp_path / f"tx-crash-{point}.img"
    fs, target, payload, old_chain = build_fragmented_image(image)
    with fs.transaction() as tx:
        tx.writefile("/dir/a.txt", b"committed-a")
        assert tx.commit() == 1
    fs.close()

    base = image.read_bytes()
    stream = BytesIO(base)
    crashed_fs = open_bytes_image(stream)
    Tx.set_crash_point(point)
    try:
        with pytest.raises(RuntimeError):
            crashed_fs.defragment_file(target)
    finally:
        Tx.clear_crash_points()
    crashed_bytes = stream.getvalue()
    crashed_fs.close()

    recovered = open_bytes_image(crashed_bytes)
    try:
        # The earlier confirmed transaction is still fully readable.
        assert recovered.readtext("/dir/a.txt") == "committed-a"
        assert recovered.readbytes(target) == payload
        chain = chain_for(recovered, target)
        if expected == "old":
            assert chain == old_chain
        else:
            assert_contiguous_chain(chain, len(old_chain))

        superblock = Tx.load_superblock(recovered.fs)
        assert superblock.generation == 1
        assert superblock.history[1] == ["/dir/a.txt"]

        # A new transaction after recovery commits and accumulates.
        with recovered.transaction() as tx:
            tx.writefile("/dir/b.txt", b"committed-b")
            assert tx.commit() == 2
        assert recovered.readtext("/dir/b.txt") == "committed-b"
        assert recovered.readtext("/dir/a.txt") == "committed-a"
    finally:
        recovered.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_contiguous(chain):
    return bool(chain) and \
        chain == list(range(chain[0], chain[0] + len(chain)))


def _both_fats_equal(pf):
    sector_size = pf.bpb_header["BPB_BytsPerSec"]
    fat_bytes = sector_size * pf._fat_size
    first_fat_offset = pf.bpb_header["BPB_RsvdSecCnt"] * sector_size
    fp = pf._PyFat__fp
    with pf._PyFat__lock:
        fp.seek(pf._PyFat__fp_offset + first_fat_offset)
        first = fp.read(fat_bytes)
        fp.seek(pf._PyFat__fp_offset + first_fat_offset + fat_bytes)
        second = fp.read(fat_bytes)
    return first == second
