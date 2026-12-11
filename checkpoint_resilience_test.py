#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exercise old checkpoint views across deletion, cluster reuse and defrag."""

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

from pyfatfs.PyFat import PyFat
from pyfatfs.PyFatFS import PyFatFS
from pyfatfs.checkpoint import CheckpointManager, CheckpointBusyError

BASE = Path("/workspace/.ckpt-resilience")
IMG = BASE / "resilient.img"
MiB = 1024 * 1024


def prng(seed: int, size: int) -> bytes:
    import random
    return random.Random(seed).randbytes(size)


def build():
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    size = 64 * MiB
    fd = os.open(IMG, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    os.posix_fallocate(fd, 0, size)
    os.close(fd)

    pf = PyFat()
    pf.mkfs(str(IMG), PyFat.FAT_TYPE_FAT32, size=size, sector_size=512,
            number_of_fats=2, label="RESIL")
    pf.close()

    fs = PyFatFS(str(IMG), encoding="UTF-8")
    try:
        fs.makedirs("/batch", recreate=True)
        old_a = prng(101, 3 * MiB)
        old_b = prng(202, 3 * MiB)
        frag = bytes((i * 73 + 19) & 0xFF for i in range(200_000))
        keep = prng(303, 2 * MiB)
        fs.writebytes("/batch/OLD_A.BIN", old_a)
        fs.writebytes("/batch/OLD_B.BIN", old_b)
        fs.writebytes("/batch/FRAG.BIN", frag)
        fs.writebytes("/KEEP.STATIC", keep)

        # Deliberately reverse the FRAG chain and its block contents so the
        # file is logically correct but physically non-contiguous.
        entry = fs._get_dir_entry("/batch/FRAG.BIN")
        pf = fs.fs
        chain = list(pf.get_cluster_chain(entry.get_cluster()))
        assert len(chain) > 100
        scrambled = list(reversed(chain))
        blocks = [pf.read_cluster_contents(c) for c in chain]
        for index, cluster in enumerate(scrambled):
            address = pf.get_data_cluster_address(cluster)
            with pf._PyFat__lock:
                pf._PyFat__seek(address)
                pf._PyFat__fp.write(blocks[index])
        eoc = pf.FAT_CLUSTER_VALUES[pf.fat_type]["END_OF_CLUSTER_MAX"]
        for index, cluster in enumerate(scrambled):
            pf.fat[cluster] = scrambled[index + 1] if index + 1 < len(scrambled) else eoc
        pf.flush_fat()
        entry.set_cluster(scrambled[0])
        pf.update_directory_entry(entry.get_parent_dir())
        pf.flush_fat()
        assert fs.readbytes("/batch/FRAG.BIN") == frag
        return old_a, old_b, frag, keep
    finally:
        fs.close()


def main():
    old_a, old_b, frag, keep = build()

    mgr = CheckpointManager(IMG)
    mgr.create("base")
    base_view = mgr.open("base")
    try:
        assert set(base_view.listdir("/batch")) == {"OLD_A.BIN", "OLD_B.BIN", "FRAG.BIN"}
        assert base_view.read_bytes("/batch/OLD_A.BIN") == old_a
        assert base_view.read_bytes("/batch/OLD_B.BIN") == old_b
        assert base_view.read_bytes("/batch/FRAG.BIN") == frag
        assert base_view.read_bytes("/KEEP.STATIC") == keep
        print("base view correct before mutations")

        fs = PyFatFS(str(IMG), encoding="UTF-8")
        try:
            fs.remove("/batch/OLD_A.BIN")
            fs.remove("/batch/OLD_B.BIN")
            new_a = prng(404, 3 * MiB)
            new_b = prng(505, 3 * MiB)
            fs.writebytes("/REUSE_A.BIN", new_a)
            fs.writebytes("/REUSE_B.BIN", new_b)
            assert fs.readbytes("/REUSE_A.BIN") == new_a
            assert fs.readbytes("/REUSE_B.BIN") == new_b
            assert "/batch/OLD_A.BIN" not in fs.listdir("/batch")

            result = fs.defragment_file("/batch/FRAG.BIN")
            assert result["moved"] is True, result
            assert fs.readbytes("/batch/FRAG.BIN") == frag
            chain = list(fs.fs.get_cluster_chain(
                fs._get_dir_entry("/batch/FRAG.BIN").get_cluster()))
            assert chain == list(range(chain[0], chain[0] + len(chain)))
            print("delete/reuse and defrag completed:", result["old_first_cluster"],
                  "->", result["first_cluster"], "clusters", len(chain))
        finally:
            fs.close()

        mgr.create("after")
        after_view = mgr.open("after")
        try:
            root = set(after_view.listdir("/"))
            batch = set(after_view.listdir("/batch"))
            assert {"REUSE_A.BIN", "REUSE_B.BIN", "KEEP.STATIC"}.issubset(root)
            assert batch == {"FRAG.BIN"}, batch
            assert after_view.read_bytes("/REUSE_A.BIN") == new_a
            assert after_view.read_bytes("/REUSE_B.BIN") == new_b
            assert after_view.read_bytes("/batch/FRAG.BIN") == frag
            assert after_view.read_bytes("/KEEP.STATIC") == keep
            print("after checkpoint correct after deletion/reuse/defrag")
        finally:
            after_view.close()

        try:
            mgr.delete("base")
        except CheckpointBusyError:
            print("delete pinned base rejected while view open")
        else:
            raise AssertionError("open view did not pin checkpoint")

        # The long-lived view must still show the pre-mutation volume.
        assert set(base_view.listdir("/batch")) == {"OLD_A.BIN", "OLD_B.BIN", "FRAG.BIN"}
        assert base_view.read_bytes("/batch/OLD_A.BIN") == old_a
        assert base_view.read_bytes("/batch/OLD_B.BIN") == old_b
        assert base_view.read_bytes("/batch/FRAG.BIN") == frag
        assert base_view.read_bytes("/KEEP.STATIC") == keep
        with base_view.open("/batch/OLD_A.BIN") as fp:
            fp.seek(3 * MiB - 8)
            assert fp.read(8) == old_a[-8:]
        print("pinned base view remains byte-correct after cluster reuse/move")
    finally:
        base_view.close()

    mgr.delete("base")
    try:
        mgr.open("base")
    except Exception as exc:
        assert type(exc).__name__ == "CheckpointNotFoundError"
        print("deleted base name unavailable")
    else:
        raise AssertionError("deleted base reopened")
    mgr.create("base")  # name reuse
    mgr.close()

    mgr2 = CheckpointManager(IMG)
    try:
        assert set(mgr2.names()) == {"after", "base"}, mgr2.names()
        v_after = mgr2.open("after")
        v_base = mgr2.open("base")
        try:
            assert v_after.read_bytes("/REUSE_A.BIN") == prng(404, 3 * MiB)
            assert v_after.read_bytes("/batch/FRAG.BIN") == frag
            assert set(v_after.listdir("/batch")) == {"FRAG.BIN"}
            assert v_base.read_bytes("/REUSE_B.BIN") == prng(505, 3 * MiB)
            assert v_base.read_bytes("/batch/FRAG.BIN") == frag
            print("reopened checkpoints correct:", mgr2.names())
        finally:
            v_after.close()
            v_base.close()
    finally:
        mgr2.close()
    print("RESILIENCE PASS")


if __name__ == "__main__":
    main()
