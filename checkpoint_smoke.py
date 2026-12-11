#!/usr/bin/env python3
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

from pyfatfs.PyFat import PyFat
from pyfatfs.PyFatFS import PyFatFS
from pyfatfs.checkpoint import (
    CheckpointManager,
    CheckpointBusyError,
    CheckpointExistsError,
    CheckpointNotFoundError,
)

BASE = Path("/workspace/.ckpt-smoke")
IMG = BASE / "small.img"
STORE = IMG.with_name(IMG.name + ".checkpoints")


def make_image():
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    size = 64 * 1024 * 1024
    fd = os.open(IMG, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    os.posix_fallocate(fd, 0, size)
    os.close(fd)

    pf = PyFat()
    pf.mkfs(str(IMG), PyFat.FAT_TYPE_FAT32, size=size,
            sector_size=512, number_of_fats=2, label="CKSMOKE")
    pf.close()

    fs = PyFatFS(str(IMG))
    fs.makedirs("/dir", recreate=True)
    fs.create("/ROOT.TXT", wipe=True)
    with fs.openbin("/ROOT.TXT", "wb") as f:
        f.write(b"old root content\n" * 100)
    fs.create("/dir/A.BIN", wipe=True)
    with fs.openbin("/dir/A.BIN", "wb") as f:
        f.write(bytes((i * 17 + 3) & 0xFF for i in range(2 * 1024 * 1024)))
    fs.create("/KEEP.DAT", wipe=True)
    with fs.openbin("/KEEP.DAT", "wb") as f:
        f.write(b"K" * (1024 * 1024))
    fs.close()


def main():
    make_image()
    mgr = CheckpointManager(IMG)
    print("geometry", mgr.geometry)
    mgr.create("cp1")
    try:
        mgr.create("cp1")
    except CheckpointExistsError:
        print("duplicate create OK")
    else:
        raise AssertionError("duplicate accepted")

    v1 = mgr.open("cp1")
    print("cp1 root", v1.listdir("/"))
    print("cp1 /dir", v1.listdir("/dir"))
    assert v1.read_bytes("/ROOT.TXT") == b"old root content\n" * 100
    with v1.open("/dir/A.BIN") as f:
        f.seek(10)
        assert f.read(5) == bytes(((i * 17 + 3) & 0xFF) for i in range(10, 15))
        f.seek(2 * 1024 * 1024 - 4)
        assert f.read(4) == bytes(((i * 17 + 3) & 0xFF) for i in range(2 * 1024 * 1024 - 4, 2 * 1024 * 1024))
    assert v1.read_bytes("/KEEP.DAT") == b"K" * (1024 * 1024)
    print("cp1 reads/seek OK")

    fs = PyFatFS(str(IMG))
    tx = fs.transaction()
    tx.writefile("/ROOT.TXT", b"new root content!\n" * 100)
    tx.writefile("/dir/A.BIN", bytes((i * 31 + 9) & 0xFF for i in range(2 * 1024 * 1024)))
    gen = tx.commit()
    print("committed generation", gen)
    fs.close()

    mgr.create("cp2")
    v2 = mgr.open("cp2")
    assert v2.read_bytes("/ROOT.TXT") == b"new root content!\n" * 100
    assert v2.read_bytes("/dir/A.BIN") == bytes((i * 31 + 9) & 0xFF for i in range(2 * 1024 * 1024))
    assert v1.read_bytes("/ROOT.TXT") == b"old root content\n" * 100
    assert v1.read_bytes("/dir/A.BIN") == bytes((i * 17 + 3) & 0xFF for i in range(2 * 1024 * 1024))
    print("old/new views after overwrite OK; store bytes", mgr.usage_bytes())

    try:
        mgr.delete("cp1")
    except CheckpointBusyError:
        print("busy delete OK")
    else:
        raise AssertionError("delete with open view accepted")
    v1.close()
    mgr.delete("cp1")
    try:
        mgr.open("cp1")
    except CheckpointNotFoundError:
        print("deleted name cannot open OK")
    else:
        raise AssertionError("deleted checkpoint opened")
    mgr.create("cp1-new")
    assert mgr.names() == ["cp2", "cp1-new"] or set(mgr.names()) == {"cp2", "cp1-new"}
    v2.close()
    mgr.close()

    mgr2 = CheckpointManager(IMG)
    print("reopened names", mgr2.names())
    assert set(mgr2.names()) == {"cp2", "cp1-new"}
    vr = mgr2.open("cp2")
    assert vr.read_bytes("/ROOT.TXT") == b"new root content!\n" * 100
    assert vr.read_bytes("/dir/A.BIN") == bytes((i * 31 + 9) & 0xFF for i in range(2 * 1024 * 1024))
    vr.close()
    mgr2.close()
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
