#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Crash/recovery tests for named FAT32 checkpoints.

The parent builds small FAT32 variants, runs a child driver that is killed at
a precise persistence point (or exits through a pyfatfs crash point), then
reopens the checkpoint manager and verifies the recovery contract:

* confirmed checkpoints survive;
* confirmed deletions do not reappear and their names are reusable;
* unconfirmed create/delete may be undone or fully applied;
* recovered checkpoint bytes belong to one committed state;
* checkpoint create/read/delete still work after recovery;
* a crashed transaction is replayed by pyfatfs and the old checkpoint remains.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

from pyfatfs.PyFat import PyFat  # noqa: E402
from pyfatfs.PyFatFS import PyFatFS  # noqa: E402
from pyfatfs.checkpoint import (  # noqa: E402
    CheckpointManager,
    CheckpointNotFoundError,
)

WORK = Path("/workspace/.ckpt-crash")
MiB = 1024 * 1024
SCRIPT = Path(__file__).resolve()

OLD_A = random.Random(11).randbytes(1 * MiB)
OLD_B = random.Random(22).randbytes(1 * MiB)
OLD_SMALL = b"small crash baseline\n" * 100
NEW_A = random.Random(99).randbytes(1 * MiB)


def make_base_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    os.posix_fallocate(fd, 0, 64 * MiB)
    os.close(fd)

    pf = PyFat()
    pf.mkfs(str(path), PyFat.FAT_TYPE_FAT32, size=64 * MiB, sector_size=512,
            number_of_fats=2, label="CRASH")
    pf.close()

    fs = PyFatFS(str(path))
    try:
        fs.makedirs("/DATA", recreate=True)
        fs.writebytes("/DATA/A.BIN", OLD_A)
        fs.writebytes("/DATA/B.BIN", OLD_B)
        fs.writebytes("/SMALL.TXT", OLD_SMALL)
    finally:
        fs.close()


def variant_dir(name: str) -> Path:
    return WORK / name


def image_for(name: str) -> Path:
    return variant_dir(name) / "img.img"


def prepare_copy(name: str) -> Path:
    vdir = variant_dir(name)
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True)
    shutil.copyfile(WORK / "base.img", image_for(name))
    return image_for(name)


def init_manager(image: Path):
    mgr = CheckpointManager(image)
    mgr.close()


def run_child(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--child", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )


def assert_manager_usable(image: Path) -> CheckpointManager:
    mgr = CheckpointManager(image)
    cp = mgr.create("recovery-probe")
    view = cp.open()
    try:
        assert view.listdir("/")
        assert view.read_bytes("/SMALL.TXT") == OLD_SMALL
    finally:
        view.close()
    mgr.delete("recovery-probe")
    return mgr


def test_create_crash(stage: str, expect_confirmed: bool) -> None:
    name = f"create-{stage}"
    image = prepare_copy(name)
    init_manager(image)

    proc = run_child("create", "--image", str(image), "--stage", stage)
    print(f"[{name}] child rc={proc.returncode}")
    if proc.returncode not in (-signal.SIGKILL, 0):
        print(proc.stdout)
        raise AssertionError(f"child unexpected exit {proc.returncode}")
    if proc.returncode == 0:
        print(proc.stdout)
        raise AssertionError("child did not crash")

    mgr = CheckpointManager(image)
    try:
        names = mgr.names()
        print(f"[{name}] recovered names={names}")
        if expect_confirmed:
            assert "cp-crash" in names
            view = mgr.open("cp-crash")
            try:
                assert view.read_bytes("/SMALL.TXT") == OLD_SMALL
                assert view.read_bytes("/DATA/A.BIN") == OLD_A
            finally:
                view.close()
            mgr.delete("cp-crash")
        else:
            assert names == [], names
            cp_root = image.with_name(image.name + ".checkpoints") / "cp"
            assert not any(cp_root.iterdir()), "orphan checkpoint directory survived"
        mgr.create("after-crash")
        v = mgr.open("after-crash")
        v.close()
        mgr.delete("after-crash")
    finally:
        mgr.close()
    print(f"[{name}] PASS")


def test_delete_crash(stage: str, expect_deleted: bool) -> None:
    name = f"delete-{stage}"
    image = prepare_copy(name)
    mgr = CheckpointManager(image)
    mgr.create("keep")
    mgr.create("victim")
    mgr.close()

    proc = run_child("delete", "--image", str(image), "--stage", stage)
    print(f"[{name}] child rc={proc.returncode}")
    if proc.returncode not in (-signal.SIGKILL, 0):
        print(proc.stdout)
        raise AssertionError(f"child unexpected exit {proc.returncode}")
    if proc.returncode == 0:
        print(proc.stdout)
        raise AssertionError("child did not crash")

    mgr = CheckpointManager(image)
    try:
        names = mgr.names()
        print(f"[{name}] recovered names={names}")
        assert "keep" in names
        keep = mgr.open("keep")
        try:
            assert keep.read_bytes("/SMALL.TXT") == OLD_SMALL
        finally:
            keep.close()

        if expect_deleted:
            assert "victim" not in names
            try:
                mgr.open("victim")
            except CheckpointNotFoundError:
                pass
            else:
                raise AssertionError("confirmed-deleted checkpoint reopened")
            # Name must be reusable immediately after recovery.
            mgr.create("victim")
            v = mgr.open("victim")
            assert v.read_bytes("/SMALL.TXT") == OLD_SMALL
            v.close()
            mgr.delete("victim")
        else:
            assert "victim" in names
            victim = mgr.open("victim")
            try:
                assert victim.read_bytes("/DATA/B.BIN") == OLD_B
            finally:
                victim.close()
            mgr.delete("victim")

        mgr.create("post-recovery")
        mgr.delete("post-recovery")
    finally:
        mgr.close()
    print(f"[{name}] PASS")


def test_transaction_crash(crash_point: str) -> None:
    name = f"tx-{crash_point}"
    image = prepare_copy(name)
    mgr = CheckpointManager(image)
    mgr.create("snap")
    mgr.close()

    proc = run_child("tx", "--image", str(image), "--stage", crash_point)
    print(f"[{name}] child rc={proc.returncode}")
    if proc.returncode == 0:
        print(proc.stdout)
        raise AssertionError("crash point did not fail the child")
    # The injected Transaction crash is a RuntimeError; the child exits 1.
    if "Injected crash" not in proc.stdout and "RuntimeError" not in proc.stdout:
        print(proc.stdout[-4000:])
        raise AssertionError("child failed for an unexpected reason")

    mgr = CheckpointManager(image)
    try:
        # Old checkpoint remains readable before/after pyfatfs replay.
        snap = mgr.open("snap")
        try:
            assert snap.read_bytes("/DATA/A.BIN") == OLD_A
            assert set(snap.listdir("/DATA")) == {"A.BIN", "B.BIN"}
        finally:
            snap.close()

        fs = PyFatFS(str(image))
        try:
            current_a = fs.readbytes("/DATA/A.BIN")
            assert current_a == NEW_A, "committed transaction was not recovered"
            assert fs.readbytes("/DATA/B.BIN") == OLD_B
        finally:
            fs.close()

        snap = mgr.open("snap")
        try:
            assert snap.read_bytes("/DATA/A.BIN") == OLD_A
            assert snap.read_bytes("/DATA/B.BIN") == OLD_B
            assert snap.listdir("/") is not None
        finally:
            snap.close()

        mgr.create("after-tx-recovery")
        v = mgr.open("after-tx-recovery")
        try:
            assert v.read_bytes("/DATA/A.BIN") == NEW_A
            assert v.read_bytes("/DATA/B.BIN") == OLD_B
        finally:
            v.close()
        mgr.delete("after-tx-recovery")
    finally:
        mgr.close()
    print(f"[{name}] PASS")


# ---------------------------------------------------------------------------
# Child drivers
# ---------------------------------------------------------------------------

def child_create(image: Path, stage: str) -> int:
    import pyfatfs.checkpoint as ck

    if stage in ("before-state-replace", "after-state-replace"):
        original_replace = os.replace

        def patched_replace(src, dst):
            if str(dst).endswith("state.json") and stage == "before-state-replace":
                os.kill(os.getpid(), signal.SIGKILL)
            result = original_replace(src, dst)
            if str(dst).endswith("state.json") and stage == "after-state-replace":
                os.kill(os.getpid(), signal.SIGKILL)
            return result

        ck.os.replace = patched_replace  # type: ignore[attr-defined]

    mgr = CheckpointManager(image)
    mgr.create("cp-crash")
    print("child create completed")
    return 0


def child_delete(image: Path, stage: str) -> int:
    import pyfatfs.checkpoint as ck

    if stage in ("before-state-replace", "after-state-replace"):
        original_replace = os.replace

        def patched_replace(src, dst):
            if stage == "before-state-replace" and str(dst).endswith("state.json"):
                # Kill before performing the rename.
                os.kill(os.getpid(), signal.SIGKILL)
            result = original_replace(src, dst)
            if stage == "after-state-replace" and str(dst).endswith("state.json"):
                os.kill(os.getpid(), signal.SIGKILL)
            return result

        ck.os.replace = patched_replace  # type: ignore[attr-defined]

    mgr = CheckpointManager(image)
    mgr.delete("victim")
    print("child delete completed")
    return 0


def child_tx(image: Path, stage: str) -> int:
    from pyfatfs.Transaction import set_crash_point
    from pyfatfs.PyFatFS import PyFatFS

    mgr = CheckpointManager(image)
    fs = PyFatFS(str(image))
    set_crash_point(stage)
    tx = fs.transaction()
    tx.writefile("/DATA/A.BIN", NEW_A)
    tx.commit()
    print("child tx completed unexpectedly")
    return 0


def main_parent() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    make_base_image(WORK / "base.img")
    print("base crash image ready", flush=True)

    test_create_crash("before-state-replace", expect_confirmed=False)
    test_create_crash("after-state-replace", expect_confirmed=True)
    test_delete_crash("before-state-replace", expect_deleted=False)
    test_delete_crash("after-state-replace", expect_deleted=True)
    test_transaction_crash("after_anchor_commit")
    test_transaction_crash("after_replay_live")

    print("CRASH RECOVERY ALL PASS")
    return 0


def main_child(args) -> int:
    image = Path(args.image)
    if args.child == "create":
        return child_create(image, args.stage)
    if args.child == "delete":
        return child_delete(image, args.stage)
    if args.child == "tx":
        return child_tx(image, args.stage)
    raise ValueError(args.child)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=["create", "delete", "tx"])
    parser.add_argument("--image")
    parser.add_argument("--stage")
    args = parser.parse_args()
    if args.child:
        raise SystemExit(main_child(args))
    raise SystemExit(main_parent())
