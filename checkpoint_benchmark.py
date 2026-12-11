#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end acceptance workload for pyfatfs named FAT32 checkpoints.

The default run creates a actually-allocated 128 MiB FAT32 image containing
96 MiB of immutable pseudo-random data, keeps one long-lived checkpoint, and
then performs 12 rounds.  Each round starts two transactions from the same
volume state; the transactions replace the two 2 MiB batch files with fresh
pseudo-random bytes and both commit.  A new checkpoint is retained after each
round and the previous round's checkpoint is deleted from round 2 onward.

Disk usage is measured with allocated 512-byte blocks (``st_blocks``), not
apparent file size, for the image and the checkpoint store.  The allowed
increment over the pre-first-checkpoint baseline is 32 MiB.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
sys.path.insert(0, str(WORKSPACE))

from pyfatfs.PyFat import PyFat  # noqa: E402
from pyfatfs.PyFatFS import PyFatFS  # noqa: E402
from pyfatfs.checkpoint import (  # noqa: E402
    CheckpointManager,
    _path_actual_blocks,
)

MiB = 1024 * 1024
IMAGE_SIZE = 128 * MiB
STATIC_SIZE = 2 * MiB
STATIC_FILES = 48  # 48 * 2 MiB = 96 MiB
BATCH_SIZE = 2 * MiB
ROUNDS = 12
LONG_NAME = "long-initial"
DISK_LIMIT = 32 * MiB

DEFAULT_WORKDIR = WORKSPACE / ".ckpt-bench"
IMAGE_NAME = "fat32-128m.img"
STORE_NAME = IMAGE_NAME + ".checkpoints"


def round_name(round_number: int) -> str:
    return f"round-{round_number:02d}"


def static_path(index: int) -> str:
    return f"/STATIC/STATIC_{index:02d}.DAT"


def static_seed(index: int) -> int:
    return 0x51A70000 + index * 0x9E3779B1


def initial_batch_seed(which: int) -> int:
    return 0x0B07C4A0 + which * 0x1000


def round_batch_seed(round_number: int, which: int) -> int:
    # which=0 -> BATCH_A, which=1 -> BATCH_B.  Distinct, reproducible.
    return 0xB17C0000 + round_number * 0x10000 + which * 0x1000


def prng_chunks(seed: int, size: int, chunk_size: int = 1 * MiB):
    rng = random.Random(seed)
    done = 0
    while done < size:
        n = min(chunk_size, size - done)
        yield rng.randbytes(n)
        done += n


def write_prng_file(fs: PyFatFS, path: str, seed: int, size: int) -> None:
    fs.create(path, wipe=True)
    with fs.openbin(path, "wb") as fp:
        for chunk in prng_chunks(seed, size):
            fp.write(chunk)


def compare_prng_file(view, path: str, seed: int, size: int,
                      chunk_size: int = 1 * MiB) -> None:
    expected = prng_chunks(seed, size, chunk_size)
    with view.open(path, "rb") as fp:
        for expected_chunk in expected:
            got = fp.read(len(expected_chunk))
            if got != expected_chunk:
                raise AssertionError(
                    f"content mismatch for {path} seed={seed}: "
                    f"expected {len(expected_chunk)} bytes, got {len(got)}"
                )
        tail = fp.read(1)
        if tail:
            raise AssertionError(f"unexpected trailing bytes in {path}")


def usage_bytes(workdir: Path) -> tuple[int, int, int]:
    image = workdir / IMAGE_NAME
    store = workdir / STORE_NAME
    image_usage = _path_actual_blocks(image)
    store_usage = _path_actual_blocks(store)
    return image_usage, store_usage, image_usage + store_usage


def build_image(workdir: Path, static_files: int) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    image = workdir / IMAGE_NAME
    if image.exists():
        image.unlink()
    store = workdir / STORE_NAME
    if store.exists():
        shutil.rmtree(store)

    fd = os.open(image, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.posix_fallocate(fd, 0, IMAGE_SIZE)
    finally:
        os.close(fd)

    allocated = os.stat(image).st_blocks * 512
    if allocated < IMAGE_SIZE:
        raise RuntimeError(f"image not actually allocated: {allocated} < {IMAGE_SIZE}")
    print(f"[setup] preallocated image: {allocated / MiB:.1f} MiB", flush=True)

    pf = PyFat()
    pf.mkfs(
        str(image),
        PyFat.FAT_TYPE_FAT32,
        size=IMAGE_SIZE,
        sector_size=512,
        number_of_fats=2,
        label="CKPT128",
    )
    pf.close()

    fs = PyFatFS(str(image))
    try:
        fs.makedirs("/STATIC", recreate=True)
        for i in range(static_files):
            path = static_path(i)
            t0 = time.monotonic()
            write_prng_file(fs, path, static_seed(i), STATIC_SIZE)
            if (i + 1) % 8 == 0 or i + 1 == static_files:
                print(
                    f"[setup] static files {i + 1}/{static_files} "
                    f"({(i + 1) * STATIC_SIZE // MiB} MiB) "
                    f"last {time.monotonic() - t0:.2f}s",
                    flush=True,
                )
        write_prng_file(fs, "/BATCH_A.DAT", initial_batch_seed(0), BATCH_SIZE)
        write_prng_file(fs, "/BATCH_B.DAT", initial_batch_seed(1), BATCH_SIZE)
    finally:
        fs.close()

    actual = os.stat(image).st_blocks * 512
    print(f"[setup] populated FAT32 image; allocated={actual / MiB:.1f} MiB", flush=True)
    return image


def verify_round_views(mgr: CheckpointManager, round_number: int,
                       static_files: int, full_static: bool = False) -> None:
    long_view = mgr.open(LONG_NAME)
    current_name = round_name(round_number)
    current_view = mgr.open(current_name)
    try:
        long_root = set(long_view.listdir("/"))
        cur_root = set(current_view.listdir("/"))
        required = {"STATIC", "BATCH_A.DAT", "BATCH_B.DAT"}
        if not required.issubset(long_root) or not required.issubset(cur_root):
            raise AssertionError(
                f"round {round_number}: root listing mismatch "
                f"long={sorted(long_root)} current={sorted(cur_root)}"
            )
        long_static = long_view.listdir("/STATIC")
        cur_static = current_view.listdir("/STATIC")
        if len(long_static) != static_files or len(cur_static) != static_files:
            raise AssertionError(
                f"round {round_number}: static count "
                f"long={len(long_static)} current={len(cur_static)} "
                f"expected {static_files}"
            )

        # The long checkpoint must retain the original batch bytes.
        compare_prng_file(long_view, "/BATCH_A.DAT", initial_batch_seed(0), BATCH_SIZE)
        compare_prng_file(long_view, "/BATCH_B.DAT", initial_batch_seed(1), BATCH_SIZE)

        # The current checkpoint must contain this round's committed bytes.
        compare_prng_file(
            current_view, "/BATCH_A.DAT", round_batch_seed(round_number, 0), BATCH_SIZE
        )
        compare_prng_file(
            current_view, "/BATCH_B.DAT", round_batch_seed(round_number, 1), BATCH_SIZE
        )

        if full_static:
            indices = range(static_files)
        else:
            # One immutable 2 MiB file per round, spread across the set.
            indices = [(round_number - 1) % static_files]
        for i in indices:
            compare_prng_file(
                long_view, static_path(i), static_seed(i), STATIC_SIZE
            )
            compare_prng_file(
                current_view, static_path(i), static_seed(i), STATIC_SIZE
            )
        print(
            f"[verify] round {round_number}: directories and batch bytes OK"
            + ("; all static files OK" if full_static else f"; static#{indices[0]} OK"),
            flush=True,
        )
    finally:
        long_view.close()
        current_view.close()


def run_workload(workdir: Path, rounds: int, static_files: int) -> int:
    build_image(workdir, static_files)

    mgr = CheckpointManager(workdir / IMAGE_NAME)
    image_usage0, store_usage0, baseline = usage_bytes(workdir)
    print(
        f"[baseline] image={image_usage0 / MiB:.3f} MiB "
        f"store={store_usage0 / MiB:.3f} MiB total={baseline / MiB:.3f} MiB",
        flush=True,
    )

    mgr.create(LONG_NAME)
    print(f"[checkpoint] created long-lived {LONG_NAME!r}", flush=True)

    fs = PyFatFS(str(workdir / IMAGE_NAME))
    max_delta = 0
    try:
        for round_number in range(1, rounds + 1):
            t0 = time.monotonic()
            # Create both transactions before either commits so both capture
            # the same starting volume generation/image state.
            tx_a = fs.transaction()
            tx_b = fs.transaction()
            tx_a.writefile(
                "/BATCH_A.DAT",
                b"".join(prng_chunks(round_batch_seed(round_number, 0), BATCH_SIZE)),
            )
            tx_b.writefile(
                "/BATCH_B.DAT",
                b"".join(prng_chunks(round_batch_seed(round_number, 1), BATCH_SIZE)),
            )
            gen_a = tx_a.commit()
            gen_b = tx_b.commit()
            del tx_a, tx_b
            print(
                f"[round {round_number}] two transactions committed "
                f"(generations {gen_a}, {gen_b}) in {time.monotonic() - t0:.2f}s",
                flush=True,
            )

            current_name = round_name(round_number)
            mgr.create(current_name)
            verify_round_views(mgr, round_number, static_files)

            if round_number >= 2:
                previous = round_name(round_number - 1)
                mgr.delete(previous)
                print(f"[checkpoint] deleted previous {previous!r}", flush=True)

            image_usage, store_usage, total_usage = usage_bytes(workdir)
            delta = total_usage - baseline
            max_delta = max(max_delta, delta)
            status = "OK" if delta <= DISK_LIMIT else "LIMIT FAIL"
            print(
                f"[disk] round={round_number} image={image_usage / MiB:.3f} MiB "
                f"store={store_usage / MiB:.3f} MiB delta={delta / MiB:.3f} MiB "
                f"limit=32.000 MiB -> {status}",
                flush=True,
            )
            if delta > DISK_LIMIT:
                raise RuntimeError(
                    f"disk increment {delta} bytes exceeds {DISK_LIMIT} bytes"
                )
    finally:
        fs.close()
        mgr.close()

    print(f"[disk] maximum increment during rounds: {max_delta / MiB:.3f} MiB", flush=True)

    # True new-process reopen: recover registry/COW logs and verify both
    # surviving checkpoints from scratch.
    print("[reopen] launching separate verification process", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--verify-reopen",
            "--workdir",
            str(workdir),
            "--rounds",
            str(rounds),
            "--static-files",
            str(static_files),
        ],
        check=True,
    )
    if result.returncode != 0:
        return result.returncode

    _, store_usage, final_usage = usage_bytes(workdir)
    final_delta = final_usage - baseline
    print(
        f"[disk] after reopen total={final_usage / MiB:.3f} MiB "
        f"store={store_usage / MiB:.3f} MiB delta={final_delta / MiB:.3f} MiB",
        flush=True,
    )
    if final_delta > DISK_LIMIT:
        raise RuntimeError("final reopen disk increment exceeds 32 MiB")

    print("BENCHMARK PASS", flush=True)
    return 0


def verify_reopen(workdir: Path, rounds: int, static_files: int) -> int:
    image = workdir / IMAGE_NAME
    mgr = CheckpointManager(image)
    try:
        names = mgr.names()
        expected = {LONG_NAME, round_name(rounds)}
        print(f"[reopen] recovered checkpoints: {names}", flush=True)
        if set(names) != expected:
            raise AssertionError(f"expected {sorted(expected)}, got {sorted(names)}")

        long_view = mgr.open(LONG_NAME)
        current_view = mgr.open(round_name(rounds))
        try:
            if len(long_view.listdir("/STATIC")) != static_files:
                raise AssertionError("long static directory count wrong after reopen")
            if len(current_view.listdir("/STATIC")) != static_files:
                raise AssertionError("current static directory count wrong after reopen")

            print("[reopen] verifying all 96+ MiB static data in long checkpoint", flush=True)
            for i in range(static_files):
                compare_prng_file(
                    long_view, static_path(i), static_seed(i), STATIC_SIZE
                )
            print("[reopen] all immutable static files in long checkpoint OK", flush=True)

            for i in range(static_files):
                compare_prng_file(
                    current_view, static_path(i), static_seed(i), STATIC_SIZE
                )
            print("[reopen] all immutable static files in current checkpoint OK", flush=True)

            compare_prng_file(long_view, "/BATCH_A.DAT", initial_batch_seed(0), BATCH_SIZE)
            compare_prng_file(long_view, "/BATCH_B.DAT", initial_batch_seed(1), BATCH_SIZE)
            compare_prng_file(
                current_view, "/BATCH_A.DAT", round_batch_seed(rounds, 0), BATCH_SIZE
            )
            compare_prng_file(
                current_view, "/BATCH_B.DAT", round_batch_seed(rounds, 1), BATCH_SIZE
            )
            print("[reopen] long initial batch bytes and current final bytes OK", flush=True)

            # Seek spot checks after reopen.
            with long_view.open("/BATCH_B.DAT") as fp:
                fp.seek(BATCH_SIZE - 16)
                got = fp.read(16)
                expected_tail = b"".join(prng_chunks(initial_batch_seed(1), BATCH_SIZE))[-16:]
                if got != expected_tail:
                    raise AssertionError("long seek/tail mismatch after reopen")
            with current_view.open("/BATCH_A.DAT") as fp:
                fp.seek(1234567)
                got = fp.read(64)
                expected_at = b"".join(
                    prng_chunks(round_batch_seed(rounds, 0), BATCH_SIZE)
                )[1234567:1234567 + 64]
                if got != expected_at:
                    raise AssertionError("current seek offset mismatch after reopen")
            print("[reopen] seek/offset checks OK", flush=True)
        finally:
            long_view.close()
            current_view.close()

        image_usage, store_usage, total = usage_bytes(workdir)
        # Baseline is reconstructed from the fixed pre-checkpoint image size
        # plus the tiny initial store; the parent compares against its own
        # measured baseline.  Emit a machine-readable line for log parsing.
        print(
            "REOPEN_METRICS "
            + json.dumps({
                "image_bytes": image_usage,
                "store_bytes": store_usage,
                "total_bytes": total,
            }),
            flush=True,
        )
        print("REOPEN VERIFY PASS", flush=True)
        return 0
    finally:
        mgr.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--static-files", type=int, default=STATIC_FILES)
    parser.add_argument("--verify-reopen", action="store_true")
    args = parser.parse_args(argv)

    if args.static_files * STATIC_SIZE > 96 * MiB and args.static_files != STATIC_FILES:
        # Allow larger quick tests only explicitly; default workload is exact.
        pass
    if args.verify_reopen:
        return verify_reopen(args.workdir, args.rounds, args.static_files)
    if args.rounds < 1 or args.static_files <= 0:
        parser.error("rounds and static-files must be positive")
    return run_workload(args.workdir, args.rounds, args.static_files)


if __name__ == "__main__":
    raise SystemExit(main())
