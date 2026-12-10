#!/usr/bin/env python3
"""Verify the memory bound and full-byte correctness for the 512MiB file
using <=1MiB sequential requests, then read another small file."""
import os
import sys
import threading
import time

sys.path.insert(0, "/workspace")

from pyfatfs.PyFatFS import PyFatFS  # noqa: E402

IMG = "/workspace/.devtools/refs/big_2g.img"
VIDEO = "/VIDEO_512M.MP4"
EXPECTED_SIZE = 512 * 1024 * 1024
CHUNK = 1 << 20  # 1 MiB maximum request
PAT1M = bytes(range(256)) * 4096


def rss_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return -1
    return -1


class RssSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._stop_evt = threading.Event()
        self.peak_kb = rss_kb()
        self.samples = []

    def run(self):
        while not self._stop_evt.is_set():
            r = rss_kb()
            if r > 0:
                self.samples.append(r)
                if r > self.peak_kb:
                    self.peak_kb = r
            self._stop_evt.wait(0.02)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2)


def main():
    fs = PyFatFS(IMG)
    print("FS class:", type(fs).__name__)
    names = fs.listdir("/")
    print("root entries:", names)
    assert "VIDEO_512M.MP4" in names and "SMALL.TXT" in names

    assert fs.getsize(VIDEO) == EXPECTED_SIZE

    # Baseline is taken AFTER opening/browsing, immediately before reads.
    baseline_kb = rss_kb()
    print(f"RSS baseline before reads: {baseline_kb / 1024:.1f} MiB")

    sampler = RssSampler()
    sampler.start()
    t0 = time.monotonic()
    total = 0
    chunks_checked = 0
    with fs.openbin(VIDEO) as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            assert len(chunk) <= CHUNK, "request over 1 MiB"
            # The pattern repeats every 1 MiB and requests are exactly
            # 1 MiB aligned for this size.
            assert chunk == PAT1M, (
                f"byte mismatch at offset {total}: got {chunk[:16].hex()} "
                f"expected {PAT1M[:16].hex()}")
            total += len(chunk)
            chunks_checked += 1
    elapsed = time.monotonic() - t0
    sampler.stop()

    assert total == EXPECTED_SIZE, (total, EXPECTED_SIZE)
    print(f"consumed {total} bytes in {chunks_checked} reads "
          f"({elapsed:.1f}s, {total / elapsed / 1e6:.1f} MiB/s)")

    peak_kb = sampler.peak_kb
    delta_mib = (peak_kb - baseline_kb) / 1024
    print(f"RSS peak during reads: {peak_kb / 1024:.1f} MiB; "
          f"peak delta vs baseline: {delta_mib:.2f} MiB (limit 64 MiB)")
    import resource
    print("ru_maxrss (KiB, peak since process start):",
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    # Must still be able to read another small file in the same process.
    small = fs.readbytes("/SMALL.TXT")
    assert small == b"small companion file\n" * 10, small[:40]
    nested = fs.readbytes("/DIR/NOTE.TXT")
    assert nested == b"nested small file\n" * 3
    print("post-read small files OK:", small.decode().strip()[:40])

    fs.close()

    if delta_mib > 64:
        print("RSS LIMIT FAIL")
        return 1
    print("RSS LIMIT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
