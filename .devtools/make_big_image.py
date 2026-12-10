#!/usr/bin/env python3
"""Create the >=2GiB exFAT card image with a 512MiB video file and a
small companion file, for the RSS streaming verification."""
import os
import sys

sys.path.insert(0, "/workspace/tests")
sys.path.insert(0, "/workspace")

from exfat_builder import ExFatImageBuilder  # noqa: E402

IMG = "/workspace/.devtools/refs/big_2g.img"
VIDEO_SIZE = 512 * 1024 * 1024
CLUSTER = 32 * 1024

if os.path.exists(IMG):
    os.remove(IMG)

b = ExFatImageBuilder(IMG, cluster_size=CLUSTER, cluster_count=66000,
                      label="BIGCARD")

# 1 MiB repeating pattern: bytes 0..255 repeated 4096 times.  Every byte
# is independently predictable and verification stays cheap.
PAT1M = bytes(range(256)) * 4096
assert len(PAT1M) == 1 << 20


def pattern_fn(cluster_index, off, length):
    pos = (cluster_index * CLUSTER + off) % len(PAT1M)
    return PAT1M[pos:pos + length]


node = b.add_pattern_file("/VIDEO_512M.MP4", VIDEO_SIZE,
                          pattern_fn=pattern_fn, fragmented=False,
                          contiguous=True)
print("video node chain clusters:", len(node.chain),
      "first:", node.chain[0], "size:", node.size)

b.add_file("/SMALL.TXT", b"small companion file\n" * 10, contiguous=True)
b.add_file("/DIR/NOTE.TXT", b"nested small file\n" * 3, contiguous=True)

b.build()
print("built", IMG, "apparent size", os.path.getsize(IMG),
      "bytes (%.2f GiB)" % (os.path.getsize(IMG) / 1024**3))
