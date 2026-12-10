#!/usr/bin/env python3
"""Build a rich small exFAT image with the test builder and exercise the
new pyfatfs ExFat reader end-to-end."""
import os
import sys
import struct

sys.path.insert(0, "/workspace/tests")
sys.path.insert(0, "/workspace")

from exfat_builder import ExFatImageBuilder  # noqa: E402
from pyfatfs.PyFatFS import PyFatFS  # noqa: E402

IMG = "/workspace/.devtools/refs/rich_small.img"
if os.path.exists(IMG):
    os.remove(IMG)

b = ExFatImageBuilder(IMG, cluster_size=4096, cluster_count=4096,
                      label="CAMCARD")
b.add_file("/README.TXT", b"Hello exFAT world!\n" * 10, contiguous=True)
b.add_file("/This is a very long camera video name.MP4",
           bytes((i * 7 + 3) & 0xFF for i in range(5000)),
           contiguous=True)
b.add_file("/photos/照片_2026-12-10_视频.MP4",
           bytes((i * 13) & 0xFF for i in range(20000)),
           fragmented=True)
b.add_file("/photos/café_★_emoji_🎥.txt", "café ★ 🎥\n".encode("utf-8") * 5,
           contiguous=False, fragmented=True)
b.add_file("/movies/clip_A.mov", b"A" * 100000, fragmented=True)
b.add_file("/EMPTY.DAT", b"", contiguous=True)
b.build()
print("built", IMG, os.path.getsize(IMG), "bytes")

fs = PyFatFS(IMG)
print("FS type:", type(fs).__name__)
print("root listdir:", fs.listdir("/"))
print("photos:", fs.listdir("/photos"))
print("movies:", fs.listdir("/movies"))
print("getsize README:", fs.getsize("/README.TXT"))
info = fs.getinfo("/photos/照片_2026-12-10_视频.MP4")
print("info name/size/is_dir:", info.get("basic", "name"),
      info.get("details", "size"), info.get("basic", "is_dir"))

# Verify contents
def read_all(path, chunk=4096):
    out = []
    with fs.openbin(path) as f:
        while True:
            c = f.read(chunk)
            if not c:
                break
            out.append(c)
    return b"".join(out)

assert read_all("/README.TXT") == b"Hello exFAT world!\n" * 10
expected_long = bytes((i * 7 + 3) & 0xFF for i in range(5000))
assert read_all("/This is a very long camera video name.MP4") == expected_long
expected_photo = bytes((i * 13) & 0xFF for i in range(20000))
got = read_all("/photos/照片_2026-12-10_视频.MP4")
assert got == expected_photo, (len(got), )
expected_emoji = "café ★ 🎥\n".encode("utf-8") * 5
assert read_all("/photos/café_★_emoji_🎥.txt") == expected_emoji
assert read_all("/movies/clip_A.mov") == b"A" * 100000
assert read_all("/EMPTY.DAT") == b""
print("ALL CONTENT CHECKS PASSED")

# Seek/re-read consistency
f = fs.openbin("/movies/clip_A.mov")
f.seek(12345)
assert f.read(100) == b"A" * 100
f.seek(0)
assert f.read(50) == b"A" * 50
f.seek(99999)
assert f.read(10) == b"A" * 1
assert f.read(10) == b""  # EOF, no fabrication
print("SEEK/EOF CHECKS PASSED")
f.close()
fs.close()
print("DONE")
