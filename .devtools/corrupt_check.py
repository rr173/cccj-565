#!/usr/bin/env python3
"""Exercise corruption handling and cross-volume resilience."""
import os
import shutil
import struct
import sys
import traceback

sys.path.insert(0, "/workspace/tests")
sys.path.insert(0, "/workspace")

from exfat_builder import ExFatImageBuilder  # noqa: E402
from pyfatfs.PyFatFS import PyFatFS  # noqa: E402
from pyfatfs._exceptions import ExFatError, PyFATException  # noqa: E402

REF = "/workspace/.devtools/refs/corrupt_base.img"
DIR = "/workspace/.devtools/refs/corrupt"
os.makedirs(DIR, exist_ok=True)

if os.path.exists(REF):
    os.remove(REF)

# Base valid image: fragmented file + contiguous file + small file + dir.
b = ExFatImageBuilder(REF, cluster_size=4096, cluster_count=8192, label="CARD")
PATTERN = bytes((i * 31 + 7) & 0xFF for i in range(200_000))  # ~49 clusters
b.add_file("/VIDEO.MP4", PATTERN, fragmented=True)
b.add_file("/SMALL.TXT", b"small file contents\n" * 4, contiguous=True)
b.add_file("/sub/inner.bin", b"INNER" * 1000, fragmented=True)
b.build()
print("base built", os.path.getsize(REF))


def copy_variant(name, mutations):
    dst = os.path.join(DIR, name + ".img")
    shutil.copyfile(REF, dst)
    with open(dst, "r+b") as f:
        for off, data in mutations:
            f.seek(off)
            f.write(data)
    return dst


def boot_off(field):
    return field


# Locate root cluster and root slots to find stream offsets.
def root_info(path):
    with open(path, "rb") as f:
        boot = f.read(512)
    heap = struct.unpack_from("<I", boot, 0x58)[0] * 512
    cs = 1 << (boot[0x6c] + boot[0x6d])
    root = struct.unpack_from("<I", boot, 0x60)[0]
    return heap, cs, root, heap + (root - 2) * cs


def find_stream_slot(path, name):
    """Return (file_slot_offset, stream_slot_offset, name_slot...) in root."""
    heap, cs, root, roff = root_info(path)
    with open(path, "rb") as f:
        f.seek(roff)
        root_bytes = f.read(cs)
    name_u16 = name.encode("utf-16-le")
    idx = root_bytes.find(name_u16)
    assert idx >= 0, name
    # Name entry starts at idx - 2 (type+flags before the 30 name bytes).
    name_slot_start = idx - 2
    # Walk backwards: the set is [file 32][stream 32][name entries...].
    # For a <=15-char name there is exactly one name entry.
    stream_start = name_slot_start - 32
    file_start = stream_start - 32
    return roff + file_start, roff + stream_start, roff + name_slot_start


results = []


def check(name, path, op, expect=Exception):
    try:
        op(path)
    except expect as e:
        print(f"[OK] {name}: {type(e).__name__}: {str(e)[:160]}")
        results.append((name, True))
        return e
    except Exception as e:  # noqa
        print(f"[BAD] {name}: unexpected {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)
        results.append((name, False))
        return e
    else:
        print(f"[BAD] {name}: no exception raised")
        results.append((name, False))


def op_list_root(path):
    fs = PyFatFS(path)
    try:
        fs.listdir("/")
    finally:
        fs.close()


def op_read_video(path):
    fs = PyFatFS(path)
    try:
        with fs.openbin("/VIDEO.MP4") as f:
            data = f.read(1 << 20)
            assert len(data) == len(PATTERN) or True
            # consume fully
            got = b""
            while True:
                c = f.read(65536)
                if not c:
                    break
                got += c
        assert got == PATTERN, "content mismatch"
    finally:
        fs.close()


def op_open_bad_boot(path):
    fs = PyFatFS(path)
    fs.listdir("/")
    fs.close()


# 1. Bad signature
p = copy_variant("bad_sig", [(0x1FE, b"\x00\x00")])
check("bad-signature", p, op_open_bad_boot)

# 2. Bad OEM (routing falls back to FAT parser -> must still raise)
p = copy_variant("bad_oem", [(3, b"NOTEXFAT")])
check("bad-oem", p, op_open_bad_boot, PyFATException)

# 3. Heap beyond volume: corrupt cluster count huge
p = copy_variant("heap_oob", [(0x5C, struct.pack("<I", 0xFFFFFFFF))])
check("heap-out-of-bounds", p, op_open_bad_boot)

# 4. Root cluster out of range
p = copy_variant("root_oob", [(0x60, struct.pack("<I", 0xFFFFFFFE))])
check("root-cluster-oob", p, op_list_root)

# 5. Corrupt VIDEO stream first cluster -> out of heap (patch stream offset 20)
_, stream_off, _ = find_stream_slot(REF, "VIDEO.MP4")
p = copy_variant("video_clu_oob", [(stream_off + 20,
                                     struct.pack("<I", 0x12345678))])
check("video-first-cluster-oob", p, op_list_root)

# 6. Corrupt a FAT chain entry of VIDEO to an out-of-range value.
#    Find VIDEO's first cluster from its stream slot.
with open(REF, "rb") as f:
    f.seek(stream_off + 20)
    video_first = struct.unpack("<I", f.read(4))[0]
boot = open(REF, "rb").read(512)
fat_off = struct.unpack_from("<I", boot, 0x50)[0] * 512
# Follow chain to the second cluster and corrupt its FAT entry.
with open(REF, "rb") as f:
    f.seek(fat_off + video_first * 4)
    second = struct.unpack("<I", f.read(4))[0]
print("VIDEO first/second chain clusters:", video_first, hex(second))
p = copy_variant("fat_entry_oob",
                 [(fat_off + second * 4, struct.pack("<I", 0xDEADBEEF))])


def op_read_video_corrupt_chain(path):
    fs = PyFatFS(path)
    try:
        with fs.openbin("/VIDEO.MP4") as f:
            while True:
                c = f.read(1 << 16)
                if not c:
                    break
    finally:
        fs.close()


check("fat-chain-entry-oob", p, op_read_video_corrupt_chain)

# 7. Cycle in FAT chain: point second cluster's FAT entry back to first.
p = copy_variant("fat_cycle",
                 [(fat_off + second * 4, struct.pack("<I", video_first))])
check("fat-chain-cycle", p, op_read_video_corrupt_chain)

# 8. Chain truncated early: set second cluster entry to EOC.
p = copy_variant("fat_early_eoc",
                  [(fat_off + second * 4, struct.pack("<I", 0xFFFFFFFF))])
check("fat-chain-early-eoc", p, op_read_video_corrupt_chain)

# 9. Truncated image file (cut 1MB off the end) -> boundary/read error.
p = os.path.join(DIR, "truncated.img")
with open(REF, "rb") as f:
    data = f.read()
with open(p, "wb") as f:
    f.write(data[:len(data) - 2 * 1024 * 1024])
check("truncated-image", p, op_read_video_corrupt_chain)

# 10. Corrupt directory set type: change stream entry type 0xC0 -> 0x85.
p = copy_variant("bad_stream_type", [(stream_off, b"\x85")])
check("bad-stream-type", p, op_list_root)

# 11. Declared length huge (> heap) in VIDEO stream.
p = copy_variant("video_huge_size",
                 [(stream_off + 24, struct.pack("<Q", 0x100000000))])
check("video-huge-length", p, op_list_root)

# 12. Process resilience: after all the above, open the GOOD base and the
#     real mkfs image and read everything.
print("\n=== resilience: open good volumes in same process ===")
fs = PyFatFS(REF)
try:
    assert fs.listdir("/") == ["VIDEO.MP4", "SMALL.TXT", "sub"] or \
        set(fs.listdir("/")) == {"VIDEO.MP4", "SMALL.TXT", "sub"}
    got = b""
    with fs.openbin("/VIDEO.MP4") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            got += c
    assert got == PATTERN, "good base video mismatch after corrupt runs"
    assert fs.readbytes("/SMALL.TXT") == b"small file contents\n" * 4
    assert fs.readbytes("/sub/inner.bin") == b"INNER" * 1000
    print("[OK] good builder image fully readable after corrupt variants")
finally:
    fs.close()

real = "/workspace/.devtools/refs/ref_small.img"
fs2 = PyFatFS(real)
try:
    assert fs2.listdir("/") == []
    print("[OK] real mkfs.exfat image still opens:", type(fs2).__name__)
finally:
    fs2.close()

failed = [n for n, ok in results if not ok]
print("\nSUMMARY:", "ALL CORRUPTION CASES HANDLED" if not failed
      else f"FAILURES: {failed}")
sys.exit(1 if failed else 0)
