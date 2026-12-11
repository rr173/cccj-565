# -*- coding: utf-8 -*-
"""Named, crash-safe checkpoints for writable FAT32 images.

This module provides a small checkpoint manager around a raw FAT32 image.

Design summary
--------------

* The FAT32 image remains the ordinary, live volume used by :mod:`pyfatfs`.
* A checkpoint does not copy the whole volume.  At creation it records the
  FAT32 geometry and a bitmap of every sector reachable from the FAT (reserved
  boot/FAT sectors and sectors belonging to allocated clusters).
* When a managed pyfatfs write is about to overwrite one of those sectors for
  the first time after a checkpoint was created, the previous sector is
  appended to that checkpoint's checksummed sector log and fsynced before the
  live image is modified.
* A checkpoint view reads through an overlay: preserved sectors come from
  the checkpoint log; all other sectors come from the current image.  Because
  the view parses the preserved FAT/directory state itself, it always sees
  the complete committed state at checkpoint creation.
* Checkpoint registry updates are atomic ``state.json`` replacements.  Each
  checkpoint also has a shared ``view.lock``; deleting a checkpoint requires
  an exclusive lock, so a checkpoint with an open view cannot be deleted.

The optional pyfatfs hook routes writable ``PyFat`` opens through
:class:`ManagedImageFile`.  The hook is installed automatically when a
:class:`CheckpointManager` is constructed.  Checkpoint reading itself only
uses the Python standard library.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import posixpath
import shutil
import struct
import threading
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

__all__ = [
    "CheckpointManager",
    "Checkpoint",
    "CheckpointView",
    "CheckpointFile",
    "CheckpointInfo",
    "CheckpointError",
    "CheckpointExistsError",
    "CheckpointNotFoundError",
    "CheckpointBusyError",
    "CheckpointFormatError",
    "install_pyfatfs_hook",
]

MiB = 1024 * 1024

STATE_FILENAME = "state.json"
STATE_LOCK_FILENAME = "state.lock"
VOLUME_LOCK_FILENAME = "volume.lock"
COMMIT_LOCK_FILENAME = "commit.lock"
CP_DIRNAME = "cp"

STATE_FORMAT = "pyfatfs-fat32-checkpoints/1"
MANIFEST_FORMAT = "pyfatfs-fat32-checkpoint/1"
SECTOR_RECORD_MAGIC = b"CKS1"
# <magic 4, sector Q, payload length I, crc32 I>
SECTOR_RECORD_HEADER = struct.Struct("<4sQII")
SECTOR_RECORD_HEADER_SIZE = SECTOR_RECORD_HEADER.size

# FAT attributes.
ATTR_READ_ONLY = 0x01
ATTR_HIDDEN = 0x02
ATTR_SYSTEM = 0x04
ATTR_VOLUME_ID = 0x08
ATTR_DIRECTORY = 0x10
ATTR_ARCHIVE = 0x20
ATTR_LFN = ATTR_READ_ONLY | ATTR_HIDDEN | ATTR_SYSTEM | ATTR_VOLUME_ID

FAT32_EOC_MIN = 0x0FFFFFF8
FAT32_BAD = 0x0FFFFFF7
FAT32_MASK = 0x0FFFFFFF

# Process-global registry so a patched pyfatfs open can find the manager for
# the canonical image path.
_REGISTRY: Dict[str, "CheckpointManager"] = {}
_REGISTRY_LOCK = threading.RLock()
_COMMIT_THREAD_LOCK = threading.RLock()


class CheckpointError(Exception):
    """Base class for checkpoint failures."""


class CheckpointExistsError(CheckpointError):
    """A checkpoint with the requested name already exists."""


class CheckpointNotFoundError(CheckpointError):
    """The requested checkpoint does not exist."""


class CheckpointBusyError(CheckpointError):
    """The checkpoint has one or more open read views."""


class CheckpointFormatError(CheckpointError):
    """Checkpoint metadata or a checkpoint log is invalid."""


def _fsync_dir(path: os.PathLike | str) -> None:
    """Durably persist directory entry changes."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(os.fspath(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, value: dict) -> None:
    """Write JSON via a temp file, fsync and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}"
    )
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(value, fp, ensure_ascii=False, sort_keys=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _write_all(fd: int, data: bytes, offset: Optional[int] = None) -> int:
    """Write all bytes to a regular file descriptor."""
    view = memoryview(data)
    total = 0
    while view:
        if offset is None:
            written = os.write(fd, view)
        else:
            written = os.pwrite(fd, view, offset + total)
        if written <= 0:
            raise OSError("short write to checkpoint storage")
        total += written
        view = view[written:]
    return total


def _read_all(fd: int, size: int, offset: int) -> bytes:
    chunks = []
    remaining = size
    pos = offset
    while remaining:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            break
        chunks.append(chunk)
        got = len(chunk)
        remaining -= got
        pos += got
    return b"".join(chunks)


@dataclass(frozen=True)
class FatGeometry:
    """Minimal FAT32 geometry needed by the checkpoint reader/COW layer."""

    bytes_per_sector: int
    sectors_per_cluster: int
    reserved_sectors: int
    number_of_fats: int
    fat_size_sectors: int
    root_cluster: int
    total_sectors: int
    image_size: int

    @property
    def cluster_size(self) -> int:
        return self.bytes_per_sector * self.sectors_per_cluster

    @property
    def fat_start_sector(self) -> int:
        return self.reserved_sectors

    @property
    def fat_start_offset(self) -> int:
        return self.reserved_sectors * self.bytes_per_sector

    @property
    def data_start_sector(self) -> int:
        return self.reserved_sectors + (
            self.number_of_fats * self.fat_size_sectors
        )

    @property
    def data_start_offset(self) -> int:
        return self.data_start_sector * self.bytes_per_sector

    def cluster_first_sector(self, cluster: int) -> int:
        return self.data_start_sector + (cluster - 2) * self.sectors_per_cluster

    def cluster_offset(self, cluster: int) -> int:
        return self.cluster_first_sector(cluster) * self.bytes_per_sector

    def fat_offset(self, cluster: int) -> int:
        return self.fat_start_offset + (cluster * 4)


def read_fat_geometry(image_path: str) -> FatGeometry:
    """Parse and validate the FAT32 BPB of ``image_path``."""
    fd = os.open(os.fspath(image_path), os.O_RDONLY)
    try:
        boot = _read_all(fd, 512, 0)
        image_size = os.fstat(fd).st_size
    finally:
        os.close(fd)

    if len(boot) < 512 or boot[510:512] != b"\x55\xAA":
        raise CheckpointFormatError("image does not have a valid FAT boot signature")

    bytes_per_sector = struct.unpack_from("<H", boot, 0x0B)[0]
    sectors_per_cluster = boot[0x0D]
    reserved_sectors = struct.unpack_from("<H", boot, 0x0E)[0]
    number_of_fats = boot[0x10]
    root_entry_count = struct.unpack_from("<H", boot, 0x11)[0]
    total_sectors_16 = struct.unpack_from("<H", boot, 0x13)[0]
    fat_size_16 = struct.unpack_from("<H", boot, 0x16)[0]
    total_sectors_32 = struct.unpack_from("<I", boot, 0x20)[0]
    fat_size_32 = struct.unpack_from("<I", boot, 0x24)[0]
    root_cluster = struct.unpack_from("<I", boot, 0x2C)[0]

    if bytes_per_sector not in (512, 1024, 2048, 4096):
        raise CheckpointFormatError(f"unsupported sector size {bytes_per_sector}")
    if sectors_per_cluster == 0 or sectors_per_cluster & (sectors_per_cluster - 1):
        raise CheckpointFormatError(
            f"invalid sectors-per-cluster {sectors_per_cluster}"
        )
    if reserved_sectors == 0 or number_of_fats == 0:
        raise CheckpointFormatError("invalid FAT reserved/FAT count")

    total_sectors = total_sectors_32 or total_sectors_16 or (
        image_size // bytes_per_sector
    )
    fat_size = fat_size_32 or fat_size_16

    # This implementation targets the FAT32 volumes used by the maintenance
    # workload.  FAT12/16 support can be added behind the same view API if needed.
    if root_entry_count != 0 or fat_size_32 == 0 or root_cluster < 2:
        raise CheckpointFormatError(
            "checkpoint support currently requires a FAT32 image "
            "(root entries must be zero and BPB_FATSz32 must be present)"
        )
    if fat_size <= 0 or total_sectors <= data_start_sector_calc(
        reserved_sectors, number_of_fats, fat_size
    ):
        raise CheckpointFormatError("FAT32 geometry is out of range")
    if image_size < total_sectors * bytes_per_sector - bytes_per_sector:
        # Images may have a little trailing slack, but must cover the BPB's
        # declared volume.
        raise CheckpointFormatError(
            "image file is smaller than its BPB-declared FAT32 volume"
        )

    return FatGeometry(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
        reserved_sectors=reserved_sectors,
        number_of_fats=number_of_fats,
        fat_size_sectors=fat_size,
        root_cluster=root_cluster,
        total_sectors=total_sectors,
        image_size=image_size,
    )


def data_start_sector_calc(
    reserved_sectors: int, number_of_fats: int, fat_size_sectors: int
) -> int:
    return reserved_sectors + number_of_fats * fat_size_sectors


class SectorBitmap:
    """Compact bitmap of logical image sectors protected by a checkpoint."""

    __slots__ = ("data", "total_sectors")

    def __init__(self, data: bytes | bytearray, total_sectors: int):
        self.data = bytearray(data)
        self.total_sectors = total_sectors

    @classmethod
    def empty(cls, total_sectors: int) -> "SectorBitmap":
        return cls(bytearray((total_sectors + 7) // 8), total_sectors)

    def set(self, sector: int) -> None:
        if 0 <= sector < self.total_sectors:
            self.data[sector >> 3] |= 1 << (sector & 7)

    def get(self, sector: int) -> bool:
        if sector < 0 or sector >= self.total_sectors:
            return False
        return bool(self.data[sector >> 3] & (1 << (sector & 7)))

    def to_bytes(self) -> bytes:
        return bytes(self.data)


def build_protected_bitmap(image_path: str, geom: FatGeometry) -> SectorBitmap:
    """Mark boot/FAT sectors and every sector in an allocated FAT cluster."""
    bitmap = SectorBitmap.empty(geom.total_sectors)

    # Reserved area (boot sector, FSInfo, backup boot sector, ...).
    for sector in range(min(geom.reserved_sectors, geom.total_sectors)):
        bitmap.set(sector)

    # All FAT copies.
    for fat_index in range(geom.number_of_fats):
        start = geom.reserved_sectors + fat_index * geom.fat_size_sectors
        end = min(start + geom.fat_size_sectors, geom.total_sectors)
        for sector in range(start, end):
            bitmap.set(sector)

    fd = os.open(os.fspath(image_path), os.O_RDONLY)
    try:
        fat_bytes = _read_all(
            fd, geom.fat_size_sectors * geom.bytes_per_sector,
            geom.fat_start_offset,
        )
    finally:
        os.close(fd)

    entry_count = len(fat_bytes) // 4
    max_cluster = min(
        entry_count - 1,
        2 + (geom.total_sectors - geom.data_start_sector) //
        geom.sectors_per_cluster,
    )
    for cluster in range(2, max_cluster + 1):
        entry = struct.unpack_from("<I", fat_bytes, cluster * 4)[0] & FAT32_MASK
        if entry == 0:
            continue
        first_sector = geom.cluster_first_sector(cluster)
        for offset in range(geom.sectors_per_cluster):
            bitmap.set(first_sector + offset)

    return bitmap


@dataclass
class CheckpointRecord:
    name: str
    checkpoint_id: str
    directory: Path
    created_ns: int
    geometry: FatGeometry
    bitmap: SectorBitmap
    # logical sector -> absolute payload offset inside sectors.log
    sector_offsets: Dict[int, int]
    log_fd: int
    cow_lock_fd: int
    view_lock_path: Path

    @property
    def log_path(self) -> Path:
        return self.directory / "sectors.log"

    @property
    def view_lock_path_exists(self) -> bool:
        return self.view_lock_path.exists()


@dataclass
class CheckpointInfo:
    name: str
    checkpoint_id: str
    created_ns: int
    directory: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "id": self.checkpoint_id,
            "created_ns": self.created_ns,
            "directory": self.directory,
        }


class ManagedImageFile:
    """File-like raw image handle used by patched pyfatfs opens.

    Writes pass through to the real image, but first give the manager a
    chance to preserve the old sector contents for live checkpoints.
    """

    def __init__(self, manager: "CheckpointManager", filename: str):
        self.manager = manager
        self.filename = os.fspath(filename)
        self.canonical_path = manager.image_path
        self._fd = os.open(self.canonical_path, os.O_RDWR)
        self._lock_fd = os.open(
            manager.store_dir / VOLUME_LOCK_FILENAME,
            os.O_RDWR | os.O_CREAT,
            0o644,
        )
        self._pos = 0
        self._io_lock = threading.Lock()
        self._closed = False
        self.name = self.filename

    @property
    def closed(self) -> bool:
        return self._closed

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if self._closed:
            raise ValueError("file is closed")
        with self._io_lock:
            if whence == os.SEEK_SET:
                new_pos = offset
            elif whence == os.SEEK_CUR:
                new_pos = self._pos + offset
            elif whence == os.SEEK_END:
                new_pos = os.fstat(self._fd).st_size + offset
            else:
                raise ValueError(f"unsupported seek whence {whence}")
            if new_pos < 0:
                raise ValueError("negative seek position")
            self._pos = new_pos
            return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("file is closed")
        with self._io_lock:
            if size is None or size < 0:
                size = os.fstat(self._fd).st_size - self._pos
            if size == 0:
                return b""
            data = _read_all(self._fd, int(size), self._pos)
            self._pos += len(data)
            return data

    def write(self, data) -> int:
        if self._closed:
            raise ValueError("file is closed")
        if isinstance(data, memoryview):
            data = data.tobytes()
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("write data must be bytes-like")
        data = bytes(data)
        if not data:
            return 0

        bps = self.manager.geometry.bytes_per_sector
        with self._io_lock:
            pos = self._pos
            first_sector = pos // bps
            last_sector = (pos + len(data) - 1) // bps

            # Serialize the preserve-old + write-new sequence against other
            # managed writers and against checkpoint creation's bitmap read.
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            try:
                old_sectors: Dict[int, bytes] = {}
                if self.manager.has_checkpoints():
                    for sector in range(first_sector, last_sector + 1):
                        old_sectors[sector] = _read_all(
                            self._fd, bps, sector * bps
                        )
                    self.manager.capture_old_sectors(old_sectors)

                written = _write_all(self._fd, data, pos)
                self._pos = pos + written
                return written
            finally:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)

    def truncate(self, size: Optional[int] = None) -> int:
        if self._closed:
            raise ValueError("file is closed")
        with self._io_lock:
            if size is None:
                size = self._pos
            os.ftruncate(self._fd, int(size))
            return int(size)

    def flush(self) -> None:
        # All writes are already issued to the kernel.  Durability barriers
        # are explicit via fsync(), as in pyfatfs transaction commits.
        return None

    def fsync(self) -> None:
        if not self._closed:
            # Durably publish COW pre-images before/with the volume barrier.
            # pyfatfs calls this at journal/anchor/commit boundaries.
            with contextlib.suppress(OSError):
                self.manager.fsync_checkpoint_logs()
            os.fsync(self._fd)

    def fileno(self) -> int:
        return self._fd

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            self.manager.fsync_checkpoint_logs()
        with contextlib.suppress(OSError):
            os.fsync(self._fd)
        with contextlib.suppress(OSError):
            os.close(self._lock_fd)
        with contextlib.suppress(OSError):
            os.close(self._fd)

    def __enter__(self) -> "ManagedImageFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def install_pyfatfs_hook(manager: "CheckpointManager") -> bool:
    """Install the process-wide pyfatfs open hook for ``manager``'s image."""
    try:
        import pyfatfs.PyFat as pyfat_module
        from pyfatfs.Transaction import Transaction
    except Exception:
        # Checkpoint reading remains usable without pyfatfs.  The benchmark
        # and normal maintenance environment have pyfatfs installed.
        return False

    cls = pyfat_module.PyFat
    if not getattr(cls, "_fatckpt_open_hook", False):
        original_open = cls.open

        def hooked_open(self, filename, read_only: bool = False):
            canonical = os.path.realpath(os.fspath(filename))
            target_manager = _REGISTRY.get(canonical)
            if (
                target_manager is not None
                and not target_manager.closed
                and not read_only
            ):
                handle = ManagedImageFile(target_manager, os.fspath(filename))
                target_manager._register_engine(self)
                return self.set_fp(handle)
            return original_open(self, filename, read_only=read_only)

        cls.open = hooked_open  # type: ignore[method-assign]
        cls._fatckpt_open_hook = True

    with _REGISTRY_LOCK:
        _REGISTRY[manager.image_path] = manager

    # Wrap transaction commits with the same cross-process commit barrier
    # used by checkpoint creation.  The in-process RLock also prevents a
    # create() from observing a commit in another thread.
    if not getattr(Transaction.commit, "_fatckpt_commit_guard", False):
        original_commit = Transaction.commit

        def guarded_commit(self):
            fp = getattr(self._pf, "_PyFat__fp", None)
            target_manager = getattr(fp, "manager", None)
            if target_manager is None:
                return original_commit(self)
            with target_manager.commit_guard():
                return original_commit(self)

        guarded_commit._fatckpt_commit_guard = True  # type: ignore[attr-defined]
        Transaction.commit = guarded_commit  # type: ignore[method-assign]

    return True


class CheckpointManager:
    """Create, list, open and delete named FAT32 checkpoints."""

    def __init__(
        self,
        image_path: os.PathLike | str,
        store_dir: Optional[os.PathLike | str] = None,
        *,
        auto_hook: bool = True,
    ):
        self.image_path = os.path.realpath(os.fspath(image_path))
        if not os.path.isfile(self.image_path):
            raise CheckpointNotFoundError(f"FAT32 image does not exist: {self.image_path}")
        self.store_dir = Path(store_dir) if store_dir is not None else Path(
            self.image_path + ".checkpoints"
        )
        self.cp_root = self.store_dir / CP_DIRNAME
        self.state_path = self.store_dir / STATE_FILENAME

        self._state_thread_lock = threading.RLock()
        self._records_lock = threading.RLock()
        self._records: Dict[str, CheckpointRecord] = {}
        self._id_to_name: Dict[str, str] = {}
        self._engines = weakref_set()
        self.closed = False

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.cp_root.mkdir(parents=True, exist_ok=True)
        self._state_fd = os.open(
            self.store_dir / STATE_LOCK_FILENAME, os.O_RDWR | os.O_CREAT, 0o644
        )

        self.geometry = read_fat_geometry(self.image_path)
        self._recover()

        with _REGISTRY_LOCK:
            _REGISTRY[self.image_path] = self
        if auto_hook:
            install_pyfatfs_hook(self)

    # ------------------------------------------------------------------
    # Lifecycle / recovery
    # ------------------------------------------------------------------

    def _state_lock(self, exclusive: bool):
        return _flock_context(self._state_fd, exclusive)

    @contextlib.contextmanager
    def commit_guard(self):
        """Serialize checkpoint creation with whole pyfatfs transactions."""
        with _COMMIT_THREAD_LOCK:
            fd = os.open(
                self.store_dir / COMMIT_LOCK_FILENAME,
                os.O_RDWR | os.O_CREAT,
                0o644,
            )
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def _register_engine(self, pf) -> None:
        with contextlib.suppress(TypeError):
            self._engines.add(pf)

    def _read_state_unlocked(self) -> dict:
        if not self.state_path.exists():
            return {
                "format": STATE_FORMAT,
                "image": self.image_path,
                "image_size": self.geometry.image_size,
                "next_id": 1,
                "checkpoints": {},
            }
        try:
            with open(self.state_path, "r", encoding="utf-8") as fp:
                state = json.load(fp)
        except (json.JSONDecodeError, OSError) as exc:
            raise CheckpointFormatError(f"invalid checkpoint state: {self.state_path}") from exc
        if state.get("format") != STATE_FORMAT:
            raise CheckpointFormatError("unknown checkpoint state format")
        if state.get("image") != self.image_path:
            raise CheckpointFormatError(
                "checkpoint store belongs to a different image: "
                f"{state.get('image')!r} != {self.image_path!r}"
            )
        state.setdefault("checkpoints", {})
        state.setdefault("next_id", 1)
        return state

    def _write_state(self, state: dict) -> None:
        _atomic_write_json(self.state_path, state)

    def _recover(self) -> None:
        with self._state_thread_lock:
            with self._state_lock(True):
                state = self._read_state_unlocked()
                if not self.state_path.exists():
                    self._write_state(state)

                active_ids = set()
                for name, info in list(state["checkpoints"].items()):
                    cp_id = info["id"]
                    active_ids.add(cp_id)
                    self._load_record(name, info)

                # Remove directories left by a crashed create before the state
                # rename, or by a crashed delete after the state removal.
                if self.cp_root.is_dir():
                    for child in self.cp_root.iterdir():
                        if child.is_dir() and child.name not in active_ids:
                            shutil.rmtree(child, ignore_errors=True)
                        elif child.is_file() and child.name.startswith("."):
                            with contextlib.suppress(OSError):
                                child.unlink()

                # Remove stale atomic temp files at store root.
                for child in self.store_dir.iterdir():
                    if child.name.startswith(".") and child.name.endswith(".tmp"):
                        with contextlib.suppress(OSError):
                            child.unlink()

    def _load_record(self, name: str, info: dict) -> CheckpointRecord:
        cp_id = info["id"]
        cp_dir = self.cp_root / cp_id
        manifest_path = cp_dir / "manifest.json"
        bitmap_path = cp_dir / "protected.bitmap"
        log_path = cp_dir / "sectors.log"
        view_lock_path = cp_dir / "view.lock"
        cow_lock_path = cp_dir / "cow.lock"

        if not manifest_path.is_file() or not bitmap_path.is_file():
            raise CheckpointFormatError(f"checkpoint {name!r} is missing metadata")
        try:
            with open(manifest_path, "r", encoding="utf-8") as fp:
                manifest = json.load(fp)
        except (json.JSONDecodeError, OSError) as exc:
            raise CheckpointFormatError(f"invalid manifest for {name!r}") from exc
        if manifest.get("format") != MANIFEST_FORMAT or manifest.get("name") != name:
            raise CheckpointFormatError(f"invalid manifest identity for {name!r}")

        geom = FatGeometry(
            bytes_per_sector=int(manifest["bytes_per_sector"]),
            sectors_per_cluster=int(manifest["sectors_per_cluster"]),
            reserved_sectors=int(manifest["reserved_sectors"]),
            number_of_fats=int(manifest["number_of_fats"]),
            fat_size_sectors=int(manifest["fat_size_sectors"]),
            root_cluster=int(manifest["root_cluster"]),
            total_sectors=int(manifest["total_sectors"]),
            image_size=int(manifest.get("image_size", self.geometry.image_size)),
        )
        if geom.bytes_per_sector != self.geometry.bytes_per_sector or \
                geom.total_sectors != self.geometry.total_sectors:
            raise CheckpointFormatError(f"checkpoint {name!r} geometry does not match image")

        bitmap_bytes = bitmap_path.read_bytes()
        bitmap = SectorBitmap(bitmap_bytes, geom.total_sectors)
        expected_len = (geom.total_sectors + 7) // 8
        if len(bitmap.data) < expected_len:
            bitmap.data.extend(b"\0" * (expected_len - len(bitmap.data)))

        sector_offsets, valid_end = self._scan_sector_log(log_path, geom.bytes_per_sector)
        if log_path.exists() and valid_end != log_path.stat().st_size:
            # A torn append at process exit: discard the incomplete tail.
            trunc_fd = os.open(log_path, os.O_RDWR)
            try:
                os.ftruncate(trunc_fd, valid_end)
                os.fsync(trunc_fd)
            finally:
                os.close(trunc_fd)

        log_fd = os.open(log_path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        cow_lock_fd = os.open(cow_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        view_lock_fd = os.open(view_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        os.close(view_lock_fd)

        record = CheckpointRecord(
            name=name,
            checkpoint_id=cp_id,
            directory=cp_dir,
            created_ns=int(info.get("created_ns", manifest.get("created_ns", 0))),
            geometry=geom,
            bitmap=bitmap,
            sector_offsets=sector_offsets,
            log_fd=log_fd,
            cow_lock_fd=cow_lock_fd,
            view_lock_path=view_lock_path,
        )
        with self._records_lock:
            self._records[name] = record
            self._id_to_name[cp_id] = name
        return record

    @staticmethod
    def _scan_sector_log(log_path: Path, sector_size: int) -> Tuple[Dict[int, int], int]:
        offsets: Dict[int, int] = {}
        valid_end = 0
        if not log_path.exists():
            return offsets, 0
        fd = os.open(log_path, os.O_RDONLY)
        try:
            while True:
                header = _read_all(fd, SECTOR_RECORD_HEADER_SIZE, valid_end)
                if len(header) < SECTOR_RECORD_HEADER_SIZE:
                    break
                magic, sector, length, crc = SECTOR_RECORD_HEADER.unpack(header)
                payload_offset = valid_end + SECTOR_RECORD_HEADER_SIZE
                payload = _read_all(fd, length, payload_offset)
                if magic != SECTOR_RECORD_MAGIC or length != sector_size or \
                        len(payload) < length:
                    break
                if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
                    break
                if sector not in offsets:
                    offsets[sector] = payload_offset
                valid_end = payload_offset + length
        finally:
            os.close(fd)
        return offsets, valid_end

    def close(self) -> None:
        """Close manager-owned locks and release the image registry entry."""
        if self.closed:
            return
        self.closed = True
        with _REGISTRY_LOCK:
            if _REGISTRY.get(self.image_path) is self:
                _REGISTRY.pop(self.image_path, None)
        with self._records_lock:
            records = list(self._records.values())
            self._records.clear()
            self._id_to_name.clear()
        for rec in records:
            with contextlib.suppress(OSError):
                os.fsync(rec.log_fd)
            with contextlib.suppress(OSError):
                os.close(rec.log_fd)
            with contextlib.suppress(OSError):
                os.close(rec.cow_lock_fd)
        with contextlib.suppress(OSError):
            os.close(self._state_fd)

    def __enter__(self) -> "CheckpointManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_checkpoints(self) -> List[CheckpointInfo]:
        """Return all confirmed checkpoints in creation order."""
        with self._state_thread_lock:
            with self._state_lock(False):
                state = self._read_state_unlocked()
        with self._records_lock:
            records = dict(self._records)
        result = []
        for name, info in state["checkpoints"].items():
            rec = records.get(name)
            created_ns = int(info.get("created_ns", 0))
            if rec is not None:
                created_ns = rec.created_ns
            result.append(
                CheckpointInfo(
                    name=name,
                    checkpoint_id=info["id"],
                    created_ns=created_ns,
                    directory=str(self.cp_root / info["id"]),
                )
            )
        return result

    # Convenience alias.
    def list(self) -> List[CheckpointInfo]:
        return self.list_checkpoints()

    def names(self) -> List[str]:
        return [info.name for info in self.list_checkpoints()]

    def create_checkpoint(self, name: str) -> Checkpoint:
        """Create a named checkpoint of the current committed FAT32 state.

        A duplicate name raises :class:`CheckpointExistsError`.
        """
        name = _validate_checkpoint_name(name)
        with self._state_thread_lock:
            with self._state_lock(True):
                state = self._read_state_unlocked()
                if name in state["checkpoints"]:
                    raise CheckpointExistsError(f"checkpoint {name!r} already exists")

                # Quiesce in-process transactions/writers and take a stable
                # raw bitmap under the cross-process volume write lock.
                try:
                    with self.commit_guard():
                        self._quiesce_pyfat_engines()
                        volume_fd = os.open(
                            self.store_dir / VOLUME_LOCK_FILENAME,
                            os.O_RDWR | os.O_CREAT,
                            0o644,
                        )
                        try:
                            fcntl.flock(volume_fd, fcntl.LOCK_EX)
                            try:
                                geometry = read_fat_geometry(self.image_path)
                                bitmap = build_protected_bitmap(
                                    self.image_path, geometry
                                )
                            finally:
                                fcntl.flock(volume_fd, fcntl.LOCK_UN)
                        finally:
                            os.close(volume_fd)
                finally:
                    self._release_pyfat_engines()

                cp_id = f"cp_{int(state['next_id']):06d}-{uuid.uuid4().hex[:8]}"
                cp_dir = self.cp_root / cp_id
                os.mkdir(cp_dir)
                created_ns = time.time_ns()
                try:
                    bitmap_file = cp_dir / "protected.bitmap"
                    with open(bitmap_file, "wb") as fp:
                        fp.write(bitmap.to_bytes())
                        fp.flush()
                        os.fsync(fp.fileno())

                    manifest = {
                        "format": MANIFEST_FORMAT,
                        "name": name,
                        "id": cp_id,
                        "created_ns": created_ns,
                        "image": self.image_path,
                        "image_size": geometry.image_size,
                        "bytes_per_sector": geometry.bytes_per_sector,
                        "sectors_per_cluster": geometry.sectors_per_cluster,
                        "reserved_sectors": geometry.reserved_sectors,
                        "number_of_fats": geometry.number_of_fats,
                        "fat_size_sectors": geometry.fat_size_sectors,
                        "root_cluster": geometry.root_cluster,
                        "total_sectors": geometry.total_sectors,
                    }
                    _atomic_write_json(cp_dir / "manifest.json", manifest)

                    log_path = cp_dir / "sectors.log"
                    log_fd = os.open(log_path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
                    os.close(log_fd)
                    with open(cp_dir / "view.lock", "wb"):
                        pass
                    with open(cp_dir / "cow.lock", "wb"):
                        pass
                    _fsync_dir(cp_dir)
                except BaseException:
                    shutil.rmtree(cp_dir, ignore_errors=True)
                    raise

                state["checkpoints"][name] = {
                    "id": cp_id,
                    "created_ns": created_ns,
                    "manifest": f"{CP_DIRNAME}/{cp_id}/manifest.json",
                }
                state["next_id"] = int(state.get("next_id", 1)) + 1
                # The atomic state replacement is the commit point for the
                # checkpoint name.
                self._write_state(state)

                info = state["checkpoints"][name]
                record = self._load_record(name, info)
                return Checkpoint(self, name, record.checkpoint_id)

    # Convenience alias.
    def create(self, name: str) -> "Checkpoint":
        return self.create_checkpoint(name)

    def open_checkpoint(self, name: str) -> CheckpointView:
        """Open a read-only :class:`CheckpointView` by name."""
        name = _validate_checkpoint_name(name)
        with self._state_thread_lock:
            # Hold a shared state lock while acquiring the per-view lock so a
            # concurrent delete cannot remove the directory between lookup
            # and acquiring the view lease.
            with self._state_lock(False):
                state = self._read_state_unlocked()
                info = state["checkpoints"].get(name)
                if info is None:
                    raise CheckpointNotFoundError(f"checkpoint {name!r} does not exist")
                with self._records_lock:
                    record = self._records.get(name)
                if record is None or record.checkpoint_id != info["id"]:
                    record = self._load_record(name, info)

                lock_fd = os.open(record.view_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_SH)
                except BaseException:
                    os.close(lock_fd)
                    raise
                return CheckpointView(self, record, lock_fd)

    # Convenience alias.
    def open(self, name: str) -> CheckpointView:
        return self.open_checkpoint(name)

    def delete_checkpoint(self, name: str) -> None:
        """Delete a checkpoint with no open views.

        The state.json removal is the confirmed-delete commit point.  A crash
        after that point leaves only an orphan directory, which recovery
        removes; the name is immediately available for a new checkpoint.
        """
        name = _validate_checkpoint_name(name)
        with self._state_thread_lock:
            with self._state_lock(True):
                state = self._read_state_unlocked()
                info = state["checkpoints"].get(name)
                if info is None:
                    raise CheckpointNotFoundError(f"checkpoint {name!r} does not exist")
                cp_id = info["id"]
                cp_dir = self.cp_root / cp_id

                with self._records_lock:
                    record = self._records.get(name)
                if record is None:
                    record = self._load_record(name, info)

                # Exclusive view lease: fails while any CheckpointView is open.
                view_fd = os.open(record.view_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    try:
                        fcntl.flock(view_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise CheckpointBusyError(
                            f"checkpoint {name!r} has an open view and cannot be deleted"
                        ) from exc

                    # Wait for any COW append in progress in another writer.
                    cow_lock_path = record.directory / "cow.lock"
                    cow_fd = os.open(cow_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
                    try:
                        fcntl.flock(cow_fd, fcntl.LOCK_EX)

                        del state["checkpoints"][name]
                        self._write_state(state)
                        _fsync_dir(self.store_dir)

                        with self._records_lock:
                            self._records.pop(name, None)
                            self._id_to_name.pop(cp_id, None)

                        # The registry no longer references this directory.
                        shutil.rmtree(cp_dir, ignore_errors=False)
                        _fsync_dir(self.cp_root)
                        with contextlib.suppress(OSError):
                            os.close(record.log_fd)
                        with contextlib.suppress(OSError):
                            os.close(record.cow_lock_fd)
                    finally:
                        with contextlib.suppress(OSError):
                            fcntl.flock(cow_fd, fcntl.LOCK_UN)
                        os.close(cow_fd)
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(view_fd, fcntl.LOCK_UN)
                    os.close(view_fd)

    # Convenience alias.
    def delete(self, name: str) -> None:
        self.delete_checkpoint(name)

    def usage_bytes(self) -> int:
        """Actual allocated bytes for the image and this checkpoint store."""
        return _path_actual_blocks(self.image_path) + _path_actual_blocks(self.store_dir)

    # ------------------------------------------------------------------
    # COW support used by ManagedImageFile
    # ------------------------------------------------------------------

    def has_checkpoints(self) -> bool:
        with self._records_lock:
            return bool(self._records)

    def fsync_checkpoint_logs(self) -> None:
        """Durably flush all active sector logs."""
        with self._records_lock:
            records = list(self._records.values())
        for record in records:
            with contextlib.suppress(OSError):
                os.fsync(record.log_fd)

    def capture_old_sectors(self, sector_data: Dict[int, bytes]) -> None:
        """Preserve not-yet-preserved protected old sector images."""
        if not sector_data:
            return
        with self._records_lock:
            records = list(self._records.values())

        for record in records:
            pending: List[Tuple[int, bytes]] = []
            for sector, old_data in sector_data.items():
                if record.bitmap.get(sector) and sector not in record.sector_offsets:
                    pending.append((sector, old_data))
            if not pending:
                continue

            fcntl.flock(record.cow_lock_fd, fcntl.LOCK_EX)
            try:
                batch = bytearray()
                updates: List[Tuple[int, int]] = []
                base_size = os.fstat(record.log_fd).st_size
                for sector, old_data in pending:
                    if sector in record.sector_offsets:
                        continue
                    if len(old_data) != record.geometry.bytes_per_sector:
                        # A short pread at EOF cannot occur for a sector write
                        # inside the declared volume; keep the record honest.
                        old_data = old_data.ljust(
                            record.geometry.bytes_per_sector, b"\0"
                        )[: record.geometry.bytes_per_sector]
                    crc = zlib.crc32(old_data) & 0xFFFFFFFF
                    header = SECTOR_RECORD_HEADER.pack(
                        SECTOR_RECORD_MAGIC, sector, len(old_data), crc
                    )
                    payload_offset = base_size + len(batch) + \
                        SECTOR_RECORD_HEADER_SIZE
                    batch.extend(header)
                    batch.extend(old_data)
                    updates.append((sector, payload_offset))

                if batch:
                    # One append per raw write call; durability is barriers
                    # driven by ManagedImageFile.fsync()/transaction commit.
                    _write_all(record.log_fd, bytes(batch))
                    for sector, payload_offset in updates:
                        record.sector_offsets[sector] = payload_offset
            finally:
                fcntl.flock(record.cow_lock_fd, fcntl.LOCK_UN)

    def _quiesce_pyfat_engines(self) -> None:
        """Acquire write locks and publish cached FAT state for engines."""
        engines = list(self._engines)
        rw_locks = []
        for pf in engines:
            rw_lock = getattr(pf, "rw_lock", None)
            if rw_lock is not None and hasattr(rw_lock, "acquire_write"):
                rw_lock.acquire_write()
                rw_locks.append(rw_lock)
            # Some legacy paths (notably removal) update pf.fat but leave the
            # actual FAT sectors to a later flush.  Publish that cached state
            # before taking the checkpoint bitmap.  The write hook preserves
            # old sectors for already-confirmed checkpoints.
            if getattr(pf, "initialized", False) and not getattr(pf, "is_read_only", True):
                with contextlib.suppress(Exception):
                    pf.flush_fat()
        # The locks are released by _release_pyfat_engines after bitmap work.
        self._quiesced_rw_locks = rw_locks

    def _release_pyfat_engines(self) -> None:
        for rw_lock in getattr(self, "_quiesced_rw_locks", []):
            with contextlib.suppress(RuntimeError):
                rw_lock.release_write()
        self._quiesced_rw_locks = []


@contextlib.contextmanager
def _flock_context(fd: int, exclusive: bool):
    flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    fcntl.flock(fd, flags)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


def weakref_set():
    import weakref
    return weakref.WeakSet()


def _validate_checkpoint_name(name: str) -> str:
    if not isinstance(name, str):
        raise CheckpointError("checkpoint name must be a string")
    name = name.strip()
    if not name:
        raise CheckpointError("checkpoint name must not be empty")
    if name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
        raise CheckpointError(
            "checkpoint name must be a single path component without /, \\ or NUL"
        )
    if len(name) > 200:
        raise CheckpointError("checkpoint name is too long (max 200 characters)")
    return name


def _path_actual_blocks(path: os.PathLike | str) -> int:
    """Sum allocated 512-byte blocks for a file or directory tree."""
    root = os.fspath(path)
    if not os.path.exists(root):
        return 0
    total = 0
    if os.path.isfile(root) or os.path.islink(root):
        st = os.lstat(root)
        return st.st_blocks * 512
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for entry in dirnames + filenames:
            full = os.path.join(dirpath, entry)
            try:
                st = os.lstat(full)
            except FileNotFoundError:
                continue
            total += st.st_blocks * 512
        try:
            total += os.lstat(dirpath).st_blocks * 512
        except FileNotFoundError:
            pass
    return total


class Checkpoint:
    """Handle returned by :meth:`CheckpointManager.create`."""

    def __init__(self, manager: CheckpointManager, name: str, checkpoint_id: str):
        self.manager = manager
        self.name = name
        self.checkpoint_id = checkpoint_id

    def open(self) -> "CheckpointView":
        return self.manager.open_checkpoint(self.name)

    def delete(self) -> None:
        self.manager.delete_checkpoint(self.name)

    def info(self) -> CheckpointInfo:
        for info in self.manager.list_checkpoints():
            if info.name == self.name:
                return info
        raise CheckpointNotFoundError(self.name)


class DirEntry:
    __slots__ = ("name", "is_directory", "cluster", "size", "attr")

    def __init__(self, name: str, is_directory: bool, cluster: int,
                 size: int, attr: int):
        self.name = name
        self.is_directory = is_directory
        self.cluster = cluster
        self.size = size
        self.attr = attr

    def __repr__(self) -> str:
        kind = "dir" if self.is_directory else "file"
        return f"<DirEntry {kind} {self.name!r} cluster={self.cluster} size={self.size}>"


class CheckpointView:
    """Read-only FAT32 view pinned to one checkpoint state."""

    def __init__(self, manager: CheckpointManager, record: CheckpointRecord,
                 view_lock_fd: int):
        self.manager = manager
        self.record = record
        self.name = record.name
        self._lock_fd = view_lock_fd
        self._image_fd = os.open(manager.image_path, os.O_RDONLY)
        self._log_fd = os.open(record.log_path, os.O_RDONLY)
        self._fat_cache: Optional[bytes] = None
        self._closed = False
        self._read_lock = threading.RLock()

    # ------------------------------------------------------------------
    # Low-level overlay reads
    # ------------------------------------------------------------------

    @property
    def geometry(self) -> FatGeometry:
        return self.record.geometry

    def _read_sector(self, sector: int) -> bytes:
        offset = self.record.sector_offsets.get(sector)
        bps = self.geometry.bytes_per_sector
        if offset is not None:
            data = _read_all(self._log_fd, bps, offset)
        else:
            data = _read_all(self._image_fd, bps, sector * bps)
        if len(data) < bps:
            data = data.ljust(bps, b"\0")
        return data

    def read_at(self, offset: int, length: int) -> bytes:
        if length < 0:
            raise ValueError("length must be non-negative")
        if length == 0:
            return b""
        bps = self.geometry.bytes_per_sector
        out = bytearray()
        pos = offset
        remaining = length
        with self._read_lock:
            while remaining > 0:
                sector = pos // bps
                in_sector = pos % bps
                sector_data = self._read_sector(sector)
                take = min(remaining, bps - in_sector)
                out.extend(sector_data[in_sector:in_sector + take])
                pos += take
                remaining -= take
        return bytes(out)

    def _fat_bytes(self) -> bytes:
        if self._fat_cache is None:
            geom = self.geometry
            self._fat_cache = self.read_at(
                geom.fat_start_offset, geom.fat_size_sectors *
                geom.bytes_per_sector,
            )
        return self._fat_cache

    def fat_entry(self, cluster: int) -> int:
        fat = self._fat_bytes()
        offset = cluster * 4
        if offset + 4 > len(fat):
            return FAT32_BAD
        return struct.unpack_from("<I", fat, offset)[0] & FAT32_MASK

    def cluster_chain(self, first_cluster: int) -> List[int]:
        if first_cluster == 0:
            return []
        chain: List[int] = []
        seen = set()
        cluster = first_cluster
        max_cluster = self.geometry.total_sectors // self.geometry.sectors_per_cluster + 2
        while 2 <= cluster <= max_cluster and cluster not in seen:
            seen.add(cluster)
            chain.append(cluster)
            entry = self.fat_entry(cluster)
            if entry >= FAT32_EOC_MIN or entry == FAT32_BAD or entry == 0:
                break
            cluster = entry
        return chain

    def read_cluster(self, cluster: int) -> bytes:
        geom = self.geometry
        return self.read_at(geom.cluster_offset(cluster), geom.cluster_size)

    def read_chain_bytes(self, first_cluster: int) -> bytes:
        return b"".join(self.read_cluster(c) for c in self.cluster_chain(first_cluster))

    # ------------------------------------------------------------------
    # Directory / path API
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_lfn_slot(slot: bytes) -> str:
        raw = slot[1:11] + slot[14:26] + slot[28:32]
        text = raw.decode("utf-16-le", errors="ignore")
        return text.split("\x00", 1)[0]

    @staticmethod
    def _decode_short_name(slot: bytes) -> str:
        first = 0xE5 if slot[0] == 0x05 else slot[0]
        base_bytes = bytes([first]) + slot[1:8]
        ext_bytes = slot[8:11]
        base = base_bytes.decode("ibm437", errors="replace").rstrip(" ")
        ext = ext_bytes.decode("ibm437", errors="replace").rstrip(" ")
        return f"{base}.{ext}" if ext else base

    def parse_directory(self, cluster: int) -> List[DirEntry]:
        raw = self.read_chain_bytes(cluster)
        entries: List[DirEntry] = []
        lfn_parts: Dict[int, str] = {}

        for offset in range(0, len(raw) - 31, 32):
            slot = raw[offset:offset + 32]
            first_byte = slot[0]
            attr = slot[11]

            if first_byte == 0x00:
                break
            if attr == ATTR_LFN:
                sequence = first_byte & 0x3F
                lfn_parts[sequence] = self._decode_lfn_slot(slot)
                continue

            if first_byte == 0xE5:
                lfn_parts.clear()
                continue
            if attr & ATTR_VOLUME_ID:
                lfn_parts.clear()
                continue

            name = self._decode_short_name(slot)
            if lfn_parts:
                long_name = "".join(
                    lfn_parts[index] for index in sorted(lfn_parts) if index > 0
                )
                long_name = long_name.split("\x00", 1)[0].strip()
                if long_name:
                    name = long_name
            lfn_parts.clear()

            if name in (".", ".."):
                continue

            cluster_high = struct.unpack_from("<H", slot, 20)[0]
            cluster_low = struct.unpack_from("<H", slot, 26)[0]
            first_cluster = (cluster_high << 16) | cluster_low
            size = struct.unpack_from("<I", slot, 28)[0]
            is_directory = bool(attr & ATTR_DIRECTORY)
            entries.append(
                DirEntry(name, is_directory, first_cluster, size, attr)
            )

        return entries

    @staticmethod
    def _normalize_path(path: str) -> List[str]:
        if not isinstance(path, str):
            raise CheckpointError("path must be a string")
        path = path.replace("\\", "/")
        normalized = posixpath.normpath(path)
        if normalized == ".":
            return []
        if normalized == "/":
            return []
        if normalized.startswith("/"):
            normalized = normalized[1:]
        return [part for part in normalized.split("/") if part not in ("", ".")]

    def resolve(self, path: str) -> DirEntry:
        parts = self._normalize_path(path)
        cluster = self.geometry.root_cluster
        entry: Optional[DirEntry] = None
        for component in parts:
            directory = self.parse_directory(cluster)
            match = next((e for e in directory if e.name == component), None)
            if match is None:
                lower = component.lower()
                match = next(
                    (e for e in directory if e.name.lower() == lower), None
                )
            if match is None:
                raise CheckpointNotFoundError(f"path not found in checkpoint: {path}")
            entry = match
            if entry.is_directory:
                cluster = entry.cluster
        if entry is None:
            # Root itself.
            return DirEntry("/", True, self.geometry.root_cluster, 0, ATTR_DIRECTORY)
        return entry

    def listdir(self, path: str = "/") -> List[str]:
        """List names in a directory at the checkpoint's pinned state."""
        entry = self.resolve(path)
        if not entry.is_directory:
            raise NotADirectoryError(f"not a directory: {path}")
        return [item.name for item in self.parse_directory(entry.cluster)]

    def list_directory(self, path: str = "/") -> List[DirEntry]:
        entry = self.resolve(path)
        if not entry.is_directory:
            raise NotADirectoryError(f"not a directory: {path}")
        return self.parse_directory(entry.cluster)

    def exists(self, path: str) -> bool:
        try:
            self.resolve(path)
            return True
        except CheckpointNotFoundError:
            return False

    def getsize(self, path: str) -> int:
        return self.resolve(path).size

    def isdir(self, path: str) -> bool:
        return self.resolve(path).is_directory

    def open(self, path: str, mode: str = "rb") -> "CheckpointFile":
        """Open a regular file at the checkpoint state for reading."""
        if mode not in ("r", "rb"):
            raise CheckpointError("checkpoint views are read-only")
        entry = self.resolve(path)
        if entry.is_directory:
            raise IsADirectoryError(f"cannot open directory as file: {path}")
        chain = self.cluster_chain(entry.cluster) if entry.cluster else []
        return CheckpointFile(self, entry, chain)

    def openbin(self, path: str, mode: str = "rb") -> "CheckpointFile":
        return self.open(path, mode)

    def read_bytes(self, path: str, chunk_size: int = 1 << 20) -> bytes:
        chunks = []
        with self.open(path, "rb") as fp:
            while True:
                chunk = fp.read(chunk_size)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            os.close(self._image_fd)
        with contextlib.suppress(OSError):
            os.close(self._log_fd)
        with contextlib.suppress(OSError):
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(self._lock_fd)

    def __enter__(self) -> "CheckpointView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<CheckpointView {self.name!r} id={self.record.checkpoint_id}>"


class CheckpointFile(io.IOBase):
    """Seekable read-only file handle backed by a checkpoint view."""

    def __init__(self, view: CheckpointView, entry: DirEntry, chain: List[int]):
        super().__init__()
        self._view = view
        self._entry = entry
        self._chain = chain
        self._size = entry.size
        self._pos = 0

    @property
    def name(self) -> str:
        return self._entry.name

    def readable(self) -> bool:
        return not self.closed

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return not self.closed

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("file is closed")
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"unsupported seek whence {whence}")
        if new_pos < 0:
            raise ValueError("negative seek position")
        self._pos = new_pos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("file is closed")
        if size is None or size < 0:
            size = self._size - self._pos
        if size == 0 or self._pos >= self._size:
            return b""
        length = min(int(size), self._size - self._pos)
        data = self._read_chain_range(self._pos, length)
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def _read_chain_range(self, start: int, length: int) -> bytes:
        cluster_size = self._view.geometry.cluster_size
        result = bytearray()
        index = start // cluster_size
        offset_in_cluster = start % cluster_size
        remaining = length
        while remaining > 0 and index < len(self._chain):
            cluster_data = self._view.read_cluster(self._chain[index])
            take = min(remaining, cluster_size - offset_in_cluster)
            result.extend(cluster_data[offset_in_cluster:offset_in_cluster + take])
            remaining -= take
            index += 1
            offset_in_cluster = 0
        return bytes(result)

    def close(self) -> None:
        if not self.closed:
            super().close()

    def __enter__(self) -> "CheckpointFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
