# -*- coding: utf-8 -*-

"""Read-only PyFilesystem2 wrapper for exFAT volumes.

``ExFatFS`` exposes the same browsing/reading interface as
:class:`pyfatfs.PyFatFS` (``listdir``, ``getinfo``, ``openbin``, ...) but
is backed by :class:`pyfatfs.ExFat.ExFatVolume`, which parses exFAT's
distinct boot sector, directory-entry sets and cluster allocation.

Instances are normally created transparently by the
:class:`pyfatfs.PyFatFS.PyFatFS` constructor factory when the source file
carries the ``EXFAT   `` OEM name; callers can also instantiate this class
directly.
"""

import errno

from fs.base import FS
from fs.info import Info
from fs.mode import Mode
from fs.path import normpath
from fs import ResourceType
from fs.subfs import SubFS
from fs.errors import ResourceNotFound, DirectoryExpected, FileExpected, \
    ResourceReadOnly

from pyfatfs import FAT_OEM_ENCODING
from pyfatfs.ExFat import ExFatVolume, ExFatIO
from pyfatfs._exceptions import PyFATException, ExFatError


class ExFatFS(FS):
    """Read-only PyFilesystem2 filesystem for exFAT volumes."""

    def __init__(self,
                 filename: str = None,
                 fp=None,
                 encoding: str = FAT_OEM_ENCODING,
                 offset: int = 0,
                 preserve_case: bool = True,
                 read_only: bool = True,
                 utc: bool = False,
                 lazy_load: bool = True):
        """Open an exFAT volume.

        The ``encoding``/``preserve_case``/``utc``/``lazy_load`` parameters
        are accepted for interface parity with :class:`PyFatFS`; exFAT
        names are always UTF-16LE and directory entries are parsed on
        demand.  exFAT support is always read-only regardless of
        ``read_only``.

        :param filename: Path to the exFAT image/device file
        :param fp: Optional seekable binary file-like object instead of
                   a path
        :param offset: Byte offset of the volume inside the source
        """
        super(ExFatFS, self).__init__()
        self.preserve_case = preserve_case
        self.encoding = encoding
        self._utc = utc
        self._lazy_load = lazy_load
        if fp is not None:
            self.fs = ExFatVolume(fp=fp, offset=int(offset))
        else:
            if filename is None:
                raise PyFATException("ExFatFS requires a filename or fp",
                                     errno=errno.EINVAL)
            self.fs = ExFatVolume(filename=filename, offset=int(offset))

    # -- lifecycle ----------------------------------------------------------

    def close(self):
        """Close the underlying volume handle."""
        volume = getattr(self, "fs", None)
        if volume is not None:
            try:
                volume.close()
            except PyFATException:
                pass
        super(ExFatFS, self).close()

    # -- path/entry resolution ---------------------------------------------

    def _get_dir_entry(self, path: str):
        """Resolve ``path`` to an :class:`ExFatEntry`."""
        _path = normpath(self.validatepath(path))
        try:
            return self.fs.root_dir.get_entry(_path)
        except ExFatError as e:
            if e.errno == errno.ENOENT:
                raise ResourceNotFound(path) from e
            raise
        except PyFATException as e:
            if e.errno == errno.ENOENT:
                raise ResourceNotFound(path) from e
            raise

    def exists(self, path: str) -> bool:
        """Check whether a file or directory exists."""
        try:
            self.fs.root_dir.get_entry(normpath(self.validatepath(path)))
        except ExFatError as e:
            if e.errno == errno.ENOENT:
                return False
            raise
        except PyFATException as e:
            if e.errno == errno.ENOENT:
                return False
            raise
        return True

    def gettype(self, path: str):
        """Return :data:`ResourceType.directory` or ``file``."""
        entry = self._get_dir_entry(path)
        if entry.is_directory():
            return ResourceType.directory
        return ResourceType.file

    def getsize(self, path: str) -> int:
        """Return the declared file length in bytes."""
        entry = self._get_dir_entry(path)
        if entry.is_directory():
            # PyFilesystem2 reports directory size as 0/metadata only;
            # return the directory's declared stream length if present.
            return entry.filesize
        return entry.filesize

    def getinfo(self, path: str, namespaces=None) -> Info:
        """Build a PyFilesystem2 :class:`~fs.info.Info` struct."""
        entry = self._get_dir_entry(path)
        try:
            accessed = entry.get_atime().timestamp()
            created = entry.get_ctime().timestamp()
            modified = entry.get_mtime().timestamp()
        except (OSError, OverflowError, ValueError):
            accessed = created = modified = None

        info = {
            "basic": {
                "name": repr(entry),
                "is_dir": entry.is_directory(),
            },
            "details": {
                "accessed": accessed,
                "created": created,
                "metadata_changed": None,
                "modified": modified,
                "size": entry.filesize,
                "type": self.gettype(path),
            },
        }
        return Info(info)

    def getmeta(self, namespace=u"standard"):
        """Return filesystem metadata."""
        if namespace != u"standard":
            return {}
        return {
            "case_insensitive": True,
            "invalid_path_chars": "\0",
            "max_path_length": 255,
            "max_sys_path": None,
            "network": False,
            "read_only": True,
            "unicode_paths": True,
            "supports_rename": False,
        }

    def listdir(self, path: str):
        """List the names contained in the given directory."""
        dir_entry = self._get_dir_entry(path)
        if not dir_entry.is_directory():
            raise DirectoryExpected(path)
        dirs, files, _ = dir_entry.get_entries()
        return [str(e) for e in dirs + files]

    def opendir(self, path: str, factory=None) -> SubFS:
        """Open a :class:`~fs.subfs.SubFS` for a sub-directory."""
        factory = factory or self.subfs_class or SubFS
        dir_entry = self._get_dir_entry(path)
        if not dir_entry.is_directory():
            raise DirectoryExpected(path)
        return factory(self, path)

    # -- file access --------------------------------------------------------

    def openbin(self, path: str, mode: str = "r", buffering: int = -1,
                **options) -> ExFatIO:
        """Open a regular file as a seekable binary stream."""
        path = self.validatepath(path)
        fs_mode = Mode(mode + "b")
        if "t" in mode:
            raise ValueError("Text-mode not allowed in openbin")
        if fs_mode.create or fs_mode.writing or fs_mode.appending or \
                fs_mode.truncate:
            raise ResourceReadOnly(
                path, msg="exFAT volumes are opened read-only by pyfatfs")

        entry = self._get_dir_entry(path)
        if entry.is_directory():
            raise FileExpected(path)
        return ExFatIO(self.fs, entry)

    # -- read-only guard for mutation API ----------------------------------

    def _raise_read_only(self, path=None):
        raise ResourceReadOnly(
            path, msg="exFAT support in pyfatfs is read-only")

    def create(self, path, wipe=False):
        """Creating files is not supported on read-only exFAT."""
        self._raise_read_only(path)

    def makedir(self, path, permissions=None, recreate=False):
        """Creating directories is not supported on read-only exFAT."""
        self._raise_read_only(path)

    def removedir(self, path):
        """Removing directories is not supported on read-only exFAT."""
        self._raise_read_only(path)

    def removetree(self, dir_path):
        """Removing trees is not supported on read-only exFAT."""
        self._raise_read_only(dir_path)

    def remove(self, path):
        """Removing files is not supported on read-only exFAT."""
        self._raise_read_only(path)

    def setinfo(self, path, info):
        """Changing metadata is not supported on read-only exFAT."""
        self._raise_read_only(path)

    def move(self, src_path, dst_path, overwrite=False, preserve_time=False):
        """Moving is not supported on read-only exFAT."""
        self._raise_read_only(src_path)

    def movedir(self, src_path, dst_path, overwrite=False,
                preserve_time=False):
        """Moving directories is not supported on read-only exFAT."""
        self._raise_read_only(src_path)

    def copy(self, src_path, dst_path, overwrite=False, preserve_time=False):
        """Copying within the volume is not supported on read-only exFAT."""
        self._raise_read_only(src_path)

    def copydir(self, src_path, dst_path, preserve_time=False):
        """Copying directories is not supported on read-only exFAT."""
        self._raise_read_only(src_path)
