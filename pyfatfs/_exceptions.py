# -*- coding: utf-8 -*-

"""Custom Exceptions for PyFAT."""


class PyFATException(Exception):
    """Generic PyFAT Exceptions."""

    def __init__(self, msg: str, errno=None):
        """Construct base class for PyFAT exceptions.

        :param msg: Exception message describing what happened
        :param errno: Error number, mostly based on POSIX errno where feasible
        """
        Exception.__init__(self, msg)
        self.errno = errno


class NotAnLFNEntryException(PyFATException):
    """Indicates that given dir entry cannot be interpreted as LFN entry."""


class ExFatError(PyFATException):
    """An exFAT volume or one of its objects cannot be read safely.

    The message always identifies the affected object (volume, directory,
    entry or file path) and the reason why the metadata cannot be
    reconciled with the on-disk data.
    """

    def __init__(self, msg: str, errno=None, obj: str = None):
        """Construct an exFAT-specific error.

        :param msg: Exception message describing what happened
        :param errno: Error number, mostly based on POSIX errno
        :param obj: Identifier of the object that could not be read
                    (e.g. a path or directory cluster)
        """
        super().__init__(msg, errno=errno)
        self.obj = obj


class BrokenLFNEntryException(PyFATException):
    """Indicates that given LFN entry is invalid."""


class TransactionError(PyFATException):
    """Generic error for the multi-file transaction machinery."""


class TransactionConflictError(TransactionError):
    """Optimistic concurrency conflict preventing a transaction commit.

    The volume has moved on since the transaction was opened: another
    committed update touched one of the same paths. The caller must re-open
    a transaction and re-apply its changes; the already committed content
    is never silently overwritten.
    """


class DefragmentationError(PyFATException):
    """A single-file defragmentation cannot be completed safely.

    The most common cause is ``errno.ENOSPC`` when no free run large enough
    for the file's clusters exists.  The volume is left in its original,
    usable state when the error is raised before publication.
    """


class NotAFatEntryException(NotADirectoryError):
    """Custom handling for FAT `NotADirectoryError`'s."""

    def __init__(self, msg: str, free_type: int):
        """Construct base class for PyFAT exceptions.

        :param msg: Exception message describing what happened
        :param free_type: `FATDirectoryEntry._FREE_DIR_ENTRY_MARK` or
                          `FATDirectoryEntry._LAST_DIR_ENTRY_MARK`
        """
        NotADirectoryError.__init__(self, msg)
        self.free_type = free_type
