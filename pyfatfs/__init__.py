# -*- coding: utf-8 -*-

"""
Python FAT filesystem module with :doc:`PyFilesystem2 <pyfilesystem2:index>` \
compatibility.

pyfatfs allows interaction with FAT12/16/32 filesystems, either via
:doc:`PyFilesystem2 <pyfilesystem2:index>` for file-level abstraction
or direct interaction with the filesystem for low-level access.

Read-only exFAT volumes are detected automatically by
:class:`pyfatfs.PyFatFS.PyFatFS` and served through
:class:`pyfatfs.ExFatFS.ExFatFS`.
"""

#: Specifies default ("OEM") encoding
from pyfatfs._exceptions import PyFATException, ExFatError, TransactionError, \
    TransactionConflictError, DefragmentationError
from pyfatfs.checkpoint import (
    CheckpointManager,
    Checkpoint,
    CheckpointView,
    CheckpointFile,
    CheckpointInfo,
    CheckpointError,
    CheckpointExistsError,
    CheckpointNotFoundError,
    CheckpointBusyError,
    CheckpointFormatError,
)

FAT_OEM_ENCODING = 'ibm437'
#: Specifies the long file name encoding, which is always UTF-16 (LE)
FAT_LFN_ENCODING = 'utf-16-le'

__all__ = ["PyFATException", "ExFatError", "TransactionError",
           "TransactionConflictError", "DefragmentationError",
           "FAT_OEM_ENCODING",
           "FAT_LFN_ENCODING",
           "CheckpointManager", "Checkpoint", "CheckpointView",
           "CheckpointFile", "CheckpointInfo", "CheckpointError",
           "CheckpointExistsError", "CheckpointNotFoundError",
           "CheckpointBusyError", "CheckpointFormatError"]


def _init_check(func):
    def _wrapper(*args, **kwargs):
        initialized = args[0].initialized

        if initialized is True:
            return func(*args, **kwargs)
        else:
            raise PyFATException("Class has not yet been fully initialized, "
                                 "please instantiate first.")

    return _wrapper
