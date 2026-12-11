# -*- coding: utf-8 -*-

"""Locking primitives shared by the FAT engine and the transaction layer.

Kept in a dependency-free module so that :mod:`pyfatfs.PyFat` can use the
readers/writer lock without importing the (higher level) transaction module.
"""

import contextlib
import threading


class ReadWriteLock:
    """A simple readers/writer lock.

    Any number of readers may hold shared access concurrently; a writer gets
    exclusive access.  Writers are preferred once waiting so a continuous
    stream of readers cannot starve a transaction commit.  Acquisition is
    re-entrant: a thread that already holds the write lock passes read
    acquisitions immediately (internal helpers read clusters while applying
    a write), and read acquisitions nest per thread.
    """

    def __init__(self):
        """Initialise an idle readers/writer lock."""
        self._cond = threading.Condition(threading.RLock())
        self._readers = 0
        self._writer = None
        self._write_depth = 0
        self._writers_waiting = 0
        self._reader_threads = {}

    def acquire_read(self):
        """Acquire shared (read) access, re-entrantly per thread."""
        thread = threading.get_ident()
        with self._cond:
            # A thread that already writes needs no additional read grant.
            if self._writer == thread:
                return
            if thread in self._reader_threads:
                self._reader_threads[thread] += 1
                self._readers += 1
                return
            while self._writer is not None or self._writers_waiting > 0:
                self._cond.wait()
            self._reader_threads[thread] = 1
            self._readers += 1

    def release_read(self):
        """Release one level of shared (read) access."""
        thread = threading.get_ident()
        with self._cond:
            if self._writer == thread:
                # Matches the bypass in acquire_read(): nothing to release.
                return
            count = self._reader_threads.get(thread, 0)
            if count == 0:
                raise RuntimeError("release_read() without acquire_read()")
            count -= 1
            self._readers -= 1
            if count == 0:
                del self._reader_threads[thread]
                if self._readers == 0:
                    self._cond.notify_all()
            else:
                self._reader_threads[thread] = count

    def acquire_write(self):
        """Acquire exclusive (write) access, re-entrantly per thread."""
        thread = threading.get_ident()
        with self._cond:
            if self._writer == thread:
                self._write_depth += 1
                return
            self._writers_waiting += 1
            while self._writer is not None or \
                    (self._readers > 0 and
                     thread not in self._reader_threads):
                self._cond.wait()
            self._writers_waiting -= 1
            self._writer = thread
            self._write_depth = 1

    def release_write(self):
        """Release one level of exclusive (write) access."""
        thread = threading.get_ident()
        with self._cond:
            if self._writer != thread:
                raise RuntimeError("release_write() without acquire_write()")
            self._write_depth -= 1
            if self._write_depth == 0:
                self._writer = None
                self._cond.notify_all()

    @contextlib.contextmanager
    def read_lock(self):
        """Context manager wrapping :meth:`acquire_read`."""
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextlib.contextmanager
    def write_lock(self):
        """Context manager wrapping :meth:`acquire_write`."""
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()
