# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Keep completed checkpoint writes out of the active file working set."""
import os
from pathlib import Path
from aura.base.utils.atomic_io import atomic_write


def release_file_cache(path, offset=0, length=0):
    """Best-effort advisory release; immutable contents remain on disk."""
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            release_fd_cache(descriptor, offset, length)
        finally:
            os.close(descriptor)
    except OSError:
        # Cache advice is optional, including on network filesystems. It cannot
        # turn a successfully completed save/load into a training failure.
        return


def release_fd_cache(descriptor, offset=0, length=0):
    """Release clean file cache through an existing descriptor when supported."""
    try:
        os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


class BoundedWriter:
    """Sequential binary sink that bounds completed checkpoint write buffers."""

    def __init__(self, handle, window):
        if type(window) is not int or window <= 0:
            raise ValueError('Checkpoint window must be a positive byte count')
        self.handle = handle
        self.window = window
        self.pending = 0
        self.released = 0

    def write(self, data):
        view = memoryview(data)
        total = 0
        while total < len(view):
            end = min(len(view), total + self.window - self.pending)
            written = self.handle.write(view[total:end])
            if written is None or written <= 0:
                raise OSError('Incomplete checkpoint write')
            total += written
            self.pending += written
            if self.pending >= self.window:
                self.flush()
        return total

    def flush(self):
        self.handle.flush()
        if not self.pending:
            return
        os.fsync(self.handle.fileno())
        position = self.handle.tell()
        # Native torch.save's file-like writer is sequential. A final partial
        # page can be advised again at the next flush without affecting data.
        release_file_cache(self.handle.name, self.released, position - self.released)
        self.released = position
        self.pending = 0

    def tell(self):
        return self.handle.tell()


def bounded_torch_save(state, path, window_bytes=64 * 1024**2):
    """Save the same native format, flushing/advising completed bounded writes."""
    import torch

    if type(window_bytes) is not int or window_bytes <= 0:
        raise ValueError('Checkpoint window must be a positive byte count')

    def write(handle):
        if hasattr(os, 'posix_fadvise'):
            writer = BoundedWriter(handle, window_bytes)
            torch.save(state, writer)
            writer.flush()
        else:
            # Retain the native C++ file writer where cache advice is unavailable.
            torch.save(state, handle.name)

    atomic_write(path, write)


def release_directory_cache(directory, suffix):
    """Release completed local artifacts after their consumer has finished."""
    try:
        for path in Path(directory).iterdir():
            if not path.is_symlink() and path.is_file() and path.name.endswith(suffix):
                release_file_cache(path)
    except OSError:
        return
