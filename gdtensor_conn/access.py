"""Concrete file accessor for the simulation storage sessions."""

import ctypes
from bisect import bisect_right
from functools import partial

import numpy as np
from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from ._layout import PayloadIndex
from ._result import Fail, catch, invalid, io_error
from gdtensor.builder import Err, Ok
from .iobackend import FileIO, _external_read, _external_write


def buffer_address(buf) -> int:
    """Address of a writable numpy array or bytearray."""
    if isinstance(buf, np.ndarray):
        return buf.ctypes.data
    return ctypes.addressof((ctypes.c_char * len(buf)).from_buffer(buf))


def call_buffer_callback(callback, buf) -> None:
    out = callback(buffer_address(buf) if len(buf) else 0, len(buf))
    if type(out) is Err:
        raise Fail(out.value)
    if type(out) is not Ok:
        raise invalid("callback", f"buffer callback must return a Result, got {out!r}")


class StorageDataAccessor(DTensorDataAccessor):
    """DTensorDataAccessor[RangeFromStorageView].

    Sessions translate contiguous payload offsets to file offsets.
    Each accessor returned by init_data_accessor belongs to one session.
    """

    def __init__(self, index: PayloadIndex, io: FileIO, session=None) -> None:
        self.index = index
        self.io = io
        self.session = session

    def cache_identity(self):
        if self.session is None:
            return None
        paths = sorted(self.session.abspath(p) for p in self.index.files)
        local = {self.session.abspath(p) for p in self.session.my_files()}
        return tuple(
            self.io.identity(self.session.rank, path, path in local) for path in paths
        )

    def _file_offset(self, file_path, start, end):
        s = self.session
        if s is None:
            raise invalid("session", "storage accessor used outside a session")
        fp = self.index.files.get(file_path)
        if fp is None:
            raise invalid("global_range", f"unknown file {file_path}")
        k = bisect_right(fp.starts, start) - 1
        if k < 0:
            raise invalid("global_range", f"offset {start} before first slot")
        slot = fp.slots[k]
        if end > slot.contiguous_payload_offset + slot.nbytes:
            raise invalid(
                "global_range",
                f"storage range {file_path}@[{start}, {end}) crosses a slot boundary",
            )
        base = s.get_file_offset(slot.pos)
        if type(base) is Err:
            raise Fail(base.value)
        return (
            s,
            s.abspath(file_path),
            base.value + start - slot.contiguous_payload_offset,
        )

    def _range_offset(self, rng):
        start = rng.contiguous_payload_offset
        return self._file_offset(rng.file_path, start, start + rng.size)

    def _strided_offset(self, path, base, width, counts, strides):
        if (
            width < 0
            or len(counts) != len(strides)
            or any(count < 0 for count in counts)
            or any(step < 0 for step in strides)
        ):
            raise invalid("global_range", "invalid tile width, counts, or strides")
        end = base
        if width and all(counts):
            end += width + sum(
                (count - 1) * step for count, step in zip(counts, strides)
            )
        return self._file_offset(path, base, end)

    @catch
    def read_to_buffer(self, global_range, read_to_buffer) -> None:
        s, path, off = self._range_offset(global_range)
        try:
            data = self.io.pread(s.rank, path, off, global_range.size)
        except OSError as exc:
            raise io_error("read", str(exc), path) from None
        call_buffer_callback(read_to_buffer, bytearray(data))

    @staticmethod
    def _ensure_staging(session, path):
        ensure = getattr(session, "ensure_staging", None)
        if ensure is not None:
            ensure(path)

    @catch
    def write_from_buffer(self, global_range, write_from_buffer) -> None:
        s, path, off = self._range_offset(global_range)
        self._ensure_staging(s, global_range.file_path)
        buf = bytearray(global_range.size)
        call_buffer_callback(write_from_buffer, buf)
        try:
            self.io.pwrite(s.rank, path, off, buf)
        except OSError as exc:
            raise io_error("write", str(exc), path) from None

    @_bind_strided_to(read_to_buffer)
    @catch
    def _read_strided_to_buffer(self, path, base, width, counts, strides, buffer):
        s, path, off = self._strided_offset(path, base, width, counts, strides)
        read = getattr(self.io, "_pread_strided", None) or partial(
            _external_read, self.io
        )
        try:
            read(s.rank, path, off, width, counts, strides, buffer)
        except OSError as exc:
            raise io_error("read", str(exc), path) from None

    @_bind_strided_to(write_from_buffer)
    @catch
    def _write_strided_from_buffer(self, path, base, width, counts, strides, buffer):
        s, absolute_path, off = self._strided_offset(path, base, width, counts, strides)
        self._ensure_staging(s, path)
        write = getattr(self.io, "_pwrite_strided", None) or partial(
            _external_write, self.io
        )
        try:
            write(s.rank, absolute_path, off, width, counts, strides, buffer)
        except OSError as exc:
            raise io_error("write", str(exc), absolute_path) from None
