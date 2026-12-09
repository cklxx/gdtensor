"""Fail-closed direct byte-range reader for uncompressed torch DCP archives.

When every requested tensor in a DCP checkpoint satisfies a strict structural
whitelist (little-endian v3 zip, single ``ZIP_STORED`` unencrypted payload per
chunk, exact dtype/layout/shape match, standard ``_rebuild_tensor_v2`` header
with ``storage_offset == 0`` and C-contiguous row-major strides, and exact
disjoint chunk coverage), reads stream bytes directly from ``.distcp`` files
via per-thread unbuffered ``FileIO.readinto`` with zero full-model buffering.

Any deviation returns ``None`` so callers fall back verbatim to PyTorch's
official ``torch.distributed.checkpoint.load``.
"""

from __future__ import annotations

import io
import os
import pickle
import stat
import struct
import sys
import threading
import zipfile
from bisect import bisect_right
from dataclasses import dataclass
from math import prod
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

from gdtensor.builder import DTensorTable, global_tensor_meta_of

from ._geometry import itemsize_of, tensor_shape
from ._result import io_error

_MAX_META_ENTRY_BYTES = 64
_MAX_DATA_PKL_BYTES = 65536
_MAX_ND_CHUNKS = 1024
_TENSOR_TAG = object()
_STORAGE_TAG = object()

_TORCH_STORAGE_TYPES: Dict[str, str] = {
    "F16": "HalfStorage",
    "BF16": "BFloat16Storage",
    "F32": "FloatStorage",
    "F64": "DoubleStorage",
    "I8": "CharStorage",
    "U8": "ByteStorage",
    "I32": "IntStorage",
    "I64": "LongStorage",
    "BOOL": "BoolStorage",
}
_VALID_STORAGE_NAMES = frozenset(_TORCH_STORAGE_TYPES.values())


class _UnsupportedPickle(Exception):
    """Raised when ``archive/data.pkl`` uses any non-whitelisted opcode/type."""


def row_major_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    ndim = len(shape)
    if ndim == 0:
        return ()
    strides = [1] * ndim
    for d in range(ndim - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return tuple(strides)


def read_exact_into(handle: io.RawIOBase | io.BufferedIOBase, view: memoryview) -> int:
    total = 0
    while total < len(view):
        n = handle.readinto(view[total:])
        if not n:
            break
        total += n
    return total


class _FileSlice(io.RawIOBase):
    """Read-only seekable window over ``[start, start + length)`` of a binary
    file handle, so ``zipfile.ZipFile`` parses central-directory headers without
    loading gigabyte ``.distcp`` payloads into memory."""

    def __init__(self, handle: BinaryIO, start: int, length: int) -> None:
        self._handle = handle
        self._start = start
        self._length = max(0, length)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._length + offset
        else:
            raise ValueError(f"unsupported whence {whence}")
        if target < 0:
            raise ValueError(f"negative seek position {target}")
        self._pos = target
        return self._pos

    def read(self, size: int = -1) -> bytes:
        rem = self._length - self._pos
        if rem <= 0:
            return b""
        want = rem if size is None or size < 0 else min(size, rem)
        self._handle.seek(self._start + self._pos)
        data = self._handle.read(want)
        self._pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _is_c_contiguous(shape: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    if len(shape) != len(stride):
        return False
    if any(s == 0 for s in shape):
        return True
    expect = 1
    for s, st in zip(reversed(shape), reversed(stride)):
        if s > 1 and st != expect:
            return False
        expect *= s
    return True


def _stub_ordered_dict(*args):
    if args:
        raise _UnsupportedPickle("non-empty OrderedDict")
    return {}


def _stub_rebuild_tensor_v2(*args):
    if len(args) not in (6, 7):
        raise _UnsupportedPickle("unexpected _rebuild_tensor_v2 arity")
    if len(args) == 7 and args[6] is not None:
        raise _UnsupportedPickle("non-None tensor metadata")
    storage, offset, size, stride, requires_grad, hooks = args[:6]
    if type(requires_grad) is not bool or type(hooks) is not dict or hooks:
        raise _UnsupportedPickle("unexpected tensor flags or hooks")
    return (_TENSOR_TAG, storage, offset, size, stride)


class _TensorHeaderUnpickler(pickle.Unpickler):
    """Restricted unpickler accepting only plain ``_rebuild_tensor_v2`` headers."""

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _stub_rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return _stub_ordered_dict
        if module == "torch" and name in _VALID_STORAGE_NAMES:
            return name
        raise _UnsupportedPickle(f"{module}.{name}")

    def persistent_load(self, pid):
        if type(pid) is not tuple or len(pid) != 5 or pid[0] != "storage":
            raise _UnsupportedPickle("unsupported persistent_id")
        st_name, key, location, numel = pid[1], pid[2], pid[3], pid[4]
        if (
            st_name not in _VALID_STORAGE_NAMES
            or type(key) is not str
            or location != "cpu"
            or type(numel) is not int
        ):
            raise _UnsupportedPickle("unsupported storage descriptor")
        return (_STORAGE_TAG, st_name, key, numel)


def _int_tuple(val: object) -> Optional[Tuple[int, ...]]:
    if not isinstance(val, tuple):
        return None
    out: List[int] = []
    for x in val:
        if type(x) is not int:
            return None
        out.append(x)
    return tuple(out)


def _verify_tensor_pickle(
    raw: bytes, expect_storage: str, expect_key: str, expect_shape: Tuple[int, ...]
) -> bool:
    try:
        parsed = _TensorHeaderUnpickler(io.BytesIO(raw)).load()
    except Exception:
        return False
    if type(parsed) is not tuple or len(parsed) != 5 or parsed[0] is not _TENSOR_TAG:
        return False
    storage, offset, size_raw, stride_raw = parsed[1], parsed[2], parsed[3], parsed[4]
    if (
        type(storage) is not tuple
        or len(storage) != 4
        or storage[0] is not _STORAGE_TAG
    ):
        return False
    st_name, key, st_numel = storage[1], storage[2], storage[3]
    size = _int_tuple(size_raw)
    stride = _int_tuple(stride_raw)
    if size is None or stride is None or type(offset) is not int:
        return False
    return (
        st_name == expect_storage
        and key == expect_key
        and offset == 0
        and size == expect_shape
        and st_numel == prod(expect_shape)
        and _is_c_contiguous(size, stride)
    )


def _advise_sequential(fd: int) -> None:
    advise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
    if advise is None or flag is None:
        return
    try:
        advise(fd, 0, 0, flag)
    except OSError:
        pass


def _close_quietly(fh: io.IOBase) -> None:
    try:
        fh.close()
    except OSError:
        pass


_BUFFERED_READ_BYTES = 1 << 20
_SMALL_ND_READ_LIMIT = 65536


class _FdPool:
    """Per-thread read handles closed together on session finish."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._handles: List[io.IOBase] = []
        self._closed = False

    def _register(self, fh: io.IOBase, path: str) -> None:
        with self._lock:
            closed = self._closed
            closed or self._handles.append(fh)
        if closed:
            _close_quietly(fh)
            raise io_error("read", "DCP load session already finished", path)

    def get(self, path: str) -> io.FileIO:
        if self._closed:
            raise io_error("read", "DCP load session already finished", path)
        cache: Optional[Dict[str, io.FileIO]] = getattr(self._local, "fds", None)
        if cache is None:
            cache = {}
            self._local.fds = cache
        fh = cache.get(path)
        if fh is not None and not fh.closed:
            return fh
        fh = io.FileIO(path, "rb")
        _advise_sequential(fh.fileno())
        self._register(fh, path)
        cache[path] = fh
        return fh

    def get_buffered(self, path: str) -> io.BufferedIOBase:
        if self._closed:
            raise io_error("read", "DCP load session already finished", path)
        cache: Optional[Dict[str, io.BufferedIOBase]] = getattr(
            self._local, "bfds", None
        )
        if cache is None:
            cache = {}
            self._local.bfds = cache
        bfh = cache.get(path)
        if bfh is not None and not bfh.closed:
            return bfh
        raw = io.FileIO(path, "rb")
        _advise_sequential(raw.fileno())
        bfh = io.BufferedReader(raw, buffer_size=_BUFFERED_READ_BYTES)
        self._register(bfh, path)
        cache[path] = bfh
        return bfh

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handles = self._handles
            self._handles = []
        for fh in handles:
            _close_quietly(fh)

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class _FlatChunk:
    byte_lo: int
    byte_hi: int
    path: str
    data_base: int


@dataclass(frozen=True)
class _BoxChunk:
    path: str
    data_base: int
    offs: Tuple[int, ...]
    sizes: Tuple[int, ...]
    ends: Tuple[int, ...]
    c_strides: Tuple[int, ...]
    inner: int


def _read_from_file(
    pool: _FdPool, path: str, file_off: int, dst: memoryview, *, buffered: bool = False
) -> None:
    try:
        fh = pool.get_buffered(path) if buffered else pool.get(path)
        fh.seek(file_off)
        got = read_exact_into(fh, dst)
    except (OSError, ValueError) as exc:
        raise io_error("read", str(exc), path) from None
    if got != len(dst):
        raise io_error(
            "read", f"unexpected EOF at {file_off}: got {got} of {len(dst)} bytes", path
        )


def _chunk_inner_dim(
    gshape: Tuple[int, ...], offs: Tuple[int, ...], sizes: Tuple[int, ...]
) -> int:
    inner = len(gshape) - 1
    while inner > 0 and offs[inner] == 0 and sizes[inner] == gshape[inner]:
        inner -= 1
    return inner


def _box_lookup(
    boxes: Tuple[_BoxChunk, ...],
    g_strides: Tuple[int, ...],
    elem: int,
) -> Tuple[_BoxChunk, int, int]:
    ndim = len(g_strides)
    rem = elem
    coords = [0] * ndim
    for d in range(ndim):
        c = rem // g_strides[d]
        rem -= c * g_strides[d]
        coords[d] = c
    for box in boxes:
        if all(box.offs[d] <= coords[d] < box.ends[d] for d in range(ndim)):
            lf = sum((coords[d] - box.offs[d]) * box.c_strides[d] for d in range(ndim))
            inner = box.inner
            stride = g_strides[inner]
            avail = (box.ends[inner] - coords[inner]) * stride - (elem % stride)
            return box, lf, avail
    raise io_error("read", f"global element {elem} not covered by any DCP chunk")


class _DirectTensorSource:
    """Lazy byte-range reader for one validated uncompressed DCP tensor."""

    def __init__(
        self,
        pool: _FdPool,
        itemsize: int,
        g_strides: Tuple[int, ...],
        flat_chunks: Tuple[_FlatChunk, ...],
        flat_starts: Tuple[int, ...],
        box_chunks: Tuple[_BoxChunk, ...],
        gshape: Tuple[int, ...] = (),
    ) -> None:
        self.pool = pool
        self.itemsize = itemsize
        self.g_strides = g_strides
        self.flat_chunks = flat_chunks
        self.flat_starts = flat_starts
        self.box_chunks = box_chunks
        self.gshape = gshape
        self.box_by_bounds: Dict[
            Tuple[Tuple[int, ...], Tuple[int, ...]], Tuple[_BoxChunk, int]
        ] = {(b.offs, b.ends): (b, prod(b.sizes) * itemsize) for b in box_chunks}

    def read_exact_box(
        self,
        box: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
        rel: int,
        size: int,
        dst: memoryview,
    ) -> bool:
        """Fast path: when a storage slot's hyper-rectangle ``[lo, hi)`` in
        ``gshape`` matches one on-disk ``_BoxChunk`` identically, stream
        ``[rel, rel + size)`` in a single contiguous ``readinto`` syscall."""
        if not self.box_by_bounds or size == 0:
            return False
        slot_gshape, lo, hi = box
        if slot_gshape != self.gshape:
            return False
        hit = self.box_by_bounds.get((lo, hi))
        if hit is None:
            return False
        chunk, chunk_nbytes = hit
        if rel < 0 or rel + size > chunk_nbytes:
            return False
        _read_from_file(
            self.pool,
            chunk.path,
            chunk.data_base + rel,
            dst,
            buffered=(size < _SMALL_ND_READ_LIMIT),
        )
        return True

    def read_global_bytes(self, g_lo: int, size: int, dst: memoryview) -> None:
        if size == 0:
            return
        if self.flat_chunks:
            self._read_flat(g_lo, size, dst)
            return
        self._read_nd(g_lo, size, dst)

    def _read_flat(self, g_lo: int, size: int, dst: memoryview) -> None:
        if g_lo < 0 or size < 0 or g_lo + size > self.flat_chunks[-1].byte_hi:
            raise io_error(
                "read", f"global byte range [{g_lo}, {g_lo + size}) out of bounds"
            )
        pos = 0
        cur = g_lo
        idx = bisect_right(self.flat_starts, cur) - 1
        while pos < size:
            ch = self.flat_chunks[idx]
            off_in_ch = cur - ch.byte_lo
            take = min(ch.byte_hi - cur, size - pos)
            _read_from_file(
                self.pool, ch.path, ch.data_base + off_in_ch, dst[pos : pos + take]
            )
            cur += take
            pos += take
            idx += 1

    def _read_nd(self, g_lo: int, size: int, dst: memoryview) -> None:
        isz = self.itemsize
        pos = 0
        cur = g_lo
        while pos < size:
            elem, sub = divmod(cur, isz)
            box, lf, avail_elems = _box_lookup(self.box_chunks, self.g_strides, elem)
            take = min(avail_elems * isz - sub, size - pos)
            file_off = box.data_base + lf * isz + sub
            _read_from_file(
                self.pool,
                box.path,
                file_off,
                dst[pos : pos + take],
                buffered=(take < _SMALL_ND_READ_LIMIT),
            )
            cur += take
            pos += take

    def read_slot_bytes(
        self,
        intervals: np.ndarray,
        prefix: np.ndarray,
        rel: int,
        size: int,
        dst: memoryview,
    ) -> None:
        if size == 0:
            return
        isz = self.itemsize
        i = int(np.searchsorted(prefix, rel, side="right")) - 1
        g_cur = int(intervals[i, 0]) * isz + (rel - int(prefix[i]))
        take = min(int(prefix[i + 1]) - rel, size)
        self.read_global_bytes(g_cur, take, dst[:take])
        pos = take
        i += 1
        while pos < size:
            lo_b = int(intervals[i, 0]) * isz
            seg = min(int(intervals[i, 1]) * isz - lo_b, size - pos)
            self.read_global_bytes(lo_b, seg, dst[pos : pos + seg])
            pos += seg
            i += 1


def close_direct_sources(sources: object) -> None:
    if not isinstance(sources, dict):
        return
    seen: set[int] = set()
    for val in sources.values():
        if isinstance(val, _DirectTensorSource) and id(val.pool) not in seen:
            seen.add(id(val.pool))
            val.pool.close()


def _chunk_is_flat(
    gshape: Tuple[int, ...], offs: Tuple[int, ...], sizes: Tuple[int, ...]
) -> bool:
    first_multi = -1
    for d, s in enumerate(sizes):
        if s > 1:
            first_multi = d
            break
    if first_multi < 0:
        return True
    return all(
        offs[k] == 0 and sizes[k] == gshape[k]
        for k in range(first_multi + 1, len(gshape))
    )


def _boxes_overlap(
    a_off: Tuple[int, ...],
    a_end: Tuple[int, ...],
    b_off: Tuple[int, ...],
    b_end: Tuple[int, ...],
) -> bool:
    return all(a_off[d] < b_end[d] and b_off[d] < a_end[d] for d in range(len(a_off)))


def _verify_box_coverage(
    gshape: Tuple[int, ...],
    specs: List[Tuple[Tuple[int, ...], Tuple[int, ...], object]],
) -> bool:
    if len(specs) > _MAX_ND_CHUNKS:
        return False
    total = sum(prod(csz) for _, csz, _ in specs)
    if total != prod(gshape):
        return False
    ends = [tuple(o + s for o, s in zip(offs, csz)) for offs, csz, _ in specs]
    for i in range(len(specs)):
        a_off, a_end = specs[i][0], ends[i]
        if any(
            _boxes_overlap(a_off, a_end, specs[j][0], ends[j])
            for j in range(i + 1, len(specs))
        ):
            return False
    return True


def _verify_flat_coverage(
    g_numel: int,
    g_strides: Tuple[int, ...],
    specs: List[Tuple[Tuple[int, ...], Tuple[int, ...], object]],
) -> bool:
    runs = []
    for offs, csz, _ in specs:
        start = sum(o * st for o, st in zip(offs, g_strides))
        runs.append((start, start + prod(csz)))
    runs.sort()
    if runs[0][0] != 0 or runs[-1][1] != g_numel:
        return False
    return all(runs[i][0] == runs[i - 1][1] for i in range(1, len(runs)))


def _read_bounded_entry(
    zf: zipfile.ZipFile, by_name: Dict[str, zipfile.ZipInfo], name: str, limit: int
) -> Optional[bytes]:
    zi = by_name.get(name)
    if zi is None or zi.file_size > limit or (zi.flag_bits & 0x1) != 0:
        return None
    with zf.open(zi, "r") as entry:
        data = entry.read(limit + 1)
    return data if len(data) <= limit else None


def _validate_subarchive(
    fh: BinaryIO,
    file_size: int,
    sd_off: int,
    sd_len: int,
    expect_storage: str,
    csz: Tuple[int, ...],
    itemsize: int,
) -> Optional[int]:
    if sd_off < 0 or sd_len <= 0 or sd_off + sd_len > file_size:
        return None
    with zipfile.ZipFile(_FileSlice(fh, sd_off, sd_len)) as zf:
        infos = zf.infolist()
        by_name = {z.filename: z for z in infos}
        if len(by_name) != len(infos):
            return None
        bo = _read_bounded_entry(
            zf, by_name, "archive/byteorder", _MAX_META_ENTRY_BYTES
        )
        ver = _read_bounded_entry(zf, by_name, "archive/version", _MAX_META_ENTRY_BYTES)
        if bo is None or bo.strip() != b"little" or ver is None or ver.strip() != b"3":
            return None
        data_entries = [z for z in infos if z.filename.startswith("archive/data/")]
        if len(data_entries) != 1:
            return None
        zi = data_entries[0]
        key = zi.filename[len("archive/data/") :]
        expect_nbytes = prod(csz) * itemsize
        if (
            not key
            or "/" in key
            or zi.compress_type != zipfile.ZIP_STORED
            or (zi.flag_bits & 0x1) != 0
            or zi.file_size != expect_nbytes
        ):
            return None
        pkl_raw = _read_bounded_entry(
            zf, by_name, "archive/data.pkl", _MAX_DATA_PKL_BYTES
        )
        if pkl_raw is None or not _verify_tensor_pickle(
            pkl_raw, expect_storage, key, csz
        ):
            return None
        header_offset = zi.header_offset
    if header_offset < 0 or header_offset + 30 > sd_len:
        return None
    fh.seek(sd_off + header_offset)
    lh = fh.read(30)
    if len(lh) != 30 or lh[:4] != b"PK\x03\x04":
        return None
    lflags, lcomp = struct.unpack("<HH", lh[6:10])
    if (lflags & 0x1) != 0 or lcomp != zipfile.ZIP_STORED:
        return None
    nlen, elen = struct.unpack("<HH", lh[26:30])
    data_base = sd_off + header_offset + 30 + nlen + elen
    if data_base + expect_nbytes > sd_off + sd_len:
        return None
    return data_base


def _safe_regular_path(root_real: str, rel: str) -> Optional[Tuple[str, int]]:
    if not rel or os.path.isabs(rel):
        return None
    full = os.path.realpath(os.path.join(root_real, rel))
    if full == root_real or os.path.commonpath([root_real, full]) != root_real:
        return None
    st = os.stat(full)
    if not stat.S_ISREG(st.st_mode):
        return None
    return full, st.st_size


def _index_storage_data(
    storage_data: dict, wanted: set[str]
) -> Optional[Dict[str, Dict[Tuple[int, ...], object]]]:
    by_fqn: Dict[str, Dict[Tuple[int, ...], object]] = {}
    for idx, sd in storage_data.items():
        if idx.fqn not in wanted:
            continue
        offs = tuple(int(x) for x in idx.offset) if idx.offset is not None else ()
        bucket = by_fqn.setdefault(idx.fqn, {})
        if offs in bucket:
            return None
        bucket[offs] = sd
    return by_fqn


@dataclass
class _TensorPlan:
    fqn: str
    gshape: Tuple[int, ...]
    g_strides: Tuple[int, ...]
    itemsize: int
    storage_name: str
    all_flat: bool
    specs: List[Tuple[Tuple[int, ...], Tuple[int, ...], object]]


def _plan_one_tensor(
    nd, sd_meta: dict, by_fqn: dict, torch_mod, ts_meta_cls
) -> Optional[_TensorPlan]:
    fqn = nd.global_tensor_id
    meta = global_tensor_meta_of(nd)
    storage_name = _TORCH_STORAGE_TYPES.get(meta.dtype)
    ts = sd_meta.get(fqn)
    if storage_name is None or ts is None or type(ts) is not ts_meta_cls:
        return None
    gshape = tensor_shape(meta)
    props = getattr(ts, "properties", None)
    if props is None or tuple(int(x) for x in ts.size) != gshape:
        return None
    expect_dt = getattr(torch_mod, _TORCH_DTYPE_ATTRS[meta.dtype])
    if props.dtype != expect_dt or props.layout != torch_mod.strided:
        return None
    itemsize = itemsize_of(meta)
    g_strides = row_major_strides(gshape)
    if 0 in gshape:
        return _TensorPlan(fqn, gshape, g_strides, itemsize, storage_name, True, [])
    sd_map = by_fqn.get(fqn, {})
    if not ts.chunks or len(sd_map) != len(ts.chunks):
        return None
    specs: List[Tuple[Tuple[int, ...], Tuple[int, ...], object]] = []
    for ch in ts.chunks:
        offs = tuple(int(x) for x in ch.offsets)
        csz = tuple(int(x) for x in ch.sizes)
        if len(offs) != len(gshape) or len(csz) != len(gshape):
            return None
        if any(s <= 0 or o < 0 or o + s > g for o, s, g in zip(offs, csz, gshape)):
            return None
        sd = sd_map.get(offs)
        if sd is None:
            return None
        specs.append((offs, csz, sd))
    all_flat = all(_chunk_is_flat(gshape, o, s) for o, s, _ in specs)
    ok = (
        _verify_flat_coverage(prod(gshape), g_strides, specs)
        if all_flat
        else _verify_box_coverage(gshape, specs)
    )
    if not ok:
        return None
    return _TensorPlan(fqn, gshape, g_strides, itemsize, storage_name, all_flat, specs)


_TORCH_DTYPE_ATTRS: Dict[str, str] = {
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "I8": "int8",
    "U8": "uint8",
    "I32": "int32",
    "I64": "int64",
    "BOOL": "bool",
}


def _append_chunk_entry(
    fh: BinaryIO,
    full: str,
    file_size: int,
    item: Tuple[_TensorPlan, Tuple[int, ...], Tuple[int, ...], object],
    resolved: Dict[str, List[Tuple[str, int, Tuple[int, ...], Tuple[int, ...]]]],
) -> bool:
    plan, offs, csz, sd = item
    sd_off = int(getattr(sd, "offset"))
    sd_len = int(getattr(sd, "length"))
    base = _validate_subarchive(
        fh, file_size, sd_off, sd_len, plan.storage_name, csz, plan.itemsize
    )
    if base is None:
        return False
    resolved[plan.fqn].append((full, base, offs, csz))
    return True


def _resolve_file_chunks(
    root_real: str,
    rel: str,
    items: List[Tuple[_TensorPlan, Tuple[int, ...], Tuple[int, ...], object]],
    resolved: Dict[str, List[Tuple[str, int, Tuple[int, ...], Tuple[int, ...]]]],
) -> bool:
    checked = _safe_regular_path(root_real, rel)
    if checked is None:
        return False
    full, file_size = checked
    with open(full, "rb") as fh:
        return all(
            _append_chunk_entry(fh, full, file_size, item, resolved) for item in items
        )


def _build_tensor_source(
    pool: _FdPool,
    plan: _TensorPlan,
    entries: List[Tuple[str, int, Tuple[int, ...], Tuple[int, ...]]],
) -> _DirectTensorSource:
    if not entries:
        return _DirectTensorSource(
            pool, plan.itemsize, plan.g_strides, (), (), (), plan.gshape
        )
    if plan.all_flat:
        chunks = []
        for path, base, offs, csz in entries:
            lo = sum(o * st for o, st in zip(offs, plan.g_strides)) * plan.itemsize
            hi = lo + prod(csz) * plan.itemsize
            chunks.append(_FlatChunk(lo, hi, path, base))
        chunks.sort(key=lambda c: c.byte_lo)
        starts = tuple(c.byte_lo for c in chunks)
        return _DirectTensorSource(
            pool, plan.itemsize, plan.g_strides, tuple(chunks), starts, (), plan.gshape
        )
    boxes = tuple(
        _BoxChunk(
            path=path,
            data_base=base,
            offs=offs,
            sizes=csz,
            ends=tuple(o + s for o, s in zip(offs, csz)),
            c_strides=row_major_strides(csz),
            inner=_chunk_inner_dim(plan.gshape, offs, csz),
        )
        for path, base, offs, csz in entries
    )
    return _DirectTensorSource(
        pool, plan.itemsize, plan.g_strides, (), (), boxes, plan.gshape
    )


def _group_plans_by_file(plans: List[_TensorPlan]) -> Dict[str, List]:
    by_file: Dict[str, List] = {}
    for plan in plans:
        for offs, csz, sd in plan.specs:
            rel = str(getattr(sd, "relative_path"))
            by_file.setdefault(rel, []).append((plan, offs, csz, sd))
    return by_file


def _build_direct_sources_checked(
    table: DTensorTable, root: str
) -> Optional[Dict[str, object]]:
    import torch
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    with open(os.path.join(root, ".metadata"), "rb") as handle:
        meta = pickle.load(handle)
    sd_meta = meta.state_dict_metadata
    storage_data = meta.storage_data
    if not isinstance(sd_meta, dict) or not isinstance(storage_data, dict):
        return None
    wanted = {nd.global_tensor_id for nd in table.named_d_tensors}
    by_fqn = _index_storage_data(storage_data, wanted)
    if by_fqn is None:
        return None
    plans: List[_TensorPlan] = []
    for nd in table.named_d_tensors:
        plan = _plan_one_tensor(nd, sd_meta, by_fqn, torch, TensorStorageMetadata)
        if plan is None:
            return None
        plans.append(plan)
    root_real = os.path.realpath(root)
    resolved: Dict[str, List] = {p.fqn: [] for p in plans}
    for rel, items in _group_plans_by_file(plans).items():
        if not _resolve_file_chunks(root_real, rel, items, resolved):
            return None
    pool = _FdPool()
    return {p.fqn: _build_tensor_source(pool, p, resolved[p.fqn]) for p in plans}


def try_build_direct_sources(
    table: DTensorTable, root: str
) -> Optional[Dict[str, object]]:
    """Return ``fqn -> _DirectTensorSource`` if every requested tensor passes
    the strict fail-closed direct-read whitelist, else ``None``."""
    if sys.byteorder != "little":
        return None
    try:
        return _build_direct_sources_checked(table, root)
    except Exception:
        return None
