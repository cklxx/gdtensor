"""Real torch DCP backend for the simulation storage sessions.

The upper layer keeps the gdtensor copy plan and data accessor on the data
path. Ranks write their owned slots to a staging area. The coordinator
assembles the logical tensors and writes the checkpoint with the real
``torch.distributed.checkpoint`` API, so the on-disk artifact is genuine DCP:
a pickle ``.metadata`` (TensorStorageMetadata + storage_data) and torch_save
payload files (``__<rank>_<shard>.distcp``).

Dtype handling is byte-exact: staged slot bytes are the raw element bytes of
the tensor dtype. We never widen BF16 through float32 -- the 2-byte slot bytes
are interpreted directly as ``torch.bfloat16`` on save and recovered as raw
bytes through a ``uint8`` view on load. numpy has no bfloat16, so the torch
tensor is built straight from the raw buffer.
"""

from __future__ import annotations

import io
import os
import shutil
import threading
import weakref
from bisect import bisect_right
from dataclasses import dataclass, field
from math import prod
from typing import BinaryIO, Dict, List

import numpy as np

from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from gdtensor.builder import (
    DTensorTable,
    Ok,
    TensorComponentPos,
    global_tensor_meta_of,
)
from gdtensor.session import StorageLoadSession, StorageSaveSession

from ._dcp_direct import (
    _DirectTensorSource,
    _FileSlice,
    close_direct_sources,
    read_exact_into as _read_exact_into,
    row_major_strides as _row_major_strides,
    try_build_direct_sources,
)
from ._geometry import itemsize_of, nonempty_columns, numel_of, tensor_shape
from ._layout import PayloadIndex
from ._result import catch, invalid, io_error, not_found
from .iobackend import _strided_offsets

STAGE_DIR = ".gdtensor_dcp_stage"

_TORCH_DTYPES = {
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


def _torch_dtype(meta):
    import torch

    try:
        return getattr(torch, _TORCH_DTYPES[meta.dtype])
    except KeyError:
        raise invalid("dtype", f"unsupported dtype for DCP simulation: {meta.dtype!r}")


def _slot_key(pos: TensorComponentPos) -> str:
    safe = pos.tensor_id.replace("/", "_")
    return f"{safe}.slot{pos.rank}"


def _check_slot_bytes(
    buf: bytearray | None, pos: TensorComponentPos, rank: int, expect: int
) -> bytearray:
    if buf is None:
        raise io_error("read", f"missing staged slot {_slot_key(pos)}")
    if len(buf) != expect:
        raise io_error(
            "read", f"slot rank {rank} has {len(buf)} bytes, expected {expect}"
        )
    return buf


def _scatter_intervals(
    dst: np.ndarray,
    src: np.ndarray,
    intervals: np.ndarray,
    itemsize: int,
    covered: List[tuple[int, int]],
) -> None:
    cursor = 0
    for lo_raw, hi_raw in intervals.tolist():
        lo, hi = int(lo_raw), int(hi_raw)
        seg = (hi - lo) * itemsize
        dst[lo * itemsize : hi * itemsize] = src[cursor : cursor + seg]
        covered.append((lo, hi))
        cursor += seg


def _intervals_cover_exact(covered: List[tuple[int, int]], numel: int) -> bool:
    if numel == 0:
        return True
    if not covered:
        return False
    covered.sort()
    reach = 0
    for lo, hi in covered:
        if lo < 0 or hi > numel or lo > reach:
            return False
        if hi > reach:
            reach = hi
    return reach == numel


@dataclass
class _Stage:
    """Process-local staging area for one checkpoint root.

    Thread mode keeps full slot buffers in memory; process mode keeps only
    per-slot file paths and assembles by reading them back.
    """

    root: str
    slots: Dict[tuple, bytearray] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def stage_dir(self) -> str:
        return os.path.join(self.root, STAGE_DIR)

    def path(self, pos: TensorComponentPos) -> str:
        return os.path.join(self.stage_dir(), _slot_key(pos))

    def write(self, slot, rel: int, data: bytes | bytearray | memoryview) -> None:
        key = (slot.pos.tensor_id, slot.pos.rank)
        with self.lock:
            buf = self.slots.setdefault(key, bytearray(slot.nbytes))
            buf[rel : rel + len(data)] = data

    def bytes_of(self, pos: TensorComponentPos) -> bytes:
        with self.lock:
            return bytes(self.slots[(pos.tensor_id, pos.rank)])

    def scatter_into(
        self,
        pos: TensorComponentPos,
        rank: int,
        intervals: np.ndarray,
        itemsize: int,
        expect: int,
        dst: np.ndarray,
        covered: List[tuple[int, int]],
    ) -> None:
        with self.lock:
            buf = _check_slot_bytes(
                self.slots.get((pos.tensor_id, pos.rank)), pos, rank, expect
            )
            src = np.frombuffer(buf, dtype=np.uint8)
            _scatter_intervals(dst, src, intervals, itemsize, covered)

    def ensure_capacity(self, slot, path: str) -> None:
        if not os.path.exists(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
            os.ftruncate(fd, slot.nbytes)
            os.close(fd)


_STAGES: Dict[str, _Stage] = {}
_STAGE_LOCK = threading.Lock()


def _stage_for(root: str) -> _Stage:
    with _STAGE_LOCK:
        stage = _STAGES.get(root)
        if stage is None:
            stage = _Stage(root)
            _STAGES[root] = stage
        return stage


def _read_single_disk_interval(
    handle: io.BufferedReader,
    intervals: np.ndarray,
    itemsize: int,
    expect: int,
    rank: int,
    dst: np.ndarray,
    covered: List[tuple[int, int]],
) -> None:
    lo, hi = int(intervals[0, 0]), int(intervals[0, 1])
    got = _read_exact_into(handle, memoryview(dst)[lo * itemsize : hi * itemsize])
    if got != expect:
        raise io_error("read", f"slot rank {rank} has {got} bytes, expected {expect}")
    covered.append((lo, hi))


def _scatter_disk_slot(
    pos: TensorComponentPos,
    rank: int,
    stage: _Stage,
    intervals: np.ndarray,
    itemsize: int,
    expect: int,
    dst: np.ndarray,
    covered: List[tuple[int, int]],
) -> None:
    path = stage.path(pos)
    if not os.path.exists(path):
        raise io_error("read", f"missing staged slot {_slot_key(pos)}", path)
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size != expect:
            raise io_error(
                "read", f"slot rank {rank} has {size} bytes, expected {expect}"
            )
        if len(intervals) == 1:
            _read_single_disk_interval(
                handle, intervals, itemsize, expect, rank, dst, covered
            )
            return
        raw = handle.read()
    if len(raw) != expect:
        raise io_error(
            "read", f"slot rank {rank} has {len(raw)} bytes, expected {expect}"
        )
    _scatter_intervals(
        dst, np.frombuffer(raw, dtype=np.uint8), intervals, itemsize, covered
    )


def _assemble_tensor(nd, stage: _Stage, on_disk: bool):
    """Rebuild one full global tensor from its non-empty storage slots.

    Returns a torch tensor in the tensor's own dtype (BF16 stays BF16; it is
    never widened through float32). Verifies every expected slot is present and
    byte-complete and that every element of the global tensor was staged.
    """
    meta = global_tensor_meta_of(nd)
    n = numel_of(meta)
    itemsize = itemsize_of(meta)
    arr = np.empty(n * itemsize, dtype=np.uint8)
    covered: List[tuple[int, int]] = []
    for rank, owned in nonempty_columns(nd).items():
        pos = TensorComponentPos(nd.global_tensor_id, rank)
        intervals = owned.intervals
        expect = owned.numel * itemsize
        if on_disk:
            _scatter_disk_slot(
                pos, rank, stage, intervals, itemsize, expect, arr, covered
            )
        else:
            stage.scatter_into(pos, rank, intervals, itemsize, expect, arr, covered)
    if not _intervals_cover_exact(covered, n):
        raise io_error(
            "read", f"tensor {nd.global_tensor_id} staged incompletely before publish"
        )
    return _torch_from_u8_array(arr, meta)


def _torch_from_u8_array(arr: np.ndarray, meta):
    import torch

    shape = tensor_shape(meta)
    if 0 in shape:
        return torch.empty(shape, dtype=_torch_dtype(meta))
    return torch.from_numpy(arr).view(_torch_dtype(meta)).reshape(shape)


def _torch_from_raw(raw: bytes, meta):
    shape = tensor_shape(meta)
    if 0 in shape:
        import torch

        return torch.empty(shape, dtype=_torch_dtype(meta))
    return _torch_from_u8_array(np.frombuffer(raw, dtype=np.uint8).copy(), meta)


def _tensor_u8(tensor) -> np.ndarray:
    import torch

    t = torch.as_tensor(tensor)
    if not t.is_contiguous():
        t = t.contiguous()
    return t.reshape(-1).view(torch.uint8).numpy()


def _real_dcp_save(
    table: DTensorTable, stage: _Stage, root: str, on_disk: bool
) -> None:
    from torch.distributed.checkpoint import save as dcp_save

    state = {
        nd.global_tensor_id: _assemble_tensor(nd, stage, on_disk)
        for nd in table.named_d_tensors
    }
    dcp_save(state, checkpoint_id=root, no_dist=True)


def _empty_torch_tensor(meta):
    import torch

    return torch.empty(tensor_shape(meta), dtype=_torch_dtype(meta))


def _torch_dcp_load(table: DTensorTable, root: str) -> Dict[str, object]:
    from torch.distributed.checkpoint import load as dcp_load

    state: Dict[str, object] = {
        nd.global_tensor_id: _empty_torch_tensor(global_tensor_meta_of(nd))
        for nd in table.named_d_tensors
    }
    dcp_load(state, checkpoint_id=root, no_dist=True)
    return state


def _real_dcp_load(table: DTensorTable, root: str) -> Dict[str, object]:
    direct = try_build_direct_sources(table, root)
    if direct is not None:
        return direct
    return _torch_dcp_load(table, root)


def _storage_offsets(root: str) -> Dict[str, int]:
    """Read ``storage_data[MetadataIndex(fqn)].offset`` from the real pickle
    ``.metadata``."""
    import pickle

    with open(os.path.join(root, ".metadata"), "rb") as handle:
        meta = pickle.loads(handle.read())
    return {idx.fqn: sd.offset for idx, sd in meta.storage_data.items()}


def _chunk_flat_offset(offs, shape) -> int:
    """Row-major contiguous flat element offset of a chunk's (offsets, shape)."""
    flat = 0
    for i, o in enumerate(offs):
        stride = prod(shape[i + 1 :]) if i + 1 < len(shape) else 1
        flat += int(o) * stride
    return flat


def _map_global_point(
    flat: int,
    g_strides: tuple[int, ...],
    c_strides: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    inner: int,
) -> tuple[int, int] | None:
    rem = flat
    lf = 0
    c_inner = 0
    for d in range(len(g_strides)):
        coord = rem // g_strides[d]
        rem -= coord * g_strides[d]
        rel = coord - ch_off[d]
        if rel < 0 or rel >= ch_shape[d]:
            return None
        if d == inner:
            c_inner = coord
        lf += rel * c_strides[d]
    return lf, c_inner


def _outer_chunk_runs(
    pairs: List[tuple[int, int]],
    gshape: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    stride0: int,
) -> List[tuple[int, int]] | None:
    if ch_off[0] < 0 or ch_off[0] + ch_shape[0] > gshape[0]:
        return None
    chunk_lo = ch_off[0] * stride0
    chunk_hi = (ch_off[0] + ch_shape[0]) * stride0
    runs: List[tuple[int, int]] = []
    for a, b in pairs:
        if a >= b:
            continue
        if a < chunk_lo or b > chunk_hi:
            return None
        runs.append((a - chunk_lo, b - chunk_lo))
    return runs


def _split_inner_interval(
    a: int,
    b: int,
    g_strides: tuple[int, ...],
    c_strides: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    inner: int,
    inner_hi: int,
    runs: List[tuple[int, int]],
) -> bool:
    inner_stride = g_strides[inner]
    cur = a
    while cur < b:
        mapped = _map_global_point(cur, g_strides, c_strides, ch_off, ch_shape, inner)
        if mapped is None:
            return False
        lf, c_inner = mapped
        avail = (inner_hi - c_inner) * inner_stride - (cur % inner_stride)
        step = min(b - cur, avail)
        runs.append((lf, lf + step))
        cur += step
    return True


def _inner_chunk_runs(
    pairs: List[tuple[int, int]],
    gshape: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    g_strides: tuple[int, ...],
    c_strides: tuple[int, ...],
    inner: int,
) -> List[tuple[int, int]] | None:
    g_numel = prod(gshape)
    inner_hi = min(ch_off[inner] + ch_shape[inner], gshape[inner])
    runs: List[tuple[int, int]] = []
    for a, b in pairs:
        if a >= b:
            continue
        if a < 0 or b > g_numel:
            return None
        ok = _split_inner_interval(
            a, b, g_strides, c_strides, ch_off, ch_shape, inner, inner_hi, runs
        )
        if not ok:
            return None
    return runs


def _intervals_chunk_local_run(intervals, gshape, ch_off, ch_shape):
    """Map the slot's owned GLOBAL flat element intervals ``[lo, hi)`` to
    chunk-local packed indices in O(len(intervals) * ndim) time and memory.

    Returns ``(local_start_elem, n_elems)`` iff the owned elements form a SINGLE
    contiguous run inside this chunk's packed row-major region, i.e. iff a
    ``pread(base + local_start*itemsize, n_elems*itemsize)`` yields exactly the
    slot's bytes. Returns ``None`` when the owned elements fall outside the
    chunk, overlap, or are strided / non-contiguous in the packed chunk (e.g. an
    inner-axis column shard inside a full-tensor no_dist chunk) — such a slot
    cannot be represented by one base offset and must raise InvalidArg rather
    than silently return a wrong window.
    """
    gshape = tuple(int(x) for x in gshape)
    ch_off = tuple(int(x) for x in ch_off)
    ch_shape = tuple(int(x) for x in ch_shape)
    if len(ch_off) != len(gshape) or len(ch_shape) != len(gshape):
        return None
    if any(s <= 0 for s in ch_shape):
        return None
    pairs = [(int(a), int(b)) for a, b in np.asarray(intervals, dtype=np.int64)]
    if not pairs:
        return None
    if len(gshape) == 0:
        return (0, 1) if pairs == [(0, 1)] else None

    g_strides = _row_major_strides(gshape)
    c_strides = _row_major_strides(ch_shape)
    # Deepest dimension where the chunk does not span the full global extent.
    inner = len(gshape) - 1
    while inner > 0 and ch_off[inner] == 0 and ch_shape[inner] == gshape[inner]:
        inner -= 1

    if inner == 0:
        local_runs = _outer_chunk_runs(pairs, gshape, ch_off, ch_shape, g_strides[0])
    else:
        local_runs = _inner_chunk_runs(
            pairs, gshape, ch_off, ch_shape, g_strides, c_strides, inner
        )
    if not local_runs:
        return None
    local_runs.sort()
    total = local_runs[0][1] - local_runs[0][0]
    prev_end = local_runs[0][1]
    for lo, hi in local_runs[1:]:
        if lo < prev_end:
            return None
        total += hi - lo
        prev_end = hi
    if local_runs[-1][1] - local_runs[0][0] != total:
        return None  # gap between owned elements in chunk-packed order
    return local_runs[0][0], total


def _resolve_file_entries(
    root: str,
    rel: str,
    entries: List,
    sd_meta: dict,
    out: Dict[str, List[tuple]],
) -> None:
    with open(os.path.join(root, rel), "rb") as handle:
        for fqn, sd, idx in entries:
            chunk = _resolve_one_subarchive(root, rel, fqn, sd, handle)
            offs = tuple(int(x) for x in idx.offset) if idx.offset is not None else ()
            ts = sd_meta[fqn]
            shape = tuple(int(x) for x in ts.size)
            # Find the ChunkStorageMetadata whose offsets match idx.offset.
            ch_meta = next(
                c for c in ts.chunks if tuple(int(x) for x in c.offsets) == offs
            )
            ch_shape = tuple(int(x) for x in ch_meta.sizes)
            out.setdefault(fqn, []).append(
                (*chunk, _chunk_flat_offset(offs, shape), offs, ch_shape)
            )


def _raw_payload_bases(root: str) -> Dict[str, List[tuple]]:
    """Resolve the real byte offset of each tensor's raw payload inside the
    torch-written ``.distcp`` archive, by parsing the archive structure (never by
    searching for raw byte content, never a hard-coded header constant).

    Each ``storage_data[MetadataIndex(fqn)]`` points at a self-contained sub-archive
    of ``length`` bytes (a torch zip). Inside it the raw tensor bytes are the
    ``archive/data/<n>`` zip entry (``data.pkl`` is the pickle, not the payload).
    The payload file offset = sub-archive start + (local-header offset of the
    data entry + 30 + filename length + extra-field length).

    Returns fqn -> list of (distcp_file, raw_payload_base, payload_nbytes,
    chunk_flat_offset, chunk_offsets, chunk_shape). Non-tensor entries such as
    ``BytesStorageMetadata`` (e.g. framework ``_extra_state`` blobs) are skipped.
    """
    import pickle

    with open(os.path.join(root, ".metadata"), "rb") as handle:
        meta = pickle.loads(handle.read())
    out: Dict[str, List[tuple]] = {}
    by_file: Dict[str, List] = {}
    for idx, sd in meta.storage_data.items():
        ts = meta.state_dict_metadata.get(idx.fqn)
        if ts is not None and not (hasattr(ts, "size") and hasattr(ts, "chunks")):
            continue
        by_file.setdefault(sd.relative_path, []).append((idx.fqn, sd, idx))
    for rel, entries in by_file.items():
        _resolve_file_entries(root, rel, entries, meta.state_dict_metadata, out)
    return out


def _resolve_one_subarchive(root: str, rel: str, fqn: str, sd, handle: BinaryIO):
    import struct
    import zipfile

    window = _FileSlice(handle, int(sd.offset), int(sd.length))
    with zipfile.ZipFile(window) as zf:
        zi = next(
            z
            for z in zf.infolist()
            if z.filename.startswith("archive/data/")
            and z.filename != "archive/data.pkl"
        )
        if zi.compress_type != 0:
            msg = f"{fqn}: unsupported DCP payload compression {zi.compress_type}"
            raise io_error("read", msg, os.path.join(root, rel))
        header_offset = zi.header_offset
        file_size = zi.file_size
    handle.seek(int(sd.offset) + header_offset)
    lh = handle.read(30)
    if len(lh) < 30:
        msg = f"{fqn}: truncated zip local header"
        raise io_error("read", msg, os.path.join(root, rel))
    nlen, elen = struct.unpack("<HH", lh[26:30])
    data_in_sub = header_offset + 30 + nlen + elen
    return (rel, int(sd.offset) + data_in_sub, file_size)


def _resolve_span(index: PayloadIndex, file_path: str, start: int, end: int):
    if end < start:
        raise invalid("global_range", "negative range size")
    fp = index.files.get(file_path)
    if fp is None:
        raise invalid("global_range", f"unknown file {file_path}")
    k = bisect_right(fp.starts, start) - 1
    if k < 0:
        raise invalid("global_range", "payload offset before first slot")
    slot = fp.slots[k]
    if end > slot.contiguous_payload_offset + slot.nbytes:
        raise invalid("global_range", "range crosses a slot boundary")
    return slot, start - slot.contiguous_payload_offset


def _resolve_slot(index: PayloadIndex, rng):
    """Map a file/payload-offset range back to its owning slot."""
    start = rng.contiguous_payload_offset
    return _resolve_span(index, rng.file_path, start, start + rng.size)


def _tile_bounds(base: int, width: int, counts, strides) -> tuple[int, int]:
    if (
        width < 0
        or len(counts) != len(strides)
        or any(c < 0 for c in counts)
        or any(s < 0 for s in strides)
    ):
        raise invalid("global_range", "invalid tile width, counts, or strides")
    if width == 0 or any(c == 0 for c in counts):
        return base, 0
    end = base + width + sum((c - 1) * s for c, s in zip(counts, strides))
    return end, width * prod(counts)


def _is_contiguous_tile(width: int, counts, strides) -> bool:
    expect = width
    for c, s in zip(reversed(counts), reversed(strides)):
        if c > 1 and s != expect:
            return False
        expect *= c
    return True


def _copy_tensor_slot_into(
    flat_u8: np.ndarray,
    intervals: np.ndarray,
    prefix: np.ndarray,
    isz: int,
    rel: int,
    size: int,
    dst: memoryview,
) -> None:
    if size == 0:
        return
    out = np.frombuffer(dst, dtype=np.uint8)
    i = int(np.searchsorted(prefix, rel, side="right")) - 1
    g0 = int(intervals[i, 0]) * isz + (rel - int(prefix[i]))
    take = min(int(prefix[i + 1]) - rel, size)
    out[:take] = flat_u8[g0 : g0 + take]
    cursor = take
    i += 1
    while cursor < size:
        lo_b = int(intervals[i, 0]) * isz
        seg = min(int(intervals[i, 1]) * isz - lo_b, size - cursor)
        out[cursor : cursor + seg] = flat_u8[lo_b : lo_b + seg]
        cursor += seg
        i += 1


class _DcpAccessor(DTensorDataAccessor):
    """Routes gdtensor copy ranges to staged slots (save) or to direct DCP
    chunk readers / fallback tensors loaded by real DCP (load)."""

    def __init__(
        self,
        mode: str,
        index: PayloadIndex,
        stage: _Stage,
        full: Dict[str, object] | None = None,
        load_full=None,
        identity=None,
    ):
        self.mode = mode
        self.load_full = load_full
        self.identity = identity
        self.index = index
        self.stage = stage
        self.full: Dict[str, object] = full if full is not None else {}
        self._loaded = full is not None
        self._flat_u8: Dict[str, np.ndarray] = {}
        self._slot_bytes: Dict[TensorComponentPos, tuple[np.ndarray, np.ndarray]] = {}

    def cache_identity(self) -> object | None:
        return self.identity() if self.identity is not None else None

    def _ensure_loaded(self) -> None:
        if not self._loaded and self.load_full is not None:
            self.full = self.load_full()
            self._loaded = True

    def release(self) -> None:
        close_direct_sources(self.full)
        self._flat_u8.clear()
        self.full = {}
        self._loaded = False

    def _byte_intervals(self, slot) -> tuple[np.ndarray, np.ndarray]:
        cached = self._slot_bytes.get(slot.pos)
        if cached is not None:
            return cached
        intervals = slot.intervals
        lengths = (intervals[:, 1] - intervals[:, 0]) * int(slot.itemsize)
        prefix = np.empty(len(intervals) + 1, dtype=np.int64)
        prefix[0] = 0
        if len(lengths):
            np.cumsum(lengths, out=prefix[1:])
        cached = (intervals, prefix)
        self._slot_bytes[slot.pos] = cached
        return cached

    def _tensor_bytes(self, tensor_id: str) -> np.ndarray:
        view = self._flat_u8.get(tensor_id)
        if view is None:
            view = _tensor_u8(self.full[tensor_id])
            self._flat_u8[tensor_id] = view
        return view

    def _read_slot_into(self, slot, rel: int, size: int, dst: memoryview) -> None:
        intervals, prefix = self._byte_intervals(slot)
        src = self.full[slot.pos.tensor_id]
        if isinstance(src, _DirectTensorSource):
            src.read_slot_bytes(intervals, prefix, rel, size, dst)
            return
        flat_u8 = self._tensor_bytes(slot.pos.tensor_id)
        _copy_tensor_slot_into(
            flat_u8, intervals, prefix, int(slot.itemsize), rel, size, dst
        )

    def _write_process(self, slot, rel: int, data: bytes | bytearray) -> None:
        path = self.stage.path(slot.pos)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.stage.ensure_capacity(slot, path)
        from .file_cache import pwrite_all

        fd = os.open(path, os.O_WRONLY)
        try:
            pwrite_all(fd, data, rel)
        finally:
            os.close(fd)

    @catch
    def write_from_buffer(self, global_range, write_from_buffer) -> None:
        from .access import call_buffer_callback

        slot, rel = _resolve_slot(self.index, global_range)
        buf = bytearray(global_range.size)
        call_buffer_callback(write_from_buffer, buf)
        if self.mode == "thread":
            self.stage.write(slot, rel, buf)
        else:
            self._write_process(slot, rel, buf)

    @catch
    def read_to_buffer(self, global_range, read_to_buffer) -> None:
        from .access import call_buffer_callback

        slot, rel = _resolve_slot(self.index, global_range)
        self._ensure_loaded()
        size = int(global_range.size)
        if size == 0:
            call_buffer_callback(read_to_buffer, np.empty(0, dtype=np.uint8))
            return
        intervals, prefix = self._byte_intervals(slot)
        src = self.full[slot.pos.tensor_id]
        if isinstance(src, _DirectTensorSource):
            out = np.empty(size, dtype=np.uint8)
            src.read_slot_bytes(intervals, prefix, rel, size, memoryview(out))
            call_buffer_callback(read_to_buffer, out)
            return
        flat_u8 = self._tensor_bytes(slot.pos.tensor_id)
        isz = int(slot.itemsize)
        i0 = int(np.searchsorted(prefix, rel, side="right")) - 1
        g0 = int(intervals[i0, 0]) * isz + (rel - int(prefix[i0]))
        if int(prefix[i0 + 1]) - rel >= size:
            # Zero-copy slice directly into the loaded torch tensor buffer.
            call_buffer_callback(read_to_buffer, flat_u8[g0 : g0 + size])
            return
        out = np.empty(size, dtype=np.uint8)
        _copy_tensor_slot_into(
            flat_u8, intervals, prefix, isz, rel, size, memoryview(out)
        )
        call_buffer_callback(read_to_buffer, out)

    @_bind_strided_to(read_to_buffer)
    @catch
    def _read_strided_to_buffer(self, path, base, width, counts, strides, buffer):
        end, total = _tile_bounds(base, width, counts, strides)
        slot, rel = _resolve_span(self.index, path, base, end)
        self._ensure_loaded()
        mv = memoryview(buffer).cast("B")
        if len(mv) != total:
            raise invalid(
                "buffer_len", f"tile buffer has {len(mv)} bytes, expected {total}"
            )
        if total == 0:
            return
        if _is_contiguous_tile(width, counts, strides):
            self._read_slot_into(slot, rel, total, mv)
            return
        for idx, offset in enumerate(_strided_offsets(rel, counts, strides)):
            start = idx * width
            self._read_slot_into(slot, offset, width, mv[start : start + width])


def _vote(coord, ok: bool) -> bool:
    return ok if coord is None else coord.vote(ok)


class DcpSaveSession(StorageSaveSession):
    def __init__(
        self, rank, root, table, layout, index, io=None, coord=None, mode="thread"
    ):
        self.rank = rank
        self.root = root
        self.table = table
        self.layout = layout
        self.index = index
        self.coord = coord
        self.mode = mode
        self.state = "open"
        self.stage = _stage_for(root)
        if mode == "process":
            os.makedirs(self.stage.stage_dir(), exist_ok=True)

    @catch
    def init_data_accessor(self):
        if self.state != "open":
            raise invalid("session", f"init_data_accessor on {self.state} session")
        return _DcpAccessor(self.mode, self.index, self.stage)

    @catch
    def get_file_offset(self, pos):
        if self.state != "open":
            raise invalid("session", f"get_file_offset on {self.state} session")
        # Save-unpublished: staged slots live in the staging payload region with
        # no header, laid out contiguously in slot order. Map the slot's
        # contiguous_payload_offset directly; unknown pos is NotFound.
        hit = self.index.slots.get(pos)
        if hit is None:
            raise not_found(
                "tensor_entries",
                f"{pos.tensor_id}:{pos.rank}",
                f"{pos.tensor_id}:{pos.rank} has no physical file",
            )
        _path, slot = hit
        return Ok(slot.contiguous_payload_offset)

    @catch
    def commit(self):
        if self.state != "open":
            raise invalid("session", f"commit on {self.state} session")
        if not _vote(self.coord, True):
            self.state = "aborted"
            raise io_error("commit", "another rank aborted before DCP assembly")
        err = self._publish_if_coordinator()
        if not _vote(self.coord, err is None):
            self.state = "unknown"
            reason = err or "coordinator error"
            raise io_error("commit", f"DCP publish failed: {reason}")
        self.state = "committed"
        return Ok(None)

    def _publish_if_coordinator(self):
        if self.rank != 0:
            return None
        try:
            self._publish_real()
        except BaseException as exc:  # noqa: BLE001
            return exc
        return None

    def _publish_real(self) -> None:
        # No copied data: publish a valid real DCP checkpoint.
        if not self._any_slot_present():
            self._publish_empty()
            return
        on_disk = self.mode == "process"
        _real_dcp_save(self.table, self.stage, self.root, on_disk)
        self._clear_stage()

    def _clear_stage(self) -> None:
        # Reuse protection: drop staged bytes once published so a later save to
        # the same root cannot assemble stale slots from a previous cycle.
        if self.mode == "thread":
            self.stage.slots.clear()
        else:
            shutil.rmtree(self.stage.stage_dir(), ignore_errors=True)

    def _any_slot_present(self) -> bool:
        if self.mode == "thread":
            return bool(self.stage.slots)
        directory = self.stage.stage_dir()
        return os.path.isdir(directory) and bool(os.listdir(directory))

    def _publish_empty(self) -> None:
        from torch.distributed.checkpoint import save as dcp_save

        dcp_save({}, checkpoint_id=self.root, no_dist=True)

    @catch
    def abort(self):
        if self.state != "open":
            raise invalid("session", f"abort on {self.state} session")
        _vote(self.coord, False)
        self.state = "aborted"
        return Ok(None)


class DcpLoadSession(StorageLoadSession):
    def __init__(self, rank, root, table, layout, index, io=None):
        self.rank = rank
        self.root = root
        self.table = table
        self.layout = layout
        self.index = index
        self.state = "open"
        metadata = os.path.join(root, ".metadata")
        if not os.path.exists(metadata):
            msg = "distcp checkpoint is incomplete: .metadata missing"
            raise io_error("open", msg, root)
        self.stage = _stage_for(root)
        self.full = None
        self._accessors: weakref.WeakSet[_DcpAccessor] = weakref.WeakSet()
        # Real raw byte offset of each tensor's payload inside the torch-written
        # ``.distcp`` archive, resolved by parsing the sub-archive zip structure.
        self._offsets = None

    @property
    def offsets(self):
        if self._offsets is None:
            self._offsets = _raw_payload_bases(self.root)
        return self._offsets

    def _raise_missing_slot(self, pos):
        known_ids = {nd.global_tensor_id for nd in self.table.named_d_tensors}
        if pos.tensor_id not in known_ids:
            msg = f"{pos.tensor_id}:{pos.rank} has no physical file"
            raise not_found("tensor_entries", f"{pos.tensor_id}:{pos.rank}", msg)
        msg = (
            f"{pos.tensor_id}:{pos.rank}: tensor exists in layout but this slot has no "
            "indexed payload (empty tensor or non-participating rank); no single base offset"
        )
        raise invalid("file_offset", msg)

    def cache_identity(self):
        import pickle

        from .iobackend import _file_identity

        with open(os.path.join(self.root, ".metadata"), "rb") as handle:
            metadata = pickle.load(handle)
        names = {sd.relative_path for sd in metadata.storage_data.values()}
        names.add(".metadata")
        paths = [os.path.join(self.root, p) for p in names]
        return tuple(_file_identity(p) for p in sorted(paths))

    def _load_full(self):
        if self.state != "open":
            raise invalid("session", f"read on {self.state} session")
        if self.full is None:
            self.full = self._load_checked()
        return self.full

    def _load_checked(self):
        try:
            return _real_dcp_load(self.table, self.root)
        except BaseException as exc:
            raise io_error("read", f"real DCP load failed: {exc}", self.root) from None

    @catch
    def init_data_accessor(self):
        if self.state != "open":
            raise invalid("session", f"init_data_accessor on {self.state} session")
        accessor = _DcpAccessor(
            "load",
            self.index,
            self.stage,
            load_full=self._load_full,
            identity=self.cache_identity,
        )
        self._accessors.add(accessor)
        return accessor

    @catch
    def get_file_offset(self, pos):
        if self.state != "open":
            raise invalid("session", f"get_file_offset on {self.state} session")
        hit = self.index.slots.get(pos)
        if hit is None:
            self._raise_missing_slot(pos)
        _path, slot = hit
        chunks = self.offsets.get(pos.tensor_id)
        if not chunks:
            # pos exists in the layout index; a missing payload means the
            # checkpoint is inconsistent with the layout (not an unknown pos).
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: layout declares this slot but the DCP archive "
                f"has no storage chunks for fqn {pos.tensor_id!r}",
            )
        # Select the chunk whose archive file matches the slot's authoritative path
        # (file_path_of(layout, pos)), compared as fully normalized paths against the
        # checkpoint root — never basename-only, never inferred from pos.rank.
        want = os.path.normpath(os.path.join(self.root, _path))
        matches = [
            (rel, base, nbytes, origin, ch_off, ch_shape)
            for rel, base, nbytes, origin, ch_off, ch_shape in chunks
            if os.path.normpath(os.path.join(self.root, rel)) == want
        ]
        if matches:
            chosen = matches[0]
        elif len(chunks) == 1:
            chosen = chunks[0]
        else:
            chosen = None
        if chosen is None:
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: no DCP chunk file matches slot path {want!r} "
                f"among {[os.path.normpath(os.path.join(self.root, c[0])) for c in chunks]}",
            )
        rel, base, nbytes, _chunk_origin_elems, ch_off, ch_shape = chosen
        nd = next(
            n for n in self.table.named_d_tensors if n.global_tensor_id == pos.tensor_id
        )
        gshape = tensor_shape(global_tensor_meta_of(nd))
        # Map the slot's OWNED global intervals to this chunk's packed order. Only
        # a single contiguous packed run is representable by one pread base; a
        # strided/non-contiguous slot (e.g. an inner-axis column shard inside a
        # full-tensor no_dist chunk) must raise InvalidArg here, never return Ok
        # with a window that sweeps into the peer rank's bytes.
        run = _intervals_chunk_local_run(slot.intervals, gshape, ch_off, ch_shape)
        if run is None:
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: owned {slot.ownership.numel} elements do not form a single "
                f"contiguous packed run in chunk offset {tuple(int(x) for x in ch_off)} shape "
                f"{tuple(int(x) for x in ch_shape)}; a single base offset cannot represent a "
                "strided/non-contiguous slot",
            )
        local_start, local_elems = run
        local = local_start * slot.itemsize
        if local < 0 or local_elems * slot.itemsize > nbytes:
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: slot bytes [{local},{local + local_elems * slot.itemsize}) "
                f"not contained in chunk {rel} (size {nbytes}); a single base offset cannot represent "
                "a slot spilling past the chunk",
            )
        return Ok(base + local)

    @catch
    def finish(self):
        if self.state != "open":
            raise invalid("session", f"finish on {self.state} session")
        self.state = "finished"
        close_direct_sources(self.full)
        self.full = None
        for accessor in list(self._accessors):
            accessor.release()
        return Ok(None)
