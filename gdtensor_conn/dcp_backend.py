"""Real torch DCP backend for ``gdtensor`` storage sessions.

Save path (zero-staging parallel streaming):
  Each rank streams its owned tensor bytes directly into deterministic,
  self-contained uncompressed torch-zip sub-archives inside the final
  ``.distcp.tmp`` file(s) via ``FileIO.pwrite`` — zero staging directory,
  zero rank-0 full-tensor assembly, O(batch) memory, C-speed incremental
  CRC-32, full ZIP64 support, exact coverage verification, and LAWA
  three-barrier atomic publication of ``.distcp`` shards and ``.metadata``.

Load path (fail-closed direct byte-range reader):
  ``DcpLoadSession`` validates the on-disk DCP checkpoint against a strict
  structural whitelist (``_dcp_direct``) and streams tensor slices directly
  via unbuffered ``FileIO.readinto`` with zero full-model buffering, falling
  back transparently to ``torch.distributed.checkpoint.load`` for any
  non-whitelisted checkpoint.
"""

from __future__ import annotations

import os
import weakref
from bisect import bisect_right
from math import prod
from typing import BinaryIO, Dict, List, Optional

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
    row_major_strides as _row_major_strides,
    try_build_direct_sources,
)
from ._dcp_writer import (
    DcpWritePlan,
    FileWritePlan,
    SlotTracker,
    SlotWriteBinding,
    build_dcp_write_plan,
    stream_file_crc32,
    write_dcp_metadata,
    write_empty_dcp_metadata,
)
from ._geometry import tensor_shape
from ._layout import PayloadIndex, SlotPayload
from ._result import catch, invalid, io_error, not_found
from .iobackend import FileIO, _strided_offsets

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
        raise invalid("dtype", f"unsupported dtype for DCP: {meta.dtype!r}")


def _intervals_cover_exact(covered: List[tuple[int, int]], numel: int) -> bool:
    if numel == 0:
        return True
    if not covered:
        return False
    ordered = sorted(covered)
    reach = 0
    for lo, hi in ordered:
        if lo < 0 or hi > numel or lo > reach:
            return False
        if hi > reach:
            reach = hi
    return reach == numel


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


def _empty_torch_tensor(meta):
    import torch

    return torch.empty(tensor_shape(meta), dtype=_torch_dtype(meta))


def _torch_dcp_load(table: DTensorTable, root: str) -> Dict[str, object]:
    from torch.distributed.checkpoint import load as dcp_load

    state: Dict[str, object] = {
        nd.global_tensor_id: _empty_torch_tensor(global_tensor_meta_of(nd))
        for nd in table.named_d_tensors
    }
    if state:
        dcp_load(state, checkpoint_id=root, no_dist=True)
    return state


def _real_dcp_load(table: DTensorTable, root: str) -> Dict[str, object]:
    direct = try_build_direct_sources(table, root)
    if direct is not None:
        return direct
    return _torch_dcp_load(table, root)


def _chunk_flat_offset(offsets: tuple[int, ...], shape: tuple[int, ...]) -> int:
    """Linear element index of chunk ``offsets`` in C-order tensor ``shape``."""
    stride = 1
    flat = 0
    for off, dim in zip(reversed(offsets), reversed(shape)):
        flat += off * stride
        stride *= dim
    return flat


def _outer_chunk_runs(
    pairs: List[tuple[int, int]],
    gshape: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    g_stride0: int,
) -> List[tuple[int, int]] | None:
    """Map global linear intervals into a chunk that splits only along axis 0."""
    c_lo = ch_off[0] * g_stride0
    c_hi = (ch_off[0] + ch_shape[0]) * g_stride0
    runs: List[tuple[int, int]] = []
    for a, b in pairs:
        if a < c_lo or b > c_hi:
            return None
        runs.append((a - c_lo, b - c_lo))
    return runs


def _coords_of(pos: int, g_strides: tuple[int, ...]) -> List[int]:
    rem = pos
    coords: List[int] = []
    for stride in g_strides:
        c = rem // stride
        rem -= c * stride
        coords.append(c)
    return coords


def _inner_interval_runs(
    a: int,
    b: int,
    ch_off: tuple[int, ...],
    ch_end: tuple[int, ...],
    g_strides: tuple[int, ...],
    c_strides: tuple[int, ...],
    inner: int,
) -> List[tuple[int, int]] | None:
    ndim = len(ch_off)
    row_stride = g_strides[inner]
    runs: List[tuple[int, int]] = []
    pos = a
    while pos < b:
        coords = _coords_of(pos, g_strides)
        if not all(ch_off[d] <= coords[d] < ch_end[d] for d in range(ndim)):
            return None
        row_left = (ch_end[inner] - coords[inner]) * row_stride - (pos % row_stride)
        take = min(b - pos, row_left)
        if take <= 0:
            return None
        local_start = sum((coords[d] - ch_off[d]) * c_strides[d] for d in range(ndim))
        runs.append((local_start, local_start + take))
        pos += take
    return runs


def _inner_chunk_runs(
    pairs: List[tuple[int, int]],
    gshape: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
    g_strides: tuple[int, ...],
    c_strides: tuple[int, ...],
    inner: int,
) -> List[tuple[int, int]] | None:
    """Map global linear intervals into a chunk split on an inner axis."""
    ch_end = tuple(o + s for o, s in zip(ch_off, ch_shape))
    runs: List[tuple[int, int]] = []
    for a, b in pairs:
        part = _inner_interval_runs(a, b, ch_off, ch_end, g_strides, c_strides, inner)
        if part is None:
            return None
        runs.extend(part)
    return runs


def _intervals_chunk_local_run(
    intervals: np.ndarray,
    gshape: tuple[int, ...],
    ch_off: tuple[int, ...],
    ch_shape: tuple[int, ...],
) -> tuple[int, int] | None:
    """Return ``(local_start_elems, num_elems)`` iff ``intervals`` forms ONE
    contiguous run inside this chunk's packed row-major region."""
    gshape = tuple(gshape)
    ch_off = tuple(ch_off)
    ch_shape = tuple(ch_shape)
    if len(ch_off) != len(gshape) or len(ch_shape) != len(gshape):
        return None
    if any(s <= 0 for s in ch_shape):
        return None
    pairs = [(int(a), int(b)) for a, b in np.asarray(intervals, dtype=np.int64)]
    if not pairs or any(a >= b for a, b in pairs):
        return None
    if len(gshape) == 0:
        return (0, 1) if pairs == [(0, 1)] else None

    g_strides = _row_major_strides(gshape)
    c_strides = _row_major_strides(ch_shape)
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
            ch_meta = next(
                c for c in ts.chunks if tuple(int(x) for x in c.offsets) == offs
            )
            ch_shape = tuple(int(x) for x in ch_meta.sizes)
            out.setdefault(fqn, []).append(
                (*chunk, _chunk_flat_offset(offs, shape), offs, ch_shape)
            )


def _raw_payload_bases(root: str) -> Dict[str, List[tuple]]:
    """Resolve the real byte offset of each tensor's raw payload inside the
    torch-written ``.distcp`` archive by parsing the zip local header."""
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
    """Routes gdtensor copy ranges directly to ``.distcp.tmp`` sub-archives
    (save) or to direct DCP chunk readers / fallback tensors (load)."""

    def __init__(
        self,
        mode: str,
        index: PayloadIndex,
        save_session: Optional[DcpSaveSession] = None,
        full: Dict[str, object] | None = None,
        load_full=None,
        identity=None,
    ):
        self.mode = mode
        self.save_session = save_session
        self.load_full = load_full
        self.identity = identity
        self.index = index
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

    def _byte_intervals(self, slot: SlotPayload) -> tuple[np.ndarray, np.ndarray]:
        cached = self._slot_bytes.get(slot.pos)
        if cached is not None:
            return cached
        intervals = slot.intervals
        lengths = (intervals[:, 1] - intervals[:, 0]) * slot.itemsize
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

    def _read_direct_into(
        self,
        src: _DirectTensorSource,
        slot: SlotPayload,
        rel: int,
        size: int,
        dst: memoryview,
    ) -> None:
        if src.read_exact_box(slot.box, rel, size, dst):
            return
        intervals, prefix = self._byte_intervals(slot)
        src.read_slot_bytes(intervals, prefix, rel, size, dst)

    def _read_slot_into(
        self, slot: SlotPayload, rel: int, size: int, dst: memoryview
    ) -> None:
        src = self.full[slot.pos.tensor_id]
        if isinstance(src, _DirectTensorSource):
            self._read_direct_into(src, slot, rel, size, dst)
            return
        intervals, prefix = self._byte_intervals(slot)
        flat_u8 = self._tensor_bytes(slot.pos.tensor_id)
        _copy_tensor_slot_into(
            flat_u8, intervals, prefix, slot.itemsize, rel, size, dst
        )

    def _write_slot_bytes(
        self, slot: SlotPayload, rel: int, data: bytes | bytearray | memoryview
    ) -> None:
        session = self.save_session
        if session is None:
            raise invalid("session", "write called on read-only DCP accessor")
        session.write_slot_slice(slot, rel, data, self._byte_intervals)

    @catch
    def write_from_buffer(self, global_range, write_from_buffer) -> None:
        from .access import call_buffer_callback

        slot, rel = _resolve_slot(self.index, global_range)
        size = int(global_range.size)
        buf = bytearray(size)
        call_buffer_callback(write_from_buffer, buf)
        self._write_slot_bytes(slot, rel, memoryview(buf))

    @_bind_strided_to(write_from_buffer)
    @catch
    def _write_strided_from_buffer(self, path, base, width, counts, strides, buffer):
        end, total = _tile_bounds(base, width, counts, strides)
        slot, rel = _resolve_span(self.index, path, base, end)
        mv = memoryview(buffer).cast("B")
        if len(mv) != total:
            raise invalid(
                "buffer_len", f"tile buffer has {len(mv)} bytes, expected {total}"
            )
        if total == 0:
            return
        if _is_contiguous_tile(width, counts, strides):
            self._write_slot_bytes(slot, rel, mv)
            return
        for idx, offset in enumerate(_strided_offsets(rel, counts, strides)):
            start = idx * width
            self._write_slot_bytes(slot, offset, mv[start : start + width])

    @catch
    def read_to_buffer(self, global_range, read_to_buffer) -> None:
        from .access import call_buffer_callback

        slot, rel = _resolve_slot(self.index, global_range)
        self._ensure_loaded()
        size = int(global_range.size)
        if size == 0:
            call_buffer_callback(read_to_buffer, np.empty(0, dtype=np.uint8))
            return
        src = self.full[slot.pos.tensor_id]
        if isinstance(src, _DirectTensorSource):
            out = np.empty(size, dtype=np.uint8)
            self._read_direct_into(src, slot, rel, size, memoryview(out))
            call_buffer_callback(read_to_buffer, out)
            return
        intervals, prefix = self._byte_intervals(slot)
        flat_u8 = self._tensor_bytes(slot.pos.tensor_id)
        isz = slot.itemsize
        i0 = int(np.searchsorted(prefix, rel, side="right")) - 1
        g0 = int(intervals[i0, 0]) * isz + (rel - int(prefix[i0]))
        if int(prefix[i0 + 1]) - rel >= size:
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
    """Zero-staging parallel DCP save session.

    Streams slot payloads straight into deterministic ``.distcp.tmp`` torch-zip
    sub-archives via ``FileIO.pwrite``, verifies exact byte coverage, seals
    sub-archive headers per writer before the commit barrier, publishes each
    shard atomically on its file leader, and writes ``.metadata`` last.
    """

    tmp_suffix = ".tmp"

    def __init__(
        self, rank, root, table, layout, index, io=None, coord=None, mode="thread"
    ):
        self.rank = rank
        self.root = str(root)
        self.table = table
        self.layout = layout
        self.index = index
        self.io: FileIO = io if io is not None else FileIO()
        self.coord = coord
        self.mode = mode
        self.state = "open"
        self.plan: DcpWritePlan = build_dcp_write_plan(table, index)
        self._staged_files: set[str] = set()
        self._written: Dict[TensorComponentPos, SlotTracker] = {}

    def _tmp_path(self, rel_path: str) -> str:
        return os.path.join(self.root, rel_path + self.tmp_suffix)

    def _final_path(self, rel_path: str) -> str:
        return os.path.join(self.root, rel_path)

    def _leader_files(self) -> List[FileWritePlan]:
        return [fp for fp in self.plan.files.values() if fp.leader_rank == self.rank]

    def _ensure_file_staged(self, rel_path: str) -> str:
        tmp = self._tmp_path(rel_path)
        if rel_path not in self._staged_files:
            fp = self.plan.files[rel_path]
            self.io.create_staging(tmp, fp.stage_size)
            self._staged_files.add(rel_path)
        return tmp

    def _write_payload_bytes(
        self,
        tmp: str,
        binding: SlotWriteBinding,
        slot: SlotPayload,
        rel: int,
        mv: memoryview,
        byte_intervals_fn,
    ) -> None:
        if not binding.coalesced:
            self.io.pwrite(self.rank, tmp, binding.archive.payload_offset + rel, mv)
            return
        self._pwrite_coalesced(tmp, binding, slot, rel, mv, byte_intervals_fn)

    def write_slot_slice(
        self,
        slot: SlotPayload,
        rel: int,
        data: bytes | bytearray | memoryview,
        byte_intervals_fn,
    ) -> None:
        if self.state != "open":
            raise invalid("session", f"write on {self.state} session")
        binding = self.plan.bindings.get(slot.pos)
        if binding is None:
            raise not_found(
                "tensor_entries",
                f"{slot.pos.tensor_id}:{slot.pos.rank}",
                f"{slot.pos.tensor_id}:{slot.pos.rank} has no physical file",
            )
        mv = memoryview(data).cast("B")
        size = len(mv)
        if rel < 0 or rel + size > slot.nbytes:
            raise invalid(
                "global_range",
                f"write [{rel}, {rel + size}) exceeds slot size {slot.nbytes}",
            )
        tmp = self._ensure_file_staged(binding.rel_path)
        if size > 0:
            self._write_payload_bytes(tmp, binding, slot, rel, mv, byte_intervals_fn)
        tracker = self._written.get(slot.pos)
        if tracker is None:
            tracker = SlotTracker()
            self._written[slot.pos] = tracker
        tracker.record(rel, mv)

    def _pwrite_coalesced(
        self,
        tmp: str,
        binding: SlotWriteBinding,
        slot: SlotPayload,
        rel: int,
        mv: memoryview,
        byte_intervals_fn,
    ) -> None:
        intervals, prefix = byte_intervals_fn(slot)
        isz = slot.itemsize
        base = binding.archive.payload_offset
        size = len(mv)
        i = int(np.searchsorted(prefix, rel, side="right")) - 1
        g0 = int(intervals[i, 0]) * isz + (rel - int(prefix[i]))
        take = min(int(prefix[i + 1]) - rel, size)
        self.io.pwrite(self.rank, tmp, base + g0, mv[:take])
        cursor = take
        i += 1
        while cursor < size:
            lo_b = int(intervals[i, 0]) * isz
            seg = min(int(intervals[i, 1]) * isz - lo_b, size - cursor)
            self.io.pwrite(self.rank, tmp, base + lo_b, mv[cursor : cursor + seg])
            cursor += seg
            i += 1

    def _close_quietly(self) -> None:
        try:
            self.io.close_rank(self.rank, self.root)
        except BaseException:  # noqa: BLE001
            pass

    def _seal_one_slot(self, pos: TensorComponentPos, tracker: SlotTracker) -> None:
        binding = self.plan.bindings[pos]
        slot = binding.slot
        complete = tracker.is_complete(slot.nbytes)
        if not complete and self.coord is None:
            raise io_error(
                "commit",
                f"slot {pos.tensor_id}:{pos.rank} written incompletely "
                f"(expected {slot.nbytes} bytes)",
                self._tmp_path(binding.rel_path),
            )
        tmp = self._tmp_path(binding.rel_path)
        arch = binding.archive
        fp = self.plan.files[binding.rel_path]
        if binding.coalesced or not complete:
            self.io.pwrite(self.rank, tmp, fp.total_size + binding.done_idx, b"\x02")
            return
        crc = self._slot_crc(tmp, arch, tracker)
        self.io.pwrite(self.rank, tmp, arch.sub_start, arch.spec.prefix_bytes(crc))
        self.io.pwrite(self.rank, tmp, arch.payload_end, arch.spec.suffix_bytes(crc))
        self.io.pwrite(self.rank, tmp, fp.total_size + binding.done_idx, b"\x01")

    def _slot_crc(self, tmp: str, arch, tracker: SlotTracker) -> int:
        if tracker.sequential:
            return tracker.crc & 0xFFFFFFFF
        self.io.close_rank(self.rank, tmp)
        return stream_file_crc32(tmp, arch.payload_offset, arch.spec.nbytes)

    def _seal_all_written(self) -> None:
        for pos, tracker in self._written.items():
            self._seal_one_slot(pos, tracker)
        self.io.close_rank(self.rank, self.root)

    def _seal_written_slots(self) -> Optional[BaseException]:
        """Verify coverage of written slots, seal complete single-writer
        sub-archives immediately using streaming CRC-32, and mark done bytes."""
        try:
            self._seal_all_written()
            return None
        except BaseException as exc:  # noqa: BLE001
            self._close_quietly()
            return exc

    def _seal_one_shared_archive(
        self, tmp: str, fp: FileWritePlan, done: bytes, arch_idx: int, arch
    ) -> None:
        idxs = fp.archive_done_indices.get(arch_idx, ())
        if not arch.coalesced and not any(done[i] == 2 for i in idxs):
            return
        crc = stream_file_crc32(tmp, arch.payload_offset, arch.spec.nbytes)
        self.io.pwrite(self.rank, tmp, arch.sub_start, arch.spec.prefix_bytes(crc))
        self.io.pwrite(self.rank, tmp, arch.payload_end, arch.spec.suffix_bytes(crc))

    def _seal_shared_archives(self, tmp: str, fp: FileWritePlan, done: bytes) -> None:
        for arch_idx, arch in enumerate(fp.archives):
            self._seal_one_shared_archive(tmp, fp, done, arch_idx, arch)

    def _publish_one_leader_file(self, fp: FileWritePlan) -> None:
        tmp = self._tmp_path(fp.rel_path)
        if not os.path.exists(tmp):
            raise io_error(
                "commit",
                f"missing staged DCP file {fp.rel_path} (unwritten slot(s))",
                tmp,
            )
        done = self.io.pread(self.rank, tmp, fp.total_size, fp.done_count)
        self.io.close_rank(self.rank, tmp)
        if len(done) != fp.done_count or any(b not in (1, 2) for b in done):
            missing = sum(1 for b in done if b not in (1, 2)) + max(
                0, fp.done_count - len(done)
            )
            raise io_error(
                "commit",
                f"{fp.rel_path}: {missing} of {fp.done_count} slot(s) missing or incomplete",
                tmp,
            )
        self._seal_shared_archives(tmp, fp, done)
        self.io.close_rank(self.rank, tmp)
        os.truncate(tmp, fp.total_size)
        self.io.sync(tmp)
        self.io.publish(tmp, self._final_path(fp.rel_path))

    def _publish_leader_files(self) -> None:
        for fp in self._leader_files():
            self._publish_one_leader_file(fp)

    def _discard(self) -> None:
        for fp in self._leader_files():
            self.io.discard(self._tmp_path(fp.rel_path))
        self._written.clear()
        self._staged_files.clear()

    @catch
    def init_data_accessor(self):
        if self.state != "open":
            raise invalid("session", f"init_data_accessor on {self.state} session")
        return _DcpAccessor("save", self.index, save_session=self)

    @catch
    def get_file_offset(self, pos):
        if self.state != "open":
            raise invalid("session", f"get_file_offset on {self.state} session")
        binding = self.plan.bindings.get(pos)
        if binding is None:
            raise not_found(
                "tensor_entries",
                f"{pos.tensor_id}:{pos.rank}",
                f"{pos.tensor_id}:{pos.rank} has no physical file",
            )
        if not binding.coalesced:
            return Ok(binding.archive.payload_offset)
        lo_elem = int(binding.slot.intervals[0, 0])
        return Ok(binding.archive.payload_offset + lo_elem * binding.slot.itemsize)

    def _write_empty_meta_files(self) -> None:
        os.makedirs(self.root, exist_ok=True)
        if not self.plan.files and self.plan.empty_tensors:
            write_dcp_metadata(self.root, self.table, self.plan, self.io, self.rank)
            return
        write_empty_dcp_metadata(self.root, self.io, self.rank)

    def _publish_empty_meta(self) -> Optional[BaseException]:
        if self.rank != self.plan.meta_leader_rank:
            return None
        try:
            self._write_empty_meta_files()
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    def _publish_full_meta(self, published: bool) -> Optional[BaseException]:
        if not published or self.rank != self.plan.meta_leader_rank:
            return None
        try:
            os.makedirs(self.root, exist_ok=True)
            write_dcp_metadata(self.root, self.table, self.plan, self.io, self.rank)
            return None
        except BaseException as exc:  # noqa: BLE001
            return exc

    def _commit_empty(self):
        err = self._publish_empty_meta()
        if not _vote(self.coord, err is None):
            self.state = "unknown"
            raise io_error(
                "commit", f"DCP empty publish failed: {err or 'coordinator error'}"
            )
        self.state = "committed"
        return Ok(None)

    def _fail_commit(self, published: bool, err: Optional[BaseException]) -> None:
        self.state = "unknown"
        if not published:
            self._discard()
        raise io_error(
            "commit",
            f"DCP publish failed: {err or 'another rank failed to publish'}",
        )

    @catch
    def commit(self):
        if self.state != "open":
            raise invalid("session", f"commit on {self.state} session")
        local_err = self._seal_written_slots()
        if not _vote(self.coord, local_err is None):
            self.state = "aborted"
            self._discard()
            raise io_error(
                "commit",
                f"DCP write aborted before publish: {local_err or 'another rank aborted'}",
            )
        all_empty = _vote(self.coord, not self._written)
        self.state = "committing"
        if all_empty:
            return self._commit_empty()

        err: Optional[BaseException] = None
        try:
            self._publish_leader_files()
        except BaseException as exc:  # noqa: BLE001
            err = exc
        published = _vote(self.coord, err is None)
        meta_err = self._publish_full_meta(published)
        err = err if err is not None else meta_err
        if not _vote(self.coord, published and err is None):
            self._fail_commit(published, err)
        self._written.clear()
        self._staged_files.clear()
        self.state = "committed"
        return Ok(None)

    @catch
    def abort(self):
        if self.state in ("committed", "aborted"):
            raise invalid("session", f"abort on {self.state} session")
        try:
            self.io.close_rank(self.rank, self.root)
        except BaseException:  # noqa: BLE001
            pass
        if self.state == "unknown":
            self.state = "aborted"
            return Ok(None)
        _vote(self.coord, False)
        self.state = "aborted"
        self._discard()
        return Ok(None)


def _chunk_covers_slot(chunk_entry: tuple, slot: SlotPayload) -> bool:
    lo, hi = slot.box[1], slot.box[2]
    ch_off, ch_shape = chunk_entry[4], chunk_entry[5]
    return len(ch_off) == len(lo) and all(
        co <= left and right <= co + cs
        for co, cs, left, right in zip(ch_off, ch_shape, lo, hi)
    )


class DcpLoadSession(StorageLoadSession):
    def __init__(self, rank, root, table, layout, index, io=None):
        self.rank = rank
        self.root = str(root)
        self.table = table
        self.layout = layout
        self.index = index
        self.state = "open"
        metadata = os.path.join(self.root, ".metadata")
        if not os.path.exists(metadata):
            msg = "distcp checkpoint is incomplete: .metadata missing"
            raise io_error("open", msg, self.root)
        self.full = None
        self._accessors: weakref.WeakSet[_DcpAccessor] = weakref.WeakSet()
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
            raise invalid(
                "file_offset",
                f"{pos.tensor_id}:{pos.rank}: layout declares this slot but the DCP archive "
                f"has no storage chunks for fqn {pos.tensor_id!r}",
            )
        want = os.path.normpath(os.path.join(self.root, _path))
        matches = [
            entry
            for entry in chunks
            if os.path.normpath(os.path.join(self.root, entry[0])) == want
        ]
        if len(matches) == 1:
            chosen = matches[0]
        elif len(matches) > 1:
            covering = [entry for entry in matches if _chunk_covers_slot(entry, slot)]
            chosen = covering[0] if len(covering) == 1 else None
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
