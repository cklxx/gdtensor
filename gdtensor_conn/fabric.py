"""In-memory rank simulation for the simulation CLI."""

from math import prod
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from gdtensor.builder import DTensorTable, global_tensor_meta_of
from ._geometry import (
    iv_total,
    naive_of,
    named_of,
    owned_box,
    owned_intervals,
    participants_of,
    tensor_shape,
)
from ._result import catch, invalid
from .access import call_buffer_callback


def _row_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return tuple(out)


def _collapse_box(
    gshape: Tuple[int, ...], lo: List[int], hi: List[int]
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    cg = [gshape[0]]
    clo = [lo[0]]
    chi = [hi[0]]
    for d in range(1, len(gshape)):
        dim = gshape[d]
        if lo[d] == 0 and hi[d] == dim:
            cg[-1] *= dim
            clo[-1] *= dim
            chi[-1] *= dim
        else:
            cg.append(dim)
            clo.append(lo[d])
            chi.append(hi[d])
    return tuple(cg), tuple(clo), tuple(chi)


def _coords_of(flat: int, strides: Tuple[int, ...]) -> List[int]:
    rem = flat
    out: List[int] = []
    for s in strides:
        c = rem // s
        rem -= c * s
        out.append(c)
    return out


def _map_step_axis(
    step: int,
    cnt: int,
    g_strides: Tuple[int, ...],
    max_c: List[int],
    chi: Tuple[int, ...],
) -> Optional[Tuple[int, int]]:
    if step <= 0:
        return None
    for a, gs in enumerate(g_strides):
        if gs > step:
            continue
        if step % gs != 0:
            return None
        delta = step // gs
        return None if max_c[a] + (cnt - 1) * delta >= chi[a] else (a, delta)
    return None


def _tile_view(
    buf: np.ndarray,
    box_info: Tuple[
        Tuple[int, ...],
        Tuple[int, ...],
        Tuple[int, ...],
        Tuple[int, ...],
        Tuple[int, ...],
        int,
    ],
    base: int,
    width: int,
    counts: Tuple[int, ...],
    strides: Tuple[int, ...],
) -> Optional[np.ndarray]:
    cg, clo, chi, g_strides, b_strides, isz = box_info
    if base < 0 or width <= 0 or base % isz or width % isz:
        return None
    if any(c < 0 or s % isz for c, s in zip(counts, strides)):
        return None
    e0 = base // isz
    w_elems = width // isz
    if e0 + w_elems > prod(cg):
        return None
    c0 = _coords_of(e0, g_strides)
    c_end = _coords_of(e0 + w_elems - 1, g_strides)
    if c0[:-1] != c_end[:-1]:
        return None
    if any(not (clo[d] <= c0[d] <= c_end[d] < chi[d]) for d in range(len(cg))):
        return None
    max_c = list(c_end)
    local_strides: List[int] = []
    for cnt, s_bytes in zip(counts, strides):
        if cnt <= 1:
            local_strides.append(0)
            continue
        hit = _map_step_axis(s_bytes // isz, cnt, g_strides, max_c, chi)
        if hit is None:
            return None
        axis, delta = hit
        max_c[axis] += (cnt - 1) * delta
        local_strides.append(delta * b_strides[axis] * isz)
    local_base = sum((c0[d] - clo[d]) * b_strides[d] for d in range(len(cg))) * isz
    last_end = (
        local_base
        + sum((cnt - 1) * ls for cnt, ls in zip(counts, local_strides) if cnt > 1)
        + width
    )
    if local_base < 0 or last_end > len(buf):
        return None
    return np.lib.stride_tricks.as_strided(
        buf[local_base:],
        shape=(*counts, width),
        strides=(*local_strides, 1),
    )


class ComputeFabric:
    """Simulated device memory of every rank in one job.

    ``buffers[rank][tensor_id]`` is the local shard: owned elements in
    ascending global order (= row-major order of the owned box). Reads of
    ranges a rank does not own go through the fabric; this stands for
    collective communication (reading another rank's shard).
    """

    def __init__(self, table: DTensorTable) -> None:
        self.table = table
        self.buffers: Dict[int, Dict[str, np.ndarray]] = {}
        self._by_id = {nd.global_tensor_id: nd for nd in table.named_d_tensors}
        self._iv: Dict[tuple, np.ndarray] = {}
        self._prefix: Dict[tuple, np.ndarray] = {}
        self._box_info: Dict[
            tuple,
            Optional[
                Tuple[
                    Tuple[int, ...],
                    Tuple[int, ...],
                    Tuple[int, ...],
                    Tuple[int, ...],
                    Tuple[int, ...],
                    int,
                ]
            ],
        ] = {}
        self.comm_bytes = 0

    def named(self, tensor_id: str):
        hit = self._by_id.get(tensor_id)
        if hit is not None:
            return hit
        return named_of(self.table, tensor_id)

    def box_info(self, rank: int, tensor_id: str):
        key = (rank, tensor_id)
        if key in self._box_info:
            return self._box_info[key]
        nd = self.named(tensor_id)
        box = owned_box(nd, "compute", rank)
        gshape = tensor_shape(naive_of(nd).global_tensor_meta)
        isz = global_tensor_meta_of(nd).itemsize
        if box is None or not gshape or any(h <= l for l, h in zip(*box)):
            self._box_info[key] = None
            return None
        cg, clo, chi = _collapse_box(gshape, box[0], box[1])
        bshape = tuple(h - l for l, h in zip(clo, chi))
        info = (cg, clo, chi, _row_strides(cg), _row_strides(bshape), isz)
        self._box_info[key] = info
        return info

    def intervals(self, rank: int, tensor_id: str) -> np.ndarray:
        key = (rank, tensor_id)
        if key not in self._iv:
            self._iv[key] = owned_intervals(self.named(tensor_id), "compute", rank)
        return self._iv[key]

    def prefix(self, rank: int, tensor_id: str) -> np.ndarray:
        key = (rank, tensor_id)
        pref = self._prefix.get(key)
        if pref is not None:
            return pref
        iv = self.intervals(rank, tensor_id)
        pref = np.empty(len(iv) + 1, dtype=np.int64)
        pref[0] = 0
        if len(iv):
            np.cumsum(iv[:, 1] - iv[:, 0], out=pref[1:])
        self._prefix[key] = pref
        return pref

    def allocate(
        self, ranks: Optional[List[int]] = None, fill: Optional[Callable] = None
    ) -> "ComputeFabric":
        all_ranks = set()
        for nd in self.table.named_d_tensors:
            all_ranks.update(participants_of(nd, "compute"))
        for rank in sorted(all_ranks if ranks is None else ranks):
            self._allocate_rank(rank, fill)
        return self

    def _allocate_rank(self, rank, fill):
        self.buffers.setdefault(rank, {})
        for nd in self.table.named_d_tensors:
            self._allocate_tensor(rank, nd, fill)

    def _allocate_zero_tensor(self, rank, nd) -> None:
        box = owned_box(nd, "compute", rank)
        if box is None:
            return
        count = prod(h - l for l, h in zip(*box))
        if count == 0:
            return
        data = np.zeros(count * global_tensor_meta_of(nd).itemsize, dtype=np.uint8)
        self.buffers[rank][nd.global_tensor_id] = data

    def _allocate_tensor(self, rank, nd, fill):
        if fill is None:
            self._allocate_zero_tensor(rank, nd)
            return
        intervals = self.intervals(rank, nd.global_tensor_id)
        count = iv_total(intervals)
        if count == 0:
            return
        data = np.zeros(count * global_tensor_meta_of(nd).itemsize, dtype=np.uint8)
        data[:] = fill(nd, intervals)
        self.buffers[rank][nd.global_tensor_id] = data

    def locate(self, rank: int, rng):
        return _locate_range(self, rank, rng)


def _locate_range(fabric, rank, rng):
    nd = fabric.named(rng.global_tensor_id)
    isz = global_tensor_meta_of(nd).itemsize
    if rng.global_tensor_offset % isz or rng.size % isz:
        raise invalid("global_range", f"compute range {rng} is not element aligned")
    e0 = rng.global_tensor_offset // isz
    e1 = e0 + rng.size // isz
    for r in [rank] + [r for r in fabric.buffers if r != rank]:
        buf = fabric.buffers.get(r, {}).get(rng.global_tensor_id)
        if buf is None:
            continue
        iv = fabric.intervals(r, rng.global_tensor_id)
        k = int(np.searchsorted(iv[:, 0], e0, side="right")) - 1
        if k >= 0 and iv[k, 1] >= e1:
            pref = fabric.prefix(r, rng.global_tensor_id)
            local = (int(pref[k]) + (e0 - int(iv[k, 0]))) * isz
            return r, buf[local : local + rng.size]
    raise invalid("global_range", f"no rank owns compute range {rng}")


class ComputeDataAccessor(DTensorDataAccessor):
    """DTensorDataAccessor[RangeFromComputeView] bound to one rank."""

    def __init__(self, rank: int, fabric: ComputeFabric) -> None:
        self.rank = rank
        self.fabric = fabric

    def _local_tile(self, tensor_id, base, width, counts, strides, buffer):
        total = width * prod(counts)
        mv = memoryview(buffer).cast("B")
        if len(mv) != total:
            raise invalid(
                "buffer_len", f"tile buffer has {len(mv)} bytes, expected {total}"
            )
        if total == 0:
            return None, None
        buf = self.fabric.buffers.get(self.rank, {}).get(tensor_id)
        info = None if buf is None else self.fabric.box_info(self.rank, tensor_id)
        if buf is None or info is None:
            return NotImplemented, None
        view = _tile_view(buf, info, base, width, tuple(counts), tuple(strides))
        if view is None:
            return NotImplemented, None
        arr = np.frombuffer(mv, dtype=np.uint8).reshape((*counts, width))
        return view, arr

    @catch
    def read_to_buffer(self, global_range, read_to_buffer) -> None:
        owner, view = self.fabric.locate(self.rank, global_range)
        if owner != self.rank:
            self.fabric.comm_bytes += global_range.size
        call_buffer_callback(read_to_buffer, np.ascontiguousarray(view))

    @_bind_strided_to(read_to_buffer)
    @catch
    def _read_strided_to_buffer(self, tensor_id, base, width, counts, strides, buffer):
        view, arr = self._local_tile(tensor_id, base, width, counts, strides, buffer)
        if view is NotImplemented:
            return NotImplemented
        if view is not None and arr is not None:
            np.copyto(arr, view)

    @catch
    def write_from_buffer(self, global_range, write_from_buffer) -> None:
        owner, view = self.fabric.locate(self.rank, global_range)
        if owner != self.rank:
            raise invalid(
                "global_range",
                f"rank {self.rank} writes compute range it does not own: {global_range}",
            )
        call_buffer_callback(write_from_buffer, view)

    @_bind_strided_to(write_from_buffer)
    @catch
    def _write_strided_from_buffer(
        self, tensor_id, base, width, counts, strides, buffer
    ):
        view, arr = self._local_tile(tensor_id, base, width, counts, strides, buffer)
        if view is NotImplemented:
            return NotImplemented
        if view is not None and arr is not None:
            np.copyto(view, arr)
