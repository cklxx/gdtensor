"""Interpret public mesh metadata for simulated memory and file headers."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import prod

import numpy as np

from gdtensor.builder import (
    ArrangedMesh,
    LiteralMesh,
    SlotOuterProductMesh,
    PermutedMesh,
    ReshapedDTensor,
    ReshapedMesh,
    SlicedMesh,
)
from gdtensor.builder import Partial, Shard
from ._result import invalid


def naive_of(nd):
    dt = nd.d_tensor
    return dt.underlying_d_tensor if type(dt) is ReshapedDTensor else dt


def tensor_ids_of(table):
    return [nd.global_tensor_id for nd in table.named_d_tensors]


def named_of(table, tensor_id):
    return next(nd for nd in table.named_d_tensors if nd.global_tensor_id == tensor_id)


def _normalized_shape(values):
    shape = tuple(map(int, values))
    if any(dim < 0 for dim in shape):
        raise invalid("global_shape", f"negative dimension in shape {shape}")
    return shape


def tensor_shape(meta):
    return _normalized_shape(meta.global_shape)


def numel_of(meta):
    return prod(tensor_shape(meta))


def itemsize_of(meta) -> int:
    return int(meta.itemsize)


def nbytes_of(meta):
    return numel_of(meta) * itemsize_of(meta)


def _mesh(mesh):
    if type(mesh) is ArrangedMesh:
        return np.arange(mesh.size.value, dtype=np.int64)
    if type(mesh) is LiteralMesh:
        return np.asarray(mesh.ranks, dtype=np.int64)
    if type(mesh) is SlotOuterProductMesh:
        content = mesh.content_slots
        width = (
            content.max.value if type(content) is LiteralMesh else content.size.value
        )
        columns = np.full(width, -1, dtype=np.int64)
        ranks = content.ranks if type(content) is LiteralMesh else range(width)
        columns[list(ranks)] = list(ranks)
        return np.tile(columns, (mesh.tensor_slots.size.value, 1))
    inner = _mesh(mesh.underlying_mesh)
    if type(mesh) is ReshapedMesh:
        return inner.reshape(mesh.shape)
    if type(mesh) is PermutedMesh:
        return inner.transpose(mesh.permutation)
    if type(mesh) is SlicedMesh:
        indices = tuple(
            slice(None) if s is None else slice(s.start, s.stop, s.step)
            for s in mesh.slices
        )
        return inner[indices]
    raise invalid("mesh", f"unsupported mesh {type(mesh).__name__}")


def participants_of(nd, side):
    return sorted(int(rank) for rank in _mesh(naive_of(nd).mesh).ravel() if rank >= 0)


def owned_box(nd, side, participant):
    naive = naive_of(nd)
    shape = tensor_shape(naive.global_tensor_meta)
    cells = _mesh(naive.mesh)
    hit = np.argwhere(cells == participant)
    if not len(hit):
        return None
    if len(hit) != 1:
        raise invalid(
            "mesh", "ambiguous rank or placements do not match mesh dimensions"
        )
    return _box_at(naive, shape, cells.shape, hit[0])


def _box_at(naive, shape, mesh_shape, coords):
    if len(naive.placements) != len(mesh_shape):
        raise invalid(
            "mesh", "ambiguous rank or placements do not match mesh dimensions"
        )
    lo = [0] * len(shape)
    hi = list(shape)
    for placement, size, coordinate in zip(naive.placements, mesh_shape, coords):
        if type(placement) is Partial:
            raise invalid("placements", "Partial cannot be saved")
        if type(placement) is Shard:
            axis = placement.axis
            chunk = -(-(hi[axis] - lo[axis]) // int(size))
            start = min(hi[axis], lo[axis] + int(coordinate) * chunk)
            lo[axis], hi[axis] = start, min(hi[axis], start + chunk)
    return lo, hi


def owned_intervals(nd, side, participant):
    box = owned_box(nd, side, participant)
    if box is None:
        return np.empty((0, 2), dtype=np.int64)
    return _box_intervals(tensor_shape(naive_of(nd).global_tensor_meta), box)


def _box_intervals(shape, box):
    lo, hi = box
    if any(left == right for left, right in zip(lo, hi)):
        return np.empty((0, 2), dtype=np.int64)
    if not shape:
        return np.array([[0, 1]], dtype=np.int64)
    axis = len(shape) - 1
    while axis and lo[axis] == 0 and hi[axis] == shape[axis]:
        axis -= 1
    strides = [prod(shape[d + 1 :]) for d in range(len(shape))]
    starts = [
        sum(c * stride for c, stride in zip(coords, strides)) + lo[axis] * strides[axis]
        for coords in product(*(range(lo[d], hi[d]) for d in range(axis)))
    ]
    start = np.array(starts, dtype=np.int64)
    return np.column_stack((start, start + (hi[axis] - lo[axis]) * strides[axis]))


def iv_total(intervals):
    return int((intervals[:, 1] - intervals[:, 0]).sum())


def iv_prefix(intervals, points):
    lengths = intervals[:, 1] - intervals[:, 0]
    prefix = np.concatenate(([0], np.cumsum(lengths)))
    index = np.searchsorted(intervals[:, 0], points, side="right") - 1
    return prefix[index] + points - intervals[index, 0]


@dataclass(frozen=True)
class Ownership:
    box: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]

    def __post_init__(self):
        shape, lo, hi = self.box
        object.__setattr__(
            self,
            "box",
            (_normalized_shape(shape), tuple(map(int, lo)), tuple(map(int, hi))),
        )

    @property
    def numel(self):
        _, lo, hi = self.box
        return prod(b - a for a, b in zip(lo, hi))

    @cached_property
    def intervals(self):
        shape, lo, hi = self.box
        return _box_intervals(shape, (lo, hi))


def box_linear_bounds(box):
    shape, lo, hi = box
    shape = _normalized_shape(shape)
    lo, hi = tuple(map(int, lo)), tuple(map(int, hi))
    first, last = 0, 0
    for dim, start, stop in zip(shape, lo, hi):
        first = first * dim + start
        last = last * dim + stop - 1
    return first, last + 1


def nonempty_columns(nd):
    naive = naive_of(nd)
    shape = tensor_shape(naive.global_tensor_meta)
    cells = _mesh(naive.mesh)
    positions = {}
    for index, value in enumerate(cells.flat):
        rank = int(value)
        if rank >= 0:
            positions.setdefault(rank, []).append(index)
    columns = {}
    for rank, indices in sorted(positions.items()):
        if len(indices) != 1:
            raise invalid(
                "mesh", "ambiguous rank or placements do not match mesh dimensions"
            )
        index = indices[0]
        coords = (index,) if cells.ndim == 1 else np.unravel_index(index, cells.shape)
        lo, hi = _box_at(naive, shape, cells.shape, coords)
        owned = Ownership((shape, tuple(lo), tuple(hi)))
        if owned.numel:
            columns[rank] = owned
    return columns
