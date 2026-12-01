"""Compare public rank I/O with independent flat ownership and packed offsets."""

from math import prod

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor_conn import _geometry
from gdtensor_conn.models import build_layout
from tests.support.setup_plans import Trace, compute_view, storage_view


def _views(shape, grid, source, storage, trace):
    world = prod(grid)
    ranks = gb.ArrangedMesh(gt.WorldSize(world))
    slots = gb.SlotOuterProductMesh(gb.ArrangedMesh(gt.ConstantOne(1)), ranks)
    meta = gb.GlobalTensorMeta(list(shape), "I16", 2)
    c = gb.NaiveDTensor(meta, source, gb.ReshapedMesh(ranks, list(grid)))
    s = gb.NaiveDTensor(meta, storage, gb.ReshapedMesh(slots, list(grid)))
    ct = gb.DTensorTable([gb.NamedDTensor("x", c)])
    st = gb.DTensorTable([gb.NamedDTensor("x", s)])
    layout = build_layout(st, world, "safetensors", lambda t, rank, nd: str(rank))
    return compute_view(ct, trace), storage_view(st, layout, trace)


def _owned(view, side, rank):
    nd = view.d_tensor_table.named_d_tensors[0]
    return [
        byte
        for a, b in _geometry.owned_intervals(nd, side, rank)
        for byte in range(int(a) * 2, int(b) * 2)
    ]


def _expected_bytes(compute, storage, rank, world):
    local = set(_owned(compute, "compute", rank))
    mapped = {}
    for column in range(world):
        column_bytes = enumerate(_owned(storage, "storage", column))
        for offset, byte in ((i, b) for i, b in column_bytes if b in local):
            mapped.setdefault(byte, (str(column), offset))
    return mapped


def _actual_bytes(trace, saving):
    mapped = {}
    for first, second in zip(trace.ranges[::2], trace.ranges[1::2], strict=True):
        compute, storage = (first, second) if saving else (second, first)
        assert compute[:2] == ["compute", "x"]
        assert storage[0] == "storage"
        _, _, start, size = compute
        _, path, offset, stored = storage
        assert size == stored
        assert set(range(start, start + size)).isdisjoint(mapped)
        mapped.update({start + i: (path, offset + i) for i in range(size)})
    return mapped


@pytest.mark.parametrize(
    "shape,grid,source,storage,writers",
    [
        ((11,), (3,), [gb.Shard(0)], [gb.Shard(0)], {0, 1, 2}),
        ((7, 9), (3,), [gb.Shard(1)], [gb.Shard(0)], {0, 1, 2}),
        ((5, 7, 3), (3,), [gb.Shard(2)], [gb.Shard(1)], {0, 1, 2}),
        (
            (4, 5, 7, 3),
            (2, 2),
            [gb.Replicate(), gb.Shard(2)],
            [gb.Shard(0), gb.Shard(1)],
            {0, 1},
        ),
        (
            (5, 10, 3, 2),
            (2, 2),
            [gb.Shard(2), gb.Shard(1)],
            [gb.Shard(0), gb.Shard(3)],
            {0, 1, 2, 3},
        ),
        ((7, 0, 3), (3,), [gb.Shard(2)], [gb.Shard(0)], {0, 1, 2}),
        ((), (2,), [gb.Replicate()], [gb.Shard(0)], set()),
    ],
)
def test_rank_tile_copies_match_flat_byte_ownership(
    shape, grid, source, storage, writers
):
    if not shape:
        storage = [gb.Replicate()]
    trace = Trace()
    cv, sv = _views(shape, grid, source, storage, trace)
    for rank in range(prod(grid)):
        expected = _expected_bytes(cv, sv, rank, prod(grid))
        assert gio.rank_load(rank, cv, sv) == gb.Ok(None)
        assert _actual_bytes(trace, saving=False) == expected
        trace.ranges.clear()
        _check_save(
            rank, cv, sv, trace, expected if rank in writers else {}, bool(shape)
        )


def _check_save(rank, cv, sv, trace, expected, rectangular):
    result = gio.rank_save(rank, cv, sv)
    if not rectangular and rank == 0:
        assert isinstance(result, gb.Err) and isinstance(
            result.value, gb.CheckFailedError
        )
    else:
        assert result == gb.Ok(None)
        assert _actual_bytes(trace, saving=True) == expected
    trace.ranges.clear()


def test_partial_and_missing_slot_fail_before_access():
    trace = Trace()
    cv, sv = _views((5, 7, 3), (2,), [gb.Shard(2)], [gb.Shard(0)], trace)
    pos = gb.TensorComponentPos("x", 0)
    del sv.physical_layout.file_paths[pos]
    del sv.physical_layout.tensor_entries[pos]
    assert gio.rank_load(0, cv, sv) == gb.Err(
        gb.InvalidArgumentError("src_view", "no source covers 42 destination elements")
    )
    assert gio.rank_save(0, cv, sv) == gb.Err(
        gb.InvalidArgumentError(
            "physical_layout", "x: 42 compute elements have no physical storage"
        )
    )
    cv.d_tensor_table.named_d_tensors[0].d_tensor.placements[:] = [gb.Partial()]
    for operation in (gio.rank_save, gio.rank_load):
        result = operation(0, cv, sv)
        assert isinstance(result, gb.Err) and isinstance(
            result.value, gb.InvalidArgumentError
        )
        assert "Partial" in result.value.msg
    assert not trace.ranges


class _TileProbe(Trace):
    def __init__(self):
        super().__init__()
        self.tiles = []

    def _tile(self, key, base, width, counts, strides, buffer):
        assert width * prod(counts) == len(buffer) <= 4 << 20
        self.tiles.append((key, base, width, counts, strides))
        return gb.Ok(None)

    _read_strided_to_buffer = _write_strided_from_buffer = _tile


@pytest.mark.parametrize(
    "shape,storage_axis,parts",
    [
        ((5_000_001, 2), 1, 3),  # Millions of disjoint rows in one tile.
        ((9, 2, 1 << 20), 0, 5),  # Tiles split by outer repetitions.
        ((2, 2, (4 << 20) + 2), 0, 6),  # One row exceeds the buffer.
    ],
)
def test_rectangular_rank_io_avoids_row_expansion_and_bounds_staging(
    monkeypatch, shape, storage_axis, parts
):
    def expand(*args, **kwargs):
        pytest.fail("rectangular ownership expanded to individual rows")

    monkeypatch.setattr(np, "meshgrid", expand)
    monkeypatch.setattr(_geometry, "_box_intervals", expand)
    trace = _TileProbe()
    cv, sv = _views(shape, (2,), [gb.Shard(1)], [gb.Shard(storage_axis)], trace)
    for operation in (gio.rank_save, gio.rank_load):
        assert operation(0, cv, sv) == gb.Ok(None)
        assert not trace.ranges
        assert len(trace.tiles) == parts * 2
        assert (
            sum(width * prod(counts) for _, _, width, counts, _ in trace.tiles)
            == prod(shape) * 2
        )
        trace.tiles.clear()
