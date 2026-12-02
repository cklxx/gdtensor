"""Work-count regressions for connector layout and header setup."""

import copy
import json
import struct

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.tag as gt
from gdtensor_conn import _geometry
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn.formats import safetensors_header
from gdtensor_conn.models import build_layout


def _named(tid, shape, grid, placements, ranks=None):
    width = int(np.prod(grid))
    columns = (
        gb.ArrangedMesh(gt.WorldSize(width))
        if ranks is None
        else gb.LiteralMesh(ranks, gt.WorldSize(width))
    )
    base = gb.SlotOuterProductMesh(gb.ArrangedMesh(gt.ConstantOne(1)), columns)
    mesh = gb.ReshapedMesh(base, list(grid))
    meta = gb.GlobalTensorMeta(list(shape), "U8", 1)
    return gb.NamedDTensor(tid, gb.NaiveDTensor(meta, placements, mesh))


@pytest.mark.parametrize(
    ("shape", "grid", "placements", "ranks"),
    [
        ((7, 5), (2, 3), [gb.Shard(0), gb.Shard(0)], None),
        ((9, 7), (2, 3), [gb.Shard(0), gb.Shard(1)], [0, 2, 3, 5]),
        ((1, 3), (2, 3), [gb.Replicate(), gb.Shard(0)], None),
        ((0, 7), (6,), [gb.Shard(1)], None),
        ((), (2, 3), [gb.Replicate(), gb.Replicate()], [1, 4]),
    ],
)
def test_nonempty_columns_resolve_one_mesh_and_match_per_rank_geometry(
    monkeypatch, shape, grid, placements, ranks
):
    nd = _named("x", shape, grid, placements, ranks)
    expected = {
        rank: intervals.tolist()
        for rank in _geometry.participants_of(nd, "storage")
        if (intervals := _geometry.owned_intervals(nd, "storage", rank)).size
    }
    original_mesh = _geometry._mesh
    calls = []

    def counted(mesh):
        if mesh is nd.d_tensor.mesh:
            calls.append(mesh)
        return original_mesh(mesh)

    monkeypatch.setattr(_geometry, "_mesh", counted)
    columns = _geometry.nonempty_columns(nd)
    assert list(columns) == list(expected)
    assert {
        rank: owned.intervals.tolist() for rank, owned in columns.items()
    } == expected
    assert len(calls) == 1


@pytest.mark.parametrize("placement", [gb.Replicate(), gb.Shard(0)])
def test_nonempty_columns_preserve_partial_errors_even_for_empty_tensors(placement):
    nd = _named("x", (0,), (2, 3), [placement, gb.Partial()])
    with pytest.raises(Exception, match="Partial cannot be saved"):
        _geometry.nonempty_columns(nd)


def test_connector_index_resolves_equal_distinct_lists_and_rereads_path_edits():
    table = gb.DTensorTable([_named(t, (4,), (2,), [gb.Shard(0)]) for t in ("a", "b")])
    layout = build_layout(table, 2, "safetensors", lambda t, w, nd: str(w))
    leader, slot = gb.TensorComponentPos("a", 0), gb.TensorComponentPos("b", 0)
    group = layout.tensor_entries[leader]
    layout.tensor_entries[slot] = copy.deepcopy(group)
    assert build_payload_index(table, layout).slots[slot][0] == "0"
    assert gb.file_path_of(layout, slot).value == "0"
    layout.file_paths[leader] = "new"
    assert build_payload_index(table, layout).slots[slot][0] == "new"
    assert gb.file_path_of(layout, slot).value == "new"
    layout.tensor_entries[slot].tensor_ids[0] = "changed"
    assert type(gb.file_path_of(layout, slot)) is gb.Err
    with pytest.raises(Exception, match="list has no file path"):
        build_payload_index(table, layout)


def test_connector_index_does_not_compare_all_file_lists_for_each_slot(monkeypatch):
    width, rows = 16, 32
    table = gb.DTensorTable(
        [_named(str(t), (width,), (width,), [gb.Shard(0)]) for t in range(rows)]
    )
    layout = build_layout(table, width, "safetensors", lambda t, w, nd: str(w))
    original_eq = gb.DisjointStorageMeshList.__eq__
    comparisons = []

    def counted(lhs, rhs):
        comparisons.append(None)
        return original_eq(lhs, rhs)

    monkeypatch.setattr(gb.DisjointStorageMeshList, "__eq__", counted)
    index = build_payload_index(table, layout)
    assert len(index.slots) == rows * width
    assert len(comparisons) <= width


class _RequestedFileOnly(dict):
    def items(self):
        pytest.fail("header generation scanned an unrelated file")


def test_header_classifies_only_requested_file_and_distinguishes_whole_tensors():
    table = gb.DTensorTable(
        [_named(t, (5,), (2,), [gb.Shard(0)]) for t in ("whole", "partial")]
    )
    layout = build_layout(
        table, 2, "safetensors", lambda t, w, nd: "other" if t and w else "chosen"
    )
    index = build_payload_index(table, layout)
    index.files = _RequestedFileOnly(index.files)
    raw = safetensors_header(table, index, "chosen")
    assert struct.unpack("<Q", raw[:8])[0] == len(raw) - 8
    assert json.loads(raw[8:]) == {
        "__metadata__": {"format": "pt", "writer": "gdtensor"},
        "whole": {"dtype": "U8", "shape": [5], "data_offsets": [0, 5]},
        "partial/slot0": {"dtype": "U8", "shape": [3], "data_offsets": [5, 8]},
    }
