"""Exercise mesh and plan setup through the public builder and I/O APIs."""

import pickle

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor_conn.models import build_layout
from tests.support.setup_plans import Trace, compute_view, storage_view


def _storage_mesh(rows, width, ranks=None):
    content = (
        gb.ArrangedMesh(gt.WorldSize(width))
        if ranks is None
        else gb.LiteralMesh(ranks, gt.WorldSize(width))
    )
    count = gt.ConstantOne(rows) if rows == 1 else gt.TensorCount(rows)
    return gb.SlotOuterProductMesh(gb.ArrangedMesh(count), content)


def test_nested_sparse_slice_chooses_the_minimum_actual_cell():
    ranks = [0, 4, 7]
    base = _storage_mesh(4, 8, ranks)
    reversed_rows = gb.SlicedMesh(base, [gb.Slice(None, None, -1), None])
    reshaped = gb.ReshapedMesh(reversed_rows, [2, 2, 8])
    mesh = gb.SlicedMesh(
        reshaped, [gb.Slice(None, 1), gb.Slice(1, None), gb.Slice(None, None, -2)]
    )
    # Only col 7 survives the final odd-column slice, at original row 2.
    group = gb.DisjointStorageMeshList([mesh], ["a", "b", "c", "d"])
    assert gb.leader_tensor_component_pos_of(group) == gb.TensorComponentPos("c", 7)


@pytest.mark.parametrize(
    ("slice_", "message"),
    [
        (gb.Slice(0, 0), "sliced mesh is empty"),
        (gb.Slice(step=0), "slice step cannot be zero"),
    ],
)
def test_storage_slice_preserves_empty_and_zero_step_errors(slice_, message):
    mesh = gb.SlicedMesh(_storage_mesh(2, 3), [slice_, None])
    group = gb.DisjointStorageMeshList([mesh], ["a", "b"])
    with pytest.raises(Exception, match=message):
        gb.leader_tensor_component_pos_of(group)


def test_tiny_slice_never_allocates_the_parent_grid(monkeypatch):
    rows, width = 2048, 256
    base = _storage_mesh(rows, width)
    mesh = gb.SlicedMesh(base, [gb.Slice(-1, None), gb.Slice(-2, None, 1)])
    labels = [str(i) for i in range(rows)]
    group = gb.DisjointStorageMeshList([mesh], labels)
    original_full = np.full
    original_arange = np.arange

    def checked_full(shape, *args, **kwargs):
        assert np.prod(shape) <= 2
        return original_full(shape, *args, **kwargs)

    def checked_arange(stop, *args, **kwargs):
        assert stop <= 2
        return original_arange(stop, *args, **kwargs)

    monkeypatch.setattr(np, "full", checked_full)
    monkeypatch.setattr(np, "arange", checked_arange)
    assert gb.leader_tensor_component_pos_of(group) == gb.TensorComponentPos(
        labels[-1], width - 2
    )


def test_layout_passes_reuse_geometry_for_the_file_leader(monkeypatch):
    mesh = gb.SlicedMesh(_storage_mesh(2, 2), [None, gb.Slice(0, 1)])
    group = gb.DisjointStorageMeshList([mesh], ["a", "b"])
    positions = [gb.TensorComponentPos(tid, 0) for tid in group.tensor_ids]
    layout = gb.PhysicalLayoutTable(
        "safetensors", dict.fromkeys(positions, group), {positions[0]: "file"}
    )
    original_arange = np.arange
    cells = []

    def counted(stop, *args, **kwargs):
        cells.append(stop)
        return original_arange(stop, *args, **kwargs)

    monkeypatch.setattr(np, "arange", counted)
    assert type(layout.check_constraints()) is gb.Ok
    # One read validates the child list and one supplies both layout passes.
    assert cells == [2, 2]


def _tables(shape, width, compute_placement, storage_placement):
    meta = gb.GlobalTensorMeta(list(shape), "U8", 1)
    compute = gb.NaiveDTensor(
        meta, [compute_placement], gb.ArrangedMesh(gt.WorldSize(width))
    )
    storage = gb.NaiveDTensor(
        meta, [storage_placement], gb.ReshapedMesh(_storage_mesh(1, width), [width])
    )
    return tuple(gb.DTensorTable([gb.NamedDTensor("x", d)]) for d in (compute, storage))


def _fixture(shape, width, source, destination):
    ct, st = _tables(shape, width, source, destination)
    layout = build_layout(st, width, "safetensors", lambda t, w, nd: str(w))
    trace = Trace()
    return compute_view(ct, trace), storage_view(st, layout, trace), trace


def _load_files(cv, sv, trace):
    trace.ranges.clear()
    assert type(gio.rank_load(0, cv, sv)) is gb.Ok
    return sorted({entry[1] for entry in trace.ranges if entry[0] == "storage"})


def test_same_view_cache_reuses_index_without_serializing_and_refreshes_on_edit(
    monkeypatch,
):
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    assert _load_files(cv, sv, trace) == ["0"]
    original_hash = gb.DisjointStorageMeshList.__hash__
    hashes = []

    def counted(group):
        hashes.append(group)
        return original_hash(group)

    def no_pickle(*args, **kwargs):
        pytest.fail("payload-index lookup serialized the metadata")

    monkeypatch.setattr(gb.DisjointStorageMeshList, "__hash__", counted)
    monkeypatch.setattr(pickle, "dumps", no_pickle)
    assert _load_files(cv, sv, trace) == ["0"]
    assert hashes == []
    sv.physical_layout.file_paths[gb.TensorComponentPos("x", 0)] = "renamed"
    assert _load_files(cv, sv, trace) == ["renamed"]
    assert hashes


def test_untracked_metadata_allows_load_and_rereads_layout():
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    sv.d_tensor_table.named_d_tensors[0].d_tensor.torch_d_tensor = lambda: None
    assert _load_files(cv, sv, trace) == ["0"]
    sv.physical_layout.file_paths[gb.TensorComponentPos("x", 0)] = "renamed"
    assert _load_files(cv, sv, trace) == ["renamed"]


def test_cache_watches_replaced_and_edited_nested_meshes_on_same_view():
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    assert _load_files(cv, sv, trace) == ["0"]
    group = sv.physical_layout.tensor_entries[gb.TensorComponentPos("x", 0)]
    slices = group.disjoint_storage_mesh_list[0].slices
    slices[1] = gb.Slice(0, 1)
    assert _load_files(cv, sv, trace) == ["0"]
    slices[1].start, slices[1].stop = 1, 2
    result = gio.rank_load(0, cv, sv)
    assert type(result) is gb.Err
    assert result.value.msg == "no source covers 12 destination elements"


def test_cache_watches_nested_storage_placement_on_same_view():
    cv, sv, trace = _fixture((8, 4), 2, gb.Shard(0), gb.Shard(0))
    assert _load_files(cv, sv, trace) == ["0"]
    sv.d_tensor_table.named_d_tensors[0].d_tensor.placements[0].axis = 1
    assert _load_files(cv, sv, trace) == ["0", "1"]


def test_shard1_save_matches_flattened_copy_pairs_over_uneven_slots():
    cv, sv, trace = _fixture((257, 5), 4, gb.Shard(1), gb.Shard(0))
    assert type(gio.rank_save(0, cv, sv)) is gb.Ok
    expected = []
    for row in range(257):
        rank, local_row = divmod(row, 65)
        expected.extend(
            [["compute", "x", row * 5, 2], ["storage", str(rank), local_row * 5, 2]]
        )
    assert trace.ranges == expected


def test_shard1_save_reports_exact_uncovered_elements_before_opening_session():
    cv, sv, trace = _fixture((257, 5), 4, gb.Shard(1), gb.Shard(0))
    pos = gb.TensorComponentPos("x", 1)
    del sv.physical_layout.file_paths[pos]
    del sv.physical_layout.tensor_entries[pos]
    result = gio.rank_save(0, cv, sv)
    assert type(result) is gb.Err
    assert result.value == gb.InvalidArgumentError(
        "physical_layout", "x: 130 compute elements have no physical storage"
    )
    assert trace.ranges == []


def test_replicated_storage_preserves_overlap_validation():
    cv, sv, trace = _fixture((4, 5), 2, gb.Shard(1), gb.Replicate())
    result = gio.rank_save(0, cv, sv)
    assert type(result) is gb.Err
    assert type(result.value) is gb.CheckFailedError
    assert "compute x: overlap" in result.value.msg
    assert trace.ranges == []
