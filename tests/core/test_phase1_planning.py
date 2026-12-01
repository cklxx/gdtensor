"""Exercise mesh and plan setup through the public builder and I/O APIs."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import linecache
import pickle
import sys
from threading import Event
from typing import Any

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor_conn._result import Fail
from gdtensor_conn.formats import make_storage_view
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


def test_storage_slice_rejects_slot_id_overflow():
    base = _storage_mesh(2**61 + 2, 8)
    mesh = gb.SlicedMesh(base, [gb.Slice(-2, None), gb.Slice(0, 1)])
    group = gb.DisjointStorageMeshList([mesh], ["a", "b"])
    with pytest.raises(ValueError, match="int64 slot index range"):
        gb.leader_tensor_component_pos_of(group)


def _assert_no_storage_leader(group):
    with pytest.raises(Exception, match="has no leader"):
        gb.leader_tensor_component_pos_of(group)


@pytest.mark.parametrize(
    "ranks", [[0, 2, 2], [4, -1, 4], [4, -1, -1], [-5, -1, -3], []]
)
def test_literal_storage_slice_matches_numpy_column_assignment(ranks):
    labels, width = ["a", "b", "c"], 5
    base = _storage_mesh(len(labels), width, ranks)
    columns = np.asarray(ranks, dtype=np.int64)
    expected = np.full((len(labels), width), -1, dtype=np.int64)
    expected[:, columns] = np.arange(len(labels))[:, None] * width + columns
    for (row, col), slot in np.ndenumerate(expected):
        mesh = gb.SlicedMesh(base, [gb.Slice(row, row + 1), gb.Slice(col, col + 1)])
        group = gb.DisjointStorageMeshList([mesh], labels)
        if slot < 0:
            _assert_no_storage_leader(group)
            continue
        tensor, rank = divmod(int(slot), width)
        assert gb.leader_tensor_component_pos_of(group) == gb.TensorComponentPos(
            labels[tensor], rank
        )


def test_tiny_literal_slice_handles_a_wide_sparse_parent():
    width = 2**50
    base = _storage_mesh(2, width, [0, -1])
    mesh = gb.SlicedMesh(base, [gb.Slice(1, 2), gb.Slice(-2, None)])
    group = gb.DisjointStorageMeshList([mesh], ["a", "b"])
    assert gb.leader_tensor_component_pos_of(group) == gb.TensorComponentPos(
        "a", width - 1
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


def test_load_reads_replacement_layout_after_waiting_for_index_lock(monkeypatch):
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    other_cv, other_sv, other_trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    pos = gb.TensorComponentPos("x", 0)
    assert _load_files(cv, sv, trace) == ["0"]
    replacement = deepcopy(sv.physical_layout)
    replacement.file_paths[pos] = "replacement"
    blocking_group = other_sv.physical_layout.tensor_entries[pos]
    held, waiting, release = Event(), Event(), Event()
    original_hash = gb.DisjointStorageMeshList.__hash__

    def blocking_hash(group):
        if group is blocking_group:
            held.set()
            assert release.wait(10)
        return original_hash(group)

    def at_lock(frame, event, arg) -> Any:
        if event != "line":
            return at_lock
        source = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
        if source == "with _INDEX_LOCK:":
            waiting.set()
        return at_lock

    def trace_index(frame, event, arg):
        return at_lock if frame.f_code.co_name == "payload_index_of" else None

    def load_while_locked():
        # Observe the lock attempt without importing or replacing the core lock.
        sys.settrace(trace_index)
        try:
            return _load_files(cv, sv, trace)
        finally:
            sys.settrace(None)

    monkeypatch.setattr(gb.DisjointStorageMeshList, "__hash__", blocking_hash)
    with ThreadPoolExecutor(max_workers=2) as executor:
        holder = executor.submit(_load_files, other_cv, other_sv, other_trace)
        try:
            assert held.wait(10)
            waiter = executor.submit(load_while_locked)
            assert waiting.wait(10)
            sv.set_physical_layout(replacement)
        finally:
            release.set()
        assert holder.result(timeout=10) == ["0"]
        assert waiter.result(timeout=10) == ["replacement"]


def test_warm_load_rejects_a_row_count_tag_class_change():
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    assert _load_files(cv, sv, trace) == ["0"]
    group = sv.physical_layout.tensor_entries[gb.TensorComponentPos("x", 0)]
    row_count = group.disjoint_storage_mesh_list[0].underlying_mesh.tensor_slots.size
    assert type(row_count) is gt.TensorCount
    row_count.__class__ = gt.ConstantOne
    result = gio.rank_load(0, cv, sv)
    assert type(result) is gb.Err
    assert result.value == gb.InvalidArgumentError(
        "disjoint_storage_mesh_list", "list holds MultiTensorsStorageMesh only"
    )


def test_warm_load_rejects_a_row_mesh_product_class_change():
    class ArrangedMeshSubclass(gb.ArrangedMesh):
        pass

    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    group = sv.physical_layout.tensor_entries[gb.TensorComponentPos("x", 0)]
    row_mesh = group.disjoint_storage_mesh_list[0].underlying_mesh.tensor_slots
    assert _load_files(cv, sv, trace) == ["0"]
    row_mesh.__class__ = ArrangedMeshSubclass
    result = gio.rank_load(0, cv, sv)
    assert type(result) is gb.Err
    assert result.value == gb.InvalidArgumentError(
        "mesh", "tensor_slots must be an ArrangedMesh"
    )


@pytest.mark.parametrize("label", [{"x"}, ["x"]], ids=["set", "list"])
def test_invalid_file_list_labels_fail_before_hashing_in_factory_save_and_load(
    label, tmp_path
):
    cv, sv, trace = _fixture((8, 3), 2, gb.Shard(0), gb.Shard(0))
    layout = sv.physical_layout
    pos = gb.TensorComponentPos("x", 0)
    original = layout.tensor_entries[pos]
    layout.tensor_entries[pos] = gb.DisjointStorageMeshList(
        original.disjoint_storage_mesh_list, [label]
    )
    expected = gb.InvalidArgumentError("tensor_ids", "labels must be non-empty strings")
    with pytest.raises(Fail) as caught:
        make_storage_view(sv.tensor_ids, sv.d_tensor_table, layout, str(tmp_path))
    assert caught.value.error == expected
    for run in (gio.rank_save, gio.rank_load):
        result = run(0, cv, sv)
        assert type(result) is gb.Err
        assert result.value == expected
    assert trace.ranges == []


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
