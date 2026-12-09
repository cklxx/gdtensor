"""Tests for transaction-local load-plan reuse via prepare_rank_load."""

from dataclasses import replace
import gc
import inspect
import weakref

import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
from tests.support import axes
from tests.support.setup_plans import Trace, compute_view, source_storage, storage_view


def _fixture(topology=(1, 2, 1, 2), kind="rank_multi"):
    table, layout = source_storage(topology, kind)
    compute_table, _, _, _ = axes.schema(topology)
    trace = Trace()
    cview = compute_view(compute_table, trace)
    sview = storage_view(table, layout, trace)
    return cview, sview, trace


def test_prepare_rank_load_reuses_validated_plan_once(monkeypatch):
    cview, sview, trace = _fixture()
    plan_mod = inspect.getmodule(inspect.unwrap(gio.prepare_rank_load))
    assert plan_mod is not None
    calls = {"plan": 0, "validate": 0}
    real_plan = plan_mod._plan_load_compact
    real_validate = plan_mod._validate_compact_load

    def counted_plan(*args, **kwargs):
        calls["plan"] += 1
        return real_plan(*args, **kwargs)

    def counted_validate(*args, **kwargs):
        calls["validate"] += 1
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(plan_mod, "_plan_load_compact", counted_plan)
    monkeypatch.setattr(plan_mod, "_validate_compact_load", counted_validate)

    prep = gio.prepare_rank_load(0, cview, sview)
    assert type(prep) is gb.Ok
    assert prep.value is not None
    files, prepared = prep.value
    assert prepared is not None
    assert files == sorted(set(files))
    assert calls == {"plan": 1, "validate": 1}

    # The executor must use both newly bound callbacks with the original plan.
    rebound_trace = Trace()
    rebound_compute = replace(cview, data_accessor=rebound_trace)
    rebound_storage = replace(
        sview,
        begin_load=storage_view(
            sview.d_tensor_table, sview.physical_layout, rebound_trace
        ).begin_load,
    )
    res = gio.rank_load(0, rebound_compute, rebound_storage, prepared=prepared)
    assert type(res) is gb.Ok
    assert calls == {"plan": 1, "validate": 1}

    # Output ranges must match an ordinary un-prepared rank_load exactly.
    cview_plain, sview_plain, trace_plain = _fixture()
    res_plain = gio.rank_load(0, cview_plain, sview_plain)
    assert type(res_plain) is gb.Ok
    assert not trace.ranges
    assert rebound_trace.ranges == trace_plain.ranges
    assert files == sorted({r[1] for r in trace_plain.ranges if r[0] == "storage"})


def test_prepare_rank_load_rejects_wrong_rank_or_mutated_metadata():
    cview, sview, _ = _fixture()
    files, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert files and prepared is not None

    wrong_rank = gio.rank_load(1, cview, sview, prepared=prepared)
    assert type(wrong_rank) is gb.Err

    wrong_type = gio.rank_load(0, cview, sview, prepared="not-a-plan")
    assert type(wrong_type) is gb.Err

    mutated_ids = replace(sview, tensor_ids=list(reversed(sview.tensor_ids)))
    assert type(gio.rank_load(0, cview, mutated_ids, prepared=prepared)) is gb.Err

    # Mutating compute tensor_ids in place must invalidate the prepared handle.
    cview.tensor_ids.reverse()
    assert type(gio.rank_load(0, cview, sview, prepared=prepared)) is gb.Err


def test_prepare_rank_load_rejects_invalid_views():
    cview, sview, _ = _fixture()
    assert type(gio.prepare_rank_load(0, sview, sview)) is gb.Err
    assert type(gio.prepare_rank_load(0, cview, cview)) is gb.Err


class _TensorBinding:
    pass


def test_live_bindings_are_collectible_and_can_be_rebound_after_preflight():
    cview, sview, _ = _fixture()
    compute = cview.d_tensor_table.named_d_tensors[0].d_tensor
    storage = sview.d_tensor_table.named_d_tensors[0].d_tensor
    compute.torch_d_tensor = storage.torch_d_tensor = _TensorBinding()
    previous = weakref.ref(compute.torch_d_tensor)

    files, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert files and isinstance(prepared, gio.PreparedRankLoad)
    compute.torch_d_tensor = None
    storage.torch_d_tensor = _TensorBinding()
    gc.collect()
    assert previous() is None
    cview.d_tensor_table.named_d_tensors[1].d_tensor.torch_d_tensor = _TensorBinding()
    assert type(gio.rank_load(0, cview, sview, prepared=prepared)) is gb.Ok


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c, s: c.d_tensor_table.named_d_tensors.reverse(),
        lambda c, s: s.d_tensor_table.named_d_tensors.reverse(),
        lambda c, s: s.physical_layout.tensor_entries.popitem(),
        lambda c, s: c.d_tensor_table.named_d_tensors[0].d_tensor.placements.reverse(),
    ],
    ids=["compute-table", "storage-table", "layout", "placements"],
)
def test_in_place_metadata_changes_invalidate_handle(mutate):
    cview, sview, trace = _fixture()
    _, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert prepared is not None
    mutate(cview, sview)
    result = gio.rank_load(0, cview, sview, prepared=prepared)
    assert type(result) is gb.Err
    assert result.value.argument_name == "prepared_load"
    assert not trace.ranges


@pytest.mark.parametrize("rank", [0, 1])
def test_load_rejects_boolean_rank(rank):
    cview, sview, trace = _fixture()
    _, prepared = gio.prepare_rank_load(rank, cview, sview).value
    assert prepared is not None
    assert type(gio.rank_load(bool(rank), cview, sview, prepared=prepared)) is gb.Err
    assert type(gio.rank_load(bool(rank), cview, sview)) is gb.Err
    assert type(gio.prepare_rank_load(bool(rank), cview, sview)) is gb.Err
    assert not trace.ranges


def test_compute_snapshot_precedes_planning(monkeypatch):
    cview, sview, _ = _fixture()
    plan_mod = inspect.getmodule(inspect.unwrap(gio.prepare_rank_load))
    assert plan_mod is not None
    validate = plan_mod._validated_load_plan

    def mutate_after_validation(rank, compute, storage):
        plan = validate(rank, compute, storage)
        compute.d_tensor_table.named_d_tensors.reverse()
        return plan

    monkeypatch.setattr(plan_mod, "_validated_load_plan", mutate_after_validation)
    _, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert prepared is not None
    assert type(gio.rank_load(0, cview, sview, prepared=prepared)) is gb.Err


def test_preflight_lists_files_for_interval_plan():
    cview, sview, trace = _fixture()
    # Keep the logical shape but give the compute tensor different physical
    # axes from the flat optimizer tensor in storage. This requires intervals.
    row = next(
        nd
        for nd in cview.d_tensor_table.named_d_tensors
        if isinstance(nd.d_tensor, gb.ReshapedDTensor)
    )
    reshaped = row.d_tensor
    row.d_tensor = reshaped.underlying_d_tensor
    row.d_tensor.global_tensor_meta.global_shape = list(reshaped.shape)

    files, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert prepared is not None
    assert type(gio.rank_load(0, cview, sview, prepared=prepared)) is gb.Ok
    assert files and files == sorted(
        {r[1] for r in trace.ranges if r[0] == "storage" and r[3]}
    )


class _Aliases(list):
    pass


@pytest.mark.parametrize("side", ["compute", "storage"])
def test_untracked_metadata_keeps_file_list_and_replans(side):
    cview, sview, trace = _fixture()
    view = cview if side == "compute" else sview
    view.d_tensor_table.named_d_tensors[0].alias = _Aliases()
    files, prepared = gio.prepare_rank_load(0, cview, sview).value
    assert prepared is None
    assert type(gio.rank_load(0, cview, sview, prepared=prepared)) is gb.Ok
    assert files and files == sorted({r[1] for r in trace.ranges if r[0] == "storage"})
