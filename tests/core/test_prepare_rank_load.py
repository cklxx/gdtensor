"""Tests for transaction-local load-plan reuse via prepare_rank_load."""

from dataclasses import replace
import inspect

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

    # Rebinding begin_load via dataclasses.replace mirrors preflight callers.
    rebound = replace(sview, begin_load=sview.begin_load)
    res = gio.rank_load(0, cview, rebound, prepared=prepared)
    assert type(res) is gb.Ok
    assert calls == {"plan": 1, "validate": 1}

    # Output ranges must match an ordinary un-prepared rank_load exactly.
    cview_plain, sview_plain, trace_plain = _fixture()
    res_plain = gio.rank_load(0, cview_plain, sview_plain)
    assert type(res_plain) is gb.Ok
    assert trace.ranges == trace_plain.ranges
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
