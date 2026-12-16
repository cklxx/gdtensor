"""Differential, concurrency, and scaling tests for the C++17 accelerator."""

from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor._native import get_cpp
from gdtensor_conn.formats import FileIO, make_storage_view
from gdtensor_conn.models import build_layout

ROOT = Path(__file__).resolve().parents[2]

_PARITY_SCRIPT = """
import json
import numpy as np
import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor._native import get_cpp
from gdtensor_conn._geometry import _box_intervals, iv_prefix, iv_total, named_of, nonempty_columns, tensor_ids_of
from gdtensor_conn._layout import build_payload_index as conn_bpi
from gdtensor_conn.models import _cells_to_meshes, build_layout
from tests.support.setup_plans import collect, Trace

assert (get_cpp() is not None) if __import__("os").environ.get("EXPECT_CPP") == "1" else (get_cpp() is None)
R, S0, S1 = gb.Replicate(), gb.Shard(0), gb.Shard(1)

def smesh(rows, world, ranks=None):
    content = gb.ArrangedMesh(gt.WorldSize(world)) if ranks is None else gb.LiteralMesh(ranks, gt.WorldSize(world))
    cnt = gt.ConstantOne(rows) if rows == 1 else gt.TensorCount(rows)
    return gb.SlotOuterProductMesh(gb.ArrangedMesh(cnt), content)

# 1. Golden setups + complex mesh slices & ReshapedDTensor
res = {"setup_collect": collect()}
m_lit = gb.LiteralMesh([0, 3, 5, 7], gt.WorldSize(8))
base = gb.SlotOuterProductMesh(gb.ArrangedMesh(gt.TensorCount(4)), m_lit)
rev = gb.SlicedMesh(base, [gb.Slice(None, None, -1), None])
resh = gb.ReshapedMesh(rev, [2, 2, 8])
sl = gb.SlicedMesh(resh, [gb.Slice(0, 1), gb.Slice(1, 2), gb.Slice(None, None, -2)])
grp = gb.DisjointStorageMeshList([sl], ["a", "b", "c", "d"])
ldr = gb.leader_tensor_component_pos_of(grp)
res["complex_leader"] = [ldr.tensor_id, ldr.rank]

# 2. Custom check_constraints override & error diagnostics
class CustomMesh(gb.ArrangedMesh):
    def check_constraints(self):
        return gb.Ok(None)

res["custom_cc_ok"] = type(CustomMesh(gt.WorldSize(-3)).check_constraints()) is gb.Ok
errs = {}
bad_checks = [
    ("empty_list", lambda: gb.leader_tensor_component_pos_of(gb.DisjointStorageMeshList([], ["a"]))),
    ("dup_labels", lambda: gb.leader_tensor_component_pos_of(gb.DisjointStorageMeshList([smesh(1, 2)], ["x", "x"]))),
    ("bad_reshape", lambda: gb.ReshapedMesh(smesh(2, 4), [3, 3]).check_constraints()),
    ("zero_step", lambda: gb.leader_tensor_component_pos_of(gb.DisjointStorageMeshList([gb.SlicedMesh(smesh(2, 2), [gb.Slice(step=0), None])], ["a", "b"]))),
    ("empty_shape", lambda: gb.GlobalTensorMeta((), "bf16", 2).check_constraints()),
]
for name, fn in bad_checks:
    try:
        out = fn()
        errs[name] = type(out).__name__ if isinstance(out, (gb.Ok, gb.Err)) else repr(out)
    except Exception as exc:
        errs[name] = f"raised:{type(exc).__name__}:{exc}"
res["bad_checks"] = errs

# 3. Geometry helpers + _cells_to_meshes + ReshapedDTensor
cm = gb.ArrangedMesh(gt.WorldSize(4))
sm = smesh(1, 4)
meta = gb.GlobalTensorMeta((8, 6), "bf16", 2)
nd_c = gb.NamedDTensor("w", gb.ReshapedDTensor(gb.NaiveDTensor(meta, [S1], cm), [4, 12]))
nd_s = gb.NamedDTensor("w", gb.NaiveDTensor(meta, [R, S0], sm))
meta_scalar = gb.GlobalTensorMeta((1,), "int64", 4)
nd_sc_c = gb.NamedDTensor("step", gb.NaiveDTensor(meta_scalar, [R], cm))
nd_sc_s = gb.NamedDTensor("step", gb.NaiveDTensor(meta_scalar, [R, R], smesh(1, 4, [0])))
ctbl = gb.DTensorTable([nd_c, nd_sc_c])
stbl = gb.DTensorTable([nd_s, nd_sc_s])
lay = build_layout(stbl, 4, "safetensors", lambda t, w, _: f"r{w}_{t % 2}.st")
idx = conn_bpi(stbl, lay)
res["conn_files"] = {k: [v.leader.tensor_id, v.leader.rank, v.size, v.starts] for k, v in sorted(idx.files.items())}
res["conn_cols"] = sorted((k, list(v.box)) for k, v in nonempty_columns(nd_s).items())
res["tids"] = tensor_ids_of(stbl)
res["order"] = [gb.tensor_order_value_of(stbl, "w").value, gb.tensor_order_value_of(stbl, "step").value, named_of(stbl, "step").global_tensor_id]
iv = _box_intervals((8, 6), ((1, 2), (4, 6)))
res["iv"] = iv.tolist()
res["iv_tot"] = iv_total(iv)
res["iv_pref"] = iv_prefix(iv, np.array([iv[0][0] + 1, iv[1][1] - 1], dtype=np.int64)).tolist()
meshes = _cells_to_meshes([(0, 0), (0, 1), (1, 0), (1, 1), (3, 2)], 5, 4)
res["meshes_repr"] = [repr(m) for m in meshes]
cv = gb.ComputeDTensorsView(["w", "step"], ctbl, Trace())
sv = gb.StorageDTensorsView(["w", "step"], stbl, Trace(), lay)
res["cv_chk"] = type(cv.check_constraints()).__name__
res["sv_chk"] = type(sv.check_constraints()).__name__
cv_x = gb.ComputeDTensorsView(["w"], gb.DTensorTable([gb.NamedDTensor("w", gb.NaiveDTensor(meta, [S1], cm))]), Trace())
sv_x = gb.StorageDTensorsView(["w"], gb.DTensorTable([nd_s]), Trace(), build_layout(gb.DTensorTable([nd_s]), 4, "safetensors", lambda _t, w, _nd: f"x{w}.st"))
x_files, _ = gio.prepare_rank_load(0, cv_x, sv_x).value
res["cross_load_files"] = x_files
res["plan_eq"] = [repr(gb.TensorComponentPos("w", 1)), len(lay.tensor_entries), len(lay.file_paths)]
assert hash(gb.TensorComponentPos("w", 1)) == hash(gb.TensorComponentPos("w", 1))
assert hash(m_lit) == hash(gb.LiteralMesh([0, 3, 5, 7], gt.WorldSize(8)))
print(json.dumps(res))
"""


def _run_parity_subprocess(require_cpp: bool, tmp_path: Path) -> dict:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    if require_cpp:
        env["GDTENSOR_REQUIRE_CPP"] = "1"
        env["EXPECT_CPP"] = "1"
        env.pop("GDTENSOR_DISABLE_CPP", None)
    else:
        env["GDTENSOR_DISABLE_CPP"] = "1"
        env["EXPECT_CPP"] = "0"
        env.pop("GDTENSOR_REQUIRE_CPP", None)
    proc = subprocess.run(
        [sys.executable, "-c", _PARITY_SCRIPT],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_cpp_loaded_and_zero_torch():
    if os.environ.get("GDTENSOR_DISABLE_CPP") != "1":
        assert get_cpp() is not None
    assert not any(name.startswith("torch") for name in sys.modules)


def test_multiprocess_compile_lock(tmp_path):
    if get_cpp() is None:
        pytest.skip("C++ toolchain unavailable in environment")
    cache_dir = tmp_path / "cpp_cache"
    env = os.environ.copy()
    env["GDTENSOR_CPP_CACHE_DIR"] = str(cache_dir)
    env["GDTENSOR_REQUIRE_CPP"] = "1"
    env.pop("GDTENSOR_DISABLE_CPP", None)
    code = "from gdtensor._native import get_cpp; assert get_cpp() is not None"

    def _spawn(_idx):
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_spawn, range(4)))
    assert all(r.returncode == 0 for r in results), [r.stderr for r in results]
    so_files = list(cache_dir.glob("_gdtensor_cpp_*"))
    assert len(so_files) == 1


def test_differential_parity_cpp_vs_python(tmp_path):
    if get_cpp() is None:
        pytest.skip("C++ toolchain unavailable in environment")
    cpp_res = _run_parity_subprocess(True, tmp_path)
    py_res = _run_parity_subprocess(False, tmp_path)
    assert cpp_res == py_res

    lay_a = build_layout(
        gb.DTensorTable(
            [
                gb.NamedDTensor(
                    "a",
                    gb.NaiveDTensor(
                        gb.GlobalTensorMeta([4, 4], "bf16", 2),
                        [gb.Replicate(), gb.Shard(0)],
                        gb.SlotOuterProductMesh(
                            gb.ArrangedMesh(gt.ConstantOne(1)),
                            gb.ArrangedMesh(gt.WorldSize(2)),
                        ),
                    ),
                )
            ]
        ),
        2,
        "safetensors",
        lambda _t, w, _nd: f"f{w}.st",
    )
    lay_b = deepcopy(lay_a)
    assert lay_a == lay_b and hash(lay_a) == hash(lay_b)
    assert hash(gb.TensorComponentPos("a", 1)) == hash(gb.TensorComponentPos("a", 1))


def _build_roundtrip_views():
    world = 2
    cmesh = gb.ArrangedMesh(gt.WorldSize(world))
    smesh = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.ArrangedMesh(gt.WorldSize(world))
    )
    smesh0 = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.LiteralMesh([0], gt.WorldSize(world))
    )
    R, S0, S1 = gb.Replicate(), gb.Shard(0), gb.Shard(1)
    specs = [
        ("t0", [4, 6], [S0], [R, S0], smesh),
        ("t1", [2, 3, 4], [S1], [R, S1], smesh),
        ("scalar", [1], [R], [R, R], smesh0),
    ]
    c_rows = [
        gb.NamedDTensor(
            tid, gb.NaiveDTensor(gb.GlobalTensorMeta(sh, "int64", 8), cpl, cmesh)
        )
        for tid, sh, cpl, _, _ in specs
    ]
    s_rows = [
        gb.NamedDTensor(
            tid, gb.NaiveDTensor(gb.GlobalTensorMeta(sh, "int64", 8), spl, sm)
        )
        for tid, sh, _, spl, sm in specs
    ]
    ids = [tid for tid, *_ in specs]
    c_tbl = gb.DTensorTable(c_rows)
    s_tbl = gb.DTensorTable(s_rows)
    layout = build_layout(
        s_tbl, world, "safetensors", lambda _t, w, _nd: f"rank_{w}.st"
    )
    arrays = {
        tid: np.arange(int(np.prod(sh)), dtype=np.int64).reshape(sh)
        for tid, sh, *_ in specs
    }
    return ids, c_tbl, s_tbl, layout, arrays


def _make_accessor(arrays):
    import gdtensor.access as ga

    class _Acc(ga.DTensorDataAccessor):
        def _slice(self, rng):
            arr = arrays[rng.global_tensor_id].reshape(-1).view(np.uint8)
            start = rng.global_tensor_offset
            return arr[start : start + rng.size]

        def read_to_buffer(self, global_range, read_to_buffer):
            buf = self._slice(global_range)
            return read_to_buffer(buf.ctypes.data if len(buf) else 0, len(buf))

        def write_from_buffer(self, global_range, write_from_buffer):
            buf = self._slice(global_range)
            return write_from_buffer(buf.ctypes.data if len(buf) else 0, len(buf))

    return _Acc()


def test_prepare_rank_load_snapshot_and_roundtrip(tmp_path):
    io = FileIO()
    ids, c_tbl, s_tbl, layout, src_arrays = _build_roundtrip_views()
    dst_arrays = {k: np.zeros_like(v) for k, v in src_arrays.items()}
    sv = make_storage_view(ids, s_tbl, layout, str(tmp_path / "ckpt"), io=io)

    for r in range(2):
        cv = gb.ComputeDTensorsView(ids, c_tbl, _make_accessor(src_arrays))
        assert type(gio.rank_save(r, cv, sv)) is gb.Ok
    for r in range(2):
        cv_dst = gb.ComputeDTensorsView(ids, c_tbl, _make_accessor(dst_arrays))
        files, prep = gio.prepare_rank_load(r, cv_dst, sv).value
        assert isinstance(files, list) and prep is not None
        assert type(gio.rank_load(r, cv_dst, sv, prepared=prep)) is gb.Ok
    for k, arr in src_arrays.items():
        assert np.array_equal(dst_arrays[k], arr)

    # Mutate compute & storage metadata after prepare_rank_load -> Snapshot must catch both
    cv0 = gb.ComputeDTensorsView(ids, c_tbl, _make_accessor(dst_arrays))
    _, prep0 = gio.prepare_rank_load(0, cv0, sv).value
    orig_pl = list(c_tbl.named_d_tensors[0].d_tensor.placements)
    c_tbl.named_d_tensors[0].d_tensor.placements = [gb.Replicate()]
    bad = gio.rank_load(0, cv0, sv, prepared=prep0)
    c_tbl.named_d_tensors[0].d_tensor.placements = orig_pl
    assert type(bad) is gb.Err

    first_key = next(iter(layout.file_paths))
    orig_path = layout.file_paths[first_key]
    layout.file_paths[first_key] = "mutated.st"
    bad_layout = gio.rank_load(0, cv0, sv, prepared=prep0)
    layout.file_paths[first_key] = orig_path
    assert type(bad_layout) is gb.Err


def test_large_table_o1_scaling(tmp_path):
    import time

    n, world = 5000, 8
    cmesh = gb.ArrangedMesh(gt.WorldSize(world))
    smesh = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.ArrangedMesh(gt.WorldSize(world))
    )
    meta = gb.GlobalTensorMeta([16, 16], "bf16", 2)
    R, S0 = gb.Replicate(), gb.Shard(0)
    c_rows = [
        gb.NamedDTensor(f"p_{i}", gb.NaiveDTensor(meta, [S0], cmesh)) for i in range(n)
    ]
    s_rows = [
        gb.NamedDTensor(f"p_{i}", gb.NaiveDTensor(meta, [R, S0], smesh))
        for i in range(n)
    ]
    ids = [f"p_{i}" for i in range(n)]
    c_tbl = gb.DTensorTable(c_rows)
    s_tbl = gb.DTensorTable(s_rows)

    t0 = time.perf_counter()
    for i in range(0, n, 5):
        assert gb.tensor_order_value_of(c_tbl, f"p_{i}").value == i
    lay = build_layout(s_tbl, world, "safetensors", lambda _t, w, _nd: f"r{w}.st")
    sv = make_storage_view(ids, s_tbl, lay, str(tmp_path / "scale"))
    cv = gb.ComputeDTensorsView(ids, c_tbl, _make_accessor({}))
    assert type(cv.check_constraints()) is gb.Ok
    assert type(sv.check_constraints()) is gb.Ok
    res = gio.prepare_rank_load(0, cv, sv)
    elapsed = time.perf_counter() - t0
    assert type(res) is gb.Ok
    assert elapsed < 10.0, f"Scaling regression: {elapsed:.2f}s for {n} tensors"
