"""Regression tests for interval-based zero-copy DCP backend and fabric lookup."""

from __future__ import annotations

import ctypes
import io
import random
from math import prod

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import gdtensor.builder as gb
import gdtensor.io as gio
from gdtensor_conn import dcp_backend as db
from gdtensor_conn._geometry import nonempty_columns
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn.fabric import ComputeFabric
from gdtensor_conn.formats import make_storage_view
from gdtensor_conn.iobackend import FileIO
from gdtensor_conn.models import (
    ParallelConfig,
    compute_mesh,
    layout_builder,
    storage_table,
)
from gdtensor_conn.runner import compute_view


def _brute_local_run(intervals, gshape, ch_off, ch_shape):
    if len(ch_off) != len(gshape) or len(ch_shape) != len(gshape):
        return None
    if any(s <= 0 for s in ch_shape):
        return None
    pts = []
    for a, b in intervals:
        if a < b:
            pts.extend(range(int(a), int(b)))
    if not pts:
        return None
    if len(gshape) == 0:
        return (0, 1) if pts == [0] else None
    g_numel = prod(gshape)
    local = []
    for g in pts:
        if g < 0 or g >= g_numel:
            return None
        rem = g
        coords = []
        for i in range(len(gshape)):
            stride = prod(gshape[i + 1 :]) if i + 1 < len(gshape) else 1
            coords.append(rem // stride)
            rem %= stride
        rel = [coords[i] - ch_off[i] for i in range(len(gshape))]
        if any(r < 0 or r >= ch_shape[i] for i, r in enumerate(rel)):
            return None
        lf = 0
        for i in range(len(ch_shape)):
            stride = prod(ch_shape[i + 1 :]) if i + 1 < len(ch_shape) else 1
            lf += rel[i] * stride
        local.append(lf)
    local.sort()
    if len(set(local)) != len(local):
        return None
    if local[-1] - local[0] + 1 != len(local):
        return None
    return local[0], len(local)


def _random_intervals(rng, shape, ch_off, ch_shape):
    numel = prod(shape)
    mode = rng.randrange(4)
    if mode == 0:
        b_lo = [rng.randint(o, o + s - 1) for o, s in zip(ch_off, ch_shape)]
        b_hi = [rng.randint(lo + 1, o + s) for lo, o, s in zip(b_lo, ch_off, ch_shape)]
        from gdtensor_conn._geometry import _box_intervals

        return _box_intervals(shape, (b_lo, b_hi)).tolist()
    if mode == 1:
        a = rng.randrange(0, numel)
        return [[a, rng.randint(a, numel)]]
    if mode == 2:
        k = rng.randint(1, 4)
        cuts = sorted(rng.sample(range(numel + 1), min(2 * k, numel + 1)))
        return [[cuts[i], cuts[i + 1]] for i in range(0, len(cuts) - 1, 2)]
    a = rng.randint(-1, numel)
    return [[a, rng.randint(a, numel + 1)]]


def test_intervals_chunk_local_run_matches_oracle_across_shapes():
    rng = random.Random(20261207)
    assert db._intervals_chunk_local_run(np.array([[0, 1]]), (), (), ()) == (0, 1)
    assert db._intervals_chunk_local_run(np.empty((0, 2)), (4,), (0,), (4,)) is None
    assert (
        db._intervals_chunk_local_run(np.array([[0, 2], [1, 3]]), (4,), (0,), (4,))
        is None
    )

    shapes = [(6,), (2, 4), (4, 6), (2, 3, 4), (3, 2, 5), (2, 2, 3, 2)]
    for shape in shapes:
        for _ in range(80):
            ch_off = tuple(rng.randrange(0, d) for d in shape)
            ch_shape = tuple(rng.randint(1, d - o) for d, o in zip(shape, ch_off))
            ivs = _random_intervals(rng, shape, ch_off, ch_shape)
            arr = np.array(ivs, dtype=np.int64).reshape(-1, 2)
            got = db._intervals_chunk_local_run(arr, shape, ch_off, ch_shape)
            want = _brute_local_run(ivs, shape, ch_off, ch_shape)
            assert got == want, (shape, ch_off, ch_shape, ivs, got, want)


def test_intervals_chunk_local_run_handles_billion_element_shape():
    gshape = (36, 19456, 2560)  # 1,793,064,960 elems (Qwen3-4B stacked fc1)
    numel = prod(gshape)
    got = db._intervals_chunk_local_run(
        np.array([[0, numel]], dtype=np.int64), gshape, (0, 0, 0), gshape
    )
    assert got == (0, numel)
    half = 18 * 19456 * 2560
    assert db._intervals_chunk_local_run(
        np.array([[half, numel]], dtype=np.int64), gshape, (0, 0, 0), gshape
    ) == (half, numel - half)
    assert (
        db._intervals_chunk_local_run(
            np.array([[0, 1280], [2560, 3840]], dtype=np.int64),
            gshape,
            (0, 0, 0),
            gshape,
        )
        is None
    )


def test_raw_payload_bases_streams_zip_headers_and_skips_bytes_metadata(
    tmp_path, monkeypatch
):
    from torch.distributed.checkpoint import save as dcp_save

    big = torch.arange(1 << 20, dtype=torch.float32)  # 4 MiB payload
    dcp_save(
        {"weight": big, "layer._extra_state": io.BytesIO(b"opaque-pickle-bytes")},
        checkpoint_id=str(tmp_path),
        no_dist=True,
    )

    bytes_read = 0
    orig_read = db._FileSlice.read

    def counting_read(self, size: int = -1) -> bytes:
        nonlocal bytes_read
        data = orig_read(self, size)
        bytes_read += len(data)
        return data

    monkeypatch.setattr(db._FileSlice, "read", counting_read)
    bases = db._raw_payload_bases(str(tmp_path))

    assert "weight" in bases
    assert "layer._extra_state" not in bases
    # Header parsing must read only zip metadata, nowhere near the 4 MiB payload.
    assert bytes_read < 65536, bytes_read

    rel, base, nbytes, *_ = bases["weight"][0]
    want = big.view(torch.uint8).numpy().tobytes()
    assert nbytes == len(want)
    with open(tmp_path / rel, "rb") as fh:
        fh.seek(base)
        assert fh.read(nbytes) == want


def test_dcp_accessor_zero_copy_multi_interval_unaligned_and_release(tmp_path):
    from torch.distributed.checkpoint import save as dcp_save

    # 2-rank column shard (axis=1) forces multiple disjoint intervals per slot.
    world = 2
    p = ParallelConfig(tp=world, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    t_col = torch.arange(16, dtype=torch.int32).reshape(4, 4)
    t_rep = torch.tensor([1.0, -2.5, 3.25, 0.5], dtype=torch.bfloat16)
    nd_col = gb.NamedDTensor(
        "col",
        gb.NaiveDTensor(
            gb.GlobalTensorMeta([4, 4], "I32", 4),
            [gb.Replicate(), gb.Replicate(), gb.Shard(1)],
            mesh,
        ),
    )
    nd_rep = gb.NamedDTensor(
        "rep",
        gb.NaiveDTensor(
            gb.GlobalTensorMeta([4], "BF16", 2),
            [gb.Replicate(), gb.Replicate(), gb.Replicate()],
            mesh,
        ),
    )
    table = gb.DTensorTable([nd_col, nd_rep])
    dcp_save({"col": t_col, "rep": t_rep}, checkpoint_id=str(tmp_path), no_dist=True)

    st = storage_table(table, p, "mirror")
    lay = layout_builder("single", st, p, "distcp", world)
    idx = build_payload_index(st, lay)
    session = db.DcpLoadSession(0, str(tmp_path), st, lay, idx)
    acc_res = session.init_data_accessor()
    assert type(acc_res) is gb.Ok
    acc = acc_res.value
    assert acc is not None
    assert not hasattr(acc, "_owned")

    # Single-interval read passes a zero-copy pointer inside session.full["rep"].
    rep_pos = next(pos for pos in idx.slots if pos.tensor_id == "rep")
    rep_path, rep_slot = idx.slots[rep_pos]
    seen: dict[str, object] = {}

    def capture(ptr: int, length: int):
        seen["ptr"] = ptr
        seen["data"] = ctypes.string_at(ptr, length) if length else b""
        return gb.Ok(None)

    from types import SimpleNamespace

    def srange(path: str, offset: int, size: int):
        return SimpleNamespace(
            file_path=path, contiguous_payload_offset=offset, size=size
        )

    r_rep = acc.read_to_buffer(
        srange(rep_path, rep_slot.contiguous_payload_offset, 8), capture
    )
    assert type(r_rep) is gb.Ok
    assert session.full is not None
    rep_tensor = session.full["rep"]
    assert isinstance(rep_tensor, torch.Tensor)
    assert seen["ptr"] == rep_tensor.data_ptr()
    assert seen["data"] == t_rep.view(torch.uint8).numpy().tobytes()

    # Zero-byte read succeeds without touching payload bytes.
    r_zero = acc.read_to_buffer(
        srange(rep_path, rep_slot.contiguous_payload_offset, 0), capture
    )
    assert type(r_zero) is gb.Ok
    assert seen["data"] == b""

    # Multi-interval unaligned slice crossing an axis-1 row boundary.
    col_path, col_slot = idx.slots[gb.TensorComponentPos("col", 1)]
    assert len(col_slot.intervals) == 4
    want_col = t_col[:, 2:].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    r_col = acc.read_to_buffer(
        srange(col_path, col_slot.contiguous_payload_offset + 3, 19),
        capture,
    )
    assert type(r_col) is gb.Ok
    assert seen["data"] == want_col[3:22]

    # Finish drops the materialized full tensors from both session and accessor.
    assert type(session.finish()) is gb.Ok
    assert session.full is None
    assert acc.full == {}


def test_dcp_save_assemble_disk_and_all_dtypes(tmp_path):
    dtype_cases = [
        ("F16", 2, torch.float16),
        ("BF16", 2, torch.bfloat16),
        ("F32", 4, torch.float32),
        ("F64", 8, torch.float64),
        ("I8", 1, torch.int8),
        ("U8", 1, torch.uint8),
        ("I32", 4, torch.int32),
        ("I64", 8, torch.int64),
        ("BOOL", 1, torch.bool),
    ]
    p1 = ParallelConfig(1, 1, 1)
    m1 = compute_mesh(p1, 0)
    r1 = gb.Replicate()
    nds = [
        gb.NamedDTensor(
            f"t_{name}",
            gb.NaiveDTensor(gb.GlobalTensorMeta([2, 3], name, isz), [r1, r1, r1], m1),
        )
        for name, isz, _ in dtype_cases
    ]
    table = gb.DTensorTable(nds)
    st = storage_table(table, p1, "mirror")
    lay = layout_builder("per_rank", st, p1, "distcp", 1)
    build_payload_index(st, lay)
    ids = [nd.global_tensor_id for nd in st.named_d_tensors]

    src = ComputeFabric(table).allocate()
    for i, (name, isz, _) in enumerate(dtype_cases):
        raw = np.arange(6 * isz, dtype=np.uint8) ^ (i + 1)
        if name == "BOOL":
            raw = (raw & 1).astype(np.uint8)
        src.buffers[0][f"t_{name}"][:] = raw

    sv_save = make_storage_view(
        ids, st, lay, str(tmp_path), FileIO(), dcp_mode="process"
    )
    assert type(gio.rank_save(0, compute_view(table, src, 0), sv_save)) is gb.Ok

    dst = ComputeFabric(table).allocate()
    sv_load = make_storage_view(ids, st, lay, str(tmp_path), FileIO())
    assert type(gio.rank_load(0, compute_view(table, dst, 0), sv_load)) is gb.Ok
    for name, _, _ in dtype_cases:
        np.testing.assert_array_equal(
            dst.buffers[0][f"t_{name}"], src.buffers[0][f"t_{name}"]
        )


def test_intervals_cover_exact_and_replicated_overlap(tmp_path):
    assert db._intervals_cover_exact([], 0) is True
    assert db._intervals_cover_exact([], 4) is False
    assert db._intervals_cover_exact([(0, 4), (0, 4)], 4) is True
    assert db._intervals_cover_exact([(2, 5), (0, 3)], 5) is True
    assert db._intervals_cover_exact([(0, 2), (3, 5)], 5) is False
    assert db._intervals_cover_exact([(0, 4)], 5) is False

    # Truncated disk slot fails before full copy.
    p1 = ParallelConfig(1, 1, 1)
    m1 = compute_mesh(p1, 0)
    r1 = gb.Replicate()
    nd = gb.NamedDTensor(
        "w", gb.NaiveDTensor(gb.GlobalTensorMeta([4], "F32", 4), [r1, r1, r1], m1)
    )
    stage = db._Stage(str(tmp_path))
    rank = next(iter(nonempty_columns(nd)))
    path = stage.path(gb.TensorComponentPos("w", rank))
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 5)
    with pytest.raises(Exception, match="expected"):
        db._assemble_tensor(nd, stage, on_disk=True)


def test_compute_fabric_cached_prefix_column_shard_roundtrip(tmp_path):
    world = 2
    p = ParallelConfig(tp=world, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    nd = gb.NamedDTensor(
        "proj",
        gb.NaiveDTensor(
            gb.GlobalTensorMeta([64, 16], "BF16", 2),
            [gb.Replicate(), gb.Replicate(), gb.Shard(1)],
            mesh,
        ),
    )
    table = gb.DTensorTable([nd])

    src = ComputeFabric(table).allocate()
    for r in range(world):
        src.buffers[r]["proj"][:] = (
            np.arange(src.buffers[r]["proj"].size) + r * 7
        ) % 251

    from tests.support.schemas import run_ranks, storage_view

    sv_save = storage_view(
        tmp_path, table, (1, 1, world), "single", "mirror", "distcp", save=True
    )
    run_ranks(world, lambda r: gio.rank_save(r, compute_view(table, src, r), sv_save))

    dst = ComputeFabric(table).allocate()
    sv_load = storage_view(tmp_path, table, (1, 1, world), "single", "mirror", "distcp")
    run_ranks(world, lambda r: gio.rank_load(r, compute_view(table, dst, r), sv_load))
    for r in range(world):
        np.testing.assert_array_equal(dst.buffers[r]["proj"], src.buffers[r]["proj"])
        assert len(dst.intervals(r, "proj")) == 64
        assert (r, "proj") in dst._prefix
