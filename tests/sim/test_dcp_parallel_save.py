"""Contract and integration tests for zero-staging parallel DCP save."""

from __future__ import annotations

import io
import os
import pickle
import zipfile
import zlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import gdtensor.builder as gb
import gdtensor.io as gio
from gdtensor_conn import _dcp_writer as dw
from gdtensor_conn import dcp_backend as db
from gdtensor_conn._dcp_direct import _validate_subarchive
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn.coord import ThreadCoordinator
from gdtensor_conn.fabric import ComputeFabric
from gdtensor_conn.formats import make_storage_view
from gdtensor_conn.iobackend import FileIO, IoTracer
from gdtensor_conn.models import (
    ParallelConfig,
    build_layout,
    compute_mesh,
    fill_pattern,
    layout_builder,
    storage_table,
)
from gdtensor_conn.runner import compute_view, load_threads, save_threads
from tests.support.schemas import run_ranks


def _all_dtypes_table(world: int = 2) -> gb.DTensorTable:
    p = ParallelConfig(tp=world, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    rep = [gb.Replicate(), gb.Replicate(), gb.Replicate()]
    row = [gb.Replicate(), gb.Replicate(), gb.Shard(0)]
    col = [gb.Replicate(), gb.Replicate(), gb.Shard(1)]
    specs = [
        ("t_bf16", [8, 6], "BF16", 2, col),
        ("t_f16", [6, 4], "F16", 2, row),
        ("t_f32", [4, 8], "F32", 4, col),
        ("t_f64", [4, 2], "F64", 8, row),
        ("t_i8", [4, 4], "I8", 1, row),
        ("t_u8", [4, 4], "U8", 1, col),
        ("t_i32", [6, 2], "I32", 4, row),
        ("t_i64", [4, 3], "I64", 8, rep),
        ("t_bool", [4, 4], "BOOL", 1, row),
        ("t_scalar", [], "F32", 4, rep),
        ("t_empty", [0, 5], "BF16", 2, rep),
    ]
    nds = [
        gb.NamedDTensor(
            name, gb.NaiveDTensor(gb.GlobalTensorMeta(shape, dt, isz), pl, mesh)
        )
        for name, shape, dt, isz, pl in specs
    ]
    return gb.DTensorTable(nds)


@pytest.mark.parametrize("layout_kind", ["per_rank", "single", "hf"])
def test_parallel_dcp_save_zero_staging_no_dcp_save_and_direct_reload(
    tmp_path, monkeypatch, layout_kind
):
    """DcpSaveSession must write genuine parallel DCP without creating a staging
    dir, without calling torch dcp_save, and reload through _dcp_direct with
    zero fallback."""
    import torch.distributed.checkpoint as dcp

    def _forbid_dcp_save(*args, **kwargs):
        raise AssertionError("torch.distributed.checkpoint.save must not be called")

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("_torch_dcp_load fallback must not be called")

    monkeypatch.setattr(dcp, "save", _forbid_dcp_save)
    monkeypatch.setattr(db, "_torch_dcp_load", _forbid_fallback)

    world = 2
    p = ParallelConfig(tp=world, dp=1, pp=1)
    ct = _all_dtypes_table(world)
    mode = "hf" if layout_kind in ("single", "hf") else "mirror"
    st = storage_table(ct, p, mode)
    lay = layout_builder(layout_kind, st, p, "distcp", hf_shards=2)
    root = str(tmp_path / f"ckpt_{layout_kind}")
    os.makedirs(root)

    src = ComputeFabric(ct).allocate(fill=fill_pattern)
    wio = FileIO(IoTracer(record_events=True))
    res, _ = save_threads(ct, st, lay, root, src, world, wio)
    assert all(type(v) is gb.Ok for v in res.values()), res

    # Zero staging directory, zero leftover .tmp files, real pwrites traced.
    assert not (tmp_path / f"ckpt_{layout_kind}" / ".gdtensor_dcp_stage").exists()
    assert not list((tmp_path / f"ckpt_{layout_kind}").glob("*.tmp"))
    assert (tmp_path / f"ckpt_{layout_kind}" / ".metadata").is_file()
    assert wio.tracer.op_counts["pwrite"] > 0

    # For per_rank layout, each rank writes only to its own .distcp.tmp file
    # and never reads back its own single-writer slots during publish.
    if layout_kind == "per_rank":
        distcp_files = sorted(
            f for f in os.listdir(root) if f.startswith("__") and f.endswith(".distcp")
        )
        assert "__0_0.distcp" in distcp_files and "__1_0.distcp" in distcp_files

    # Independent native torch.distributed.checkpoint.load decodes cleanly.
    meta = pickle.loads((tmp_path / f"ckpt_{layout_kind}" / ".metadata").read_bytes())
    torch_state = {
        fqn: torch.empty(tuple(tsm.size), dtype=tsm.properties.dtype)
        for fqn, tsm in meta.state_dict_metadata.items()
    }
    dcp.load(torch_state, checkpoint_id=root, no_dist=True)
    assert set(torch_state) == {nd.global_tensor_id for nd in ct.named_d_tensors}
    assert torch_state["t_scalar"].shape == torch.Size(())
    assert torch_state["t_empty"].shape == torch.Size((0, 5))

    # Reload via DcpLoadSession hits _dcp_direct fast path (fallback forbidden).
    dst = ComputeFabric(ct).allocate()
    res2, _ = load_threads(ct, st, lay, root, dst, world)
    assert all(type(v) is gb.Ok for v in res2.values()), res2
    for r in range(world):
        for tid in src.buffers[r]:
            np.testing.assert_array_equal(dst.buffers[r][tid], src.buffers[r][tid])


def test_save_and_load_get_file_offset_match_on_disk(tmp_path):
    """DcpSaveSession.get_file_offset returns the exact payload offset inside
    the published .distcp file, matching DcpLoadSession.get_file_offset."""
    world = 2
    p = ParallelConfig(tp=world, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    nd = gb.NamedDTensor(
        "w",
        gb.NaiveDTensor(
            gb.GlobalTensorMeta([8, 4], "BF16", 2),
            [gb.Replicate(), gb.Replicate(), gb.Shard(0)],
            mesh,
        ),
    )
    table = gb.DTensorTable([nd])
    st = storage_table(table, p, "mirror")
    lay = build_layout(st, world, "distcp", lambda t, w, _: f"__{w}_0.distcp")
    index = build_payload_index(st, lay)

    src = ComputeFabric(table).allocate(fill=fill_pattern)
    sv = make_storage_view(
        ["w"], st, lay, str(tmp_path), FileIO(), ThreadCoordinator(world)
    )

    save_offsets = {}
    orig_begin = sv.begin_save
    assert orig_begin is not None

    def _capture_begin(view, rank):
        res = orig_begin(view, rank)
        if type(res) is gb.Ok and res.value is not None:
            off = res.value.get_file_offset(gb.TensorComponentPos("w", rank))
            assert type(off) is gb.Ok and off.value is not None
            save_offsets[rank] = off.value
        return res

    from dataclasses import replace

    sv_cap = replace(sv, begin_save=_capture_begin)
    run_ranks(world, lambda r: gio.rank_save(r, compute_view(table, src, r), sv_cap))

    for r in range(world):
        load_sess = db.DcpLoadSession(r, str(tmp_path), st, lay, index)
        got = load_sess.get_file_offset(gb.TensorComponentPos("w", r))
        assert type(got) is gb.Ok and got.value is not None
        assert got.value == save_offsets[r]
        with open(tmp_path / f"__{r}_0.distcp", "rb") as fh:
            fh.seek(int(got.value))
            raw = fh.read(src.buffers[r]["w"].size)
        assert raw == src.buffers[r]["w"].tobytes()
        load_sess.finish()


def test_zip64_subarchive_geometry_and_real_decode(monkeypatch):
    """Verify >4 GiB ZIP64 spec geometry and force ZIP64 encoding on a small
    tensor so zipfile, torch.load, and _dcp_direct all validate our ZIP64 bytes."""
    # Geometry check for a real 5 GiB tensor (no 5 GiB allocation).
    big_spec = dw.build_subarchive_spec(
        "big", (0, 0), (16384, 163840), "BF16", 2
    )  # 5 GiB
    assert big_spec.nbytes == 16384 * 163840 * 2
    assert big_spec.zip64_payload is True
    assert big_spec.zip64_eocd is True
    assert len(big_spec.prefix_bytes(0x12345678)) == big_spec.prefix_len
    assert len(big_spec.suffix_bytes(0x12345678)) == big_spec.suffix_len
    assert (
        big_spec.prefix_len + big_spec.nbytes + big_spec.suffix_len
        == big_spec.total_len
    )

    # Lower _ZIP64_LIMIT temporarily to force real ZIP64 headers on a small tensor.
    monkeypatch.setattr(dw, "_ZIP64_LIMIT", 8)
    t = torch.randn(4, 6, dtype=torch.bfloat16)
    raw = t.contiguous().view(torch.uint8).numpy().tobytes()
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    spec = dw.build_subarchive_spec("small_z64", (0, 0), (4, 6), "BF16", 2)
    assert spec.zip64_payload is True and spec.zip64_eocd is True
    archive = spec.prefix_bytes(crc) + raw + spec.suffix_bytes(crc)
    assert len(archive) == spec.total_len

    # Python zipfile must validate CRC-32 and ZIP64 headers cleanly.
    with zipfile.ZipFile(io.BytesIO(archive), "r") as zf:
        assert zf.testzip() is None
        assert zf.read("archive/data/0") == raw

    # PyTorch torch.load(weights_only=True) must reconstruct exact tensor.
    loaded = torch.load(io.BytesIO(archive), weights_only=True)
    assert loaded.dtype == torch.bfloat16 and torch.equal(loaded, t)

    # _dcp_direct whitelist validator must accept our ZIP64 sub-archive.
    base = _validate_subarchive(
        io.BytesIO(archive), len(archive), 0, len(archive), "BFloat16Storage", (4, 6), 2
    )
    assert base == spec.prefix_len


def test_out_of_order_writes_and_strided_tile_write(tmp_path):
    """Out-of-order range writes fall back to file CRC-32 and still produce a
    valid torch DCP archive; non-contiguous strided tile writes match bytes."""
    import ctypes
    from types import SimpleNamespace

    p = ParallelConfig(tp=1, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    rep = [gb.Replicate(), gb.Replicate(), gb.Replicate()]
    nd = gb.NamedDTensor(
        "m", gb.NaiveDTensor(gb.GlobalTensorMeta([4, 4], "F32", 4), rep, mesh)
    )
    table = gb.DTensorTable([nd])
    lay = build_layout(table, 1, "distcp", lambda t, w, _: "__0_0.distcp")
    index = build_payload_index(table, lay)

    session = db.DcpSaveSession(0, str(tmp_path), table, lay, index, io=FileIO())
    acc = session.init_data_accessor().value
    assert acc is not None

    expected = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    raw = expected.view(torch.uint8).numpy().tobytes()
    # Write second half BEFORE first half to exercise non-sequential CRC path.
    for off, chunk in ((32, raw[32:]), (0, raw[:32])):
        rng = SimpleNamespace(
            file_path="__0_0.distcp", contiguous_payload_offset=off, size=len(chunk)
        )

        def _give(ptr: int, length: int, data=chunk):
            ctypes.memmove(ptr, data, length)
            return gb.Ok(None)

        assert type(acc.write_from_buffer(rng, _give)) is gb.Ok
    assert type(session.commit()) is gb.Ok

    from torch.distributed.checkpoint import load as dcp_load

    out = {"m": torch.empty(4, 4, dtype=torch.float32)}
    dcp_load(out, checkpoint_id=str(tmp_path), no_dist=True)
    assert torch.equal(out["m"], expected)

    # Also exercise non-contiguous _write_strided_from_buffer directly.
    root2 = tmp_path / "strided"
    root2.mkdir()
    session2 = db.DcpSaveSession(0, str(root2), table, lay, index, io=FileIO())
    acc2 = session2.init_data_accessor().value
    assert acc2 is not None
    # Write even columns (bytes 0..8 of each 16B row), then odd columns (8..16).
    rows = expected.view(torch.uint8).numpy().reshape(4, 16)
    left = np.ascontiguousarray(rows[:, :8]).tobytes()
    right = np.ascontiguousarray(rows[:, 8:]).tobytes()
    r1 = acc2._write_strided_from_buffer("__0_0.distcp", 0, 8, (4,), (16,), left)
    r2 = acc2._write_strided_from_buffer("__0_0.distcp", 8, 8, (4,), (16,), right)
    assert type(r1) is gb.Ok and type(r2) is gb.Ok
    assert type(session2.commit()) is gb.Ok

    out2 = {"m": torch.empty(4, 4, dtype=torch.float32)}
    dcp_load(out2, checkpoint_id=str(root2), no_dist=True)
    assert torch.equal(out2["m"], expected)


def test_multirank_abort_cleans_tmp_and_never_publishes_metadata(tmp_path):
    """If rank 1 aborts instead of committing, rank 0 must get Err, clean up
    its .tmp file, and leave no .metadata."""
    world = 2
    p = ParallelConfig(tp=world, dp=1, pp=1)
    mesh = compute_mesh(p, 0)
    nd = gb.NamedDTensor(
        "w",
        gb.NaiveDTensor(
            gb.GlobalTensorMeta([4, 4], "F32", 4),
            [gb.Replicate(), gb.Replicate(), gb.Shard(0)],
            mesh,
        ),
    )
    table = gb.DTensorTable([nd])
    lay = build_layout(table, world, "distcp", lambda t, w, _: f"__{w}_0.distcp")
    index = build_payload_index(table, lay)
    coord = ThreadCoordinator(world)
    io_backend = FileIO()

    from concurrent.futures import ThreadPoolExecutor

    def _worker(rank):
        sess = db.DcpSaveSession(
            rank, str(tmp_path), table, lay, index, io=io_backend, coord=coord
        )
        if rank == 1:
            return sess.abort()
        acc = sess.init_data_accessor().value
        assert acc is not None
        slot = index.slots[gb.TensorComponentPos("w", 0)][1]
        acc._write_strided_from_buffer(
            "__0_0.distcp", 0, slot.nbytes, (1,), (slot.nbytes,), b"\x55" * slot.nbytes
        )
        return sess.commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        res0, res1 = list(pool.map(_worker, (0, 1)))
    assert type(res1) is gb.Ok
    assert type(res0) is gb.Err
    assert not (tmp_path / ".metadata").exists()
    assert not list(tmp_path.glob("*.tmp"))
