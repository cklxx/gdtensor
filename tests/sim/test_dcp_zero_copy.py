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
    rep_src = session.full["rep"]
    assert isinstance(rep_src, db._DirectTensorSource)
    pool = rep_src.pool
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

    # Negative range size is rejected before reading.
    r_neg = acc.read_to_buffer(
        srange(rep_path, rep_slot.contiguous_payload_offset, -1), capture
    )
    assert type(r_neg) is gb.Err

    # Finish closes opened file descriptors and drops sources from session/accessor.
    assert type(session.finish()) is gb.Ok
    assert session.full is None
    assert acc.full == {}
    assert pool._closed and not pool._handles

    # Reading after finish returns Err instead of reopening the session.
    r_after = acc.read_to_buffer(
        srange(rep_path, rep_slot.contiguous_payload_offset, 8), capture
    )
    assert type(r_after) is gb.Err
    assert session.full is None

    # Fallback tensor source still delivers a zero-copy pointer inside t_rep.
    fb_acc = db._DcpAccessor("load", idx, full={"rep": t_rep})
    r_fb = fb_acc.read_to_buffer(
        srange(rep_path, rep_slot.contiguous_payload_offset, 8), capture
    )
    assert type(r_fb) is gb.Ok
    assert seen["ptr"] == t_rep.data_ptr()
    assert seen["data"] == t_rep.view(torch.uint8).numpy().tobytes()
    fb_acc.release()
    assert fb_acc.full == {}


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
    from types import SimpleNamespace

    for r in range(world):
        np.testing.assert_array_equal(dst.buffers[r]["proj"], src.buffers[r]["proj"])
        assert len(dst.intervals(r, "proj")) == 64
        # Strided tile path bypasses per-row _locate_range/prefix; direct locate still caches it.
        assert (r, "proj") not in dst._prefix
        rng = SimpleNamespace(
            global_tensor_id="proj", global_tensor_offset=r * 8 * 2, size=16
        )
        owner, _ = dst.locate(r, rng)
        assert owner == r
        assert (r, "proj") in dst._prefix


def _single_tensor_table(fqn: str, shape: list[int], dtype: str, isz: int):
    p1 = ParallelConfig(1, 1, 1)
    m1 = compute_mesh(p1, 0)
    r1 = gb.Replicate()
    nd = gb.NamedDTensor(
        fqn, gb.NaiveDTensor(gb.GlobalTensorMeta(shape, dtype, isz), [r1, r1, r1], m1)
    )
    return gb.DTensorTable([nd]), p1


def _rewrite_first_zip(root, mutator) -> None:
    import pickle
    import zipfile

    md_path = root / ".metadata"
    md = pickle.loads(md_path.read_bytes())
    idx, sd = next(iter(md.storage_data.items()))
    arc_path = root / sd.relative_path
    old = arc_path.read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(old[sd.offset : sd.offset + sd.length])) as zin:
        with zipfile.ZipFile(buf, "w") as zout:
            mutator(zin, zout)
    new_sub = buf.getvalue()
    arc_path.write_bytes(new_sub)
    sd.offset = 0
    sd.length = len(new_sub)
    md.storage_data[idx] = sd
    md_path.write_bytes(pickle.dumps(md))


def _load_single(root, table, p1):
    st = storage_table(table, p1, "mirror")
    lay = layout_builder("per_rank", st, p1, "distcp", 1)
    ids = [nd.global_tensor_id for nd in st.named_d_tensors]
    dst = ComputeFabric(table).allocate()
    sv = make_storage_view(ids, st, lay, str(root), FileIO())
    res = gio.rank_load(0, compute_view(table, dst, 0), sv)
    return res, dst


def test_direct_reader_falls_back_on_transposed_view(tmp_path):
    from torch.distributed.checkpoint import save as dcp_save

    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    transposed = base.t()  # shape (4, 3), stride (1, 4) in archive/data.pkl
    dcp_save({"w": transposed}, checkpoint_id=str(tmp_path), no_dist=True)

    table, p1 = _single_tensor_table("w", [4, 3], "F32", 4)
    assert db.try_build_direct_sources(table, str(tmp_path)) is None

    res, dst = _load_single(tmp_path, table, p1)
    assert type(res) is gb.Ok
    want = transposed.contiguous().reshape(-1).view(torch.uint8).numpy()
    np.testing.assert_array_equal(dst.buffers[0]["w"], want)


def test_direct_reader_falls_back_on_compressed_zip(tmp_path):
    import zipfile
    from torch.distributed.checkpoint import save as dcp_save

    tensor = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    dcp_save({"w": tensor}, checkpoint_id=str(tmp_path), no_dist=True)

    def compress_all(zin, zout):
        for zi in zin.infolist():
            zout.writestr(zi.filename, zin.read(zi), compress_type=zipfile.ZIP_DEFLATED)

    _rewrite_first_zip(tmp_path, compress_all)
    table, p1 = _single_tensor_table("w", [4, 8], "F32", 4)
    assert db.try_build_direct_sources(table, str(tmp_path)) is None

    res, dst = _load_single(tmp_path, table, p1)
    assert type(res) is gb.Ok
    np.testing.assert_array_equal(
        dst.buffers[0]["w"], tensor.reshape(-1).view(torch.uint8).numpy()
    )


def test_direct_reader_whitelist_rejects_non_standard_archives(tmp_path):
    import pickle
    import shutil
    import zipfile
    from torch.distributed.checkpoint import save as dcp_save

    base_dir = tmp_path / "orig"
    dcp_save(
        {"w": torch.arange(8, dtype=torch.float32)},
        checkpoint_id=str(base_dir),
        no_dist=True,
    )
    table_f32, _ = _single_tensor_table("w", [8], "F32", 4)
    good = db.try_build_direct_sources(table_f32, str(base_dir))
    assert good is not None
    db.close_direct_sources(good)

    # Dtype mismatch (F32 on disk, BF16 requested).
    table_bf16, _ = _single_tensor_table("w", [8], "BF16", 2)
    assert db.try_build_direct_sources(table_bf16, str(base_dir)) is None

    # Big-endian byteorder marker.
    d_be = tmp_path / "be"
    shutil.copytree(base_dir, d_be)
    _rewrite_first_zip(
        d_be,
        lambda zin, zout: [
            zout.writestr(
                zi.filename,
                b"big" if zi.filename == "archive/byteorder" else zin.read(zi),
                compress_type=zipfile.ZIP_STORED,
            )
            for zi in zin.infolist()
        ],
    )
    assert db.try_build_direct_sources(table_f32, str(d_be)) is None

    # Unsupported archive format version.
    d_ver = tmp_path / "ver"
    shutil.copytree(base_dir, d_ver)
    _rewrite_first_zip(
        d_ver,
        lambda zin, zout: [
            zout.writestr(
                zi.filename,
                b"99\n" if zi.filename == "archive/version" else zin.read(zi),
                compress_type=zipfile.ZIP_STORED,
            )
            for zi in zin.infolist()
        ],
    )
    assert db.try_build_direct_sources(table_f32, str(d_ver)) is None

    # Non-whitelisted pickle global in archive/data.pkl.
    d_pkl = tmp_path / "pkl"
    shutil.copytree(base_dir, d_pkl)
    _rewrite_first_zip(
        d_pkl,
        lambda zin, zout: [
            zout.writestr(
                zi.filename,
                pickle.dumps({"custom": 1})
                if zi.filename == "archive/data.pkl"
                else zin.read(zi),
                compress_type=zipfile.ZIP_STORED,
            )
            for zi in zin.infolist()
        ],
    )
    assert db.try_build_direct_sources(table_f32, str(d_pkl)) is None

    # Path traversal relative_path.
    d_esc = tmp_path / "esc"
    shutil.copytree(base_dir, d_esc)
    md = pickle.loads((d_esc / ".metadata").read_bytes())
    for sd in md.storage_data.values():
        sd.relative_path = "../orig/__0_0.distcp"
    (d_esc / ".metadata").write_bytes(pickle.dumps(md))
    assert db.try_build_direct_sources(table_f32, str(d_esc)) is None


def test_direct_reader_partial_table_scalar_empty_grad_and_nd_box_chunks(tmp_path):
    import pickle
    from torch.distributed.checkpoint import save as dcp_save
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata,
        MetadataIndex,
        TensorStorageMetadata,
    )

    # Partial load with 0-D scalar, empty tensor, requires_grad=True, and extra keys.
    d_part = tmp_path / "part"
    t_scalar = torch.tensor(-3.75, dtype=torch.float64)
    t_grad = torch.tensor([1.5, -2.0, 4.25], dtype=torch.bfloat16, requires_grad=True)
    dcp_save(
        {
            "scalar": t_scalar,
            "grad_w": t_grad,
            "empty": torch.empty((0, 4), dtype=torch.float32),
            "unrequested": torch.ones((16,), dtype=torch.float32),
            "extra._extra_state": io.BytesIO(b"opaque"),
        },
        checkpoint_id=str(d_part),
        no_dist=True,
    )
    p1 = ParallelConfig(1, 1, 1)
    m1 = compute_mesh(p1, 0)
    r1 = gb.Replicate()
    table = gb.DTensorTable(
        [
            gb.NamedDTensor(
                "scalar",
                gb.NaiveDTensor(gb.GlobalTensorMeta([], "F64", 8), [r1, r1, r1], m1),
            ),
            gb.NamedDTensor(
                "grad_w",
                gb.NaiveDTensor(gb.GlobalTensorMeta([3], "BF16", 2), [r1, r1, r1], m1),
            ),
            gb.NamedDTensor(
                "empty",
                gb.NaiveDTensor(
                    gb.GlobalTensorMeta([0, 4], "F32", 4), [r1, r1, r1], m1
                ),
            ),
        ]
    )
    direct = db.try_build_direct_sources(table, str(d_part))
    assert direct is not None
    db.close_direct_sources(direct)
    res, dst = _load_single(d_part, table, p1)
    assert type(res) is gb.Ok
    np.testing.assert_array_equal(
        dst.buffers[0]["scalar"], t_scalar.reshape(-1).view(torch.uint8).numpy()
    )
    np.testing.assert_array_equal(
        dst.buffers[0]["grad_w"], t_grad.detach().view(torch.uint8).numpy()
    )

    # Multi-chunk 2D column-sharded (non-flat box) DCP archive + unaligned byte slice.
    full = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    d_left = tmp_path / "left"
    d_right = tmp_path / "right"
    d_box = tmp_path / "box"
    d_box.mkdir()
    dcp_save({"m": full[:, :2].contiguous()}, checkpoint_id=str(d_left), no_dist=True)
    dcp_save({"m": full[:, 2:].contiguous()}, checkpoint_id=str(d_right), no_dist=True)
    md_l = pickle.loads((d_left / ".metadata").read_bytes())
    md_r = pickle.loads((d_right / ".metadata").read_bytes())
    (d_box / "__0_0.distcp").write_bytes((d_left / "__0_0.distcp").read_bytes())
    (d_box / "__1_0.distcp").write_bytes((d_right / "__0_0.distcp").read_bytes())
    sd_l = next(iter(md_l.storage_data.values()))
    sd_r = next(iter(md_r.storage_data.values()))
    sd_l.relative_path = "__0_0.distcp"
    sd_r.relative_path = "__1_0.distcp"
    md_l.state_dict_metadata["m"] = TensorStorageMetadata(
        properties=md_l.state_dict_metadata["m"].properties,
        size=torch.Size([4, 6]),
        chunks=[
            ChunkStorageMetadata(torch.Size([0, 0]), torch.Size([4, 2])),
            ChunkStorageMetadata(torch.Size([0, 2]), torch.Size([4, 4])),
        ],
    )
    md_l.storage_data = {
        MetadataIndex("m", torch.Size([0, 0])): sd_l,
        MetadataIndex("m", torch.Size([0, 2])): sd_r,
    }
    (d_box / ".metadata").write_bytes(pickle.dumps(md_l))

    t_box, _ = _single_tensor_table("m", [4, 6], "I32", 4)
    srcs = db.try_build_direct_sources(t_box, str(d_box))
    assert srcs is not None
    src_m = srcs["m"]
    assert isinstance(src_m, db._DirectTensorSource)
    assert src_m.box_chunks and not src_m.flat_chunks
    out = bytearray(29)
    src_m.read_global_bytes(5, 29, memoryview(out))
    want = full.reshape(-1).view(torch.uint8).numpy().tobytes()
    assert bytes(out) == want[5:34]
    db.close_direct_sources(srcs)

    res_b, dst_b = _load_single(d_box, t_box, p1)
    assert type(res_b) is gb.Ok
    assert dst_b.buffers[0]["m"].tobytes() == want

    # Truncating file mid-session raises Err(GDTensorIOError).
    srcs2 = db.try_build_direct_sources(t_box, str(d_box))
    assert srcs2 is not None
    (d_box / "__0_0.distcp").write_bytes(b"")
    src2 = srcs2["m"]
    assert isinstance(src2, db._DirectTensorSource)
    with pytest.raises(Exception, match="unexpected EOF"):
        src2.read_global_bytes(0, 8, memoryview(bytearray(8)))
    db.close_direct_sources(srcs2)

    # 0-D scalar works in _raw_payload_bases (empty torch.Size([]) offset).
    bases_part = db._raw_payload_bases(str(d_part))
    assert "scalar" in bases_part and bases_part["scalar"][0][4] == ()

    # Spoofed literal tuple in data.pkl cannot forge _rebuild_tensor_v2.
    from gdtensor_conn._dcp_direct import _verify_tensor_pickle

    spoof = pickle.dumps(("tensor_v2", ("FloatStorage", "0", 8), 0, (8,), (1,)))
    assert _verify_tensor_pickle(spoof, "FloatStorage", "0", (8,)) is False

    # Absolute relative_path pointing inside root is still rejected.
    md_abs = pickle.loads((d_part / ".metadata").read_bytes())
    for sd in md_abs.storage_data.values():
        sd.relative_path = str((d_part / sd.relative_path).resolve())
    (d_part / ".metadata").write_bytes(pickle.dumps(md_abs))
    assert db.try_build_direct_sources(table, str(d_part)) is None


def _box_table(p: ParallelConfig) -> gb.DTensorTable:
    mesh = compute_mesh(p, 0)
    r = gb.Replicate()
    return gb.DTensorTable(
        [
            gb.NamedDTensor(
                "col2d",
                gb.NaiveDTensor(
                    gb.GlobalTensorMeta([8, 16], "I32", 4),
                    [r, r, gb.Shard(1)],
                    mesh,
                ),
            ),
            gb.NamedDTensor(
                "inner3d",
                gb.NaiveDTensor(
                    gb.GlobalTensorMeta([2, 6, 16], "BF16", 2),
                    [r, r, gb.Shard(2)],
                    mesh,
                ),
            ),
        ]
    )


def _run_dcp_save(root, table, p, src):
    from gdtensor_conn.runner import save_threads

    st = storage_table(table, p, "mirror")
    lay = layout_builder("per_rank", st, p, "distcp", p.world)
    res, _ = save_threads(table, st, lay, str(root), src, p.world, FileIO())
    return res, st, lay


def _run_dcp_load(root, save_st, save_lay, load_p):
    from gdtensor_conn.runner import load_threads

    load_table = _box_table(load_p)
    dst = ComputeFabric(load_table).allocate()
    res, _ = load_threads(
        load_table, save_st, save_lay, str(root), dst, load_p.world, FileIO()
    )
    return res, dst


def test_dcp_direct_read_exact_box_fast_path_and_reshard(tmp_path, monkeypatch):
    from gdtensor_conn import _dcp_direct as dd
    from gdtensor_conn import fabric as fab_mod

    def forbid_locate(*_args, **_kwargs):
        raise AssertionError("per-row ComputeFabric._locate_range must not run")

    monkeypatch.setattr(fab_mod, "_locate_range", forbid_locate)

    p4 = ParallelConfig(tp=4, dp=1, pp=1)
    t4 = _box_table(p4)
    col_full = torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16)
    in3_full = (
        torch.arange(2 * 6 * 16, dtype=torch.float32)
        .reshape(2, 6, 16)
        .to(torch.bfloat16)
    )
    src = ComputeFabric(t4).allocate()
    for r in range(4):
        c_slice = col_full[:, r * 4 : (r + 1) * 4].contiguous()
        i_slice = in3_full[:, :, r * 4 : (r + 1) * 4].contiguous()
        src.buffers[r]["col2d"][:] = c_slice.view(torch.uint8).reshape(-1).numpy()
        src.buffers[r]["inner3d"][:] = i_slice.view(torch.uint8).reshape(-1).numpy()

    res_save, st4, lay4 = _run_dcp_save(tmp_path, t4, p4, src)
    assert all(type(r) is gb.Ok for r in res_save.values()), res_save

    def forbid_box_lookup(*_args, **_kwargs):
        raise AssertionError("_box_lookup must not be called on exact-box loads")

    monkeypatch.setattr(dd, "_box_lookup", forbid_box_lookup)

    for load_tp in (4, 2, 8):
        p_load = ParallelConfig(tp=load_tp, dp=1, pp=1)
        res_load, dst = _run_dcp_load(tmp_path, st4, lay4, p_load)
        assert all(type(r) is gb.Ok for r in res_load.values()), (load_tp, res_load)
        step = 16 // load_tp
        for r in range(load_tp):
            want_c = (
                col_full[:, r * step : (r + 1) * step]
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
                .numpy()
            )
            want_i = (
                in3_full[:, :, r * step : (r + 1) * step]
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
                .numpy()
            )
            np.testing.assert_array_equal(dst.buffers[r]["col2d"], want_c)
            np.testing.assert_array_equal(dst.buffers[r]["inner3d"], want_i)


def test_dcp_direct_read_exact_box_fail_closed_and_buffered_close(tmp_path):
    p4 = ParallelConfig(tp=4, dp=1, pp=1)
    t4 = _box_table(p4)
    col_full = torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16)
    in3_full = torch.zeros((2, 6, 16), dtype=torch.bfloat16)
    src = ComputeFabric(t4).allocate()
    for r in range(4):
        c_slice = col_full[:, r * 4 : (r + 1) * 4].contiguous()
        i_slice = in3_full[:, :, r * 4 : (r + 1) * 4].contiguous()
        src.buffers[r]["col2d"][:] = c_slice.view(torch.uint8).reshape(-1).numpy()
        src.buffers[r]["inner3d"][:] = i_slice.view(torch.uint8).reshape(-1).numpy()

    res_save, _, _ = _run_dcp_save(tmp_path, t4, p4, src)
    assert all(type(r) is gb.Ok for r in res_save.values()), res_save

    srcs = db.try_build_direct_sources(t4, str(tmp_path))
    assert srcs is not None
    src_col = srcs["col2d"]
    assert isinstance(src_col, db._DirectTensorSource)
    buf = bytearray(8 * 4 * 4)

    # Mismatched gshape, unknown box bounds, zero size, and out-of-range slice fail closed.
    assert not src_col.read_exact_box(
        ((16, 8), (0, 0), (8, 4)), 0, len(buf), memoryview(buf)
    )
    assert not src_col.read_exact_box(
        ((8, 16), (0, 0), (8, 8)), 0, len(buf), memoryview(buf)
    )
    assert not src_col.read_exact_box(((8, 16), (0, 0), (8, 4)), 0, 0, memoryview(b""))
    assert not src_col.read_exact_box(
        ((8, 16), (0, 0), (8, 4)), -1, 4, memoryview(buf[:4])
    )
    assert not src_col.read_exact_box(
        ((8, 16), (0, 0), (8, 4)), 4, len(buf), memoryview(buf)
    )

    # Multi-box fallback through _read_nd uses buffered handles and closes them all.
    full_out = bytearray(col_full.numel() * 4)
    src_col.read_global_bytes(0, len(full_out), memoryview(full_out))
    want = col_full.reshape(-1).view(torch.uint8).numpy().tobytes()
    assert bytes(full_out) == want
    handles = list(src_col.pool._handles)
    assert any(isinstance(h, io.BufferedReader) for h in handles)
    db.close_direct_sources(srcs)
    assert src_col.pool._closed and not src_col.pool._handles
    assert all(h.closed for h in handles)
