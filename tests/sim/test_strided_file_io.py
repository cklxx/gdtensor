"""Strided operations keep gaps intact, coalesce packed bytes and bound tracing."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import gdtensor.builder as gb
from gdtensor.access import _strided_method
from gdtensor_conn._geometry import Ownership
from gdtensor_conn._layout import FilePayload, PayloadIndex, SlotPayload
from gdtensor_conn.access import StorageDataAccessor
from gdtensor_conn.iobackend import FileIO, IoTracer


@pytest.mark.parametrize("record_events", [True, False])
def test_file_io_strided_resolves_one_fd_and_leaves_peer_bytes_intact(
    tmp_path, monkeypatch, record_events
):
    path = str(tmp_path / "interleaved")
    tracer = IoTracer(record_events=record_events)
    io = FileIO(tracer)
    io.create_staging(path, 32)
    get_fd, lookups = io.fds.get, []

    def get(rank, path, mode):
        lookups.append((rank, mode))
        return get_fd(rank, path, mode)

    monkeypatch.setattr(io.fds, "get", get)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(
            io._pwrite_strided, 0, path, 0, 2, (2, 4), (16, 4), memoryview(b"a" * 16)
        )
        right = pool.submit(
            io._pwrite_strided, 1, path, 2, 2, (8,), (4,), memoryview(b"b" * 16)
        )
        left.result()
        right.result()
    assert sorted(lookups) == [(0, "w"), (1, "w")]
    assert io.read_all(0, path) == b"aabb" * 8
    out = memoryview(bytearray(16))
    io._pread_strided(1, path, 2, 2, (8,), (4,), out)
    assert out.tobytes() == b"b" * 16
    assert lookups[-1:] == [(1, "r")]
    assert io.tracer.counters == {"pwrite_bytes": 32, "pread_bytes": 16}
    assert tracer.op_counts == {"pwrite": 16, "pread": 8}
    assert len(io.tracer.records) == (24 if record_events else 0)
    io.close_rank(0)
    io.close_rank(1)


def test_packed_file_io_coalesces_and_preserves_short_read_error(tmp_path):
    io = FileIO()
    path = str(tmp_path / "packed")
    data = bytearray(range(24))
    io._pwrite_strided(0, path, 3, 2, (2, 6), (12, 2), memoryview(data))
    assert [(event.offset, event.size) for event in io.tracer.records] == [(3, 24)]
    out = memoryview(bytearray(24))
    io._pread_strided(0, path, 3, 2, (12,), (2,), out)
    assert out.tobytes() == data
    assert [(event.offset, event.size) for event in io.tracer.records] == [
        (3, 24),
        (3, 24),
    ]
    with pytest.raises(OSError, match="short read .*: 23 of 24 bytes"):
        io._pread_strided(0, path, 4, 24, (), (), out)
    assert io.tracer.counters["pread_bytes"] == 47
    io.close_rank(0)


def test_storage_tile_cannot_cross_slots_even_if_file_has_room(tmp_path):
    geometry = Ownership(((8,), (0,), (8,)))
    positions = [gb.TensorComponentPos(f"x{i}", 0) for i in range(2)]
    slots = [SlotPayload(pos, i, geometry, 1, i * 8) for i, pos in enumerate(positions)]
    fp = FilePayload("f", positions[0], slots, [0, 8], 16)
    index = PayloadIndex({"f": fp}, {slot.pos: ("f", slot) for slot in slots})
    lookups = []

    def file_offset(pos):
        lookups.append(pos)
        return gb.Ok(16 * positions.index(pos))

    session = SimpleNamespace(
        rank=0, abspath=lambda path: str(tmp_path / path), get_file_offset=file_offset
    )
    io = FileIO()
    storage = StorageDataAccessor(index, io, session)
    data = memoryview(bytearray(b"abcd"))
    assert storage._write_strided_from_buffer("f", 4, 2, (2,), (2,), data) == gb.Ok(
        None
    )
    assert lookups == positions[:1]
    for call in (storage._write_strided_from_buffer, storage._read_strided_to_buffer):
        result = call("f", 4, 2, (2,), (4,), data)
        assert isinstance(result, gb.Err)
        assert isinstance(result.value, gb.InvalidArgumentError)
        assert "crosses a slot boundary" in result.value.msg
    assert lookups == positions[:1]
    io.close_rank(0)


@pytest.mark.parametrize(
    "standard,fast",
    [
        ("read_to_buffer", "_read_strided_to_buffer"),
        ("write_from_buffer", "_write_strided_from_buffer"),
    ],
)
def test_strided_dispatch_respects_range_overrides(monkeypatch, standard, fast):
    def callback(*args):
        return gb.Ok(None)

    index = PayloadIndex({}, {})
    accessor = StorageDataAccessor(index, FileIO())
    assert _strided_method(accessor, fast, standard) == getattr(accessor, fast)

    subclass = type("OverriddenAccessor", (StorageDataAccessor,), {standard: callback})
    assert _strided_method(subclass(index, FileIO()), fast, standard) is None

    with monkeypatch.context() as patch:
        patch.setattr(accessor, standard, callback)
        assert _strided_method(accessor, fast, standard) is None

    monkeypatch.setattr(StorageDataAccessor, standard, callback)
    assert _strided_method(accessor, fast, standard) is None
