"""Fault-injection contract for the zero-staging parallel DCP backend.

These lock the failure modes the design requires: a missing or partial slot
must not publish a silent checkpoint, a committed session must not leak stale
bytes to a later save, and a coordinator publish failure must surface as IO error.
"""

from __future__ import annotations

import pickle

import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace
import gdtensor.builder as gb
from gdtensor_conn._layout import build_payload_index
from gdtensor_conn.dcp_backend import DcpSaveSession
from gdtensor_conn.models import build_layout
from tests.support.schemas import tensor_schema


def _make_session(tmp_path, coord=None, rank=0):
    ct, _, _ = tensor_schema((1, 1, 1))
    layout = build_layout(ct, 1, "distcp", lambda t, w, nd: f"f{w}.distcp")
    index = build_payload_index(ct, layout)
    return (
        ct,
        layout,
        index,
        DcpSaveSession(
            rank, str(tmp_path), ct, layout, index, coord=coord, mode="thread"
        ),
    )


def _write_range(accessor, file_path: str, offset: int, payload: bytes) -> None:
    import ctypes

    rng = SimpleNamespace(
        file_path=file_path, contiguous_payload_offset=offset, size=len(payload)
    )

    def give(ptr: int, length: int):
        assert length == len(payload)
        ctypes.memmove(ptr, payload, length)
        return gb.Ok(None)

    res = accessor.write_from_buffer(rng, give)
    assert type(res) is gb.Ok, res


def test_missing_slot_raises_instead_of_silent_checkpoint(tmp_path):
    """Writing only a subset of slots must fail commit and leave no .metadata."""
    _, _, index, session = _make_session(tmp_path)
    acc = session.init_data_accessor().value
    # Write only the first slot; leave remaining slots unwritten.
    fp = next(iter(index.files.values()))
    assert len(fp.slots) >= 2
    slot0 = fp.slots[0]
    _write_range(acc, fp.path, slot0.contiguous_payload_offset, b"\x11" * slot0.nbytes)
    res = session.commit()
    assert type(res) is gb.Err, res
    assert "missing" in str(res.value).lower() or "incomplete" in str(res.value).lower()
    assert not (tmp_path / ".metadata").exists()


def test_partial_slot_raises_byte_length_mismatch(tmp_path):
    """Writing fewer bytes than a slot's size must fail commit and leave no .metadata."""
    _, _, index, session = _make_session(tmp_path)
    acc = session.init_data_accessor().value
    fp = next(iter(index.files.values()))
    slot0 = fp.slots[0]
    assert slot0.nbytes > 1
    _write_range(acc, fp.path, slot0.contiguous_payload_offset, b"\x22")
    res = session.commit()
    assert type(res) is gb.Err, res
    assert (
        "expected" in str(res.value).lower() or "incomplete" in str(res.value).lower()
    )
    assert not (tmp_path / ".metadata").exists()


def test_stage_is_cleared_after_publish_no_stale_reuse(tmp_path):
    """After a successful publish, no .tmp or staging dir remains, and a later
    incomplete save to the same root cannot reuse stale slots."""
    _, _, index, session = _make_session(tmp_path)
    acc = session.init_data_accessor().value
    for rel, fp in index.files.items():
        for slot in fp.slots:
            _write_range(
                acc, rel, slot.contiguous_payload_offset, b"\x33" * slot.nbytes
            )
    ok = session.commit()
    assert type(ok) is gb.Ok, ok
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / ".gdtensor_dcp_stage").exists()

    # A second save writing only one slot to the same root must still fail.
    _, _, index2, session2 = _make_session(tmp_path)
    acc2 = session2.init_data_accessor().value
    fp = next(iter(index2.files.values()))
    slot0 = fp.slots[0]
    _write_range(acc2, fp.path, slot0.contiguous_payload_offset, b"\x44" * slot0.nbytes)
    res = session2.commit()
    assert type(res) is gb.Err, res


def test_pickled_metadata_is_real_dcp_not_json(tmp_path):
    """Published .metadata must be the real torch DCP pickle, not our JSON doc."""
    _, _, index, session = _make_session(tmp_path)
    acc = session.init_data_accessor().value
    for rel, fp in index.files.items():
        for slot in fp.slots:
            _write_range(
                acc, rel, slot.contiguous_payload_offset, b"\x00" * slot.nbytes
            )
    assert type(session.commit()) is gb.Ok
    raw = (tmp_path / ".metadata").read_bytes()
    meta = pickle.loads(raw)
    assert hasattr(meta, "state_dict_metadata")
    assert hasattr(meta, "planner_data")
    assert not raw.startswith(b"{")


class _FailingCoord:
    """A coordinator that votes False, simulating another rank aborting."""

    def __init__(self):
        self.calls = 0

    def vote(self, ok):
        self.calls += 1
        return False


def test_publish_failure_propagates_as_io_error(tmp_path):
    """If the coordinator vote fails, commit must return Err, not silently succeed."""
    _, _, _, session = _make_session(tmp_path, coord=_FailingCoord())
    result = session.commit()
    assert type(result).__name__ == "Err", result
    assert (
        "publish" in str(result.value).lower() or "abort" in str(result.value).lower()
    )


def test_write_integrity_correct_length_but_partial_coverage_raises(tmp_path):
    """A gapped write covering the start and end of a slot but skipping the
    middle must fail commit even if total written bytes are non-zero."""
    _, _, index, session = _make_session(tmp_path)
    acc = session.init_data_accessor().value
    fp = next(iter(index.files.values()))
    slot0 = fp.slots[0]
    assert slot0.nbytes >= 16
    base = slot0.contiguous_payload_offset
    # Write first 4 bytes and last 4 bytes, leaving a hole in the middle.
    _write_range(acc, fp.path, base, b"\xaa" * 4)
    _write_range(acc, fp.path, base + slot0.nbytes - 4, b"\xbb" * 4)
    res = session.commit()
    assert type(res) is gb.Err, res
    assert (
        "incomplete" in str(res.value).lower() or "expected" in str(res.value).lower()
    )
    assert not (tmp_path / ".metadata").exists()
