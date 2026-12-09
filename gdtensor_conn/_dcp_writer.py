"""Zero-staging parallel torch DCP archive writer.

Each rank writes its owned tensor slots directly into deterministic,
self-contained uncompressed torch-zip sub-archives inside the final
``.distcp.tmp`` file(s) — with zero intermediate staging directory, zero
rank-0 full-tensor assembly, streaming O(batch) memory, C-speed incremental
CRC-32, full ZIP64 support for >4 GiB tensors, and exact coverage checks.

The on-disk artifact is 100% genuine PyTorch DCP: readable natively by
``torch.distributed.checkpoint.load``, Megatron ``dist_checkpointing``, and
``gdtensor_conn._dcp_direct`` (direct fast path, zero fallback).
"""

from __future__ import annotations

import collections
import io
import os
import pickle
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from math import prod
from typing import Any, Dict, List, Tuple

from gdtensor.builder import (
    DTensorTable,
    TensorComponentPos,
    global_tensor_meta_of,
)

from ._dcp_direct import (
    _TORCH_DTYPE_ATTRS,
    _TORCH_STORAGE_TYPES,
    row_major_strides,
)
from ._geometry import itemsize_of, naive_of, tensor_shape
from ._layout import PayloadIndex, SlotPayload
from ._result import invalid, io_error

_ZIP64_LIMIT = 0xFFFFFFFF
_ZIP64_SENTINEL = 0xFFFFFFFF
_LFH_SIG = b"PK\x03\x04"
_CDH_SIG = b"PK\x01\x02"
_Z64_EOCD_SIG = b"PK\x06\x06"
_Z64_LOC_SIG = b"PK\x06\x07"
_EOCD_SIG = b"PK\x05\x06"
_CRC_CHUNK = 4 << 20

_BYTEORDER_NAME = b"archive/byteorder"
_BYTEORDER_DATA = b"little"
_BYTEORDER_CRC = zlib.crc32(_BYTEORDER_DATA) & 0xFFFFFFFF

_VERSION_NAME = b"archive/version"
_VERSION_DATA = b"3\n"
_VERSION_CRC = zlib.crc32(_VERSION_DATA) & 0xFFFFFFFF

_DATA_PKL_NAME = b"archive/data.pkl"
_DATA_PAYLOAD_NAME = b"archive/data/0"


class _StoragePickler(pickle.Pickler):
    def __init__(self, buf: io.BytesIO, marker: object) -> None:
        super().__init__(buf, protocol=2)
        self._marker = marker

    def persistent_id(self, obj: Any) -> Any:
        if isinstance(obj, tuple) and len(obj) == 5 and obj[0] is self._marker:
            return ("storage", obj[1], obj[2], obj[3], obj[4])
        return None


def _make_data_pkl(shape: Tuple[int, ...], dtype_name: str, numel: int) -> bytes:
    """Build a minimal protocol-2 ``_rebuild_tensor_v2`` pickle matching PyTorch
    and ``_dcp_direct._verify_tensor_pickle``."""
    import torch

    storage_name = _TORCH_STORAGE_TYPES.get(dtype_name)
    if storage_name is None:
        raise invalid("dtype", f"unsupported dtype for DCP save: {dtype_name!r}")
    storage_cls = getattr(torch, storage_name)
    strides = row_major_strides(shape)
    marker = object()

    class _TensorProxy:
        def __reduce__(self):
            return (
                torch._utils._rebuild_tensor_v2,
                (
                    (marker, storage_cls, "0", "cpu", numel),
                    0,
                    shape,
                    strides,
                    False,
                    collections.OrderedDict(),
                ),
            )

    buf = io.BytesIO()
    _StoragePickler(buf, marker).dump(_TensorProxy())
    return buf.getvalue()


def _pack_lfh(name: bytes, size: int, crc: int, zip64: bool) -> bytes:
    if zip64:
        extra = struct.pack("<HHQQ", 0x0001, 16, size, size)
        ver, csz, usz = 45, _ZIP64_SENTINEL, _ZIP64_SENTINEL
    else:
        extra = b""
        ver, csz, usz = 20, size, size
    return (
        struct.pack(
            "<4sHHHHHIIIHH",
            _LFH_SIG,
            ver,
            0,  # flags
            zipfile.ZIP_STORED,
            0,  # mod_time
            0,  # mod_date
            crc & 0xFFFFFFFF,
            csz,
            usz,
            len(name),
            len(extra),
        )
        + name
        + extra
    )


def _pack_cdh(
    name: bytes, size: int, crc: int, lfh_offset: int, zip64_size: bool
) -> bytes:
    # lfh_offset is always < 64 KiB because data/0 is the last of 4 entries,
    # whose 3 preceding metadata entries are < 1 KiB total.
    if zip64_size:
        extra = struct.pack("<HHQQ", 0x0001, 16, size, size)
        ver, csz, usz = 45, _ZIP64_SENTINEL, _ZIP64_SENTINEL
    else:
        extra = b""
        ver, csz, usz = 20, size, size
    return (
        struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            _CDH_SIG,
            ver,
            ver,
            0,  # flags
            zipfile.ZIP_STORED,
            0,  # mod_time
            0,  # mod_date
            crc & 0xFFFFFFFF,
            csz,
            usz,
            len(name),
            len(extra),
            0,  # comment len
            0,  # disk start
            0,  # internal attr
            0,  # external attr
            lfh_offset,
        )
        + name
        + extra
    )


@dataclass(frozen=True)
class SubArchiveSpec:
    """Deterministic byte layout of one torch-zip sub-archive for a tensor chunk."""

    fqn: str
    chunk_offsets: Tuple[int, ...]
    chunk_sizes: Tuple[int, ...]
    dtype_name: str
    nbytes: int
    data_pkl: bytes
    data_pkl_crc: int
    pkl_lfh_off: int
    bo_lfh_off: int
    ver_lfh_off: int
    data_lfh_off: int
    static_prefix: bytes
    prefix_len: int
    suffix_len: int
    total_len: int
    zip64_payload: bool
    zip64_eocd: bool

    def prefix_bytes(self, payload_crc: int) -> bytes:
        return self.static_prefix + _pack_lfh(
            _DATA_PAYLOAD_NAME, self.nbytes, payload_crc, self.zip64_payload
        )

    def suffix_bytes(self, payload_crc: int) -> bytes:
        cd_offset = self.prefix_len + self.nbytes
        cd = b"".join(
            (
                _pack_cdh(
                    _DATA_PKL_NAME,
                    len(self.data_pkl),
                    self.data_pkl_crc,
                    self.pkl_lfh_off,
                    False,
                ),
                _pack_cdh(
                    _BYTEORDER_NAME,
                    len(_BYTEORDER_DATA),
                    _BYTEORDER_CRC,
                    self.bo_lfh_off,
                    False,
                ),
                _pack_cdh(
                    _VERSION_NAME,
                    len(_VERSION_DATA),
                    _VERSION_CRC,
                    self.ver_lfh_off,
                    False,
                ),
                _pack_cdh(
                    _DATA_PAYLOAD_NAME,
                    self.nbytes,
                    payload_crc,
                    self.data_lfh_off,
                    self.zip64_payload,
                ),
            )
        )
        cd_size = len(cd)
        if self.zip64_eocd:
            z64_eocd_off = cd_offset + cd_size
            z64_eocd = struct.pack(
                "<4sQHHIIQQQQ",
                _Z64_EOCD_SIG,
                44,
                45,
                45,
                0,
                0,
                4,
                4,
                cd_size,
                cd_offset,
            )
            z64_loc = struct.pack("<4sIQI", _Z64_LOC_SIG, 0, z64_eocd_off, 1)
            eocd = struct.pack(
                "<4sHHHHIIH",
                _EOCD_SIG,
                0,
                0,
                4,
                4,
                min(cd_size, _ZIP64_SENTINEL),
                _ZIP64_SENTINEL if cd_offset >= _ZIP64_LIMIT else cd_offset,
                0,
            )
            return cd + z64_eocd + z64_loc + eocd
        eocd = struct.pack(
            "<4sHHHHIIH",
            _EOCD_SIG,
            0,
            0,
            4,
            4,
            cd_size,
            cd_offset,
            0,
        )
        return cd + eocd


def build_subarchive_spec(
    fqn: str,
    chunk_offsets: Tuple[int, ...],
    chunk_sizes: Tuple[int, ...],
    dtype_name: str,
    itemsize: int,
) -> SubArchiveSpec:
    numel = prod(chunk_sizes)
    nbytes = numel * itemsize
    data_pkl = _make_data_pkl(chunk_sizes, dtype_name, numel)
    data_pkl_crc = zlib.crc32(data_pkl) & 0xFFFFFFFF

    pkl_part = _pack_lfh(_DATA_PKL_NAME, len(data_pkl), data_pkl_crc, False) + data_pkl
    bo_part = (
        _pack_lfh(_BYTEORDER_NAME, len(_BYTEORDER_DATA), _BYTEORDER_CRC, False)
        + _BYTEORDER_DATA
    )
    ver_part = (
        _pack_lfh(_VERSION_NAME, len(_VERSION_DATA), _VERSION_CRC, False)
        + _VERSION_DATA
    )
    static_prefix = pkl_part + bo_part + ver_part

    pkl_off = 0
    bo_off = len(pkl_part)
    ver_off = bo_off + len(bo_part)
    data_off = len(static_prefix)

    zip64_payload = nbytes >= _ZIP64_LIMIT
    data_lfh_len = 30 + len(_DATA_PAYLOAD_NAME) + (20 if zip64_payload else 0)
    prefix_len = data_off + data_lfh_len
    cd_offset = prefix_len + nbytes
    zip64_eocd = zip64_payload or cd_offset >= _ZIP64_LIMIT

    dummy = SubArchiveSpec(
        fqn=fqn,
        chunk_offsets=chunk_offsets,
        chunk_sizes=chunk_sizes,
        dtype_name=dtype_name,
        nbytes=nbytes,
        data_pkl=data_pkl,
        data_pkl_crc=data_pkl_crc,
        pkl_lfh_off=pkl_off,
        bo_lfh_off=bo_off,
        ver_lfh_off=ver_off,
        data_lfh_off=data_off,
        static_prefix=static_prefix,
        prefix_len=prefix_len,
        suffix_len=0,
        total_len=0,
        zip64_payload=zip64_payload,
        zip64_eocd=zip64_eocd,
    )
    suffix_len = len(dummy.suffix_bytes(0))
    return SubArchiveSpec(
        fqn=fqn,
        chunk_offsets=chunk_offsets,
        chunk_sizes=chunk_sizes,
        dtype_name=dtype_name,
        nbytes=nbytes,
        data_pkl=data_pkl,
        data_pkl_crc=data_pkl_crc,
        pkl_lfh_off=pkl_off,
        bo_lfh_off=bo_off,
        ver_lfh_off=ver_off,
        data_lfh_off=data_off,
        static_prefix=static_prefix,
        prefix_len=prefix_len,
        suffix_len=suffix_len,
        total_len=prefix_len + nbytes + suffix_len,
        zip64_payload=zip64_payload,
        zip64_eocd=zip64_eocd,
    )


@dataclass(frozen=True)
class SubArchivePlacement:
    """One torch-zip sub-archive placed inside a ``.distcp`` file."""

    rel_path: str
    sub_start: int
    payload_offset: int
    spec: SubArchiveSpec
    coalesced: bool
    primary_metadata: bool

    @property
    def payload_end(self) -> int:
        return self.payload_offset + self.spec.nbytes

    @property
    def sub_end(self) -> int:
        return self.sub_start + self.spec.total_len


@dataclass(frozen=True)
class SlotWriteBinding:
    """Maps one logical ``SlotPayload`` to its physical write target."""

    slot: SlotPayload
    rel_path: str
    archive: SubArchivePlacement
    done_idx: int
    # Non-None only for coalesced ReshapedDTensor slots whose writes scatter into
    # the shared whole-tensor sub-archive payload via slot.intervals.
    coalesced: bool


@dataclass
class FileWritePlan:
    rel_path: str
    leader_rank: int
    archives: List[SubArchivePlacement] = field(default_factory=list)
    archive_done_indices: Dict[int, List[int]] = field(default_factory=dict)
    done_count: int = 0
    total_size: int = 0

    @property
    def stage_size(self) -> int:
        return self.total_size + self.done_count


@dataclass(frozen=True)
class EmptyTensorSpec:
    fqn: str
    shape: Tuple[int, ...]
    dtype_name: str
    itemsize: int


@dataclass
class DcpWritePlan:
    files: Dict[str, FileWritePlan]
    bindings: Dict[TensorComponentPos, SlotWriteBinding]
    empty_tensors: List[EmptyTensorSpec]
    meta_leader_rank: int


def _can_use_per_slot_chunks(
    outer_shape: Tuple[int, ...],
    inner_shape: Tuple[int, ...],
    slots: List[Tuple[str, SlotPayload]],
) -> bool:
    if outer_shape == inner_shape:
        return True
    # ReshapedDTensor with a single unique full box can still be emitted directly
    # with outer_shape without cross-rank coalescing.
    unique_boxes = {(s.box[1], s.box[2]) for _, s in slots}
    if len(unique_boxes) == 1:
        lo, hi = next(iter(unique_boxes))
        if all(a == 0 for a in lo) and hi == inner_shape:
            return True
    return False


def _get_file_plan(
    files: Dict[str, FileWritePlan], index: PayloadIndex, rel_path: str
) -> FileWritePlan:
    plan = files.get(rel_path)
    if plan is None:
        fp = index.files[rel_path]
        plan = FileWritePlan(rel_path=rel_path, leader_rank=fp.leader.rank)
        files[rel_path] = plan
    return plan


def _slot_chunk_box(
    outer_shape: Tuple[int, ...], inner_shape: Tuple[int, ...], slot: SlotPayload
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    if outer_shape == inner_shape:
        lo, hi = slot.box[1], slot.box[2]
        return lo, tuple(b - a for a, b in zip(lo, hi))
    return (0,) * len(outer_shape), outer_shape


def _plan_per_slot_tensor(
    fqn: str,
    outer_shape: Tuple[int, ...],
    inner_shape: Tuple[int, ...],
    dtype_name: str,
    itemsize: int,
    tensor_slots: List[Tuple[str, SlotPayload]],
    files: Dict[str, FileWritePlan],
    bindings: Dict[TensorComponentPos, SlotWriteBinding],
    index: PayloadIndex,
) -> None:
    seen_boxes: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
    for rel_path, slot in tensor_slots:
        fp_plan = _get_file_plan(files, index, rel_path)
        chunk_offsets, chunk_sizes = _slot_chunk_box(outer_shape, inner_shape, slot)
        box_key = (chunk_offsets, chunk_sizes)
        primary = box_key not in seen_boxes
        seen_boxes.add(box_key)
        spec = build_subarchive_spec(
            fqn, chunk_offsets, chunk_sizes, dtype_name, itemsize
        )
        sub_start = fp_plan.total_size
        placement = SubArchivePlacement(
            rel_path=rel_path,
            sub_start=sub_start,
            payload_offset=sub_start + spec.prefix_len,
            spec=spec,
            coalesced=False,
            primary_metadata=primary,
        )
        arch_idx = len(fp_plan.archives)
        fp_plan.archives.append(placement)
        fp_plan.total_size += spec.total_len
        done_idx = fp_plan.done_count
        fp_plan.done_count += 1
        fp_plan.archive_done_indices.setdefault(arch_idx, []).append(done_idx)
        bindings[slot.pos] = SlotWriteBinding(
            slot=slot,
            rel_path=rel_path,
            archive=placement,
            done_idx=done_idx,
            coalesced=False,
        )


def _plan_coalesced_tensor(
    fqn: str,
    outer_shape: Tuple[int, ...],
    dtype_name: str,
    itemsize: int,
    tensor_slots: List[Tuple[str, SlotPayload]],
    files: Dict[str, FileWritePlan],
    bindings: Dict[TensorComponentPos, SlotWriteBinding],
    index: PayloadIndex,
) -> None:
    leader_rel = tensor_slots[0][0]
    fp_plan = _get_file_plan(files, index, leader_rel)
    spec = build_subarchive_spec(
        fqn, (0,) * len(outer_shape), outer_shape, dtype_name, itemsize
    )
    sub_start = fp_plan.total_size
    placement = SubArchivePlacement(
        rel_path=leader_rel,
        sub_start=sub_start,
        payload_offset=sub_start + spec.prefix_len,
        spec=spec,
        coalesced=True,
        primary_metadata=True,
    )
    arch_idx = len(fp_plan.archives)
    fp_plan.archives.append(placement)
    fp_plan.total_size += spec.total_len
    for _, slot in tensor_slots:
        done_idx = fp_plan.done_count
        fp_plan.done_count += 1
        fp_plan.archive_done_indices.setdefault(arch_idx, []).append(done_idx)
        bindings[slot.pos] = SlotWriteBinding(
            slot=slot,
            rel_path=leader_rel,
            archive=placement,
            done_idx=done_idx,
            coalesced=True,
        )


def build_dcp_write_plan(table: DTensorTable, index: PayloadIndex) -> DcpWritePlan:
    """Compute the deterministic parallel DCP layout from ``(table, index)``."""
    slots_by_tensor: Dict[int, List[Tuple[str, SlotPayload]]] = {}
    for rel_path, fp in index.files.items():
        for slot in fp.slots:
            slots_by_tensor.setdefault(slot.tensor_order, []).append((rel_path, slot))

    files: Dict[str, FileWritePlan] = {}
    bindings: Dict[TensorComponentPos, SlotWriteBinding] = {}
    empty_tensors: List[EmptyTensorSpec] = []

    for order, nd in enumerate(table.named_d_tensors):
        meta = global_tensor_meta_of(nd)
        outer_shape = tensor_shape(meta)
        itemsize = itemsize_of(meta)
        fqn = nd.global_tensor_id
        if prod(outer_shape) == 0:
            empty_tensors.append(
                EmptyTensorSpec(fqn, outer_shape, meta.dtype, itemsize)
            )
            continue
        tensor_slots = slots_by_tensor.get(order, [])
        if not tensor_slots:
            continue
        inner_shape = tensor_shape(naive_of(nd).global_tensor_meta)
        if _can_use_per_slot_chunks(outer_shape, inner_shape, tensor_slots):
            _plan_per_slot_tensor(
                fqn,
                outer_shape,
                inner_shape,
                meta.dtype,
                itemsize,
                tensor_slots,
                files,
                bindings,
                index,
            )
        else:
            _plan_coalesced_tensor(
                fqn,
                outer_shape,
                meta.dtype,
                itemsize,
                tensor_slots,
                files,
                bindings,
                index,
            )

    leaders = sorted(fp.leader_rank for fp in files.values())
    meta_leader_rank = leaders[0] if leaders else 0
    return DcpWritePlan(
        files=files,
        bindings=bindings,
        empty_tensors=empty_tensors,
        meta_leader_rank=meta_leader_rank,
    )


def _intervals_cover_bytes(intervals: List[Tuple[int, int]], expected: int) -> bool:
    if not intervals:
        return False
    reach = 0
    for lo, hi in sorted(intervals):
        if lo < 0 or hi > expected or lo > reach:
            return False
        reach = max(reach, hi)
    return reach == expected


class SlotTracker:
    """Tracks byte coverage and streaming CRC-32 for one written slot."""

    __slots__ = ("sequential", "seq_cursor", "crc", "intervals")

    def __init__(self) -> None:
        self.sequential = True
        self.seq_cursor = 0
        self.crc = 0
        self.intervals: List[Tuple[int, int]] = []

    def _record_nonseq(self, rel: int, n: int) -> None:
        if self.sequential and self.seq_cursor > 0:
            self.intervals.append((0, self.seq_cursor))
        self.sequential = False
        self.intervals.append((rel, rel + n))

    def record(self, rel: int, data: bytes | bytearray | memoryview) -> None:
        n = len(data)
        if n == 0:
            return
        if self.sequential and rel == self.seq_cursor:
            self.crc = zlib.crc32(data, self.crc)
            self.seq_cursor += n
            return
        self._record_nonseq(rel, n)

    def is_complete(self, expected_nbytes: int) -> bool:
        if expected_nbytes == 0:
            return True
        if self.sequential:
            return self.seq_cursor == expected_nbytes
        return _intervals_cover_bytes(self.intervals, expected_nbytes)


def _read_crc_chunks(handle, path: str, nbytes: int) -> int:
    crc = 0
    remaining = nbytes
    while remaining > 0:
        chunk = handle.read(min(_CRC_CHUNK, remaining))
        if not chunk:
            raise io_error(
                "commit",
                f"unexpected EOF computing CRC-32 ({nbytes - remaining}/{nbytes} B)",
                path,
            )
        crc = zlib.crc32(chunk, crc)
        remaining -= len(chunk)
    return crc & 0xFFFFFFFF


def stream_file_crc32(path: str, offset: int, nbytes: int) -> int:
    with open(path, "rb") as handle:
        handle.seek(offset)
        return _read_crc_chunks(handle, path, nbytes)


def _primary_archives_by_fqn(
    plan: DcpWritePlan,
) -> Dict[str, List[SubArchivePlacement]]:
    out: Dict[str, List[SubArchivePlacement]] = {}
    for fp in plan.files.values():
        for arch in (a for a in fp.archives if a.primary_metadata):
            out.setdefault(arch.spec.fqn, []).append(arch)
    return out


def _publish_empty_tensors_file(
    root: str, plan: DcpWritePlan, io_backend, rank: int
) -> Dict[str, Tuple[str, int, int]]:
    if not plan.empty_tensors:
        return {}
    empty_rel = "__empty_0.distcp"
    while empty_rel in plan.files:
        empty_rel = "_" + empty_rel
    buf = bytearray()
    out: Dict[str, Tuple[str, int, int]] = {}
    for et in plan.empty_tensors:
        spec = build_subarchive_spec(
            et.fqn, (0,) * len(et.shape), et.shape, et.dtype_name, et.itemsize
        )
        off = len(buf)
        buf.extend(spec.prefix_bytes(0))
        buf.extend(spec.suffix_bytes(0))
        out[et.fqn] = (empty_rel, off, spec.total_len)
    empty_tmp = os.path.join(root, empty_rel + ".tmp")
    empty_final = os.path.join(root, empty_rel)
    io_backend.write_all(rank, empty_tmp, bytes(buf))
    io_backend.publish(empty_tmp, empty_final)
    return out


def write_dcp_metadata(
    root: str,
    table: DTensorTable,
    plan: DcpWritePlan,
    io_backend,
    rank: int,
) -> None:
    """Publish genuine PyTorch DCP ``.metadata`` (plus ``__empty_0.distcp`` if
    the table contains any 0-element tensors) atomically via ``.tmp`` rename."""
    import torch
    from torch.distributed.checkpoint.filesystem import (
        CURRENT_DCP_VERSION,
        _StorageInfo,
    )
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata,
        Metadata,
        MetadataIndex,
        StorageMeta,
        TensorProperties,
        TensorStorageMetadata,
    )

    archives_by_fqn = _primary_archives_by_fqn(plan)
    empty_storage = _publish_empty_tensors_file(root, plan, io_backend, rank)

    state_dict_metadata: Dict[str, Any] = {}
    storage_data: Dict[MetadataIndex, _StorageInfo] = {}

    for nd in table.named_d_tensors:
        fqn = nd.global_tensor_id
        meta = global_tensor_meta_of(nd)
        gshape = tensor_shape(meta)
        dt_attr = _TORCH_DTYPE_ATTRS.get(meta.dtype)
        if dt_attr is None:
            raise invalid(
                "dtype", f"unsupported dtype for DCP metadata: {meta.dtype!r}"
            )
        props = TensorProperties(dtype=getattr(torch, dt_attr))

        if prod(gshape) == 0:
            rel, off, length = empty_storage[fqn]
            zero_off = torch.Size((0,) * len(gshape))
            chunk = ChunkStorageMetadata(offsets=zero_off, sizes=torch.Size(gshape))
            state_dict_metadata[fqn] = TensorStorageMetadata(
                properties=props, size=torch.Size(gshape), chunks=[chunk]
            )
            storage_data[MetadataIndex(fqn=fqn, offset=zero_off, index=0)] = (
                _StorageInfo(rel, off, length)
            )
            continue

        placements = archives_by_fqn.get(fqn, [])
        chunks: List[ChunkStorageMetadata] = []
        for idx, arch in enumerate(placements):
            offs = torch.Size(arch.spec.chunk_offsets)
            szs = torch.Size(arch.spec.chunk_sizes)
            chunks.append(ChunkStorageMetadata(offsets=offs, sizes=szs))
            storage_data[MetadataIndex(fqn=fqn, offset=offs, index=idx)] = _StorageInfo(
                arch.rel_path, arch.sub_start, arch.spec.total_len
            )
        state_dict_metadata[fqn] = TensorStorageMetadata(
            properties=props, size=torch.Size(gshape), chunks=chunks
        )

    metadata = Metadata(
        state_dict_metadata=state_dict_metadata,
        planner_data={fqn: (fqn,) for fqn in state_dict_metadata},
        storage_data=storage_data,
        storage_meta=StorageMeta(checkpoint_id=root, save_id="gdtensor"),
        version=CURRENT_DCP_VERSION,
    )
    meta_tmp = os.path.join(root, ".metadata.tmp")
    meta_final = os.path.join(root, ".metadata")
    io_backend.write_all(rank, meta_tmp, pickle.dumps(metadata))
    io_backend.publish(meta_tmp, meta_final)


def write_empty_dcp_metadata(root: str, io_backend, rank: int) -> None:
    """Publish a valid empty torch DCP ``.metadata`` for a zero-write commit."""
    from torch.distributed.checkpoint.filesystem import CURRENT_DCP_VERSION
    from torch.distributed.checkpoint.metadata import Metadata, StorageMeta

    metadata = Metadata(
        state_dict_metadata={},
        planner_data={},
        storage_data={},
        storage_meta=StorageMeta(checkpoint_id=root, save_id="gdtensor"),
        version=CURRENT_DCP_VERSION,
    )
    meta_tmp = os.path.join(root, ".metadata.tmp")
    meta_final = os.path.join(root, ".metadata")
    io_backend.write_all(rank, meta_tmp, pickle.dumps(metadata))
    io_backend.publish(meta_tmp, meta_final)
