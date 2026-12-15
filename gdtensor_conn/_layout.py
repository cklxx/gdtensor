"""Simulation file offsets derived from public layout metadata."""

from dataclasses import dataclass, field

from gdtensor.builder import (
    InvalidArgumentError,
    NotFoundError,
    TensorComponentPos,
    global_tensor_meta_of,
    leader_tensor_component_pos_of,
)
from ._geometry import Ownership, itemsize_of, nonempty_columns, tensor_shape
from ._result import Fail, invalid, not_found


def pos_key(pos):
    return pos.tensor_id, pos.rank


@dataclass(slots=True)
class SlotPayload:
    pos: TensorComponentPos
    tensor_order: int
    ownership: Ownership
    itemsize: int
    contiguous_payload_offset: int

    @property
    def nbytes(self):
        return self.ownership.numel * self.itemsize

    @property
    def box(self):
        return self.ownership.box

    @property
    def intervals(self):
        return self.ownership.intervals


@dataclass(slots=True)
class FilePayload:
    path: str
    leader: TensorComponentPos
    slots: list = field(default_factory=list)
    starts: list = field(default_factory=list)
    size: int = 0

    @property
    def payload_size(self):
        return self.size


@dataclass(slots=True)
class PayloadIndex:
    files: dict
    slots: dict


def _file_paths_by_list(layout):
    checked_labels = set()
    for group in layout.tensor_entries.values():
        if group is None:
            continue
        labels = group.tensor_ids
        if id(labels) in checked_labels:
            continue
        if any(not isinstance(label, str) or not label for label in labels):
            raise invalid("tensor_ids", "labels must be non-empty strings")
        checked_labels.add(id(labels))
    paths = {}
    for pos, path in layout.file_paths.items():
        paths.setdefault(layout.tensor_entries.get(pos), (path, None))
    return paths


def _file_payload(layout, pos, files, paths, by_identity):
    group = layout.tensor_entries.get(pos)
    if group is None:
        raise not_found(
            "tensor_entries", pos_key(pos), f"{pos_key(pos)} has no physical file"
        )
    fp = by_identity.get(id(group))
    if fp is not None:
        return fp
    record = paths.get(group)
    if record is None:
        raise not_found(
            "file_paths", pos_key(pos), f"{pos_key(pos)} list has no file path"
        )
    path, fp = record
    if fp is None:
        leader = leader_tensor_component_pos_of(group)
        fp = files.setdefault(path, FilePayload(path, leader))
        if fp.leader != leader:
            raise invalid("file_paths", "two physical lists use one path")
        paths[group] = path, fp
    by_identity[id(group)] = fp
    return fp


def _py_conn_cols_and_itemsize(nd):
    meta = global_tensor_meta_of(nd)
    tensor_shape(meta)
    return nonempty_columns(nd), itemsize_of(meta)


def build_payload_index(table, layout):
    from gdtensor._native import bind_conn_types

    cpp = bind_conn_types(Ownership, Fail, InvalidArgumentError, NotFoundError)
    if cpp is not None:
        return cpp.conn_build_payload_index(
            table,
            layout,
            SlotPayload,
            FilePayload,
            PayloadIndex,
            leader_tensor_component_pos_of,
            _py_conn_cols_and_itemsize,
        )
    geometry = []
    for nd in table.named_d_tensors:
        meta = global_tensor_meta_of(nd)
        tensor_shape(meta)
        geometry.append((nonempty_columns(nd), itemsize_of(meta)))
    files, slots, by_identity = {}, {}, {}
    paths = _file_paths_by_list(layout)
    for order, (nd, (columns, itemsize)) in enumerate(
        zip(table.named_d_tensors, geometry)
    ):
        for rank, owned in columns.items():
            pos = TensorComponentPos(nd.global_tensor_id, rank)
            fp = _file_payload(layout, pos, files, paths, by_identity)
            slot = SlotPayload(
                pos,
                order,
                owned,
                itemsize,
                fp.payload_size,
            )
            fp.slots.append(slot)
            fp.starts.append(slot.contiguous_payload_offset)
            fp.size += slot.nbytes
            slots[pos] = fp.path, slot
    return PayloadIndex(files, slots)
