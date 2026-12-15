"""Physical model (design B.2.2.2 / B.2.2.3) and payload maps (internal).

Terms:
* cell (t, w): slot of tensor row ``t`` (DTensorTable order) and content
  column ``w`` (global rank). It is non-empty when ``w`` is on the tensor's
  SingleTensorStorageMesh and the column owns > 0 elements.
* A file payload is the concatenation of its non-empty cells, ordered by
  tensor row (header order), then by column. Empty cells use 0 bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._strided import Box
from .builder_mixin import field_hash, make_builder_mixin
from .dtensor import (
    DTensorTable,
    global_tensor_meta_of,
    box_to_intervals,
    itemsize_of,
    order_of,
    storage_columns,
)
from .mesh import is_multi_tensors_storage_mesh, storage_mesh_cells
from .result import catch, invalid, not_found


def _cc(self):
    from .constraints import check_constraints

    return check_constraints(self)


ContainerFormat = str  # "safetensors" / "distcp"

TensorComponentPosBuilderMixin = make_builder_mixin(
    "TensorComponentPos", [("tensor_id", "scalar"), ("rank", "scalar")]
)
DisjointStorageMeshListBuilderMixin = make_builder_mixin(
    "DisjointStorageMeshList",
    [("disjoint_storage_mesh_list", "list"), ("tensor_ids", "list")],
)
PhysicalLayoutTableBuilderMixin = make_builder_mixin(
    "PhysicalLayoutTable",
    [
        ("container_format", "scalar"),
        ("tensor_entries", "dict"),
        ("file_paths", "dict"),
    ],
)


_CPP_POS_MOD = None
_CPP_POS_CHECKED = False


def _pos_hash(self) -> int:
    global _CPP_POS_MOD, _CPP_POS_CHECKED
    if not _CPP_POS_CHECKED:
        from .._native import get_cpp

        _CPP_POS_MOD = get_cpp()
        _CPP_POS_CHECKED = True
    if _CPP_POS_MOD is not None:
        return _CPP_POS_MOD.fast_pos_hash(self)
    return field_hash(self)


@dataclass(eq=True)
class TensorComponentPos(TensorComponentPosBuilderMixin):
    tensor_id: str = ""
    rank: int = 0
    __hash__ = _pos_hash

    def check_constraints(self):
        return _cc(self)


def pos_key(pos: TensorComponentPos) -> Tuple[str, int]:
    return (pos.tensor_id, pos.rank)


@dataclass(eq=True)
class DisjointStorageMeshList(DisjointStorageMeshListBuilderMixin):
    disjoint_storage_mesh_list: List[Any] = field(default_factory=list)
    tensor_ids: List[str] = field(default_factory=list)
    __hash__ = field_hash

    def __post_init__(self) -> None:
        self.disjoint_storage_mesh_list = list(self.disjoint_storage_mesh_list)
        self.tensor_ids = list(self.tensor_ids)

    def check_constraints(self):
        return _cc(self)


def _validate_label_values(labels):
    if any(not isinstance(label, str) or not label for label in labels):
        raise invalid("tensor_ids", "labels must be non-empty strings")


def _labeled_mesh_cells(lst):
    by_mesh, rows = [], set()
    for mesh in lst.disjoint_storage_mesh_list:
        if not is_multi_tensors_storage_mesh(mesh):
            raise invalid(
                "disjoint_storage_mesh_list", "list holds MultiTensorsStorageMesh only"
            )
        cells = storage_mesh_cells(mesh)
        by_mesh.append(cells)
        rows.update(t for t, _ in cells)
    for t in rows:
        if t >= len(lst.tensor_ids):
            raise invalid("tensor_ids", f"row {t} has no label")
    _validate_label_values(lst.tensor_ids)
    if len(set(lst.tensor_ids)) != len(lst.tensor_ids):
        raise invalid("tensor_ids", "labels must be unique")
    return by_mesh


def disjoint_cells(by_mesh):
    out: set = set()
    for cells in by_mesh:
        if out & cells:
            raise invalid(
                "disjoint_storage_mesh_list", "meshes inside one list overlap"
            )
        out.update(cells)
    return out


def list_cells(lst: DisjointStorageMeshList) -> List[Tuple[int, int]]:
    """Sorted (row, column) cells of a list; meshes must be multi-tensor and disjoint."""
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        res = cpp.list_cells(lst)
        if res is not NotImplemented:
            return res
    return sorted(disjoint_cells(_labeled_mesh_cells(lst)))


def leader_from_cell(lst: DisjointStorageMeshList, cell) -> TensorComponentPos:
    if cell is None:
        raise invalid(
            "disjoint_storage_meshes", "empty DisjointStorageMeshList has no leader"
        )
    t, w = cell
    if t >= len(lst.tensor_ids):
        raise invalid(
            "tensor_ids",
            f"row {t} has no tensor_ids label (got {len(lst.tensor_ids)})",
        )
    return TensorComponentPos(lst.tensor_ids[t], w)


def leader_tensor_component_pos_of(
    disjoint_storage_meshes: DisjointStorageMeshList,
) -> TensorComponentPos:
    """Canonical key: the smallest (row, column) cell in table order."""
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        res = cpp.leader_pos(disjoint_storage_meshes)
        if res is not NotImplemented:
            return res
    cells = disjoint_cells(_labeled_mesh_cells(disjoint_storage_meshes))
    return leader_from_cell(disjoint_storage_meshes, min(cells, default=None))


@dataclass(eq=True)
class PhysicalLayoutTable(PhysicalLayoutTableBuilderMixin):
    container_format: ContainerFormat = ""
    tensor_entries: Dict[TensorComponentPos, DisjointStorageMeshList] = field(
        default_factory=dict
    )
    file_paths: Dict[TensorComponentPos, str] = field(default_factory=dict)
    __hash__ = field_hash

    def check_constraints(self):
        return _cc(self)


@catch
def file_path_of(
    physical_layout: PhysicalLayoutTable,
    pos: TensorComponentPos,
) -> str:
    """tensor_entries[pos] -> list -> that list's unique file path.

    A standalone lookup reads the current layout and honors the first
    value-equal file key even before the layout has been validated.
    """
    lst = physical_layout.tensor_entries.get(pos)
    if lst is None:
        raise not_found(
            "tensor_entries", pos_key(pos), f"{pos_key(pos)} has no physical file"
        )
    for key, path in physical_layout.file_paths.items():
        entry = physical_layout.tensor_entries.get(key)
        if entry is lst or entry == lst:
            return path
    raise not_found("file_paths", pos_key(pos), f"{pos_key(pos)} list has no file path")


# ------------------------------------------------------------- payload maps (internal)


@dataclass(slots=True)
class SlotPayload:
    pos: TensorComponentPos
    tensor_order: int
    box: Box
    itemsize: int
    contiguous_payload_offset: int  # bytes, inside its file
    nbytes: int
    _intervals_cache: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def intervals(self) -> np.ndarray:
        iv = self._intervals_cache
        if iv is None:
            iv = box_to_intervals(self.box.shape, self.box.lo, self.box.hi)
            self._intervals_cache = iv
        return iv


@dataclass(slots=True)
class FilePayload:
    path: str
    leader: TensorComponentPos
    slots: List[SlotPayload] = field(default_factory=list)
    _payload_size_cache: Optional[Tuple[int, int]] = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def payload_size(self) -> int:
        cached = self._payload_size_cache
        cur_len = len(self.slots)
        if cached is not None and cached[0] == cur_len:
            return cached[1]
        total = sum(s.nbytes for s in self.slots)
        self._payload_size_cache = (cur_len, total)
        return total


@dataclass(slots=True)
class PayloadIndex:
    """Derived, deterministic view of a layout: file -> ordered slots."""

    files: Dict[str, FilePayload]
    slots: Dict[TensorComponentPos, Tuple[str, SlotPayload]]
    disjoint_tensors: set[str]
    slots_by_tensor: dict[str, list[TensorComponentPos]]


_ListGroup = Tuple[DisjointStorageMeshList, List[TensorComponentPos]]


def grouped_lists(layout: PhysicalLayoutTable) -> List[_ListGroup]:
    """Physical lists of a layout with the positions that point at each.

    Lists group by value, so equal but distinct lists (a deep copy) are one
    physical file. Entries normally share one list object per file, and
    hashing a list walks every mesh in it. Each distinct object is therefore
    hashed once per call: an identity map sends later entries of the same
    object straight to its group.

    The identity map lives only for this call. Builders are mutable, so no
    hash is kept on a list or across calls; nothing here can mutate a list
    while the call runs.
    """
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        return cpp.grouped_lists(layout)
    by_identity: Dict[int, _ListGroup] = {}
    by_value: Dict[DisjointStorageMeshList, _ListGroup] = {}
    for pos, lst in layout.tensor_entries.items():
        group = by_identity.get(id(lst))
        if group is None:
            _validate_label_values(lst.tensor_ids)
            group = by_value.setdefault(lst, (lst, []))
            by_identity[id(lst)] = group
        group[1].append(pos)
    return list(by_value.values())


def unique_lists(
    layout: PhysicalLayoutTable,
    table: DTensorTable,
) -> Dict[TensorComponentPos, DisjointStorageMeshList]:
    """leader -> list, ordered by (DTensorTable header row, rank).

    Entries pointing at value-equal lists (deepcopy) are the same physical file.
    The leader of a list is its smallest actual ``tensor_entries`` key once
    keys are ordered by DTensorTable header row of their tensor_id, then by
    rank. This is independent of dict insertion order or file row order.
    """
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        return cpp.unique_lists(layout, table)
    id_to_order: Dict[str, int] = {}
    for i, nd in enumerate(table.named_d_tensors):
        id_to_order.setdefault(nd.global_tensor_id, i)
    leaders: Dict[TensorComponentPos, DisjointStorageMeshList] = {}
    for lst, positions in grouped_lists(layout):
        leader = min(
            positions,
            key=lambda p: (
                id_to_order[p.tensor_id]
                if p.tensor_id in id_to_order
                else order_of(table, p.tensor_id),
                p.rank,
            ),
        )
        if leader in leaders and leaders[leader] != lst:
            raise invalid("tensor_entries", "different physical lists share a leader")
        leaders[leader] = lst
    return dict(sorted(leaders.items(), key=lambda kv: pos_key(kv[0])))


def _nonempty_cells(lst, columns):
    for tensor, rank in list_cells(lst):
        owned = columns[tensor].get(rank)
        if owned is not None:
            yield tensor, rank, owned


def grouped_file_paths(layout: PhysicalLayoutTable):
    """Index the first file key for each value-equal physical list."""
    paths, seen = {}, set()
    for pos, path in layout.file_paths.items():
        lst = layout.tensor_entries.get(pos)
        key = id(lst)
        if key in seen:
            continue
        if lst is not None:
            _validate_label_values(lst.tensor_ids)
        paths.setdefault(lst, (pos, path))
        seen.add(key)
    return paths


def _path_record(paths, lst):
    record = paths.get(lst)
    if record is not None:
        return record
    raise not_found("file_paths", "leader", "physical list has no file path")


def _py_storage_columns_and_itemsize(nd):
    cols, disjoint = storage_columns(nd)
    return cols, disjoint, itemsize_of(global_tensor_meta_of(nd))


def build_payload_index(
    table: DTensorTable, layout: PhysicalLayoutTable
) -> PayloadIndex:
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        return cpp.build_payload_index(
            table,
            layout,
            SlotPayload,
            FilePayload,
            PayloadIndex,
            _py_storage_columns_and_itemsize,
            list_cells,
        )
    files: Dict[str, FilePayload] = {}
    slots: Dict[TensorComponentPos, Tuple[str, SlotPayload]] = {}
    geometry = [storage_columns(nd) for nd in table.named_d_tensors]
    cols_by_row = [columns for columns, _ in geometry]
    disjoint_tensors = {
        nd.global_tensor_id
        for nd, (_, disjoint) in zip(table.named_d_tensors, geometry)
        if disjoint
    }
    table_ids = [n.global_tensor_id for n in table.named_d_tensors]
    if len(set(table_ids)) != len(table_ids):
        # Repeated names can mix storage geometry from different rows.
        disjoint_tensors.clear()
    checked_labels = set()
    for lst in layout.tensor_entries.values():
        labels_id = id(lst.tensor_ids)
        if labels_id in checked_labels:
            continue
        checked_labels.add(labels_id)
        _validate_label_values(lst.tensor_ids)
        if list(lst.tensor_ids) != table_ids:
            raise invalid("tensor_ids", "labels order != DTensorTable header order")
    lists = unique_lists(layout, table)
    paths = grouped_file_paths(layout)
    records = [
        (leader, lst, *_path_record(paths, lst)) for leader, lst in lists.items()
    ]
    entry_matches = {}
    for leader, lst, fp_key, path in sorted(records, key=lambda record: record[3]):
        if fp_key != leader:
            raise invalid(
                "file_paths",
                f"file_paths key {pos_key(fp_key)} is not the leader {pos_key(leader)}",
            )
        fp = FilePayload(path=path, leader=leader)
        off = 0
        for t, w, owned in _nonempty_cells(lst, cols_by_row):
            nd = table.named_d_tensors[t]
            pos = TensorComponentPos(nd.global_tensor_id, w)
            _check_slot_entry(layout, pos, lst, slots, entry_matches)
            itemsize = itemsize_of(global_tensor_meta_of(nd))
            sp = SlotPayload(pos, t, owned, itemsize, off, owned.numel * itemsize)
            off += sp.nbytes
            fp.slots.append(sp)
            slots[pos] = (path, sp)
        if path in files:
            raise invalid("file_paths", f"two lists map to one path {path}")
        files[path] = fp
    by_tensor: dict[str, list[TensorComponentPos]] = {}
    for pos in sorted(slots, key=lambda pos: pos.rank):
        by_tensor.setdefault(pos.tensor_id, []).append(pos)
    return PayloadIndex(files, slots, disjoint_tensors, by_tensor)


def _check_slot_entry(layout, pos, meshes, slots, entry_matches):
    entry = layout.tensor_entries.get(pos)
    if not _entry_matches(entry, meshes, entry_matches):
        raise invalid(
            "tensor_entries", f"nonempty slot {pos_key(pos)} has no matching entry"
        )
    if pos in slots:
        raise invalid(
            "tensor_entries", f"nonempty slot {pos_key(pos)} is covered twice"
        )


def _entry_matches(entry, meshes, entry_matches):
    if entry is meshes:
        return True
    key = (id(entry), id(meshes))
    if key not in entry_matches:
        entry_matches[key] = entry == meshes
    return entry_matches[key]
