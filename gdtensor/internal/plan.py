"""Plan APIs (B.1.2) and check APIs (B.1.3). Pure functions, no session.

Range selection lives here only. The executors in api.py never re-select.

Who writes what:
* plan_save   : compute -> storage. The rank writes what it owns on the
                compute mesh. Replicate dims are deduplicated: one
                coordinate writes, rotated by tensor order.
* plan_load   : storage -> compute. The rank fills every element it owns.

There is no compute->compute or storage->storage plan: a topology change is
load into a compute view, then save from it (design 9).
"""

from __future__ import annotations

import os
import threading
import weakref
from dataclasses import dataclass, field
from itertools import chain
from typing import Dict, Iterable, List, Tuple

import numpy as np

from ._metadata import MetadataSnapshot
from ._strided import COPY_BATCH_BYTES, Box, Tile, normalized_shape
from .dtensor import (
    EMPTY,
    DTensorTable,
    global_tensor_meta_of,
    itemsize_of,
    iv_intersect,
    iv_normalize,
    iv_prefix,
    iv_subtract,
    iv_total,
    named_of,
    nbytes_of,
    is_designated_writer,
    naive_of,
    order_of,
    owned_geometry,
    owned_intervals,
    participants_of,
)
from .layout import (
    PayloadIndex,
    PhysicalLayoutTable,
    TensorComponentPos,
    build_payload_index,
)
from .mesh import storage_mesh_cells
from .ranges import CopyPlan, DTensorRange, RangeFromComputeView, RangeFromStorageView
from .result import catch, check_failed, invalid, must_ok
from .views import ComputeDTensorsView, StorageDTensorsView
from .. import Result
from .products import Ok


def is_compute(r) -> bool:
    return type(r) is RangeFromComputeView


def is_storage(r) -> bool:
    return type(r) is RangeFromStorageView


# ------------------------------------------------------------------ helpers


_INDEX_CACHE: Dict[int, tuple] = {}
_INDEX_LOCK = threading.RLock()


def payload_index_of(view) -> PayloadIndex:
    """Reuse the index while the table and layout metadata are unchanged."""
    key = id(view)
    with _INDEX_LOCK:
        table, layout = view.d_tensor_table, view.physical_layout
        hit = _INDEX_CACHE.get(key)
        if hit is not None and hit[0]() is view and hit[1].matches(table, layout):
            return hit[2]
        snapshot = MetadataSnapshot.capture(table, layout)
        index = build_payload_index(table, layout)
        if snapshot is None:
            _INDEX_CACHE.pop(key, None)
        else:
            ref = weakref.ref(view, lambda _ref: _drop_payload_index(key, _ref))
            _INDEX_CACHE[key] = (ref, snapshot, index)
        return index


def _drop_payload_index(key, reference):
    with _INDEX_LOCK:
        if _INDEX_CACHE.get(key, (None,))[0] is reference:
            _INDEX_CACHE.pop(key, None)


def _reset_index_lock():
    global _INDEX_LOCK
    _INDEX_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_index_lock)


class _Side:
    """Uniform 'who owns which elements, and how to address them' for one view."""

    def __init__(self, view, index=None, rows=None) -> None:
        self.view = view
        self.table: DTensorTable = view.d_tensor_table
        self.is_storage = type(view) is StorageDTensorsView
        self._storage_by_tid = {}
        self._rows = _tensor_rows(self.table) if rows is None else rows
        if self.is_storage:
            self.index = index if index is not None else payload_index_of(view)

    def _named(self, tid: str):
        hit = self._rows.get(tid)
        if hit is not None:
            return hit[1]
        return named_of(self.table, tid)

    def storage_pieces(self, tid: str) -> List[Tuple[np.ndarray, str, int, int]]:
        """Non-empty slots with a physical file: (intervals, path, cpo, itemsize)."""
        if tid not in self._storage_by_tid:
            self._storage_by_tid[tid] = self._collect_storage_pieces(tid)
        return self._storage_by_tid[tid]

    def _collect_storage_pieces(self, tid):
        hits = (
            self.index.slots.get(TensorComponentPos(tid, rank))
            for rank in participants_of(self._named(tid), "storage")
        )
        return [_storage_piece(hit) for hit in hits if hit is not None]

    def dst_intervals(self, tid: str, rank: int):
        """Destination share of a rank: list of (intervals, address)."""
        nd = self._named(tid)
        if not self.is_storage:
            iv = owned_intervals(nd, "compute", rank)
            return (
                [(iv, ("compute", tid, itemsize_of(global_tensor_meta_of(nd))))]
                if iv.size
                else []
            )
        hit = self.index.slots.get(TensorComponentPos(tid, rank))
        if hit is None:
            return []
        path, slot = hit
        return [
            (
                slot.intervals,
                ("storage", path, slot.contiguous_payload_offset, slot.itemsize),
            )
        ]

    def src_candidates(self, tid: str, rank: int):
        """Ordered source owners: list of (intervals, address)."""
        nd = self._named(tid)
        if self.is_storage:
            return [
                (iv, ("storage", p, cpo, isz))
                for iv, p, cpo, isz in self.storage_pieces(tid)
            ]
        isz = itemsize_of(global_tensor_meta_of(nd))
        ranks = participants_of(nd, "compute")
        ranks = ([rank] if rank in ranks else []) + [r for r in ranks if r != rank]
        return [
            (owned_intervals(nd, "compute", r), ("compute", tid, isz)) for r in ranks
        ]


def _storage_piece(hit):
    path, slot = hit
    return slot.intervals, path, slot.contiguous_payload_offset, slot.itemsize


def _make_range(addr, owner_iv: np.ndarray, piece: np.ndarray) -> List[DTensorRange]:
    """Ranges for element pieces inside one owner's intervals."""
    if addr[0] == "compute":
        _, tid, isz = addr
        return [
            RangeFromComputeView(tid, int(a) * isz, int(b - a) * isz) for a, b in piece
        ]
    _, path, cpo, isz = addr
    local = iv_prefix(owner_iv, piece[:, 0])
    return [
        RangeFromStorageView(path, cpo + int(l) * isz, int(b - a) * isz)
        for l, (a, b) in zip(local, piece)
    ]


def _pair_destination(dst_iv, dst_addr, src_list):
    plan = []
    todo = iv_normalize(dst_iv.copy())
    for src_iv, src_addr in src_list:
        if todo.size == 0:
            break
        piece = iv_intersect(todo, src_iv)
        if piece.size == 0:
            continue
        srcs = _make_range(src_addr, src_iv, piece)
        dsts = _make_range(dst_addr, dst_iv, piece)
        plan.extend(zip(srcs, dsts))
        todo = iv_subtract(todo, piece)
    if todo.size:
        raise invalid(
            "src_view", f"no source covers {iv_total(todo)} destination elements"
        )
    return plan


def _pair(dst_list, src_list) -> CopyPlan:
    plan = []
    for dst_iv, dst_addr in dst_list:
        plan.extend(_pair_destination(dst_iv, dst_addr, src_list))
    return plan


def _save_pairs(tid, itemsize, piece, slot):
    slot_iv, path, offset, slot_itemsize = slot
    if len(slot_iv) == 1:
        begin = int(slot_iv[0, 0])
        return [
            (
                RangeFromComputeView(tid, lo * itemsize, (hi - lo) * itemsize),
                RangeFromStorageView(
                    path,
                    offset + (lo - begin) * slot_itemsize,
                    (hi - lo) * slot_itemsize,
                ),
            )
            for lo, hi in piece.tolist()
        ]
    srcs = _make_range(("compute", tid, itemsize), piece, piece)
    dsts = _make_range(("storage", path, offset, slot_itemsize), slot_iv, piece)
    return zip(srcs, dsts)


def _intersect_window(intervals, starts, ends, other):
    left, right = other[0, 0], other[-1, 1]
    first = ends.searchsorted(left, side="right")
    last = starts.searchsorted(right, side="left")
    window = intervals[first:last]
    if not window.size:
        return EMPTY
    if len(other) != 1:
        # Search from the shorter side; both inputs are internally disjoint,
        # so either direction emits the same sorted intersections.
        return (
            iv_intersect(other, window)
            if len(other) < len(window)
            else iv_intersect(window, other)
        )
    if window[0, 0] >= left and window[-1, 1] <= right:
        return window
    clipped = window.copy()
    clipped[0, 0] = max(left, window[0, 0])
    clipped[-1, 1] = min(right, window[-1, 1])
    return clipped


def _covered_union(intervals, starts, ends, slots):
    # Replicated storage can emit multiple copies of the same compute range.
    # Count their union for coverage, preserving every emitted copy and its order.
    union = iv_normalize(np.concatenate([slot[0] for slot in slots]))
    if len(union) == 1 and union[0, 0] <= starts[0] and union[0, 1] >= ends[-1]:
        return iv_total(intervals)
    return (
        iv_total(_intersect_window(intervals, starts, ends, union)) if union.size else 0
    )


def _fast_exact_save_hit(tid, itemsize, intervals, hit):
    path, slot = hit
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        return cpp.save_exact_pairs(
            tid,
            itemsize,
            intervals,
            path,
            slot.contiguous_payload_offset,
            slot.itemsize,
        )
    return _save_pairs(tid, itemsize, intervals, _storage_piece(hit))


def _save_pieces(tid, intervals, itemsize, storage, *, rank=None):
    if not intervals.size:
        return []
    disjoint = tid in storage.index.disjoint_tensors
    if disjoint and rank is not None:
        hit = storage.index.slots.get(TensorComponentPos(tid, rank))
        if hit is not None and np.array_equal(intervals, hit[1].intervals):
            return _fast_exact_save_hit(tid, itemsize, intervals, hit)

    plan, covered = [], 0
    starts = np.ascontiguousarray(intervals[:, 0])
    ends = np.ascontiguousarray(intervals[:, 1])
    slots = storage.storage_pieces(tid)
    for slot in slots:
        piece = _intersect_window(intervals, starts, ends, slot[0])
        if piece.size:
            plan.extend(_save_pairs(tid, itemsize, piece, slot))
            covered += iv_total(piece)
    if not disjoint and slots:
        covered = _covered_union(intervals, starts, ends, slots)
    missing = iv_total(intervals) - covered
    if missing:
        raise invalid(
            "physical_layout",
            f"{tid}: {missing} compute elements have no physical storage",
        )
    return plan


def _check_tensor_ids(a, b):
    if list(a.tensor_ids) != list(b.tensor_ids):
        raise invalid(
            "tensor_ids", f"tensor_ids differ: {a.tensor_ids} vs {b.tensor_ids}"
        )
    if any(not isinstance(tid, str) for tid in a.tensor_ids):
        raise invalid("tensor_ids", "tensor IDs must be strings")


def _check_same_tensors(a, b, a_rows=None, b_rows=None) -> None:
    if a_rows is None:
        a_rows = _tensor_rows(a.d_tensor_table)
    if b_rows is None:
        b_rows = _tensor_rows(b.d_tensor_table)
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None and cpp.check_same_tensors(a, b, a_rows, b_rows):
        return
    _check_tensor_ids(a, b)
    for tid in a.tensor_ids:
        a_named = a_rows[tid][1] if tid in a_rows else named_of(a.d_tensor_table, tid)
        b_named = b_rows[tid][1] if tid in b_rows else named_of(b.d_tensor_table, tid)
        ma = global_tensor_meta_of(a_named)
        mb = global_tensor_meta_of(b_named)
        if ma != mb:
            raise invalid(
                "global_tensor_meta",
                f"global_tensor_meta differs for {tid}: {ma} vs {mb}",
            )
    for nd in chain(a.d_tensor_table.named_d_tensors, b.d_tensor_table.named_d_tensors):
        naive = naive_of(nd)
        normalized_shape(naive.global_tensor_meta.global_shape)
        if nd.d_tensor is not naive:
            normalized_shape(global_tensor_meta_of(nd).global_shape)


# ------------------------------------------------------------------ B.1.2


def _fast_box_save(tid, rank, nd, storage, cpp):
    if tid not in storage.index.disjoint_tensors or cpp is None:
        return None
    hit = storage.index.slots.get(TensorComponentPos(tid, rank))
    if hit is None:
        return None
    box = owned_geometry(nd, "compute", rank)
    if box is None or hit[1].box != box:
        return None
    isz = itemsize_of(global_tensor_meta_of(nd))
    return cpp.save_box_exact_pairs(
        tid, isz, box, hit[0], hit[1].contiguous_payload_offset, hit[1].itemsize
    )


@catch
def d_tensors_view_rank_save_plan(
    rank: int,
    compute_view: ComputeDTensorsView,
    storage_view: StorageDTensorsView,
) -> Result[CopyPlan]:
    c_rows = _tensor_rows(compute_view.d_tensor_table)
    s_rows = _tensor_rows(storage_view.d_tensor_table)
    _check_same_tensors(compute_view, storage_view, c_rows, s_rows)
    s = _Side(storage_view, payload_index_of(storage_view), rows=s_rows)
    from ._native import bind_core_types

    cpp = bind_core_types()
    plan: CopyPlan = []
    for tid in compute_view.tensor_ids:
        order, nd = c_rows[tid]
        if not is_designated_writer(nd, rank, order):
            continue
        exact = _fast_box_save(tid, rank, nd, s, cpp)
        if exact is not None:
            plan.extend(exact)
            continue
        iv = owned_intervals(nd, "compute", rank)
        if iv.size == 0:
            continue
        isz = itemsize_of(global_tensor_meta_of(nd))
        plan.extend(_save_pieces(tid, iv, isz, s, rank=rank))
    return Ok(plan)


@catch
def d_tensors_view_rank_load_plan(
    rank: int,
    compute_view: ComputeDTensorsView,
    storage_view: StorageDTensorsView,
) -> Result[CopyPlan]:
    c_rows = _tensor_rows(compute_view.d_tensor_table)
    s_rows = _tensor_rows(storage_view.d_tensor_table)
    _check_same_tensors(compute_view, storage_view, c_rows, s_rows)
    c = _Side(compute_view, rows=c_rows)
    s = _Side(storage_view, payload_index_of(storage_view), rows=s_rows)
    plan: CopyPlan = []
    for tid in compute_view.tensor_ids:
        plan.extend(_pair(c.dst_intervals(tid, rank), s.src_candidates(tid, rank)))
    return Ok(plan)


@dataclass(frozen=True, slots=True)
class TileCopy:
    pos: TensorComponentPos
    file_path: str
    compute: Tile
    storage: Tile


@dataclass
class _CopyPlan:
    index: PayloadIndex
    transfers: list[TileCopy] = field(default_factory=list)
    legacy: CopyPlan | None = None


def _slot_positions(index, rank, tid, box):
    pos = TensorComponentPos(tid, rank)
    hit = index.slots.get(pos)
    if tid in index.disjoint_tensors and hit is not None and hit[1].box == box:
        return [pos]
    return index.slots_by_tensor.get(tid, [])


def _intersections(index, box, positions):
    for pos in positions:
        path, slot = index.slots[pos]
        piece = box.intersect(slot.box)
        if piece is not None:
            yield pos, path, slot, piece


def _tile_copy(pos, path, slot, piece):
    c_tile, s_tile = piece.byte_tiles(
        slot.box, slot.itemsize, slot.contiguous_payload_offset
    )
    return TileCopy(pos, path, c_tile, s_tile)


def _missing(tid, count, saving):
    if saving:
        raise invalid(
            "physical_layout",
            f"{tid}: {count} compute elements have no physical storage",
        )
    raise invalid("src_view", f"no source covers {count} destination elements")


def _plan_rectangular(plan, tid, box, positions, saving):
    covered, seen = 0, set()
    for pos, path, slot, piece in _intersections(plan.index, box, positions):
        first = piece not in seen
        if first:
            seen.add(piece)
            covered += piece.numel
        if first or saving:
            plan.transfers.append(_tile_copy(pos, path, slot, piece))
    if covered != box.numel:
        _missing(tid, box.numel - covered, saving)


def _tensor_rows(table):
    from ._native import bind_core_types

    cpp = bind_core_types()
    if cpp is not None:
        return cpp.tensor_rows(table)
    rows = {}
    for order, nd in enumerate(table.named_d_tensors):
        if not isinstance(nd.global_tensor_id, str):
            raise invalid("tensor_ids", "tensor IDs must be strings")
        rows.setdefault(nd.global_tensor_id, (order, nd))
    return rows


def _compatible_rows(view, rows):
    ids = view.tensor_ids
    return len(ids) == len(view.d_tensor_table.named_d_tensors) == len(rows) and (
        len(ids) == len(set(ids)) and set(ids) == rows.keys()
    )


def _compute_box(rank, order, nd, saving):
    designated = not saving or is_designated_writer(nd, rank, order)
    # Interpret ownership even for a non-writer, as the interval validator does.
    box = owned_geometry(nd, "compute", rank)
    if designated and box is not None and box.numel:
        return box
    return None


def _needs_intervals(compute, storage, c_rows, s_rows):
    if not (_compatible_rows(compute, c_rows) and _compatible_rows(storage, s_rows)):
        return True
    # Interval callbacks retain their existing behavior when logical shapes
    # have different physical axes or a single element exceeds the byte budget.
    return any(
        not 0 < itemsize_of(global_tensor_meta_of(nd)) <= COPY_BATCH_BYTES
        or naive_of(nd).global_tensor_meta.global_shape
        != naive_of(s_rows[tid][1]).global_tensor_meta.global_shape
        for tid, (_, nd) in c_rows.items()
    )


def _plan_compact(rank, compute_view, storage_view, saving):
    _check_tensor_ids(compute_view, storage_view)
    c_rows = _tensor_rows(compute_view.d_tensor_table)
    s_rows = _tensor_rows(storage_view.d_tensor_table)
    if _needs_intervals(compute_view, storage_view, c_rows, s_rows):
        planner = (
            d_tensors_view_rank_save_plan if saving else d_tensors_view_rank_load_plan
        )
        legacy = must_ok(planner(rank, compute_view, storage_view))
        return _CopyPlan(payload_index_of(storage_view), legacy=legacy)
    _check_same_tensors(compute_view, storage_view, c_rows, s_rows)
    plan = _CopyPlan(payload_index_of(storage_view))
    for tid in compute_view.tensor_ids:
        order, nd = c_rows[tid]
        box = _compute_box(rank, order, nd, saving)
        if box is not None:
            positions = _slot_positions(plan.index, rank, tid, box)
            _plan_rectangular(plan, tid, box, positions, saving)
    return plan


def _plan_save_compact(rank, compute_view, storage_view):
    return _plan_compact(rank, compute_view, storage_view, saving=True)


def _plan_load_compact(rank, compute_view, storage_view):
    return _plan_compact(rank, compute_view, storage_view, saving=False)


def _validate_tiles(rank, compute_view, plan, saving):
    copies = {}
    for copy in plan.transfers:
        copies.setdefault(copy.pos.tensor_id, []).append(copy)
    for tid, (order, nd) in _tensor_rows(compute_view.d_tensor_table).items():
        box = _compute_box(rank, order, nd, saving)
        if box is None:
            continue
        positions = _slot_positions(plan.index, rank, tid, box)
        _validate_tensor_tiles(
            plan.index, box, positions, copies.pop(tid, ()), tid, saving
        )
    if copies:
        raise check_failed(CHECK, f"compute tile on unowned tensor {sorted(copies)}")


def _validate_tensor_tiles(index, box: Box, positions, copies, tid, saving):
    # Shard placements recursively partition axis runs. Rectangular slots
    # therefore have disjoint boxes, except identical boxes from replication.
    # Each canonical intersection fits its own packed slot, and index slots
    # partition each file payload by construction.
    allowed = {
        pos: (path, slot, piece)
        for pos, path, slot, piece in _intersections(index, box, positions)
    }
    seen, covered = set(), 0
    for copy in copies:
        hit = allowed.get(copy.pos)
        if hit is None:
            raise check_failed(CHECK, f"compute {tid}: unexpected or overlapping tile")
        path, slot, piece = hit
        limit = min(
            slot.contiguous_payload_offset + slot.nbytes,
            index.files[path].payload_size,
        )
        if (
            copy.storage.base < slot.contiguous_payload_offset
            or copy.storage.end > limit
        ):
            raise check_failed(CHECK, f"storage {path}: tile outside its payload slot")
        if copy != _tile_copy(copy.pos, path, slot, piece):
            raise check_failed(
                CHECK, f"compute {tid}: tile differs from owned intersection"
            )
        if piece in seen:
            first_row = [copy.compute.base, copy.compute.base + copy.compute.width]
            raise check_failed(
                CHECK,
                f"compute {tid}: overlap {first_row} / {first_row} from replicated storage",
            )
        if saving:
            del allowed[copy.pos]
        seen.add(piece)
        covered += piece.numel
    if (saving and allowed) or covered != box.numel:
        raise check_failed(
            CHECK, f"compute {tid}: plan covers {covered} of {box.numel} elements"
        )


def _validate_compact_save(rank, compute_view, storage_view, plan):
    if plan.legacy is not None:
        validate_rank_save(rank, compute_view, storage_view, plan.legacy)
    else:
        _validate_tiles(rank, compute_view, plan, saving=True)


def _validate_compact_load(rank, compute_view, storage_view, plan):
    if plan.legacy is not None:
        validate_rank_load(rank, compute_view, storage_view, plan.legacy)
    else:
        _validate_tiles(rank, compute_view, plan, saving=False)


def _validated_load_plan(rank, compute_view, storage_view):
    if type(rank) is not int:
        raise invalid("rank", "rank must be an integer")
    plan = _plan_load_compact(rank, compute_view, storage_view)
    _validate_compact_load(rank, compute_view, storage_view, plan)
    return plan


def _load_files(plan):
    if plan.legacy is not None:
        return sorted(
            {
                src.file_path
                for src, _ in plan.legacy
                if isinstance(src, RangeFromStorageView) and src.size
            }
        )
    return sorted({copy.file_path for copy in plan.transfers if copy.storage.size})


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class PreparedRankLoad:
    """Opaque handle returned by prepare_rank_load for the current transaction."""

    _rank: int
    _plan: _CopyPlan
    _compute_ids: tuple[str, ...]
    _storage_ids: tuple[str, ...]
    _compute_metadata: MetadataSnapshot
    _storage_metadata: MetadataSnapshot

    def _resolve(self, rank, compute, storage):
        if (
            type(rank) is not int
            or rank != self._rank
            or tuple(compute.tensor_ids) != self._compute_ids
            or tuple(storage.tensor_ids) != self._storage_ids
            or not self._compute_metadata.matches(compute.d_tensor_table)
            or not self._storage_metadata.matches(
                storage.d_tensor_table, storage.physical_layout
            )
        ):
            raise invalid(
                "prepared_load", "rank or tensor metadata changed after load preflight"
            )
        return self._plan


@catch
def prepare_rank_load(
    rank: int, compute_view: ComputeDTensorsView, storage_view: StorageDTensorsView
) -> Result[tuple[list[str], PreparedRankLoad | None]]:
    """Return required files and a transaction-local plan for rank_load.

    Metadata outside the snapshot protocol keeps the ordinary replan path.
    """
    if (
        type(compute_view) is not ComputeDTensorsView
        or type(storage_view) is not StorageDTensorsView
    ):
        raise invalid(
            "views", "prepare_rank_load requires a compute view and a storage view"
        )
    compute_ids = tuple(compute_view.tensor_ids)
    storage_ids = tuple(storage_view.tensor_ids)
    compute_metadata = MetadataSnapshot.capture(compute_view.d_tensor_table)
    plan = _validated_load_plan(rank, compute_view, storage_view)
    files = _load_files(plan)
    # The index builder already captured the entire storage metadata graph.
    # Keep that exact snapshot alive for this operation, independently of
    # subsequent cache replacement or collection of the original view.
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.get(id(storage_view))
        if hit is None or hit[0]() is not storage_view or hit[2] is not plan.index:
            return Ok((files, None))
        storage_metadata = hit[1]
    if compute_metadata is None:
        return Ok((files, None))
    return Ok(
        (
            files,
            PreparedRankLoad(
                rank, plan, compute_ids, storage_ids, compute_metadata, storage_metadata
            ),
        )
    )


# ------------------------------------------------------------------ B.1.3
# Internal checks. Disjoint checks run on one rank's plan or on the union of
# all ranks' plans; storage disjointness over the union is the invariant
# that lets ranks pwrite one shared file without locks. Covering checks run
# on the union.


def _ranges(plan: CopyPlan, pred) -> List[DTensorRange]:
    return [r for pair in plan for r in pair if pred(r)]


# ------------------------------------------------- runtime validation
#
# B.1.3 check_* are callable externally, but a correct rank executor must
# also enforce the per-rank safety properties itself: aggregate/union checks
# cannot see a rank that silently copied half of its shard (another rank's
# bytes would still make the union look full). The guards below run on one
# rank's plan in rank_save / rank_load / rank_chain_load, before any session is
# opened, so a malformed plan never reaches the accessors.

CHECK = "runtime_plan_check"


def _dst_compute_pairs(plan: CopyPlan, tid: str):
    return [
        (dst.global_tensor_offset, dst.size)
        for _, dst in plan
        if is_compute(dst) and dst.global_tensor_id == tid
    ]


def _storage_side_within(view, plan: CopyPlan, which: str):
    """Bounds-check storage ranges on one copy side (src or dst) and return
    payload index plus file -> byte intervals. Each side is inspected alone
    so a plan that reads and writes the same file is not counted twice."""
    ranges = [src for src, _ in plan] if which == "src" else [dst for _, dst in plan]
    by_raw: Dict[str, list] = {}
    for r in ranges:
        if is_storage(r):
            by_raw.setdefault(r.file_path, []).append(
                (r.contiguous_payload_offset, r.size)
            )
    index = payload_index_of(view)
    by_f = {
        path: _check_bounds(
            pairs, index.files[path].payload_size, f"storage {path}", CHECK
        )
        for path, pairs in by_raw.items()
    }
    return index, by_f


def validate_rank_save(rank: int, compute_view, storage_view, plan: CopyPlan) -> None:
    """One rank reads exactly the compute elements it is designated to write,
    no more and no less, and writes disjoint bytes into storage.

    Coverage is per rank. The union of all ranks' plans looking complete
    cannot hide one rank that persisted only half of its shard.
    """
    for nd in compute_view.d_tensor_table.named_d_tensors:
        tid = nd.global_tensor_id
        pairs = [
            (src.global_tensor_offset, src.size)
            for src, _ in plan
            if is_compute(src) and src.global_tensor_id == tid
        ]
        designated = is_designated_writer(
            nd, rank, order_of(compute_view.d_tensor_table, tid)
        )
        owns = iv_total(owned_intervals(nd, "compute", rank)) > 0
        if designated and owns:
            _covers_owned(nd, rank, pairs, CHECK)
        elif pairs:
            raise check_failed(
                CHECK, f"rank {rank}: plan reads tensor {tid} it does not write"
            )
    _, by_f = _storage_side_within(storage_view, plan, "dst")
    for path, iv in by_f.items():
        _assert_disjoint(iv, f"storage {path}", CHECK)


def _aligned_byte_iv(nd, pairs, check: str) -> np.ndarray:
    itemsize = itemsize_of(global_tensor_meta_of(nd))
    for offset, size in pairs:
        if offset < 0 or size < 0:
            raise check_failed(check, f"{nd.global_tensor_id}: negative range")
        if offset % itemsize or size % itemsize:
            raise check_failed(
                check,
                f"{nd.global_tensor_id}: range offset={offset} size={size} "
                f"is not aligned to itemsize {itemsize}",
            )
    return _byte_iv(pairs)


def _covers_owned(nd, rank: int, pairs, check: str, owned=None) -> None:
    """Plan byte ranges on a compute tensor must equal the rank's owned
    elements exactly: no overlap, no gap, no extra byte. Owned elements are
    compared in element space because a shard on a non-leading axis yields
    several disjoint byte blocks, not one [0, nbytes) interval."""
    itemsize = itemsize_of(global_tensor_meta_of(nd))
    byte_iv = _aligned_byte_iv(nd, pairs, check) if pairs else EMPTY
    _assert_disjoint(byte_iv, f"compute {nd.global_tensor_id}", check)
    got = iv_normalize((byte_iv // itemsize).astype(np.int64)) if pairs else EMPTY
    want = iv_normalize(
        owned_intervals(nd, "compute", rank) if owned is None else owned
    )
    if not (got.shape == want.shape and np.array_equal(got, want)):
        raise check_failed(
            check,
            f"rank {rank} compute {nd.global_tensor_id}: plan covers "
            f"{iv_total(got)} of {iv_total(want)} elements",
        )


def _check_rank_writes_only_owned(rank: int, tid: str, pairs, owns: bool) -> None:
    if not owns and pairs:
        raise check_failed(
            CHECK, f"rank {rank}: plan writes tensor {tid} it does not own"
        )


def validate_rank_load(rank: int, compute_view, storage_view, plan: CopyPlan) -> None:
    """One rank must fill every element it owns on the compute side, and
    its reads of one storage file must stay within that file's payload.

    Coverage is checked per rank, not over the union of all ranks: a
    replicated tensor must arrive in full at every replica, so another
    replica reading the missing bytes cannot hide this rank's gap.
    """
    nd_by_id = {
        nd.global_tensor_id: nd for nd in compute_view.d_tensor_table.named_d_tensors
    }
    got_ids = {dst.global_tensor_id for _, dst in plan if is_compute(dst)}
    extra = got_ids - set(nd_by_id)
    if extra:
        raise check_failed(CHECK, f"compute range on unknown tensor {sorted(extra)}")
    for tid, nd in nd_by_id.items():
        pairs = _dst_compute_pairs(plan, tid)
        owned = owned_intervals(nd, "compute", rank)
        owns = iv_total(owned) > 0
        _check_rank_writes_only_owned(rank, tid, pairs, owns)
        if owns:
            _covers_owned(nd, rank, pairs, CHECK, owned)
    index, by_f = _storage_side_within(storage_view, plan, "src")
    for path, iv in by_f.items():
        total = index.files[path].payload_size
        if iv.size and (int(iv[:, 0].min()) < 0 or int(iv[:, 1].max()) > total):
            raise check_failed(
                CHECK, f"storage {path}: read range outside [0, {total})"
            )


# ------------------------------------------------------------------ B.1.3 public checks


def _byte_iv(pairs: Iterable[Tuple[int, int]]) -> np.ndarray:
    arr = np.array(list(pairs), dtype=np.int64).reshape(-1, 2)
    arr[:, 1] += arr[:, 0]
    return arr


def _check_bounds(pairs, total: int, what: str, check: str) -> np.ndarray:
    pairs = list(pairs)
    for offset, size in pairs:
        if offset < 0 or size < 0 or offset > total or size > total - offset:
            raise check_failed(
                check, f"{what}: offset={offset}, size={size} outside [0, {total})"
            )
    return _byte_iv(pairs)


def _assert_disjoint(iv: np.ndarray, what: str, check: str) -> None:
    if iv.size == 0:
        return
    iv = iv[iv[:, 1] > iv[:, 0]]
    iv = iv[np.argsort(iv[:, 0], kind="stable")]
    bad = np.flatnonzero(iv[1:, 0] < iv[:-1, 1])
    if bad.size:
        k = int(bad[0])
        raise check_failed(
            check, f"{what}: overlap {iv[k].tolist()} / {iv[k + 1].tolist()}"
        )


def _compute_by_tensor(table: DTensorTable, plan: CopyPlan, check: str):
    out: Dict[str, list] = {}
    for r in _ranges(plan, is_compute):
        out.setdefault(r.global_tensor_id, []).append((r.global_tensor_offset, r.size))
    totals = {
        nd.global_tensor_id: nbytes_of(global_tensor_meta_of(nd))
        for nd in table.named_d_tensors
    }
    for tid in out:
        if tid not in totals:
            raise check_failed(check, f"compute range on unknown tensor {tid}")
    return {
        tid: _check_bounds(pairs, totals[tid], f"compute {tid}", check)
        for tid, pairs in out.items()
    }


def _storage_by_file(plan: CopyPlan):
    out: Dict[str, list] = {}
    for r in _ranges(plan, is_storage):
        out.setdefault(r.file_path, []).append((r.contiguous_payload_offset, r.size))
    return out


@catch
def check_compute_d_tensors_access_disjoint(
    d_tensor_table: DTensorTable, copy_plan: CopyPlan
) -> Result[None]:
    check = "check_compute_d_tensors_access_disjoint"
    for tid, iv in _compute_by_tensor(d_tensor_table, copy_plan, check).items():
        _assert_disjoint(iv, f"compute {tid}", check)
    return Ok(None)


@catch
def check_compute_d_tensors_access_full_covering(
    d_tensor_table: DTensorTable, copy_plan: CopyPlan
) -> Result[None]:
    by_t = _compute_by_tensor(
        d_tensor_table, copy_plan, "check_compute_d_tensors_access_full_covering"
    )
    for nd in d_tensor_table.named_d_tensors:
        total = nbytes_of(global_tensor_meta_of(nd))
        iv = iv_normalize(by_t.get(nd.global_tensor_id, EMPTY))
        if not (iv.shape[0] == 1 and iv[0, 0] == 0 and iv[0, 1] == total) and total:
            raise check_failed(
                "check_compute_d_tensors_access_full_covering",
                f"compute {nd.global_tensor_id}: covered {iv_total(iv)} of {total} bytes",
            )
    return Ok(None)


def _storage_common(
    table: DTensorTable,
    layout: PhysicalLayoutTable,
    file_paths: List[str],
    plan: CopyPlan,
    check: str,
):
    index = build_payload_index(table, layout)
    known = set(file_paths)
    unknown = known - index.files.keys()
    if unknown:
        raise check_failed(check, f"unknown file_paths: {sorted(unknown)}")
    by_f = _storage_by_file(plan)
    for path in by_f:
        if path not in known:
            raise check_failed(check, f"storage range on unknown file {path}")
    return index, {
        path: _check_bounds(
            pairs, index.files[path].payload_size, f"storage {path}", check
        )
        for path, pairs in by_f.items()
    }


@catch
def check_storage_d_tensors_access_disjoint(
    d_tensor_table: DTensorTable,
    physical_layout: PhysicalLayoutTable,
    file_paths: List[str],
    copy_plan: CopyPlan,
) -> Result[None]:
    _, by_f = _storage_common(
        d_tensor_table,
        physical_layout,
        file_paths,
        copy_plan,
        "check_storage_d_tensors_access_disjoint",
    )
    for path, iv in by_f.items():
        _assert_disjoint(
            iv, f"storage {path}", "check_storage_d_tensors_access_disjoint"
        )
    return Ok(None)


@catch
def check_storage_d_tensors_access_full_covering(
    d_tensor_table: DTensorTable,
    physical_layout: PhysicalLayoutTable,
    file_paths: List[str],
    copy_plan: CopyPlan,
) -> Result[None]:
    index, by_f = _storage_common(
        d_tensor_table,
        physical_layout,
        file_paths,
        copy_plan,
        "check_storage_d_tensors_access_full_covering",
    )
    for path in file_paths:
        total = index.files[path].payload_size
        iv = iv_normalize(by_f.get(path, EMPTY))
        if total and not (iv.shape[0] == 1 and iv[0, 0] == 0 and iv[0, 1] == total):
            raise check_failed(
                "check_storage_d_tensors_access_full_covering",
                f"storage {path}: covered {iv_total(iv)} of {total} bytes",
            )
    return Ok(None)


@catch
def check_storage_mesh_disjoint(lhs, rhs) -> Result[None]:
    both = storage_mesh_cells(lhs) & storage_mesh_cells(rhs)
    if both:
        raise check_failed(
            "check_storage_mesh_disjoint",
            f"storage meshes overlap at {sorted(both)[:4]}",
        )
    return Ok(None)


# ------------------------------------------------- B.1.3 cache checks


@catch
def check_cache_d_tensors_access_disjoint(
    d_tensor_table: DTensorTable, copy_plan: CopyPlan
) -> Result[None]:
    check = "check_cache_d_tensors_access_disjoint"
    for tid, iv in _compute_by_tensor(d_tensor_table, copy_plan, check).items():
        _assert_disjoint(iv, f"cache {tid}", check)
    return Ok(None)


@catch
def check_cache_d_tensors_access_full_covering(
    d_tensor_table: DTensorTable, copy_plan: CopyPlan
) -> Result[None]:
    check = "check_cache_d_tensors_access_full_covering"
    by_t = _compute_by_tensor(d_tensor_table, copy_plan, check)
    totals = {
        nd.global_tensor_id: nbytes_of(global_tensor_meta_of(nd))
        for nd in d_tensor_table.named_d_tensors
    }
    for tid in by_t:
        if tid not in totals:
            raise check_failed(check, f"cache range on unknown tensor {tid}")
    return Ok(None)
