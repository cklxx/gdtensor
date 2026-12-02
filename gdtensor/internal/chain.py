"""Parameterized copy chains (design B.1.1, B.3.2), CopyPlanChain, plans, and stats.

``DTensorsCopyChain[S, T]`` expresses zero to two node-local ``CacheDTensorsView``
layers uniformly along a single ``S -> T`` endpoint direction:

* ``DTensorsReadChain``  (Load):  ``StorageDTensorsView -> ...caches... -> ComputeDTensorsView``
* ``DTensorsWriteChain`` (Save):  ``ComputeDTensorsView -> ...caches... -> StorageDTensorsView``
* ``DTensorsRWChain``:            ``DTensorsWriteChain | DTensorsReadChain``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numbers
from typing import Any, List, Tuple, cast

from .builder_mixin import field_hash, make_builder_mixin
from .plan import (
    d_tensors_view_rank_load_plan,
    d_tensors_view_rank_save_plan,
    validate_rank_load,
    validate_rank_save,
)
from .products import Ok
from .propagation import build_chain_plan, plan_mem, plan_traffic, rank_copy_plans
from .ranges import CopyPlan
from .result import catch, invalid, must_ok
from .views import (
    CacheDTensorsView,
    ComputeDTensorsView,
    DTensorsView,
    StorageDTensorsView,
)
from ..chain_types import Result


# ------------------------------------------------------------------ CopyChain types


DirectDTensorsCopyChainBuilderMixin = make_builder_mixin(
    "DirectDTensorsCopyChain", [("src", "oneof"), ("dst", "oneof")]
)
OneLayerCachedDTensorsCopyChainBuilderMixin = make_builder_mixin(
    "OneLayerCachedDTensorsCopyChain",
    [
        ("src", "oneof"),
        ("cache", "object"),
        ("dst", "oneof"),
        ("num_ranks_per_node", "scalar"),
    ],
)
TwoLayerCachedDTensorsCopyChainBuilderMixin = make_builder_mixin(
    "TwoLayerCachedDTensorsCopyChain",
    [
        ("src", "oneof"),
        ("first_cache", "object"),
        ("second_cache", "object"),
        ("dst", "oneof"),
        ("num_ranks_per_node", "scalar"),
    ],
)
DisjointTensorIdsAndCopyChainBuilderMixin = make_builder_mixin(
    "DisjointTensorIdsAndCopyChain", [("tensor_ids", "list"), ("copy_chain", "object")]
)
MixedDTensorsCopyChainBuilderMixin = make_builder_mixin(
    "MixedDTensorsCopyChain",
    [("disjoint_tensor_ids_and_copy_chain_list", "list")],
)


@dataclass(eq=True)
class DirectDTensorsCopyChain[S, T](DirectDTensorsCopyChainBuilderMixin):
    src: S = cast(Any, None)
    dst: T = cast(Any, None)
    __hash__ = field_hash

    def check_constraints(self):
        from .constraints import check_constraints

        return check_constraints(self)


@dataclass(eq=True)
class OneLayerCachedDTensorsCopyChain[S, T](
    OneLayerCachedDTensorsCopyChainBuilderMixin
):
    src: S = cast(Any, None)
    cache: CacheDTensorsView = cast(Any, None)
    dst: T = cast(Any, None)
    num_ranks_per_node: int = 1
    __hash__ = field_hash

    def check_constraints(self):
        from .constraints import check_constraints

        return check_constraints(self)


@dataclass(eq=True)
class TwoLayerCachedDTensorsCopyChain[S, T](
    TwoLayerCachedDTensorsCopyChainBuilderMixin
):
    src: S = cast(Any, None)
    first_cache: CacheDTensorsView = cast(Any, None)
    second_cache: CacheDTensorsView = cast(Any, None)
    dst: T = cast(Any, None)
    num_ranks_per_node: int = 1
    __hash__ = field_hash

    def check_constraints(self):
        from .constraints import check_constraints

        return check_constraints(self)


type ConcreteDTensorsCopyChain[S, T] = (
    DirectDTensorsCopyChain[S, T]
    | OneLayerCachedDTensorsCopyChain[S, T]
    | TwoLayerCachedDTensorsCopyChain[S, T]
)


@dataclass(eq=True)
class DisjointTensorIdsAndCopyChain[S, T](DisjointTensorIdsAndCopyChainBuilderMixin):
    tensor_ids: List[str] = field(default_factory=list)
    copy_chain: ConcreteDTensorsCopyChain[S, T] = cast(Any, None)
    __hash__ = field_hash

    def check_constraints(self):
        from .constraints import check_constraints

        return check_constraints(self)


@dataclass(eq=True)
class MixedDTensorsCopyChain[S, T](MixedDTensorsCopyChainBuilderMixin):
    disjoint_tensor_ids_and_copy_chain_list: List[
        DisjointTensorIdsAndCopyChain[S, T]
    ] = field(default_factory=list)
    __hash__ = field_hash

    def check_constraints(self):
        from .constraints import check_constraints

        return check_constraints(self)


type DTensorsCopyChain[S, T] = (
    DirectDTensorsCopyChain[S, T]
    | OneLayerCachedDTensorsCopyChain[S, T]
    | TwoLayerCachedDTensorsCopyChain[S, T]
    | MixedDTensorsCopyChain[S, T]
)
type DTensorsWriteChain = DTensorsCopyChain[ComputeDTensorsView, StorageDTensorsView]
type DTensorsReadChain = DTensorsCopyChain[StorageDTensorsView, ComputeDTensorsView]
type DTensorsRWChain = DTensorsWriteChain | DTensorsReadChain


# --------------------------------------------------------------- plan chain


@dataclass(eq=True)
class DirectCopyPlanChain:
    src_to_dst: CopyPlan
    __hash__ = field_hash


@dataclass(eq=True)
class OneLayerCachedCopyPlanChain:
    src_to_cache: CopyPlan
    cache_to_dst: CopyPlan
    __hash__ = field_hash


@dataclass(eq=True)
class TwoLayerCachedCopyPlanChain:
    src_to_first_cache: CopyPlan
    first_cache_to_second_cache: CopyPlan
    second_cache_to_dst: CopyPlan
    __hash__ = field_hash


ConcreteCopyPlanChain = (
    DirectCopyPlanChain | OneLayerCachedCopyPlanChain | TwoLayerCachedCopyPlanChain
)


@dataclass(eq=True)
class DisjointTensorIdsAndCopyPlanChain:
    tensor_ids: List[str]
    copy_plan_chain: ConcreteCopyPlanChain
    __hash__ = field_hash


@dataclass(eq=True)
class MixedCopyPlanChain:
    disjoint_tensor_ids_and_copy_plan_chain_list: List[
        DisjointTensorIdsAndCopyPlanChain
    ]
    __hash__ = field_hash


CopyPlanChain = (
    DirectCopyPlanChain
    | OneLayerCachedCopyPlanChain
    | TwoLayerCachedCopyPlanChain
    | MixedCopyPlanChain
)


# ----------------------------------------------------------------- helpers


_CONCRETE_CHAIN_TYPES = (
    DirectDTensorsCopyChain,
    OneLayerCachedDTensorsCopyChain,
    TwoLayerCachedDTensorsCopyChain,
)
_RW_CHAIN_TYPES = _CONCRETE_CHAIN_TYPES + (MixedDTensorsCopyChain,)


def is_rw_chain(chain: object) -> bool:
    return type(chain) in _RW_CHAIN_TYPES


def concrete_direction(chain: object) -> str | None:
    """Return 'read', 'write', or None from endpoint view types."""
    st = type(getattr(chain, "src", None))
    dt = type(getattr(chain, "dst", None))
    if st is StorageDTensorsView and dt is ComputeDTensorsView:
        return "read"
    if st is ComputeDTensorsView and dt is StorageDTensorsView:
        return "write"
    return None


def chain_direction(rw_chain: object) -> str | None:
    """Direction of an RW chain ('read', 'write', or None for empty Mixed)."""
    t = type(rw_chain)
    if t in _CONCRETE_CHAIN_TYPES:
        d = concrete_direction(rw_chain)
        if d is None:
            raise invalid(
                "rw_chain",
                "endpoints must connect StorageDTensorsView and ComputeDTensorsView",
            )
        return d
    if t is MixedDTensorsCopyChain:
        segs = cast(
            MixedDTensorsCopyChain[Any, Any], rw_chain
        ).disjoint_tensor_ids_and_copy_chain_list
        if not segs:
            return None
        dirs = {chain_direction(seg.copy_chain) for seg in segs}
        if len(dirs) != 1:
            raise invalid("rw_chain", "mixed segments have inconsistent directions")
        return dirs.pop()
    raise invalid("rw_chain", f"unknown chain type {t.__name__}")


def _require_direction(rw_chain: object, expected: str) -> str | None:
    if not is_rw_chain(rw_chain):
        raise invalid("rw_chain", f"unknown chain type {type(rw_chain).__name__}")
    d = chain_direction(rw_chain)
    if d is not None and d != expected:
        raise invalid(
            "rw_chain", f"expected {expected}-direction DTensorsCopyChain, got {d}"
        )
    return d


def _concrete_tensor_ids(chain) -> List[str]:
    if concrete_direction(chain) == "read":
        return list(getattr(chain.dst, "tensor_ids"))
    if chain.src is not None:
        return list(getattr(chain.src, "tensor_ids"))
    if chain.dst is not None:
        return list(getattr(chain.dst, "tensor_ids"))
    return []


def get_tensor_ids_of_rw_chain(rw_chain: DTensorsRWChain) -> List[str]:
    t = type(rw_chain)
    if t in _CONCRETE_CHAIN_TYPES:
        return _concrete_tensor_ids(rw_chain)
    if t is MixedDTensorsCopyChain:
        ids: List[str] = []
        for seg in cast(
            MixedDTensorsCopyChain[Any, Any], rw_chain
        ).disjoint_tensor_ids_and_copy_chain_list:
            ids.extend(
                get_tensor_ids_of_rw_chain(cast(DTensorsRWChain, seg.copy_chain))
            )
        return ids
    raise invalid("rw_chain", f"unknown chain type {t.__name__}")


def stages_of(rw_chain: DTensorsRWChain) -> List[Tuple[DTensorsView, DTensorsView]]:
    """(src, dst) view pairs per transfer stage in data-flow order; Mixed flattened."""
    t = type(rw_chain)
    if t is DirectDTensorsCopyChain:
        c = cast(DirectDTensorsCopyChain[Any, Any], rw_chain)
        return [(c.src, c.dst)]
    if t is OneLayerCachedDTensorsCopyChain:
        c = cast(OneLayerCachedDTensorsCopyChain[Any, Any], rw_chain)
        return [(c.src, c.cache), (c.cache, c.dst)]
    if t is TwoLayerCachedDTensorsCopyChain:
        c = cast(TwoLayerCachedDTensorsCopyChain[Any, Any], rw_chain)
        return [
            (c.src, c.first_cache),
            (c.first_cache, c.second_cache),
            (c.second_cache, c.dst),
        ]
    if t is MixedDTensorsCopyChain:
        c = cast(MixedDTensorsCopyChain[Any, Any], rw_chain)
        stages: List[Tuple[DTensorsView, DTensorsView]] = []
        for seg in c.disjoint_tensor_ids_and_copy_chain_list:
            stages.extend(stages_of(cast(DTensorsRWChain, seg.copy_chain)))
        return stages
    raise invalid("rw_chain", f"unknown chain type {t.__name__}")


def concrete_chains(rw_chain: DTensorsRWChain) -> list:
    """Concrete copy chains in execution order; Mixed is flattened."""
    t = type(rw_chain)
    if t in _CONCRETE_CHAIN_TYPES:
        return [rw_chain]
    if t is MixedDTensorsCopyChain:
        return [
            seg.copy_chain
            for seg in cast(
                MixedDTensorsCopyChain[Any, Any], rw_chain
            ).disjoint_tensor_ids_and_copy_chain_list
        ]
    raise invalid("rw_chain", f"unknown chain type {t.__name__}")


def rank_direct_plan(
    rank: int, chain: DirectDTensorsCopyChain[StorageDTensorsView, ComputeDTensorsView]
) -> CopyPlan:
    """The storage -> compute plan of a direct read chain, validated per rank."""
    plan = must_ok(d_tensors_view_rank_load_plan(rank, chain.dst, chain.src))
    assert isinstance(plan, list)
    validate_rank_load(rank, chain.dst, chain.src, plan)
    return plan


def rank_direct_write_plan(
    rank: int, chain: DirectDTensorsCopyChain[ComputeDTensorsView, StorageDTensorsView]
) -> CopyPlan:
    """The compute -> storage plan of a direct write chain, validated per rank."""
    plan = must_ok(d_tensors_view_rank_save_plan(rank, chain.src, chain.dst))
    assert isinstance(plan, list)
    validate_rank_save(rank, chain.src, chain.dst, plan)
    return plan


# ------------------------------------------------------------------ B.1.2


def validate_rank(rank: int) -> int:
    if (
        isinstance(rank, bool)
        or not isinstance(rank, numbers.Integral)
        or int(rank) < 0
    ):
        raise invalid("rank", f"rank must be non-negative, got {rank!r}")
    return int(rank)


@catch
def d_tensors_view_rank_chain_load_plan(
    rank: int, read_chain: DTensorsReadChain
) -> Result[CopyPlanChain]:
    from .plan import _check_same_tensors

    _require_direction(read_chain, "read")
    for src, dst in stages_of(read_chain):
        _check_same_tensors(src, dst)
    if type(read_chain) is MixedDTensorsCopyChain:
        return Ok(
            MixedCopyPlanChain(
                [
                    DisjointTensorIdsAndCopyPlanChain(
                        list(seg.tensor_ids),
                        _plan_concrete_read(rank, seg.copy_chain),
                    )
                    for seg in read_chain.disjoint_tensor_ids_and_copy_chain_list
                ]
            )
        )
    concrete_chains(read_chain)
    return Ok(_plan_concrete_read(rank, read_chain))


def _plan_concrete_read(rank: int, chain) -> ConcreteCopyPlanChain:
    """Per-rank read copy plans derived from the node-level propagation plan."""
    if type(chain) is DirectDTensorsCopyChain:
        return DirectCopyPlanChain(rank_direct_plan(rank, chain))
    stages = rank_copy_plans(build_chain_plan(chain), rank)
    if type(chain) is OneLayerCachedDTensorsCopyChain:
        return OneLayerCachedCopyPlanChain(stages[0], stages[1])
    return TwoLayerCachedCopyPlanChain(stages[0], stages[1], stages[2])


@catch
def d_tensors_view_rank_chain_save_plan(
    rank: int, write_chain: DTensorsWriteChain
) -> Result[CopyPlanChain]:
    from .plan import _check_same_tensors

    _require_direction(write_chain, "write")
    must_ok(write_chain.check_constraints())
    for src, dst in stages_of(write_chain):
        _check_same_tensors(src, dst)
    rank = validate_rank(rank)
    if type(write_chain) is MixedDTensorsCopyChain:
        return Ok(
            MixedCopyPlanChain(
                [
                    DisjointTensorIdsAndCopyPlanChain(
                        list(seg.tensor_ids),
                        _plan_concrete_write(rank, seg.copy_chain),
                    )
                    for seg in write_chain.disjoint_tensor_ids_and_copy_chain_list
                ]
            )
        )
    concrete_chains(write_chain)
    return Ok(_plan_concrete_write(rank, write_chain))


def _plan_concrete_write(rank: int, chain) -> ConcreteCopyPlanChain:
    """Per-rank write copy plans derived from the node-level write plan."""
    from .write_propagation import build_write_chain_plan, rank_write_copy_plans

    rank = validate_rank(rank)
    if type(chain) is DirectDTensorsCopyChain:
        return DirectCopyPlanChain(rank_direct_write_plan(rank, chain))
    stages = rank_write_copy_plans(build_write_chain_plan(chain), rank)
    if type(chain) is OneLayerCachedDTensorsCopyChain:
        return OneLayerCachedCopyPlanChain(stages[0], stages[1])
    return TwoLayerCachedCopyPlanChain(stages[0], stages[1], stages[2])


# ------------------------------------------------------------------ B.1.6


def _per_node(acc: dict) -> List[int]:
    n = (max(acc) + 1) if acc else 0
    return [int(acc.get(i, 0)) for i in range(n)]


def _cached(rw_chain: DTensorsRWChain) -> list:
    return [
        c for c in concrete_chains(rw_chain) if type(c) is not DirectDTensorsCopyChain
    ]


def _add(acc: dict, part: dict) -> None:
    for node, nbytes in part.items():
        acc[node] = acc.get(node, 0) + nbytes


def get_stat_mem_overhead_of_rw_chain(rw_chain: DTensorsRWChain) -> List[int]:
    """Cache bytes each node must reserve (bytes). No session, no payload read."""
    from .write_propagation import build_write_chain_plan, plan_write_mem

    chain_direction(rw_chain)
    acc: dict = {}
    for c in _cached(rw_chain):
        if concrete_direction(c) == "write":
            _add(acc, plan_write_mem(build_write_chain_plan(c, with_storage=False)))
        else:
            _add(acc, plan_mem(build_chain_plan(c, with_storage=False)))
    return _per_node(acc)


def get_stat_outbound_traffic_of_rw_chain(rw_chain: DTensorsRWChain) -> List[int]:
    return _stat_traffic(rw_chain, outbound=True)


def get_stat_inbound_traffic_of_rw_chain(rw_chain: DTensorsRWChain) -> List[int]:
    return _stat_traffic(rw_chain, outbound=False)


def _stat_traffic(rw_chain: DTensorsRWChain, outbound: bool) -> List[int]:
    from .write_propagation import build_write_chain_plan, plan_write_traffic

    chain_direction(rw_chain)
    acc: dict = {}
    for c in _cached(rw_chain):
        if concrete_direction(c) == "write":
            inb, out = plan_write_traffic(build_write_chain_plan(c, with_storage=False))
        else:
            inb, out = plan_traffic(build_chain_plan(c, with_storage=False))
        _add(acc, out if outbound else inb)
    return _per_node(acc)
