"""gdtensor.io: thin IO executors (spec B.1.1, namespace C.3)."""

from __future__ import annotations

from .internal.api import (
    d_tensors_view_rank_chain_load as chain_load,
    d_tensors_view_rank_load as rank_load,
    d_tensors_view_rank_save as rank_save,
)
from .internal.plan import PreparedRankLoad, prepare_rank_load
from .internal.write_chain import (
    d_tensors_view_rank_chain_save as chain_save,
)
from .internal.chain import (
    get_stat_inbound_traffic_of_rw_chain as chain_stat_inbound_traffic,
    get_stat_mem_overhead_of_rw_chain as chain_stat_mem_overhead,
    get_stat_outbound_traffic_of_rw_chain as chain_stat_outbound_traffic,
)

__all__ = [
    "rank_load",
    "prepare_rank_load",
    "PreparedRankLoad",
    "rank_save",
    "chain_load",
    "chain_save",
    "chain_stat_mem_overhead",
    "chain_stat_outbound_traffic",
    "chain_stat_inbound_traffic",
]
