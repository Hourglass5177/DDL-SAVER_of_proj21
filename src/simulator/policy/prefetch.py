"""Prefetch policies — anticipate future accesses and load blocks into GPU early."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

from src.simulator.policy.base import PrefetchPolicy
from src.simulator.memory.hierarchy import GPU, CPU

if TYPE_CHECKING:
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy


class NoPrefetch(PrefetchPolicy):
    """Never prefetch — blocks are only loaded on demand.

    This is the baseline for measuring prefetch benefit.
    """

    def schedule(
        self,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
        current_step: int,
        gpu_free: int,
    ) -> List[int]:
        return []


class SequentialPrefetch(PrefetchPolicy):
    """Prefetch blocks belonging to active requests in FIFO order.

    For each active request (round-robin), prefetch its blocks that
    are currently in CPU back into GPU, up to the available capacity.

    This exploits the insight that decode-phase requests will need
    ALL their historical KV blocks on every step.
    """

    def schedule(
        self,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
        current_step: int,
        gpu_free: int,
    ) -> List[int]:
        if gpu_free <= 0:
            return []

        prefetch_list: List[int] = []

        for req in active_requests:
            if not req.is_active():
                continue
            for bid in req.allocated_blocks:
                loc = hierarchy.locate(bid)
                if loc == CPU:  # in CPU, bring to GPU
                    prefetch_list.append(bid)
                    gpu_free -= 1
                    if gpu_free <= 0:
                        return prefetch_list

        return prefetch_list


class NextTokenPrefetch(PrefetchPolicy):
    """Prefetch only the most recently used blocks of active requests.

    In decode, the next step will access all historical blocks, so
    the most valuable blocks to prefetch are those that the request
    will need next — which is ALL of them.  This policy prioritizes
    the blocks of requests that are closest to finishing (shortest
    remaining output length), on the theory that finishing a request
    frees all its blocks.
    """

    def schedule(
        self,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
        current_step: int,
        gpu_free: int,
    ) -> List[int]:
        if gpu_free <= 0:
            return []

        # Sort active requests by remaining output length (ascending)
        sorted_requests = sorted(
            [r for r in active_requests if r.is_active()],
            key=lambda r: r.max_output_len - r.current_step,
        )

        prefetch_list: List[int] = []
        for req in sorted_requests:
            for bid in req.allocated_blocks:
                loc = hierarchy.locate(bid)
                if loc is not None and loc > GPU:  # below GPU
                    prefetch_list.append(bid)
                    gpu_free -= 1
                    if gpu_free <= 0:
                        return prefetch_list

        return prefetch_list
