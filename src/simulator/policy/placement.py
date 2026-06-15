"""Placement policies — decide which tier a new block goes into."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

from src.simulator.policy.base import PlacementPolicy
from src.simulator.memory.hierarchy import GPU, CPU

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy


class AlwaysGPUPlacement(PlacementPolicy):
    """Always place new blocks on GPU.

    If GPU is full, the cascade mechanism in MemoryHierarchy.place()
    will evict downward automatically.  This is the standard behavior
    for inference frameworks (try GPU first, spill to CPU if needed).
    """

    def select_tier(
        self,
        block: "KVBlock",
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> int:
        return GPU


class GreedyCPUPlacement(PlacementPolicy):
    """Place blocks on CPU first, only promote to GPU on access.

    Useful for extremely memory-constrained scenarios where you want
    to avoid GPU churn from the start.
    """

    def select_tier(
        self,
        block: "KVBlock",
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> int:
        return CPU


class AdaptivePlacement(PlacementPolicy):
    """Adapt placement based on GPU utilization.

    If GPU is above *high_watermark* utilization, place new blocks on CPU
    directly to avoid immediate eviction churn.
    """

    def __init__(self, high_watermark: float = 0.85):
        self.high_watermark = high_watermark

    def select_tier(
        self,
        block: "KVBlock",
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> int:
        gpu_tier = hierarchy.tiers[GPU]
        utilization = gpu_tier.size / max(1, gpu_tier.capacity_blocks)
        if utilization >= self.high_watermark:
            return CPU
        return GPU
