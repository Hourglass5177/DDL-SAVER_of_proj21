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


class SharedPrefixPlacement(PlacementPolicy):
    """Place shared-prefix blocks in GPU, private blocks in CPU.

    Blocks with chunk_hash (i.e., part of a prefix cache chain) are
    candidates for cross-request reuse → worth GPU space.  Blocks
    without are private decode blocks → CPU is fine.
    """

    def select_tier(
        self, block: "KVBlock", hierarchy: "MemoryHierarchy",
        active_requests: list["Request"],
    ) -> int:
        if block.chunk_hash is not None:
            return GPU
        return CPU


class PressureAwarePlacement(PlacementPolicy):
    """Place in GPU when pressure is low, CPU when high.

    Uses both upper and lower watermarks to avoid oscillation:
    - Above high_watermark → CPU (avoid immediate eviction)
    - Below low_watermark → GPU (plenty of space)
    - Between → keep current behavior (GPU)
    """

    def __init__(self, high_watermark: float = 0.85, low_watermark: float = 0.50):
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark

    def select_tier(
        self, block: "KVBlock", hierarchy: "MemoryHierarchy",
        active_requests: list["Request"],
    ) -> int:
        gpu_tier = hierarchy.tiers[GPU]
        utilization = gpu_tier.size / max(1, gpu_tier.capacity_blocks)
        if utilization >= self.high_watermark:
            return CPU
        if utilization <= self.low_watermark:
            return GPU
        return GPU


class ColdBlockPlacement(PlacementPolicy):
    """Place blocks with reuse potential in GPU, others in CPU.

    A block has reuse potential if it has a chunk_hash (can be shared
    via prefix cache) OR belongs to an active request that still has
    output tokens to generate.
    """

    def select_tier(
        self, block: "KVBlock", hierarchy: "MemoryHierarchy",
        active_requests: list["Request"],
    ) -> int:
        if block.chunk_hash is not None:
            return GPU
        # Check if the block's request is still active and generating
        for req in active_requests:
            if req.request_id == block.request_id:
                remaining = req.max_output_len - req.current_step
                if remaining > 0:
                    return GPU
        return CPU
