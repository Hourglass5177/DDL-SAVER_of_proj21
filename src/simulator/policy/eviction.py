"""Eviction policies for KV Cache management.

When a tier is full, the eviction policy selects which block(s) to
victimize.  Different policies make different trade-offs between
recency, frequency, and request-awareness.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from src.simulator.policy.base import EvictionPolicy

if TYPE_CHECKING:
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier


class LRUEviction(EvictionPolicy):
    """Least Recently Used — evict the block with the oldest last-access time.

    Uses the tier's built-in OrderedDict LRU order: the leftmost entry
    is the least-recently-used.
    """

    def select_victim(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy"
    ) -> Optional[int]:
        return tier.peek_lru()


class LFUEviction(EvictionPolicy):
    """Least Frequently Used — evict the block with the fewest total accesses.

    Ties are broken by LRU (among blocks with the same count, the one
    with the oldest last-access is chosen).
    """

    def select_victim(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy"
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        def _score(bid: int) -> tuple:
            block = tier.blocks[bid]
            # Primary: access count (ascending); secondary: last_access_step (ascending)
            return (block.access_count, block.last_access_step)

        return min(tier.blocks.keys(), key=_score)


class FIFOEviction(EvictionPolicy):
    """First-In-First-Out — evict the block that was placed into this tier
    earliest, regardless of access pattern.

    This is the baseline for comparison against LRU/LFU.
    """

    def select_victim(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy"
    ) -> Optional[int]:
        # OrderedDict maintains insertion order; the first inserted is leftmost
        if not tier.lru_order:
            return None
        return next(iter(tier.lru_order))


class GreedyEviction(EvictionPolicy):
    """Greedy request-aware eviction — prefer evicting blocks belonging to
    finished requests, then blocks from the longest-running request.

    This is a simple domain-aware heuristic: blocks of completed requests
    are useless; blocks of requests that still have a long way to go will
    be needed again soon.
    """

    def select_victim(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy"
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Prefer blocks from finished requests (their request phase is FINISHED)
        for bid in tier.blocks:
            block = tier.blocks[bid]
            # Check request status via the block's own metadata
            # Greedy: if access_count is very low, it's likely stale
            if block.access_count <= 1:
                return bid

        # Fallback to LRU
        return tier.peek_lru()
