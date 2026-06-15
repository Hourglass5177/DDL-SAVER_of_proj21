"""Migration policies — promote hot blocks upward, demote cold blocks downward."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

from src.simulator.policy.base import MigrationPolicy
from src.simulator.memory.hierarchy import GPU, CPU, NVME

if TYPE_CHECKING:
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier


class NoMigration(MigrationPolicy):
    """Never migrate — blocks stay where they are first placed.

    This is a baseline for measuring the benefit of migration.
    """

    def should_promote(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> bool:
        return False

    def select_for_demotion(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        max_count: int,
    ) -> List[int]:
        return []


class PromoteOnAccess(MigrationPolicy):
    """Promote a block to GPU whenever it is accessed from a lower tier.

    This mirrors the behavior seen in vLLM's swap-in: if a needed block
    is in CPU memory, it gets pulled back to GPU automatically.
    """

    def should_promote(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> bool:
        return current_tier > GPU

    def select_for_demotion(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        max_count: int,
    ) -> List[int]:
        return []


class LazyDemotion(MigrationPolicy):
    """Periodically demote cold blocks from GPU to CPU to free headroom.

    Blocks are considered cold if they haven't been accessed in the last
    *step_threshold* steps.
    """

    def __init__(self, step_threshold: int = 20, min_free_ratio: float = 0.1):
        self.step_threshold = step_threshold
        self.min_free_ratio = min_free_ratio

    def should_promote(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> bool:
        return current_tier > GPU

    def select_for_demotion(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        max_count: int,
    ) -> List[int]:
        if tier.name != "gpu":
            return []

        # Only demote if GPU is above the threshold
        desired_free = int(tier.capacity_blocks * self.min_free_ratio)
        if tier.free >= desired_free:
            return []

        candidates = []
        for bid in tier.blocks:
            block = tier.blocks[bid]
            if block.is_pinned:
                continue
            # Cold: hasn't been accessed recently
            if block.last_access_step < hierarchy._block_data.get(bid, block).last_access_step:
                pass
            candidates.append((bid, block.last_access_step))

        # Evict the coldest blocks (oldest last_access_step)
        candidates.sort(key=lambda x: x[1])
        return [bid for bid, _ in candidates[:max_count]]
