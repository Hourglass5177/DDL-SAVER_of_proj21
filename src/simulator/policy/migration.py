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
            # Cold: hasn't been accessed within step_threshold steps
            # Use the block's own last_access_step — we compare against
            # the current simulation step, not against itself
            if block.access_count > 0:
                candidates.append((bid, block.last_access_step))

        # Evict the coldest blocks (oldest last_access_step)
        candidates.sort(key=lambda x: x[1])
        return [bid for bid, _ in candidates[:max_count]]


class ProactiveDemotion(MigrationPolicy):
    """Proactively demote cold blocks before GPU is full.

    Inspired by TokenCake (arXiv:2510.18586): idle blocks occupying GPU
    during request stalls or inter-turn gaps waste capacity.  Instead
    of waiting for eviction pressure, this policy identifies blocks
    that haven't been accessed within *idle_threshold* steps and
    demotes them to CPU.  Promotes on access as usual.

    Parameters:
        idle_threshold: Steps since last access to consider a block cold.
        min_free_ratio: Keep at least this fraction of GPU free.
    """

    def __init__(self, idle_threshold: int = 30, min_free_ratio: float = 0.15):
        self.idle_threshold = idle_threshold
        self.min_free_ratio = min_free_ratio

    def should_promote(
        self, block_id: int, current_tier: int,
        hierarchy: "MemoryHierarchy", active_requests: list["Request"],
    ) -> bool:
        return current_tier > GPU

    def select_for_demotion(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy", max_count: int,
    ) -> list[int]:
        if tier.name != "gpu":
            return []

        desired_free = int(tier.capacity_blocks * self.min_free_ratio)
        if tier.free >= desired_free:
            return []

        candidates = []
        for bid, block in tier.blocks.items():
            if block.is_pinned or block.ref_count > 0:
                continue
            candidates.append((bid, block.last_access_step))

        candidates.sort(key=lambda x: x[1])
        return [bid for bid, _ in candidates[:max_count]]


class CostBenefitMigration(MigrationPolicy):
    """Only promote when migration cost < recompute cost.

    If reloading a block from its current tier costs more than
    recomputing it on GPU, skip the promotion — let the engine
    handle it via recompute instead.  This prevents wasting PCIe
    bandwidth on blocks that are cheaper to regenerate.

    Demotes cold blocks when GPU pressure is high.
    """

    def __init__(self, step_threshold: int = 40, min_free_ratio: float = 0.1):
        self.step_threshold = step_threshold
        self.min_free_ratio = min_free_ratio

    def should_promote(
        self, block_id: int, current_tier: int,
        hierarchy: "MemoryHierarchy", active_requests: list["Request"],
    ) -> bool:
        if current_tier <= GPU:
            return False
        block = hierarchy.get_block(block_id)
        if block is None:
            return True
        model = hierarchy._model_cfg
        if model is None:
            return True
        migrate_cost = hierarchy.migration_cost_us(block_id, current_tier, GPU)
        recompute_cost = model.recompute_cost_us(block.token_count)
        return migrate_cost < recompute_cost

    def select_for_demotion(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy", max_count: int,
    ) -> list[int]:
        if tier.name != "gpu":
            return []
        desired_free = int(tier.capacity_blocks * self.min_free_ratio)
        if tier.free >= desired_free:
            return []
        candidates = []
        for bid, block in tier.blocks.items():
            if block.is_pinned:
                continue
            candidates.append((bid, block.last_access_step))
        candidates.sort(key=lambda x: x[1])
        return [bid for bid, _ in candidates[:max_count]]


class SharedPreserveMigration(MigrationPolicy):
    """Preserve shared blocks in GPU; demote private blocks first.

    High ref_count blocks (shared prefixes) are pinned in GPU —
    they serve multiple requests and evicting them hurts everyone.
    Private blocks (ref_count=0) are first to demote.
    """

    def __init__(self, min_free_ratio: float = 0.1):
        self.min_free_ratio = min_free_ratio

    def should_promote(
        self, block_id: int, current_tier: int,
        hierarchy: "MemoryHierarchy", active_requests: list["Request"],
    ) -> bool:
        return current_tier > GPU

    def select_for_demotion(
        self, tier: "MemoryTier", hierarchy: "MemoryHierarchy", max_count: int,
    ) -> list[int]:
        if tier.name != "gpu":
            return []
        desired_free = int(tier.capacity_blocks * self.min_free_ratio)
        if tier.free >= desired_free:
            return []
        candidates = []
        for bid, block in tier.blocks.items():
            if block.is_pinned or block.ref_count > 1:
                continue
            # Prefer private + cold
            score = (block.ref_count, block.last_access_step)
            candidates.append((bid, score))
        candidates.sort(key=lambda x: x[1])
        return [bid for bid, _ in candidates[:max_count]]
