"""Abstract policy interfaces.

Each policy type defines a single responsibility.  Concrete implementations
can be mixed and matched — e.g. LRU eviction + AlwaysGPU placement +
PromoteOnAccess migration + NoPrefetch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier
    from src.simulator.core.block import KVBlock


class PlacementPolicy(ABC):
    """Decide which tier a newly allocated block should be placed into.

    Returns a tier index (0 = GPU, 1 = CPU, 2 = NVMe).
    """

    @abstractmethod
    def select_tier(
        self,
        block: "KVBlock",
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> int:
        ...


class EvictionPolicy(ABC):
    """Decide which block to evict from a tier when it's full.

    Returns the block_id to evict, or None if no block should be evicted.
    """

    @abstractmethod
    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
    ) -> Optional[int]:
        ...


class MigrationPolicy(ABC):
    """Decide when and where to migrate blocks between tiers.

    Two directions:
    - Promotion: move a block UP (CPU→GPU or NVMe→CPU) because it's hot.
    - Demotion:  move a block DOWN (GPU→CPU or CPU→NVMe) to free space.
    """

    @abstractmethod
    def should_promote(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
    ) -> bool:
        """Return True if block should be promoted to a higher tier."""
        ...

    @abstractmethod
    def select_for_demotion(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        max_count: int,
    ) -> List[int]:
        """Return up to *max_count* block_ids from *tier* to demote."""
        ...


class PrefetchPolicy(ABC):
    """Decide which blocks to prefetch into GPU before they're needed.

    Called at the start of each simulation step, before processing
    accesses.  Returns a list of block_ids to load into GPU.
    """

    @abstractmethod
    def schedule(
        self,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
        current_step: int,
        gpu_free: int,
    ) -> List[int]:
        """Return block_ids to prefetch, up to *gpu_free* slots."""
        ...
