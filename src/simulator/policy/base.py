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
    from src.simulator.model.config import ModelConfig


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

    *active_request_ids* and *finished_request_ids* are optional sets of
    request IDs used by request-aware policies (e.g., CompletionAwareEviction).
    Policies that don't need this metadata can safely ignore them.

    *current_step* is the simulation step number, provided for time-aware
    policies (e.g., Hyperbolic caching needs time-in-cache).

    **Lifecycle hooks** (default no-ops) allow stateful policies (ARC,
    CLOCK, SIEVE, LIRS, SLRU, GDSF) to observe block lifecycle events
    without coupling to the engine internals:

    - ``on_access(block_id, tier, current_step)`` — called when a block
      is read (cache hit / touch).
    - ``on_insert(block_id, tier, current_step)`` — called when a block
      is newly placed into a tier.
    - ``on_evict(block_id, tier)`` — called when a block is evicted from
      a tier.

    Stateless policies can ignore these hooks entirely.
    """

    @abstractmethod
    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        """Return the block_id to evict, or None to skip eviction."""
        ...

    # ── lifecycle hooks (default no-ops) ─────────────────────────

    def on_access(
        self,
        block_id: int,
        tier: "MemoryTier",
        current_step: int,
    ) -> None:
        """Called when *block_id* is read (cache hit / touch) in *tier*.

        Stateful policies (ARC, CLOCK, SIEVE, SLRU, LIRS) override this
        to track reference bits, move items between segments, or update
        stack positions.
        """
        ...

    def on_insert(
        self,
        block_id: int,
        tier: "MemoryTier",
        current_step: int,
    ) -> None:
        """Called when *block_id* is newly placed into *tier*.

        Override to track insertion time, segment placement, or to
        initialise per-block state (e.g., GDSF priority, SLRU cold
        segment).
        """
        ...

    def on_evict(
        self,
        block_id: int,
        tier: "MemoryTier",
    ) -> None:
        """Called when *block_id* is evicted from *tier*.

        Override to update ghost lists (ARC), remove from internal
        queues (LIRS, SLRU, GDSF), or clear per-block state.
        """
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


class LoadingPolicy(ABC):
    """Decide loading strategy when a block outside GPU is accessed.

    LoadingPolicy is consulted on every access to a block residing in
    CPU or NVMe.  It makes two decisions:

    1. **Load vs Recompute**: Is it cheaper to load the block from its
       current tier (paying I/O bandwidth cost) or to recompute it on
       GPU (paying compute FLOP cost)?  Return ``True`` to load,
       ``False`` to recompute.

    2. **Chunk size**: How many tokens to group into one load operation.
       Larger chunks amortize I/O overhead; smaller chunks give finer
       cache granularity.

    Implementations must NOT use "god's-eye" metadata that would be
    unavailable in a real inference framework.
    """

    @abstractmethod
    def should_load(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> bool:
        """Decide whether to load *block_id* into GPU (True) or recompute (False).

        Args:
            block_id: The block being accessed.
            current_tier: Tier index where the block currently resides
                          (1 = CPU, 2 = NVMe; never 0 = GPU).
            hierarchy: The full memory hierarchy for cost queries.
            model_cfg: Model configuration for compute-vs-IO estimation.

        Returns:
            True to load the block into GPU (pay I/O cost).
            False to recompute the block on GPU (pay compute cost).
        """
        ...

    @abstractmethod
    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> int:
        """Return the loading chunk size in tokens.

        This controls how many tokens are grouped into one load operation.
        The engine may batch adjacent blocks up to this size for a single
        I/O transfer.
        """
        ...
