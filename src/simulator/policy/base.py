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

    # ── internal pressure tracking (automatic for all strategies) ──

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        """Default: track eviction count for automatic pressure reporting.

        Uses lazy init to avoid breaking existing __init__ chains.
        Stateful policies that override this SHOULD call super().on_evict().
        """
        if not hasattr(self, '_evict_window'):
            self._evict_count = 0
            self._evict_window = __import__("collections").deque(maxlen=50)
        self._evict_count += 1
        self._evict_window.append(1)

    def get_eviction_pressure(self) -> float:
        """Return current eviction pressure in [0, 1].

        Automatically computed from recent eviction frequency.  All
        strategies get this for free.  Used by loading/prefetch policies.
        """
        if not hasattr(self, '_evict_window') or len(self._evict_window) < 5:
            return 0.0
        return sum(self._evict_window) / len(self._evict_window)

    # ── cross-policy coordination: receive feedback ─────────────────

    def set_loading_pressure(self, pressure: float) -> None:
        """Called by engine. Override to adapt eviction to loading behaviour.

        Default: no-op.
        """
        pass

    def get_stats(self) -> dict:
        """Return policy-specific statistics for ablation analysis.

        Override to expose internal metrics (e.g. hit/miss rates,
        dimension contributions, weight history).
        """
        return {}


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

    **Lifecycle hooks** (mirror EvictionPolicy/LoadingPolicy pattern):

    - ``on_prefetch_issued``: called after prefetch candidates are scheduled.
    - ``on_prefetch_hit``: called when a previously-prefetched block is accessed.
    - ``on_prefetch_waste``: called when a prefetched block is evicted before use.
    - ``on_access``: called on every block access (for pattern learning).
    - ``on_evict``: called when a block is evicted from GPU.
    """

    @abstractmethod
    def schedule(
        self,
        hierarchy: "MemoryHierarchy",
        active_requests: List["Request"],
        current_step: int,
        gpu_free: int,
        finished_request_ids: "frozenset[str] | None" = None,
        eviction_pressure: float = 0.0,
        loading_pressure: float = 0.0,
    ) -> List[int]:
        """Return block_ids to prefetch, up to *gpu_free* slots.

        Args:
            hierarchy: The full memory hierarchy.
            active_requests: Currently active (Decode-phase) requests.
            current_step: Current simulation step.
            gpu_free: Available GPU slots for prefetch.
            finished_request_ids: IDs of completed requests (skip their blocks).
            eviction_pressure: Current eviction rate EMA (0.0 = no pressure).
            loading_pressure: Current loading activity EMA (0.0 = no contention).
        """
        ...

    # ── lifecycle hooks ──────────────────────────────────────────────

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        """Called after *block_ids* are scheduled for prefetch this step.

        Override to track prefetch volume or update internal state.
        """
        pass

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        """Called when a previously-prefetched *block_id* is accessed.

        Override to track accuracy or update prediction model.
        """
        pass

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        """Called when a prefetched block is evicted from GPU before use.

        Override to track waste rate or adjust aggressiveness.
        """
        pass

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Called when *block_id* is accessed in *tier*.

        Override to learn access patterns for prediction.
        """
        pass

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        """Called when *block_id* is evicted from *tier*.

        Override to track eviction of prefetched blocks.
        """
        pass

    # ── cross-policy coordination API ──────────────────────────────

    def get_prefetch_pressure(self) -> float:
        """Return current prefetch activity level in [0, 1].

        Higher values indicate the prefetch policy is actively pulling
        blocks into GPU.  Used by loading policies to avoid bandwidth
        contention — when prefetch is heavy, loading should back off.

        Default: 0.0 (no prefetch tracking).
        """
        return 0.0

    # ── analysis interface ───────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return policy-specific statistics for ablation analysis."""
        return {}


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

    **Lifecycle hooks** (mirror EvictionPolicy pattern):

    - ``on_access``: called when a block is accessed (any tier).
    - ``on_load``: called after a successful block promotion to GPU.
    - ``on_recompute``: called after a block is recomputed on GPU.
    - ``on_evict``: called when a block is evicted from GPU.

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
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> bool:
        """Decide whether to load *block_id* into GPU (True) or recompute (False).

        Args:
            block_id: The block being accessed.
            current_tier: Tier index where the block currently resides
                          (1 = CPU, 2 = NVMe; never 0 = GPU).
            hierarchy: The full memory hierarchy for cost queries.
            model_cfg: Model configuration for compute-vs-IO estimation.
            active_request_ids: IDs of requests still in Decode phase.
            finished_request_ids: IDs of requests that have completed.
            current_step: Current simulation step.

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
        current_step: int | None = None,
    ) -> int:
        """Return the loading chunk size in tokens.

        This controls how many tokens are grouped into one load operation.
        The engine may batch adjacent blocks up to this size for a single
        I/O transfer.
        """
        ...

    # ── lifecycle hooks ──────────────────────────────────────────────

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Called when *block_id* is accessed in *tier* (any tier, including GPU).

        Subclasses may override to track access history for online learning
        or adaptive decision-making.
        """
        pass

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        """Called after *block_id* was loaded (promoted) from *from_tier* to GPU.

        Subclasses may override to track load decisions for online learning
        or to update internal state.
        """
        pass

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        """Called after *block_id* was recomputed on GPU instead of loaded.

        Subclasses may override to track recompute accuracy/regret for
        online learning of the load-vs-recompute threshold.
        """
        pass

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        """Called when *block_id* is evicted from GPU.

        Subclasses may override to update internal state or record
        counterfactual feedback.
        """
        pass

    # ── cross-policy coordination API ──────────────────────────────

    def get_load_rate(self) -> float:
        """Return current loading activity rate in [0, 1].

        Higher values indicate the loading policy is actively moving many
        blocks into GPU.  Used by prefetch policies to avoid bandwidth
        contention — when loading is heavy, prefetch should back off.

        Default: 0.0 (no rate tracking).
        """
        return 0.0

    def get_effective_chunk_size(self, hierarchy: "MemoryHierarchy",
                                  model_cfg: "ModelConfig",
                                  current_step: int | None = None) -> int:
        """Return the effective chunk size considering current conditions.

        Unlike the abstract ``chunk_size``, this may incorporate runtime
        state (eviction pressure, bandwidth observations).
        """
        return self.chunk_size(hierarchy, model_cfg, current_step)

    # ── analysis interface ───────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return policy-specific statistics for ablation analysis.

        Override to expose internal metrics (e.g. learned safety_margin,
        dimension contributions, decision accuracy).
        """
        return {}


class CompressionPolicy(ABC):
    """Decide compression strategy when a block moves between tiers.

    CompressionPolicy is consulted on two occasions:

    1. **Store (compress)**: When a block is evicted from GPU to a lower
       tier, or placed directly into CPU/NVMe.  It decides whether to
       compress the block, and if so, what method and bit-width to use.

    2. **Load (decompress)**: When a block is loaded from a lower tier
       into GPU, the policy determines the decompression cost (which is
       always incurred if the block was compressed on store).

    The policy also tracks per-block metadata (access frequency,
    recency) to support heat-graded compression decisions (Direction B).
    """

    @abstractmethod
    def should_compress(
        self,
        block: "KVBlock",
        target_tier: int,
        current_step: int,
    ) -> bool:
        """Decide whether to compress *block* when storing to *target_tier*.

        Args:
            block: The block being stored.
            target_tier: Destination tier (1=CPU, 2=NVMe; never 0=GPU).
            current_step: Current simulation step.

        Returns:
            True to compress the block before storing.
        """
        ...

    @abstractmethod
    def compression_config(
        self,
        block: "KVBlock",
        target_tier: int,
        current_step: int,
    ) -> "tuple[str, int]":
        """Return (method, bits) for compressing *block*.

        Args:
            block: The block being stored.
            target_tier: Destination tier (1=CPU, 2=NVMe; never 0=GPU).
            current_step: Current simulation step.

        Returns:
            (method_name, bit_width) — e.g. ("per_tensor", 8).
        """
        ...

    def compress_latency_us(
        self,
        block: "KVBlock",
        method: str,
        bits: int,
    ) -> float:
        """Estimated compression latency for *block*.

        Override to customize the latency model.
        """
        from src.simulator.policy.compression import compression_latency_model, CompressionConfig, QuantMethod
        try:
            cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
        except ValueError:
            return 0.0
        from src.simulator.model.config import ModelConfig
        # Estimate number of elements from block size and typical model dims
        # We need a model config — use a default estimate
        num_elements = block.token_count * 2  # rough: tokens × 2 (K+V)
        # Better: use the block's actual byte size / dtype_bytes
        dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}.get("fp16", 2)
        num_elements = block.original_size_bytes_cache // dtype_bytes if block.original_size_bytes_cache else block.token_count * 28 * 128 * 2
        return compression_latency_model(num_elements, cfg, is_compress=True)

    def decompress_latency_us(
        self,
        block: "KVBlock",
        method: str,
        bits: int,
    ) -> float:
        """Estimated decompression latency for *block*.

        Override to customize the latency model.
        """
        from src.simulator.policy.compression import compression_latency_model, CompressionConfig, QuantMethod
        try:
            cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
        except ValueError:
            return 0.0
        dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}.get("fp16", 2)
        num_elements = block.original_size_bytes_cache // dtype_bytes if block.original_size_bytes_cache else block.token_count * 28 * 128 * 2
        return compression_latency_model(num_elements, cfg, is_compress=False)

    # ── lifecycle hooks ──────────────────────────────────────────────

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Called when *block_id* is accessed in *tier*.

        Override to track per-block heat (access frequency/recency)
        for heat-graded compression decisions.
        """
        pass

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        """Called when *block_id* is evicted from *tier*.

        Override to update heat tracking.
        """
        pass

    def on_compress(self, block_id: int, method: str, bits: int,
                    target_tier: int) -> None:
        """Called after *block_id* is compressed for *target_tier*.

        Override to track compression statistics.
        """
        pass

    def on_decompress(self, block_id: int, method: str, bits: int) -> None:
        """Called after *block_id* is decompressed on load.

        Override to track decompression statistics.
        """
        pass

    # ── analysis interface ───────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return policy-specific statistics for ablation analysis."""
        return {}

