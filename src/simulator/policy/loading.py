"""Loading policies for KV Cache management.

LoadingPolicy decides, for each block accessed outside GPU, whether to load
it (pay I/O cost) or recompute it (pay compute FLOP cost), and at what chunk
granularity.  The interface mirrors EvictionPolicy with lifecycle hooks and
online learning support.

Strategy phases:
  Phase 1 — Baseline:    FixedChunk, AdaptiveChunk, LoadOrRecompute
  Phase 2 — Advanced:    EvictionAware, PriorityChunk, PrefetchCoordinated,
                         BandwidthAdaptive, TierAware
  Phase 3 — Adaptive:    AdaptiveLoadOrRecompute (online safety_margin via EG)

Stage 3 Phase 2 (Li Jinxuan): upgrade from 3 baseline strategies to 8
production-grade strategies with lifecycle hooks, multi-factor scoring,
and online weight learning.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from src.simulator.policy.base import LoadingPolicy
from src.simulator.memory.hierarchy import GPU, CPU, NVME

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier
    from src.simulator.model.config import ModelConfig


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _estimate_load_cost_us(
    block_id: int,
    current_tier: int,
    hierarchy: "MemoryHierarchy",
    model_cfg: "ModelConfig",
) -> float:
    """Estimate I/O cost to load a block from *current_tier* into GPU."""
    return hierarchy.migration_cost_us(block_id, current_tier, GPU)


def _estimate_recompute_cost_us(
    block_id: int,
    hierarchy: "MemoryHierarchy",
    model_cfg: "ModelConfig",
) -> float:
    """Estimate compute cost to regenerate a block's KV cache on GPU."""
    block = hierarchy.get_block(block_id)
    if block is None:
        return float("inf")
    return model_cfg.recompute_cost_us(block.token_count)


def _source_tier_name(tier_idx: int) -> str:
    """Return a human-readable name for a tier index."""
    return {GPU: "gpu", CPU: "cpu", NVME: "nvme"}.get(tier_idx, f"tier-{tier_idx}")


# ═══════════════════════════════════════════════════════════════════════
# Phase 1 — Baseline Strategies (enhanced with lifecycle hooks)
# ═══════════════════════════════════════════════════════════════════════


class FixedChunkLoading(LoadingPolicy):
    """Always load blocks into GPU with a fixed chunk size.

    This is the baseline strategy: every block outside GPU is loaded
    (promoted) on access.  The chunk size is constant regardless of
    bandwidth or workload.

    Parameters:
        chunk_tokens: Number of tokens per load chunk (default 256,
                      matching LMCache's default chunk size).
    """

    def __init__(self, chunk_tokens: int = 256) -> None:
        self._chunk_tokens = chunk_tokens
        self._load_count: int = 0
        self._total_bytes_loaded: int = 0

    # ── core API ──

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
        return True  # always load — baseline

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        return self._chunk_tokens

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        self._total_bytes_loaded += size_bytes

    def get_stats(self) -> dict:
        return {
            "load_count": self._load_count,
            "total_bytes_loaded": self._total_bytes_loaded,
            "avg_bytes_per_load": (
                self._total_bytes_loaded / self._load_count
                if self._load_count else 0
            ),
            "chunk_tokens": self._chunk_tokens,
        }


class AdaptiveChunkLoading(LoadingPolicy):
    """Always load, but adapt chunk size to bandwidth and GPU pressure.

    The intuition: when GPU has plenty of free space and the source tier
    has high bandwidth, use larger chunks to amortise I/O overhead.
    When GPU is tight, use smaller chunks so eviction doesn't waste
    large transfers.

    **Fix from v1**: Now reads bandwidth from the source tier dynamically
    (via *hierarchy* argument to ``chunk_size``).  Additionally scales by
    eviction rate when lifecycle hooks are active.

    Parameters:
        min_chunk: Minimum chunk size in tokens (default 64).
        max_chunk: Maximum chunk size in tokens (default 1024).
    """

    def __init__(self, min_chunk: int = 64, max_chunk: int = 1024) -> None:
        self.min_chunk = max(16, min_chunk)
        self.max_chunk = max(self.min_chunk, max_chunk)
        # State
        self._load_count: int = 0
        self._eviction_count: int = 0
        self._last_eviction_step: int = 0
        self._eviction_rate: float = 0.0  # evictions per step (EMA)

    # ── core API ──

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
        return True  # always load

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        gpu_tier = hierarchy.tiers[GPU]

        # ── free-space factor ──
        free_ratio = gpu_tier.free / max(1, gpu_tier.capacity_blocks)
        space_factor = 0.3 + 1.2 * free_ratio  # [0.3, 1.5]

        # ── bandwidth factor: use average of CPU + NVMe BW ──
        # scaled against 16 GB/s baseline
        cpu_bw = hierarchy.tiers[CPU].read_bw_gbps
        nvme_bw = hierarchy.tiers[NVME].read_bw_gbps
        avg_bw = (cpu_bw + nvme_bw) / 2.0
        bw_factor = avg_bw / 16.0
        bw_factor = max(0.5, min(bw_factor, 3.0))

        # ── eviction pressure factor ──
        # High eviction rate → smaller chunks (less wasted on eviction)
        eviction_factor = 1.0
        if self._eviction_rate > 0.01:
            eviction_factor = max(0.3, 1.0 - self._eviction_rate * 10)
            eviction_factor = min(eviction_factor, 1.0)

        base = 256
        adapted = int(base * bw_factor * space_factor * eviction_factor)
        return max(self.min_chunk, min(self.max_chunk, adapted))

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._eviction_count += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        # Update eviction rate EMA
        if self._last_eviction_step > 0 and current_step > self._last_eviction_step:
            steps = current_step - self._last_eviction_step
            rate = self._eviction_count / steps
            alpha = 0.3  # EMA smoothing
            self._eviction_rate = alpha * rate + (1 - alpha) * self._eviction_rate
            self._eviction_count = 0
        self._last_eviction_step = current_step

    # ── cross-policy coordination ──

    def get_load_rate(self) -> float:
        return min(1.0, self._load_count / max(1, self._load_count + 10))

    def set_eviction_pressure(self, pressure: float) -> None:
        # Blend external signal with self-tracked rate (EMA, not max)
        alpha = 0.5
        self._eviction_rate = alpha * pressure + (1 - alpha) * self._eviction_rate

    def get_stats(self) -> dict:
        return {
            "load_count": self._load_count,
            "eviction_rate": round(self._eviction_rate, 6),
            "min_chunk": self.min_chunk,
            "max_chunk": self.max_chunk,
        }


class LoadOrRecompute(LoadingPolicy):
    """Cost-based load-vs-recompute decision with static safety margin.

    Compares the I/O cost of loading a block from its current tier
    into GPU against the compute cost of regenerating it on GPU.

    **Decision rule**::
        load_cost     = read_time(from_tier) + write_time(to_gpu)
        recompute_cost = flops_per_block / gpu_flops_per_us

        if load_cost <= recompute_cost * safety_margin → LOAD
        else                                            → RECOMPUTE

    Now enhanced with lifecycle tracking: records load/recompute counts
    and provides per-source-tier decision statistics via ``get_stats()``.

    Parameters:
        chunk_tokens: Fixed chunk size for loads (default 256).
        safety_margin: Multiplier on recompute cost — higher values
                       favour loading (default 1.2).
    """

    def __init__(self, chunk_tokens: int = 256, safety_margin: float = 1.2) -> None:
        self._chunk_tokens = chunk_tokens
        self.safety_margin = safety_margin
        # Decision tracking
        self._load_count: int = 0
        self._recompute_count: int = 0
        self._by_source: dict[str, dict[str, int]] = {}  # tier → {"load": n, "recompute": n}

    # ── core API ──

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
        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)
        return load_cost <= recompute_cost * self.safety_margin

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        return self._chunk_tokens

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["load"] += 1

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._recompute_count += 1
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["recompute"] += 1

    def get_stats(self) -> dict:
        total = self._load_count + self._recompute_count
        return {
            "safety_margin": self.safety_margin,
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
            "recompute_ratio": (
                round(self._recompute_count / total, 4) if total else 0.0
            ),
            "by_source": dict(self._by_source),
            "chunk_tokens": self._chunk_tokens,
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 2 — Advanced Loading Strategies (Li Jinxuan)
# ═══════════════════════════════════════════════════════════════════════


class EvictionAwareLoading(LoadingPolicy):
    """Loading strategy that adapts to eviction pressure.

    **Motivation**: When GPU is under heavy eviction pressure, blocks
    loaded from CPU/NVMe are at high risk of being immediately evicted
    — wasting I/O bandwidth.  This strategy senses eviction pressure
    and adjusts loading decisions accordingly:

    - **High eviction pressure** (GPU near capacity, frequent evictions):
      Bias toward recompute (don't waste I/O on blocks that won't stay).
    - **Low eviction pressure** (GPU has headroom):
      Load aggressively (amortise I/O for long-term GPU residency).

    **Decision formula**::

        effective_margin = safety_margin * pressure_factor
        pressure_factor = 1 / (1 + eviction_rate * pressure_weight)

    When eviction rate is high, the effective safety margin shrinks,
    making recompute more likely.  When stable, loading resumes.

    Parameters:
        base_margin: Base safety margin (default 1.2).
        pressure_weight: Sensitivity to eviction rate (default 5.0).
    """

    def __init__(self, base_margin: float = 1.2, pressure_weight: float = 5.0,
                 chunk_tokens: int = 256) -> None:
        self.base_margin = base_margin
        self.pressure_weight = pressure_weight
        self._chunk_tokens = chunk_tokens
        # State
        self._eviction_count: int = 0
        self._last_step: int = 0
        self._eviction_rate_ema: float = 0.0
        self._load_count: int = 0
        self._recompute_count: int = 0

    # ── core API ──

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
        # Compute effective safety margin adjusted by eviction pressure
        pressure_factor = 1.0 / (1.0 + self._eviction_rate_ema * self.pressure_weight)
        effective_margin = self.base_margin * pressure_factor

        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)
        return load_cost <= recompute_cost * effective_margin

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        # Shrink chunks under pressure
        pressure_factor = 1.0 / (1.0 + self._eviction_rate_ema * self.pressure_weight)
        base = 256
        return max(64, int(base * pressure_factor))

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._recompute_count += 1

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._eviction_count += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        if self._last_step > 0 and current_step > self._last_step:
            steps = current_step - self._last_step
            rate = self._eviction_count / max(1, steps)
            alpha = 0.3
            self._eviction_rate_ema = alpha * rate + (1 - alpha) * self._eviction_rate_ema
            self._eviction_count = 0
        self._last_step = current_step

    # ── cross-policy coordination ──

    def get_load_rate(self) -> float:
        """Report loading activity for prefetch coordination."""
        total = self._load_count + self._recompute_count
        return min(1.0, total / max(1, total + 10))

    def set_eviction_pressure(self, pressure: float) -> None:
        """Receive eviction pressure from engine (blended with self-tracked)."""
        # Blend external pressure signal with self-tracked EMA
        blended = max(self._eviction_rate_ema, pressure)
        self._eviction_rate_ema = 0.5 * self._eviction_rate_ema + 0.5 * blended

    def get_stats(self) -> dict:
        total = self._load_count + self._recompute_count
        return {
            "base_margin": self.base_margin,
            "eviction_rate_ema": round(self._eviction_rate_ema, 6),
            "pressure_factor": round(1.0 / (1.0 + self._eviction_rate_ema * self.pressure_weight), 4),
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
            "recompute_ratio": round(self._recompute_count / max(1, total), 4),
        }


class PriorityChunkLoading(LoadingPolicy):
    """Priority-based loading that batches high-value blocks first.

    **Motivation**: When multiple blocks need loading and bandwidth is
    constrained, the order matters.  This strategy assigns a priority
    score to each load candidate and prioritises:

    - **Shared blocks** (high ref_count): loading once benefits many requests.
    - **Active request blocks**: finished-request blocks are dead weight.
    - **Hot blocks** (high access_count): frequently reused → keep in GPU.
    - **Small blocks**: cheaper to load, faster to benefit.

    The ``chunk_size`` is split proportionally to priority, so higher-
    priority blocks get loaded in larger batches.

    Parameters:
        max_chunk: Maximum chunk size (default 1024).
        min_chunk: Minimum chunk size (default 64).
    """

    def __init__(self, max_chunk: int = 1024, min_chunk: int = 64) -> None:
        self._max_chunk = max_chunk
        self._min_chunk = min_chunk
        self._load_count: int = 0

    # ── core API ──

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
        # Never load blocks from finished requests — recompute if needed
        block = hierarchy.get_block(block_id)
        if block is not None and finished_request_ids:
            if block.request_id in finished_request_ids:
                return False  # dead weight — recompute cheaper than moving
        return True

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        # Average priority of blocks in the GPU tier determines chunk size
        gpu_tier = hierarchy.tiers[GPU]
        total = gpu_tier.capacity_blocks
        if total <= 0:
            return self._min_chunk

        # Compute average priority of GPU-resident blocks
        priorities: list[float] = []
        for bid in gpu_tier.blocks:
            block = gpu_tier.blocks[bid]
            p = self._block_priority(block)
            priorities.append(p)
        avg_priority = sum(priorities) / len(priorities) if priorities else 0.5

        # Map avg_priority [0, ∞] → chunk [min_chunk, max_chunk]
        # Higher avg_priority → blocks worth protecting → smaller chunks
        # (don't load too much at once, preserve cache quality)
        chunk = self._max_chunk - int((self._max_chunk - self._min_chunk) * avg_priority)
        return max(self._min_chunk, min(self._max_chunk, chunk))

    def _block_priority(self, block: "KVBlock") -> float:
        """Compute priority score for a block (higher = more valuable).

        Each factor maps to [0, 1]; final score is the average.
        """
        # Shared blocks are MORE valuable: ref_count↑ → score↑
        s_shared = 1.0 - 1.0 / (1.0 + block.ref_count)
        s_freq = 1.0 - 1.0 / (1.0 + block.access_count)
        s_small = 1.0 - block.token_count / max(1, block.token_count + 256)
        return (s_shared + s_freq + s_small) / 3.0

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1

    def get_stats(self) -> dict:
        return {
            "load_count": self._load_count,
            "max_chunk": self._max_chunk,
            "min_chunk": self._min_chunk,
        }


class PrefetchCoordinatedLoading(LoadingPolicy):
    """Loading strategy that coordinates with prefetch for bandwidth sharing.

    **Motivation**: When a prefetch policy is active, loading and prefetch
    compete for the same PCIe/NVMe bandwidth.  Blindly loading large chunks
    while the prefetcher also pulls data can cause congestion and hurt both.

    This strategy models bandwidth allocation:

    - **Prefetch active**: Reduce chunk size (leave bandwidth for prefetch).
    - **Prefetch idle**: Use default chunk size (full bandwidth available).
    - **Prefetch accuracy feedback**: When prefetch accuracy is high, defer
      more to prefetch (smaller chunks).  When low, load more directly.

    The bandwidth budget is split between loading and prefetch based on
    prefetch accuracy history tracked via lifecycle hooks.

    Parameters:
        chunk_tokens: Default chunk size when prefetch is idle (default 256).
        prefetch_ratio: Fraction of bandwidth reserved for prefetch when
                        both are active (default 0.5).
    """

    def __init__(self, chunk_tokens: int = 256, prefetch_ratio: float = 0.5) -> None:
        self._chunk_tokens = chunk_tokens
        self.prefetch_ratio = prefetch_ratio
        # State — bidirectional coordination
        self._prefetch_active: bool = False
        self._prefetch_hits: int = 0
        self._prefetch_total: int = 0
        self._load_count: int = 0
        self._eviction_pressure: float = 0.0
        self._load_pressure: float = 0.0
        self._last_load_step: int = 0
        self._load_rate_ema: float = 0.0

    # ── core API ──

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
        # Under extreme eviction pressure + active prefetch, consider recompute
        if self._eviction_pressure > 0.2 and self._prefetch_active:
            load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
            recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)
            # Raise the bar for loading when both pressure and prefetch are active
            return load_cost <= recompute_cost * 1.5
        return True

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        effective = self._chunk_tokens

        # Factor 1: Prefetch coordination
        if self._prefetch_active:
            loading_share = 1.0 - self.prefetch_ratio
            accuracy = self._prefetch_hits / max(1, self._prefetch_total)
            loading_share *= (1.0 - accuracy * 0.5)
            effective = int(effective * loading_share)

        # Factor 2: Eviction pressure — shrink chunks under pressure
        if self._eviction_pressure > 0.0:
            effective = int(effective / (1.0 + self._eviction_pressure * 3.0))

        return max(32, effective)

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        # Track load rate for coordination
        if self._last_load_step > 0 and current_step > self._last_load_step:
            steps = current_step - self._last_load_step
            rate = self._load_count / max(1, steps)
            alpha = 0.3
            self._load_rate_ema = alpha * rate + (1 - alpha) * self._load_rate_ema
            self._load_count = 0
        self._last_load_step = current_step

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        pass

    # ── coordination API (called by engine each step) ──

    def set_prefetch_state(self, active: bool, prefetched_count: int = 0,
                           prefetch_hits: int = 0) -> None:
        """Update prefetch coordination state (called by engine each step)."""
        self._prefetch_active = active
        if prefetched_count > 0:
            self._prefetch_total = prefetched_count
            self._prefetch_hits = prefetch_hits

    def set_eviction_pressure(self, pressure: float) -> None:
        """Receive eviction pressure from engine (called each step)."""
        self._eviction_pressure = pressure

    # ── cross-policy coordination overrides ──

    def get_load_rate(self) -> float:
        """Report loading activity rate for prefetch coordination."""
        return self._load_rate_ema

    def get_stats(self) -> dict:
        accuracy = (self._prefetch_hits / max(1, self._prefetch_total))
        return {
            "load_count": self._load_count,
            "prefetch_active": self._prefetch_active,
            "prefetch_accuracy": round(accuracy, 4),
            "prefetch_ratio": self.prefetch_ratio,
            "effective_chunk": (
                self.chunk_size(None, None)  # type: ignore[arg-type]
                if not self._prefetch_active
                else int(self._chunk_tokens * (1 - self.prefetch_ratio))
            ),
        }


class BandwidthAdaptiveLoading(LoadingPolicy):
    """Loading strategy that adapts chunk size to available bandwidth.

    **Motivation**: Different storage tiers have vastly different
    bandwidths (GPU HBM ~1500 GB/s, CPU DRAM ~16 GB/s, NVMe ~4 GB/s).
    Loading chunks should be sized to the *actual* bandwidth of the
    source tier, not a fixed baseline.

    This strategy uses a moving average of observed load latency to
    estimate effective bandwidth, then sizes chunks to achieve a
    target per-load latency (avoiding stalls from oversized loads).

    **Chunk sizing formula**::

        chunk_bytes = target_latency_us * effective_bw_bytes_per_us
        chunk_tokens = chunk_bytes / bytes_per_token

    Parameters:
        target_latency_us: Desired per-load operation latency (default 200).
        min_chunk: Floor on chunk size (default 64).
        max_chunk: Ceiling on chunk size (default 2048).
    """

    def __init__(self, target_latency_us: float = 200.0,
                 min_chunk: int = 64, max_chunk: int = 2048) -> None:
        self.target_latency_us = target_latency_us
        self.min_chunk = min_chunk
        self.max_chunk = max_chunk
        # State — track per-token latency, not per-block
        self._latency_per_token_ema_us: float = 5.0  # start optimistic
        self._load_count: int = 0

    # ── core API ──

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
        return True  # always load

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        # Estimate effective bandwidth from per-token latency EMA.
        # _latency_per_token_ema_us is updated in on_load() from
        # observed (size_bytes / token_count) / bandwidth.
        bytes_per_token = model_cfg.bytes_per_token
        if bytes_per_token <= 0 or self._latency_per_token_ema_us <= 0:
            return self.min_chunk

        # bw = bytes_per_token / latency_per_token
        bw_bytes_per_us = bytes_per_token / self._latency_per_token_ema_us
        chunk_bytes = self.target_latency_us * bw_bytes_per_us
        chunk_tokens = int(chunk_bytes / bytes_per_token)

        return max(self.min_chunk, min(self.max_chunk, chunk_tokens))

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        # Compute per-token latency from observed transfer
        bw_gbps = 16.0 if from_tier == CPU else 4.0
        est_total_latency = size_bytes / (bw_gbps * 1000.0)  # μs
        # Assume ~16 tokens per block for per-token latency estimate
        per_token_us = est_total_latency / 16.0
        alpha = 0.3
        self._latency_per_token_ema_us = (
            alpha * per_token_us + (1 - alpha) * self._latency_per_token_ema_us
        )

    def get_stats(self) -> dict:
        return {
            "load_count": self._load_count,
            "latency_per_token_ema_us": round(self._latency_per_token_ema_us, 2),
            "target_latency_us": self.target_latency_us,
        }


class TierAwareLoading(LoadingPolicy):
    """Per-tier differentiated loading strategy.

    **Motivation**: Loading from CPU is fundamentally different from
    loading from NVMe.  CPU→GPU is fast (PCIe 16 GB/s) and can use
    large chunks.  NVMe→GPU is slow (4 GB/s) and should use smaller
    chunks or prefer recompute.

    This strategy uses different decision thresholds per source tier:

    - **CPU**: Large chunks, always load (I/O is fast enough).
    - **NVMe**: Small chunks, may recompute if compute is cheaper.
    - **Prefetch bonus**: If a block was prefetched (in CPU, heading to
      GPU), use larger chunks to ride the prefetch wave.

    Parameters:
        cpu_margin: Safety margin for CPU-sourced blocks (default 0.8, favours load).
        nvme_margin: Safety margin for NVMe-sourced blocks (default 1.5, favours recompute).
        cpu_chunk: Chunk size for CPU loads (default 512).
        nvme_chunk: Chunk size for NVMe loads (default 128).
    """

    def __init__(self, cpu_margin: float = 0.8, nvme_margin: float = 1.5,
                 cpu_chunk: int = 512, nvme_chunk: int = 128) -> None:
        self.cpu_margin = cpu_margin
        self.nvme_margin = nvme_margin
        self._cpu_chunk = cpu_chunk
        self._nvme_chunk = nvme_chunk
        # State
        self._by_source: dict[str, dict[str, int]] = {}

    # ── core API ──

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
        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)

        margin = self.cpu_margin if current_tier == CPU else self.nvme_margin
        return load_cost <= recompute_cost * margin

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        # Weighted average based on tier occupancy — when more blocks are
        # in NVMe, bias toward smaller NVMe chunk; otherwise use CPU chunk.
        cpu_blocks = hierarchy.tiers[CPU].size
        nvme_blocks = hierarchy.tiers[NVME].size
        total = cpu_blocks + nvme_blocks
        if total > 0:
            cpu_weight = cpu_blocks / total
            return int(self._cpu_chunk * cpu_weight + self._nvme_chunk * (1 - cpu_weight))
        return self._cpu_chunk

    def chunk_size_for_tier(self, tier_idx: int) -> int:
        """Return chunk size for a specific source tier."""
        if tier_idx == CPU:
            return self._cpu_chunk
        elif tier_idx == NVME:
            return self._nvme_chunk
        return self._cpu_chunk

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["load"] += 1

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["recompute"] += 1

    def get_stats(self) -> dict:
        return {
            "by_source": dict(self._by_source),
            "cpu_margin": self.cpu_margin,
            "nvme_margin": self.nvme_margin,
            "cpu_chunk": self._cpu_chunk,
            "nvme_chunk": self._nvme_chunk,
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 2b — Composite and Specialised Loading Strategies
# ═══════════════════════════════════════════════════════════════════════


class CompletionAwareLoading(LoadingPolicy):
    """Skip loading for blocks from near-completion and finished requests.

    **Motivation**: A request with 2 tokens remaining will finish in 2
    steps, freeing all its blocks.  Loading those blocks from CPU/NVMe
    into GPU is wasteful — better to recompute (or access in place) for
    those final steps.  This is the loading equivalent of
    ``CompletionAwareEviction``.

    **Decision**:
    - Finished request blocks → always recompute (dead weight).
    - Near-completion (< *near_threshold* tokens left) → recompute
      unless the block is shared (ref_count > 0).
    - Otherwise → load.

    Parameters:
        near_threshold: Tokens remaining to consider "near completion" (default 10).
        inner: Optional inner loading policy for fallback decisions.
    """

    def __init__(self, near_threshold: int = 10,
                 inner: LoadingPolicy | None = None) -> None:
        self.near_threshold = near_threshold
        self._inner = inner or LoadOrRecompute()
        self._load_count: int = 0
        self._skip_count: int = 0
        # Track per-request access counts as proxy for decode progress
        self._req_accesses: dict[str, int] = {}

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
        block = hierarchy.get_block(block_id)
        if block is None:
            return self._inner.should_load(
                block_id, current_tier, hierarchy, model_cfg,
                active_request_ids, finished_request_ids, current_step,
            )

        # Finished request → never load (dead weight)
        if finished_request_ids and block.request_id in finished_request_ids:
            self._skip_count += 1
            return False

        # Near-completion: skip private blocks if request has been active
        # for > near_threshold accesses (proxy for decode progress).
        # Shared blocks (ref_count > 0) still worth loading.
        if block.ref_count <= 1:
            accesses = self._req_accesses.get(block.request_id, 0)
            if accesses > self.near_threshold:
                self._skip_count += 1
                return False

        # Fall back to inner policy
        return self._inner.should_load(
            block_id, current_tier, hierarchy, model_cfg,
            active_request_ids, finished_request_ids, current_step,
        )

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        block = tier.blocks.get(block_id)
        if block is not None:
            rid = block.request_id
            self._req_accesses[rid] = self._req_accesses.get(rid, 0) + 1
            # Prune finished entries periodically
            if len(self._req_accesses) > 1000:
                self._req_accesses = dict(
                    sorted(self._req_accesses.items(), key=lambda x: x[1])[-500:]
                )
        self._inner.on_access(block_id, tier, current_step)

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        return self._inner.chunk_size(hierarchy, model_cfg, current_step)

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        self._inner.on_load(block_id, from_tier, size_bytes, current_step)

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._inner.on_recompute(block_id, from_tier, size_bytes, recompute_us, current_step)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._inner.on_evict(block_id, tier)

    def get_stats(self) -> dict:
        return {
            "load_count": self._load_count,
            "skip_count": self._skip_count,
            "near_threshold": self.near_threshold,
            "inner_stats": self._inner.get_stats(),
        }


class CostBenefitLoading(LoadingPolicy):
    """Formal cost-benefit analysis for load-vs-recompute decisions.

    **Motivation**: Simple cost comparison (LoadOrRecompute) ignores
    the *future value* of having a block in GPU.  A block that will be
    accessed many more times justifies a higher loading cost because
    each future access saves latency.  This strategy computes the
    expected return on investment (ROI).

    **Decision formula**::

        benefit = expected_future_hits × (cpu_latency - gpu_latency)
        cost    = load_cost + eviction_risk_premium
        ROI     = benefit / cost

        if ROI > min_roi → LOAD
        else             → RECOMPUTE

    where:
    - ``expected_future_hits`` = access_count (proxy for future accesses).
    - ``eviction_risk_premium`` = eviction_rate × load_cost (penalty for
      blocks likely to be evicted soon).
    - ``min_roi`` = minimum acceptable return on investment.

    Parameters:
        min_roi: Minimum benefit/cost ratio to justify loading (default 0.5).
        eviction_risk_weight: Multiplier for eviction risk premium (default 2.0).
    """

    def __init__(self, min_roi: float = 0.5, eviction_risk_weight: float = 2.0,
                 chunk_tokens: int = 256) -> None:
        self.min_roi = min_roi
        self.eviction_risk_weight = eviction_risk_weight
        self._chunk_tokens = chunk_tokens
        # State
        self._eviction_rate_ema: float = 0.0
        self._eviction_count: int = 0
        self._last_step: int = 0
        self._load_count: int = 0
        self._recompute_count: int = 0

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
        block = hierarchy.get_block(block_id)
        if block is None:
            return True

        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)

        # Benefit: expected future hits × latency savings per hit
        cpu_latency = hierarchy.tiers[CPU].latency_us
        gpu_latency = hierarchy.tiers[GPU].latency_us
        latency_saving = cpu_latency - gpu_latency  # μs saved per GPU hit
        expected_hits = max(1.0, float(block.access_count) + 1.0)
        benefit = expected_hits * latency_saving

        # Cost: load cost + eviction risk premium
        eviction_risk = self._eviction_rate_ema * self.eviction_risk_weight
        cost = load_cost * (1.0 + eviction_risk)

        # Decision
        roi = benefit / max(1.0, cost)
        return roi >= self.min_roi

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        return self._chunk_tokens

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._recompute_count += 1

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._eviction_count += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        if self._last_step > 0 and current_step > self._last_step:
            steps = current_step - self._last_step
            rate = self._eviction_count / max(1, steps)
            alpha = 0.3
            self._eviction_rate_ema = alpha * rate + (1 - alpha) * self._eviction_rate_ema
            self._eviction_count = 0
        self._last_step = current_step

    def get_load_rate(self) -> float:
        total = self._load_count + self._recompute_count
        return min(1.0, total / max(1, total + 10))

    def get_stats(self) -> dict:
        total = self._load_count + self._recompute_count
        return {
            "min_roi": self.min_roi,
            "eviction_rate_ema": round(self._eviction_rate_ema, 6),
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
            "recompute_ratio": round(self._recompute_count / max(1, total), 4),
        }


class HybridLoading(LoadingPolicy):
    """Multi-factor weighted scoring for load-vs-recompute decisions.

    **Motivation**: Individual strategies each capture one dimension
    (EvictionAware tracks pressure, PriorityChunk tracks sharing,
    TierAware tracks tier differences).  HybridLoading combines them
    into a single weighted score, like ``HybridEviction`` does for
    eviction.

    **Score formula** (higher score → more likely to load)::

        score = w_cost      × S_cost(b)      # load-vs-recompute cost ratio
              + w_pressure  × S_pressure(b)   # eviction pressure penalty
              + w_sharing   × S_sharing(b)    # shared block bonus
              + w_phase     × S_phase(b)      # completion phase adjustment
              + w_tier      × S_tier(b)       # tier bandwidth factor

    Each sub-score ∈ [0, 1].  If ``score >= threshold`` → LOAD.

    **Default weights** (balanced): w_cost=0.35, w_pressure=0.20,
    w_sharing=0.20, w_phase=0.10, w_tier=0.15.  threshold=0.50.

    Parameters:
        weights: Dict of dimension → weight (auto-normalised).
        threshold: Score above which to load (default 0.50).
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        threshold: float = 0.50,
        chunk_tokens: int = 256,
    ) -> None:
        default_weights = {
            "cost": 0.35, "pressure": 0.20, "sharing": 0.20,
            "phase": 0.10, "tier": 0.15,
        }
        raw = weights or default_weights
        total = sum(raw.values())
        self.weights = {k: v / total for k, v in raw.items()} if total > 0 else default_weights
        self.threshold = threshold
        self._chunk_tokens = chunk_tokens
        # State
        self._eviction_rate_ema: float = 0.0
        self._eviction_count: int = 0
        self._last_step: int = 0
        self._load_count: int = 0
        self._recompute_count: int = 0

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
        block = hierarchy.get_block(block_id)
        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)

        # S_cost: load-vs-recompute cost ratio [0,1]
        # 1.0 = load much cheaper; 0.0 = recompute much cheaper
        max_cost = max(load_cost, recompute_cost, 1.0)
        s_cost = 1.0 - (load_cost / max_cost) if load_cost > 0 else 1.0
        s_cost = max(0.0, min(1.0, s_cost))

        # S_pressure: eviction pressure penalty [0,1]
        # 1.0 = no pressure (load freely); 0.0 = extreme pressure (avoid load)
        s_pressure = 1.0 / (1.0 + self._eviction_rate_ema * 5.0)

        # S_sharing: shared block bonus [0,1]
        # 1.0 = highly shared; 0.0 = private block
        s_sharing = 1.0 - 1.0 / (1.0 + (block.ref_count if block else 0))

        # S_phase: completion phase adjustment [0,1]
        # 0.0 = finished (don't load); 0.5 = near completion; 1.0 = active
        s_phase = 1.0
        if block is not None and finished_request_ids:
            if block.request_id in finished_request_ids:
                s_phase = 0.0
            elif active_request_ids and block.request_id not in active_request_ids:
                s_phase = 0.3

        # S_tier: tier bandwidth factor [0,1]
        # 1.0 = fast tier (CPU); 0.0 = slow tier (NVMe)
        s_tier = 1.0 if current_tier == CPU else 0.3

        score = (
            self.weights.get("cost", 0.35) * s_cost +
            self.weights.get("pressure", 0.20) * s_pressure +
            self.weights.get("sharing", 0.20) * s_sharing +
            self.weights.get("phase", 0.10) * s_phase +
            self.weights.get("tier", 0.15) * s_tier
        )

        return score >= self.threshold

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        # Scale chunk by eviction pressure
        base = self._chunk_tokens
        factor = 1.0 / (1.0 + self._eviction_rate_ema * 3.0)
        return max(32, int(base * factor))

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._recompute_count += 1

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._eviction_count += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        if self._last_step > 0 and current_step > self._last_step:
            steps = current_step - self._last_step
            rate = self._eviction_count / max(1, steps)
            alpha = 0.3
            self._eviction_rate_ema = alpha * rate + (1 - alpha) * self._eviction_rate_ema
            self._eviction_count = 0
        self._last_step = current_step

    def get_load_rate(self) -> float:
        total = self._load_count + self._recompute_count
        return min(1.0, total / max(1, total + 10))

    def get_stats(self) -> dict:
        total = self._load_count + self._recompute_count
        return {
            "weights": self.weights,
            "threshold": self.threshold,
            "eviction_rate_ema": round(self._eviction_rate_ema, 6),
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
            "recompute_ratio": round(self._recompute_count / max(1, total), 4),
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 3 — Online Adaptive Loading (本队核心创新)
# ═══════════════════════════════════════════════════════════════════════


class AdaptiveLoadOrRecompute(LoadingPolicy):
    """Online adaptive load-vs-recompute with regret-minimising safety margin.

    **Core innovation** (本队原创): Unlike the static ``LoadOrRecompute``
    with a hand-tuned safety_margin, this strategy learns the optimal
    margin **online** from counterfactual feedback.  No offline training,
    no per-workload manual tuning — the margin adapts continuously.

    **Algorithm** (synthesised from Exponentiated Gradient and ghost-queue
    counterfactual regret):

    1. **Ghost-miss tracking**: When a block is recomputed (cheaper than
       loading), track a counterfactual: "Would loading have been better?"
       If the same block is re-accessed N steps later and still in GPU
       (survived), then recompute was correct (saved I/O).  If the block
       was quickly evicted and its source block is re-accessed, the
       recompute decision may have been wrong (loading would have given
       longer GPU residency).

    2. **Counterfactual regret**: Each time a recomputed block is
       subsequently loaded or recomputed again, we accumulate "regret":
       - If it was recomputed but later needs loading again → regret
         for choosing recompute (should have loaded).
       - If loading was chosen but the block was quickly evicted → regret
         for loading (should have recomputed).

    3. **Exponentiated Gradient**: Two "experts" — Load and Recompute —
       maintain weights updated multiplicatively:

           w_load     ← w_load * exp(−η * regret_load)
           w_recompute ← w_recompute * exp(−η * regret_recompute)

       The safety_margin is derived from the weight ratio:

           safety_margin = w_load / max(w_recompute, ε)

    4. **ε-Greedy Exploration**: With probability ε, flip the decision
       to explore the alternative, preventing premature convergence.

    5. **Adaptive Learning Rate**: η increases when the decision
       oscillates (higher regret → faster adaptation), decreases when
       stable.

    Parameters:
        learning_rate: Initial EG step size (default 0.1).
        exploration_rate: ε for ε-greedy exploration (default 0.05).
        initial_margin: Starting safety_margin (default 1.2).
        history_size: Max ghost-miss entries to track (default 512).
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        exploration_rate: float = 0.05,
        initial_margin: float = 1.2,
        history_size: int = 512,
        chunk_tokens: int = 256,
    ) -> None:
        self.eta: float = learning_rate
        self.exploration_rate: float = exploration_rate
        self.safety_margin: float = initial_margin
        self._chunk_tokens: int = chunk_tokens
        self._history_size: int = max(64, history_size)

        # Expert weights
        self._w_load: float = 1.0
        self._w_recompute: float = 1.0

        # Ghost-miss registry: block_id → {"from_tier": t, "step": s, "decision": "load"|"recompute"}
        self._decision_log: dict[int, dict] = {}

        # Statistics
        self._load_count: int = 0
        self._recompute_count: int = 0
        self._load_regret: float = 0.0
        self._recompute_regret: float = 0.0
        self._margin_history: list[float] = []
        self._by_source: dict[str, dict[str, int]] = {}
        self._last_seen_step: int = 0

    # ── core API ──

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
        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)

        base_decision = load_cost <= recompute_cost * self.safety_margin

        # ε-Greedy exploration
        if random.random() < self.exploration_rate:
            base_decision = not base_decision

        # Record decision for counterfactual evaluation
        self._decision_log[block_id] = {
            "from_tier": current_tier,
            "step": current_step or 0,
            "decision": "load" if base_decision else "recompute",
            "load_cost": load_cost,
            "recompute_cost": recompute_cost,
        }

        # Prune old entries
        while len(self._decision_log) > self._history_size:
            oldest = next(iter(self._decision_log))
            del self._decision_log[oldest]

        return base_decision

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
        current_step: int | None = None,
    ) -> int:
        return self._chunk_tokens

    # ── lifecycle hooks ──

    def on_load(self, block_id: int, from_tier: int, size_bytes: int,
                current_step: int) -> None:
        self._load_count += 1
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["load"] += 1

        # Evaluate: was this a good load decision?
        log = self._decision_log.pop(block_id, None)
        if log is not None and log["decision"] == "load":
            # Load was chosen.  Check if it was justified.
            # Regret for loading: load_cost / recompute_cost ratio
            # If load was much more expensive than recompute, accumulate regret
            lc = log.get("load_cost", 0)
            rc = log.get("recompute_cost", 1)
            if rc > 0 and lc > rc:
                # We chose the more expensive option → regret
                regret = (lc - rc) / rc
                self._load_regret += regret

    def on_recompute(self, block_id: int, from_tier: int, size_bytes: int,
                     recompute_us: float, current_step: int) -> None:
        self._recompute_count += 1
        src = _source_tier_name(from_tier)
        self._by_source.setdefault(src, {"load": 0, "recompute": 0})
        self._by_source[src]["recompute"] += 1

        # Evaluate: was recompute the right choice?
        log = self._decision_log.pop(block_id, None)
        if log is not None and log["decision"] == "recompute":
            lc = log.get("load_cost", 0)
            rc = log.get("recompute_cost", 1)
            if lc > 0 and rc > lc * 0.5:
                # Recompute may not have been clearly cheaper → mild regret
                regret = max(0.0, (rc - lc * 0.5) / max(lc, 1))
                self._recompute_regret += regret

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        # Block was evicted from GPU.  If we loaded it, was it worth it?
        log = self._decision_log.get(block_id)
        if log is not None and log["decision"] == "load":
            # Compute actual residency: steps between load decision and eviction
            residency = max(1, self._last_seen_step - log.get("step", 0))
            if residency < 10:
                # Short residency → loading was wasteful
                regret = 0.5 * (1.0 - residency / 10.0)  # scale by how short
                self._load_regret += max(0.05, regret)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._last_seen_step = current_step
        # Every N accesses, update safety_margin via EG
        total = self._load_count + self._recompute_count
        if total > 0 and total % 20 == 0:
            self._update_margin()

    # ── online learning ──

    def _update_margin(self) -> None:
        """Exponentiated Gradient weight update."""
        self._margin_history.append(self.safety_margin)

        # Add small uniform regret to prevent weight collapse
        self._load_regret += 0.01
        self._recompute_regret += 0.01

        # EG update
        self._w_load *= math.exp(-self.eta * self._load_regret)
        self._w_recompute *= math.exp(-self.eta * self._recompute_regret)

        # Normalise
        total_w = self._w_load + self._w_recompute
        if total_w > 0:
            self._w_load /= total_w
            self._w_recompute /= total_w
        else:
            self._w_load = self._w_recompute = 0.5

        # safety_margin = w_load / w_recompute
        eps = 1e-6
        self.safety_margin = self._w_load / max(self._w_recompute, eps)

        # Reset accumulated regret
        self._load_regret = 0.0
        self._recompute_regret = 0.0

        # Adaptive η: if margin is oscillating, increase learning rate
        if len(self._margin_history) >= 3:
            recent = self._margin_history[-3:]
            if max(recent) - min(recent) > 0.5:
                self.eta = min(0.5, self.eta * 1.1)
            else:
                self.eta = max(0.01, self.eta * 0.95)

    # ── analysis interface ──

    def get_stats(self) -> dict:
        total = self._load_count + self._recompute_count
        return {
            "safety_margin": round(self.safety_margin, 4),
            "w_load": round(self._w_load, 4),
            "w_recompute": round(self._w_recompute, 4),
            "eta": round(self.eta, 4),
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
            "recompute_ratio": round(self._recompute_count / max(1, total), 4),
            "exploration_rate": self.exploration_rate,
            "by_source": dict(self._by_source),
            "margin_history": self._margin_history,
        }
