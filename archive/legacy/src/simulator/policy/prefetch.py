"""Prefetch policies for KV Cache management.

PrefetchPolicy decides which blocks to proactively load from CPU/NVMe into
GPU *before* they are accessed, exploiting idle bandwidth to reduce future
cache misses.  The interface mirrors EvictionPolicy/LoadingPolicy with
lifecycle hooks and online learning support.

Strategy phases:
  Phase 1 — Baseline:   NoPrefetch, SequentialPrefetch, NextTokenPrefetch
  Phase 2 — Advanced:   PriorityAware, Predictive, HistoryPattern,
                        BudgetAware, EvictionCoordinated
  Phase 3 — Adaptive:   AdaptivePrefetch (online accuracy feedback)

Stage 3 Phase 2 (Li Jinxuan): upgrade from 3 baseline to 9 production-grade
strategies with lifecycle hooks, pattern learning, and online adaptation.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from typing import List, TYPE_CHECKING

from src.simulator.policy.base import PrefetchPolicy
from src.simulator.memory.hierarchy import GPU, CPU, NVME

if TYPE_CHECKING:
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _is_candidate(block_id: int, hierarchy: "MemoryHierarchy") -> bool:
    """Return True if *block_id* is in CPU or NVMe (can be prefetched to GPU)."""
    loc = hierarchy.locate(block_id)
    return loc is not None and loc > GPU


def _block_priority(block_id: int, hierarchy: "MemoryHierarchy") -> float:
    """Compute a priority score for prefetch: higher = more valuable."""
    block = hierarchy.get_block(block_id)
    if block is None:
        return 0.0
    # Value = sharedness × frequency / size
    s_shared = 1.0 + block.ref_count  # shared blocks benefit more from prefetch
    s_freq = 1.0 + math.log2(1 + block.access_count)  # log-scale to avoid dominance
    s_size = 1.0 / max(1, block.token_count)  # smaller blocks are cheaper
    return s_shared * s_freq * s_size


# ═══════════════════════════════════════════════════════════════════════
# Phase 1 — Baseline Strategies (enhanced with lifecycle hooks)
# ═══════════════════════════════════════════════════════════════════════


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
        finished_request_ids: "frozenset[str] | None" = None,
        eviction_pressure: float = 0.0,
        loading_pressure: float = 0.0,
    ) -> List[int]:
        return []

    def get_stats(self) -> dict:
        return {"strategy": "no-prefetch", "prefetch_issued": 0}


class SequentialPrefetch(PrefetchPolicy):
    """Prefetch blocks belonging to active requests in FIFO order.

    For each active request (round-robin), prefetch its blocks that
    are currently in CPU/NVMe back into GPU, up to the available capacity.
    Skips blocks from finished requests.

    Enhanced with lifecycle tracking and priority tiebreaking.
    """

    def __init__(self) -> None:
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0
        self._round_robin_idx: int = 0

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
        if gpu_free <= 0:
            return []

        prefetch_list: List[int] = []
        finished = finished_request_ids or frozenset()
        active = [r for r in active_requests if r.is_active()]

        if not active:
            return []

        # Round-robin start: rotate through requests
        start = self._round_robin_idx % len(active)
        ordered = active[start:] + active[:start]
        self._round_robin_idx = (self._round_robin_idx + 1) % max(1, len(active))

        for req in ordered:
            if req.request_id in finished:
                continue
            for bid in req.allocated_blocks:
                if bid in prefetch_list:
                    continue
                if _is_candidate(bid, hierarchy):
                    prefetch_list.append(bid)
                    gpu_free -= 1
                    if gpu_free <= 0:
                        return prefetch_list

        return prefetch_list

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_prefetch_pressure(self) -> float:
        """Report prefetch activity level."""
        return min(1.0, self._issued / max(1, self._issued + 20))

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
        }


class NextTokenPrefetch(PrefetchPolicy):
    """Prefetch the most recently used blocks of active requests.

    Prioritises requests closest to finishing (shortest remaining output),
    on the theory that finishing a request frees all its blocks quickly.
    Enhanced with shared-block bonus: shared blocks get prefetched first
    because they benefit multiple requests.

    Parameters:
        shared_boost: Multiplier for shared-block priority (default 2.0).
    """

    def __init__(self, shared_boost: float = 2.0) -> None:
        self.shared_boost = shared_boost
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()

        # Sort by remaining output length (ascending — finish soon first)
        sorted_requests = sorted(
            [r for r in active_requests if r.is_active() and r.request_id not in finished],
            key=lambda r: r.max_output_len - r.current_step,
        )

        # Collect candidates with priority scores
        candidates: list[tuple[float, int]] = []  # (score, block_id)
        for req in sorted_requests:
            for bid in req.allocated_blocks:
                if _is_candidate(bid, hierarchy):
                    priority = _block_priority(bid, hierarchy)
                    block = hierarchy.get_block(bid)
                    if block is not None and block.ref_count > 1:
                        priority *= self.shared_boost
                    candidates.append((priority, bid))

        # Sort by priority descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        prefetch_list: List[int] = []
        for _, bid in candidates:
            prefetch_list.append(bid)
            gpu_free -= 1
            if gpu_free <= 0:
                break

        return prefetch_list

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_prefetch_pressure(self) -> float:
        return min(1.0, self._issued / max(1, self._issued + 20))

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
            "shared_boost": self.shared_boost,
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 2 — Advanced Prefetch Strategies (Li Jinxuan)
# ═══════════════════════════════════════════════════════════════════════


class PriorityAwarePrefetch(PrefetchPolicy):
    """Prefetch blocks with highest priority scores first.

    Computes a multi-factor priority score per candidate block and
    prefetches in descending priority order.  This naturally favours:

    - Shared blocks (high ref_count) — one prefetch benefits N requests.
    - Hot blocks (high access_count) — frequent reuse justifies the cost.
    - Small blocks (low token_count) — cheaper to move, faster ROI.
    - Active-request blocks (skip finished request blocks entirely).

    Parameters:
        max_per_step: Maximum blocks to prefetch per step (default unlimited).
    """

    def __init__(self, max_per_step: int = 0) -> None:
        self.max_per_step = max_per_step  # 0 = unlimited
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()
        active_ids = {r.request_id for r in active_requests if r.is_active()}

        # Collect all prefetch candidates
        candidates: list[tuple[float, int]] = []
        seen: set[int] = set()

        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            for bid in req.allocated_blocks:
                if bid in seen or not _is_candidate(bid, hierarchy):
                    continue
                seen.add(bid)
                priority = _block_priority(bid, hierarchy)
                candidates.append((priority, bid))

        # Sort by priority descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        limit = min(gpu_free, self.max_per_step) if self.max_per_step > 0 else gpu_free
        prefetch_list = [bid for _, bid in candidates[:limit]]
        return prefetch_list

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_prefetch_pressure(self) -> float:
        return min(1.0, self._issued / max(1, self._issued + 20))

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
            "max_per_step": self.max_per_step,
        }


class PredictivePrefetch(PrefetchPolicy):
    """Predict future accesses from recent access history.

    Maintains a sliding window of recently accessed blocks and uses
    frequency-based prediction: blocks that have been accessed multiple
    times recently are likely to be accessed again soon.

    **Algorithm**:

    1. Track last *window_size* block accesses (global queue).
    2. Count access frequency within the window for each candidate.
    3. Prefetch blocks with the highest recent-access count that are
       currently outside GPU.
    4. Decay old entries naturally as the window slides.

    This is a lightweight "recency-density" heuristic — simpler than
    full Markov-chain prediction but effective for repetitive access
    patterns (multi-turn dialogue, RAG with shared documents).

    Parameters:
        window_size: Number of recent accesses to track (default 256).
    """

    def __init__(self, window_size: int = 256) -> None:
        self.window_size = max(16, window_size)
        self._access_window: deque[int] = deque(maxlen=self.window_size)
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        # Count recent access frequency
        freq: dict[int, int] = defaultdict(int)
        for bid in self._access_window:
            freq[bid] += 1

        # Collect candidates with their recent frequency
        candidates: list[tuple[int, int]] = []  # (frequency, block_id)
        finished = finished_request_ids or frozenset()
        seen: set[int] = set()

        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            for bid in req.allocated_blocks:
                if bid in seen or not _is_candidate(bid, hierarchy):
                    continue
                seen.add(bid)
                f = freq.get(bid, 0)
                if f > 0:
                    candidates.append((f, bid))

        # Sort by frequency descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        prefetch_list: list[int] = []
        for _, bid in candidates:
            prefetch_list.append(bid)
            gpu_free -= 1
            if gpu_free <= 0:
                break

        # Fallback: if no recent-access candidates, use sequential
        if not prefetch_list and active_requests:
            for req in active_requests:
                if req.request_id in finished:
                    continue
                for bid in req.allocated_blocks:
                    if _is_candidate(bid, hierarchy):
                        prefetch_list.append(bid)
                        gpu_free -= 1
                        if gpu_free <= 0:
                            return prefetch_list

        return prefetch_list

    # ── lifecycle hooks ──

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Record every access for prediction."""
        self._access_window.append(block_id)

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_prefetch_pressure(self) -> float:
        return min(1.0, self._issued / max(1, self._issued + 20))

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
            "window_size": self.window_size,
            "tracked_accesses": len(self._access_window),
        }


class HistoryPatternPrefetch(PrefetchPolicy):
    """Prefetch based on learned per-request access sequences.

    **Motivation**: Different request types have different access patterns:
    - Multi-turn dialogue: growing context, always accesses blocks 0..N.
    - RAG: accesses shared document prefix, then query-specific blocks.
    - Beam search: all beams share the same prompt prefix.

    This strategy tracks per-request access order and detects when the
    current access sequence matches a previously seen pattern.  When a
    match is found, it prefetches the "next" blocks in that pattern.

    **Algorithm**:

    1. Maintain a per-request queue of recently accessed block_ids.
    2. Build a transition table: (block_A, block_B) → count (how often
       B is accessed after A in the same request).
    3. At scheduling time, for each active request's most recently
       accessed block, look up the top-K most frequent successors.
    4. Prefetch those successors if they are outside GPU.

    Parameters:
        sequence_depth: How many recent blocks to track per request (default 8).
        top_k: How many successor predictions per block (default 4).
    """

    def __init__(self, sequence_depth: int = 8, top_k: int = 4) -> None:
        self.sequence_depth = max(2, sequence_depth)
        self.top_k = max(1, top_k)
        # Per-request recent access sequence
        self._req_history: dict[str, deque[int]] = {}
        # Transition table: (from_block, to_block) → count
        self._transitions: dict[tuple[int, int], int] = defaultdict(int)
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()
        prefetch_list: list[int] = []

        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            if gpu_free <= 0:
                break

            # Get this request's most recently accessed blocks
            hist = self._req_history.get(req.request_id)
            if not hist:
                continue

            # For each recent block, predict successors
            predicted: set[int] = set()
            for recent_bid in list(hist)[-self.sequence_depth // 2:]:
                # Find top-K successors
                succs: list[tuple[int, int]] = []
                for (src, dst), count in self._transitions.items():
                    if src == recent_bid:
                        succs.append((count, dst))
                succs.sort(key=lambda x: x[0], reverse=True)

                for _, succ in succs[:self.top_k]:
                    if succ not in predicted and _is_candidate(succ, hierarchy):
                        predicted.add(succ)
                        prefetch_list.append(succ)
                        gpu_free -= 1
                        if gpu_free <= 0:
                            return prefetch_list

        return prefetch_list

    # ── lifecycle hooks ──

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Track per-request access sequences and update transition table."""
        # Look up request_id from the tier's block metadata
        block = tier.blocks.get(block_id)
        if block is None:
            return
        rid = block.request_id

        # Append to per-request history
        if rid not in self._req_history:
            self._req_history[rid] = deque(maxlen=self.sequence_depth)
        hist = self._req_history[rid]

        # Update transition: previous block → current block
        if len(hist) > 0:
            prev = hist[-1]
            self._transitions[(prev, block_id)] += 1

        hist.append(block_id)

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "transitions_tracked": len(self._transitions),
            "sequence_depth": self.sequence_depth,
        }


class BudgetAwarePrefetch(PrefetchPolicy):
    """Limit prefetch to a data-transfer budget per step.

    **Motivation**: Prefetch competes with on-demand loading for PCIe/NVMe
    bandwidth.  A blind greedy prefetcher can saturate the bus, increasing
    latency for critical demand loads.  This strategy imposes a per-step
    data-transfer budget and prioritises prefetch candidates within it.

    **Budget formula**::

        available_bw = total_bw - estimated_demand_bw
        budget_bytes = available_bw * step_interval_us

    The budget is split among candidates in priority order until exhausted.

    Parameters:
        budget_mb_per_step: Maximum MB to prefetch per step (default 10.0).
    """

    def __init__(self, budget_mb_per_step: float = 10.0, inner: PrefetchPolicy | None = None) -> None:
        self.budget_mb_per_step = budget_mb_per_step
        self._inner: PrefetchPolicy = inner or PriorityAwarePrefetch()
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0
        self._total_bytes: int = 0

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
        if gpu_free <= 0:
            return []

        # Get candidates from inner policy
        candidates = self._inner.schedule(
            hierarchy, active_requests, current_step, gpu_free,
            finished_request_ids=finished_request_ids,
            eviction_pressure=eviction_pressure,
            loading_pressure=loading_pressure,
        )

        # Apply budget constraint
        budget_bytes = self.budget_mb_per_step * 1024 * 1024
        prefetch_list: list[int] = []
        bytes_used: int = 0

        # Estimate block bytes via hierarchy's bytes_per_block if available
        bytes_per_block = getattr(hierarchy, 'bytes_per_block', 256 * 1024)
        # Rough per-token: bytes_per_block / typical block_size(16)
        bytes_per_token = bytes_per_block / 16.0 if bytes_per_block > 0 else 16384.0

        for bid in candidates:
            block = hierarchy.get_block(bid)
            if block is None:
                continue
            if bytes_per_token > 0:
                block_bytes = block.token_count * bytes_per_token
            else:
                block_bytes = 256 * 1024  # fallback: ~256 KB per block
            if bytes_used + block_bytes > budget_bytes:
                continue
            prefetch_list.append(bid)
            bytes_used += block_bytes

        return prefetch_list

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)
        self._inner.on_prefetch_issued(block_ids, current_step)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1
        self._inner.on_prefetch_hit(block_id, current_step)

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1
        self._inner.on_prefetch_waste(block_id, current_step)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._inner.on_evict(block_id, tier)

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "budget_mb_per_step": self.budget_mb_per_step,
            "inner_stats": self._inner.get_stats(),
        }


class EvictionCoordinatedPrefetch(PrefetchPolicy):
    """Avoid prefetching blocks that the eviction policy will soon evict.

    **Motivation**: If the eviction policy is aggressive (e.g., SIEVE
    quickly evicts one-hit wonders), prefetching blocks that don't meet
    the eviction policy's retention criteria wastes bandwidth.  This
    strategy coordinates with the eviction policy by skipping blocks
    that match known eviction patterns.

    **Heuristics** (does not require direct eviction policy API):

    - Skip blocks from finished requests (dead weight).
    - Skip blocks with access_count == 0 (one-hit wonders).
    - Skip blocks with low ref_count under high eviction pressure.
    - Under high eviction pressure (>0.1), reduce overall prefetch.

    Parameters:
        min_access_count: Minimum accesses for prefetch eligibility (default 1).
        skip_finished: Skip blocks from finished requests (default True).
    """

    def __init__(self, min_access_count: int = 1, skip_finished: bool = True,
                 inner: PrefetchPolicy | None = None) -> None:
        self.min_access_count = min_access_count
        self.skip_finished = skip_finished
        self._inner: PrefetchPolicy = inner or PriorityAwarePrefetch()
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        # Under high eviction pressure, reduce capacity
        if eviction_pressure > 0.1:
            gpu_free = max(0, int(gpu_free * (1.0 - eviction_pressure)))

        # Under high loading pressure, also back off (avoid bandwidth contention)
        if loading_pressure > 0.05:
            gpu_free = max(0, int(gpu_free * (1.0 - loading_pressure * 2.0)))

        if gpu_free <= 0:
            return []

        # Get candidates from inner policy
        candidates = self._inner.schedule(
            hierarchy, active_requests, current_step, gpu_free,
            finished_request_ids=finished_request_ids,
            eviction_pressure=eviction_pressure,
            loading_pressure=loading_pressure,
        )

        finished = finished_request_ids or frozenset()

        # Filter candidates
        prefetch_list: list[int] = []
        for bid in candidates:
            block = hierarchy.get_block(bid)
            if block is None:
                continue

            # Skip finished request blocks
            if self.skip_finished and block.request_id in finished:
                continue

            # Skip one-hit wonders
            if block.access_count < self.min_access_count:
                continue

            # Under pressure, skip low-sharing blocks
            if eviction_pressure > 0.05 and block.ref_count <= 1:
                continue

            prefetch_list.append(bid)
            gpu_free -= 1
            if gpu_free <= 0:
                break

        return prefetch_list

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._inner.on_evict(block_id, tier)

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
            "min_access_count": self.min_access_count,
            "inner_stats": self._inner.get_stats(),
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 2b — Composite and Specialised Prefetch Strategies
# ═══════════════════════════════════════════════════════════════════════


class CompletionAwarePrefetch(PrefetchPolicy):
    """Skip prefetch for blocks from near-completion and finished requests.

    **Motivation**: Prefetching blocks for a request that will finish in
    2 steps wastes bandwidth — those blocks would be freed soon anyway.
    This strategy focuses prefetch bandwidth on long-running requests
    that will actually benefit from having blocks in GPU.

    **Decision**:
    - Finished request blocks → skip entirely (dead weight).
    - Near-completion (< *near_threshold* tokens left) private blocks → skip.
    - All other blocks → delegate to inner policy.

    Parameters:
        near_threshold: Tokens remaining to skip prefetch (default 10).
        inner: Inner prefetch policy for fallback (default PriorityAwarePrefetch).
    """

    def __init__(self, near_threshold: int = 10,
                 inner: PrefetchPolicy | None = None) -> None:
        self.near_threshold = near_threshold
        self._inner = inner or PriorityAwarePrefetch()
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0
        self._skipped: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()

        # Filter active requests: skip near-completion
        long_running = []
        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            remaining = req.max_output_len - req.current_step
            if remaining <= self.near_threshold:
                self._skipped += 1
                continue
            long_running.append(req)

        if not long_running:
            return []

        # Delegate filtered requests to inner policy
        return self._inner.schedule(
            hierarchy, long_running, current_step, gpu_free,
            finished_request_ids=finished_request_ids,
            eviction_pressure=eviction_pressure,
            loading_pressure=loading_pressure,
        )

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)
        self._inner.on_prefetch_issued(block_ids, current_step)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1
        self._inner.on_prefetch_hit(block_id, current_step)

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1
        self._inner.on_prefetch_waste(block_id, current_step)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._inner.on_evict(block_id, tier)

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued, "hits": self._hits,
            "waste": self._waste, "skipped": self._skipped,
            "accuracy": round(self._hits / max(1, total), 4),
            "near_threshold": self.near_threshold,
            "inner_stats": self._inner.get_stats(),
        }


class LookaheadPrefetch(PrefetchPolicy):
    """Prefetch by looking ahead in the chunk-hash chain.

    **Motivation**: KV blocks form chains via ``parent_chunk_hash`` →
    ``chunk_hash`` relationships.  When block with hash H is accessed,
    blocks whose ``parent_chunk_hash == H`` are its "children" and are
    likely to be accessed next in the sequence.  This strategy exploits
    chain topology for prediction, unlike ``PredictivePrefetch`` which
    relies purely on recency.

    **Algorithm**:
    1. Maintain an index: chunk_hash → {child block_ids}.
    2. On access, look up children of the accessed block's chunk_hash.
    3. Prefetch children that are outside GPU.
    4. Fall back to inner policy when no chain data is available.

    Parameters:
        inner: Fallback prefetch policy (default PriorityAwarePrefetch).
    """

    def __init__(self, inner: PrefetchPolicy | None = None) -> None:
        self._inner = inner or PriorityAwarePrefetch()
        # chunk_hash → set of child block_ids
        self._children_index: dict[str, set[int]] = defaultdict(set)
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()
        prefetch_list: list[int] = []

        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            if gpu_free <= 0:
                break

            # For each allocated block, look up children in the chain
            for bid in req.allocated_blocks:
                block = hierarchy.get_block(bid)
                if block is None or block.chunk_hash is None:
                    continue
                children = self._children_index.get(block.chunk_hash, set())
                for child_bid in children:
                    if child_bid in prefetch_list:
                        continue
                    if _is_candidate(child_bid, hierarchy):
                        prefetch_list.append(child_bid)
                        gpu_free -= 1
                        if gpu_free <= 0:
                            return prefetch_list

        # Fallback to inner policy
        if not prefetch_list and gpu_free > 0:
            return self._inner.schedule(
                hierarchy, active_requests, current_step, gpu_free,
                finished_request_ids=finished_request_ids,
                eviction_pressure=eviction_pressure,
                loading_pressure=loading_pressure,
            )

        return prefetch_list

    # ── lifecycle hooks ──

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Build the parent→child index on every access."""
        block = tier.blocks.get(block_id)
        if block is None or block.parent_chunk_hash is None:
            return
        # This block is a child of parent_chunk_hash → index it
        self._children_index[block.parent_chunk_hash].add(block_id)

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        # Clean up index entries for evicted blocks
        block = tier.blocks.get(block_id)
        if block is not None and block.parent_chunk_hash is not None:
            children = self._children_index.get(block.parent_chunk_hash)
            if children:
                children.discard(block_id)

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "issued": self._issued, "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "indexed_hashes": len(self._children_index),
            "total_children": sum(len(v) for v in self._children_index.values()),
            "inner_stats": self._inner.get_stats(),
        }


class HybridPrefetch(PrefetchPolicy):
    """Multi-factor weighted scoring for prefetch candidate selection.

    **Motivation**: Individual prefetch strategies each capture one
    dimension (PriorityAware tracks sharing, Predictive tracks recency,
    EvictionCoordinated filters by eviction risk).  HybridPrefetch
    combines them into a single weighted score, like ``HybridEviction``
    does for eviction and ``HybridLoading`` does for loading.

    **Score formula** (higher score → prefetch first)::

        score = w_priority  × S_priority(b)
              + w_recency   × S_recency(b)
              + w_sharing   × S_sharing(b)
              + w_phase     × S_phase(b)
              + w_cost      × S_cost(b)

    Each sub-score ∈ [0, 1].  Candidates sorted by descending score,
    top-K are prefetched.

    **Default weights** (balanced): w_priority=0.30, w_recency=0.20,
    w_sharing=0.25, w_phase=0.10, w_cost=0.15.

    Parameters:
        weights: Dict of dimension → weight (auto-normalised).
    """

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        default_weights = {
            "priority": 0.30, "recency": 0.20, "sharing": 0.25,
            "phase": 0.10, "cost": 0.15,
        }
        raw = weights or default_weights
        total = sum(raw.values())
        self.weights = {k: v / total for k, v in raw.items()} if total > 0 else default_weights
        # State
        self._access_window: deque[int] = deque(maxlen=256)
        self._access_freq: dict[int, int] = defaultdict(int)
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0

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
        if gpu_free <= 0:
            return []

        finished = finished_request_ids or frozenset()

        # Collect candidates with scores
        scored: list[tuple[float, int]] = []
        seen: set[int] = set()

        for req in active_requests:
            if not req.is_active() or req.request_id in finished:
                continue
            for bid in req.allocated_blocks:
                if bid in seen or not _is_candidate(bid, hierarchy):
                    continue
                seen.add(bid)
                block = hierarchy.get_block(bid)
                if block is None:
                    continue

                # S_priority: block priority (sharing × frequency / size)
                s_priority = min(1.0, _block_priority(bid, hierarchy) / 10.0)

                # S_recency: access frequency in recent window [0,1]
                freq = self._access_freq.get(bid, 0)
                s_recency = min(1.0, freq / max(1, max(self._access_freq.values(), default=1)))

                # S_sharing: shared block bonus [0,1]
                s_sharing = 1.0 - 1.0 / (1.0 + block.ref_count)

                # S_phase: completion phase [0,1]
                remaining = req.max_output_len - req.current_step
                s_phase = 1.0 if remaining > 20 else remaining / 20.0

                # S_cost: migration cost [0,1] — cheaper to prefetch = higher
                loc = hierarchy.locate(bid)
                cost = hierarchy.migration_cost_us(bid, loc or CPU, GPU) if loc is not None else 1000.0
                s_cost = 1.0 / (1.0 + cost / 100.0)

                score = (
                    self.weights.get("priority", 0.30) * s_priority +
                    self.weights.get("recency", 0.20) * s_recency +
                    self.weights.get("sharing", 0.25) * s_sharing +
                    self.weights.get("phase", 0.10) * s_phase +
                    self.weights.get("cost", 0.15) * s_cost
                )
                scored.append((score, bid))

        scored.sort(key=lambda x: x[0], reverse=True)
        prefetch_list = [bid for _, bid in scored[:gpu_free]]
        return prefetch_list

    # ── lifecycle hooks ──

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._access_window.append(block_id)
        self._access_freq[block_id] = self._access_freq.get(block_id, 0) + 1
        # Prune old entries to prevent unbounded memory growth
        if len(self._access_freq) > 2000:
            # Keep only the top 1000 most-accessed blocks
            top = sorted(self._access_freq.items(), key=lambda x: x[1], reverse=True)[:1000]
            self._access_freq = dict(top)

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "weights": self.weights,
            "issued": self._issued, "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
        }


# ═══════════════════════════════════════════════════════════════════════
# Phase 3 — Online Adaptive Prefetch (本队核心创新)
# ═══════════════════════════════════════════════════════════════════════


class AdaptivePrefetch(PrefetchPolicy):
    """Online adaptive prefetch with accuracy-feedback aggressiveness.

    **Core innovation** (本队原创): Prefetch aggressiveness is a spectrum
    — too little and you miss opportunities; too much and you waste
    bandwidth.  This strategy learns the optimal level online from
    hit/waste feedback using a simple control loop.

    **Algorithm**:

    1. **Aggressiveness score** ``α`` ∈ [0, 1] controls how many blocks
       to prefetch each step: ``max_prefetch = α * gpu_free``.

    2. **Feedback signal**: After each step, compute:
       - ``hit_rate`` = prefetch_hits / prefetch_issued (EMA).
       - ``waste_rate`` = prefetch_waste / prefetch_issued (EMA).

    3. **Control update** (every ``update_interval`` steps):
       - If waste_rate > *waste_threshold* → decrease α (too aggressive).
       - If hit_rate < *hit_target* → increase α (too conservative).
       - Otherwise → keep α (Goldilocks zone).

    4. **Step size adaptation**: Larger steps when far from target,
       smaller steps near equilibrium.

    5. **ε-Greedy Exploration**: With probability ε, randomly perturb α
       to explore the space.

    Parameters:
        initial_alpha: Starting aggressiveness (default 0.5).
        waste_threshold: Max acceptable waste rate (default 0.3).
        hit_target: Minimum desired hit rate (default 0.3).
        update_interval: Steps between α updates (default 20).
        exploration_rate: ε for exploration (default 0.05).
    """

    def __init__(
        self,
        initial_alpha: float = 0.5,
        waste_threshold: float = 0.3,
        hit_target: float = 0.3,
        update_interval: int = 20,
        exploration_rate: float = 0.05,
        inner: PrefetchPolicy | None = None,
    ) -> None:
        self.alpha: float = max(0.1, min(1.0, initial_alpha))
        self.waste_threshold = waste_threshold
        self.hit_target = hit_target
        self.update_interval = max(5, update_interval)
        self.exploration_rate = exploration_rate
        self._inner: PrefetchPolicy = inner or PriorityAwarePrefetch()

        # Windowed tracking (last N events, not cumulative)
        self._hit_rate_ema: float = 0.0
        self._waste_rate_ema: float = 0.0
        self._issued: int = 0
        self._hits: int = 0
        self._waste: int = 0
        self._recent_hits: int = 0
        self._recent_waste: int = 0
        self._steps: int = 0
        self._alpha_history: list[float] = []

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
        if gpu_free <= 0:
            return []

        # Calculate effective gpu_free under current α
        effective_free = max(1, int(gpu_free * self.alpha))

        # Loading pressure reduces effective free (bandwidth contention)
        if loading_pressure > 0.05:
            effective_free = max(1, int(effective_free * (1.0 - loading_pressure * 2.0)))

        # ε-Greedy exploration: randomly scale α
        if random.random() < self.exploration_rate:
            effective_free = max(1, int(gpu_free * random.uniform(0.1, 1.0)))

        # Delegate to inner policy with adjusted capacity
        prefetch_ids = self._inner.schedule(
            hierarchy, active_requests, current_step, effective_free,
            finished_request_ids=finished_request_ids,
            eviction_pressure=eviction_pressure,
            loading_pressure=loading_pressure,
        )

        self._steps += 1

        # Periodic α update
        if self._steps % self.update_interval == 0:
            self._update_alpha()

        return prefetch_ids

    # ── lifecycle hooks ──

    def on_prefetch_issued(self, block_ids: List[int], current_step: int) -> None:
        self._issued += len(block_ids)
        self._inner.on_prefetch_issued(block_ids, current_step)

    def on_prefetch_hit(self, block_id: int, current_step: int) -> None:
        self._hits += 1
        self._inner.on_prefetch_hit(block_id, current_step)
        # Update EMA using windowed rate (last N steps, not cumulative)
        self._recent_hits += 1

    def on_prefetch_waste(self, block_id: int, current_step: int) -> None:
        self._waste += 1
        self._inner.on_prefetch_waste(block_id, current_step)
        self._recent_waste += 1

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        self._inner.on_evict(block_id, tier)

    # ── control logic ──

    def _update_alpha(self) -> None:
        """PI-style control update for α using windowed hit/waste rates."""
        self._alpha_history.append(self.alpha)

        # Compute windowed rates (last update_interval worth of events)
        window_total = max(1, self._recent_hits + self._recent_waste)
        window_hit_rate = self._recent_hits / window_total
        window_waste_rate = self._recent_waste / window_total

        # EMA smooth the windowed rates
        alpha_ema = 0.5
        if self._recent_hits + self._recent_waste > 0:
            self._hit_rate_ema = alpha_ema * window_hit_rate + (1 - alpha_ema) * self._hit_rate_ema
            self._waste_rate_ema = alpha_ema * window_waste_rate + (1 - alpha_ema) * self._waste_rate_ema

        # Reset window counters
        self._recent_hits = 0
        self._recent_waste = 0

        error = 0.0
        if self._waste_rate_ema > self.waste_threshold:
            error -= (self._waste_rate_ema - self.waste_threshold)
        if self._hit_rate_ema < self.hit_target:
            error += (self.hit_target - self._hit_rate_ema)

        # Adaptive step size: larger error → larger step
        step = 0.05 * (1.0 + abs(error) * 2.0)
        self.alpha = max(0.1, min(1.0, self.alpha + step * (1.0 if error > 0 else -1.0)))

    def get_stats(self) -> dict:
        total = self._issued
        return {
            "alpha": round(self.alpha, 4),
            "hit_rate_ema": round(self._hit_rate_ema, 4),
            "waste_rate_ema": round(self._waste_rate_ema, 4),
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
            "accuracy": round(self._hits / max(1, total), 4),
            "waste_rate": round(self._waste / max(1, total), 4),
            "alpha_history": self._alpha_history,
            "inner_stats": self._inner.get_stats(),
        }
