"""Eviction policies for KV Cache management.

When a tier is full, the eviction policy selects which block(s) to
victimize.  Different policies make different trade-offs between
recency, frequency, and request-awareness.

Stage 3 Phase 2 (Gao Zhiyuan): SharedAwareEviction, CompletionAwareEviction,
PrefixChainEviction, and HybridEviction advance beyond LRU/LFU/FIFO/Greedy
by incorporating prefix sharing, request completion, chain topology, and
multi-factor scoring respectively.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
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
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        return tier.peek_lru()


class LFUEviction(EvictionPolicy):
    """Least Frequently Used — evict the block with the fewest total accesses.

    Ties are broken by LRU (among blocks with the same count, the one
    with the oldest last-access is chosen).
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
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

    Maintains its own FIFO queue since ``tier.lru_order`` is reordered
    by ``touch()`` on access (violating pure FIFO semantics).
    """

    def __init__(self) -> None:
        self._fifo: deque[int] = deque()

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Record insertion order."""
        self._fifo.append(block_id)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Remove from FIFO queue (may have already been popped by select_victim)."""
        try:
            self._fifo.remove(block_id)
        except ValueError:
            pass

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None
        # Find the oldest-inserted block still in the tier
        while self._fifo:
            bid = self._fifo[0]
            if bid in tier.blocks:
                return bid
            self._fifo.popleft()  # stale entry
        # Fallback: use LRU order
        return tier.peek_lru()


class GreedyEviction(EvictionPolicy):
    """Greedy request-aware eviction — prefer evicting blocks belonging to
    finished requests, then blocks from the longest-running request.

    This is a simple domain-aware heuristic: blocks of completed requests
    are useless; blocks of requests that still have a long way to go will
    be needed again soon.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Prefer blocks from finished requests (LRU among them)
        if finished_request_ids:
            finished = [b for b in tier.blocks
                       if tier.blocks[b].request_id in finished_request_ids]
            if finished:
                return min(finished, key=lambda b: tier.blocks[b].last_access_step)

        # Fallback: blocks with very low access count are likely stale
        stale = [b for b in tier.blocks if tier.blocks[b].access_count <= 1]
        if stale:
            return min(stale, key=lambda b: tier.blocks[b].last_access_step)

        # Fallback to LRU
        return tier.peek_lru()


# ═══════════════════════════════════════════════════════════════════════
# Stage 3 Phase 2 — Advanced Eviction Strategies (Gao Zhiyuan)
# ═══════════════════════════════════════════════════════════════════════


class SharedAwareEviction(EvictionPolicy):
    """Evict blocks with the lowest sharing count first.

    **Motivation**: In prefix-caching workloads, some blocks are shared
    across many requests (e.g., system prompts, RAG document prefixes).
    Evicting a highly-shared block hurts all future requests that depend
    on it.  This policy preserves blocks with higher ``ref_count``.

    **Scoring**: Primary key = ``ref_count`` (ascending — evict unshared
    blocks first).  Secondary key = ``last_access_step`` (ascending — LRU
    tiebreaker among blocks with equal sharing count).

    This policy only uses metadata available in real systems: ref_count
    is equivalent to vLLM's block reference counter.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        def _score(bid: int) -> tuple:
            block = tier.blocks[bid]
            # Primary: ref_count (ascending — unshared first)
            # Secondary: last_access_step (ascending — older first)
            return (block.ref_count, block.last_access_step)

        return min(tier.blocks.keys(), key=_score)


class CompletionAwareEviction(EvictionPolicy):
    """Prefer evicting blocks belonging to completed requests.

    **Motivation**: Once a request finishes generating, its private blocks
    are dead weight.  Blocks still belonging to active requests should be
    preserved.  This is especially effective in multi-request serving where
    short requests complete early while long-running requests still need
    their history.

    **Priority tiers**:
      1. Blocks from FINISHED requests → immediate eviction candidates.
      2. Blocks from active requests with low access count → likely stale.
      3. LRU fallback among remaining blocks.

    Uses ``finished_request_ids`` from the engine for authoritative phase
    information, falling back to access-count heuristic when that data is
    unavailable.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Tier 1: blocks from finished requests (prefer LRU among them)
        if finished_request_ids:
            finished = [b for b in tier.blocks
                       if tier.blocks[b].request_id in finished_request_ids]
            if finished:
                return min(finished, key=lambda b: tier.blocks[b].last_access_step)

        # Tier 2: blocks with access_count <= 1 (likely stale, LRU among them)
        stale = [b for b in tier.blocks if tier.blocks[b].access_count <= 1]
        if stale:
            return min(stale, key=lambda b: tier.blocks[b].last_access_step)

        # Tier 3: LRU fallback
        return tier.peek_lru()


class PrefixChainEviction(EvictionPolicy):
    """Evict blocks that break the fewest prefix chains.

    **Motivation**: KV blocks form chains via ``parent_chunk_hash``.
    Evicting a block in the middle of a chain breaks the dependency for
    all downstream blocks, forcing them to be recomputed or reloaded
    from scratch.  This policy prefers evicting *leaf* blocks (those with
    few or no dependents) over *interior* blocks.

    **Scoring**: For each block, count how many blocks in *tier* list it
    as their ``parent_chunk_hash``.  Fewer dependents → lower score →
    evicted first.  LRU breaks ties.

    **Cost**: O(N²) worst-case scan of the tier's blocks.  The tier
    capacity is typically < 256 blocks, so this is acceptable for
    simulation.  A production implementation would maintain a reverse
    dependency index updated on block placement/removal.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Build a reverse dependency count: how many blocks list each
        # block's chunk_hash as their parent_chunk_hash.
        dependents_of: dict[str, int] = {}
        for bid, block in tier.blocks.items():
            if block.parent_chunk_hash is not None:
                ph = block.parent_chunk_hash
                dependents_of[ph] = dependents_of.get(ph, 0) + 1

        def _score(bid: int) -> tuple:
            block = tier.blocks[bid]
            n_deps = dependents_of.get(block.chunk_hash, 0) if block.chunk_hash else 0
            # Primary: dependent count (ascending — fewer dep'ts evicted first)
            # Secondary: last_access_step (ascending — LRU tiebreaker)
            return (n_deps, block.last_access_step)

        return min(tier.blocks.keys(), key=_score)


class HybridEviction(EvictionPolicy):
    """Multi-factor weighted scoring eviction (enhanced, 8 dimensions).

    **Motivation**: Real-world optimal eviction considers several signals
    simultaneously — no single factor dominates across all workloads.
    Hybrid combines them into a linear score and lets experiments
    determine the best weights.

    **Score formula** (higher score → evict first)::

        score = w_shared   × S_shared(b)
              + w_complete × S_complete(b)
              + w_chain    × S_chain(b)
              + w_recency  × S_recency(b)
              + w_frequency× S_frequency(b)
              + w_cost     × S_cost(b)
              + w_phase    × S_phase(b)
              + w_size     × S_size(b)

    where each sub-score is in [0, 1]:

    - **S_shared** = 1/(1+ref_count): preserve shared prefix blocks.
    - **S_complete** = 1 if finished else 0: evict completed blocks.
    - **S_chain** = 1/(1+dependent_count): preserve interior chain nodes.
    - **S_recency** = normalised LRU rank [0,1]: 1=LRU evictable.
    - **S_frequency** = 1/(1+access_count): preserve frequently accessed.
    - **S_cost** = normalised migration_cost [0,1]: preserve expensive.
    - **S_phase** = token_start/max_token_start: evict decode blocks.
    - **S_size** = token_count/max_token_count: evict large blocks.

    **Default weights** (balanced 8-d, auto-normalised):
    w_shared=0.25, w_complete=0.15, w_chain=0.15, w_recency=0.10,
    w_frequency=0.10, w_cost=0.10, w_phase=0.05, w_size=0.10.
    """

    def __init__(
        self,
        w_shared: float = 0.25,
        w_complete: float = 0.15,
        w_chain: float = 0.15,
        w_recency: float = 0.10,
        w_frequency: float = 0.10,
        w_cost: float = 0.10,
        w_phase: float = 0.05,
        w_size: float = 0.10,
    ) -> None:
        total = w_shared + w_complete + w_chain + w_recency + w_frequency + w_cost + w_phase + w_size
        if total <= 0:
            raise ValueError("HybridEviction weights must sum to > 0")
        # Normalize weights so they sum to 1.0 regardless of what the caller passes
        self.w_shared = w_shared / total
        self.w_complete = w_complete / total
        self.w_chain = w_chain / total
        self.w_recency = w_recency / total
        self.w_frequency = w_frequency / total
        self.w_cost = w_cost / total
        self.w_phase = w_phase / total
        self.w_size = w_size / total

        # Innovation: track per-dimension contribution share for analysis
        self._eviction_count: int = 0
        self._dim_contributions: dict[str, list[float]] = {
            "shared": [], "complete": [], "chain": [], "recency": [],
            "frequency": [], "cost": [], "phase": [], "size": [],
        }
        self._last_contributions: dict[str, float] = {}

    def get_dimension_stats(self) -> dict:
        """Return per-dimension contribution statistics for analysis.

        Each value is the average contribution share of that dimension
        to the total eviction score of the selected victim.

        This enables ablation analysis: we can see which dimensions
        actually drive eviction decisions for different workloads.
        """
        stats = {}
        for dim, contributions in self._dim_contributions.items():
            if contributions:
                stats[dim] = {
                    "avg": sum(contributions) / len(contributions),
                    "max": max(contributions),
                    "min": min(contributions),
                    "count": len(contributions),
                }
                # Include current weight for reference
                w_attr = f"w_{dim}"
                if hasattr(self, w_attr):
                    stats[dim]["weight"] = getattr(self, w_attr)
        return stats

    def set_loading_pressure(self, pressure: float) -> None:
        """Adapt cost-weight based on loading activity."""
        boost = 1.0 + pressure * 0.5
        self.w_cost = min(0.5, self.w_cost * boost)

    def get_stats(self) -> dict:
        """Return eviction statistics for cross-policy coordination."""
        dim_stats = self.get_dimension_stats()
        return {
            "type": "HybridEviction",
            "eviction_count": self._eviction_count,
            "weights": {dim: getattr(self, f"w_{dim}") for dim in [
                "shared", "complete", "chain", "recency",
                "frequency", "cost", "phase", "size",
            ]},
            "dimension_stats": dim_stats,
        }

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        n = len(tier.blocks)

        # Build reverse dependency index
        dependents_of: dict[str, int] = {}
        if self.w_chain > 0:
            for bid, block in tier.blocks.items():
                if block.parent_chunk_hash is not None:
                    ph = block.parent_chunk_hash
                    dependents_of[ph] = dependents_of.get(ph, 0) + 1

        # Build recency ranking: sort blocks by last_access_step,
        # assign normalized rank [0, 1].
        recency_rank: dict[int, float] = {}
        if self.w_recency > 0 and n > 1:
            by_recency = sorted(tier.blocks.keys(),
                                key=lambda b: tier.blocks[b].last_access_step)
            for rank, bid in enumerate(by_recency):
                recency_rank[bid] = rank / (n - 1)  # 0.0 = most recent, 1.0 = least recent
        else:
            recency_rank = {bid: 0.0 for bid in tier.blocks}

        # Pre-compute normalisation factors for Phase dimensions
        max_ts = max((b.token_start for b in tier.blocks.values()), default=1)
        max_tc = max((b.token_count for b in tier.blocks.values()), default=1)
        max_cost = 0.0
        if self.w_cost > 0:
            for bid in tier.blocks:
                c = hierarchy.migration_cost_us(bid, 1, 0)  # CPU(1) → GPU(0)
                if c > max_cost:
                    max_cost = c
            if max_cost <= 0:
                max_cost = 1.0

        def _score(bid: int) -> float:
            block = tier.blocks[bid]

            s_shared = 1.0 / (1.0 + block.ref_count) if self.w_shared > 0 else 0.0

            s_complete = 0.0
            if self.w_complete > 0 and finished_request_ids:
                s_complete = 1.0 if block.request_id in finished_request_ids else 0.0

            s_chain = 0.0
            if self.w_chain > 0 and block.chunk_hash:
                n_deps = dependents_of.get(block.chunk_hash, 0)
                s_chain = 1.0 / (1.0 + n_deps)

            s_recency = recency_rank.get(bid, 0.0) if self.w_recency > 0 else 0.0

            s_frequency = 1.0 / (1.0 + block.access_count) if self.w_frequency > 0 else 0.0

            s_cost = 0.0
            if self.w_cost > 0:
                c = hierarchy.migration_cost_us(bid, 1, 0)  # CPU(1) → GPU(0)
                s_cost = 1.0 - (c / max_cost)  # high cost → low score (preserve)

            s_phase = 0.0
            if self.w_phase > 0:
                s_phase = block.token_start / max(1, max_ts)  # high ts = decode → evict

            s_size = 0.0
            if self.w_size > 0:
                s_size = 1.0 - (block.token_count / max(1, max_tc))  # large → low score (preserve)

            return (
                self.w_shared * s_shared
                + self.w_complete * s_complete
                + self.w_chain * s_chain
                + self.w_recency * s_recency
                + self.w_frequency * s_frequency
                + self.w_cost * s_cost
                + self.w_phase * s_phase
                + self.w_size * s_size
            )

        # Higher score → more evictable
        victim = max(tier.blocks.keys(), key=_score)

        # Track per-dimension contributions for analysis
        if self._eviction_count < 10000:  # cap to avoid unbounded memory
            block = tier.blocks[victim]
            final_score = _score(victim)
            if final_score > 0:
                self._dim_contributions["shared"].append(
                    self.w_shared * (1.0 / (1.0 + block.ref_count)) / final_score)
                s_comp = 1.0 if (finished_request_ids and block.request_id in finished_request_ids) else 0.0
                self._dim_contributions["complete"].append(
                    self.w_complete * s_comp / final_score)
                n_deps = dependents_of.get(block.chunk_hash, 0) if block.chunk_hash else 0
                self._dim_contributions["chain"].append(
                    self.w_chain * (1.0 / (1.0 + n_deps)) / final_score)
                self._dim_contributions["recency"].append(
                    self.w_recency * recency_rank.get(victim, 0.0) / final_score)
                self._dim_contributions["frequency"].append(
                    self.w_frequency * (1.0 / (1.0 + block.access_count)) / final_score)
                c = hierarchy.migration_cost_us(victim, 1, 0)  # CPU(1) → GPU(0)
                s_cost = 1.0 - (c / max_cost) if max_cost > 0 else 0.0
                self._dim_contributions["cost"].append(
                    self.w_cost * s_cost / final_score)
                self._dim_contributions["phase"].append(
                    self.w_phase * (block.token_start / max(1, max_ts)) / final_score)
                self._dim_contributions["size"].append(
                    self.w_size * (1.0 - block.token_count / max(1, max_tc)) / final_score)
            self._eviction_count += 1

        return victim


# ═══════════════════════════════════════════════════════════════════════
# Phase 1 — Classic Cache Algorithms
# ═══════════════════════════════════════════════════════════════════════


class CLOCKEviction(EvictionPolicy):
    """Second-Chance CLOCK — LRU approximation with reference bits.

    Maintains a circular hand pointer over the tier's blocks.  Each
    block has a reference bit that is set to ``True`` on access.
    When selecting a victim, the hand sweeps:

    1. If current block has ``ref_bit == True``, clear it and advance.
    2. If ``ref_bit == False``, select it as victim and advance hand.

    This gives recently-accessed blocks a "second chance" before being
    evicted — a lightweight approximation of LRU without maintaining a
    strict access order.

    **Cost**: O(1) amortised per eviction (hand typically advances
    only a few positions before finding a victim).
    """

    def __init__(self) -> None:
        self.hand: int | None = None
        self.ref_bits: dict[int, bool] = {}

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Set reference bit on access."""
        self.ref_bits[block_id] = True

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Initialise reference bit for new block."""
        self.ref_bits[block_id] = True  # new blocks get a free pass

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Clean up state for evicted block."""
        self.ref_bits.pop(block_id, None)
        if self.hand == block_id:
            self.hand = None  # will be re-initialised on next select

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        block_ids = list(tier.blocks.keys())
        if not block_ids:
            return None

        # Initialise hand if needed
        if self.hand is None or self.hand not in tier.blocks:
            self.hand = block_ids[0]

        # Sweep: find a block with ref_bit == False
        start = block_ids.index(self.hand) if self.hand in block_ids else 0
        n = len(block_ids)
        for i in range(n):
            idx = (start + i) % n
            bid = block_ids[idx]
            if self.ref_bits.get(bid, False):
                self.ref_bits[bid] = False  # second chance used up
            else:
                self.hand = block_ids[(idx + 1) % n]
                return bid

        # All blocks had ref_bit True (should be rare)
        # Pick the first block and reset its bit
        victim = block_ids[start]
        self.ref_bits[victim] = False
        self.hand = block_ids[(start + 1) % n]
        return victim


class SIEVEviction(EvictionPolicy):
    """SIEVE — simpler than CLOCK, stronger than LRU (Yang et al., NSDI 2023).

    Maintains a single FIFO queue and a hand pointer.  Each block has a
    ``visited`` flag set on access.  The hand advances monotonically,
    never resetting:

    1. If current block has ``visited == False`` → evict immediately.
    2. If ``visited == True`` → set to False, advance hand, repeat.

    The key insight: one-hit-wonder blocks never get visited again and
    are quickly swept out.  Frequently-accessed blocks keep getting
    re-visited, so they survive.

    **Cost**: O(1) amortised — hand advances at most one full rotation
    per eviction (and typically far less).
    """

    def __init__(self) -> None:
        self.hand: int | None = None
        self.visited: dict[int, bool] = {}

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Mark block as visited."""
        self.visited[block_id] = True

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """New blocks enter unvisited — they must earn their keep."""
        self.visited[block_id] = False

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Clean up state for evicted block."""
        self.visited.pop(block_id, None)
        if self.hand == block_id:
            self.hand = None

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        block_ids = list(tier.blocks.keys())
        if not block_ids:
            return None

        # Initialise hand from tier's LRU (oldest first)
        if self.hand is None or self.hand not in tier.blocks:
            lru = tier.peek_lru()
            self.hand = lru if lru is not None else block_ids[0]

        # Find hand position, fall back to start if missing
        try:
            start = block_ids.index(self.hand)
        except ValueError:
            start = 0

        n = len(block_ids)
        for i in range(n):
            idx = (start + i) % n
            bid = block_ids[idx]
            if not self.visited.get(bid, False):
                # Unvisited → evict
                self.hand = block_ids[(idx + 1) % n]
                return bid
            # Visited → clear and continue
            self.visited[bid] = False

        # All visited — pick the first one (shouldn't happen in a full tier,
        # but handle gracefully)
        victim = block_ids[start]
        self.visited[victim] = False
        self.hand = block_ids[(start + 1) % n]
        return victim


class HyperbolicEviction(EvictionPolicy):
    """Hyperbolic Caching — priority via random sampling.

    Uses the formula::

        priority = access_count / (time_in_cache + 1)

    where ``time_in_cache = current_step - insert_step``.  Lower priority
    blocks are evicted first.

    Instead of scanning all blocks, a random sample of *sample_size*
    candidates is evaluated.  The block with the lowest priority among
    the sample is evicted.  This is O(sample_size) regardless of tier
    capacity.

    **Intuition**: A block that has been in cache for 1000 steps but was
    accessed only twice has priority 2/1001 ≈ 0.002 — an obvious eviction
    candidate.  A block that has been in cache for 10 steps and was
    accessed 5 times has priority 5/11 ≈ 0.45 — worth keeping.

    Parameters:
        sample_size: Number of random candidates to evaluate (default 64).
    """

    def __init__(self, sample_size: int = 64) -> None:
        self.sample_size = max(1, sample_size)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        step = current_step if current_step is not None else 0
        bids = list(tier.blocks.keys())
        n = len(bids)

        # Sample or use all if tier is small
        if n <= self.sample_size:
            candidates = bids
        else:
            candidates = random.sample(bids, self.sample_size)

        # Score: priority = access_count / (time_in_cache + 1)
        # Lower priority → evict first
        def _priority(bid: int) -> float:
            block = tier.blocks[bid]
            age = max(1, step - block.insert_step + 1)
            return block.access_count / age

        return min(candidates, key=_priority)


class GDSFEviction(EvictionPolicy):
    """GreedyDual-Size-Frequency — cost-aware priority queue eviction.

    Each block has priority = frequency / cost + inflation_value.
    The inflation value increases monotonically — every time a block is
    evicted, inflation is set to that block's priority.  This prevents
    cache pollution: blocks that entered recently with low priority get
    "aged out" as inflation rises.

    **Cost model**: ``cost = token_count`` (recomputation cost is
    proportional to the number of tokens in a block).  Large blocks receive
    higher priority and are evicted first (inverse of size-weighted
    value-per-byte logic — the per-access priority increment 1/token_count
    is larger for small blocks, so they accumulate value faster).

    **Implementation**: Min-heap with lazy deletion.  Priority updates on
    access push new (priority, block_id) entries; stale entries for the
    same block are silently skipped during pop.

    **Cost**: O(log n) per eviction (heap pop), O(log n) per access
    (heap push for priority update).
    """

    def __init__(self) -> None:
        self._heap: list[tuple[float, int]] = []  # (priority, block_id) min-heap
        self._current_priority: dict[int, float] = {}  # block_id → latest priority
        self.inflation: float = 0.0
        self._stale_count: int = 0

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Assign initial priority to the new block."""
        block = tier.blocks.get(block_id)
        if block is None:
            return
        # Initial priority: inflation + 1.0 / token_count
        # Small blocks have HIGHER priority → more likely to be evicted first
        cost = max(1, block.token_count)
        p = self.inflation + 1.0 / cost
        heapq.heappush(self._heap, (p, block_id))
        self._current_priority[block_id] = p

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Increase priority on access — more accesses = more valuable."""
        block = tier.blocks.get(block_id)
        if block is None:
            return
        cost = max(1, block.token_count)
        old = self._current_priority.get(block_id, self.inflation)
        new_p = old + 1.0 / cost  # increment by 1/cost per access
        heapq.heappush(self._heap, (new_p, block_id))
        self._current_priority[block_id] = new_p
        self._stale_count += 1  # the old (old_p, block_id) is now stale

        # Rebuild heap if too many stale entries accumulate
        if self._stale_count > len(self._heap) // 2:
            self._rebuild_heap()

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Remove block from tracking and update inflation value."""
        if block_id in self._current_priority:
            # Set inflation to the evicted block's priority
            self.inflation = max(self.inflation, self._current_priority[block_id])
            del self._current_priority[block_id]

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Pop from heap until we find a block that is still in the tier
        # and whose priority matches the latest known priority.
        while self._heap:
            p, bid = heapq.heappop(self._heap)
            if bid not in tier.blocks:
                # Block was evicted by cascade — ignore
                self._current_priority.pop(bid, None)
                continue
            latest = self._current_priority.get(bid)
            if latest is not None and latest != p:
                # Stale entry — skip
                continue
            # Valid victim
            self._current_priority.pop(bid, None)
            return bid

        # Heap exhausted — fall back to LRU
        return tier.peek_lru()

    def _rebuild_heap(self) -> None:
        """Drop stale entries and rebuild the heap."""
        clean: list[tuple[float, int]] = []
        for p, bid in self._heap:
            if bid in self._current_priority and self._current_priority[bid] == p:
                clean.append((p, bid))
        self._heap = clean
        heapq.heapify(self._heap)
        self._stale_count = 0


class LRU2Eviction(EvictionPolicy):
    """LRU-2 — evict by backward K-distance with K=2 (O'Neil, SIGMOD 1993).

    Tracks the last TWO access timestamps per block.  The victim is the
    block with the smallest second-to-last access step (largest backward
    K-distance).  Blocks accessed only once have their second-to-last
    timestamp set to 0, making them first to evict.

    **Why K=2**: K=1 is standard LRU.  K=2 filters out "one-hit wonders"
    — blocks accessed once during prefill but never again during decode.
    Only blocks with a demonstrated reuse pattern get protected.

    **Cost**: O(n) per eviction (scan all blocks in tier).  For large
    tiers, this is acceptable in simulation; a production implementation
    would use a priority queue.
    """

    def __init__(self) -> None:
        # block_id → (last_access, second_to_last_access)
        self._access_log: dict[int, tuple[int, int]] = {}

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Update the two most recent access timestamps."""
        prev = self._access_log.get(block_id, (0, 0))
        # Shift: current_step becomes the new "last", old "last" becomes "second-to-last"
        self._access_log[block_id] = (current_step, prev[0])

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Record initial access at insertion time."""
        self._access_log[block_id] = (current_step, 0)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Clean up access log."""
        self._access_log.pop(block_id, None)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        def _backward_k_dist(bid: int) -> tuple:
            """Backward K-distance for K=2: smaller second-to-last access → evict first.
            Tiebreaker: smaller last access → older among equals."""
            last, second = self._access_log.get(bid, (0, 0))
            return (second, last)

        return min(tier.blocks.keys(), key=_backward_k_dist)


# ═══════════════════════════════════════════════════════════════════════
# Phase 2 — Production-Level Hybrid Designs
# ═══════════════════════════════════════════════════════════════════════


class SLRUEviction(EvictionPolicy):
    """Segmented LRU — Hot/Warm/Cold three-segment promotion eviction.

    New blocks enter the **Cold** segment.  On access, a block promotes:
    Cold → Warm, Warm → Hot.  When any segment overflows, its LRU block
    is demoted to the next colder segment (or evicted, if demoted from
    Cold).

    **Segment capacities** (as fractions of total tier capacity):
    - Hot:  ``hot_ratio`` (default 0.10 — most protected)
    - Warm: ``warm_ratio`` (default 0.60)
    - Cold: remainder (≈ 0.30 — eviction candidates)

    This design, popularised by Meta's CacheLib, naturally separates
    "one-hit wonders" (stay in Cold) from "frequently reused prefixes"
    (climb to Hot).

    Parameters:
        hot_ratio: Fraction of capacity for Hot segment.
        warm_ratio: Fraction of capacity for Warm segment.
    """

    def __init__(self, hot_ratio: float = 0.10, warm_ratio: float = 0.60) -> None:
        if hot_ratio + warm_ratio >= 1.0:
            raise ValueError("hot_ratio + warm_ratio must be < 1.0")
        self.hot_ratio = hot_ratio
        self.warm_ratio = warm_ratio
        # OrderedDict: MRU is rightmost via move_to_end(last=True)
        # We maintain segments with OrderedDict for O(1) LRU peek
        self.hot: "dict[int, None]" = {}
        self.warm: "dict[int, None]" = {}
        self.cold: "dict[int, None]" = {}
        self._segment: dict[int, str] = {}  # block_id → "hot" | "warm" | "cold"

    def _compute_capacities(self, total: int) -> tuple[int, int, int]:
        hot_cap = max(1, int(total * self.hot_ratio))
        warm_cap = max(1, int(total * self.warm_ratio))
        cold_cap = max(1, total - hot_cap - warm_cap)
        return hot_cap, warm_cap, cold_cap

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """New block lands in Cold segment."""
        self._remove_from_segment(block_id)
        self.cold[block_id] = None
        self._segment[block_id] = "cold"

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Promote block: Cold→Warm, Warm→Hot.  Hot stays Hot (MRU)."""
        if block_id not in self._segment:
            # Block may have been cascaded from another tier — re-insert
            self.on_insert(block_id, tier, current_step)
            return

        seg = self._segment[block_id]
        if seg == "cold":
            self._promote(block_id, "cold", "warm", self.cold, self.warm, tier)
        elif seg == "warm":
            self._promote(block_id, "warm", "hot", self.warm, self.hot, tier)
        elif seg == "hot":
            # Move to MRU of hot (reorder)
            self.hot.pop(block_id, None)
            self.hot[block_id] = None

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Remove block from whichever segment it was in."""
        self._remove_from_segment(block_id)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Ensure capacities are up-to-date with current tier state
        total = tier.capacity_blocks

        # Prefer Cold LRU → Warm LRU → Hot LRU
        for seg_dict, seg_name in [(self.cold, "cold"), (self.warm, "warm"), (self.hot, "hot")]:
            if seg_dict:
                bid = next(iter(seg_dict))  # LRU (first inserted / not promoted)
                # Verify block is still in tier (may have been cascade-evicted)
                if bid in tier.blocks:
                    return bid
                # Stale entry — clean up
                seg_dict.pop(bid, None)
                self._segment.pop(bid, None)

        # All segments empty or stale — fall back to tier LRU
        return tier.peek_lru()

    def _promote(self, block_id: int, from_seg: str, to_seg: str,
                 from_dict: dict, to_dict: dict, tier: "MemoryTier") -> None:
        """Move block from one segment to the next hotter segment."""
        total = tier.capacity_blocks
        _, warm_cap, _ = self._compute_capacities(total)
        hot_cap, _, _ = self._compute_capacities(total)

        # Remove from source
        from_dict.pop(block_id, None)

        # Add to destination (as MRU)
        to_dict[block_id] = None
        self._segment[block_id] = to_seg

        # If destination overflowed, demote its LRU
        max_cap = hot_cap if to_seg == "hot" else warm_cap
        if len(to_dict) > max_cap:
            overflow_bid = next(iter(to_dict))
            to_dict.pop(overflow_bid, None)
            # Demote overflow to the next colder segment
            if to_seg == "hot":
                self.warm[overflow_bid] = None
                self._segment[overflow_bid] = "warm"
            elif to_seg == "warm":
                self.cold[overflow_bid] = None
                self._segment[overflow_bid] = "cold"

    def _remove_from_segment(self, block_id: int) -> None:
        seg = self._segment.pop(block_id, None)
        if seg == "hot":
            self.hot.pop(block_id, None)
        elif seg == "warm":
            self.warm.pop(block_id, None)
        elif seg == "cold":
            self.cold.pop(block_id, None)


class CacheLib2QEviction(EvictionPolicy):
    """CacheLib-style three-segment LRU with fine-grained promotion.

    Three segments:
    - **Protected** (hot, ~10%): blocks accessed ≥2 times in Probation.
    - **Probation** (warm, ~60%): blocks promoted from Cold or overflow
      from Protected.
    - **Cold** (~30%): landing zone for new blocks.  FIFO eviction.

    Promotion rules:
    - Cold → Probation: on first access.
    - Probation → Protected: on second access within Probation.
    - Protected: moves to MRU on each access; overflow demotes to
      Probation MRU.

    This is more aggressive than SLRU at filtering one-hit-wonders:
    blocks need TWO accesses to reach the protected segment, ensuring
    only genuine reuse patterns are protected.

    Parameters:
        protected_ratio: Fraction for Protected (default 0.10).
        probation_ratio: Fraction for Probation (default 0.60).
    """

    def __init__(self, protected_ratio: float = 0.10,
                 probation_ratio: float = 0.60) -> None:
        if protected_ratio + probation_ratio >= 1.0:
            raise ValueError("protected_ratio + probation_ratio must be < 1.0")
        self.prot_ratio = protected_ratio
        self.prob_ratio = probation_ratio
        self.protected: "dict[int, None]" = {}
        self.probation: "dict[int, None]" = {}
        self.cold: "dict[int, None]" = {}
        self._segment: dict[int, str] = {}
        # Track how many times a block has been accessed while in Probation
        self._probation_hits: dict[int, int] = {}

    def _caps(self, total: int) -> tuple[int, int, int]:
        prot = max(1, int(total * self.prot_ratio))
        prob = max(1, int(total * self.prob_ratio))
        cold = max(1, total - prot - prob)
        return prot, prob, cold

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._remove_from_segment(block_id)
        self.cold[block_id] = None
        self._segment[block_id] = "cold"
        self._probation_hits.pop(block_id, None)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        if block_id not in self._segment:
            self.on_insert(block_id, tier, current_step)
            return

        seg = self._segment[block_id]
        total = tier.capacity_blocks

        if seg == "cold":
            # Promote to Probation
            self.cold.pop(block_id, None)
            self.probation[block_id] = None
            self._segment[block_id] = "probation"
            self._probation_hits[block_id] = 1
            self._trim_segments(total)

        elif seg == "probation":
            hits = self._probation_hits.get(block_id, 0) + 1
            self._probation_hits[block_id] = hits
            if hits >= 2:
                # Promote to Protected
                self.probation.pop(block_id, None)
                self._probation_hits.pop(block_id, None)
                self.protected[block_id] = None
                self._segment[block_id] = "protected"
                self._trim_segments(total)
            else:
                # Move to MRU within Probation
                self.probation.pop(block_id, None)
                self.probation[block_id] = None

        elif seg == "protected":
            # Move to MRU within Protected
            self.protected.pop(block_id, None)
            self.protected[block_id] = None

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        self._remove_from_segment(block_id)
        self._probation_hits.pop(block_id, None)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Evict: Cold → Probation → Protected (prefer coldest first)
        for seg_dict in (self.cold, self.probation, self.protected):
            while seg_dict:
                bid = next(iter(seg_dict))
                if bid in tier.blocks:
                    return bid
                seg_dict.pop(bid, None)
                self._segment.pop(bid, None)
                self._probation_hits.pop(bid, None)

        return tier.peek_lru()

    def _trim_segments(self, total: int) -> None:
        """Ensure no segment exceeds its capacity."""
        prot_cap, prob_cap, _ = self._caps(total)
        while len(self.protected) > prot_cap:
            bid = next(iter(self.protected))
            self.protected.pop(bid, None)
            self.probation[bid] = None
            self._segment[bid] = "probation"
            self._probation_hits.pop(bid, None)
        while len(self.probation) > prob_cap:
            bid = next(iter(self.probation))
            self.probation.pop(bid, None)
            self.cold[bid] = None
            self._segment[bid] = "cold"
            self._probation_hits.pop(bid, None)

    def _remove_from_segment(self, block_id: int) -> None:
        seg = self._segment.pop(block_id, None)
        if seg == "protected":
            self.protected.pop(block_id, None)
        elif seg == "probation":
            self.probation.pop(block_id, None)
        elif seg == "cold":
            self.cold.pop(block_id, None)


class ARCEviction(EvictionPolicy):
    """Adaptive Replacement Cache — self-tuning recency vs frequency.

    Maintains four lists:
    - **T1**: recently accessed blocks (recency).
    - **T2**: frequently accessed blocks (frequency).
    - **B1**: ghost of T1 — recently evicted T1 entries.
    - **B2**: ghost of T2 — recently evicted T2 entries.

    An adaptive parameter **p** controls the target size of T1.  When a
    ghost hit occurs in B1, p increases (increase T1 capacity — we
    evicted a valuable recently-seen block).  When a ghost hit occurs in
    B2, p decreases (increase T2 capacity — we evicted a valuable
    frequently-seen block).

    **Eviction**: If |T1| > p, evict T1 LRU → B1.  Else evict T2 LRU → B2.

    **P adaption**:
    - B1 hit: p = min(capacity, p + max(1, |B2|/|B1|))
    - B2 hit: p = max(0, p - max(1, |B1|/|B2|))

    **Ghost lists**: B1 + B2 ≤ capacity.  Ghost entries are block_ids
    only (no data), tracking what was recently evicted for learning.

    Reference: Megiddo & Modha, FAST 2003.  Used in vLLM ARC offloading.
    """

    def __init__(self) -> None:
        self.t1: "dict[int, None]" = {}  # recency list (LRU→MRU)
        self.t2: "dict[int, None]" = {}  # frequency list
        self.b1: "dict[int, None]" = {}  # ghost of T1
        self.b2: "dict[int, None]" = {}  # ghost of T2
        self.p: float = 0.0  # target T1 size
        self._list: dict[int, str] = {}  # block_id → "t1" | "t2"

    # ── lifecycle hooks ──

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._handle_access(block_id, tier)

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._handle_access(block_id, tier)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        # Move evicted block to the appropriate ghost list
        lst = self._list.pop(block_id, None)
        self.t1.pop(block_id, None)
        self.t2.pop(block_id, None)

        if lst == "t1":
            self.b1[block_id] = None
        elif lst == "t2":
            self.b2[block_id] = None

        # Trim ghost lists to capacity
        self._trim_ghosts(tier.capacity_blocks)

    # ── core ARC logic ──

    def _handle_access(self, block_id: int, tier: "MemoryTier") -> None:
        capacity = max(1, tier.capacity_blocks)

        # Case A: block is in T1 or T2 → move to T2 MRU
        if block_id in self.t1:
            self.t1.pop(block_id, None)
            self.t2[block_id] = None
            self._list[block_id] = "t2"
            return
        if block_id in self.t2:
            self.t2.pop(block_id, None)
            self.t2[block_id] = None  # move to MRU
            return

        # Case B: block is in B1 (ghost of T1)
        if block_id in self.b1:
            # Adapt p: increase T1 target
            b1_len = len(self.b1)
            b2_len = max(1, len(self.b2))
            delta = max(1, b2_len // b1_len) if b1_len > 0 else 1
            self.p = min(float(capacity), self.p + delta)
            self.b1.pop(block_id, None)
            # Insert into T2
            self._replace(block_id, tier, into_t2=True)
            return

        # Case C: block is in B2 (ghost of T2)
        if block_id in self.b2:
            # Adapt p: decrease T1 target
            b1_len = max(1, len(self.b1))
            b2_len = len(self.b2)
            delta = max(1, b1_len // b2_len) if b2_len > 0 else 1
            self.p = max(0.0, self.p - delta)
            self.b2.pop(block_id, None)
            # Insert into T2
            self._replace(block_id, tier, into_t2=True)
            return

        # Case D: block is new (not in any list)
        # Remove from ghost lists if present (shouldn't be, but be safe)
        self.b1.pop(block_id, None)
        self.b2.pop(block_id, None)
        self._replace(block_id, tier, into_t2=False)

    def _replace(self, block_id: int, tier: "MemoryTier", into_t2: bool) -> None:
        """ARC's REPLACE subroutine."""
        capacity = max(1, tier.capacity_blocks)
        t1_len = len(self.t1)
        t2_len = len(self.t2)

        if into_t2:
            # Place in T2. If T1+T2 == capacity, evict something.
            if t1_len + t2_len >= capacity:
                # ARC rule: if |T1| >= max(1, p), evict from T1, else from T2
                if t1_len >= max(1, int(self.p)):
                    victim = next(iter(self.t1))
                    self.t1.pop(victim, None)
                    self._list.pop(victim, None)
                    self.b1[victim] = None
                elif t2_len > 0:
                    victim = next(iter(self.t2))
                    self.t2.pop(victim, None)
                    self._list.pop(victim, None)
                    self.b2[victim] = None
            self.t2[block_id] = None
            self._list[block_id] = "t2"
        else:
            # Place in T1.
            if t1_len + t2_len >= capacity:
                if t1_len >= max(1, int(self.p)):
                    victim = next(iter(self.t1))
                    self.t1.pop(victim, None)
                    self._list.pop(victim, None)
                    self.b1[victim] = None
                elif t2_len > 0:
                    victim = next(iter(self.t2))
                    self.t2.pop(victim, None)
                    self._list.pop(victim, None)
                    self.b2[victim] = None
            self.t1[block_id] = None
            self._list[block_id] = "t1"

        self._trim_ghosts(capacity)

    def _trim_ghosts(self, capacity: int) -> None:
        """Ensure B1 + B2 ≤ capacity."""
        while len(self.b1) + len(self.b2) > capacity:
            if len(self.b1) > 0:
                victim = next(iter(self.b1))
                self.b1.pop(victim, None)
            elif len(self.b2) > 0:
                victim = next(iter(self.b2))
                self.b2.pop(victim, None)
            else:
                break

    # ── select_victim ──

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Pick victim: prefer T1 LRU if |T1| > p, else T2 LRU
        # But only among blocks still in the tier
        t1_candidates = [b for b in self.t1 if b in tier.blocks]
        t2_candidates = [b for b in self.t2 if b in tier.blocks]

        if t1_candidates and (len(t1_candidates) > self.p or not t2_candidates):
            return t1_candidates[0]  # LRU
        if t2_candidates:
            return t2_candidates[0]  # LRU
        if t1_candidates:
            return t1_candidates[0]

        # Fallback: use tier LRU
        return tier.peek_lru()


class MQEviction(EvictionPolicy):
    """Multi-Queue — priority-queue based eviction with expiry.

    Maintains multiple LRU queues (Q0, Q1, ..., Qm) at different
    priority levels.  Each block has a ``lifetime`` — the number of
    times it has been accessed.  The queue index = log2(lifetime), so:

    - Q0: lifetime 1 (one-hit wonders)
    - Q1: lifetime 2-3
    - Q2: lifetime 4-7
    - ...
    - Qm: lifetime ≥ 2^m (hot blocks)

    Blocks expire (decay) over time: at the end of every ``decay_interval``
    steps, each block's lifetime is halved, causing it to drift toward
    lower queues.

    **Cost**: O(1) amortised — Q0 LRU is the typical victim.
    """

    def __init__(self, max_queues: int = 8, decay_interval: int = 500) -> None:
        self.max_queues = max_queues
        self.decay_interval = max(1, decay_interval)
        self._queues: list[dict[int, None]] = [{} for _ in range(max_queues)]
        self._lifetime: dict[int, int] = {}  # block_id → lifetime
        self._last_decay_step: int = 0

    def _queue_idx(self, lifetime: int) -> int:
        """Map lifetime to queue index via log2."""
        import math
        if lifetime <= 1:
            return 0
        idx = int(math.log2(lifetime))
        return min(idx, self.max_queues - 1)

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._remove_from_queues(block_id)
        lifetime = 1
        qi = self._queue_idx(lifetime)
        self._queues[qi][block_id] = None
        self._lifetime[block_id] = lifetime

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._maybe_decay(current_step)
        old_lt = self._lifetime.get(block_id, 1)
        new_lt = old_lt + 1
        old_qi = self._queue_idx(old_lt)
        new_qi = self._queue_idx(new_lt)

        self._queues[old_qi].pop(block_id, None)
        self._queues[new_qi][block_id] = None
        self._lifetime[block_id] = new_lt

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        self._remove_from_queues(block_id)
        self._lifetime.pop(block_id, None)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        if current_step is not None:
            self._maybe_decay(current_step)

        # Scan queues from lowest (Q0) to highest — first valid block wins
        for qi in range(self.max_queues):
            q = self._queues[qi]
            while q:
                bid = next(iter(q))
                if bid in tier.blocks:
                    return bid
                # Stale entry
                q.pop(bid, None)
                self._lifetime.pop(bid, None)

        return tier.peek_lru()

    def _maybe_decay(self, current_step: int) -> None:
        if current_step - self._last_decay_step >= self.decay_interval:
            # Halve all lifetimes (minimum 1)
            old_queues = self._queues
            new_lifetimes: dict[int, int] = {}
            for bid, lt in self._lifetime.items():
                new_lt = max(1, lt // 2)
                new_lifetimes[bid] = new_lt
            self._lifetime = new_lifetimes

            # Rebuild queues preserving insertion order within each queue
            self._queues = [{} for _ in range(self.max_queues)]
            for old_qi in range(self.max_queues):
                for bid in old_queues[old_qi]:
                    if bid in self._lifetime:
                        new_qi = self._queue_idx(self._lifetime[bid])
                        self._queues[new_qi][bid] = None

            self._last_decay_step = current_step

    def _remove_from_queues(self, block_id: int) -> None:
        """Remove a block from all queues (it will be in exactly one)."""
        # We don't track which queue a block is in, so scan all
        for q in self._queues:
            q.pop(block_id, None)


# ═══════════════════════════════════════════════════════════════════════
# Phase 3 — Domain-Specific Enhancements
# ═══════════════════════════════════════════════════════════════════════


class PhaseAwareEviction(EvictionPolicy):
    """Lifecycle-aware eviction with boundary protection.

    **Key insight** (from "Protection Is (Nearly) All You Need", 2026):
    Without structural protection of prompt boundaries, ALL eviction
    policies collapse.  Reserving just 10% of cache at each boundary
    recovers 69-90% of reference quality.

    This strategy has three tiers:

    **Tier 0 — Boundary Protection (NEVER evict)**:
    Blocks at ``token_start == 0`` (the first token of any sequence,
    which carries the attention sink) are protected.  These blocks
    hold ~75% of prefix attention mass and losing them causes
    catastrophic quality degradation.

    **Tier 1 — Phase-Based Scoring**:
    - Finished request blocks → immediate eviction candidates.
    - Low-ref_count blocks at high token_start (private decode blocks)
      → secondary candidates.
    - Low-token_start blocks with high ref_count (shared prefill
      blocks) → preserved.

    **Tier 2 — LRU Fallback** for all remaining blocks.

    This is a **本队原创** strategy: combining lifecycle awareness
    with boundary protection based on the latest research findings
    (arXiv:2605.18053).
    """

    # Boundary-protected token_start value: 0 = attention sink token
    BOUNDARY_THRESHOLD = 0

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        max_ts = max((b.token_start for b in tier.blocks.values()), default=1)

        # Tier 0 candidates: finished requests (evict first)
        finished_candidates: list[int] = []
        # Tier 1 candidates: private decode blocks
        decode_candidates: list[int] = []
        # Tier 2 candidates: all others
        other_candidates: list[int] = []

        for bid, block in tier.blocks.items():
            # BOUNDARY PROTECTION: NEVER evict attention-sink token
            if block.token_start <= self.BOUNDARY_THRESHOLD:
                continue  # protected: attention-sink token, never evict

            if finished_request_ids and block.request_id in finished_request_ids:
                finished_candidates.append(bid)
            elif block.token_start > max_ts * 0.5 and block.ref_count <= 1:
                # High token_start + low sharing = likely private decode block
                decode_candidates.append(bid)
            else:
                other_candidates.append(bid)

        # Evict from tier 0 first, then tier 1, then tier 2
        for candidates in (finished_candidates, decode_candidates, other_candidates):
            if candidates:
                # Within each tier, use LRU tiebreaker
                return min(candidates, key=lambda b: tier.blocks[b].last_access_step)

        # All blocks are boundary-protected — fall back to tier LRU
        return tier.peek_lru()


class CostAwareEviction(EvictionPolicy):
    """Eviction aware of migration and recomputation cost.

    Uses ``hierarchy.migration_cost_us()`` to estimate the cost of
    reloading a block into GPU.  Large blocks (higher token_count) and
    blocks in distant tiers (higher migration cost) are preserved.

    **Score**: value = access_count / (reload_cost + 1).
    Lower value → evict first.

    - High access_count, low reload_cost → high value → preserved.
    - Low access_count, high reload_cost → low value → evicted.
    - The +1 in denominator avoids division by zero for GPU-local blocks.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        def _value(bid: int) -> float:
            block = tier.blocks[bid]
            # Cost to reload this block from CPU back to GPU
            reload_cost = hierarchy.migration_cost_us(bid, 1, 0)  # CPU(1) → GPU(0)
            # value = access_count / (reload_cost + 1)
            # Higher value → more worthwhile to keep in GPU
            return block.access_count / max(1.0, reload_cost + 1.0)

        # Evict lowest value
        return min(tier.blocks.keys(), key=_value)


class FreqGuardEviction(EvictionPolicy):
    """Cache pollution guard with Marconi-inspired admission control.

    **Problem**: In multi-tenant LLM serving, a burst of single-use
    requests can fill the GPU cache with "one-hit wonder" blocks that
    are never accessed again.  These pollute the cache, evicting
    genuinely hot prefix blocks.  Marconi (MLSys 2025) showed admission
    control can improve hit rates by up to 34.4×.

    **Solution**: Four-tier priority system:

    **Tier 0 — Immediate Eviction**:
    - Blocks from finished requests (no future value).
    - Blocks with ``access_count < threshold`` AND ``ref_count == 0``
      (never shared, barely accessed → pollution).

    **Tier 1 — Low Priority**:
    - Blocks with ``access_count < threshold`` but ``ref_count > 0``
      (shared but infrequently accessed — some value).

    **Tier 2 — Normal Priority**:
    - All other blocks, evicted by LRU.

    This is a **本队创新**: unlike 2Q (which only uses access count),
    we incorporate *sharing awareness* (ref_count) into the admission
    filter.  A block that is shared across requests is inherently more
    valuable than a private block with the same access count.

    Parameters:
        threshold: Minimum access_count to escape the guard (default 2).
    """

    def __init__(self, threshold: int = 2) -> None:
        self.threshold = max(1, threshold)

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        tier0: list[int] = []  # immediate eviction
        tier1: list[int] = []  # low priority
        tier2: list[int] = []  # normal LRU

        for bid, block in tier.blocks.items():
            # Tier 0: finished request blocks → immediate eviction
            if finished_request_ids and block.request_id in finished_request_ids:
                tier0.append(bid)
            # Tier 0: unshared, below threshold → pollution
            elif block.access_count < self.threshold and block.ref_count == 0:
                tier0.append(bid)
            # Tier 1: shared but below threshold → some value, try to keep
            elif block.access_count < self.threshold and block.ref_count > 0:
                tier1.append(bid)
            else:
                tier2.append(bid)

        for candidates in (tier0, tier1, tier2):
            if candidates:
                return min(candidates,
                          key=lambda b: tier.blocks[b].last_access_step)

        return None


class PinnedAwareWrapper(EvictionPolicy):
    """Decorator that adds pin-awareness to any base eviction policy.

    Wraps a base policy and skips any victim whose ``is_pinned`` flag
    is True.  This allows system prompt blocks and other critical data
    to be permanently retained in GPU, regardless of the underlying
    eviction strategy.

    Usage::

        pinned_lru = PinnedAwareWrapper(LRUEviction())
        pinned_arc = PinnedAwareWrapper(ARCEviction())

    CLI keys: ``pinned-lru``, ``pinned-arc``, etc.

    If ALL blocks in the tier are pinned, returns None (no eviction
    possible — this is a configuration error in the workload, not a
    bug in the policy).
    """

    def __init__(self, inner: EvictionPolicy) -> None:
        self._inner = inner

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Try the inner policy, but skip pinned blocks
        tried: set[int] = set()
        while len(tried) < len(tier.blocks):
            victim = self._inner.select_victim(
                tier, hierarchy, active_request_ids, finished_request_ids, current_step,
            )
            if victim is None:
                return None
            if victim in tried:
                # Avoid infinite loop if inner returns same victim repeatedly
                # Fall through to LRU-based search
                break
            block = tier.blocks.get(victim)
            if block is not None and not block.is_pinned:
                return victim
            tried.add(victim)

        # Fallback: scan LRU order for first unpinned block
        for bid in tier.lru_order:
            if bid not in tried:
                block = tier.blocks.get(bid)
                if block is not None and not block.is_pinned:
                    return bid

        return None  # all blocks are pinned

    # ── delegate lifecycle hooks to inner policy ──

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_access(block_id, tier, current_step)

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        self._inner.on_insert(block_id, tier, current_step)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        self._inner.on_evict(block_id, tier)


# ═══════════════════════════════════════════════════════════════════════
# Phase 5 — Online Adaptive Weight Tuning (本队核心创新)
# ═══════════════════════════════════════════════════════════════════════

# Scoring dimension names and their raw score functions
_ADAPTIVE_DIMS = [
    "shared", "complete", "chain", "recency",
    "frequency", "cost", "phase", "size",
]


class AdaptiveHybridEviction(EvictionPolicy):
    """Online adaptive multi-factor eviction with regret-minimising weights.

    **Core innovation** (本队原创): Unlike static HybridEviction with
    hand-tuned weights, this strategy learns the optimal weight vector
    **online** from observed cache behaviour.  No offline training,
    no per-workload manual tuning — the weights adapt continuously
    based on counterfactual ghost-queue feedback.

    **Algorithm** (synthesised from LeCaR, ARC, OMD-NE, and CACHEUS):

    1. **Rank-based scoring**: Each dimension's raw score is converted
       to a percentile rank within the tier [0, 1].  This normalises
       across dimensions with different scales.

    2. **Counterfactual ghost queues**: When a block is evicted, we
       compute which dimension contributed MOST to its eviction score.
       The block is added to ONLY that dimension's ghost queue.  If the
       block is later re-accessed (regrettable miss), that specific
       dimension is penalised — it was "most responsible" for the
       mistaken eviction.

    3. **Exponentiated Gradient (OMD-NE)**: Weights are updated
       multiplicatively after each batch of evictions:

           w_i ← w_i × exp(−η × loss_i), then normalise to Σ w = 1

    4. **Adaptive Learning Rate**: η increases when miss rate rises
       (faster adaptation), decreases when stable (lower noise).

    5. **ε-Greedy Exploration**: With probability ε, a random block
       is evicted, preventing premature convergence.

    Parameters:
        learning_rate: Initial exponentiated gradient step size (default 0.1).
        ghost_capacity_ratio: Ghost queue size relative to tier capacity.
        exploration_rate: ε for ε-greedy exploration (default 0.05).
        update_interval: Evictions between weight updates (default 10).
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        exploration_rate: float = 0.05,
        update_interval: int = 10,
        history_size: int = 256,
    ) -> None:
        self.weights: dict[str, float] = {dim: 1.0 / 8.0 for dim in _ADAPTIVE_DIMS}
        self.eta: float = learning_rate
        self.exploration_rate: float = exploration_rate
        self.update_interval: int = max(1, update_interval)
        self._eviction_counter: int = 0
        self._loss_acc: dict[str, float] = {dim: 0.0 for dim in _ADAPTIVE_DIMS}
        self._weight_history: list[dict[str, float]] = []
        self._ghost_hits: dict[str, int] = {dim: 0 for dim in _ADAPTIVE_DIMS}
        self._total_evictions: int = 0
        self._evicted_contribs: dict[int, dict[str, float]] = {}
        self._history_size: int = max(64, history_size)

    # ── lifecycle hooks ───────────────────────────────────────────

    def on_access(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Check evicted-block registry: was this block wrongly evicted?"""
        contribs = self._evicted_contribs.pop(block_id, None)
        if contribs is not None:
            # This block was previously evicted.  Penalise each dimension
            # proportionally to its contribution to the eviction decision.
            for dim in _ADAPTIVE_DIMS:
                penalty = contribs.get(dim, 0.0)
                self._loss_acc[dim] += penalty
                if penalty > 0.05:
                    self._ghost_hits[dim] += 1

    def on_insert(self, block_id: int, tier: "MemoryTier", current_step: int) -> None:
        """Clean up any stale eviction record for re-inserted block."""
        self._evicted_contribs.pop(block_id, None)

    def on_evict(self, block_id: int, tier: "MemoryTier") -> None:
        super().on_evict(block_id, tier)
        """Record eviction + reward correctly-evicted blocks that expire."""
        while len(self._evicted_contribs) > self._history_size:
            oldest_bid = next(iter(self._evicted_contribs))
            oldest_contribs = self._evicted_contribs.pop(oldest_bid)
            for dim in _ADAPTIVE_DIMS:
                reward = oldest_contribs.get(dim, 0.0) * 0.3
                self._loss_acc[dim] = max(0.0, self._loss_acc[dim] - reward)

        self._eviction_counter += 1
        self._total_evictions += 1

        if self._eviction_counter >= self.update_interval:
            self._update_weights()
            self._eviction_counter = 0

    # ── core eviction logic ───────────────────────────────────────

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        if random.random() < self.exploration_rate:
            victim = random.choice(list(tier.blocks.keys()))
            return victim

        scores, all_contribs = self._compute_scores(tier, hierarchy, finished_request_ids)
        victim = max(scores, key=scores.get)

        # Record per-dimension fractional contributions for this eviction
        if victim in all_contribs:
            self._evicted_contribs[victim] = all_contribs[victim]

        return victim

    def _compute_scores(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        finished_request_ids: "frozenset[str] | None",
    ) -> tuple[dict[int, float], dict[int, dict[str, float]]]:
        """Compute weighted scores and per-block fractional contributions."""

        bids = list(tier.blocks.keys())
        n = len(bids)
        if n == 1:
            return {bids[0]: 1.0}, {bids[0]: {"recency": 1.0}}

        # Step 1: Raw scores per dimension
        raw: dict[str, dict[int, float]] = {dim: {} for dim in _ADAPTIVE_DIMS}

        dependents_of: dict[str, int] = {}
        for bid, block in tier.blocks.items():
            if block.parent_chunk_hash is not None:
                ph = block.parent_chunk_hash
                dependents_of[ph] = dependents_of.get(ph, 0) + 1

        max_ts = max((b.token_start for b in tier.blocks.values()), default=1)
        max_tc = max((b.token_count for b in tier.blocks.values()), default=1)
        max_cost = 0.0
        for bid in bids:
            c = hierarchy.migration_cost_us(bid, 1, 0)
            if c > max_cost:
                max_cost = c
        if max_cost <= 0:
            max_cost = 1.0

        for bid in bids:
            block = tier.blocks[bid]
            raw["shared"][bid] = 1.0 / (1.0 + block.ref_count)
            if finished_request_ids and block.request_id in finished_request_ids:
                raw["complete"][bid] = 1.0
            else:
                raw["complete"][bid] = 0.0
            n_deps = dependents_of.get(block.chunk_hash, 0) if block.chunk_hash else 0
            raw["chain"][bid] = 1.0 / (1.0 + n_deps)
            raw["recency"][bid] = -float(block.last_access_step)  # negate: older→higher
            raw["frequency"][bid] = 1.0 / (1.0 + block.access_count)
            c = hierarchy.migration_cost_us(bid, 1, 0)
            raw["cost"][bid] = 1.0 - (c / max_cost)
            raw["phase"][bid] = block.token_start / max(1, max_ts)
            raw["size"][bid] = 1.0 - (block.token_count / max(1, max_tc))

        # Step 2: Min-max normalise to [0, 1] — preserves outlier signals
        norm: dict[str, dict[int, float]] = {}
        for dim in _ADAPTIVE_DIMS:
            vals = [raw[dim][b] for b in bids]
            vmin, vmax = min(vals), max(vals)
            rng = vmax - vmin if vmax > vmin else 1.0
            norm[dim] = {}
            for bid in bids:
                norm[dim][bid] = (raw[dim][bid] - vmin) / rng

        # Step 3: Weighted sum + fractional contribution per block
        scores: dict[int, float] = {}
        all_contribs: dict[int, dict[str, float]] = {}
        for bid in bids:
            total = 0.0
            contribs: dict[str, float] = {}
            for dim in _ADAPTIVE_DIMS:
                contrib = self.weights[dim] * norm[dim][bid]
                contribs[dim] = contrib
                total += contrib
            scores[bid] = total
            if total > 0:
                all_contribs[bid] = {dim: c / total for dim, c in contribs.items()}
            else:
                all_contribs[bid] = {dim: 1.0 / 8.0 for dim in _ADAPTIVE_DIMS}

        return scores, all_contribs

    # ── weight update ────────────────────────────────────────────

    def _update_weights(self) -> None:
        """Exponentiated Gradient (OMD-NE) weight update with adaptive η."""
        self._weight_history.append(dict(self.weights))

        # Add small uniform loss to prevent weight collapse
        for dim in _ADAPTIVE_DIMS:
            self._loss_acc[dim] += 0.01

        for dim in _ADAPTIVE_DIMS:
            self.weights[dim] *= math.exp(-self.eta * self._loss_acc[dim])

        total = sum(self.weights.values())
        if total > 0:
            for dim in _ADAPTIVE_DIMS:
                self.weights[dim] /= total
        else:
            for dim in _ADAPTIVE_DIMS:
                self.weights[dim] = 1.0 / 8.0

        for dim in _ADAPTIVE_DIMS:
            self._loss_acc[dim] = 0.0

    # ── analysis interface ────────────────────────────────────────

    def set_loading_pressure(self, pressure: float) -> None:
        """Adapt cost-weight based on loading activity.

        When loading is heavily recomputing (high pressure), increase
        the cost dimension's effective weight to protect expensive blocks.
        """
        # Scale w_cost by loading pressure: up to +50% when pressure=1.0
        boost = 1.0 + pressure * 0.5
        self.w_cost = min(0.5, self.w_cost * boost)

    def get_adaptive_stats(self) -> dict:
        """Return adaptive learning statistics."""
        return {
            "weights": dict(self.weights),
            "ghost_hits": dict(self._ghost_hits),
            "eta": self.eta,
            "total_evictions": self._total_evictions,
            "weight_history": self._weight_history,
            "exploration_rate": self.exploration_rate,
        }

    def get_stats(self) -> dict:
        """Return eviction statistics for cross-policy coordination."""
        return {
            "type": "AdaptiveHybridEviction",
            **self.get_adaptive_stats(),
        }

    def get_eviction_pressure(self) -> float:
        """Estimated eviction pressure from eviction frequency."""
        if self._total_evictions > 0:
            return min(1.0, self._total_evictions / max(1, self._total_evictions + 100))
        return 0.0
