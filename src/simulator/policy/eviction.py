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
import random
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

    This is the baseline for comparison against LRU/LFU.
    """

    def select_victim(
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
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
        self,
        tier: "MemoryTier",
        hierarchy: "MemoryHierarchy",
        active_request_ids: "frozenset[str] | None" = None,
        finished_request_ids: "frozenset[str] | None" = None,
        current_step: int | None = None,
    ) -> Optional[int]:
        if not tier.blocks:
            return None

        # Prefer blocks from finished requests if we have that info
        if finished_request_ids:
            for bid in tier.blocks:
                block = tier.blocks[bid]
                if block.request_id in finished_request_ids:
                    return bid

        # Fallback: blocks with very low access count are likely stale
        for bid in tier.blocks:
            block = tier.blocks[bid]
            if block.access_count <= 1:
                return bid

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

        # Tier 1: blocks from finished requests
        if finished_request_ids:
            for bid in tier.blocks:
                if tier.blocks[bid].request_id in finished_request_ids:
                    return bid

        # Tier 2: blocks with access_count <= 1 (likely stale)
        for bid in tier.blocks:
            if tier.blocks[bid].access_count <= 1:
                return bid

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
    """Multi-factor weighted scoring eviction.

    **Motivation**: Real-world optimal eviction considers several signals
    simultaneously — no single factor (recency, frequency, sharing,
    completion, chain topology) dominates across all workloads.  Hybrid
    combines them into a linear score and lets experiments determine the
    best weights.

    **Score formula** (lower score → evict first)::

        score = w_shared   × S_shared(b)
              + w_complete × S_complete(b)
              + w_chain    × S_chain(b)
              + w_recency  × S_recency(b)

    where each sub-score is in [0, 1]:

    - **S_shared** = 1 / (1 + ref_count): 0 for heavily shared blocks
      (keep), 1 for unshared blocks (evict).
    - **S_complete** = 1 if block's request is finished else 0.
    - **S_chain** = 1 / (1 + dependent_count): 0 for interior chain
      nodes (keep), 1 for leaf nodes (evict).
    - **S_recency** = normalized rank in [0, 1] within the tier: 0 for
      most-recently-used, 1 for least-recently-used.

    **Default weights**: w_shared=0.4, w_complete=0.3, w_chain=0.2,
    w_recency=0.1.  These can be tuned per workload via constructor
    parameters.

    The policy uses only metadata available through vLLM's Connector
    interface: ``ref_count``, request phase, ``chunk_hash`` /
    ``parent_chunk_hash``, and access order.
    """

    def __init__(
        self,
        w_shared: float = 0.4,
        w_complete: float = 0.3,
        w_chain: float = 0.2,
        w_recency: float = 0.1,
    ) -> None:
        total = w_shared + w_complete + w_chain + w_recency
        if total <= 0:
            raise ValueError("HybridEviction weights must sum to > 0")
        # Normalize weights so they sum to 1.0 regardless of what the caller passes
        self.w_shared = w_shared / total
        self.w_complete = w_complete / total
        self.w_chain = w_chain / total
        self.w_recency = w_recency / total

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

            return (
                self.w_shared * s_shared
                + self.w_complete * s_complete
                + self.w_chain * s_chain
                + self.w_recency * s_recency
            )

        # Higher score → more evictable
        return max(tier.blocks.keys(), key=_score)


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
    proportional to the number of tokens in a block).  Small blocks are
    preferred for eviction; large blocks are preserved because they are
    more expensive to recompute.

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
