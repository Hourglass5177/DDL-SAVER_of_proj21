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
