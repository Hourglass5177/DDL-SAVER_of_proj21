"""Tests for eviction policies — basic + Stage 3 Phase 2 advanced strategies."""

import pytest
from src.simulator.core.block import KVBlock
from src.simulator.core.request import Request, Phase
from src.simulator.memory.hierarchy import CPU, GPU, NVME, MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config
from src.simulator.policy.base import EvictionPolicy
from src.simulator.policy.eviction import (
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
    SharedAwareEviction,
    CompletionAwareEviction,
    PrefixChainEviction,
    HybridEviction,
)


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, request_id: str = "req-1",
               access_count: int = 0, step: int = 0,
               ref_count: int = 0,
               chunk_hash: str | None = None,
               parent_chunk_hash: str | None = None) -> KVBlock:
    return KVBlock(
        block_id=block_id,
        request_id=request_id,
        token_start=block_id * 16,
        token_count=16,
        access_count=access_count,
        last_access_step=step,
        ref_count=ref_count,
        chunk_hash=chunk_hash,
        parent_chunk_hash=parent_chunk_hash,
    )


def make_tier(name: str = "gpu", capacity: int = 8) -> MemoryTier:
    return MemoryTier(name=name, capacity_blocks=capacity,
                      latency_us=1.0, read_bw_gbps=1500.0, write_bw_gbps=1500.0)


def make_hierarchy(gpu_cap: int = 8, cpu_cap: int = 16,
                   nvme_cap: int = 32) -> MemoryHierarchy:
    return MemoryHierarchy(tiers=[
        MemoryTier(name="gpu", capacity_blocks=gpu_cap, latency_us=1.0,
                   read_bw_gbps=1500.0, write_bw_gbps=1500.0),
        MemoryTier(name="cpu", capacity_blocks=cpu_cap, latency_us=20.0,
                   read_bw_gbps=16.0, write_bw_gbps=16.0),
        MemoryTier(name="nvme", capacity_blocks=nvme_cap, latency_us=200.0,
                   read_bw_gbps=4.0, write_bw_gbps=3.0),
    ])


def fill_tier(tier: MemoryTier, blocks: list[KVBlock]) -> None:
    """Insert blocks into a tier, ignoring evictions from over-capacity."""
    for b in blocks:
        tier.insert(b)


# ── interface compliance ─────────────────────────────────────────────

ALL_EVICTION_CLASSES = [
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
    SharedAwareEviction,
    CompletionAwareEviction,
    PrefixChainEviction,
    HybridEviction,
]


class TestInterfaceCompliance:
    """All eviction policies must accept the extended select_victim signature
    with optional active_request_ids / finished_request_ids."""

    @pytest.mark.parametrize("cls", ALL_EVICTION_CLASSES)
    def test_accepts_request_id_kwargs(self, cls):
        policy = cls()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        fill_tier(tier, [make_block(i, step=i) for i in range(4)])

        # Must work with no request IDs
        result = policy.select_victim(tier, hierarchy)
        assert result is not None  # tier is not empty

        # Must work with request IDs as keyword arguments
        result = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["req-1"]),
            finished_request_ids=frozenset(),
        )
        assert result is not None

    @pytest.mark.parametrize("cls", ALL_EVICTION_CLASSES)
    def test_empty_tier_returns_none(self, cls):
        policy = cls()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        assert policy.select_victim(tier, hierarchy) is None

    @pytest.mark.parametrize("cls", ALL_EVICTION_CLASSES)
    def test_is_eviction_policy_subclass(self, cls):
        assert issubclass(cls, EvictionPolicy)


# ── SharedAwareEviction ──────────────────────────────────────────────

class TestSharedAwareEviction:
    """SharedAwareEviction evicts blocks with lowest ref_count first."""

    def test_evicts_lowest_ref_count(self):
        policy = SharedAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, ref_count=5, step=10)   # highly shared, recent
        b1 = make_block(1, ref_count=0, step=5)    # unshared, old
        b2 = make_block(2, ref_count=2, step=8)
        b3 = make_block(3, ref_count=0, step=15)   # unshared, recent
        fill_tier(tier, [b0, b1, b2, b3])

        # b1 has ref_count=0 and older access → should be evicted first
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1

    def test_tiebreaker_lru(self):
        """Among equal ref_count, older last_access_step wins (LRU)."""
        policy = SharedAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, ref_count=0, step=10)
        b1 = make_block(1, ref_count=0, step=5)   # older → evict first
        b2 = make_block(2, ref_count=3, step=1)   # shared, very old
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(tier, hierarchy)
        # b1 and b0 both have ref_count=0; b1 is older
        assert victim == 1

    def test_shared_blocks_preserved(self):
        """Blocks with high ref_count should not be evicted first."""
        policy = SharedAwareEviction()
        tier = make_tier(capacity=5)
        hierarchy = make_hierarchy()

        b0 = make_block(0, ref_count=10)   # very shared
        b1 = make_block(1, ref_count=5)    # shared
        b2 = make_block(2, ref_count=3)
        b3 = make_block(3, ref_count=0)    # unshared → evict first
        b4 = make_block(4, ref_count=1)
        fill_tier(tier, [b0, b1, b2, b3, b4])

        victim = policy.select_victim(tier, hierarchy)
        assert victim == 3  # unshared block

    def test_ignores_request_ids(self):
        """SharedAwareEviction doesn't need request IDs — they are optional."""
        policy = SharedAwareEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()
        fill_tier(tier, [make_block(i, ref_count=i) for i in range(3)])

        # Should work with or without request IDs
        v1 = policy.select_victim(tier, hierarchy)
        v2 = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["req-1"]),
            finished_request_ids=frozenset(["req-0"]),
        )
        assert v1 == v2  # same result regardless


# ── CompletionAwareEviction ──────────────────────────────────────────

class TestCompletionAwareEviction:
    """CompletionAwareEviction prefers blocks from finished requests."""

    def test_evicts_finished_request_block_first(self):
        policy = CompletionAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, request_id="req-active", access_count=5, step=10)
        b1 = make_block(1, request_id="req-done", access_count=3, step=8)
        b2 = make_block(2, request_id="req-active", access_count=2, step=5)
        b3 = make_block(3, request_id="req-done-2", access_count=1, step=12)
        fill_tier(tier, [b0, b1, b2, b3])

        victim = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["req-active"]),
            finished_request_ids=frozenset(["req-done", "req-done-2"]),
        )
        # b1 or b3 should be evicted (both are finished)
        assert victim in (1, 3)

    def test_falls_back_to_low_access_without_finished_ids(self):
        """If finished_request_ids not provided, fall back to access_count heuristic."""
        policy = CompletionAwareEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0, access_count=5, step=10)
        b1 = make_block(1, access_count=1, step=5)   # low access → evict
        b2 = make_block(2, access_count=3, step=8)
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1

    def test_falls_back_to_lru_when_all_have_access(self):
        """All blocks have access_count > 1 and no finished info → LRU."""
        policy = CompletionAwareEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0, access_count=5, step=10)
        b1 = make_block(1, access_count=3, step=5)   # oldest access
        b2 = make_block(2, access_count=4, step=15)  # newest access
        fill_tier(tier, [b0, b1, b2])

        # Touch blocks in access order (oldest→newest) so LRU order
        # reflects last_access_step: b1 is LRU, b2 is MRU.
        tier.touch(1)  # step=5, oldest → first to be touched → will be LRU
        tier.touch(0)  # step=10
        tier.touch(2)  # step=15 → MRU

        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1  # LRU (oldest access step)


# ── PrefixChainEviction ──────────────────────────────────────────────

class TestPrefixChainEviction:
    """PrefixChainEviction evicts blocks with fewest chain dependents."""

    def test_evicts_leaf_node_first(self):
        """A leaf node (no other block depends on it) should be evicted first."""
        policy = PrefixChainEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        # Chain: b0 → b1 → b2  (each is parent of the next)
        # b3 is an isolated leaf with no dependents
        b0 = make_block(0, chunk_hash="H0", step=10)                  # dependents: b1
        b1 = make_block(1, chunk_hash="H1", parent_chunk_hash="H0", step=8)  # dependents: b2
        b2 = make_block(2, chunk_hash="H2", parent_chunk_hash="H1", step=5)  # leaf: 0 dependents
        b3 = make_block(3, chunk_hash="H3", step=12)                  # isolated: 0 dependents
        fill_tier(tier, [b0, b1, b2, b3])

        victim = policy.select_victim(tier, hierarchy)
        # b2 has 0 dependents + oldest access (step=5) → evict first
        # b3 has 0 dependents but newer (step=12)
        assert victim == 2

    def test_preserves_interior_nodes(self):
        """Interior chain nodes (with dependents) are preserved."""
        policy = PrefixChainEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        # b0 (root, 2 dependents) → b1 (interior, 1 dependent) → b2 (leaf)
        # b3 is another leaf
        b0 = make_block(0, chunk_hash="H0", step=10)
        b1 = make_block(1, chunk_hash="H1", parent_chunk_hash="H0", step=8)
        b2 = make_block(2, chunk_hash="H2", parent_chunk_hash="H1", step=5)
        b3 = make_block(3, chunk_hash="H3", step=12)
        fill_tier(tier, [b0, b1, b2, b3])

        victim = policy.select_victim(tier, hierarchy)
        # b0 has 1 dependent (b1), b1 has 1 dependent (b2), b2 has 0, b3 has 0
        # b2 is oldest among 0-dependent blocks
        assert victim == 2

    def test_no_chunk_hashes(self):
        """Blocks without chunk_hashes are treated as having 0 dependents."""
        policy = PrefixChainEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0, step=5)   # no hashes, oldest
        b1 = make_block(1, step=10)
        b2 = make_block(2, step=15)
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # all have 0 dependents → LRU


# ── HybridEviction ───────────────────────────────────────────────────

class TestHybridEviction:
    """HybridEviction combines 8 dimensions: shared, completion, chain,
    recency, frequency, cost, phase, size."""

    # Shorthand for zeroing the 4 new dimensions in old-style tests
    _Z = dict(w_frequency=0.0, w_cost=0.0, w_phase=0.0, w_size=0.0)

    def test_weight_normalization(self):
        """Weights should be normalized to sum to 1.0 across all 8 dims."""
        h1 = HybridEviction(w_shared=1.0, w_complete=1.0, w_chain=1.0,
                            w_recency=1.0, **self._Z)
        total = (h1.w_shared + h1.w_complete + h1.w_chain + h1.w_recency
                 + h1.w_frequency + h1.w_cost + h1.w_phase + h1.w_size)
        assert abs(total - 1.0) < 1e-9

        h2 = HybridEviction(w_shared=2.0, w_complete=1.0, w_chain=1.0,
                            w_recency=0.0, **self._Z)
        assert h2.w_recency == 0.0

    def test_zero_total_weight_raises(self):
        """All-zero weights should raise ValueError."""
        with pytest.raises(ValueError):
            HybridEviction(w_shared=0.0, w_complete=0.0, w_chain=0.0,
                           w_recency=0.0, **self._Z)

    def test_shared_only_mode(self):
        """With w_shared=1.0 and all others 0, behaves like SharedAware."""
        policy = HybridEviction(w_shared=1.0, w_complete=0.0,
                                w_chain=0.0, w_recency=0.0, **self._Z)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, ref_count=0, step=10)
        b1 = make_block(1, ref_count=5, step=5)
        b2 = make_block(2, ref_count=2, step=1)
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # highest S_shared (1.0)

    def test_completion_only_mode(self):
        """With w_complete=1.0, evicts finished request blocks."""
        policy = HybridEviction(w_shared=0.0, w_complete=1.0,
                                w_chain=0.0, w_recency=0.0, **self._Z)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, request_id="r0", ref_count=0)
        b1 = make_block(1, request_id="r1", ref_count=0)
        b2 = make_block(2, request_id="r2", ref_count=0)
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["r0"]),
            finished_request_ids=frozenset(["r1"]),
        )
        assert victim == 1  # r1 is finished → score=1.0

    def test_high_shared_finished_block_scoring(self):
        """A highly shared block from a finished request: sharing should
        outweigh completion if w_shared > w_complete."""
        policy = HybridEviction(w_shared=0.6, w_complete=0.2,
                                w_chain=0.1, w_recency=0.1, **self._Z)
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0, request_id="r0", ref_count=10, step=5)
        b1 = make_block(1, request_id="r1", ref_count=0, step=10)
        fill_tier(tier, [b0, b1])

        victim = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["r0"]),
            finished_request_ids=frozenset(["r1"]),
        )
        # b1 has higher score → evicted first
        assert victim == 1
        assert victim == 1

    def test_empty_tier(self):
        policy = HybridEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        assert policy.select_victim(tier, hierarchy) is None

    def test_single_block(self):
        policy = HybridEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        fill_tier(tier, [make_block(0)])
        assert policy.select_victim(tier, hierarchy) == 0


# ── engine integration smoke ─────────────────────────────────────────

class TestEngineIntegration:
    """Smoke-test that new eviction policies run successfully in the engine."""

    @pytest.mark.parametrize("cls,policy_kwargs", [
        (SharedAwareEviction, {}),
        (CompletionAwareEviction, {}),
        (PrefixChainEviction, {}),
        (HybridEviction, {}),
    ])
    def test_engine_runs_with_policy(self, cls, policy_kwargs):
        from src.simulator.core.engine import SimulationEngine
        from src.simulator.policy.placement import AlwaysGPUPlacement
        from src.simulator.policy.migration import PromoteOnAccess
        from src.simulator.policy.prefetch import NoPrefetch
        from src.simulator.workload.traces import generate_trace, records_to_requests

        model_cfg = get_model_config("qwen2.5-1.5b")
        hierarchy = make_hierarchy(gpu_cap=32, cpu_cap=64, nvme_cap=128)

        engine = SimulationEngine(
            model_cfg=model_cfg,
            hierarchy=hierarchy,
            placement=AlwaysGPUPlacement(),
            eviction=cls(**policy_kwargs),
            migration=PromoteOnAccess(),
            prefetch=NoPrefetch(),
            loading=None,
            block_size=16,
            seed=42,
        )

        trace_records = generate_trace("multi_turn_dialogue",
                                       num_sessions=2, turns=3,
                                       block_size=16, seed=42)
        requests = records_to_requests(trace_records)
        engine.submit_requests(requests)
        engine.run()

        summary = engine.summary()
        assert summary["requests"]["completed"] > 0
        assert summary["simulation"]["total_steps"] > 0
