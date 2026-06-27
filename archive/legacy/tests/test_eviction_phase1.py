"""Tests for Phase 1 classic eviction strategies and lifecycle hooks."""

import pytest
from src.simulator.core.block import KVBlock
from src.simulator.memory.hierarchy import MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config
from src.simulator.policy.eviction import (
    CLOCKEviction,
    SIEVEviction,
    HyperbolicEviction,
    GDSFEviction,
    LRU2Eviction,
    LRUEviction,
)
from src.simulator.policy.base import EvictionPolicy


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, request_id: str = "req-1",
               access_count: int = 0, step: int = 0,
               ref_count: int = 0, token_count: int = 16,
               insert_step: int = 0) -> KVBlock:
    return KVBlock(
        block_id=block_id, request_id=request_id,
        token_start=block_id * 16, token_count=token_count,
        access_count=access_count, last_access_step=step,
        ref_count=ref_count, insert_step=insert_step,
    )


def make_tier(name: str = "gpu", capacity: int = 8) -> MemoryTier:
    return MemoryTier(name=name, capacity_blocks=capacity,
                      latency_us=1.0, read_bw_gbps=1500.0, write_bw_gbps=1500.0)


def make_hierarchy(gpu_cap: int = 8) -> MemoryHierarchy:
    return MemoryHierarchy(tiers=[
        MemoryTier(name="gpu", capacity_blocks=gpu_cap, latency_us=1.0,
                   read_bw_gbps=1500.0, write_bw_gbps=1500.0),
        MemoryTier(name="cpu", capacity_blocks=16, latency_us=20.0,
                   read_bw_gbps=16.0, write_bw_gbps=16.0),
        MemoryTier(name="nvme", capacity_blocks=32, latency_us=200.0,
                   read_bw_gbps=4.0, write_bw_gbps=3.0),
    ])


def fill_tier(tier: MemoryTier, blocks: list[KVBlock]) -> None:
    for b in blocks:
        tier.insert(b)


# ── lifecycle hooks: base class default no-ops ────────────────────────

class TestLifecycleHooks:
    """Verify the lifecycle hooks exist and default to no-ops."""

    def test_hooks_are_noop_by_default(self):
        """All existing policies should accept hook calls without error."""
        policy = LRUEviction()
        tier = make_tier(capacity=4)
        fill_tier(tier, [make_block(i, step=i) for i in range(4)])

        # These should not raise
        policy.on_access(0, tier, 5)
        policy.on_insert(0, tier, 5)
        policy.on_evict(0, tier)

        # select_victim should still work
        assert policy.select_victim(tier, make_hierarchy()) is not None

    def test_current_step_accepted(self):
        """All policies accept current_step in select_victim."""
        policy = LRUEviction()
        tier = make_tier(capacity=4)
        fill_tier(tier, [make_block(i, step=i) for i in range(4)])

        # Should work with or without current_step
        v1 = policy.select_victim(tier, make_hierarchy())
        v2 = policy.select_victim(tier, make_hierarchy(), current_step=10)
        assert v1 == v2  # LRU ignores current_step, same result


# ── CLOCKEviction ─────────────────────────────────────────────────────

class TestCLOCKEviction:

    def test_referenced_blocks_get_second_chance(self):
        """Blocks with ref_bit=True should be skipped on first pass."""
        policy = CLOCKEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, step=1)  # not referenced
        b1 = make_block(1, step=2)  # referenced
        b2 = make_block(2, step=3)  # not referenced
        fill_tier(tier, [b0, b1, b2])

        # Mark b1 as referenced
        policy.on_access(1, tier, 5)

        # b0 or b2 should be evicted (both unreferenced)
        victim = policy.select_victim(tier, hierarchy, current_step=5)
        assert victim in (0, 2)
        assert victim != 1  # b1 should survive

    def test_ref_bit_cleared_after_pass(self):
        """After being skipped, ref_bit should be cleared for next round."""
        policy = CLOCKEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0)
        b1 = make_block(1)
        fill_tier(tier, [b0, b1])

        # Both referenced
        policy.on_access(0, tier, 1)
        policy.on_access(1, tier, 1)

        # First eviction: both should be skipped, end up evicting b0
        v1 = policy.select_victim(tier, hierarchy, current_step=2)
        tier.remove(v1)

        # Second eviction (only b1 left): should evict b1
        v2 = policy.select_victim(tier, hierarchy, current_step=3)
        if v2 is not None:
            assert v2 == 1

    def test_new_blocks_get_free_pass(self):
        """Newly inserted blocks start with ref_bit=True."""
        policy = CLOCKEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0)
        fill_tier(tier, [b0])
        policy.on_insert(0, tier, 1)

        assert policy.ref_bits.get(0, False) is True

    def test_state_cleanup_on_evict(self):
        """Evicted blocks are removed from ref_bits."""
        policy = CLOCKEviction()
        policy.on_insert(0, make_tier(), 1)
        assert 0 in policy.ref_bits
        policy.on_evict(0, make_tier())
        assert 0 not in policy.ref_bits


# ── SIEVEviction ──────────────────────────────────────────────────────

class TestSIEVEviction:

    def test_unvisited_blocks_evicted_first(self):
        """Blocks never visited (visited=False) are immediate victims."""
        policy = SIEVEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0)  # not visited
        b1 = make_block(1)  # visited
        b2 = make_block(2)  # not visited
        fill_tier(tier, [b0, b1, b2])
        policy.on_insert(0, tier, 1)
        policy.on_insert(1, tier, 1)
        policy.on_insert(2, tier, 1)
        policy.on_access(1, tier, 2)  # mark b1 visited

        victim = policy.select_victim(tier, hierarchy, current_step=3)
        # b0 or b2 (both unvisited); b1 (visited) should survive
        assert victim in (0, 2)
        assert victim != 1

    def test_visited_cleared_after_pass(self):
        """Visited flag is cleared when the hand sweeps past."""
        policy = SIEVEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0)
        b1 = make_block(1)
        fill_tier(tier, [b0, b1])
        policy.on_insert(0, tier, 1)
        policy.on_insert(1, tier, 1)
        policy.on_access(0, tier, 1)  # b0 visited

        # First eviction: b0 visited → cleared, b1 unvisited → evicted
        v1 = policy.select_victim(tier, hierarchy, current_step=2)
        assert v1 == 1

        # b0's visited flag was cleared. Next eviction should get b0.
        tier.remove(1)
        v2 = policy.select_victim(tier, hierarchy, current_step=3)
        assert v2 == 0

    def test_new_blocks_enter_unvisited(self):
        """SIEVE: new blocks start unvisited — they must earn their keep."""
        policy = SIEVEviction()
        tier = make_tier(capacity=4)
        policy.on_insert(0, tier, 1)
        assert policy.visited.get(0) is False


# ── HyperbolicEviction ────────────────────────────────────────────────

class TestHyperbolicEviction:

    def test_low_priority_evicted_first(self):
        """Block with lowest access_count/time_in_cache evicted first."""
        policy = HyperbolicEviction(sample_size=100)  # evaluate all
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        # b0: access_count=1, age=10 → priority=0.10
        b0 = make_block(0, access_count=1, insert_step=0)
        # b1: access_count=5, age=10 → priority=0.50
        b1 = make_block(1, access_count=5, insert_step=0)
        # b2: access_count=1, age=2 → priority=0.33
        b2 = make_block(2, access_count=1, insert_step=8)
        fill_tier(tier, [b0, b1, b2])

        victim = policy.select_victim(tier, hierarchy, current_step=10)
        # b0 has priority 1/10=0.10 (lowest) → should be evicted
        assert victim == 0

    def test_sampling_mode(self):
        """With small sample_size, should still work correctly."""
        policy = HyperbolicEviction(sample_size=2)
        tier = make_tier(capacity=10)
        hierarchy = make_hierarchy()
        fill_tier(tier, [make_block(i, step=i) for i in range(10)])

        victim = policy.select_victim(tier, hierarchy, current_step=5)
        assert victim is not None
        assert 0 <= victim < 10

    def test_fall_back_on_empty_tier(self):
        policy = HyperbolicEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        assert policy.select_victim(tier, hierarchy, current_step=0) is None


# ── GDSFEviction ──────────────────────────────────────────────────────

class TestGDSFEviction:

    def test_small_frequent_blocks_preserved(self):
        """Small blocks (large 1/token_count) with high frequency survive."""
        policy = GDSFEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()

        b0 = make_block(0, token_count=16)  # small, will get high initial priority
        b1 = make_block(1, token_count=64)  # large, lower initial priority
        fill_tier(tier, [b0, b1])
        policy.on_insert(0, tier, 0)
        policy.on_insert(1, tier, 0)

        # b1 has lower priority (inflation + 1/64 < inflation + 1/16)
        # So b1 should be evicted first
        victim = policy.select_victim(tier, hierarchy, current_step=1)
        assert victim == 1

    def test_inflation_monotonically_increases(self):
        """Inflation value should increase after eviction."""
        policy = GDSFEviction()
        tier = make_tier(capacity=2)
        hierarchy = make_hierarchy()

        old_inflation = policy.inflation
        fill_tier(tier, [make_block(0), make_block(1)])
        policy.on_insert(0, tier, 0)
        policy.on_insert(1, tier, 0)

        victim = policy.select_victim(tier, hierarchy, current_step=1)
        policy.on_evict(victim, tier)
        assert policy.inflation >= old_inflation

    def test_priority_increases_on_access(self):
        """Access should increase a block's priority."""
        policy = GDSFEviction()
        tier = make_tier(capacity=2)
        b0 = make_block(0, token_count=16)
        tier.insert(b0)  # add block to tier so on_insert can read its metadata
        policy.on_insert(0, tier, 0)
        old_p = policy._current_priority[0]
        policy.on_access(0, tier, 1)
        new_p = policy._current_priority[0]
        assert new_p > old_p

    def test_fall_back_on_empty_tier(self):
        policy = GDSFEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        assert policy.select_victim(tier, hierarchy) is None


# ── LRU2Eviction ──────────────────────────────────────────────────────

class TestLRU2Eviction:

    def test_single_access_blocks_evicted_first(self):
        """Blocks accessed only once have second-to-last=0 → evict first."""
        policy = LRU2Eviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        b0 = make_block(0)
        b1 = make_block(1)
        fill_tier(tier, [b0, b1])

        # b0: accessed once at step 1
        policy.on_insert(0, tier, 1)
        # b1: accessed twice (steps 1 and 5)
        policy.on_insert(1, tier, 1)
        policy.on_access(1, tier, 5)

        victim = policy.select_victim(tier, hierarchy, current_step=10)
        # b0: backward K-distance = (0, 1) → second-to-last=0 → evict first
        assert victim == 0

    def test_backward_k_distance_ordering(self):
        """Blocks with smaller second-to-last access evicted first."""
        policy = LRU2Eviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()

        # b0: accessed at steps 1, 3 → (last=3, second=1)
        policy.on_insert(0, tier, 1)
        policy.on_access(0, tier, 3)
        # b1: accessed at steps 2, 8 → (last=8, second=2)
        policy.on_insert(1, tier, 2)
        policy.on_access(1, tier, 8)
        fill_tier(tier, [make_block(0), make_block(1)])

        victim = policy.select_victim(tier, hierarchy, current_step=10)
        # b0: second=1, b1: second=2. b0 has smaller second → evicted first
        assert victim == 0

    def test_state_cleanup_on_evict(self):
        policy = LRU2Eviction()
        policy.on_insert(0, make_tier(), 1)
        assert 0 in policy._access_log
        policy.on_evict(0, make_tier())
        assert 0 not in policy._access_log


# ── engine integration smoke ──────────────────────────────────────────

class TestPhase1EngineIntegration:

    @pytest.mark.parametrize("cls,kwargs", [
        (CLOCKEviction, {}),
        (SIEVEviction, {}),
        (HyperbolicEviction, {'sample_size': 8}),
        (GDSFEviction, {}),
        (LRU2Eviction, {}),
    ])
    def test_engine_runs_with_policy(self, cls, kwargs):
        from src.simulator.core.engine import SimulationEngine
        from src.simulator.policy.placement import AlwaysGPUPlacement
        from src.simulator.policy.migration import PromoteOnAccess
        from src.simulator.policy.prefetch import NoPrefetch
        from src.simulator.workload.traces import generate_trace, records_to_requests

        model_cfg = get_model_config("qwen2.5-1.5b")
        hierarchy = make_hierarchy(gpu_cap=32)

        engine = SimulationEngine(
            model_cfg=model_cfg,
            hierarchy=hierarchy,
            placement=AlwaysGPUPlacement(),
            eviction=cls(**kwargs),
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
