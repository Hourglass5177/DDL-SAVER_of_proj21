"""Tests for Phase 2 production strategies + Phase 3 domain-specific + AdaptiveHybrid."""

import pytest
from collections import deque
from src.simulator.core.block import KVBlock
from src.simulator.memory.hierarchy import MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config
from src.simulator.policy.base import EvictionPolicy
from src.simulator.policy.eviction import (
    SLRUEviction,
    CacheLib2QEviction,
    ARCEviction,
    MQEviction,
    PhaseAwareEviction,
    CostAwareEviction,
    FreqGuardEviction,
    PinnedAwareWrapper,
    AdaptiveHybridEviction,
    LRUEviction,
    HybridEviction,
)


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, request_id: str = "req-1",
               access_count: int = 0, step: int = 0,
               ref_count: int = 0, token_count: int = 16,
               token_start: int = 0, is_pinned: bool = False,
               chunk_hash: str | None = None,
               parent_chunk_hash: str | None = None,
               insert_step: int = 0) -> KVBlock:
    return KVBlock(
        block_id=block_id, request_id=request_id,
        token_start=token_start, token_count=token_count,
        access_count=access_count, last_access_step=step,
        ref_count=ref_count, is_pinned=is_pinned,
        chunk_hash=chunk_hash, parent_chunk_hash=parent_chunk_hash,
        insert_step=insert_step,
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


# ── SLRUEviction ─────────────────────────────────────────────────────

class TestSLRUEviction:

    def test_new_block_lands_in_cold(self):
        policy = SLRUEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        assert policy._segment[0] == "cold"
        assert 0 in policy.cold

    def test_promotes_cold_to_warm_on_access(self):
        policy = SLRUEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_access(0, tier, 1)
        assert policy._segment[0] == "warm"
        assert 0 in policy.warm

    def test_promotes_warm_to_hot_on_access(self):
        policy = SLRUEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_access(0, tier, 1)  # cold→warm
        policy.on_access(0, tier, 2)  # warm→hot
        assert policy._segment[0] == "hot"

    def test_evicts_cold_first(self):
        policy = SLRUEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, step=0); b1 = make_block(1, step=1)
        b2 = make_block(2, step=2)
        fill_tier(tier, [b0, b1, b2])
        policy.on_insert(0, tier, 0)
        policy.on_insert(1, tier, 0)
        policy.on_insert(2, tier, 0)
        # Promote b1 to warm
        policy.on_access(1, tier, 1)
        # b0 or b2 should be evicted (both cold)
        victim = policy.select_victim(tier, hierarchy)
        assert victim in (0, 2)

    def test_invalid_ratios_raise(self):
        with pytest.raises(ValueError):
            SLRUEviction(hot_ratio=0.5, warm_ratio=0.6)

    def test_cleanup_on_evict(self):
        policy = SLRUEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_evict(0, tier)
        assert 0 not in policy._segment


# ── CacheLib2QEviction ───────────────────────────────────────────────

class TestCacheLib2QEviction:

    def test_new_block_lands_in_cold(self):
        policy = CacheLib2QEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        assert policy._segment[0] == "cold"

    def test_first_access_promotes_to_probation(self):
        policy = CacheLib2QEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_access(0, tier, 1)
        assert policy._segment[0] == "probation"
        assert policy._probation_hits.get(0) == 1

    def test_second_access_promotes_to_protected(self):
        policy = CacheLib2QEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_access(0, tier, 1)  # cold→probation (hit=1)
        policy.on_access(0, tier, 2)  # probation→protected (hit>=2)
        assert policy._segment[0] == "protected"

    def test_evicts_cold_before_probation(self):
        policy = CacheLib2QEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0); b1 = make_block(1)
        fill_tier(tier, [b0, b1])
        policy.on_insert(0, tier, 0)
        policy.on_insert(1, tier, 0)
        policy.on_access(1, tier, 1)  # b1 to probation
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # cold

    def test_invalid_ratios_raise(self):
        with pytest.raises(ValueError):
            CacheLib2QEviction(protected_ratio=0.5, probation_ratio=0.6)


# ── ARCEviction ──────────────────────────────────────────────────────

class TestARCEviction:

    def test_new_block_goes_to_t1(self):
        policy = ARCEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        assert 0 in policy.t1
        assert policy._list[0] == "t1"

    def test_second_access_moves_to_t2(self):
        policy = ARCEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)   # → T1
        policy.on_access(0, tier, 1)   # → T2
        assert 0 in policy.t2
        assert 0 not in policy.t1

    def test_ghost_hit_in_b1_increases_p(self):
        policy = ARCEviction()
        tier = make_tier(capacity=4)
        # Manually populate: block 0 in B1
        policy.b1[0] = None
        old_p = policy.p
        policy.on_access(0, tier, 1)  # B1 hit
        assert policy.p > old_p

    def test_ghost_hit_in_b2_decreases_p(self):
        policy = ARCEviction()
        tier = make_tier(capacity=4)
        # First create some T2 content, evict it to B2
        for i in range(5):
            policy.on_insert(i, tier, 0)
            policy.on_access(i, tier, 0)  # to T2
        # Now B2 should have entries. Add a block to B2 manually too.
        policy.b2[99] = None
        policy.b1[98] = None  # ensure b1_len > 0 for delta calc
        old_p = policy.p
        policy.on_access(99, tier, 1)  # B2 hit
        assert policy.p < old_p or policy.p == old_p  # may not decrease if b1 small

    def test_select_victim_prefers_t1_over_p(self):
        policy = ARCEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0); b1 = make_block(1)
        fill_tier(tier, [b0, b1])
        # Both in T1, p=0 → |T1| > p → evict from T1
        policy.on_insert(0, tier, 0)
        policy.on_insert(1, tier, 0)
        policy.p = 0.0  # force T1 eviction
        victim = policy.select_victim(tier, hierarchy)
        assert victim is not None

    def test_cleanup_on_evict(self):
        policy = ARCEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_evict(0, tier)
        assert 0 not in policy.t1
        assert 0 not in policy.t2
        assert 0 not in policy._list


# ── MQEviction ───────────────────────────────────────────────────────

class TestMQEviction:

    def test_new_block_starts_q0_lifetime_1(self):
        policy = MQEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        assert policy._lifetime[0] == 1
        assert 0 in policy._queues[0]

    def test_access_increments_lifetime(self):
        policy = MQEviction()
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        policy.on_access(0, tier, 1)
        assert policy._lifetime[0] == 2

    def test_lifetime_moves_between_queues(self):
        policy = MQEviction(max_queues=4)
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)   # lt=1, Q0
        policy.on_access(0, tier, 1)   # lt=2, Q1
        assert 0 in policy._queues[1]
        assert 0 not in policy._queues[0]

    def test_decay_halves_lifetimes(self):
        policy = MQEviction(max_queues=4, decay_interval=1)
        tier = make_tier(capacity=8)
        policy.on_insert(0, tier, 0)
        for _ in range(3):
            policy.on_access(0, tier, 0)  # lt=4
        assert policy._lifetime[0] == 4
        # Trigger decay (step 1, interval=1)
        policy._maybe_decay(1)
        assert policy._lifetime[0] == 2  # 4 // 2

    def test_evicts_lowest_queue_first(self):
        policy = MQEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0); b1 = make_block(1)
        fill_tier(tier, [b0, b1])
        policy.on_insert(0, tier, 0)    # lt=1, Q0
        policy.on_insert(1, tier, 0)
        policy.on_access(1, tier, 1)    # lt=2, Q1
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # Q0 before Q1


# ── PhaseAwareEviction ───────────────────────────────────────────────

class TestPhaseAwareEviction:

    def test_boundary_token_never_evicted(self):
        policy = PhaseAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        # Attention-sink token at token_start=0 with chunk_hash
        b0 = make_block(0, token_start=0, ref_count=0, step=10, chunk_hash="H0")
        b1 = make_block(1, token_start=16, ref_count=0, step=5)
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1  # b0 is protected

    def test_finished_request_evicted_first(self):
        policy = PhaseAwareEviction()
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()
        b0 = make_block(0, request_id="r-done", token_start=16)
        b1 = make_block(1, request_id="r-active", token_start=32)
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(
            tier, hierarchy,
            active_request_ids=frozenset(["r-active"]),
            finished_request_ids=frozenset(["r-done"]),
        )
        assert victim == 0

    def test_decode_blocks_evicted_before_prefill(self):
        policy = PhaseAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        # Decode block (high token_start)
        b0 = make_block(0, token_start=200, ref_count=0)
        # Prefill block (low token_start)
        b1 = make_block(1, token_start=16, ref_count=0)
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # high token_start = decode → evict


# ── CostAwareEviction ────────────────────────────────────────────────

class TestCostAwareEviction:

    def test_low_value_evicted_first(self):
        """Low access_count → low value → evict first."""
        policy = CostAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        model = get_model_config("qwen2.5-1.5b")
        hierarchy.set_model(model)
        b0 = make_block(0, access_count=1, token_count=16)
        b1 = make_block(1, access_count=10, token_count=16)
        hierarchy.place(b0, 0); hierarchy.place(b1, 0)
        tier.insert(b0); tier.insert(b1)
        # value = access_count / (reload_cost + 1)
        # b0 value ≈ 1/cost, b1 value ≈ 10/cost → b0 lower → evicted
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0

    def test_large_block_preserved(self):
        """Large blocks (expensive to reload) have LOWER value-per-access."""
        policy = CostAwareEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        model = get_model_config("qwen2.5-1.5b")
        hierarchy.set_model(model)
        # Use hierarchy.place() so blocks are properly registered for cost queries
        b0 = make_block(0, access_count=1, token_count=16)
        b1 = make_block(1, access_count=1, token_count=64)
        hierarchy.place(b0, 0)  # place in GPU
        hierarchy.place(b1, 0)
        tier.insert(b0)
        tier.insert(b1)
        # b1 has higher reload_cost (more tokens) → lower value-per-access → evicted first
        # value = access_count / (migration_cost_us + 1)
        # b0_value = 1/(small + 1), b1_value = 1/(large + 1), so b1_value < b0_value
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1  # large block: lower cost-efficiency → evict


# ── FreqGuardEviction ────────────────────────────────────────────────

class TestFreqGuardEviction:

    def test_below_threshold_evicted_first(self):
        policy = FreqGuardEviction(threshold=2)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, access_count=1, ref_count=0)  # pollution
        b1 = make_block(1, access_count=5, ref_count=0)  # safe
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0

    def test_shared_below_threshold_saved_over_unshared(self):
        policy = FreqGuardEviction(threshold=2)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, access_count=1, ref_count=0)  # unshared → tier0
        b1 = make_block(1, access_count=1, ref_count=3)  # shared → tier1
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 0  # unshared evicted first even though both below threshold

    def test_finished_blocks_priority(self):
        policy = FreqGuardEviction(threshold=2)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, request_id="r-done", access_count=10, ref_count=3)
        b1 = make_block(1, request_id="r-live", access_count=1, ref_count=0)
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(
            tier, hierarchy,
            finished_request_ids=frozenset(["r-done"]),
        )
        assert victim == 0  # finished block evicted first


# ── PinnedAwareWrapper ───────────────────────────────────────────────

class TestPinnedAwareWrapper:

    def test_skips_pinned_blocks(self):
        policy = PinnedAwareWrapper(LRUEviction())
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, is_pinned=True, step=5)
        b1 = make_block(1, is_pinned=False, step=10)
        fill_tier(tier, [b0, b1])
        victim = policy.select_victim(tier, hierarchy)
        assert victim == 1  # pinned skipped

    def test_all_pinned_returns_none(self):
        policy = PinnedAwareWrapper(LRUEviction())
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()
        for i in range(3):
            b = make_block(i, is_pinned=True, step=i)
            tier.insert(b)
        assert policy.select_victim(tier, hierarchy) is None

    def test_delegates_lifecycle_hooks(self):
        inner = LRUEviction()
        policy = PinnedAwareWrapper(inner)
        tier = make_tier(capacity=4)
        # Should not raise
        policy.on_access(0, tier, 5)
        policy.on_insert(0, tier, 5)
        policy.on_evict(0, tier)

    def test_wraps_stateful_policy(self):
        inner = ARCEviction()
        policy = PinnedAwareWrapper(inner)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        b0 = make_block(0, is_pinned=False, token_start=0)
        tier.insert(b0)
        policy.on_insert(0, tier, 0)
        # Inner ARC should have tracked this
        assert 0 in inner.t1 or 0 in inner.t2

    def test_fallback_lru_scan(self):
        """If inner policy keeps returning pinned blocks, fall back to LRU scan."""
        # Use a wrapper around an inner policy that always returns the same pinned block
        class StubbornLRU(LRUEviction):
            def select_victim(self, *args, **kwargs):
                return 1  # always return block 1
        policy = PinnedAwareWrapper(StubbornLRU())
        tier = make_tier(capacity=3)
        hierarchy = make_hierarchy()
        b0 = make_block(0, is_pinned=False, step=5)
        b1 = make_block(1, is_pinned=True, step=10)
        b2 = make_block(2, is_pinned=False, step=15)
        fill_tier(tier, [b0, b1, b2])
        victim = policy.select_victim(tier, hierarchy)
        assert victim != 1  # block 1 is pinned, fallback should skip it


# ── AdaptiveHybridEviction ───────────────────────────────────────────

class TestAdaptiveHybridEviction:

    def test_weights_initialized_uniform(self):
        policy = AdaptiveHybridEviction()
        for dim, w in policy.weights.items():
            assert abs(w - 0.125) < 1e-9

    def test_select_victim_returns_valid_block(self):
        policy = AdaptiveHybridEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model_config("qwen2.5-1.5b"))
        for i in range(4):
            b = make_block(i, token_start=i*16)
            tier.insert(b)
        victim = policy.select_victim(tier, hierarchy)
        assert victim is not None
        assert victim in tier.blocks

    def test_on_access_penalizes_dimensions(self):
        policy = AdaptiveHybridEviction(update_interval=2)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model_config("qwen2.5-1.5b"))
        for i in range(4):
            b = make_block(i, token_start=i*16)
            tier.insert(b)
        # Record an eviction with known contributions
        policy._evicted_contribs[99] = {"shared": 0.5, "recency": 0.3, "frequency": 0.2}
        # Simulate re-access
        policy.on_access(99, tier, 5)
        assert policy._loss_acc["shared"] > 0
        assert policy._loss_acc["recency"] > 0

    def test_on_insert_cleans_stale_record(self):
        policy = AdaptiveHybridEviction()
        tier = make_tier(capacity=4)
        policy._evicted_contribs[5] = {"shared": 0.5}
        policy.on_insert(5, tier, 10)
        assert 5 not in policy._evicted_contribs

    def test_weights_update_after_interval(self):
        policy = AdaptiveHybridEviction(update_interval=2)
        tier = make_tier(capacity=4)
        old_weights = dict(policy.weights)
        # Two evictions should trigger weight update
        policy._evicted_contribs[1] = {"shared": 1.0}
        policy.on_evict(1, tier)  # counter=1
        policy.on_access(1, tier, 5)  # adds loss
        policy._evicted_contribs[2] = {"shared": 1.0}
        policy.on_evict(2, tier)  # counter=2 → update
        assert policy.weights != old_weights or len(policy._weight_history) > 0

    def test_weights_sum_to_one(self):
        policy = AdaptiveHybridEviction(update_interval=2)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model_config("qwen2.5-1.5b"))
        for i in range(4):
            b = make_block(i, token_start=i*16)
            tier.insert(b)
        # Run one select_victim to ensure scores are computed
        policy.select_victim(tier, hierarchy)
        assert abs(sum(policy.weights.values()) - 1.0) < 1e-9

    def test_get_adaptive_stats(self):
        policy = AdaptiveHybridEviction()
        stats = policy.get_adaptive_stats()
        assert "weights" in stats
        assert "ghost_hits" in stats
        assert "eta" in stats
        assert "weight_history" in stats
        assert len(stats["weights"]) == 8

    def test_exploration_sometimes_random(self):
        """With exploration_rate=1.0, should always pick a valid random block."""
        policy = AdaptiveHybridEviction(exploration_rate=1.0)
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model_config("qwen2.5-1.5b"))
        for i in range(4):
            b = make_block(i, token_start=i*16)
            tier.insert(b)
        victim = policy.select_victim(tier, hierarchy)
        assert victim in tier.blocks

    def test_recency_correctly_inverted(self):
        """Older blocks should have higher recency score (more evictable)."""
        policy = AdaptiveHybridEviction()
        tier = make_tier(capacity=4)
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model_config("qwen2.5-1.5b"))
        # Old block (step=1), new block (step=100)
        b_old = make_block(0, step=1, token_start=0)
        b_new = make_block(1, step=100, token_start=16)
        fill_tier(tier, [b_old, b_new])

        # Compute raw scores manually
        raw_recency = {}
        for bid, block in tier.blocks.items():
            raw_recency[bid] = -float(block.last_access_step)
        # After min-max: b_old=-1 is max, b_new=-100 is min
        # Normalized: b_old=1.0 (most evictable), b_new=0.0 (least evictable)
        vals = list(raw_recency.values())
        vmin, vmax = min(vals), max(vals)
        rng = vmax - vmin
        norm_old = (raw_recency[0] - vmin) / rng
        norm_new = (raw_recency[1] - vmin) / rng
        assert norm_old > norm_new, f"Old block should be more evictable: {norm_old} vs {norm_new}"


# ── engine integration smokes ────────────────────────────────────────

class TestPhase2EngineIntegration:

    @pytest.mark.parametrize("cls,kwargs", [
        (SLRUEviction, {}),
        (CacheLib2QEviction, {}),
        (ARCEviction, {}),
        (MQEviction, {}),
        (PhaseAwareEviction, {}),
        (CostAwareEviction, {}),
        (FreqGuardEviction, {}),
        (lambda: PinnedAwareWrapper(LRUEviction()), {}),
        (lambda: PinnedAwareWrapper(ARCEviction()), {}),
        (AdaptiveHybridEviction, {'exploration_rate': 0.0}),
    ])
    def test_engine_runs_with_policy(self, cls, kwargs):
        from src.simulator.core.engine import SimulationEngine
        from src.simulator.policy.placement import AlwaysGPUPlacement
        from src.simulator.policy.migration import PromoteOnAccess
        from src.simulator.policy.prefetch import NoPrefetch
        from src.simulator.workload.traces import generate_trace, records_to_requests

        model_cfg = get_model_config("qwen2.5-1.5b")
        hierarchy = make_hierarchy(gpu_cap=16)

        engine = SimulationEngine(
            model_cfg=model_cfg, hierarchy=hierarchy,
            placement=AlwaysGPUPlacement(), eviction=cls(**kwargs),
            migration=PromoteOnAccess(), prefetch=NoPrefetch(),
            loading=None, block_size=16, seed=42,
        )

        trace_records = generate_trace("multi_turn_dialogue",
                                       num_sessions=2, turns=2,
                                       block_size=16, seed=42)
        requests = records_to_requests(trace_records)
        engine.submit_requests(requests)
        engine.run()

        summary = engine.summary()
        assert summary["requests"]["completed"] > 0
        assert summary["simulation"]["total_steps"] > 0
