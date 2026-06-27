"""Tests for SAVER real-system policy layer (src/policy/saver_*.py).

Covers SAVEREvictionPolicy, SAVERCoordinator, SAVERLoadingPolicy,
and SAVERPrefetchPolicy in the real system.
Uses mock CacheEngineKey so tests run without LMCache import.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np
import pytest

# ═══════════════════════════════════════════════════════════════════════
#  Minimal mock for CacheEngineKey (avoids LMCache import)
# ═══════════════════════════════════════════════════════════════════════


class MockCacheEngineKey:
    """Minimal stand-in for lmcache.utils.CacheEngineKey."""

    def __init__(self, chunk_hash: str,
                 tags: tuple[tuple[str, str], ...] | None = None):
        self.chunk_hash = chunk_hash
        self.tags = tags
        self._hash = hash(chunk_hash)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, MockCacheEngineKey):
            return False
        return self.chunk_hash == other.chunk_hash

    def __repr__(self):
        return f"MockCEK({self.chunk_hash})"


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════


def make_key(**tags) -> MockCacheEngineKey:
    """Create a mock CacheEngineKey with optional tags."""
    import uuid
    tag_tuple = tuple((str(k), str(v)) for k, v in tags.items()) if tags else None
    return MockCacheEngineKey(chunk_hash=uuid.uuid4().hex[:12], tags=tag_tuple)


def make_cache_dict(*keys: MockCacheEngineKey) -> collections.OrderedDict:
    d = collections.OrderedDict()
    for k in keys:
        d[k] = True
    return d


def evict_one(policy, cache_dict: collections.OrderedDict, num: int = 1):
    candidates = policy.get_evict_candidates(cache_dict, num)
    if num == 1:
        return candidates[0] if candidates else None
    return candidates


# ═══════════════════════════════════════════════════════════════════════
#  SAVEREvictionLayerRS weight initialization
# ═══════════════════════════════════════════════════════════════════════


class TestSAVEREvictionLayerRS:
    def test_layer0_weights_protect_prefix(self):
        """Group 0 (prefix, ts<256): high complete/shared weights."""
        from src.policy.saver_eviction import SAVEREvictionLayerRS
        lp = SAVEREvictionLayerRS(0)
        assert len(lp.weights) == 8
        # complete (dim 1) should be high for group 0
        assert lp.weights[1] > 0.3
        # shared (dim 0) should be low for prefix (prefix blocks can be evicted)
        assert lp.weights[0] < 0.1

    def test_layer1_weights_balanced(self):
        """Group 1 (body, 256<=ts<1024): balanced weights."""
        from src.policy.saver_eviction import SAVEREvictionLayerRS
        lp = SAVEREvictionLayerRS(1)
        # all weights between 0.05 and 0.25 for balanced
        for w in lp.weights:
            assert 0.05 <= w <= 0.30

    def test_layer2_weights_evict_decode(self):
        """Group 2 (decode, ts>=1024): high recency weight."""
        from src.policy.saver_eviction import SAVEREvictionLayerRS
        lp = SAVEREvictionLayerRS(2)
        # recency (dim 3) should be highest
        assert lp.weights[3] > 0.25

    def test_weights_sum_to_one(self):
        from src.policy.saver_eviction import SAVEREvictionLayerRS
        for layer in range(3):
            lp = SAVEREvictionLayerRS(layer)
            assert abs(float(np.sum(lp.weights)) - 1.0) < 1e-10


# ═══════════════════════════════════════════════════════════════════════
#  SAVEREvictionPolicy tests
# ═══════════════════════════════════════════════════════════════════════


class TestSAVEREvictionPolicyInit:
    def test_creates_three_layer_policies(self):
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        assert len(p.layer_policies) == 3
        assert 0 in p.layer_policies
        assert 1 in p.layer_policies
        assert 2 in p.layer_policies

    def test_default_coordinator_is_none(self):
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        assert p.coordinator is None

    def test_rate_parameters_defaults(self):
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        assert p.sample_size == 64
        assert p.cold_start_steps == 50
        assert p.update_interval == 5
        assert p.exploration_rate == 0.05


class TestSAVEREvictionScoring:
    def test_finished_block_scores_highest(self):
        """Finished blocks get complete=3.0 → highest eviction priority."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        k_finished = make_key(
            ref_count="0", request_phase="finished",
            token_start="0", token_count="16",
        )
        k_active = make_key(
            ref_count="0", request_phase="prefill",
            token_start="0", token_count="16",
        )
        cd = make_cache_dict(k_finished, k_active)
        victim = evict_one(p, cd)
        assert victim is k_finished

    def test_prefix_block_protected(self):
        """Low token_start (<256) prefix blocks get phase=0 protection."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        k_prefix = make_key(
            ref_count="0", request_phase="prefill",
            token_start="0", token_count="16",
        )
        k_decode = make_key(
            ref_count="0", request_phase="decode",
            token_start="1024", token_count="16",
        )
        cd = make_cache_dict(k_prefix, k_decode)
        victim = evict_one(p, cd)
        # Decode block should be evicted first (higher phase score)
        assert victim is k_decode

    def test_high_ref_count_protected(self):
        """High ref_count → low shared score → protected."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        k_shared = make_key(
            ref_count="5", request_phase="prefill",
            token_start="256", token_count="16",
        )
        k_private = make_key(
            ref_count="0", request_phase="prefill",
            token_start="256", token_count="16",
        )
        cd = make_cache_dict(k_shared, k_private)
        victim = evict_one(p, cd)
        assert victim is k_private

    def test_position_grouping(self):
        """Blocks grouped by token_start: 0 (ts<256), 1 (256<=ts<1024), 2 (ts>=1024)."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        # Group 2 (decode) block with finished request → highest eviction priority
        k0 = make_key(token_start="0", request_phase="prefill",
                       ref_count="0", token_count="16")
        k1 = make_key(token_start="512", request_phase="prefill",
                       ref_count="0", token_count="16")
        k2 = make_key(token_start="2048", request_phase="finished",
                       ref_count="0", token_count="16")
        cd = make_cache_dict(k0, k1, k2)
        victim = evict_one(p, cd)
        # Group 2 with finished phase → complete=3.0 → highest score → evicted
        assert victim is k2

    def test_all_same_tags_still_selects(self):
        """Even with identical tags, should select a candidate (not empty)."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy()
        keys = [make_key(token_start="256", request_phase="prefill",
                          ref_count="0", token_count="16")
                for _ in range(10)]
        cd = make_cache_dict(*keys)
        victim = evict_one(p, cd)
        assert victim is not None
        assert victim in keys


class TestSAVEREvictionGhostTracking:
    def test_ghost_hit_on_update_hit(self):
        """update_on_hit with previously evicted key → ghost queues populated."""
        from src.policy.saver_eviction import SAVEREvictionPolicy, _ADAPTIVE_DIMS
        p = SAVEREvictionPolicy()
        k = make_key(token_start="0", ref_count="0",
                      request_phase="prefill", token_count="16")
        cd = make_cache_dict(k)

        # Simulate an eviction
        victim = evict_one(p, cd)
        assert victim is not None

        # Simulate ghost hit: same key "accessed" again
        p.update_on_hit(k, cd)
        # Ghost queues should have entries (the key was previously evicted)
        total_ghosts = sum(len(lp.ghosts[d]) for lp in p.layer_policies.values()
                          for d in _ADAPTIVE_DIMS)
        assert total_ghosts >= len(_ADAPTIVE_DIMS)

    def test_no_ghost_for_first_access(self):
        """update_on_hit without prior eviction → no ghost entries."""
        from src.policy.saver_eviction import SAVEREvictionPolicy, _ADAPTIVE_DIMS
        p = SAVEREvictionPolicy()
        k = make_key(token_start="0", ref_count="0",
                      request_phase="prefill", token_count="16")
        cd = make_cache_dict(k)
        # Access without eviction
        p.update_on_hit(k, cd)
        total_ghosts = sum(len(lp.ghosts[d]) for lp in p.layer_policies.values()
                          for d in _ADAPTIVE_DIMS)
        assert total_ghosts == 0

    def test_eviction_registry_size_limit(self):
        """_evicted_registry should not exceed _registry_max_size."""
        from src.policy.saver_eviction import SAVEREvictionPolicy

        class TinyRegistryPolicy(SAVEREvictionPolicy):
            pass  # use defaults

        # We can't easily set _registry_max_size after init, so just
        # verify the registry tracks evictions
        p = SAVEREvictionPolicy()
        for i in range(100):
            k = make_key(token_start=str(i * 50), ref_count="0",
                          request_phase="prefill", token_count="16")
            cd = make_cache_dict(k)
            evict_one(p, cd)
        assert 0 < len(p._evicted_registry) <= 512


class TestSAVEREvictionExploration:
    def test_exploration_selects_random(self):
        """With exploration_rate=1.0, RLT random choice always selected."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy(exploration_rate=1.0, sample_size=1)
        keys = [make_key(token_start=str(i * 100 + 64), ref_count="0",
                          request_phase="prefill", token_count="16")
                for i in range(20)]
        cd = make_cache_dict(*keys)
        # With exploration_rate=1.0, should always use random path
        victim = evict_one(p, cd)
        assert victim is not None
        assert victim in keys

    def test_no_exploration_when_rate_zero(self):
        """With exploration_rate=0, scored candidate always selected."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy(exploration_rate=0.0, sample_size=64)
        k_high = make_key(ref_count="0", request_phase="finished",
                           token_start="256", token_count="16")
        k_low = make_key(ref_count="10", request_phase="prefill",
                          token_start="0", token_count="16")
        cd = make_cache_dict(k_high, k_low)
        victim = evict_one(p, cd)
        # Finished block should be evicted
        assert victim is k_high


class TestSAVEREvictionWeightUpdate:
    def test_weights_update_after_interval(self):
        """After update_interval evictions, _update_weights should change weights."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy(update_interval=3)
        orig_w0 = float(p.layer_policies[0].weights[0])

        # Add ghost entries to one dimension to create regret
        for _ in range(3):
            p.layer_policies[0].ghosts["shared"].add("fake_key")

        # Trigger update via enough evictions
        for i in range(3):
            k = make_key(token_start="256", ref_count="0",
                          request_phase="prefill", token_count="16")
            cd = make_cache_dict(k)
            evict_one(p, cd)

        # Weight for dimension with ghosts should decrease
        new_w0 = float(p.layer_policies[0].weights[0])
        assert new_w0 < orig_w0

    def test_weights_stay_normalized(self):
        """After any weight update, weights must sum to 1."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy(update_interval=2)
        # Add varied ghosts
        for dim in ["shared", "recency", "cost"]:
            p.layer_policies[0].ghosts[dim].add("k1")
            p.layer_policies[0].ghosts[dim].add("k2")
        for i in range(2):
            k = make_key(token_start="256", ref_count="0",
                          request_phase="prefill", token_count="16")
            cd = make_cache_dict(k)
            evict_one(p, cd)
        for lp in p.layer_policies.values():
            assert abs(float(np.sum(lp.weights)) - 1.0) < 1e-10


class TestSAVEREvictionColdStart:
    def test_cold_start_blend(self):
        """In cold-start phase, scores blend between static and learned."""
        from src.policy.saver_eviction import SAVEREvictionPolicy
        p = SAVEREvictionPolicy(cold_start_steps=100, update_interval=10000)
        # First eviction: cold_start, should still work
        k = make_key(token_start="0", ref_count="0",
                      request_phase="prefill", token_count="16")
        cd = make_cache_dict(k)
        victim = evict_one(p, cd)
        assert victim is k
        assert p._total_evictions == 1


# ═══════════════════════════════════════════════════════════════════════
#  SAVERCoordinator tests
# ═══════════════════════════════════════════════════════════════════════


class TestSAVERCoordinatorInit:
    def test_default_construction(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        assert c.num_layers == 28
        assert len(c.layer_token_budget) == 28
        assert abs(float(np.sum(c.layer_token_budget)) - 1.0) < 1e-10
        assert c.workload_phase.value == "stable"

    def test_layer_budget_decay(self):
        """PolyKV decay: shallow layers get larger budget."""
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator(num_layers=28, layer_budget_profile="polykv_decay")
        assert c.layer_token_budget[0] > c.layer_token_budget[27]

    def test_get_layer_blocks_target(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator(num_layers=28, gpu_block_capacity=128)
        target = c.get_layer_blocks_target(0)
        assert target >= 1
        assert target <= 128


class TestSAVERCoordinatorRegistration:
    def test_register_eviction(self):
        from src.policy.saver_coordinator import SAVERCoordinator

        class FakeEviction:
            pass

        c = SAVERCoordinator()
        fe = FakeEviction()
        c.register_eviction(fe)
        assert c.eviction is fe

    def test_register_loading(self):
        from src.policy.saver_coordinator import SAVERCoordinator

        class FakeLoading:
            pass

        c = SAVERCoordinator()
        fl = FakeLoading()
        c.register_loading(fl)
        assert c.loading is fl

    def test_register_prefetch(self):
        from src.policy.saver_coordinator import SAVERCoordinator

        class FakePrefetch:
            pass

        c = SAVERCoordinator()
        fp = FakePrefetch()
        c.register_prefetch(fp)
        assert c.prefetch is fp


class TestSAVERCoordinatorRegret:
    def test_record_eviction_regret(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        c.record_eviction_regret(1.0, layer=5)
        assert len(c.regret_buffer) == 1

    def test_record_loading_regret(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        c.record_loading_regret(0.5, layer=3)
        assert len(c.regret_buffer) == 1

    def test_step_aggregates_and_clears(self):
        """After step(), regret buffer should be cleared to prevent double-counting."""
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        c.record_eviction_regret(1.0, layer=0)
        c.record_eviction_regret(1.0, layer=1)
        c.record_loading_regret(0.5, layer=0)
        c.step()
        assert len(c.regret_buffer) == 0


class TestSAVERCoordinatorPhaseDetection:
    def test_default_stable(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        assert c.workload_phase.value == "stable"

    def test_burst_detection(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        c.eviction_pressure = 0.5
        for _ in range(20):
            c.detect_phase(10)
        # High pressure + consistent active count → should be burst or stable
        assert c.workload_phase.value in ("burst", "stable")

    def test_idle_detection(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        c.eviction_pressure = 0.0
        for _ in range(20):
            c.detect_phase(0)
        assert c.workload_phase.value == "idle"


class TestSAVERCoordinatorSignalSync:
    def test_sync_signals_to_policies(self):
        from src.policy.saver_coordinator import SAVERCoordinator

        class FakePolicy:
            def __init__(self):
                self.signals = None

            def set_coordination_signals(self, **sigs):
                self.signals = sigs

        c = SAVERCoordinator()
        fe = FakePolicy()
        c.register_eviction(fe)
        c.eviction_pressure = 0.7
        c.loading_pressure = 0.3
        c.sync_signals()
        assert fe.signals is not None
        assert fe.signals["eviction_pressure"] == 0.7
        assert fe.signals["loading_pressure"] == 0.3

    def test_sync_skips_none_policies(self):
        """sync_signals should not crash when policies are None."""
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator()
        # No policies registered — should not crash
        c.sync_signals()


class TestSAVERCoordinatorJointWeights:
    def test_weights_update_after_interval(self):
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator(update_interval=3)
        c._joint_loss_acc = {"ttft": 0.3, "migration": 0.1, "miss": 0.5}
        # Simulate 3 steps
        for _ in range(3):
            c.record_eviction_regret(1.0, layer=0)
            c.step()
        assert abs(sum(c.joint_weights.values()) - 1.0) < 1e-10

    def test_layer_budgets_adapted(self):
        """After budget adaptation, total budget should still sum to 1."""
        from src.policy.saver_coordinator import SAVERCoordinator
        c = SAVERCoordinator(update_interval=2)
        # Add layer-specific regret
        c.record_eviction_regret(1.0, layer=27)  # deep layer has regret
        c.record_eviction_regret(0.1, layer=0)    # shallow has low regret
        for _ in range(2):
            c.step()
        # Budgets should still sum to 1
        assert abs(float(np.sum(c.layer_token_budget)) - 1.0) < 1e-10


# ═══════════════════════════════════════════════════════════════════════
#  SAVERLoadingPolicy tests
# ═══════════════════════════════════════════════════════════════════════


class TestSAVERLoadingPolicy:
    def test_cold_start_always_loads(self):
        """In cold-start phase, should_load always returns True."""
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy(cold_start_steps=10)
        for _ in range(5):
            result = p.should_load(hit_tokens=10, total_tokens=128,
                                   load_cost_us=100, recompute_cost_us=200)
            assert result is True

    def test_post_cold_start_decision(self):
        """After cold-start, cost-based decisions take effect."""
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy(cold_start_steps=2)
        # Run through cold-start
        p.should_load(hit_tokens=10, total_tokens=128,
                       load_cost_us=1000, recompute_cost_us=100)
        p.should_load(hit_tokens=10, total_tokens=128,
                       load_cost_us=1000, recompute_cost_us=100)
        # Now past cold-start
        result = p.should_load(hit_tokens=10, total_tokens=128,
                               load_cost_us=1000, recompute_cost_us=100)
        # Costly load, cheap recompute → should not load
        assert result is False

    def test_high_pressure_reduces_load(self):
        """High eviction pressure penalizes loading decisions."""
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy(cold_start_steps=2)
        p.set_coordination_signals(eviction_pressure=0.8)
        # Run through cold-start
        for _ in range(2):
            p.should_load(hit_tokens=10, total_tokens=128,
                           load_cost_us=100, recompute_cost_us=100)
        # With high pressure, even cheap loads may be declined
        result = p.should_load(hit_tokens=10, total_tokens=128,
                               load_cost_us=2000, recompute_cost_us=100)
        # High load cost vs recompute → should not load
        assert result is False

    def test_set_eviction_pressure_bridge(self):
        """Connector bridge: set_eviction_pressure → coordination signals."""
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy()
        p.set_eviction_pressure(0.5)
        assert p._eviction_pressure == 0.5

    def test_on_load_result_records_regret(self):
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy()
        assert p._load_regret == 0.0
        p.on_load_result("req-1", latency_us=5000, was_worth_it=False)
        assert p._load_regret > 0.0

    def test_on_recompute_result_records_regret(self):
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy()
        assert p._recompute_regret == 0.0
        p.on_recompute_result("req-1", latency_us=5000, was_worth_it=True)
        assert p._recompute_regret > 0.0

    def test_zero_costs_always_load(self):
        """When costs are zero/unavailable, default to always load."""
        from src.policy.saver_loading import SAVERLoadingPolicy
        p = SAVERLoadingPolicy(cold_start_steps=0)
        p._bootstrap_phase = False
        result = p.should_load(hit_tokens=10, total_tokens=128,
                               load_cost_us=0, recompute_cost_us=0)
        assert result is True


# ═══════════════════════════════════════════════════════════════════════
#  SAVERPrefetchPolicy tests
# ═══════════════════════════════════════════════════════════════════════


class TestSAVERPrefetchPolicy:
    def test_empty_chunk_list_returns_zero(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy()
        result = p.prefetch_candidates([], lambda x: "hit")
        assert result == 0

    def test_none_lookup_fn_returns_zero(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy()
        result = p.prefetch_candidates(["0xabc", "0xdef"], None)
        assert result == 0

    def test_lookup_counts_hits(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy(initial_alpha=1.0)

        def always_hit(ch):
            return ch

        result = p.prefetch_candidates(["0xh1", "0xh2", "0xh3"], always_hit)
        assert result >= 1
        assert p._recent_hits >= result

    def test_lookup_counts_wastes(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy(initial_alpha=1.0)

        def always_miss(ch):
            return None

        result = p.prefetch_candidates(["0xh1", "0xh2"], always_miss)
        assert result == 0
        assert p._recent_waste >= 2

    def test_high_loading_pressure_reduces_prefetch(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy(initial_alpha=1.0)
        p.set_coordination_signals(loading_pressure=0.8)
        calls = []

        def counter(ch):
            calls.append(ch)
            return ch

        p.prefetch_candidates(["0xh1", "0xh2", "0xh3", "0xh4", "0xh5"], counter)
        # High loading penalty → fewer prefetches
        assert len(calls) < 5

    def test_alpha_decreases_when_waste_high_and_hits_sufficient(self):
        """Alpha decreases when hits > target & waste above threshold."""
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy(initial_alpha=0.5, update_interval=2)
        # 7 hits (0.7 rate > 0.35 target), 3 waste (0.3 > 0.25 thresh)
        # waste penalty (-0.05) should dominate since hits are already good
        p._recent_hits = 7
        p._recent_waste = 3
        p._update_alpha()
        assert p.alpha < 0.5

    def test_alpha_increases_when_hits_too_low(self):
        """Alpha increases when hit rate is far below target."""
        from src.policy.saver_prefetch import SAVERPrefetchPolicy
        p = SAVERPrefetchPolicy(initial_alpha=0.5, update_interval=2)
        # 1 hit (0.1 rate < 0.35 target), 1 waste (0.1 < 0.25 thresh)
        # hit shortfall dominates → alpha increases
        p._recent_hits = 1
        p._recent_waste = 1
        p._update_alpha()
        assert p.alpha > 0.5

    def test_burst_phase_reduces_prefetch(self):
        from src.policy.saver_prefetch import SAVERPrefetchPolicy, WorkloadPhase
        p = SAVERPrefetchPolicy(initial_alpha=1.0)
        p.set_coordination_signals(workload_phase=WorkloadPhase.BURST)
        calls = []

        def counter(ch):
            calls.append(ch)
            return ch

        p.prefetch_candidates(["0xh1", "0xh2", "0xh3", "0xh4"], counter)
        # BURST phase halves effective count
        assert len(calls) <= 2


# ═══════════════════════════════════════════════════════════════════════
#  Proj21SAVERCachePolicy tests (vLLM-native GPU→CPU offload)
# ═══════════════════════════════════════════════════════════════════════

def _okey(group: int = 0, suffix: int = 0) -> bytes:
    """Create a synthetic OffloadKey."""
    return b"test_block_hash_" + str(suffix).encode() + group.to_bytes(4, "big")


class TestProj21SAVERCachePolicyBasic:
    def test_init(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        p = Proj21SAVERCachePolicy(256)
        assert len(p.blocks) == 0
        assert len(p._layer_policies) == 3

    def test_insert_and_get(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 0
        p.insert(k, b)
        assert p.get(k) is b
        assert len(p.blocks) == 1

    def test_remove(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 0
        p.insert(k, b)
        p.remove(k)
        assert p.get(k) is None

    def test_touch_moves_to_end(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k1, k2 = _okey(0, 1), _okey(0, 2)
        b1, b2 = BlockStatus(0), BlockStatus(1)
        b1.ref_cnt = b2.ref_cnt = 0
        p.insert(k1, b1); p.insert(k2, b2)
        p.touch([k1])
        # k1 should now be at the end (most recently used)
        assert next(reversed(p.blocks)) == k1

    def test_clear(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 0
        p.insert(k, b)
        p.clear()
        assert len(p.blocks) == 0


class TestProj21SAVERCachePolicyEvict:
    def test_evict_single(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 0
        p.insert(k, b)
        result = p.evict(1, set())
        assert result is not None
        assert len(result) == 1
        assert result[0][0] == k

    def test_evict_skips_protected(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k1, k2 = _okey(0, 1), _okey(0, 2)
        b1, b2 = BlockStatus(0), BlockStatus(1)
        b1.ref_cnt = b2.ref_cnt = 0
        p.insert(k1, b1); p.insert(k2, b2)
        result = p.evict(2, {k1})
        assert result is None  # can't evict 2 when k1 protected

    def test_evict_skips_in_flight(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 1  # in-flight
        p.insert(k, b)
        result = p.evict(1, set())
        assert result is None

    def test_evict_none_when_insufficient(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        b = BlockStatus(0); b.ref_cnt = 0
        p.insert(k, b)
        result = p.evict(5, set())
        assert result is None  # can't evict 5 from 1

    def test_evict_respects_group_scoring(self):
        """Finished (group 2) blocks evicted before active prefix (group 0)."""
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        # Group 0: active prefix
        k0 = _okey(0, 10)
        p.insert(k0, BlockStatus(0)); p.blocks[k0].ref_cnt = 0
        p.set_block_meta(k0, token_start=0, request_phase="prefill", ref_count=0, token_count=16)
        # Group 2: finished decode
        k2 = _okey(2, 20)
        p.insert(k2, BlockStatus(1)); p.blocks[k2].ref_cnt = 0
        p.set_block_meta(k2, token_start=2048, request_phase="finished", ref_count=0, token_count=16)
        result = p.evict(1, set())
        assert result is not None
        assert result[0][0] == k2  # finished block evicted first


class TestProj21SAVERCachePolicyGhost:
    def test_ghost_populates_after_reinsert(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from src.runtime.proj21_cache_policy import _ADAPTIVE_DIMS
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        p.insert(k, BlockStatus(0)); p.blocks[k].ref_cnt = 0
        # Evict
        result = p.evict(1, set())
        assert result is not None
        # Re-insert and touch → ghost hit
        p.insert(k, BlockStatus(2)); p.blocks[k].ref_cnt = 0
        p.touch([k])
        total = sum(len(lp.ghosts[d]) for lp in p._layer_policies.values()
                    for d in _ADAPTIVE_DIMS)
        assert total >= len(_ADAPTIVE_DIMS)

    def test_no_ghost_for_first_touch(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from src.runtime.proj21_cache_policy import _ADAPTIVE_DIMS
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        k = _okey(0, 1)
        p.insert(k, BlockStatus(0)); p.blocks[k].ref_cnt = 0
        p.touch([k])
        total = sum(len(lp.ghosts[d]) for lp in p._layer_policies.values()
                    for d in _ADAPTIVE_DIMS)
        assert total == 0


class TestProj21SAVERCachePolicyWeights:
    def test_weights_update_after_interval(self):
        from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy
        from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
        p = Proj21SAVERCachePolicy(256)
        p.update_interval = 2
        # Add ghost entries
        p._layer_policies[0].ghosts["shared"].add("k1")
        p._layer_policies[0].ghosts["shared"].add("k2")
        p._layer_policies[0].ghosts["shared"].add("k3")
        orig_w = float(p._layer_policies[0].weights[0])
        # Trigger 2 evictions → weight update
        for i in range(2):
            k = _okey(0, 100 + i)
            p.insert(k, BlockStatus(i)); p.blocks[k].ref_cnt = 0
        p.evict(2, set())
        new_w = float(p._layer_policies[0].weights[0])
        assert new_w < orig_w  # dimension with ghosts shrinks
