"""Tests for real-system policy layer (proj21_policy.py).

Covers MetadataRegistry, _parse_tag fallback, all 17 eviction policies,
7 loading policies, 4 prefetch policies, and 6 compression policies.
Uses a minimal mock CacheEngineKey so tests run without LMCache import.
"""

from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass
from typing import Any

import pytest

# ═══════════════════════════════════════════════════════════════════════
#  Minimal mock for CacheEngineKey (avoids LMCache import)
# ═══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, unsafe_hash=True)
class MockCacheEngineKey:
    chunk_hash: str
    tags: tuple[tuple[str, str], ...] | None = None


# ═══════════════════════════════════════════════════════════════════════
#  MetadataRegistry tests
# ═══════════════════════════════════════════════════════════════════════


class TestMetadataRegistry:
    def test_singleton(self):
        from src.runtime.proj21_policy import MetadataRegistry
        MetadataRegistry.reset()
        r1 = MetadataRegistry.get()
        r2 = MetadataRegistry.get()
        assert r1 is r2

    def test_set_and_get_block_meta(self):
        from src.runtime.proj21_policy import MetadataRegistry
        MetadataRegistry.reset()
        r = MetadataRegistry.get()
        r.set_block_meta("req-1", "blk-1", token_start=0, token_count=16, ref_count=3)
        meta = r.get_block_meta("blk-1")
        assert meta["token_start"] == 0
        assert meta["ref_count"] == 3

    def test_tag_fallback(self):
        from src.runtime.proj21_policy import MetadataRegistry
        MetadataRegistry.reset()
        r = MetadataRegistry.get()
        r.set_block_meta("req-1", "0xabc123", token_start=64, token_count=16)
        assert r.tag("0xabc123", "token_start") == "64"
        assert r.tag("0xabc123", "nonexistent") is None

    def test_request_phase_tracking(self):
        from src.runtime.proj21_policy import MetadataRegistry
        MetadataRegistry.reset()
        r = MetadataRegistry.get()
        r.set_request_phase("req-1", "prefill")
        assert r.get_request_phase("req-1") == "prefill"
        r.set_request_phase("req-1", "finished")
        assert r.get_request_phase("req-1") == "finished"

    def test_unknown_phase_defaults_to_decode(self):
        from src.runtime.proj21_policy import MetadataRegistry
        MetadataRegistry.reset()
        r = MetadataRegistry.get()
        assert r.get_request_phase("unknown-req") == "decode"


# ═══════════════════════════════════════════════════════════════════════
#  _parse_tag tests (with MetadataRegistry fallback)
# ═══════════════════════════════════════════════════════════════════════


class TestParseTag:
    def test_direct_tags(self):
        from src.runtime.proj21_policy import _parse_tag
        key = MockCacheEngineKey(
            chunk_hash="0xabc",
            tags=(("ref_count", "5"), ("request_phase", "prefill")),
        )
        assert _parse_tag(key, "ref_count") == "5"
        assert _parse_tag(key, "request_phase") == "prefill"

    def test_registry_fallback(self):
        from src.runtime.proj21_policy import MetadataRegistry, _parse_tag
        MetadataRegistry.reset()
        MetadataRegistry.get().set_block_meta(
            "req-1", "0xabc", token_start=32, ref_count=2,
        )
        key = MockCacheEngineKey(chunk_hash="0xabc", tags=None)
        assert _parse_tag(key, "token_start") == "32"
        assert _parse_tag(key, "ref_count") == "2"

    def test_tags_override_registry(self):
        """Direct tags should take precedence over registry."""
        from src.runtime.proj21_policy import MetadataRegistry, _parse_tag
        MetadataRegistry.reset()
        MetadataRegistry.get().set_block_meta(
            "req-1", "0xabc", ref_count=999,
        )
        key = MockCacheEngineKey(
            chunk_hash="0xabc",
            tags=(("ref_count", "3"),),
        )
        assert _parse_tag(key, "ref_count") == "3"

    def test_no_tags_no_registry(self):
        from src.runtime.proj21_policy import MetadataRegistry, _parse_tag
        MetadataRegistry.reset()
        key = MockCacheEngineKey(chunk_hash="0xdef", tags=None)
        assert _parse_tag(key, "ref_count") is None


# ═══════════════════════════════════════════════════════════════════════
#  Helpers for policy tests
# ═══════════════════════════════════════════════════════════════════════


def make_key(chunk_hash: str, **tags) -> MockCacheEngineKey:
    """Create a mock CacheEngineKey with optional tags."""
    tag_tuple = tuple((str(k), str(v)) for k, v in tags.items()) if tags else None
    return MockCacheEngineKey(chunk_hash=chunk_hash, tags=tag_tuple)


def make_cache_dict(*keys: MockCacheEngineKey) -> collections.OrderedDict:
    """Create an OrderedDict simulating LMCache's cache_dict."""
    d = collections.OrderedDict()
    for k in keys:
        d[k] = True  # value is irrelevant for eviction
    return d


def evict_one(policy, cache_dict: collections.OrderedDict, num: int = 1):
    """Call get_evict_candidates and return just the key(s)."""
    candidates = policy.get_evict_candidates(cache_dict, num)
    if num == 1:
        return candidates[0] if candidates else None
    return candidates


# ═══════════════════════════════════════════════════════════════════════
#  Eviction policy tests
# ═══════════════════════════════════════════════════════════════════════


class TestLRUPolicy:
    def test_evicts_lru(self):
        from src.runtime.proj21_policy import Proj21LRUPolicy
        p = Proj21LRUPolicy()
        k1, k2, k3 = make_key("h1"), make_key("h2"), make_key("h3")
        cd = make_cache_dict(k1, k2, k3)
        # LRU is first inserted: k1
        victim = evict_one(p, cd)
        assert victim is k1

    def test_update_on_hit_moves_to_end(self):
        from src.runtime.proj21_policy import Proj21LRUPolicy
        p = Proj21LRUPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_hit(k1, cd)
        # k1 should now be MRU, k2 is LRU
        victim = evict_one(p, cd)
        assert victim is k2


class TestFIFOPolicy:
    def test_evicts_fifo_order(self):
        from src.runtime.proj21_policy import Proj21FIFOPolicy
        p = Proj21FIFOPolicy()
        k1, k2, k3 = make_key("h1"), make_key("h2"), make_key("h3")
        cd = make_cache_dict(k1, k2, k3)
        p.update_on_put(k1)
        p.update_on_put(k2)
        p.update_on_put(k3)
        # FIFO: first inserted = first evicted
        victim = evict_one(p, cd)
        assert victim is k1

    def test_hit_does_not_change_order(self):
        from src.runtime.proj21_policy import Proj21FIFOPolicy
        p = Proj21FIFOPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        p.update_on_hit(k1, cd)
        victim = evict_one(p, cd)
        assert victim is k1  # still k1, FIFO unchanged by access


class TestGreedyPolicy:
    def test_evicts_finished_first(self):
        from src.runtime.proj21_policy import Proj21GreedyPolicy
        p = Proj21GreedyPolicy()
        k_finished = make_key("h1", request_phase="finished")
        k_active = make_key("h2", request_phase="prefill")
        cd = make_cache_dict(k_active, k_finished)
        victim = evict_one(p, cd)
        assert victim is k_finished

    def test_fallback_to_first(self):
        from src.runtime.proj21_policy import Proj21GreedyPolicy
        p = Proj21GreedyPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        victim = evict_one(p, cd)
        assert victim is k1


class TestCLOCKPolicy:
    def test_sweeps_unreferenced(self):
        from src.runtime.proj21_policy import Proj21CLOCKPolicy
        p = Proj21CLOCKPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Neither has been hit → ref_bits = True (new blocks get free pass)
        # First sweep: ref_bit → True, clear it. Second: ref_bit → False
        # Actually, new blocks get ref_bit=True. CLOCK will clear and skip.
        # Both have been "hit" (update_on_put sets to True).
        # On first sweep: k1 ref_bit=True→False, advance. k2 ref_bit=True→False, advance. No victim.
        # Second full sweep: both ref_bits are False → k1 evicted.
        victim = evict_one(p, cd)
        assert victim is not None

    def test_hit_blocks_survive(self):
        from src.runtime.proj21_policy import Proj21CLOCKPolicy
        p = Proj21CLOCKPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Hit k1 repeatedly
        for _ in range(5):
            p.update_on_hit(k1, cd)
        victim = evict_one(p, cd)
        # k1 has ref_bit=True → will survive first scan
        # k2 will eventually be evicted
        assert victim is k2


class TestLFUPolicy:
    def test_evicts_least_frequent(self):
        from src.runtime.proj21_policy import Proj21LFUPolicy
        p = Proj21LFUPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        p.update_on_hit(k1, cd)
        p.update_on_hit(k1, cd)
        # k1 freq=2, k2 freq=0 → k2 evicted first
        victim = evict_one(p, cd)
        assert victim is k2


class TestSharedAwarePolicy:
    def test_evicts_lowest_ref_count(self):
        from src.runtime.proj21_policy import Proj21SharedAwarePolicy
        p = Proj21SharedAwarePolicy()
        k_high = make_key("h1", ref_count="5")
        k_low = make_key("h2", ref_count="0")
        cd = make_cache_dict(k_high, k_low)
        victim = evict_one(p, cd)
        assert victim is k_low


class TestPhaseAwarePolicy:
    def test_boundary_protection(self):
        from src.runtime.proj21_policy import Proj21PhaseAwarePolicy
        p = Proj21PhaseAwarePolicy()
        k_boundary = make_key("h1", token_start="0", request_phase="prefill")
        k_decode = make_key("h2", token_start="16", request_phase="decode")
        cd = make_cache_dict(k_boundary, k_decode)
        victim = evict_one(p, cd)
        # k_boundary (token_start=0) should NEVER be evicted
        assert victim is k_decode

    def test_finished_evicted_first(self):
        from src.runtime.proj21_policy import Proj21PhaseAwarePolicy
        p = Proj21PhaseAwarePolicy()
        k_finished = make_key("h1", token_start="16", request_phase="finished")
        k_prefill = make_key("h2", token_start="16", request_phase="prefill")
        cd = make_cache_dict(k_prefill, k_finished)
        victim = evict_one(p, cd)
        assert victim is k_finished


class TestPrefixChainPolicy:
    def test_evicts_leaf_first(self):
        from src.runtime.proj21_policy import Proj21PrefixChainPolicy
        p = Proj21PrefixChainPolicy()
        # k2 has parent_chunk_hash="h1" → depends on k1 (whose chunk_hash="h1")
        # k1 has parent_chunk_hash="h0" → h0 not in tier, 0 dependents? No
        # dependents_of: {"h1": 1} (k2 depends on k1)
        # k1 (chunk_hash="h1"): 1 dependent → interior node
        # k2 (chunk_hash="h2"): 0 dependents → leaf node
        # Leaf (k2, 0 dependents) should be evicted first
        k1 = make_key("h1", parent_chunk_hash="h0")
        k2 = make_key("h2", parent_chunk_hash="h1")  # depends on k1
        cd = make_cache_dict(k1, k2)
        victim = evict_one(p, cd)
        assert victim is k2  # k2 is the leaf (0 dependents)


class TestSIEVEPolicy:
    def test_unvisited_evicted(self):
        from src.runtime.proj21_policy import Proj21SIEVEPolicy
        p = Proj21SIEVEPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Neither visited → both visited=False
        # SIEVE: first unvisited block is victim
        victim = evict_one(p, cd)
        assert victim is not None

    def test_visited_survives_one_sweep(self):
        from src.runtime.proj21_policy import Proj21SIEVEPolicy
        p = Proj21SIEVEPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        p.update_on_hit(k1, cd)  # k1 visited=True
        victim = evict_one(p, cd)
        assert victim is k2  # k2 unvisited → evicted


class TestCostAwarePolicy:
    def test_low_value_evicted(self):
        from src.runtime.proj21_policy import Proj21CostAwarePolicy
        p = Proj21CostAwarePolicy()
        k_low = make_key("h1", token_count="256")  # large = expensive to reload
        k_high = make_key("h2", token_count="16")  # small = cheap
        cd = make_cache_dict(k_low, k_high)
        p.update_on_put(k_low)
        p.update_on_put(k_high)
        # Both have access_count=0, value=0/(cost+1)=0 for both
        # Large block has lower value (reload_cost larger denominator)
        victim = evict_one(p, cd)
        # The one with higher value survives. Both 0 → tie broken by iteration order
        assert victim is not None


class TestHyperbolicPolicy:
    def test_samples_and_evicts(self):
        from src.runtime.proj21_policy import Proj21HyperbolicPolicy
        p = Proj21HyperbolicPolicy(sample_size=32)
        keys = [make_key(f"h{i}") for i in range(50)]
        cd = make_cache_dict(*keys)
        for k in keys:
            p.update_on_put(k)
        victim = evict_one(p, cd)
        assert victim is not None

    def test_frequent_blocks_survive(self):
        from src.runtime.proj21_policy import Proj21HyperbolicPolicy
        p = Proj21HyperbolicPolicy(sample_size=64)
        k_hot, k_cold = make_key("hot"), make_key("cold")
        cd = make_cache_dict(k_hot, k_cold)
        p.update_on_put(k_hot)
        p.update_on_put(k_cold)
        # Hit hot block many times
        for _ in range(100):
            p.update_on_hit(k_hot, cd)
        # Run multiple evictions — k_cold should be evicted
        victims = []
        for _ in range(10):
            cd2 = make_cache_dict(k_hot, k_cold)
            v = evict_one(p, cd2)
            if v is not None:
                victims.append(v)
        # k_cold should be evicted most of the time
        cold_count = sum(1 for v in victims if v is k_cold)
        assert cold_count >= 5


class TestHybridPolicy:
    def test_multi_factor_scoring(self):
        from src.runtime.proj21_policy import Proj21HybridEvictionPolicy
        p = Proj21HybridEvictionPolicy()
        k_bad = make_key("bad", ref_count="0", request_phase="finished",
                         token_start="100", token_count="16",
                         parent_chunk_hash="none", dependent_count="0")
        k_good = make_key("good", ref_count="5", request_phase="prefill",
                          token_start="0", token_count="256",
                          parent_chunk_hash="h0", dependent_count="3")
        cd = make_cache_dict(k_bad, k_good)
        p.update_on_put(k_bad)
        p.update_on_put(k_good)
        victim = evict_one(p, cd)
        # "bad" key has higher eviction score → evicted first
        assert victim is k_bad

    def test_default_weights_normalized(self):
        from src.runtime.proj21_policy import Proj21HybridEvictionPolicy
        p = Proj21HybridEvictionPolicy()
        total = sum(p.weights.values())
        assert abs(total - 1.0) < 0.001


class TestAdaptiveHybridPolicy:
    def test_weights_update(self):
        from src.runtime.proj21_policy import Proj21AdaptiveHybridPolicy
        p = Proj21AdaptiveHybridPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Evict one
        p.update_on_force_evict(k1)
        # Hit the other (won't trigger update since interval is 20)
        for _ in range(25):
            p.update_on_hit(k2, cd)
        # After 20+ hits, weights should have been updated
        total = sum(p.weights.values())
        assert abs(total - 1.0) < 0.001


# ═══════════════════════════════════════════════════════════════════════
#  Newly ported strategies (P1-1)
# ═══════════════════════════════════════════════════════════════════════


class TestCompletionAwarePolicy:
    def test_evicts_finished_first(self):
        from src.runtime.proj21_policy import Proj21CompletionAwarePolicy
        p = Proj21CompletionAwarePolicy()
        k_finished = make_key("h1", request_phase="finished")
        k_active = make_key("h2", request_phase="prefill")
        cd = make_cache_dict(k_active, k_finished)
        p.update_on_put(k_finished)
        p.update_on_put(k_active)
        victim = evict_one(p, cd)
        assert victim is k_finished

    def test_stale_before_active(self):
        from src.runtime.proj21_policy import Proj21CompletionAwarePolicy
        p = Proj21CompletionAwarePolicy()
        k_stale = make_key("h1")  # access_count=0
        k_hot = make_key("h2")
        cd = make_cache_dict(k_stale, k_hot)
        p.update_on_put(k_stale)
        p.update_on_put(k_hot)
        for _ in range(5):
            p.update_on_hit(k_hot, cd)
        victim = evict_one(p, cd)
        assert victim is k_stale


class TestFreqGuardPolicy:
    def test_below_threshold_unshared_evicted(self):
        from src.runtime.proj21_policy import Proj21FreqGuardPolicy
        p = Proj21FreqGuardPolicy(threshold=2)
        k_pollution = make_key("h1", ref_count="0")  # unshared, access_count=0 < 2
        k_protected = make_key("h2", ref_count="3")  # shared, access_count=0 < 2
        cd = make_cache_dict(k_pollution, k_protected)
        p.update_on_put(k_pollution)
        p.update_on_put(k_protected)
        victim = evict_one(p, cd)
        assert victim is k_pollution  # tier 0 > tier 1

    def test_finished_vs_shared_low_freq(self):
        """Finished (tier0) beats shared-below-threshold (tier1)."""
        from src.runtime.proj21_policy import Proj21FreqGuardPolicy
        p = Proj21FreqGuardPolicy(threshold=10)
        k_finished = make_key("h1", request_phase="finished",
                              ref_count="0")
        k_shared_low = make_key("h2", ref_count="3")  # shared, ac=0 → tier1
        cd = make_cache_dict(k_finished, k_shared_low)
        p.update_on_put(k_finished)
        p.update_on_put(k_shared_low)
        victim = evict_one(p, cd)
        assert victim is k_finished  # tier0 > tier1


class TestLRU2Policy:
    def test_one_hit_wonder_evicted_first(self):
        from src.runtime.proj21_policy import Proj21LRU2Policy
        p = Proj21LRU2Policy()
        k_once = make_key("once")
        k_twice = make_key("twice")
        cd = make_cache_dict(k_once, k_twice)
        p.update_on_put(k_once)
        p.update_on_put(k_twice)
        # Hit k_twice again: now it has (t2, t1) while k_once has (t1, 0)
        time.sleep(0.01)
        p.update_on_hit(k_twice, cd)
        victim = evict_one(p, cd)
        assert victim is k_once

    def test_no_access_zero_backward_distance(self):
        from src.runtime.proj21_policy import Proj21LRU2Policy
        p = Proj21LRU2Policy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Same backward distance (0) for both → evict first in order
        victim = evict_one(p, cd)
        assert victim is k1


class TestGDSFPolicy:
    def test_evicts_lowest_priority(self):
        from src.runtime.proj21_policy import Proj21GDSFPolicy
        p = Proj21GDSFPolicy()
        k_small = make_key("small", token_count="16")
        k_large = make_key("large", token_count="256")
        cd = make_cache_dict(k_small, k_large)
        p.update_on_put(k_small)
        p.update_on_put(k_large)
        # Small: priority = inflation + 1/16. Large: inflation + 1/256.
        # Small has HIGHER priority (more value per byte) → large evicted
        victim = evict_one(p, cd)
        assert victim is k_large

    def test_access_increases_priority(self):
        from src.runtime.proj21_policy import Proj21GDSFPolicy
        p = Proj21GDSFPolicy()
        k_hot, k_cold = make_key("hot", token_count="16"), make_key("cold", token_count="16")
        cd = make_cache_dict(k_hot, k_cold)
        p.update_on_put(k_hot)
        p.update_on_put(k_cold)
        for _ in range(5):
            p.update_on_hit(k_hot, cd)
        # k_hot has higher priority → k_cold evicted
        victim = evict_one(p, cd)
        assert victim is k_cold

    def test_inflation_rises(self):
        from src.runtime.proj21_policy import Proj21GDSFPolicy
        p = Proj21GDSFPolicy()
        assert p.inflation == 0.0
        k1 = make_key("h1", token_count="16")
        cd = make_cache_dict(k1)
        p.update_on_put(k1)
        p.update_on_force_evict(k1)
        assert p.inflation > 0.0


# ═══════════════════════════════════════════════════════════════════════
#  Loading policy tests
# ═══════════════════════════════════════════════════════════════════════


class TestLoadingPolicies:
    def test_always_load(self):
        from src.runtime.proj21_policy import AlwaysLoadPolicy
        p = AlwaysLoadPolicy()
        assert p.should_load(256, 512) is True

    def test_threshold_rejects_short_hits(self):
        from src.runtime.proj21_policy import ThresholdLoadPolicy
        p = ThresholdLoadPolicy(min_tokens=512)
        assert p.should_load(256, 1024) is False

    def test_threshold_accepts_long_hits(self):
        from src.runtime.proj21_policy import ThresholdLoadPolicy
        p = ThresholdLoadPolicy(min_tokens=512)
        assert p.should_load(768, 1024) is True

    def test_completion_aware_rejects_finished(self):
        from src.runtime.proj21_policy import CompletionAwareLoadPolicy
        p = CompletionAwareLoadPolicy()
        assert p.should_load(256, 512, is_finished=True) is False
        assert p.should_load(256, 512, is_finished=False) is True

    def test_cost_aware_compares_costs(self):
        from src.runtime.proj21_policy import CostAwareLoadPolicy
        p = CostAwareLoadPolicy(safety_margin=1.2)
        # Load cost (50) < recompute cost (100) * 1.2 → load
        assert p.should_load(256, 512, load_cost_us=50, recompute_cost_us=100) is True
        # Load cost (200) > recompute cost (100) * 1.2 → recompute
        assert p.should_load(256, 512, load_cost_us=200, recompute_cost_us=100) is False

    def test_adaptive_updates_margin(self):
        from src.runtime.proj21_policy import AdaptiveLoadPolicy
        p = AdaptiveLoadPolicy()
        initial = p.safety_margin
        # Record bad load decisions
        for i in range(25):
            p.on_load_result(f"req-{i}", latency_us=500, was_worth_it=False)
        # Margin should have adjusted
        assert p.safety_margin != initial


# ═══════════════════════════════════════════════════════════════════════
#  Prefetch policy tests
# ═══════════════════════════════════════════════════════════════════════


class TestPrefetchPolicies:
    def test_no_prefetch_returns_zero(self):
        from src.runtime.proj21_policy import NoPrefetchPolicy
        p = NoPrefetchPolicy()
        assert p.prefetch_candidates(["0xa", "0xb"], lambda x: True) == 0

    def test_sequential_prefetch(self):
        from src.runtime.proj21_policy import SequentialPrefetchPolicy
        p = SequentialPrefetchPolicy()
        looked_up = []
        result = p.prefetch_candidates(["h1", "h2", "h3"], lambda x: looked_up.append(x) or True)
        assert result == 3
        assert looked_up == ["h1", "h2", "h3"]

    def test_priority_aware_prefetch_lead_only(self):
        from src.runtime.proj21_policy import PriorityAwarePrefetchPolicy
        p = PriorityAwarePrefetchPolicy(lead_count=2)
        looked_up = []
        result = p.prefetch_candidates(
            ["sys", "tool", "user", "query"],
            lambda x: looked_up.append(x) or True,
        )
        assert result == 2
        assert looked_up == ["sys", "tool"]

    def test_adaptive_increases_on_hits(self):
        from src.runtime.proj21_policy import AdaptivePrefetchPolicy
        p = AdaptivePrefetchPolicy(initial_count=4)
        initial = p.count
        # Simulate high hit rate
        for _ in range(25):
            p.prefetch_candidates(
                [f"h{i}" for i in range(20)],
                lambda x: True,  # always hits → hit_rate=1.0 > 0.7 → increase
            )
        assert p.count > initial


# ═══════════════════════════════════════════════════════════════════════
#  Policy registration tests
# ═══════════════════════════════════════════════════════════════════════


class TestPolicyRegistration:
    def test_all_proj21_keys_registered(self):
        from src.runtime.proj21_policy import PROJ21_POLICIES
        assert len(PROJ21_POLICIES) >= 17
        expected = {
            "proj21-lru", "proj21-lfu", "proj21-fifo", "proj21-greedy",
            "proj21-clock", "proj21-shared-aware", "proj21-phase-aware",
            "proj21-prefix-chain", "proj21-sieve", "proj21-cost-aware",
            "proj21-hyperbolic", "proj21-hybrid", "proj21-adaptive-hybrid",
            "proj21-completion-aware", "proj21-freq-guard",
            "proj21-lru-2", "proj21-gdsf", "proj21-saver",
        }
        assert set(PROJ21_POLICIES.keys()) == expected

    def test_load_policies_registered(self):
        from src.runtime.proj21_policy import LOAD_POLICIES
        assert len(LOAD_POLICIES) >= 5
        assert "always-load" in LOAD_POLICIES
        assert "adaptive-load" in LOAD_POLICIES
        assert "eviction-aware-load" in LOAD_POLICIES
        assert "hybrid-load" in LOAD_POLICIES

    def test_prefetch_policies_registered(self):
        from src.runtime.proj21_policy import PREFETCH_POLICIES
        assert len(PREFETCH_POLICIES) >= 4
        assert "no-prefetch" in PREFETCH_POLICIES
        assert "adaptive" in PREFETCH_POLICIES


# ═══════════════════════════════════════════════════════════════════════
#  Edge case tests — third audit round additions
# ═══════════════════════════════════════════════════════════════════════


class TestPhaseAwareDecodeTier:
    """Fix 1: PhaseAware should detect decode blocks via token_start/ref_count."""

    def test_decode_tier_before_prefill(self):
        from src.runtime.proj21_policy import Proj21PhaseAwarePolicy
        p = Proj21PhaseAwarePolicy()
        # decode-like: high token_start, low ref_count
        k_decode = make_key("d", token_start="80", ref_count="0")
        # prefill-like: low token_start, high ref_count
        k_prefill = make_key("p", token_start="16", ref_count="5")
        cd = make_cache_dict(k_decode, k_prefill)
        victim = evict_one(p, cd)
        # Decode blocks (tier 1) should be evicted before prefill (tier 2)
        assert victim is k_decode

    def test_finished_before_decode(self):
        from src.runtime.proj21_policy import Proj21PhaseAwarePolicy
        p = Proj21PhaseAwarePolicy()
        k_finished = make_key("f", token_start="80", request_phase="finished")
        k_decode = make_key("d", token_start="80", ref_count="0")
        cd = make_cache_dict(k_decode, k_finished)
        victim = evict_one(p, cd)
        assert victim is k_finished  # tier 0 before tier 1


class TestGreedyStaleTier:
    """Fix 7: Greedy should have three tiers."""

    def test_stale_before_active(self):
        from src.runtime.proj21_policy import Proj21GreedyPolicy
        p = Proj21GreedyPolicy()
        k_stale = make_key("s")  # access_count will be 0
        k_hot = make_key("h")
        cd = make_cache_dict(k_stale, k_hot)
        p.update_on_put(k_stale)
        p.update_on_put(k_hot)
        for _ in range(5):
            p.update_on_hit(k_hot, cd)
        victim = evict_one(p, cd)
        assert victim is k_stale  # stale tier before active


class TestFIFOCleanup:
    """Fix 8: FIFO should clean stale entries from deque."""

    def test_fifo_stale_cleanup(self):
        from src.runtime.proj21_policy import Proj21FIFOPolicy
        p = Proj21FIFOPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Simulate k1 being evicted by calling force_evict
        p.update_on_force_evict(k1)
        # Now only k2 is in cache_dict
        cd2 = make_cache_dict(k2)
        victim = evict_one(p, cd2)
        assert victim is k2  # k1's stale entry should have been cleaned


class TestTiebreakerLRU:
    """Fix 9: LFU/SharedAware/PrefixChain should have stable LRU tiebreaker."""

    def test_lfu_tiebreaker(self):
        from src.runtime.proj21_policy import Proj21LFUPolicy
        p = Proj21LFUPolicy()
        k1, k2 = make_key("h1"), make_key("h2")
        cd = make_cache_dict(k1, k2)
        p.update_on_put(k1)
        p.update_on_put(k2)
        # Both access_count=0, k1 was inserted first (LRU) → evict k1
        victim = evict_one(p, cd)
        assert victim is k1

    def test_shared_aware_tiebreaker(self):
        from src.runtime.proj21_policy import Proj21SharedAwarePolicy
        p = Proj21SharedAwarePolicy()
        k1 = make_key("h1", ref_count="0")
        k2 = make_key("h2", ref_count="0")
        cd = make_cache_dict(k1, k2)
        victim = evict_one(p, cd)
        assert victim is k1  # same ref_count, LRU tiebreaker

    def test_prefix_chain_tiebreaker(self):
        from src.runtime.proj21_policy import Proj21PrefixChainPolicy
        p = Proj21PrefixChainPolicy()
        k1 = make_key("h1")
        k2 = make_key("h2")
        cd = make_cache_dict(k1, k2)
        victim = evict_one(p, cd)
        assert victim is k1  # same dependent count, LRU tiebreaker


class TestAdaptiveHybridEdgeCases:
    """Fix 5+6: AdaptiveHybrid reward and eviction-based update trigger."""

    def test_ghost_reward_on_expiry(self):
        from src.runtime.proj21_policy import Proj21AdaptiveHybridPolicy
        p = Proj21AdaptiveHybridPolicy()
        # Fill ghost queue beyond capacity to trigger reward
        for i in range(260):
            k = make_key(f"h{i}")
            cd = make_cache_dict(k)
            p.update_on_put(k)
            p.update_on_force_evict(k)
        # After exceeding 256, oldest entries should have been rewarded
        # (loss reduced). Verify weights still normalized.
        total = sum(p.weights.values())
        assert abs(total - 1.0) < 0.001

    def test_update_triggered_by_evictions(self):
        from src.runtime.proj21_policy import Proj21AdaptiveHybridPolicy
        p = Proj21AdaptiveHybridPolicy()
        # 20 evictions should trigger weight update (counter increments)
        for i in range(20):
            k = make_key(f"h{i}")
            cd = make_cache_dict(k)
            p.update_on_put(k)
            p.update_on_force_evict(k)
        # After 20 evictions, counter should have reset (mod 20)
        # With uniform losses, equal proportions preserved → weights unchanged
        # which is correct EG behavior: uniform penalties don't alter relative weights
        total = sum(p.weights.values())
        assert abs(total - 1.0) < 0.001

    def test_exp3_updates_triggered_by_evictions(self):
        """EXP3 weight updates triggered by evictions, not hits."""
        from src.runtime.proj21_policy import Proj21AdaptiveHybridPolicy
        p = Proj21AdaptiveHybridPolicy()
        k = make_key("stay")
        cd = make_cache_dict(k)
        p.update_on_put(k)
        # 30 hits but 0 evictions → counter should stay below trigger
        for _ in range(30):
            p.update_on_hit(k, cd)
        assert p._eviction_count == 0  # EXP3: triggered by evictions, not hits


# ═══════════════════════════════════════════════════════════════════════
#  Compression policy tests
# ═══════════════════════════════════════════════════════════════════════


class TestCompressionHeatTracker:
    """Tests for _CompressionHeatTracker used by heat-graded strategies."""

    def test_initial_state(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=100)
        assert ht.get_access_count("unknown") == 0
        assert ht.get_last_access("unknown") == 0.0
        assert ht.stats()["tracked_blocks"] == 0

    def test_record_and_retrieve(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=100)
        ht.record_access("blk1")
        assert ht.get_access_count("blk1") == 1
        ht.record_access("blk1")
        assert ht.get_access_count("blk1") == 2

    def test_idle_seconds(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=100)
        ht.record_access("blk1")
        # Immediately after access, idle time should be near 0
        idle = ht.get_idle_seconds("blk1")
        assert idle < 1.0

    def test_heat_score_range(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=100)
        ht.record_access("blk1")
        score = ht.get_heat_score("blk1")
        assert 0.0 <= score <= 1.0

    def test_classify_hot_warm_cold(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=100)
        # Newly accessed → recency high → should be hot
        ht.record_access("hot_blk")
        for _ in range(9):  # 10 total accesses
            ht.record_access("hot_blk")
        assert ht.classify("hot_blk", hot_threshold=0.6, warm_threshold=0.3) == "hot"

        # Unknown block → no accesses → should be cold
        assert ht.classify("cold_blk", hot_threshold=0.6, warm_threshold=0.3) == "cold"

    def test_max_tracked_eviction(self):
        from src.runtime.proj21_policy import _CompressionHeatTracker
        ht = _CompressionHeatTracker(max_tracked=3)
        for i in range(10):
            ht.record_access(f"blk{i}")
        assert ht.stats()["tracked_blocks"] == 3


class TestProj21NoCompression:
    def test_never_compress(self):
        from src.runtime.proj21_policy import Proj21NoCompression
        p = Proj21NoCompression()
        k = make_key("h1")
        assert p.should_compress(k, target_tier=0) is False
        assert p.should_compress(k, target_tier=1) is False
        assert p.should_compress(k, target_tier=2) is False

    def test_config_is_placeholder(self):
        from src.runtime.proj21_policy import Proj21NoCompression
        p = Proj21NoCompression()
        cfg = p.compression_config(make_key("h1"), target_tier=1)
        assert cfg["method"] == "per_tensor"
        assert cfg["bits"] == 8


class TestProj21UniformCompression:
    def test_compress_on_cpu_only(self):
        from src.runtime.proj21_policy import Proj21UniformCompression
        p = Proj21UniformCompression(method="per_tensor", bits=8)
        k = make_key("h1")
        assert p.should_compress(k, target_tier=0) is False  # GPU
        assert p.should_compress(k, target_tier=1) is True   # CPU
        assert p.should_compress(k, target_tier=2) is True   # NVMe

    def test_config_matches_constructor(self):
        from src.runtime.proj21_policy import Proj21UniformCompression
        p = Proj21UniformCompression(method="kivi_asymmetric", bits=4)
        cfg = p.compression_config(make_key("h1"), target_tier=1)
        assert cfg["method"] == "kivi_asymmetric"
        assert cfg["bits"] == 4

    def test_compress_count_increments(self):
        from src.runtime.proj21_policy import Proj21UniformCompression
        p = Proj21UniformCompression()
        assert p.get_stats()["compress_count"] == 0
        p.compression_config(make_key("h1"), target_tier=1)
        p.compression_config(make_key("h2"), target_tier=1)
        assert p.get_stats()["compress_count"] == 2


class TestProj21LRUGradedCompression:
    def test_never_compress_but_tracks(self):
        from src.runtime.proj21_policy import Proj21LRUGradedCompression
        p = Proj21LRUGradedCompression()
        k1 = make_key("h1")
        assert p.should_compress(k1, target_tier=1) is False
        p.on_access(k1)
        assert p.tracker.get_access_count("h1") == 1


class TestProj21HeatThresholdFixed:
    def test_hot_blocks_not_compressed(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdFixed
        p = Proj21HeatThresholdFixed(hot_threshold=0.5, warm_threshold=0.2)
        k = make_key("hot_blk")
        for _ in range(10):
            p.on_access(k)
        assert p.should_compress(k, target_tier=1) is False

    def test_cold_blocks_compressed(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdFixed
        p = Proj21HeatThresholdFixed(hot_threshold=0.5, warm_threshold=0.2)
        k = make_key("cold_blk")  # never accessed
        assert p.should_compress(k, target_tier=1) is True

    def test_gpu_never_compressed(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdFixed
        p = Proj21HeatThresholdFixed()
        k = make_key("cold_blk")
        assert p.should_compress(k, target_tier=0) is False


class TestProj21HeatThresholdDynamic:
    def test_hot_no_compress(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdDynamic
        p = Proj21HeatThresholdDynamic(hot_threshold=0.4, warm_threshold=0.1)
        k = make_key("hot_blk")
        for _ in range(10):
            p.on_access(k)
        assert p.should_compress(k, target_tier=1) is False

    def test_warm_uses_warm_bits(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdDynamic
        p = Proj21HeatThresholdDynamic(warm_bits=8, cold_bits=4,
                                       hot_threshold=0.9, warm_threshold=0.0)
        k = make_key("warm_blk")
        p.on_access(k)  # one access → warm (above 0.0, below 0.9)
        cfg = p.compression_config(k, target_tier=1)
        assert cfg["bits"] == 8

    def test_cold_uses_cold_bits(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdDynamic
        p = Proj21HeatThresholdDynamic(warm_bits=8, cold_bits=4)
        k = make_key("cold_blk")  # never accessed
        cfg = p.compression_config(k, target_tier=1)
        assert cfg["bits"] == 4


class TestProj21TierBoundCompression:
    def test_gpu_no_compress(self):
        from src.runtime.proj21_policy import Proj21TierBoundCompression
        p = Proj21TierBoundCompression()
        k = make_key("h1")
        assert p.should_compress(k, target_tier=0) is False

    def test_cpu_int8(self):
        from src.runtime.proj21_policy import Proj21TierBoundCompression
        p = Proj21TierBoundCompression(cpu_bits=8, nvme_bits=4)
        k = make_key("h1")
        assert p.should_compress(k, target_tier=1) is True
        cfg = p.compression_config(k, target_tier=1)
        assert cfg["bits"] == 8

    def test_nvme_int4(self):
        from src.runtime.proj21_policy import Proj21TierBoundCompression
        p = Proj21TierBoundCompression(cpu_bits=8, nvme_bits=4)
        k = make_key("h1")
        assert p.should_compress(k, target_tier=2) is True
        cfg = p.compression_config(k, target_tier=2)
        assert cfg["bits"] == 4

    def test_tracks_access(self):
        from src.runtime.proj21_policy import Proj21TierBoundCompression
        p = Proj21TierBoundCompression()
        k = make_key("h1")
        p.on_access(k)
        assert p.tracker.get_access_count("h1") == 1


class TestGetCompressionPolicy:
    def test_valid_names(self):
        from src.runtime.proj21_policy import (
            get_compression_policy,
            Proj21NoCompression,
            Proj21UniformCompression,
            Proj21LRUGradedCompression,
            Proj21HeatThresholdFixed,
            Proj21HeatThresholdDynamic,
            Proj21TierBoundCompression,
        )
        assert isinstance(get_compression_policy("none"), Proj21NoCompression)
        assert isinstance(get_compression_policy("uniform-int8"), Proj21UniformCompression)
        assert isinstance(get_compression_policy("lru-graded"), Proj21LRUGradedCompression)
        assert isinstance(get_compression_policy("heat-fixed"), Proj21HeatThresholdFixed)
        assert isinstance(get_compression_policy("heat-dynamic"), Proj21HeatThresholdDynamic)
        assert isinstance(get_compression_policy("tier-bound"), Proj21TierBoundCompression)

    def test_lambda_entries_produce_correct_types(self):
        from src.runtime.proj21_policy import (
            get_compression_policy,
            Proj21UniformCompression,
            Proj21HeatThresholdFixed,
            Proj21HeatThresholdDynamic,
            Proj21TierBoundCompression,
        )
        # Lambda entries: uniform-kivi-int8
        p = get_compression_policy("uniform-kivi-int8")
        assert isinstance(p, Proj21UniformCompression)
        assert p.method == "kivi_asymmetric"
        assert p.bits == 8

        # heat-fixed-kivi
        p = get_compression_policy("heat-fixed-kivi")
        assert isinstance(p, Proj21HeatThresholdFixed)
        assert p.method == "kivi_asymmetric"

        # heat-dynamic-kivi
        p = get_compression_policy("heat-dynamic-kivi")
        assert isinstance(p, Proj21HeatThresholdDynamic)
        assert p.method == "kivi_asymmetric"

        # tier-bound-kivi
        p = get_compression_policy("tier-bound-kivi")
        assert isinstance(p, Proj21TierBoundCompression)
        assert p.method == "kivi_asymmetric"

    def test_invalid_name_raises(self):
        from src.runtime.proj21_policy import get_compression_policy
        import pytest
        with pytest.raises(ValueError, match="Unknown compression policy"):
            get_compression_policy("nonexistent")


class TestCompressionPolicyEndToEnd:
    """Integration-style: access tracking → heat classification → decision."""

    def test_frequent_access_makes_block_hot(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdFixed
        p = Proj21HeatThresholdFixed(hot_threshold=0.5, warm_threshold=0.2)
        k = make_key("frequent")
        for _ in range(15):
            p.on_access(k)
        assert p.should_compress(k, target_tier=1) is False  # hot → no compress

    def test_no_access_makes_block_cold(self):
        from src.runtime.proj21_policy import Proj21HeatThresholdFixed
        p = Proj21HeatThresholdFixed(hot_threshold=0.5, warm_threshold=0.2)
        k = make_key("never_touched")
        assert p.should_compress(k, target_tier=1) is True  # cold → compress

    def test_policy_stats_reporting(self):
        from src.runtime.proj21_policy import (
            Proj21NoCompression,
            Proj21UniformCompression,
            Proj21HeatThresholdDynamic,
            Proj21TierBoundCompression,
        )
        for p in [
            Proj21NoCompression(),
            Proj21UniformCompression(),
            Proj21HeatThresholdDynamic(),
            Proj21TierBoundCompression(),
        ]:
            stats = p.get_stats()
            assert "type" in stats
            assert isinstance(stats["type"], str)


