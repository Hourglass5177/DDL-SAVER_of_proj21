"""Tests for loading policies — 8 strategies + lifecycle hooks + engine integration."""

import pytest
from src.simulator.core.block import KVBlock
from src.simulator.core.request import Request
from src.simulator.memory.hierarchy import CPU, GPU, NVME, MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import ModelConfig, get_model_config
from src.simulator.policy.base import LoadingPolicy
from src.simulator.policy.loading import (
    FixedChunkLoading,
    AdaptiveChunkLoading,
    LoadOrRecompute,
    EvictionAwareLoading,
    PriorityChunkLoading,
    PrefetchCoordinatedLoading,
    BandwidthAdaptiveLoading,
    TierAwareLoading,
    CompletionAwareLoading,
    CostBenefitLoading,
    HybridLoading,
    AdaptiveLoadOrRecompute,
)
from src.simulator.policy.eviction import LRUEviction
from src.simulator.policy.placement import AlwaysGPUPlacement
from src.simulator.policy.migration import NoMigration
from src.simulator.policy.prefetch import NoPrefetch
from src.simulator.core.engine import SimulationEngine


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, access_count: int = 0, step: int = 0,
               token_count: int = 16, chunk_hash: str | None = None,
               ref_count: int = 0, request_id: str = "req-1") -> KVBlock:
    return KVBlock(
        block_id=block_id, request_id=request_id,
        token_start=block_id * 16, token_count=token_count,
        access_count=access_count, last_access_step=step,
        chunk_hash=chunk_hash, ref_count=ref_count,
    )


def make_hierarchy(gpu_cap: int = 8, cpu_cap: int = 16, nvme_cap: int = 32) -> MemoryHierarchy:
    return MemoryHierarchy(tiers=[
        MemoryTier(name="gpu", capacity_blocks=gpu_cap, latency_us=1.0,
                   read_bw_gbps=1500.0, write_bw_gbps=1500.0),
        MemoryTier(name="cpu", capacity_blocks=cpu_cap, latency_us=20.0,
                   read_bw_gbps=16.0, write_bw_gbps=16.0),
        MemoryTier(name="nvme", capacity_blocks=nvme_cap, latency_us=200.0,
                   read_bw_gbps=4.0, write_bw_gbps=3.0),
    ])


def get_model() -> ModelConfig:
    return get_model_config("qwen2.5-1.5b")


# ═════════════════════════════════════════════════════════════════════
# Phase 1 — Baseline strategy tests (existing, verified)
# ═════════════════════════════════════════════════════════════════════

def test_fixed_chunk_always_loads():
    policy = FixedChunkLoading(chunk_tokens=256)
    hierarchy = make_hierarchy()
    model = get_model()
    block = make_block(1)
    hierarchy.set_model(model)
    hierarchy.place(block, CPU)
    assert policy.should_load(1, CPU, hierarchy, model) is True
    assert policy.should_load(1, NVME, hierarchy, model) is True


def test_fixed_chunk_returns_configured_chunk_size():
    policy = FixedChunkLoading(chunk_tokens=512)
    assert policy.chunk_size(make_hierarchy(), get_model()) == 512
    assert FixedChunkLoading().chunk_size(make_hierarchy(), get_model()) == 256


def test_adaptive_chunk_always_loads():
    policy = AdaptiveChunkLoading()
    hierarchy = make_hierarchy()
    model = get_model()
    hierarchy.set_model(model)
    hierarchy.place(make_block(1), CPU)
    assert policy.should_load(1, CPU, hierarchy, model) is True


def test_adaptive_chunk_scales_with_free_space():
    policy = AdaptiveChunkLoading(min_chunk=64, max_chunk=1024)
    model = get_model()
    tight = make_hierarchy(gpu_cap=4)
    tight.set_model(model)
    tight.place(make_block(1), GPU)
    tight.place(make_block(2), GPU)
    chunk_tight = policy.chunk_size(tight, model)
    spacious = make_hierarchy(gpu_cap=128)
    spacious.set_model(model)
    chunk_spacious = policy.chunk_size(spacious, model)
    assert chunk_spacious >= chunk_tight


def test_adaptive_chunk_respects_bounds():
    policy = AdaptiveChunkLoading(min_chunk=64, max_chunk=1024)
    hierarchy = make_hierarchy()
    hierarchy.set_model(get_model())
    chunk = policy.chunk_size(hierarchy, get_model())
    assert 64 <= chunk <= 1024


def test_load_or_recompute_loads_from_cpu_7b():
    policy = LoadOrRecompute(safety_margin=1.0)
    model = get_model_config("qwen2.5-7b")
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    hierarchy.place(make_block(1, token_count=16), CPU)
    assert policy.should_load(1, CPU, hierarchy, model) is True


def test_load_or_recompute_recomputes_from_nvme_1_5b():
    policy = LoadOrRecompute(safety_margin=1.0)
    model = get_model()
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    hierarchy.place(make_block(1, token_count=16), NVME)
    assert policy.should_load(1, NVME, hierarchy, model) is False


def test_load_or_recompute_safety_margin():
    model = get_model()
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    hierarchy.place(make_block(1, token_count=16), NVME)
    assert LoadOrRecompute(safety_margin=1.0).should_load(1, NVME, hierarchy, model) is False
    assert LoadOrRecompute(safety_margin=5.0).should_load(1, NVME, hierarchy, model) is True


def test_load_or_recompute_chunk_size():
    assert LoadOrRecompute(chunk_tokens=512).chunk_size(make_hierarchy(), get_model()) == 512


# ═════════════════════════════════════════════════════════════════════
# Phase 2 — Advanced strategy tests (new)
# ═════════════════════════════════════════════════════════════════════


class TestEvictionAwareLoading:
    def test_loads_when_no_pressure(self):
        policy = EvictionAwareLoading(base_margin=1.2, pressure_weight=5.0)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, token_count=16), CPU)
        # No evictions seen → pressure_factor ≈ 1.0 → should load from CPU
        assert policy.should_load(1, CPU, hierarchy, model) is True

    def test_recomputes_under_pressure(self):
        policy = EvictionAwareLoading(base_margin=1.2, pressure_weight=5.0)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, token_count=16), NVME)

        # Simulate high eviction pressure manually
        policy._eviction_rate_ema = 0.5
        # With high pressure, effective margin shrinks → recompute more likely
        result = policy.should_load(1, NVME, hierarchy, model)
        # NVMe load is expensive; under pressure, should recompute
        assert result is False

    def test_chunk_shrinks_under_pressure(self):
        policy = EvictionAwareLoading(base_margin=1.2, pressure_weight=5.0, chunk_tokens=256)
        policy._eviction_rate_ema = 0.0
        chunk_normal = policy.chunk_size(make_hierarchy(), get_model())
        policy._eviction_rate_ema = 0.3
        chunk_pressured = policy.chunk_size(make_hierarchy(), get_model())
        assert chunk_pressured < chunk_normal

    def test_lifecycle_hooks_track_evictions(self):
        policy = EvictionAwareLoading()
        policy.on_evict(1, MemoryTier("gpu", 16, 1.0))
        policy.on_evict(2, MemoryTier("gpu", 16, 1.0))
        policy.on_access(1, MemoryTier("gpu", 16, 1.0), 5)   # first access: sets _last_step=5
        policy.on_evict(3, MemoryTier("gpu", 16, 1.0))
        policy.on_access(2, MemoryTier("gpu", 16, 1.0), 10)  # second: EMA triggers
        # After EMA update at step 10, eviction counter resets
        assert policy._eviction_count == 0

    def test_get_stats(self):
        policy = EvictionAwareLoading()
        policy.on_load(1, CPU, 1000, 1)
        policy.on_recompute(2, NVME, 1000, 50.0, 2)
        stats = policy.get_stats()
        assert "eviction_rate_ema" in stats
        assert "load_count" in stats
        assert stats["load_count"] == 1
        assert stats["recompute_count"] == 1


class TestPriorityChunkLoading:
    def test_loads_active_blocks(self):
        policy = PriorityChunkLoading()
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        block = make_block(1, request_id="active-req")
        hierarchy.place(block, CPU)
        # Active request → should load
        finished = frozenset({"other-req"})
        assert policy.should_load(1, CPU, hierarchy, model, finished_request_ids=finished) is True

    def test_recomputes_finished_blocks(self):
        policy = PriorityChunkLoading()
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        block = make_block(1, request_id="finished-req")
        hierarchy.place(block, CPU)
        finished = frozenset({"finished-req"})
        # Finished request → dead weight → recompute
        assert policy.should_load(1, CPU, hierarchy, model, finished_request_ids=finished) is False

    def test_chunk_size_depends_on_gpu_priority(self):
        policy = PriorityChunkLoading(max_chunk=1024, min_chunk=64)
        hierarchy = make_hierarchy()
        model = get_model()
        hierarchy.set_model(model)
        # Empty GPU → low priority avg → larger chunks
        chunk = policy.chunk_size(hierarchy, model)
        assert 64 <= chunk <= 1024

    def test_get_stats(self):
        policy = PriorityChunkLoading()
        policy.on_load(1, CPU, 1000, 1)
        stats = policy.get_stats()
        assert stats["load_count"] == 1


class TestPrefetchCoordinatedLoading:
    def test_loads_always(self):
        policy = PrefetchCoordinatedLoading()
        hierarchy = make_hierarchy()
        model = get_model()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1), CPU)
        assert policy.should_load(1, CPU, hierarchy, model) is True

    def test_chunk_reduced_when_prefetch_active(self):
        policy = PrefetchCoordinatedLoading(chunk_tokens=256, prefetch_ratio=0.5)
        hierarchy = make_hierarchy()
        model = get_model()

        # Prefetch idle → full chunk
        chunk_idle = policy.chunk_size(hierarchy, model)

        # Prefetch active → reduced chunk
        policy.set_prefetch_state(active=True, prefetched_count=10, prefetch_hits=0)
        chunk_active = policy.chunk_size(hierarchy, model)

        assert chunk_active < chunk_idle, f"chunk_active={chunk_active} >= chunk_idle={chunk_idle}"

    def test_chunk_further_reduced_with_high_accuracy(self):
        policy = PrefetchCoordinatedLoading(chunk_tokens=256, prefetch_ratio=0.5)
        hierarchy = make_hierarchy()
        model = get_model()

        # Low accuracy
        policy.set_prefetch_state(active=True, prefetched_count=10, prefetch_hits=2)
        chunk_low = policy.chunk_size(hierarchy, model)

        # High accuracy → trust prefetch, load less
        policy.set_prefetch_state(active=True, prefetched_count=10, prefetch_hits=9)
        chunk_high = policy.chunk_size(hierarchy, model)

        assert chunk_high <= chunk_low

    def test_get_stats(self):
        policy = PrefetchCoordinatedLoading()
        policy.set_prefetch_state(active=True, prefetched_count=10, prefetch_hits=7)
        stats = policy.get_stats()
        assert stats["prefetch_accuracy"] > 0.6
        assert stats["prefetch_active"] is True


class TestBandwidthAdaptiveLoading:
    def test_loads_always(self):
        policy = BandwidthAdaptiveLoading()
        hierarchy = make_hierarchy()
        model = get_model()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1), CPU)
        assert policy.should_load(1, CPU, hierarchy, model) is True

    def test_chunk_scales_with_latency_observations(self):
        policy = BandwidthAdaptiveLoading(target_latency_us=200.0)
        model = get_model()

        # Simulate fast loads → higher bandwidth → larger chunks
        policy.on_load(1, CPU, 10000, 1)  # small block, fast
        assert 64 <= policy.chunk_size(make_hierarchy(), model) <= 2048

        # Simulate slow loads → lower bandwidth → smaller chunks
        policy2 = BandwidthAdaptiveLoading(target_latency_us=200.0)
        policy2.on_load(1, NVME, 100000, 1)  # large block, slow
        chunk_slow = policy2.chunk_size(make_hierarchy(), model)
        assert 64 <= chunk_slow <= 2048

    def test_respects_bounds(self):
        policy = BandwidthAdaptiveLoading(min_chunk=32, max_chunk=512)
        chunk = policy.chunk_size(make_hierarchy(), get_model())
        assert 32 <= chunk <= 512


class TestTierAwareLoading:
    def test_cpu_favors_load(self):
        policy = TierAwareLoading(cpu_margin=2.0)  # very favourable to load from CPU
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, token_count=16), CPU)
        # With cpu_margin=2.0, load cost vs recompute*2 → load wins
        assert policy.should_load(1, CPU, hierarchy, model) is True

    def test_nvme_favors_recompute(self):
        policy = TierAwareLoading(nvme_margin=0.5)  # unfavourable to load from NVMe
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, token_count=16), NVME)
        assert policy.should_load(1, NVME, hierarchy, model) is False

    def test_per_tier_chunk_size(self):
        policy = TierAwareLoading(cpu_chunk=512, nvme_chunk=128)
        assert policy.chunk_size_for_tier(CPU) == 512
        assert policy.chunk_size_for_tier(NVME) == 128

    def test_get_stats(self):
        policy = TierAwareLoading()
        policy.on_load(1, CPU, 1000, 1)
        policy.on_recompute(2, NVME, 1000, 50.0, 2)
        stats = policy.get_stats()
        assert "cpu" in stats["by_source"]
        assert stats["by_source"]["cpu"]["load"] == 1
        assert stats["by_source"]["nvme"]["recompute"] == 1


# ═════════════════════════════════════════════════════════════════════
# Phase 3 — AdaptiveLoadOrRecompute tests
# ═════════════════════════════════════════════════════════════════════

class TestAdaptiveLoadOrRecompute:
    def test_makes_initial_decision(self):
        policy = AdaptiveLoadOrRecompute(initial_margin=1.2)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, token_count=16), CPU)
        result = policy.should_load(1, CPU, hierarchy, model)
        assert isinstance(result, bool)

    def test_exploration_sometimes_flips(self):
        """With 100% exploration, decisions should flip from baseline."""
        policy = AdaptiveLoadOrRecompute(exploration_rate=1.0, initial_margin=1.2)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        # From NVMe, base decision is recompute.  With explore=1.0, flipped to load.
        hierarchy.place(make_block(1, token_count=16), NVME)
        result = policy.should_load(1, NVME, hierarchy, model)
        # With 100% exploration, should flip (recompute → load)
        assert result is True

    def test_lifecycle_hooks_update_regret(self):
        policy = AdaptiveLoadOrRecompute(initial_margin=1.2)

        # Simulate a bad load decision (loaded from NVMe, high cost)
        policy._decision_log[1] = {
            "from_tier": NVME, "step": 1, "decision": "load",
            "load_cost": 500.0, "recompute_cost": 100.0,
        }
        policy.on_load(1, NVME, 100000, 1)
        # Should accumulate regret for expensive load

        # Simulate a good recompute decision (cheaper than loading)
        policy._decision_log[2] = {
            "from_tier": NVME, "step": 2, "decision": "recompute",
            "load_cost": 500.0, "recompute_cost": 100.0,
        }
        policy.on_recompute(2, NVME, 100000, 80.0, 2)

        # Trigger weight update
        for _ in range(25):
            policy.on_access(1, MemoryTier("gpu", 16, 1.0), 10)

        # Margin should have adjusted
        stats = policy.get_stats()
        assert "safety_margin" in stats
        assert "w_load" in stats
        assert "w_recompute" in stats
        assert "margin_history" in stats

    def test_chunk_size(self):
        policy = AdaptiveLoadOrRecompute(chunk_tokens=512)
        assert policy.chunk_size(make_hierarchy(), get_model()) == 512

    def test_get_stats_has_all_keys(self):
        policy = AdaptiveLoadOrRecompute()
        policy.on_load(1, CPU, 1000, 1)
        policy.on_recompute(2, NVME, 1000, 50.0, 2)
        stats = policy.get_stats()
        for key in ["safety_margin", "w_load", "w_recompute", "eta",
                     "load_count", "recompute_count", "exploration_rate"]:
            assert key in stats, f"Missing key: {key}"


# ═════════════════════════════════════════════════════════════════════
# Lifecycle hooks tests (all strategies)
# ═════════════════════════════════════════════════════════════════════

ALL_LOADING_CLASSES = [
    FixedChunkLoading, AdaptiveChunkLoading, LoadOrRecompute,
    EvictionAwareLoading, PriorityChunkLoading, PrefetchCoordinatedLoading,
    BandwidthAdaptiveLoading, TierAwareLoading,
    CompletionAwareLoading, CostBenefitLoading, HybridLoading,
    AdaptiveLoadOrRecompute,
]


class TestLifecycleHooks:
    def test_all_strategies_have_hooks(self):
        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            assert hasattr(policy, "on_access")
            assert hasattr(policy, "on_load")
            assert hasattr(policy, "on_recompute")
            assert hasattr(policy, "on_evict")
            assert hasattr(policy, "get_stats")
            assert callable(policy.on_access)
            assert callable(policy.on_load)
            assert callable(policy.on_recompute)
            assert callable(policy.on_evict)
            assert callable(policy.get_stats)

    def test_hooks_dont_crash(self):
        """All hooks should be callable without errors."""
        tier = MemoryTier("gpu", 16, 1.0)
        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            policy.on_access(1, tier, 10)
            policy.on_load(1, CPU, 1000, 10)
            policy.on_recompute(1, NVME, 1000, 50.0, 10)
            policy.on_evict(1, tier)

    def test_should_load_accepts_extended_signature(self):
        """All strategies should accept the new keyword arguments."""
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1), CPU)

        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            result = policy.should_load(
                1, CPU, hierarchy, model,
                active_request_ids=frozenset({"r1"}),
                finished_request_ids=frozenset({"r2"}),
                current_step=100,
            )
            assert isinstance(result, bool)

    def test_chunk_size_accepts_current_step(self):
        """All strategies should accept current_step in chunk_size."""
        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            chunk = policy.chunk_size(make_hierarchy(), get_model(), current_step=100)
            assert isinstance(chunk, int)
            assert chunk > 0

    def test_get_stats_returns_dict(self):
        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            stats = policy.get_stats()
            assert isinstance(stats, dict)


# ═════════════════════════════════════════════════════════════════════
# Phase 2b — New strategy tests
# ═════════════════════════════════════════════════════════════════════

class TestCompletionAwareLoading:
    def test_skips_finished_blocks(self):
        from src.simulator.policy.loading import CompletionAwareLoading
        policy = CompletionAwareLoading(near_threshold=10)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, request_id="finished"), CPU)
        result = policy.should_load(
            1, CPU, hierarchy, model,
            finished_request_ids=frozenset({"finished"}),
        )
        assert result is False

    def test_loads_active_blocks(self):
        from src.simulator.policy.loading import CompletionAwareLoading
        policy = CompletionAwareLoading(near_threshold=10)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(2, request_id="active", ref_count=0), CPU)
        result = policy.should_load(
            2, CPU, hierarchy, model,
            active_request_ids=frozenset({"active"}),
        )
        assert isinstance(result, bool)

    def test_get_stats(self):
        from src.simulator.policy.loading import CompletionAwareLoading
        policy = CompletionAwareLoading()
        policy.on_load(1, CPU, 1000, 1)
        stats = policy.get_stats()
        assert "skip_count" in stats
        assert "inner_stats" in stats


class TestCostBenefitLoading:
    def test_loads_when_roi_high(self):
        from src.simulator.policy.loading import CostBenefitLoading
        policy = CostBenefitLoading(min_roi=0.1)  # very permissive
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        # Block with high access_count → high expected future hits → high benefit
        hierarchy.place(make_block(1, access_count=50), CPU)
        result = policy.should_load(1, CPU, hierarchy, model)
        assert result is True

    def test_recomputes_when_roi_low(self):
        from src.simulator.policy.loading import CostBenefitLoading
        policy = CostBenefitLoading(min_roi=10.0)  # very demanding
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, access_count=0), NVME)
        result = policy.should_load(1, NVME, hierarchy, model)
        assert result is False

    def test_get_stats(self):
        from src.simulator.policy.loading import CostBenefitLoading
        policy = CostBenefitLoading()
        policy.on_load(1, CPU, 1000, 1)
        stats = policy.get_stats()
        assert "min_roi" in stats
        assert "eviction_rate_ema" in stats


class TestHybridLoading:
    def test_loads_shared_block(self):
        from src.simulator.policy.loading import HybridLoading
        policy = HybridLoading(threshold=0.3)  # permissive
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        # Shared, active block from CPU → high score
        hierarchy.place(make_block(1, ref_count=5, access_count=10), CPU)
        result = policy.should_load(1, CPU, hierarchy, model)
        assert result is True

    def test_recomputes_finished_unshared(self):
        from src.simulator.policy.loading import HybridLoading
        policy = HybridLoading(threshold=0.5)
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, ref_count=0, request_id="done"), NVME)
        result = policy.should_load(
            1, NVME, hierarchy, model,
            finished_request_ids=frozenset({"done"}),
        )
        assert result is False

    def test_get_stats(self):
        from src.simulator.policy.loading import HybridLoading
        policy = HybridLoading()
        policy.on_load(1, CPU, 1000, 1)
        stats = policy.get_stats()
        assert "weights" in stats
        assert "threshold" in stats

    def test_custom_weights(self):
        from src.simulator.policy.loading import HybridLoading
        policy = HybridLoading(
            weights={"cost": 0.5, "pressure": 0.0, "sharing": 0.3, "phase": 0.1, "tier": 0.1},
            threshold=0.5,
        )
        assert policy.weights["cost"] == 0.5
        assert policy.weights["pressure"] == 0.0


class TestBackwardCompatibility:
    """Old-style should_load calls (without new kwargs) should still work."""

    def test_old_signature_still_works(self):
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        hierarchy.place(make_block(1), CPU)

        for cls in ALL_LOADING_CLASSES:
            policy = cls()
            result = policy.should_load(1, CPU, hierarchy, model)
            assert isinstance(result, bool)


# ═════════════════════════════════════════════════════════════════════
# Engine integration tests
# ═════════════════════════════════════════════════════════════════════

def test_engine_with_fixed_chunk_loading():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32, nvme_cap=64)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=NoPrefetch(),
        loading=FixedChunkLoading(), block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=128, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(16)]
    engine.submit_requests(requests)
    engine.run()
    s = engine.metrics.summary()
    assert s["recompute"]["count"] == 0
    assert s["migrations"]["up"] > 0


def test_engine_with_load_or_recompute():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=2, cpu_cap=8, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=NoPrefetch(),
        loading=LoadOrRecompute(safety_margin=1.0),
        block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(12)]
    engine.submit_requests(requests)
    engine.run()
    s = engine.metrics.summary()
    assert s["recompute"]["count"] + s["migrations"]["up"] > 0


def test_engine_without_loading_policy_defaults_to_load():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32, nvme_cap=64)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=NoPrefetch(),
        loading=None, block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=128, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(16)]
    engine.submit_requests(requests)
    engine.run()
    assert engine.metrics.summary()["recompute"]["count"] == 0


def test_engine_with_eviction_aware_loading():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=2, cpu_cap=8, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=NoPrefetch(),
        loading=EvictionAwareLoading(pressure_weight=5.0),
        block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(12)]
    engine.submit_requests(requests)
    engine.run()
    s = engine.metrics.summary()
    # Should have SOME activity (load or recompute)
    assert s["recompute"]["count"] + s["migrations"]["up"] > 0


def test_engine_with_adaptive_load_or_recompute():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=2, cpu_cap=8, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=NoPrefetch(),
        loading=AdaptiveLoadOrRecompute(initial_margin=1.2),
        block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(12)]
    engine.submit_requests(requests)
    engine.run()
    # Should complete without error
    s = engine.metrics.summary()
    assert s["recompute"]["count"] + s["migrations"]["up"] > 0
    # Adaptive policy should have learned something
    stats = engine.loading_policy.get_stats()
    assert "margin_history" in stats


# ═════════════════════════════════════════════════════════════════════
# ABC contract + model cost tests
# ═════════════════════════════════════════════════════════════════════

def test_loading_policy_is_abstract():
    with pytest.raises(TypeError):
        LoadingPolicy()  # type: ignore[abstract]


def test_all_concrete_policies_implement_interface():
    for cls in ALL_LOADING_CLASSES:
        policy = cls()
        assert isinstance(policy, LoadingPolicy)
        assert callable(policy.should_load)
        assert callable(policy.chunk_size)


def test_recompute_cost_scales_with_tokens():
    model = get_model()
    cost_16 = model.recompute_cost_us(16)
    cost_32 = model.recompute_cost_us(32)
    assert abs(cost_32 / cost_16 - 2.0) < 0.01


def test_recompute_cost_is_finite_for_valid_gpu():
    model = get_model()
    assert model.gpu_tflops > 0
    cost = model.recompute_cost_us(256)
    assert 0 < cost < float("inf")


def test_recompute_cost_is_infinite_for_zero_tflops():
    model = ModelConfig(
        name="zero-tflops", num_layers=12, num_kv_heads=8, head_dim=64,
        dtype="fp16", block_size=16, gpu_tflops=0.0,
    )
    assert model.recompute_cost_us(16) == float("inf")


def test_recompute_cost_larger_model_more_expensive():
    small = get_model_config("qwen2.5-1.5b")
    large = get_model_config("qwen2.5-7b")
    assert large.recompute_cost_us(16) > small.recompute_cost_us(16)


def test_recompute_vs_load_cost_ratio():
    model = get_model_config("qwen2.5-7b")
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    hierarchy.place(make_block(1, token_count=16), CPU)
    load_cost = hierarchy.migration_cost_us(1, CPU, GPU)
    recompute_cost = model.recompute_cost_us(16)
    assert load_cost < recompute_cost, \
        f"CPU load ({load_cost:.1f}us) should be < recompute ({recompute_cost:.1f}us) for 7B"
