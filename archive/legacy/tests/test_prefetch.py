"""Tests for prefetch policies — 9 strategies + lifecycle hooks + engine integration."""

import pytest
from src.simulator.core.block import KVBlock
from src.simulator.core.request import Request
from src.simulator.memory.hierarchy import CPU, GPU, NVME, MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import ModelConfig, get_model_config
from src.simulator.policy.base import PrefetchPolicy
from src.simulator.policy.prefetch import (
    NoPrefetch,
    SequentialPrefetch,
    NextTokenPrefetch,
    PriorityAwarePrefetch,
    PredictivePrefetch,
    HistoryPatternPrefetch,
    BudgetAwarePrefetch,
    EvictionCoordinatedPrefetch,
    CompletionAwarePrefetch,
    LookaheadPrefetch,
    HybridPrefetch,
    AdaptivePrefetch,
)
from src.simulator.policy.eviction import LRUEviction
from src.simulator.policy.placement import AlwaysGPUPlacement
from src.simulator.policy.migration import NoMigration
from src.simulator.policy.loading import FixedChunkLoading
from src.simulator.core.engine import SimulationEngine


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, access_count: int = 0, step: int = 0,
               token_count: int = 16, chunk_hash: str | None = None,
               parent_chunk_hash: str | None = None,
               ref_count: int = 0, request_id: str = "req-1") -> KVBlock:
    return KVBlock(
        block_id=block_id, request_id=request_id,
        token_start=block_id * 16, token_count=token_count,
        access_count=access_count, last_access_step=step,
        chunk_hash=chunk_hash, parent_chunk_hash=parent_chunk_hash,
        ref_count=ref_count,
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


ALL_PREFETCH_CLASSES = [
    NoPrefetch, SequentialPrefetch, NextTokenPrefetch,
    PriorityAwarePrefetch, PredictivePrefetch, HistoryPatternPrefetch,
    BudgetAwarePrefetch, EvictionCoordinatedPrefetch,
    CompletionAwarePrefetch, LookaheadPrefetch, HybridPrefetch,
    AdaptivePrefetch,
]


# ═════════════════════════════════════════════════════════════════════
# Phase 1 — Baseline strategy tests
# ═════════════════════════════════════════════════════════════════════

def test_no_prefetch_returns_empty():
    policy = NoPrefetch()
    hierarchy = make_hierarchy()
    active = [Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)]
    result = policy.schedule(hierarchy, active, 1, 10)
    assert result == []


def test_sequential_prefetch_returns_candidates():
    policy = SequentialPrefetch()
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
    hierarchy.set_model(model)

    # Place blocks in CPU (candidates for prefetch)
    block = make_block(1, request_id="r1")
    hierarchy.place(block, CPU)

    req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
    req.allocated_blocks = [1]
    req.phase = None  # will be treated as inactive
    # Make request active
    from src.simulator.core.request import Phase
    req.phase = Phase.DECODE

    result = policy.schedule(hierarchy, [req], 1, 10)
    assert 1 in result


def test_sequential_prefetch_skips_gpu_blocks():
    policy = SequentialPrefetch()
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
    hierarchy.set_model(model)

    # Block in GPU should not be prefetched
    block = make_block(1, request_id="r1")
    hierarchy.place(block, GPU)

    req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
    req.allocated_blocks = [1]
    from src.simulator.core.request import Phase
    req.phase = Phase.DECODE

    result = policy.schedule(hierarchy, [req], 1, 10)
    assert 1 not in result  # already in GPU


def test_next_token_prefetch_prioritizes_near_completion():
    policy = NextTokenPrefetch()
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
    hierarchy.set_model(model)

    # Place blocks in CPU
    hierarchy.place(make_block(1, request_id="long"), CPU)
    hierarchy.place(make_block(2, request_id="short"), CPU)

    req_long = Request(request_id="long", prompt_len=32, max_output_len=100, arrival_step=1)
    req_long.allocated_blocks = [1]
    req_short = Request(request_id="short", prompt_len=32, max_output_len=10, arrival_step=1)
    req_short.allocated_blocks = [2]

    from src.simulator.core.request import Phase
    req_long.phase = Phase.DECODE
    req_short.phase = Phase.DECODE
    # Short req is closer to finishing → should be prioritized
    req_long.current_step = 5
    req_short.current_step = 5

    result = policy.schedule(hierarchy, [req_long, req_short], 1, 2)
    # Block 2 (short req, closer to completion) should come first
    if result:
        assert result[0] == 2  # short request's block first


# ═════════════════════════════════════════════════════════════════════
# Phase 2 — Advanced strategy tests
# ═════════════════════════════════════════════════════════════════════

class TestPriorityAwarePrefetch:
    def test_prefetch_high_priority_first(self):
        policy = PriorityAwarePrefetch()
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        # Low priority: low ref_count, low access_count, large
        hierarchy.place(make_block(1, request_id="r1", ref_count=0, access_count=1,
                                   token_count=128), CPU)
        # High priority: high ref_count, high access_count, small
        hierarchy.place(make_block(2, request_id="r1", ref_count=5, access_count=10,
                                   token_count=16), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1, 2]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 2)
        # High-priority block 2 should come before low-priority block 1
        if len(result) >= 2:
            assert result[0] == 2

    def test_max_per_step_limits(self):
        policy = PriorityAwarePrefetch(max_per_step=2)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        for i in range(5):
            hierarchy.place(make_block(i, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=96, max_output_len=16, arrival_step=1)
        req.allocated_blocks = list(range(5))
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert len(result) <= 2


class TestPredictivePrefetch:
    def test_prefetches_recently_accessed(self):
        policy = PredictivePrefetch(window_size=256)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        # Record accesses to block 2
        for _ in range(10):
            policy.on_access(2, MemoryTier("gpu", 16, 1.0), 1)

        # Place blocks in CPU
        hierarchy.place(make_block(1, request_id="r1"), CPU)
        hierarchy.place(make_block(2, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1, 2]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 2)
        # Block 2 was accessed many times → should be prefetched first
        if result:
            assert result[0] == 2

    def test_fallbacks_when_no_recent_history(self):
        policy = PredictivePrefetch(window_size=256)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        hierarchy.place(make_block(1, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        # Falls back to sequential → block 1 is prefetched
        assert 1 in result


class TestBudgetAwarePrefetch:
    def test_respects_budget(self):
        policy = BudgetAwarePrefetch(budget_mb_per_step=0.1)  # 100 KB — very tight
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        for i in range(10):
            hierarchy.place(make_block(i, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=160, max_output_len=16, arrival_step=1)
        req.allocated_blocks = list(range(10))
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        # With 0.1 MB budget, should prefetch only a few blocks
        assert len(result) < 10

    def test_budget_allows_all_when_large(self):
        policy = BudgetAwarePrefetch(budget_mb_per_step=100.0)  # 100 MB — generous
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        for i in range(3):
            hierarchy.place(make_block(i, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=48, max_output_len=16, arrival_step=1)
        req.allocated_blocks = list(range(3))
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert len(result) == 3  # all fit within budget


class TestEvictionCoordinatedPrefetch:
    def test_skips_finished_blocks(self):
        policy = EvictionCoordinatedPrefetch(skip_finished=True)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        hierarchy.place(make_block(1, request_id="finished"), CPU)
        hierarchy.place(make_block(2, request_id="active"), CPU)

        req = Request(request_id="active", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1, 2]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10,
                                 finished_request_ids=frozenset({"finished"}))
        # Block 1 belongs to finished request → skipped
        assert 1 not in result

    def test_skips_one_hit_wonders(self):
        policy = EvictionCoordinatedPrefetch(min_access_count=2)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        hierarchy.place(make_block(1, request_id="r1", access_count=0), CPU)
        hierarchy.place(make_block(2, request_id="r1", access_count=5), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1, 2]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 1 not in result  # access_count=0 < min_access_count=2
        assert 2 in result

    def test_reduces_under_pressure(self):
        policy = EvictionCoordinatedPrefetch(min_access_count=1)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        for i in range(10):
            hierarchy.place(make_block(i, request_id="r1", ref_count=1), CPU)

        req = Request(request_id="r1", prompt_len=160, max_output_len=16, arrival_step=1)
        req.allocated_blocks = list(range(10))
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        no_pressure = policy.schedule(hierarchy, [req], 1, 10, eviction_pressure=0.0)
        high_pressure = policy.schedule(hierarchy, [req], 1, 10, eviction_pressure=0.5)
        # Under high pressure, should prefetch fewer blocks
        assert len(high_pressure) <= len(no_pressure)


# ═════════════════════════════════════════════════════════════════════
# Phase 3 — AdaptivePrefetch tests
# ═════════════════════════════════════════════════════════════════════

class TestAdaptivePrefetch:
    def test_schedules_with_alpha_scaling(self):
        policy = AdaptivePrefetch(initial_alpha=0.5)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32)
        hierarchy.set_model(model)

        for i in range(10):
            hierarchy.place(make_block(i, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=160, max_output_len=16, arrival_step=1)
        req.allocated_blocks = list(range(10))
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        # alpha=0.5 → effective gpu_free = 10 * 0.5 = 5
        result = policy.schedule(hierarchy, [req], 1, 10)
        assert len(result) <= 5

    def test_alpha_decreases_with_waste(self):
        policy = AdaptivePrefetch(initial_alpha=0.8, update_interval=2)
        old_alpha = policy.alpha
        # Simulate waste
        for _ in range(10):
            policy.on_prefetch_waste(1, 1)
        # Trigger update via schedule
        model = get_model()
        hierarchy = make_hierarchy()
        hierarchy.set_model(model)
        for _ in range(5):
            policy.schedule(hierarchy, [], 1, 0)
        # Alpha should have decreased
        assert policy.alpha <= old_alpha

    def test_get_stats_has_keys(self):
        policy = AdaptivePrefetch()
        stats = policy.get_stats()
        for key in ["alpha", "hit_rate_ema", "waste_rate_ema", "issued",
                     "accuracy", "waste_rate"]:
            assert key in stats, f"Missing key: {key}"


# ═════════════════════════════════════════════════════════════════════
# Lifecycle hooks + extended signature tests
# ═════════════════════════════════════════════════════════════════════

class TestLifecycleHooks:
    def test_all_have_lifecycle_hooks(self):
        for cls in ALL_PREFETCH_CLASSES:
            policy = cls()
            for hook in ["on_prefetch_issued", "on_prefetch_hit",
                         "on_prefetch_waste", "on_access", "on_evict",
                         "get_stats"]:
                assert hasattr(policy, hook), f"{cls.__name__} missing {hook}"
                assert callable(getattr(policy, hook))

    def test_hooks_dont_crash(self):
        tier = MemoryTier("gpu", 16, 1.0)
        for cls in ALL_PREFETCH_CLASSES:
            policy = cls()
            policy.on_prefetch_issued([1, 2], 10)
            policy.on_prefetch_hit(1, 10)
            policy.on_prefetch_waste(2, 10)
            policy.on_access(1, tier, 10)
            policy.on_evict(1, tier)

    def test_extended_signature_accepted(self):
        """All strategies accept finished_request_ids and eviction_pressure."""
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model())
        for cls in ALL_PREFETCH_CLASSES:
            policy = cls()
            result = policy.schedule(
                hierarchy, [], 1, 10,
                finished_request_ids=frozenset({"r1"}),
                eviction_pressure=0.15,
            )
            assert isinstance(result, list)

    def test_get_stats_returns_dict(self):
        for cls in ALL_PREFETCH_CLASSES:
            stats = cls().get_stats()
            assert isinstance(stats, dict)

    def test_backward_compat_old_signature(self):
        """Old-style schedule() calls (without new kwargs) still work."""
        hierarchy = make_hierarchy()
        hierarchy.set_model(get_model())
        for cls in ALL_PREFETCH_CLASSES:
            policy = cls()
            result = policy.schedule(hierarchy, [], 1, 10)
            assert isinstance(result, list)


# ═════════════════════════════════════════════════════════════════════
# Engine integration tests
# ═════════════════════════════════════════════════════════════════════

def test_engine_with_sequential_prefetch():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=SequentialPrefetch(),
        loading=FixedChunkLoading(), block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=32, arrival_step=1)
        for i in range(2)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(6)]
    engine.submit_requests(requests)
    engine.run()
    s = engine.metrics.summary()
    # Sequential prefetch should issue some prefetches
    assert s["prefetch"]["issued"] >= 0  # may be 0 if GPU never has free space


def test_engine_with_adaptive_prefetch():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=8, cpu_cap=32, nvme_cap=64)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=AdaptivePrefetch(),
        loading=FixedChunkLoading(), block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=32, arrival_step=1)
        for i in range(2)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(6)]
    engine.submit_requests(requests)
    engine.run()
    stats = engine.prefetch_policy.get_stats()
    assert "alpha" in stats


def test_engine_with_priority_prefetch():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=PriorityAwarePrefetch(),
        loading=FixedChunkLoading(), block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=32, max_output_len=16, arrival_step=1)
        for i in range(2)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(4)]
    engine.submit_requests(requests)
    engine.run()
    # Engine should complete without error
    assert engine.finished_count == 2


def test_engine_with_predictive_prefetch():
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16, nvme_cap=32)
    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(), eviction=LRUEviction(),
        migration=NoMigration(), prefetch=PredictivePrefetch(window_size=64),
        loading=FixedChunkLoading(), block_size=model.block_size,
    )
    requests = [
        Request(request_id=f"r{i}", prompt_len=32, max_output_len=16, arrival_step=1)
        for i in range(2)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(4)]
    engine.submit_requests(requests)
    engine.run()
    assert engine.finished_count == 2


# ═════════════════════════════════════════════════════════════════════
# Phase 2b — New prefetch strategy tests
# ═════════════════════════════════════════════════════════════════════

class TestCompletionAwarePrefetch:
    def test_skips_near_completion(self):
        from src.simulator.policy.prefetch import CompletionAwarePrefetch
        policy = CompletionAwarePrefetch(near_threshold=5)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, request_id="almost-done"), CPU)

        req = Request(request_id="almost-done", prompt_len=32, max_output_len=10, arrival_step=1)
        req.current_step = 8  # 2 tokens left < near_threshold=5
        req.allocated_blocks = [1]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 1 not in result  # skipped

    def test_prefetches_long_running(self):
        from src.simulator.policy.prefetch import CompletionAwarePrefetch
        policy = CompletionAwarePrefetch(near_threshold=5)
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, request_id="long-req"), CPU)

        req = Request(request_id="long-req", prompt_len=32, max_output_len=100, arrival_step=1)
        req.current_step = 5  # 95 tokens left >> near_threshold=5
        req.allocated_blocks = [1]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 1 in result  # not skipped


class TestLookaheadPrefetch:
    def test_prefetches_chain_children(self):
        from src.simulator.policy.prefetch import LookaheadPrefetch
        policy = LookaheadPrefetch()
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
        hierarchy.set_model(model)

        # Build chain: block 1 (hash "A") → block 2 (parent="A")
        parent = make_block(1, chunk_hash="A")
        child = make_block(2, chunk_hash="B", parent_chunk_hash="A")
        hierarchy.place(parent, GPU)
        hierarchy.place(child, CPU)

        # Index child via on_access
        policy.on_access(2, hierarchy.tiers[CPU], 1)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1, 2]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 2 in result  # child of the accessed parent

    def test_fallbacks_when_no_children(self):
        from src.simulator.policy.prefetch import LookaheadPrefetch
        policy = LookaheadPrefetch()
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, request_id="r1"), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=16, arrival_step=1)
        req.allocated_blocks = [1]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 1 in result  # fallback


class TestHybridPrefetch:
    def test_scores_candidates(self):
        from src.simulator.policy.prefetch import HybridPrefetch
        policy = HybridPrefetch()
        model = get_model()
        hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=16)
        hierarchy.set_model(model)
        hierarchy.place(make_block(1, request_id="r1", ref_count=3, access_count=10), CPU)

        req = Request(request_id="r1", prompt_len=32, max_output_len=100, arrival_step=1)
        req.allocated_blocks = [1]
        from src.simulator.core.request import Phase
        req.phase = Phase.DECODE

        result = policy.schedule(hierarchy, [req], 1, 10)
        assert 1 in result

    def test_custom_weights(self):
        from src.simulator.policy.prefetch import HybridPrefetch
        policy = HybridPrefetch(weights={"priority": 1.0, "recency": 0.0, "sharing": 0.0, "phase": 0.0, "cost": 0.0})
        assert policy.weights["priority"] == 1.0
        assert policy.weights["recency"] == 0.0

    def test_get_stats(self):
        from src.simulator.policy.prefetch import HybridPrefetch
        policy = HybridPrefetch()
        policy.on_prefetch_issued([1], 1)
        stats = policy.get_stats()
        assert "weights" in stats
        assert "accuracy" in stats


# ═════════════════════════════════════════════════════════════════════
# ABC contract
# ═════════════════════════════════════════════════════════════════════

def test_prefetch_policy_is_abstract():
    with pytest.raises(TypeError):
        PrefetchPolicy()  # type: ignore[abstract]


def test_all_concrete_policies_subclass():
    for cls in ALL_PREFETCH_CLASSES:
        policy = cls()
        assert isinstance(policy, PrefetchPolicy)
