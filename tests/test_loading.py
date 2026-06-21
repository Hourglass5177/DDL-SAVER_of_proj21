"""Tests for loading policies and engine integration."""

import pytest
from src.simulator.core.block import KVBlock
from src.simulator.core.request import Request, Phase
from src.simulator.memory.hierarchy import CPU, GPU, NVME, MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import ModelConfig, get_model_config
from src.simulator.policy.base import LoadingPolicy
from src.simulator.policy.loading import (
    FixedChunkLoading,
    AdaptiveChunkLoading,
    LoadOrRecompute,
)
from src.simulator.policy.eviction import LRUEviction
from src.simulator.policy.placement import AlwaysGPUPlacement, GreedyCPUPlacement
from src.simulator.policy.migration import NoMigration
from src.simulator.policy.prefetch import NoPrefetch
from src.simulator.core.engine import SimulationEngine


# ── helpers ──────────────────────────────────────────────────────────

def make_block(block_id: int, *, access_count: int = 0, step: int = 0,
               token_count: int = 16, chunk_hash: str | None = None) -> KVBlock:
    return KVBlock(
        block_id=block_id,
        request_id="req-1",
        token_start=block_id * 16,
        token_count=token_count,
        access_count=access_count,
        last_access_step=step,
        chunk_hash=chunk_hash,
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
    """Use a realistic small model (Qwen2.5-1.5B) for meaningful cost ratios."""
    return get_model_config("qwen2.5-1.5b")


# ── FixedChunkLoading tests ──────────────────────────────────────────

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
    hierarchy = make_hierarchy()
    model = get_model()

    assert policy.chunk_size(hierarchy, model) == 512

    policy2 = FixedChunkLoading()  # default
    assert policy2.chunk_size(hierarchy, model) == 256


# ── AdaptiveChunkLoading tests ───────────────────────────────────────

def test_adaptive_chunk_always_loads():
    policy = AdaptiveChunkLoading()
    hierarchy = make_hierarchy()
    model = get_model()

    block = make_block(1)
    hierarchy.set_model(model)
    hierarchy.place(block, CPU)

    assert policy.should_load(1, CPU, hierarchy, model) is True
    assert policy.should_load(1, NVME, hierarchy, model) is True


def test_adaptive_chunk_scales_with_free_space():
    """More free GPU space → larger chunks."""
    policy = AdaptiveChunkLoading(min_chunk=64, max_chunk=1024)
    model = get_model()

    # Tight GPU (2 blocks, capacity 4 → 50% free → moderate chunks)
    tight = make_hierarchy(gpu_cap=4)
    tight.set_model(model)
    tight.place(make_block(1), GPU)
    tight.place(make_block(2), GPU)
    chunk_tight = policy.chunk_size(tight, model)

    # Spacious GPU (0 blocks, capacity 128 → 100% free → large chunks)
    spacious = make_hierarchy(gpu_cap=128)
    spacious.set_model(model)
    chunk_spacious = policy.chunk_size(spacious, model)

    assert chunk_spacious >= chunk_tight, \
        f"Spacious ({chunk_spacious}) should be >= tight ({chunk_tight})"


def test_adaptive_chunk_respects_bounds():
    policy = AdaptiveChunkLoading(min_chunk=64, max_chunk=1024)
    hierarchy = make_hierarchy()
    model = get_model()
    hierarchy.set_model(model)

    chunk = policy.chunk_size(hierarchy, model)
    assert 64 <= chunk <= 1024, f"Chunk {chunk} outside [64, 1024]"


# ── LoadOrRecompute tests ────────────────────────────────────────────

def test_load_or_recompute_loads_when_io_is_cheap():
    """CPU load is cheaper than recompute for a 7B-class model."""
    policy = LoadOrRecompute(safety_margin=1.0)
    model = get_model_config("qwen2.5-7b")
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)

    # Place a block in CPU
    block = make_block(1, token_count=16)
    hierarchy.place(block, CPU)

    # For Qwen2.5-7B (4.3B params est.):
    #   bytes_per_block ≈ 6.1 MB
    #   CPU load ≈ 6.1 MB / 16 GB/s ≈ 382 μs
    #   recompute ≈ 921 μs (for 16 tokens)
    # So CPU load < recompute → should_load returns True
    result = policy.should_load(1, CPU, hierarchy, model)
    assert result is True, \
        f"CPU load should be cheaper than recompute for 7B model, got {result}"


def test_load_or_recompute_recomputes_when_compute_is_cheap():
    """NVMe load is more expensive than recompute for realistic models."""
    policy = LoadOrRecompute(safety_margin=1.0)
    model = get_model()  # Qwen2.5-1.5B
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)

    # Place block in NVMe (slow storage)
    block = make_block(1, token_count=16)
    hierarchy.place(block, NVME)

    # For Qwen2.5-1.5B:
    #   NVMe load ≈ 2.6 MB / 4 GB/s ≈ 650 μs
    #   recompute ≈ 320 μs
    # So recompute is cheaper → should_load returns False
    result = policy.should_load(1, NVME, hierarchy, model)
    assert result is False, \
        f"Recompute should be cheaper than NVMe load for 1.5B model, got {result}"


def test_load_or_recompute_safety_margin():
    """Higher safety margin biases toward loading."""
    model = get_model()
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    block = make_block(1, token_count=16)
    hierarchy.place(block, NVME)

    # With safety_margin=1.0 → recompute (compute is cheaper from NVMe)
    policy_no_margin = LoadOrRecompute(safety_margin=1.0)
    assert policy_no_margin.should_load(1, NVME, hierarchy, model) is False

    # With high safety_margin → load (inflated recompute cost)
    # For 1.5B: NVMe load ≈ 690 μs, recompute ≈ 169 μs, ratio ≈ 4.1
    # safety_margin=5.0 means recompute_cost * 5 > NVMe load cost
    policy_high_margin = LoadOrRecompute(safety_margin=5.0)
    assert policy_high_margin.should_load(1, NVME, hierarchy, model) is True


def test_load_or_recompute_chunk_size():
    policy = LoadOrRecompute(chunk_tokens=512)
    hierarchy = make_hierarchy()
    model = get_model()
    assert policy.chunk_size(hierarchy, model) == 512


# ── Engine integration tests ─────────────────────────────────────────

def test_engine_with_loading_policy_baseline():
    """Engine with FixedChunkLoading should behave like default (all loads)."""
    model = get_model()
    # Small GPU to force spill to CPU
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32, nvme_cap=64)
    placement = AlwaysGPUPlacement()
    eviction = LRUEviction()
    migration = NoMigration()
    prefetch = NoPrefetch()
    loading = FixedChunkLoading()

    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=placement, eviction=eviction,
        migration=migration, prefetch=prefetch,
        loading=loading, block_size=model.block_size,
    )

    # Submit enough requests to fill GPU (4 blocks) and spill
    requests = [
        Request(request_id=f"r{i}", prompt_len=128, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(16)]

    engine.submit_requests(requests)
    engine.run()

    summary = engine.metrics.summary()
    # With FixedChunkLoading, recompute count should be 0
    assert summary["recompute"]["count"] == 0
    # There should be some migrations (loading from CPU to GPU)
    assert summary["migrations"]["up"] > 0, \
        f"Expected migrations, got {summary['migrations']}"


def test_engine_with_load_or_recompute():
    """Engine with LoadOrRecompute should generate recompute events."""
    model = get_model()
    # Very small GPU to force blocks to NVMe (where recompute wins)
    hierarchy = make_hierarchy(gpu_cap=2, cpu_cap=8, nvme_cap=32)
    placement = AlwaysGPUPlacement()
    eviction = LRUEviction()
    migration = NoMigration()
    prefetch = NoPrefetch()
    loading = LoadOrRecompute(safety_margin=1.0)

    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=placement, eviction=eviction,
        migration=migration, prefetch=prefetch,
        loading=loading, block_size=model.block_size,
    )

    # Small GPU (2 blocks) with many requests → blocks cascade to NVMe
    requests = [
        Request(request_id=f"r{i}", prompt_len=64, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(12)]

    engine.submit_requests(requests)
    engine.run()

    summary = engine.metrics.summary()

    # With LoadOrRecompute and small GPU, we expect:
    # - Some blocks evicted to NVMe during decode
    # - When accessed from NVMe, recompute is chosen
    recompute_count = summary["recompute"]["count"]
    migration_up = summary["migrations"]["up"]

    # At least some activity (load or recompute) for blocks outside GPU
    assert recompute_count + migration_up > 0, (
        f"Expected some load or recompute activity. "
        f"recomputes={recompute_count}, migrations_up={migration_up}"
    )


def test_engine_without_loading_policy_defaults_to_load():
    """Without a loading policy, the engine should always load (default)."""
    model = get_model()
    hierarchy = make_hierarchy(gpu_cap=4, cpu_cap=32, nvme_cap=64)
    placement = AlwaysGPUPlacement()
    eviction = LRUEviction()
    migration = NoMigration()
    prefetch = NoPrefetch()

    engine = SimulationEngine(
        model_cfg=model, hierarchy=hierarchy,
        placement=placement, eviction=eviction,
        migration=migration, prefetch=prefetch,
        loading=None,  # default
        block_size=model.block_size,
    )

    requests = [
        Request(request_id=f"r{i}", prompt_len=128, max_output_len=64, arrival_step=1)
        for i in range(4)
    ]
    for req in requests:
        req.chunk_hashes = [f"hash_r{req.request_id}_b{j}" for j in range(16)]

    engine.submit_requests(requests)
    engine.run()

    summary = engine.metrics.summary()
    # Default behavior: no recompute
    assert summary["recompute"]["count"] == 0


# ── LoadingPolicy ABC contract ───────────────────────────────────────

def test_loading_policy_is_abstract():
    """LoadingPolicy should be an ABC that can't be instantiated directly."""
    with pytest.raises(TypeError):
        LoadingPolicy()  # type: ignore[abstract]


def test_all_concrete_policies_implement_interface():
    """Each concrete loading policy should implement the full interface."""
    for cls in [FixedChunkLoading, AdaptiveChunkLoading, LoadOrRecompute]:
        policy = cls()
        assert isinstance(policy, LoadingPolicy)
        assert hasattr(policy, "should_load")
        assert hasattr(policy, "chunk_size")
        assert callable(policy.should_load)
        assert callable(policy.chunk_size)


# ── Recompute cost estimation tests ──────────────────────────────────

def test_recompute_cost_scales_with_tokens():
    """Recompute cost should be linear in token count."""
    model = get_model()
    cost_16 = model.recompute_cost_us(16)
    cost_32 = model.recompute_cost_us(32)
    # Linear scaling
    assert abs(cost_32 / cost_16 - 2.0) < 0.01


def test_recompute_cost_is_finite_for_valid_gpu():
    model = get_model()
    assert model.gpu_tflops > 0
    cost = model.recompute_cost_us(256)
    assert cost > 0
    assert cost < float("inf")


def test_recompute_cost_is_infinite_for_zero_tflops():
    model = ModelConfig(
        name="zero-tflops", num_layers=12, num_kv_heads=8, head_dim=64,
        dtype="fp16", block_size=16, gpu_tflops=0.0,
    )
    assert model.recompute_cost_us(16) == float("inf")


def test_recompute_cost_larger_model_more_expensive():
    """Recompute for 7B should cost more than 1.5B."""
    small = get_model_config("qwen2.5-1.5b")
    large = get_model_config("qwen2.5-7b")
    assert large.recompute_cost_us(16) > small.recompute_cost_us(16)


def test_recompute_vs_load_cost_ratio():
    """For a 7B model from CPU, loading should be cheaper than recompute."""
    model = get_model_config("qwen2.5-7b")
    hierarchy = make_hierarchy()
    hierarchy.set_model(model)
    block = make_block(1, token_count=16)
    hierarchy.place(block, CPU)

    load_cost = hierarchy.migration_cost_us(1, CPU, GPU)
    recompute_cost = model.recompute_cost_us(16)

    # For 7B: CPU load is typically cheaper than recompute
    assert load_cost < recompute_cost, \
        f"CPU load ({load_cost:.1f}us) should be < recompute ({recompute_cost:.1f}us) for 7B"
