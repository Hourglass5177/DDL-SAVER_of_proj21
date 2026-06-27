from src.simulator.core.block import KVBlock
from src.simulator.memory.hierarchy import CPU, GPU, NVME, MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.policy.eviction import LFUEviction, LRUEviction


def make_block(block_id: int, *, access_count: int = 0, step: int = 0) -> KVBlock:
    return KVBlock(
        block_id=block_id,
        request_id="request",
        token_start=block_id * 16,
        token_count=16,
        access_count=access_count,
        last_access_step=step,
    )


def test_memory_tier_touch_changes_lru_victim():
    tier = MemoryTier("gpu", capacity_blocks=2, latency_us=1.0)
    hierarchy = MemoryHierarchy([tier])
    tier.insert(make_block(1))
    tier.insert(make_block(2))

    tier.touch(1)

    assert LRUEviction().select_victim(tier, hierarchy) == 2


def test_lfu_uses_recency_to_break_frequency_ties():
    tier = MemoryTier("gpu", capacity_blocks=3, latency_us=1.0)
    hierarchy = MemoryHierarchy([tier])
    tier.insert(make_block(1, access_count=3, step=5))
    tier.insert(make_block(2, access_count=1, step=4))
    tier.insert(make_block(3, access_count=1, step=8))

    assert LFUEviction().select_victim(tier, hierarchy) == 2


def test_hierarchy_cascades_and_returns_the_final_eviction():
    hierarchy = MemoryHierarchy(
        [
            MemoryTier("gpu", capacity_blocks=1, latency_us=1.0),
            MemoryTier("cpu", capacity_blocks=1, latency_us=20.0),
            MemoryTier("nvme", capacity_blocks=1, latency_us=200.0),
        ]
    )

    assert hierarchy.place(make_block(0), GPU) is None
    assert hierarchy.place(make_block(1), GPU) is None
    assert hierarchy.place(make_block(2), GPU) is None

    assert hierarchy.locate(2) == GPU
    assert hierarchy.locate(1) == CPU
    assert hierarchy.locate(0) == NVME

    lost = hierarchy.place(make_block(3), GPU)

    assert lost is not None and lost.block_id == 0
    assert not hierarchy.is_cached(0)
    assert hierarchy.locate(3) == GPU
    assert hierarchy.locate(2) == CPU
    assert hierarchy.locate(1) == NVME
