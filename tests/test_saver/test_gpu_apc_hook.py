"""Focused tests for the dormant generic vLLM GPU APC hook."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


class _VictimHook:
    admission_enabled = False
    victim_selection_enabled = True
    access_tracking_enabled = False

    def __init__(self, alternate_handles=None) -> None:
        self.alternate_handles = alternate_handles
        self.prepared = []
        self.closed = []

    def prepare_native_victims(self, request_id, candidates, native):
        token = f"token-{request_id}"
        self.prepared.append(
            (request_id, tuple(candidates), tuple(native), token)
        )
        return token, self.alternate_handles

    def close_native_victims(
        self, request_id, token, selected, applied
    ) -> None:
        self.closed.append(
            (request_id, token, tuple(selected), tuple(applied))
        )


class _FailVictimHook:
    admission_enabled = False
    victim_selection_enabled = True
    access_tracking_enabled = False

    def prepare_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path called the dormant hook")

    def close_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path closed the dormant hook")


class _DormantVictimHook(_FailVictimHook):
    victim_selection_enabled = False


class _TrackingHook(_VictimHook):
    victim_selection_enabled = False
    access_tracking_enabled = True


def test_native_residency_probe_tracks_duplicate_blocks_until_last_evict() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    key = _key(31)
    for block in blocks:
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)

    assert pool.is_gpu_apc_resident(key) is True
    pool.evict_blocks({blocks[0].block_id})
    assert pool.is_gpu_apc_resident(key) is True
    pool.evict_blocks({blocks[1].block_id})
    assert pool.is_gpu_apc_resident(key) is False


def test_native_residency_probe_tracks_explicit_evict_and_reset() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    evicted_key, reset_key = _key(32), _key(33)
    for block, key in zip(blocks, (evicted_key, reset_key)):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)

    pool.evict_blocks({blocks[0].block_id})
    assert pool.is_gpu_apc_resident(evicted_key) is False
    assert pool.is_gpu_apc_resident(reset_key) is True
    pool.free_blocks(blocks)
    assert pool.reset_prefix_cache() is True
    assert pool.is_gpu_apc_resident(reset_key) is False


def test_no_hook_uses_native_path_before_window_allocation() -> None:
    source = inspect.getsource(BlockPool.get_new_blocks)
    assert source.index("hook is None") < source.index("window:")
    assert source.index("not hook.victim_selection_enabled") < source.index(
        "window:"
    )

    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    allocated = pool.get_new_blocks(3)
    pool.free_blocks(tuple(reversed(allocated)))

    assert [block.block_id for block in pool.free_block_queue.get_all_free_blocks()] == [
        3,
        2,
        1,
    ]
    assert pool.get_new_blocks(1)[0].block_id == 3


def test_disabled_victim_selection_stays_on_native_path() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(3)
    keys = (_key(41), _key(42), _key(43))
    for block, key in zip(blocks, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    pool.set_gpu_apc_hook(_DormantVictimHook())

    allocated = pool.get_new_blocks(2, "disabled-owner")

    assert allocated == blocks[:2]
    assert all(block.block_hash is None for block in allocated)


def test_soft_retention_evicts_ordinary_lru_before_priority_blocks() -> None:
    pool = BlockPool(num_gpu_blocks=7, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(6)
    keys = tuple(_key(content) for content in range(80, 86))
    for block, key in zip(blocks, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.set_soft_retention(
        [blocks[0].block_id, blocks[1].block_id, blocks[2].block_id],
        [(9.0, 0), (1.0, 0), (5.0, 0)],
    )
    pool.free_blocks(blocks)

    allocated = pool.get_new_blocks(5, "soft-owner")

    assert allocated == [blocks[3], blocks[4], blocks[5], blocks[1], blocks[2]]
    assert pool.soft_retention_priorities == {blocks[0].block_id: (9.0, 0)}
    assert pool.get_num_free_blocks() == 1
    assert all(block.block_hash is None for block in allocated)


def test_soft_retention_equal_priority_uses_free_sequence() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(3)
    pool.set_soft_retention(
        [block.block_id for block in blocks],
        [(3.0, -2)] * 3,
    )
    pool.free_blocks([blocks[2], blocks[0], blocks[1]])

    assert pool.get_new_blocks(3) == [blocks[2], blocks[0], blocks[1]]
    assert pool.soft_retention_priorities == {}


def test_soft_retention_touch_leaves_allocator_and_refcount_owned_by_vllm() -> None:
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    pool.set_soft_retention([blocks[0].block_id], [(4.0, -1)])
    pool.free_blocks(blocks)

    pool.touch([blocks[0]])

    assert blocks[0].ref_cnt == 1
    assert pool.get_num_free_blocks() == 1
    pool.free_blocks([blocks[0]])
    assert blocks[0].ref_cnt == 0
    assert pool.get_num_free_blocks() == 2
    assert pool.get_new_blocks(2) == [blocks[1], blocks[0]]


def test_tracking_only_hook_closes_actual_native_eviction_without_ranking() -> None:
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    keys = (_key(90), _key(91))
    for block, key in zip(blocks, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks)
    hook = _TrackingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(1, "tracking-owner")

    candidate = (0, blocks[0].block_id, keys[0])
    assert allocated == [blocks[0]]
    assert hook.prepared == [
        ("tracking-owner", (candidate,), (0,), "token-tracking-owner")
    ]
    assert hook.closed == [
        (
            "tracking-owner",
            "token-tracking-owner",
            (candidate,),
            (candidate,),
        )
    ]


def test_bounded_hook_observes_native_owner_handle_block_id_key_and_closure() -> None:
    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    keys = (_key(45), _key(46), _key(47))
    for block, key in zip(blocks[:3], keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    hook = _VictimHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(3, "bounded-owner")

    observed = tuple(
        (index, block.block_id, key)
        for index, (block, key) in enumerate(zip(blocks[:3], keys))
    )
    candidates = observed + (
        (3, blocks[3].block_id, None),
        (4, pool.blocks[5].block_id, None),
    )
    assert allocated == blocks[:3]
    assert hook.prepared == [
        (
            "bounded-owner",
            candidates,
            (0, 1, 2),
            "token-bounded-owner",
        )
    ]
    assert hook.closed == [
        (
            "bounded-owner",
            "token-bounded-owner",
            observed,
            observed,
        )
    ]
    assert all(block.block_hash is None for block in allocated)


def test_hook_can_replace_native_victim_by_free_queue_handle() -> None:
    pool = BlockPool(num_gpu_blocks=7, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(5)
    keys = tuple(_key(content) for content in range(55, 60))
    for block, key in zip(blocks, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    hook = _VictimHook(alternate_handles=(0, 1, 4))
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(3, "alternate-owner")

    candidates = tuple(
        (index, block.block_id, key)
        for index, (block, key) in enumerate(zip(blocks, keys))
    ) + ((5, pool.blocks[6].block_id, None),)
    selected = (candidates[0], candidates[1], candidates[4])
    assert allocated == [blocks[0], blocks[1], blocks[4]]
    assert hook.prepared == [
        (
            "alternate-owner",
            candidates,
            (0, 1, 2),
            "token-alternate-owner",
        )
    ]
    assert hook.closed == [
        (
            "alternate-owner",
            "token-alternate-owner",
            selected,
            selected,
        )
    ]
    assert blocks[2].block_hash == keys[2]
    assert blocks[4].block_hash is None
    assert pool.free_block_queue.get_all_free_blocks() == [
        blocks[2],
        blocks[3],
        pool.blocks[6],
    ]


@pytest.mark.parametrize("handles", ((0, 0, 2), (-1, 1, 2), (0, 1, 9)))
def test_invalid_alternate_handles_leave_allocator_unchanged(handles) -> None:
    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    keys = tuple(_key(content) for content in range(70, 74))
    for block, key in zip(blocks, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    pool.set_gpu_apc_hook(_VictimHook(alternate_handles=handles))
    before_queue = tuple(pool.free_block_queue.get_all_free_blocks())
    before_refcounts = tuple(block.ref_cnt for block in pool.blocks)
    before_hashes = tuple(block.block_hash for block in pool.blocks)
    before_cache = tuple(
        pool.cached_block_hash_to_block.get_one_block(key) for key in keys
    )

    with pytest.raises(ValueError, match="invalid victim handles"):
        pool.get_new_blocks(3, "invalid-owner")

    assert tuple(pool.free_block_queue.get_all_free_blocks()) == before_queue
    assert tuple(block.ref_cnt for block in pool.blocks) == before_refcounts
    assert tuple(block.block_hash for block in pool.blocks) == before_hashes
    assert tuple(
        pool.cached_block_hash_to_block.get_one_block(key) for key in keys
    ) == before_cache


def test_blank_native_batch_does_not_call_or_scan_hook_window() -> None:
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    cached_key = _key(48)
    blocks[2].block_hash = cached_key
    pool.cached_block_hash_to_block.insert(cached_key, blocks[2])
    pool.free_blocks(blocks)
    pool.set_gpu_apc_hook(_FailVictimHook())
    inspected_blocks = []
    block_hash_property = KVCacheBlock.block_hash

    def record_block_hash(block):
        inspected_blocks.append(block.block_id)
        return block_hash_property.__get__(block)

    with patch.object(
        KVCacheBlock,
        "block_hash",
        property(record_block_hash, block_hash_property.fset),
    ):
        allocated = pool.get_new_blocks(2, "blank-owner")

    assert allocated == blocks[:2]
    assert blocks[2].block_id not in inspected_blocks


def test_more_than_64_blocks_stays_entirely_native() -> None:
    pool = BlockPool(num_gpu_blocks=70, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(65)
    for index, block in enumerate(blocks):
        key = _key(index + 1)
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    pool.set_gpu_apc_hook(_FailVictimHook())

    allocated = pool.get_new_blocks(65, "large-owner")

    assert allocated == blocks
    assert all(block.block_hash is None for block in allocated)


def test_selective_admission_hook_keeps_only_admitted_complete_block() -> None:
    class AdmissionHook:
        admission_enabled = True
        victim_selection_enabled = False
        access_tracking_enabled = False

        def __init__(self) -> None:
            self.candidates = None
            self.closed = None
            self.staged = None

        def admit(self, request_id, candidates):
            self.candidates = (request_id, tuple(candidates))
            return True, False

        def close_admission(self, request_id, admitted, bypassed):
            self.closed = (request_id, tuple(admitted), tuple(bypassed))

        def stage_new_blocks(self, request_id, candidates):
            self.staged = (request_id, tuple(candidates))

    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    block_hashes = (bytes([50]) * 16, bytes([51]) * 16)
    keys = (_key(50), _key(51))
    hook = AdmissionHook()
    pool.set_gpu_apc_hook(hook)
    request = SimpleNamespace(request_id="admission-owner", block_hashes=block_hashes)

    with patch(
        "vllm.v1.core.block_pool.make_block_hash_with_group_id",
        side_effect=lambda block_hash, group_id: block_hash
        + group_id.to_bytes(4, "big"),
    ):
        pool.cache_full_blocks(request, blocks, 0, 2, 16, 0)

    assert hook.candidates == (
        "admission-owner",
        ((0, keys[0]), (1, keys[1])),
    )
    assert hook.closed == ("admission-owner", (keys[0],), (keys[1],))
    assert hook.staged is None
    assert tuple(block.block_hash for block in blocks) == (keys[0], None)


def test_hit_access_is_staged_then_completed_explicitly() -> None:
    class AccessHook:
        admission_enabled = False
        victim_selection_enabled = False
        access_tracking_enabled = True

        def __init__(self) -> None:
            self.staged = []
            self.completed = []

        def stage_hits(self, request_id, candidates):
            self.staged.append((request_id, tuple(candidates)))

        def complete_access(self, request_id, completed_blocks):
            self.completed.append((request_id, completed_blocks))

    hook = AccessHook()
    blocks = (KVCacheBlock(1), KVCacheBlock(2))
    blocks[0].block_hash = _key(52)
    blocks[1].block_hash = _key(53)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.enable_caching = True
    manager.log_stats = False
    manager.block_pool = SimpleNamespace(gpu_apc_hook=hook)
    manager.coordinator = SimpleNamespace(
        find_longest_cache_hit=lambda _hashes, _max_length: ((list(blocks),), 32)
    )
    manager.empty_kv_cache_blocks = KVCacheBlocks(((),))
    request = SimpleNamespace(
        request_id="lookup-owner",
        skip_reading_prefix_cache=False,
        num_tokens=33,
        block_hashes=(),
    )

    _computed, tokens = manager.get_computed_blocks(request)

    assert tokens == 32
    assert hook.staged == [
        ("lookup-owner", ((0, _key(52)), (1, _key(53))))
    ]
    assert hook.completed == []
    manager.complete_gpu_apc_access("lookup-owner", 2)
    assert hook.completed == [("lookup-owner", 2)]


def test_access_completion_runs_after_confirmed_model_output() -> None:
    schedule_source = inspect.getsource(Scheduler.schedule)
    update_source = inspect.getsource(Scheduler.update_from_output)
    assert "complete_gpu_apc_access" not in schedule_source
    completion = update_source.index("complete_gpu_apc_access")
    assert update_source.index("request is None or request.is_finished()") < completion
    assert update_source.index(
        "if scheduled_spec_token_ids and generated_token_ids"
    ) < completion

    external_source = inspect.getsource(Scheduler._update_waiting_for_remote_kv)
    assert external_source.rindex(
        "self.kv_cache_manager.cache_blocks"
    ) < external_source.rindex("complete_gpu_apc_access")
