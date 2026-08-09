"""Focused tests for the dormant generic vLLM GPU APC hook."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


class _VictimHook:
    admission_enabled = False

    def __init__(self) -> None:
        self.prepared = []
        self.closed = []

    def prepare_native_victims(self, request_id, candidates, native):
        token = f"token-{request_id}"
        self.prepared.append(
            (request_id, tuple(candidates), tuple(native), token)
        )
        return token

    def close_native_victims(
        self, request_id, token, selected, applied
    ) -> None:
        self.closed.append(
            (request_id, token, tuple(selected), tuple(applied))
        )


class _FailVictimHook:
    admission_enabled = False

    def prepare_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path called the dormant hook")

    def close_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path closed the dormant hook")


def test_no_hook_uses_native_path_before_window_allocation() -> None:
    source = inspect.getsource(BlockPool.get_new_blocks)
    assert source.index("if hook is None") < source.index("candidates:")

    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    allocated = pool.get_new_blocks(3)
    pool.free_blocks(tuple(reversed(allocated)))

    assert [block.block_id for block in pool.free_block_queue.get_all_free_blocks()] == [
        3,
        2,
        1,
    ]
    assert pool.get_new_blocks(1)[0].block_id == 3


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
    assert allocated == blocks[:3]
    assert hook.prepared == [
        ("bounded-owner", observed, observed, "token-bounded-owner")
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
    assert hook.staged == ("admission-owner", ((0, keys[0]),))
    assert tuple(block.block_hash for block in blocks) == (keys[0], None)


def test_hit_access_is_staged_then_completed_explicitly() -> None:
    class AccessHook:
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


def _release_manager(keys, refs):
    manager = object.__new__(CPUPrimaryTierOffloadingManager)
    manager._policy = LRUCachePolicy(len(keys))
    manager._free_list = []
    manager.events = []
    manager.medium = None
    for block_id, (key, ref_cnt) in enumerate(zip(keys, refs)):
        block = BlockStatus(block_id)
        block.ref_cnt = ref_cnt
        manager._policy.insert(key, block)
    return manager


def test_vllm_release_ready_blocks_is_atomic_and_returns_slots():
    keys = (_key(60), _key(61))
    manager = _release_manager(keys, (0, 0))

    released = manager.release_ready_blocks(keys)

    assert released == 2
    assert [manager._policy.get(key) for key in keys] == [None, None]
    assert manager._free_list == [0, 1]


def test_vllm_release_ready_blocks_keeps_group_when_one_source_is_active():
    keys = (_key(62), _key(63))
    manager = _release_manager(keys, (0, 1))

    released = manager.release_ready_blocks(keys)

    assert released == 0
    assert [manager._policy.get(key).block_id for key in keys] == [0, 1]
    assert manager._free_list == []
