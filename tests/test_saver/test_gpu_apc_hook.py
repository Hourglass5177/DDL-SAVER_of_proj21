"""Focused tests for the bounded GPU APC policy adapter."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERGPUAPCHook,
    SAVERPolicyCoordinator,
)
from src.saver.engine.chain_survival import ChainSurvivalEvictionGroup


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _activate_ghost_evidence(coordinator: SAVERPolicyCoordinator) -> None:
    """Commit one exact eviction/reuse pair so chain takeover is active."""

    engine = coordinator.gpu_eviction_engine
    assert engine is not None
    request_id = "gpu-apc-evidence"
    coordinator.begin_request(request_id)
    generation = coordinator._chain_generations[request_id]
    content = coordinator.content_id(_key(250))
    evicted = tuple(
        f"gpu-apc-evicted-{group}".encode()
        for group in range(coordinator.expected_kv_groups)
    )
    engine.stage_access(generation, content, 0, coordinator.expected_kv_groups)
    group = ChainSurvivalEvictionGroup(
        content,
        evicted,
        coordinator.expected_kv_groups,
        coordinator.expected_kv_groups,
        tuple(range(coordinator.expected_kv_groups)),
    )
    assert engine.close_eviction_decision(
        generation,
        (group,),
        evicted,
        selected_physical_keys=evicted,
    ) == 1
    assert engine.complete_access(generation, content, reused=False) is True
    assert engine.finish_chain(generation, commit_allowed=True) is True


def test_gpu_admission_keeps_complete_blocks_without_changing_cpu_frontier() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        store_admission_mode="adaptive",
        store_probation_tokens=32,
        store_frontier_growth_factor=2,
    )
    hook = SAVERGPUAPCHook(coordinator)
    keys = (_key(1), _key(2))

    first = hook.admit("first", [(0, keys[0]), (2, keys[1])])
    assert first == (True, True)
    hook.stage_new_blocks("first", ((0, keys[0]), (2, keys[1])))
    cpu_first = coordinator.decide_store_prefix(keys)
    assert (cpu_first[keys[0]].admit, cpu_first[keys[1]].admit) == (True, False)
    hook.close_admission("first", keys, ())
    assert coordinator.snapshot(keys[0]).gpu_resident is True
    assert coordinator.snapshot(keys[1]).gpu_resident is True
    coordinator.finish_request("first")

    second = hook.admit("second", [(0, keys[0]), (2, keys[1])])
    assert second == (True, True)
    hook.stage_new_blocks("second", ((0, keys[0]), (2, keys[1])))
    cpu_second = coordinator.decide_store_prefix(keys)
    assert (cpu_second[keys[0]].admit, cpu_second[keys[1]].admit) == (True, True)


def test_vllm_pool_skips_static_disabled_admission_fast_path() -> None:
    class DisabledAdmissionHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.staged = []

        def admit(self, request_id, candidates):
            del request_id, candidates
            raise AssertionError("disabled admission must not run")

        def close_admission(self, request_id, admitted, bypassed):
            del request_id, admitted, bypassed
            raise AssertionError("disabled admission must not close")

        def stage_new_blocks(self, request_id, candidates):
            self.staged.append((request_id, tuple(candidates)))

    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    block_hashes = (bytes([40]) * 16, bytes([41]) * 16)
    keys = (_key(40), _key(41))
    hook = DisabledAdmissionHook()
    pool.set_gpu_apc_hook(hook)
    request = SimpleNamespace(
        request_id="disabled-owner", block_hashes=block_hashes
    )

    with patch(
        "vllm.v1.core.block_pool.make_block_hash_with_group_id",
        side_effect=lambda block_hash, group_id: block_hash
        + group_id.to_bytes(4, "big"),
    ) as make_key:
        pool.cache_full_blocks(request, blocks, 0, 2, 16, 0)

    assert make_key.call_count == 2
    assert tuple(block.block_hash for block in blocks) == keys
    assert hook.staged == [("disabled-owner", ((0, keys[0]), (1, keys[1])))]


def test_vllm_pool_retains_enabled_selective_admission_hook() -> None:
    class SelectiveAdmissionHook:
        admission_enabled = True

        def __init__(self) -> None:
            self.candidates = ()
            self.closure = None
            self.staged = []

        def admit(self, request_id, candidates):
            self.candidates = (request_id, tuple(candidates))
            return True, False

        def close_admission(self, request_id, admitted, bypassed):
            self.closure = (request_id, tuple(admitted), tuple(bypassed))

        def stage_new_blocks(self, request_id, candidates):
            self.staged.append((request_id, tuple(candidates)))

    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    block_hashes = (bytes([42]) * 16, bytes([43]) * 16)
    keys = (_key(42), _key(43))
    hook = SelectiveAdmissionHook()
    pool.set_gpu_apc_hook(hook)
    request = SimpleNamespace(
        request_id="selective-owner", block_hashes=block_hashes
    )

    with patch(
        "vllm.v1.core.block_pool.make_block_hash_with_group_id",
        side_effect=lambda block_hash, group_id: block_hash
        + group_id.to_bytes(4, "big"),
    ) as make_key:
        pool.cache_full_blocks(request, blocks, 0, 2, 16, 0)

    assert make_key.call_count == 4
    assert hook.candidates == (
        "selective-owner",
        ((0, keys[0]), (1, keys[1])),
    )
    assert hook.closure == ("selective-owner", (keys[0],), (keys[1],))
    assert hook.staged == [("selective-owner", ((0, keys[0]),))]
    assert tuple(block.block_hash for block in blocks) == (keys[0], None)




def test_no_gpu_hook_keeps_native_lru_free_queue_order() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    allocated = pool.get_new_blocks(3)
    pool.free_blocks(tuple(reversed(allocated)))

    assert [block.block_id for block in pool.free_block_queue.get_all_free_blocks()] == [
        3,
        2,
        1,
    ]
    assert pool.get_new_blocks(1)[0].block_id == 3


def test_vllm_pool_bypasses_preforward_for_more_than_64_new_blocks() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.prepare_calls = []
            self.native_closures = []

        def admit(self, request_id, candidates):
            del request_id, candidates
            raise AssertionError("admission is not part of this allocation")

        def close_admission(self, request_id, admitted, bypassed):
            del request_id, admitted, bypassed

        def stage_hits(self, request_id, candidates):
            del request_id, candidates

        def complete_access(self, request_id, completed_blocks):
            del request_id, completed_blocks

        def prepare_native_victims(
            self, request_id, candidates, native, *, eligible
        ):
            self.prepare_calls.append(
                (request_id, tuple(candidates), tuple(native), eligible)
            )
            return ()

        def close_native_victims(self, request_id, token, selected, applied):
            self.native_closures.append(
                (request_id, token, tuple(selected), tuple(applied))
            )

    pool = BlockPool(num_gpu_blocks=70, enable_caching=True, hash_block_size=16)
    cached = pool.get_new_blocks(65)
    cached_keys = tuple(_key(index + 1) for index in range(65))
    for block, key in zip(cached, cached_keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(cached, prepend=True)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(65, "large-owner")

    assert len(allocated) == 65
    native = tuple(
        (-1, block.block_id, key) for block, key in zip(cached, cached_keys)
    )
    assert hook.prepare_calls == [("large-owner", (), native, False)]
    assert hook.native_closures == [
        ("large-owner", (), native, native)
    ]


def test_vllm_pool_blank_native_batch_does_not_scan_counterfactual_window() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0

        def prepare_native_victims(
            self, request_id, candidates, native, *, eligible
        ):
            assert eligible is True
            del request_id, candidates, native
            self.victim_calls += 1
            return ()

        def close_native_victims(self, request_id, token, selected, applied):
            del request_id, token, selected, applied

    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    cached_key = _key(44)
    blocks[2].block_hash = cached_key
    pool.cached_block_hash_to_block.insert(cached_key, blocks[2])
    pool.free_blocks(blocks)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)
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
    assert hook.victim_calls == 0
    assert blocks[2].block_id not in inspected_blocks


def test_vllm_pool_cached_head_keeps_native_order_and_closes_victim() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0
            self.native_closures = 0

        def prepare_native_victims(
            self, request_id, candidates, native, *, eligible
        ):
            assert eligible is True
            del request_id, candidates, native
            self.victim_calls += 1
            return ()

        def close_native_victims(self, request_id, token, selected, applied):
            del request_id, token, selected, applied
            self.native_closures += 1

    class RecordingMetrics:
        def __init__(self) -> None:
            self.allocated = []

        def on_block_allocated(self, block):
            self.allocated.append(block)

        def on_block_evicted(self, block):
            del block

    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    cached_key = _key(45)
    blocks[0].block_hash = cached_key
    pool.cached_block_hash_to_block.insert(cached_key, blocks[0])
    pool.free_blocks(blocks, prepend=True)
    hook = RecordingHook()
    metrics = RecordingMetrics()
    pool.set_gpu_apc_hook(hook)
    pool.metrics_collector = metrics
    free_before = pool.get_num_free_blocks()

    allocated = pool.get_new_blocks(2, "mixed-owner")

    assert allocated == blocks[:2]
    assert hook.victim_calls == 1
    assert hook.native_closures == 1
    assert pool.get_num_free_blocks() == free_before - 2
    assert tuple(block.ref_cnt for block in allocated) == (1, 1)
    assert blocks[0].ref_cnt == 1
    assert blocks[0].block_hash is None
    assert pool.cached_block_hash_to_block.get_one_block(cached_key) is None
    assert metrics.allocated == allocated


def test_vllm_pool_reports_native_boundary_before_using_later_blanks() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.selection = None

        def prepare_native_victims(
            self, request_id, candidates, native, *, eligible
        ):
            assert eligible is True
            self.selection = (
                request_id,
                tuple(candidates),
                tuple(native),
            )
            return "selection"

        def close_native_victims(self, request_id, token, selected, applied):
            del request_id, token, selected, applied

    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(5)
    keys = (_key(46), _key(47), _key(48))
    for block, key in zip(blocks[:3], keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(3, "mixed-boundary-owner")

    assert allocated == blocks[:3]
    assert hook.selection == (
        "mixed-boundary-owner",
        (
            (0, blocks[0].block_id, keys[0]),
            (1, blocks[1].block_id, keys[1]),
            (2, blocks[2].block_id, keys[2]),
        ),
        (
            (0, blocks[0].block_id, keys[0]),
            (1, blocks[1].block_id, keys[1]),
            (2, blocks[2].block_id, keys[2]),
        ),
    )


















def test_cpu_eviction_removes_ready_block_ownership() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    key = _key(143)
    coordinator.track_cpu_block(key, SimpleNamespace(is_ready=True))

    coordinator.record_eviction(key)

    assert key not in coordinator._cpu_blocks
    assert coordinator.cpu_is_ready(key) is False






















def test_gpu_hit_is_staged_at_lookup_and_completed_explicitly() -> None:
    class RecordingHook:
        def __init__(self) -> None:
            self.staged = []
            self.completed = []

        def stage_hits(self, request_id, candidates):
            self.staged.append((request_id, tuple(candidates)))

        def complete_access(self, request_id, completed_blocks):
            self.completed.append((request_id, completed_blocks))

    hook = RecordingHook()
    blocks = (KVCacheBlock(1), KVCacheBlock(2))
    blocks[0].block_hash = _key(210)
    blocks[1].block_hash = _key(211)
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
        ("lookup-owner", ((0, _key(210)), (1, _key(211))))
    ]
    assert hook.completed == []

    manager.complete_gpu_apc_access("lookup-owner", 2)
    assert hook.completed == [("lookup-owner", 2)]


def test_gpu_materialized_block_recall_waits_for_completion() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    victim = _key(212)
    native = _key(214)
    coordinator.mark_cpu_resident(victim, True)
    coordinator.begin_request("evict-owner")
    token = hook.prepare_native_victims(
        "evict-owner",
        ((0, 41, victim), (1, 42, native)),
        ((0, 41, victim),),
        eligible=True,
    )
    hook.close_native_victims(
        "evict-owner",
        token,
        ((0, 41, victim),),
        ((0, 41, victim),),
    )
    assert coordinator.gpu_eviction_engine is not None
    before = coordinator.gpu_eviction_engine.state_summary()
    assert before["ghost"]["count"] == 1

    hook.stage_new_blocks("recall-owner", ((0, victim),))
    staged = coordinator.gpu_eviction_engine.state_summary()
    assert staged["ghost"] == before["ghost"]

    hook.complete_access("recall-owner", 1)
    completed = coordinator.gpu_eviction_engine.state_summary()
    assert completed["ghost"]["count"] == 0
    assert completed["ghost"]["successful_recall_count"] == 2


def test_gpu_materialized_block_abort_does_not_publish_metadata() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    hook = SAVERGPUAPCHook(coordinator)

    hook.stage_new_blocks("aborted-owner", ((0, _key(213)),))
    hook.finish_request("aborted-owner", commit_allowed=False)

    assert coordinator.gpu_eviction_engine is not None
    summary = coordinator.gpu_eviction_engine.state_summary()
    assert summary["content_metadata"]["count"] == 0
    assert summary["aborted_chain_count"] == 1


def test_gpu_access_completion_runs_after_confirmed_model_output() -> None:
    schedule_source = inspect.getsource(Scheduler.schedule)
    update_source = inspect.getsource(Scheduler.update_from_output)

    assert "complete_gpu_apc_access" not in schedule_source
    completion = update_source.index("complete_gpu_apc_access")
    assert update_source.index("request is None or request.is_finished()") < completion
    assert update_source.index("if scheduled_spec_token_ids and generated_token_ids") < (
        completion
    )

    external_source = inspect.getsource(Scheduler._update_waiting_for_remote_kv)
    external_cache = external_source.rindex("self.kv_cache_manager.cache_blocks")
    external_complete = external_source.rindex("complete_gpu_apc_access")
    assert external_cache < external_complete
