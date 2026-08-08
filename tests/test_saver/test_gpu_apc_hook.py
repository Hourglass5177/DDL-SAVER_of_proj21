"""Focused tests for the bounded GPU APC policy adapter."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading.policy import (
    PolicySignals,
    SAVERAdvisoryCachePolicy,
    SAVERGPUAPCHook,
    SAVERPolicyCoordinator,
    Tier,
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


def test_lru_policy_leaves_gpu_victim_choice_to_native_lru() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")

    plan, handles, reason, _candidate_classes = coordinator.select_gpu_eviction(
        ((0, _key(3)),),
        (0,),
        signals=PolicySignals(Tier.GPU, 1.0, 1),
    )

    assert plan is None
    assert handles == ()
    assert reason == "gpu_apc_native_lru"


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


def test_vllm_pool_bypasses_hook_for_more_than_64_new_blocks() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0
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

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            del request_id, candidates, native_victim_handles, required
            self.victim_calls += 1
            return None

        def close_victims(self, token, applied):
            del token, applied

        def close_native_victims(self, request_id, selected, applied):
            self.native_closures.append((request_id, tuple(selected), tuple(applied)))

    pool = BlockPool(num_gpu_blocks=70, enable_caching=True, hash_block_size=16)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(65, "large-owner")

    assert len(allocated) == 65
    assert hook.victim_calls == 0
    assert hook.native_closures == [("large-owner", (), ())]


def test_vllm_pool_blank_queue_head_skips_gpu_selector_window() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            del request_id, candidates, native_victim_handles, required
            self.victim_calls += 1
            return None

        def close_native_victims(self, request_id, selected, applied):
            del request_id, selected, applied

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


def test_vllm_pool_mixed_window_allocates_blanks_without_evicting_cached_head() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0
            self.native_closures = 0

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            del request_id, candidates, native_victim_handles, required
            self.victim_calls += 1
            return None

        def close_native_victims(self, request_id, selected, applied):
            del request_id, selected, applied
            self.native_closures += 1

    class RecordingMetrics:
        def __init__(self) -> None:
            self.allocated = []

        def on_block_allocated(self, block):
            self.allocated.append(block)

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

    assert allocated == blocks[1:3]
    assert hook.victim_calls == 0
    assert hook.native_closures == 0
    assert pool.get_num_free_blocks() == free_before - 2
    assert tuple(block.ref_cnt for block in allocated) == (1, 1)
    assert blocks[0].ref_cnt == 0
    assert blocks[0].block_hash == cached_key
    assert pool.cached_block_hash_to_block.get_one_block(cached_key) is blocks[0]
    assert metrics.allocated == allocated


def test_vllm_pool_reports_native_boundary_before_using_later_blanks() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.selection = None

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            self.selection = (
                request_id,
                tuple(candidates),
                tuple(native_victim_handles),
                required,
            )
            return "selection", (0,)

        def close_victims(self, token, applied):
            del token, applied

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

    assert allocated == [blocks[3], blocks[4], blocks[0]]
    assert hook.selection == (
        "mixed-boundary-owner",
        ((0, keys[0]), (1, keys[1]), (2, keys[2])),
        (0, 1, 2),
        1,
    )


def test_gpu_apc_replaces_an_unbacked_native_victim_with_recoverable_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    unbacked, cpu_ready = _key(4), _key(5)
    coordinator.mark_cpu_resident(cpu_ready, True)

    coordinator.begin_request("single-owner")
    selected = hook.select_victims(
        "single-owner",
        ((7, unbacked), (8, cpu_ready)),
        (7,),
        1,
    )

    assert selected is not None
    _token, handles = selected
    assert handles == (8,)


def test_gpu_apc_keeps_native_lru_when_it_loses_no_unique_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    native, alternate = _key(6), _key(7)
    coordinator.mark_cpu_resident(native, True)
    coordinator.mark_cpu_resident(alternate, True)
    coordinator.begin_request("no-loss-owner")

    assert (
        SAVERGPUAPCHook(coordinator).select_victims(
            "no-loss-owner",
            ((0, native), (1, alternate)),
            (0,),
            1,
        )
        is None
    )


def test_gpu_apc_requires_enough_complete_recoverable_groups() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    unbacked = (_key(8, 0), _key(8, 1))
    incomplete_ready = _key(9, 0)
    coordinator.mark_cpu_resident(incomplete_ready, True)
    coordinator.begin_request("insufficient-owner")
    assert coordinator.gpu_eviction_engine is not None

    with patch.object(
        coordinator.gpu_eviction_engine,
        "select_victims",
        wraps=coordinator.gpu_eviction_engine.select_victims,
    ) as select_victims:
        selected = SAVERGPUAPCHook(coordinator).select_victims(
            "insufficient-owner",
            ((0, unbacked[0]), (1, unbacked[1]), (2, incomplete_ready)),
            (0, 1),
            2,
        )

    assert selected is None
    assert select_victims.call_count == 0


def test_gpu_apc_multi_group_cannot_take_over_single_physical_victim() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    unbacked = (_key(18, 0), _key(18, 1))
    cpu_ready = (_key(19, 0), _key(19, 1))
    for key in cpu_ready:
        coordinator.mark_cpu_resident(key, True)
    coordinator.begin_request("single-physical-owner")

    selected = SAVERGPUAPCHook(coordinator).select_victims(
        "single-physical-owner",
        (
            (0, unbacked[0]),
            (1, unbacked[1]),
            (2, cpu_ready[0]),
            (3, cpu_ready[1]),
        ),
        (0,),
        1,
    )

    assert selected is None


def test_gpu_apc_selection_is_bounded_to_oldest_64_candidates() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    candidates = tuple((index, _key(10 + index)) for index in range(65))
    for _handle, key in candidates[1:64]:
        coordinator.mark_cpu_resident(key, True)

    coordinator.begin_request("window-owner")
    selected = hook.select_victims("window-owner", candidates, (0,), 1)

    assert selected is not None
    _token, handles = selected
    assert handles == (1,)


def test_gpu_apc_falls_back_when_required_units_exceed_64_window() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    candidates = tuple((index, _key(80 + index)) for index in range(65))

    coordinator.begin_request("oversized-owner")
    assert (
        hook.select_victims(
            "oversized-owner",
            candidates,
            tuple(range(65)),
            65,
        )
        is None
    )


def test_gpu_apc_active_takeover_ranks_all_backing_tiers_globally_once() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    unbacked, ssd_ready, cpu_ready = (_key(140), _key(141), _key(142))
    coordinator.observe_ssd_resident(ssd_ready)
    coordinator.mark_cpu_resident(cpu_ready, True)
    coordinator.begin_request("tier-owner")

    assert coordinator.gpu_eviction_engine is not None
    with (
        patch.object(
            coordinator,
            "gpu_backing_class",
            wraps=coordinator.gpu_backing_class,
        ) as backing_class,
        patch.object(
            coordinator.gpu_eviction_engine,
            "select_victims",
            wraps=coordinator.gpu_eviction_engine.select_victims,
        ) as select_victims,
    ):
        selected = hook.select_victims(
            "tier-owner",
            ((0, unbacked), (1, ssd_ready), (2, cpu_ready)),
            (0,),
            2,
        )

    assert selected is not None
    plan, handles = selected
    assert handles == (1, 2)
    assert plan.selected_backing_classes == ("ssd_ready", "cpu_ready")
    assert plan.native_union_loss_blocks == 1
    assert backing_class.call_count == 3
    assert select_victims.call_count == 1
    assert len(select_victims.call_args.args[0]) == 2


def test_gpu_apc_cross_tier_engine_fallback_returns_native_lru() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=1,
    )
    hook = SAVERGPUAPCHook(coordinator)
    unbacked, ssd_ready, cpu_ready = (_key(144), _key(145), _key(146))
    coordinator.observe_ssd_resident(ssd_ready)
    coordinator.mark_cpu_resident(cpu_ready, True)
    coordinator.begin_request("fallback-owner")

    assert (
        hook.select_victims(
            "fallback-owner",
            ((0, unbacked), (1, ssd_ready), (2, cpu_ready)),
            (0,),
            2,
        )
        is None
    )


def test_cpu_eviction_removes_ready_block_ownership() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    key = _key(143)
    coordinator.track_cpu_block(key, SimpleNamespace(is_ready=True))

    coordinator.record_eviction(key)

    assert key not in coordinator._cpu_blocks
    assert coordinator.cpu_is_ready(key) is False


def test_gpu_apc_projects_only_complete_kv_groups_into_global_ranking() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    unbacked = (_key(150, 0), _key(150, 1))
    cpu_ready = (_key(151, 0), _key(151, 1))
    incomplete = _key(152, 0)
    for key in (*cpu_ready, incomplete):
        coordinator.mark_cpu_resident(key, True)
    coordinator.begin_request("group-owner")

    selected = hook.select_victims(
        "group-owner",
        (
            (0, unbacked[0]),
            (1, unbacked[1]),
            (2, incomplete),
            (3, cpu_ready[0]),
            (4, cpu_ready[1]),
        ),
        (0, 1),
        2,
    )

    assert selected is not None
    plan, handles = selected
    assert handles == (3, 4)
    assert plan.selected_backing_classes == ("cpu_ready", "cpu_ready")


def test_gpu_apc_counts_partial_native_group_as_union_loss() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    unbacked = (_key(147, 0), _key(147, 1))
    cpu_ready = (_key(148, 0), _key(148, 1))
    incomplete_native = _key(149, 0)
    for key in cpu_ready:
        coordinator.mark_cpu_resident(key, True)
    coordinator.observe_ssd_resident(incomplete_native)
    coordinator.begin_request("partial-native-owner")

    selected = SAVERGPUAPCHook(coordinator).select_victims(
        "partial-native-owner",
        (
            (0, unbacked[0]),
            (1, unbacked[1]),
            (2, cpu_ready[0]),
            (3, cpu_ready[1]),
            (4, incomplete_native),
        ),
        (0, 4),
        2,
    )

    assert selected is not None
    plan, handles = selected
    assert handles == (2, 3)
    assert plan.native_union_loss_blocks == 1
    assert plan.union_gain_blocks == 1


def test_gpu_apc_counts_incomplete_window_native_member_as_union_loss() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    incomplete_unbacked = _key(168, 0)
    cpu_ready = (_key(169, 0), _key(169, 1))
    incomplete_ssd_ready = _key(170, 0)
    for key in cpu_ready:
        coordinator.mark_cpu_resident(key, True)
    coordinator.observe_ssd_resident(incomplete_ssd_ready)
    coordinator.begin_request("incomplete-native-owner")

    selected = SAVERGPUAPCHook(coordinator).select_victims(
        "incomplete-native-owner",
        (
            (0, incomplete_unbacked),
            (1, cpu_ready[0]),
            (2, cpu_ready[1]),
            (3, incomplete_ssd_ready),
        ),
        (0, 3),
        2,
    )

    assert selected is not None
    plan, handles = selected
    assert handles == (1, 2)
    assert plan.native_union_loss_blocks == 1
    assert plan.union_gain_blocks == 1


def test_gpu_apc_accepts_complete_mixed_lower_tier_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    unbacked = (_key(166, 0), _key(166, 1))
    mixed = (_key(167, 0), _key(167, 1))
    coordinator.mark_cpu_resident(mixed[0], True)
    coordinator.observe_ssd_resident(mixed[1])
    coordinator.begin_request("mixed-ready-owner")

    selected = SAVERGPUAPCHook(coordinator).select_victims(
        "mixed-ready-owner",
        (
            (0, unbacked[0]),
            (1, unbacked[1]),
            (2, mixed[0]),
            (3, mixed[1]),
        ),
        (0, 1),
        2,
    )

    assert selected is not None
    plan, handles = selected
    assert handles == (2, 3)
    assert plan.selected_group_backing_classes == ("mixed_ready",)

    SAVERGPUAPCHook(coordinator).close_victims(plan, mixed)
    assert coordinator.urgent_backing_keys() == (mixed[0],)


def test_gpu_apc_does_not_treat_pending_cpu_or_ssd_as_ready() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=1,
    )
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    cpu_pending, ssd_pending = _key(153), _key(154)
    block = BlockStatus(0)
    policy.insert(cpu_pending, block)
    coordinator.mark_ssd_pending(ssd_pending)

    assert coordinator.gpu_backing_class((cpu_pending,)) == "unbacked"
    assert coordinator.gpu_backing_class((ssd_pending,)) == "unbacked"

    block.ref_cnt = 0
    assert coordinator.gpu_backing_class((cpu_pending,)) == "cpu_ready"


def test_gpu_apc_victim_records_absolute_logical_positions() -> None:
    class RecordingMetrics:
        def __init__(self) -> None:
            self.events = []

        def record(self, event, **fields):
            self.events.append((event, fields))

    metrics = RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        metrics=metrics,
        expected_kv_groups=1,
    )
    hook = SAVERGPUAPCHook(coordinator)
    _activate_ghost_evidence(coordinator)
    key = _key(155)
    assert hook.admit("position-owner", ((7, key),)) == (True,)
    hook.stage_new_blocks("position-owner", ((7, key),))
    hook.close_admission("position-owner", (key,), ())
    coordinator.mark_cpu_resident(key, True)
    native = _key(156)

    selected = hook.select_victims(
        "position-owner",
        ((3, native), (4, key)),
        (3,),
        1,
    )

    assert selected is not None
    event, fields = metrics.events[-1]
    assert event == "gpu_apc_victim_decision"
    assert fields["request_id"] == "position-owner"
    assert fields["selected_logical_positions"] == (7,)
    assert fields["position_basis"] == "absolute_prefix_block_index"
    assert fields["cpu_ready_selected_blocks"] == 1
    assert fields["native_union_loss_blocks"] == 1
    assert fields["selected_union_loss_blocks"] == 0
    assert fields["union_gain_blocks"] == 1


def test_gpu_apc_feedback_requires_exact_selected_to_applied_closure() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    key = _key(160)
    native = _key(161)
    coordinator.mark_cpu_resident(key, True)
    coordinator.begin_request("closure-owner")
    selected = hook.select_victims(
        "closure-owner",
        ((8, native), (9, key)),
        (8,),
        1,
    )
    assert selected is not None
    token, _handles = selected

    hook.close_victims(token, ())
    assert coordinator.gpu_eviction_engine is not None
    assert coordinator.gpu_eviction_engine.state_summary()["ghost"]["count"] == 0

    hook.close_victims(token, (key,))
    assert coordinator.gpu_eviction_engine.state_summary()["ghost"]["count"] == 1


def test_gpu_apc_exact_cpu_group_closure_requests_ssd_backing() -> None:
    class RecordingMetrics:
        def __init__(self) -> None:
            self.events = []

        def record(self, event, **fields):
            self.events.append((event, fields))

    metrics = RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        metrics=metrics,
        expected_kv_groups=2,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    unbacked = (_key(162, 0), _key(162, 1))
    cpu_ready = (_key(163, 0), _key(163, 1))
    for key in cpu_ready:
        coordinator.mark_cpu_resident(key, True)
    coordinator.begin_request("backing-owner")
    selected = hook.select_victims(
        "backing-owner",
        (
            (0, unbacked[0]),
            (1, unbacked[1]),
            (2, cpu_ready[0]),
            (3, cpu_ready[1]),
        ),
        (0, 1),
        2,
    )
    assert selected is not None
    plan, _handles = selected

    hook.close_victims(plan, cpu_ready[:1])
    assert coordinator.urgent_backing_keys() == ()

    hook.close_victims(plan, cpu_ready)
    assert coordinator.urgent_backing_keys() == cpu_ready
    event, fields = metrics.events[-1]
    assert event == "gpu_apc_victim_applied"
    assert fields["success"] is True
    assert fields["demoted_blocks"] == 0
    assert fields["backed_evicted_blocks"] == 2
    assert fields["backing_requested_blocks"] == 2
    assert fields["union_loss_blocks"] == 0
    assert fields["union_gain_blocks"] == 1


def test_gpu_apc_ssd_ready_group_closure_does_not_request_backing() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    unbacked, ssd_ready = _key(164), _key(165)
    coordinator.observe_ssd_resident(ssd_ready)
    coordinator.mark_cpu_resident(ssd_ready, True)
    coordinator.begin_request("ssd-ready-owner")
    selected = hook.select_victims(
        "ssd-ready-owner",
        ((0, unbacked), (1, ssd_ready)),
        (0,),
        1,
    )
    assert selected is not None
    plan, handles = selected
    assert handles == (1,)
    assert plan.selected_group_backing_classes == ("ssd_ready",)

    hook.close_victims(plan, (ssd_ready,))
    assert coordinator.urgent_backing_keys() == ()


def test_gpu_state_parity_tracks_admission_and_applied_victim() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    hook = SAVERGPUAPCHook(coordinator)
    kept, victim = _key(200), _key(201)
    assert hook.admit("parity", [(0, kept), (1, victim)]) == (True, True)
    hook.stage_new_blocks("parity", ((0, kept), (1, victim)))
    hook.close_admission("parity", (kept, victim), ())
    assert coordinator.snapshot(kept).gpu_resident is True
    assert coordinator.snapshot(victim).gpu_resident is True

    _activate_ghost_evidence(coordinator)
    native = _key(202)
    coordinator.mark_cpu_resident(victim, True)
    selected = hook.select_victims(
        "parity",
        ((3, native), (4, victim)),
        (3,),
        1,
    )
    assert selected is not None
    token, _handles = selected
    hook.close_victims(token, (victim,))

    assert coordinator.snapshot(kept).gpu_resident is True
    assert coordinator.snapshot(victim).gpu_resident is False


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
    selected = hook.select_victims(
        "evict-owner",
        ((0, native), (1, victim)),
        (0,),
        1,
    )
    assert selected is not None
    plan, _handles = selected
    hook.close_victims(plan, (victim,))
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


def test_gpu_victim_uses_request_generation_not_latest_generation() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    coordinator.begin_request("owner-a")
    owner_a_generation = coordinator._chain_generations["owner-a"]
    coordinator.begin_request("owner-b")
    native = _key(221)
    selected_key = _key(220)
    coordinator.mark_cpu_resident(selected_key, True)

    selected = hook.select_victims(
        "owner-a",
        ((3, native), (4, selected_key)),
        (3,),
        1,
    )

    assert selected is not None
    token, _handles = selected
    assert token.generation == owner_a_generation
    assert token.generation != coordinator._chain_generations["owner-b"]


def test_large_native_lru_closes_exact_selected_and_applied_keys() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.victim_calls = 0
            self.native_closures = []

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            del request_id, candidates, native_victim_handles, required
            self.victim_calls += 1
            return None

        def close_native_victims(self, request_id, selected, applied):
            self.native_closures.append((request_id, tuple(selected), tuple(applied)))

    pool = BlockPool(num_gpu_blocks=71, enable_caching=True, hash_block_size=16)
    cached = pool.get_new_blocks(70)
    keys = tuple(_key(index + 1) for index in range(70))
    for block, key in zip(cached, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(cached)
    original_order = tuple(
        block.block_id for block in pool.free_block_queue.get_all_free_blocks()
    )
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(65, "native-owner")

    assert tuple(block.block_id for block in allocated) == original_order[:65]
    assert hook.victim_calls == 0
    assert hook.native_closures == [
        ("native-owner", keys[:65], keys[:65])
    ]


def test_vllm_pool_passes_request_owner_to_custom_victim() -> None:
    class RecordingHook:
        admission_enabled = False

        def __init__(self) -> None:
            self.selection = None
            self.closure = None

        def select_victims(
            self, request_id, candidates, native_victim_handles, required
        ):
            self.selection = (
                request_id,
                tuple(candidates),
                tuple(native_victim_handles),
                required,
            )
            return "selection", (0,)

        def close_victims(self, token, applied):
            self.closure = (token, tuple(applied))

    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    cached = pool.get_new_blocks(2)
    keys = (_key(225), _key(226))
    for block, key in zip(cached, keys):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(cached)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(1, "custom-owner")

    assert allocated == [cached[0]]
    assert hook.selection == (
        "custom-owner",
        ((0, keys[0]), (1, keys[1])),
        (0,),
        1,
    )
    assert hook.closure == ("selection", (keys[0],))


def test_gpu_eviction_feedback_does_not_train_cpu_engine() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    assert coordinator.eviction_engine is not None
    hook = SAVERGPUAPCHook(coordinator)
    coordinator.begin_request("gpu-only-owner")
    cpu_before = coordinator.eviction_engine.state_summary()
    assert coordinator.gpu_eviction_engine is not None
    gpu_before = coordinator.gpu_eviction_engine.state_summary()
    key = _key(230)
    native = _key(231)
    coordinator.mark_cpu_resident(key, True)
    selected = hook.select_victims(
        "gpu-only-owner",
        ((7, native), (8, key)),
        (7,),
        1,
    )
    assert selected is not None
    token, _handles = selected

    hook.close_victims(token, (key,))
    hook.finish_request("gpu-only-owner", commit_allowed=True)

    assert coordinator.eviction_engine.state_summary() == cpu_before
    gpu_after = coordinator.gpu_eviction_engine.state_summary()
    assert gpu_after["ghost"]["count"] == gpu_before["ghost"]["count"] + 1
