"""Focused tests for the dormant generic vLLM GPU APC hook."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import ReqContext

from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


class _VictimHook:
    admission_enabled = False
    victim_selection_enabled = True
    victim_observation_enabled = False
    access_tracking_enabled = False
    prefix_closure_tracking_enabled = False

    def __init__(self, alternate_handles=None) -> None:
        self.alternate_handles = alternate_handles
        self.prepared = []
        self.closed = []
        self.censored = []
        self.evicted = []
        self.resets = []

    def censor_native_victims(
        self, request_id, candidate_count, reason
    ) -> None:
        self.censored.append((request_id, candidate_count, reason))

    def evict_gpu_apc(self, key) -> None:
        self.evicted.append(key)

    def begin_gpu_apc_reset(self) -> None:
        self.resets.append("begin")

    def complete_gpu_apc_reset(self) -> None:
        self.resets.append("complete")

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
    victim_observation_enabled = False
    access_tracking_enabled = False
    prefix_closure_tracking_enabled = False

    def censor_native_victims(self, *_args, **_kwargs):
        raise AssertionError("bounded native path unexpectedly censored")

    def evict_gpu_apc(self, _key) -> None:
        return None

    def begin_gpu_apc_reset(self) -> None:
        return None

    def complete_gpu_apc_reset(self) -> None:
        return None

    def prepare_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path called the dormant hook")

    def close_native_victims(self, *_args, **_kwargs):
        raise AssertionError("native fast path closed the dormant hook")


class _DormantVictimHook(_FailVictimHook):
    victim_selection_enabled = False


class _ObservationHook(_VictimHook):
    victim_selection_enabled = False
    victim_observation_enabled = True


def test_native_residency_probe_tracks_duplicate_blocks_until_last_evict() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    key = _key(31)
    for block in blocks:
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    hook = _VictimHook()
    pool.set_gpu_apc_hook(hook)

    assert pool.is_gpu_apc_resident(key) is True
    pool.evict_blocks({blocks[0].block_id})
    assert pool.is_gpu_apc_resident(key) is True
    assert hook.evicted == []
    pool.evict_blocks({blocks[1].block_id})
    assert pool.is_gpu_apc_resident(key) is False
    assert hook.evicted == [key]


def test_native_residency_probe_tracks_explicit_evict_and_reset() -> None:
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    evicted_key, reset_key = _key(32), _key(33)
    for block, key in zip(blocks, (evicted_key, reset_key)):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    hook = _VictimHook()
    pool.set_gpu_apc_hook(hook)

    pool.evict_blocks({blocks[0].block_id})
    assert pool.is_gpu_apc_resident(evicted_key) is False
    assert pool.is_gpu_apc_resident(reset_key) is True
    pool.free_blocks(blocks)
    assert pool.reset_prefix_cache() is True
    assert pool.is_gpu_apc_resident(reset_key) is False
    assert hook.evicted == [evicted_key]
    assert hook.resets == ["begin", "complete"]


@pytest.mark.parametrize("candidate_count", (64, 65))
def test_shadow_candidate_window_is_action_equivalent_and_bounded(
    candidate_count: int,
) -> None:
    pool = BlockPool(
        num_gpu_blocks=candidate_count + 2,
        enable_caching=True,
        hash_block_size=16,
    )
    blocks = pool.get_new_blocks(candidate_count)
    for content, block in enumerate(blocks, 1):
        key = bytes([content]) * 16 + (0).to_bytes(4, "big")
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    hook = _ObservationHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(candidate_count, "shadow-window")

    assert allocated == blocks
    if candidate_count == 64:
        assert len(hook.prepared) == 1
        assert hook.prepared[0][2] == tuple(range(64))
        assert hook.censored == []
    else:
        assert hook.prepared == []
        assert hook.censored == [
            (
                "shadow-window",
                65,
                "candidate_window_exceeded",
            )
        ]


def test_external_lookup_hook_passes_exact_offsets_in_both_scan_orders() -> None:
    class _Manager:
        external_position_tracking_enabled = True

        def __init__(self) -> None:
            self.positions = []

        def set_external_lookup_position(
            self, request_id, key, relative_position
        ) -> None:
            self.positions.append((request_id, key, relative_position))

        def lookup(self, _key, _context):
            return True

    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = _Manager()
    context = ReqContext("authoritative")
    repeated = _key(39)
    keys = (_key(38), repeated, repeated)

    assert scheduler._maximal_prefix_lookup(keys, context) == 3
    assert scheduler.manager.positions == [
        ("authoritative", keys[0], 0),
        ("authoritative", repeated, 1),
        ("authoritative", repeated, 2),
    ]

    scheduler.manager.positions.clear()
    assert scheduler._sliding_window_lookup(keys, 2, context) == 3
    assert scheduler.manager.positions == [
        ("authoritative", repeated, 2),
        ("authoritative", repeated, 1),
    ]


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


@pytest.mark.parametrize("blank_position", (0, 1, 2))
def test_policy_logical_native_equivalence_preserves_blank_order_without_token(
    blank_position: int,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
    )
    coordinator._step = 64
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._expected_recovery_source_samples = 48
    native_keys = iter((_key(60), _key(61)))
    rows = []
    for handle in range(3):
        key = None if handle == blank_position else next(native_keys)
        rows.append((handle, 100 + handle, key))
        if key is not None:
            coordinator.mark_cpu_resident(key, True)
    extra = _key(62)
    coordinator.mark_cpu_resident(extra, True)
    rows.append((3, 103, extra))

    token, alternate = coordinator.prepare_native_victims(
        f"blank-{blank_position}", tuple(rows), (0, 1, 2)
    )

    assert token is None
    assert alternate is None
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0


def test_gpu_native_lru_application_keeps_regret2_feedback_token() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    first, second, tail = _key(78), _key(79), _key(80)
    coordinator._state(first).reuse_count = 8
    rows = (
        (0, 200, first),
        (1, 201, second),
        (2, 202, tail),
    )

    token, alternate = coordinator.prepare_native_victims(
        "native-lru-feedback", rows, (0,)
    )

    assert token is not None
    assert alternate is None
    coordinator.close_native_victims(
        "native-lru-feedback", token, rows[:1], rows[:1]
    )
    assert coordinator.regret2_engine is not None
    summary = coordinator.regret2_engine.state_summary()
    assert summary["selected_pending"] == 0
    assert summary["applied"] == 1


def test_physical_v3_gpu_reuse_stays_on_native_lru() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_loss_semantics="physical_hit_cost_v3",
    )
    first, second, tail = _key(78), _key(79), _key(80)
    coordinator._state(first).reuse_count = 8
    rows = (
        (0, 200, first),
        (1, 201, second),
        (2, 202, tail),
    )

    assert coordinator.prepare_native_victims(
        "physical-v3-gpu", rows, (0,)
    ) == (None, None)
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0


@pytest.mark.parametrize("policy_mode", ("lru", "regret2"))
def test_gpu_last_copy_victim_order_is_shared_by_both_arms(
    policy_mode: str,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode=policy_mode,
    )
    unique, backed = _key(81), _key(82)
    coordinator.mark_cpu_resident(backed, True)
    rows = ((0, 210, unique), (1, 211, backed))

    token, alternate = coordinator.prepare_native_victims(
        "shared-last-copy", rows, (0,)
    )

    assert token is None
    assert alternate == (1,)


@pytest.mark.parametrize(
    ("epsilon", "cpu_ready"),
    ((0.0, True), (0.05, False)),
)
def test_policy_zero_epsilon_or_unavailable_erc_keeps_native_handles(
    epsilon: float,
    cpu_ready: bool,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=epsilon,
    )
    coordinator._step = 64
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._expected_recovery_source_samples = 48
    keys = (_key(75), _key(76), _key(77))
    if cpu_ready:
        for key in keys:
            coordinator.mark_cpu_resident(key, True)
    rows = tuple(
        (handle, 200 + handle, key) for handle, key in enumerate(keys)
    )

    assert coordinator.prepare_native_victims(
        "native-fallback", rows, (0, 1)
    ) == (None, None)
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0


def test_policy_alternate_mapping_keeps_native_blank_in_physical_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    first, second, replacement, tail = (
        _key(63),
        _key(64),
        _key(65),
        _key(66),
    )
    rows = (
        (0, 100, first),
        (1, 101, None),
        (2, 102, second),
        (3, 103, replacement),
        (4, 104, tail),
    )
    monkeypatch.setattr(
        coordinator,
        "select_regret2_eviction",
        lambda *_args, **_kwargs: ((replacement, tail), None, "test"),
    )

    token, alternate = coordinator.prepare_native_victims(
        "blank-alternate", rows, (0, 1, 2)
    )

    assert token is None
    assert alternate == (3, 1, 4)


@pytest.mark.parametrize(
    "rows,native",
    (
        (((0, 100, _key(67)), (0, 101, _key(68))), (0,)),
        (((0, 100, _key(67)), (1, 100, _key(68))), (0,)),
        (((0, 100, _key(67)), (1, 101, _key(67))), (0,)),
        (((0, 100, _key(67)), (1, 101, _key(68))), (1,)),
    ),
)
def test_policy_invalid_native_mapping_fails_closed(
    rows: tuple[tuple[int, int, bytes], ...],
    native: tuple[int, ...],
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )

    assert coordinator.prepare_native_victims(
        "invalid-mapping", rows, native
    ) == (None, None)
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0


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
    source = inspect.getsource(BlockPool.get_new_blocks)
    assert "not 0 < num_blocks <= 64" in source
    assert "len(window) < 64" in source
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
        victim_observation_enabled = False
        access_tracking_enabled = False
        prefix_closure_tracking_enabled = False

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
        victim_observation_enabled = False
        access_tracking_enabled = True
        prefix_closure_tracking_enabled = False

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


def test_shadow_access_uses_adapter_callbacks_without_live_feedback() -> None:
    class ShadowAccessHook:
        admission_enabled = False
        victim_selection_enabled = False
        victim_observation_enabled = False
        access_tracking_enabled = False
        prefix_closure_tracking_enabled = True

        def __init__(self) -> None:
            self.observed = []
            self.completed = []

        def stage_hits(self, *_args):
            raise AssertionError("shadow-only hook entered live feedback")

        def stage_new_blocks(self, *_args):
            raise AssertionError("shadow-only hook staged live new blocks")

        def complete_access(self, *_args):
            raise AssertionError("shadow-only hook completed live feedback")

        def observe_prefix_closure_access(self, request_id, candidates):
            self.observed.append((request_id, tuple(candidates)))

        def complete_prefix_closure_access(
            self, request_id, completed_blocks
        ):
            self.completed.append((request_id, completed_blocks))

    hook = ShadowAccessHook()
    blocks = (KVCacheBlock(1), KVCacheBlock(2))
    blocks[0].block_hash = _key(54)
    blocks[1].block_hash = _key(55)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.enable_caching = True
    manager.log_stats = False
    manager.block_pool = SimpleNamespace(gpu_apc_hook=hook)
    manager.coordinator = SimpleNamespace(
        find_longest_cache_hit=lambda _hashes, _max_length: (
            (list(blocks),),
            32,
        )
    )
    manager.empty_kv_cache_blocks = KVCacheBlocks(((),))
    request = SimpleNamespace(
        request_id="shadow-owner",
        skip_reading_prefix_cache=False,
        num_tokens=33,
        block_hashes=(),
    )

    manager.get_computed_blocks(request)
    manager.complete_gpu_apc_access("shadow-owner", 2)

    assert hook.observed == [
        ("shadow-owner", ((0, _key(54)), (1, _key(55))))
    ]
    assert hook.completed == [("shadow-owner", 2)]

    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    new_blocks = pool.get_new_blocks(2)
    pool.set_gpu_apc_hook(hook)
    block_hashes = (bytes([56]) * 16, bytes([57]) * 16)
    new_request = SimpleNamespace(
        request_id="shadow-new-owner",
        block_hashes=block_hashes,
    )
    with patch(
        "vllm.v1.core.block_pool.make_block_hash_with_group_id",
        side_effect=lambda block_hash, group_id: block_hash
        + group_id.to_bytes(4, "big"),
    ):
        pool.cache_full_blocks(new_request, new_blocks, 0, 2, 16, 0)

    assert hook.observed[-1] == (
        "shadow-new-owner",
        ((0, _key(56)), (1, _key(57))),
    )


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


def test_allocate_failure_exposes_exact_current_shortfall() -> None:
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.max_model_len = 128
    manager.empty_kv_cache_blocks = KVCacheBlocks(((),))
    manager.block_pool = SimpleNamespace(get_num_free_blocks=lambda: 3)
    manager.coordinator = SimpleNamespace(
        remove_skipped_blocks=lambda *_args: None,
        get_num_blocks_to_allocate=lambda **_kwargs: 7,
    )
    request = SimpleNamespace(
        request_id="shortfall",
        num_computed_tokens=0,
        num_tokens=1,
        active_kv_streaming=False,
    )

    assert manager.allocate_slots(request, 1) is None
    assert manager.last_allocation_shortfall_blocks == 4


def test_candidate_relief_counts_only_blocks_preemption_can_free_now() -> None:
    exclusive = KVCacheBlock(1)
    shared = KVCacheBlock(2)
    null = KVCacheBlock(0, is_null=True)
    exclusive.ref_cnt = 1
    shared.ref_cnt = 2
    null.ref_cnt = 1
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.coordinator = SimpleNamespace(
        get_blocks=lambda _request_id: ([exclusive, shared, null],)
    )

    assert manager.get_num_releasable_blocks("victim") == 1


def test_scheduler_closes_request_preemption_after_execution_and_fixes_index() -> None:
    source = inspect.getsource(Scheduler.schedule)

    assert "if victim_index < req_index" in source
    assert source.index("if victim_index < req_index") < source.index(
        "self._preempt_request"
    )
    assert source.index("self._preempt_request") < source.index(
        "close_selection"
    )
