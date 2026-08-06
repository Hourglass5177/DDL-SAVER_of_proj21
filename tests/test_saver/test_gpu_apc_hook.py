"""Focused tests for the bounded GPU APC policy adapter."""

from __future__ import annotations

from vllm.v1.core.block_pool import BlockPool

from src.integration.vllm.offloading.policy import (
    PolicySignals,
    SAVERGPUAPCHook,
    SAVERPolicyCoordinator,
    Tier,
)
from src.saver.engine.chain_survival import ChainSurvivalEvictionGroup


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _activate_ghost_evidence(coordinator: SAVERPolicyCoordinator) -> None:
    """Commit one exact eviction/reuse pair so chain takeover is active."""

    engine = coordinator.eviction_engine
    assert engine is not None
    request_id = "gpu-apc-evidence"
    coordinator.begin_request(request_id)
    generation = coordinator._chain_generations[request_id]
    content = coordinator.content_id(_key(250))
    evicted = b"gpu-apc-evicted"
    engine.stage_access(generation, content, 0, coordinator.expected_kv_groups)
    group = ChainSurvivalEvictionGroup(
        content,
        (evicted,),
        1,
        coordinator.expected_kv_groups,
        (0,),
    )
    assert engine.close_eviction_decision(
        generation,
        (group,),
        (evicted,),
        selected_physical_keys=(evicted,),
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
    cpu_first = coordinator.decide_store_prefix(keys)
    assert (cpu_first[keys[0]].admit, cpu_first[keys[1]].admit) == (True, False)
    hook.close_admission("first", keys, ())
    assert coordinator.snapshot(keys[0]).gpu_resident is True
    assert coordinator.snapshot(keys[1]).gpu_resident is True
    coordinator.finish_request("first")

    second = hook.admit("second", [(0, keys[0]), (2, keys[1])])
    assert second == (True, True)
    cpu_second = coordinator.decide_store_prefix(keys)
    assert (cpu_second[keys[0]].admit, cpu_second[keys[1]].admit) == (True, True)


def test_lru_policy_leaves_gpu_victim_choice_to_native_lru() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")

    plan, handles, reason = coordinator.select_gpu_eviction(
        ((0, _key(3)),),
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
        def __init__(self) -> None:
            self.victim_calls = 0

        def admit(self, request_id, candidates):
            del request_id, candidates
            raise AssertionError("admission is not part of this allocation")

        def close_admission(self, request_id, admitted, bypassed):
            del request_id, admitted, bypassed

        def select_victims(self, candidates, required):
            del candidates, required
            self.victim_calls += 1
            return None

        def close_victims(self, token, applied):
            del token, applied

    pool = BlockPool(num_gpu_blocks=70, enable_caching=True, hash_block_size=16)
    hook = RecordingHook()
    pool.set_gpu_apc_hook(hook)

    allocated = pool.get_new_blocks(65)

    assert len(allocated) == 65
    assert hook.victim_calls == 0


def test_gpu_apc_accepts_a_complete_single_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)

    selected = hook.select_victims(((7, _key(4, 0)),), 1)

    assert selected is not None
    _token, handles = selected
    assert handles == (7,)


def test_gpu_apc_selection_is_bounded_to_oldest_64_candidates() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    candidates = tuple((index, _key(10 + index)) for index in range(65))

    selected = hook.select_victims(candidates, 64)

    assert selected is not None
    _token, handles = selected
    assert handles == tuple(range(64))


def test_gpu_apc_falls_back_when_required_units_exceed_64_window() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    candidates = tuple((index, _key(80 + index)) for index in range(65))

    assert hook.select_victims(candidates, 65) is None


def test_gpu_apc_feedback_requires_exact_selected_to_applied_closure() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    _activate_ghost_evidence(coordinator)
    hook = SAVERGPUAPCHook(coordinator)
    key = _key(160)
    selected = hook.select_victims(((9, key),), 1)
    assert selected is not None
    token, _handles = selected

    hook.close_victims(token, ())
    assert coordinator.eviction_engine is not None
    assert coordinator.eviction_engine.state_summary()["ghost"]["count"] == 0

    hook.close_victims(token, (key,))
    assert coordinator.eviction_engine.state_summary()["ghost"]["count"] == 1


def test_gpu_state_parity_tracks_admission_and_applied_victim() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=1,
    )
    hook = SAVERGPUAPCHook(coordinator)
    kept, victim = _key(200), _key(201)
    assert hook.admit("parity", [(0, kept), (1, victim)]) == (True, True)
    hook.close_admission("parity", (kept, victim), ())
    assert coordinator.snapshot(kept).gpu_resident is True
    assert coordinator.snapshot(victim).gpu_resident is True

    _activate_ghost_evidence(coordinator)
    selected = hook.select_victims(((3, victim),), 1)
    assert selected is not None
    token, _handles = selected
    hook.close_victims(token, (victim,))

    assert coordinator.snapshot(kept).gpu_resident is True
    assert coordinator.snapshot(victim).gpu_resident is False
