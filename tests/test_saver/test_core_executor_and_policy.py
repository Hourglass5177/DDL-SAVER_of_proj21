"""Focused tests for the live LRU/chain policy surface."""

from __future__ import annotations

import threading

import pytest

from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading.io_executor import DualPriorityBlockExecutor
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERGPURotationShadowHook,
    SAVERPolicyCoordinator,
)
from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _block(index: int, *, refs: int = 0) -> BlockStatus:
    block = BlockStatus(index)
    block.ref_cnt = refs
    return block


def _activate_chain(engine: EvidenceGatedChainSurvivalEngine) -> None:
    content = b"recalled"
    key = b"evicted"
    engine.begin_chain(1)
    engine.stage_access(1, content, 0, 1)
    assert engine.close_eviction_decision(
        1,
        (ChainSurvivalEvictionGroup(content, (key,), 1),),
        (key,),
    ) == 1
    assert engine.complete_access(1, content, reused=False)
    assert engine.finish_chain(1, commit_allowed=True)
    assert engine.state_summary()["takeover"]["active"] is True


def test_executor_serves_load_before_queued_store() -> None:
    release = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    load_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=2
    )
    try:
        running = [
            executor.submit(
                "store",
                lambda index=index: (
                    started[index].set(),
                    release[index].wait(),
                ),
            )
            for index in range(2)
        ]
        assert all(event.wait(1) for event in started)
        waiting_store = executor.submit("store", lambda: "store")
        waiting_load = executor.submit(
            "load", lambda: (load_started.set(), "load")[-1]
        )
        release[0].set()
        assert load_started.wait(1)
        assert waiting_load.result(1) == "load"
        release[1].set()
        assert waiting_store.result(1) == "store"
        for future in running:
            future.result(1)
    finally:
        for event in release:
            event.set()
        executor.shutdown()


def test_executor_queue_cancel_frees_capacity() -> None:
    releases = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=1
    )
    try:
        running = []
        for index in range(2):
            running.append(
                executor.submit(
                    "store",
                    lambda index=index: (started[index].set(), releases[index].wait()),
                )
            )
            assert started[index].wait(1)
        executor.submit("store", lambda: None, job_id=9)
        with pytest.raises(RuntimeError, match="queue is full"):
            executor.submit("load", lambda: None)
        assert executor.cancel(9).value == "queued_canceled"
        replacement = executor.submit("load", lambda: "accepted")
        releases[0].set()
        assert replacement.result(1) == "accepted"
        releases[1].set()
        for future in running:
            future.result(1)
    finally:
        for event in releases:
            event.set()
        executor.shutdown()


def test_executor_read_priority_has_finite_burst() -> None:
    releases = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    order: list[str] = []
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=20, max_load_burst=2
    )
    try:
        running = [
            executor.submit(
                "store",
                lambda index=index: (started[index].set(), releases[index].wait()),
            )
            for index in range(2)
        ]
        assert all(event.wait(1) for event in started)
        store = executor.submit("store", lambda: order.append("store"))
        loads = [
            executor.submit("load", lambda: order.append("load"))
            for _ in range(4)
        ]
        releases[0].set()
        store.result(1)
        assert order.index("store") == 2
        releases[1].set()
        for future in [*running, *loads]:
            future.result(1)
    finally:
        for event in releases:
            event.set()
        executor.shutdown()


def test_lru_policy_skips_referenced_and_protected_blocks() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    keys = [_key(index) for index in range(4)]
    policy.insert(keys[0], _block(0, refs=1))
    for index, key in enumerate(keys[1:], start=1):
        policy.insert(key, _block(index))

    victims = policy.evict(1, {keys[1]})

    assert victims is not None
    assert [key for key, _block_status in victims] == [keys[2]]
    assert keys[0] in policy.blocks and keys[1] in policy.blocks


def test_chain_needs_committed_ghost_evidence_before_takeover() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    candidates = tuple(
        ChainSurvivalCandidate(bytes([index]), (index,), 1)
        for index in range(3)
    )

    decision = engine.select_victims(candidates, 1, pressure=1.0)

    assert decision.lru_fallback is True
    assert decision.reason == "chain_survival_insufficient_ghost_evidence_hard_lru"


@pytest.mark.parametrize(
    ("pressure", "reason"),
    (
        (0.2, "chain_survival_low_pressure_hard_lru"),
        (1.0, "chain_survival_insufficient_ghost_evidence_hard_lru"),
    ),
)
def test_chain_preflight_reports_select_victim_hard_lru_reason(
    pressure: float, reason: str
) -> None:
    preflight_engine = EvidenceGatedChainSurvivalEngine()
    selection_engine = EvidenceGatedChainSurvivalEngine()

    assert (
        preflight_engine.preflight_lru_fallback_reason(pressure=pressure)
        == reason
    )
    assert (
        selection_engine.select_victims((), 1, pressure=pressure).reason
        == reason
    )


def test_chain_records_ghost_only_after_exact_terminal_application() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    group = ChainSurvivalEvictionGroup(b"content", (b"a", b"b"), 2, 2, (0, 1))

    assert engine.close_eviction_decision(1, (group,), (b"a",)) == 0
    assert engine.state_summary()["ghost"]["count"] == 0
    assert engine.close_eviction_decision(1, (group,), (b"a", b"b")) == 1
    assert engine.state_summary()["ghost"]["count"] == 1


def test_chain_request_commit_and_abort_are_transactional() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    keys = (_key(1, 0), _key(1, 1))

    coordinator.observe_request(keys, "clean")
    coordinator.touch(keys, "clean")
    coordinator.finish_request("clean")
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["content_metadata"]["count"] == 1
    assert coordinator.snapshot(keys[0]).request_seen_count == 1

    coordinator.observe_request(keys, "terminal-abort")
    coordinator.touch(keys, "terminal-abort")
    coordinator.finish_request("terminal-abort", commit_allowed=False)
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 1
    assert coordinator.snapshot(keys[0]).request_seen_count == 1

    created = coordinator.begin_request("abort")
    coordinator.observe_request(keys, "abort")
    coordinator.touch((keys[0],), "abort")
    coordinator.rollback_request_start("abort", created=created)
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 2
    assert coordinator.snapshot(keys[0]).request_seen_count == 1


def test_chain_feedback_waits_for_complete_kv_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    keys = (_key(2, 0), _key(2, 1))
    coordinator.observe_request(keys, "request")

    coordinator.touch((keys[0],), "request")
    coordinator.finish_request("request")

    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["content_metadata"]["count"] == 0


def test_chain_ranking_uses_only_complete_groups_in_oldest_64_window() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    assert coordinator.eviction_engine is not None
    _activate_chain(coordinator.eviction_engine)
    policy = SAVERAdvisoryCachePolicy(80, coordinator)
    incomplete = _key(10, 0)
    policy.insert(incomplete, _block(0))
    for index in range(1, CHAIN_SURVIVAL_CANDIDATE_WINDOW):
        policy.insert(_key(10 + index, 0), _block(index))
    outside = (_key(250, 0), _key(250, 1))
    policy.insert(outside[0], _block(64))
    policy.insert(outside[1], _block(65))

    victims = policy.evict(2, set())

    assert victims is not None
    selected = {key for key, _block_status in victims}
    # No complete two-way group exists in the window, so chain hard-falls back
    # to the physical LRU prefix instead of reaching beyond the 64-block bound.
    assert selected == {_key(10, 0), _key(11, 0)}
    assert not selected.intersection(outside)


def test_adaptive_store_frontier_expands_on_second_request() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        store_admission_mode="adaptive",
        store_probation_tokens=16,
        store_frontier_growth_factor=2,
    )
    keys = (_key(5), _key(6))
    coordinator.observe_request(keys, "first")
    first = coordinator.decide_store_prefix(keys, req_id="first")
    coordinator.finish_request("first")
    coordinator.observe_request(keys, "second")
    second = coordinator.decide_store_prefix(keys, req_id="second")

    assert first[keys[0]].admit is True
    assert first[keys[1]].admit is False
    assert second[keys[1]].admit is True


def test_backing_reserve_counts_backed_and_inflight_cpu_blocks() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="lru", ssd_enabled=True
    )
    backed, inflight, unbacked = (_key(40), _key(41), _key(42))
    for key in (backed, inflight, unbacked):
        coordinator.mark_cpu_resident(key, True)
    coordinator.mark_ssd_result(backed, success=True)
    coordinator.mark_ssd_pending(inflight)

    assert coordinator.backing_reserve_counts() == (1, 1)


def test_successful_backing_can_be_evicted_and_staged_again() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_retry_limit=2,
    )
    key = _key(43)
    coordinator.mark_cpu_resident(key, True)

    for _ in range(3):
        coordinator.request_urgent_backing((key,))
        assert coordinator.should_schedule_backing(key) is True
        coordinator.mark_ssd_pending(key)
        coordinator.mark_ssd_result(key, success=True)
        coordinator.mark_ssd_absent(key)

    assert coordinator._states[key].ssd_backing_attempts == 0
    coordinator.request_urgent_backing((key,))
    assert coordinator.should_schedule_backing(key) is True
    assert coordinator.can_evict_without_backing(key) is False


def test_rotation_shadow_finds_complete_gpu_cpu_ssd_exchange() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events = []

        def record(self, event, **fields) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        expected_kv_groups=1,
        metrics=metrics,
    )
    native, cpu_duplicate, promoted = _key(60), _key(61), _key(62)
    coordinator.mark_cpu_resident(cpu_duplicate, True)
    hook = SAVERGPURotationShadowHook(coordinator, lambda _request_id: 1)

    token, alternate = hook.prepare_native_victims(
        "recall-owner",
        ((0, 7, native), (1, 8, cpu_duplicate)),
        (0,),
    )

    assert alternate is None
    assert token is not None
    assert token.gpu_only_native_groups == 1
    assert token.cpu_duplicate_candidate_groups == 1
    assert token.pairable_groups == 1
    hook.close_native_victims(
        "recall-owner",
        token,
        ((0, 7, native),),
        ((0, 7, native),),
    )
    hook.complete_external_load(
        "recall-owner",
        (promoted,),
        {promoted: {"source": "ssd_promotion"}},
    )

    assert metrics.events == [
        (
            "gpu_apc_rotation_shadow",
            {
                "success": True,
                "selected_matches_native": True,
                "applied_matches_selected": True,
                "request_id": "recall-owner",
                "promotion_blocks": 1,
                "victim_calls": 1,
                "window_cached_blocks": 2,
                "native_cached_blocks": 1,
                "gpu_only_native_groups": 1,
                "cpu_duplicate_candidate_groups": 1,
                "pairable_groups": 1,
                "pairable_blocks": 1,
                "applied_blocks": 1,
            },
        )
    ]


def test_rotation_shadow_excludes_inflight_ssd_backing() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
    )
    native, inflight = _key(63), _key(64)
    coordinator.mark_cpu_resident(inflight, True)
    coordinator.mark_ssd_pending(inflight)
    hook = SAVERGPURotationShadowHook(coordinator, lambda _request_id: 1)

    token, _alternate = hook.prepare_native_victims(
        "recall-owner",
        ((0, 9, native), (1, 10, inflight)),
        (0,),
    )

    assert token is not None
    assert token.cpu_duplicate_candidate_groups == 0
    assert token.pairable_groups == 0


def test_rotation_shadow_counts_large_promotion_without_cached_victim() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events = []

        def record(self, event, **fields) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        metrics=metrics,
    )
    promoted = tuple(_key(content) for content in range(65, 165))
    hook = SAVERGPURotationShadowHook(coordinator, lambda _request_id: 1)

    hook.complete_external_load(
        "recall-owner",
        promoted,
        {key: {"source": "ssd_promotion"} for key in promoted},
    )

    event, fields = metrics.events[0]
    assert event == "gpu_apc_rotation_shadow"
    assert fields["promotion_blocks"] == 100
    assert fields["victim_calls"] == 0
    assert fields["pairable_groups"] == 0


def test_rotation_shadow_rejects_incomplete_applied_closure() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events = []

        def record(self, event, **fields) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        metrics=metrics,
    )
    native, promoted = _key(166), _key(167)
    hook = SAVERGPURotationShadowHook(coordinator, lambda _request_id: 1)
    token, _alternate = hook.prepare_native_victims(
        "recall-owner",
        ((0, 7, native),),
        (0,),
    )
    hook.close_native_victims(
        "recall-owner",
        token,
        ((0, 7, native),),
        (),
    )
    hook.complete_external_load(
        "recall-owner",
        (promoted,),
        {promoted: {"source": "ssd_promotion"}},
    )

    _event, fields = metrics.events[0]
    assert fields["selected_matches_native"] is True
    assert fields["applied_matches_selected"] is False
    assert fields["success"] is False
