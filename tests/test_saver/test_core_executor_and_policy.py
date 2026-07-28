"""Bounded I/O and policy boundaries that protect the live data plane."""

from __future__ import annotations

import threading

import pytest

from src.integration.vllm.offloading.io_executor import CancelDisposition, DualPriorityBlockExecutor
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.runtime.policy_engine import PolicySignals, SAVERDecision, SAVERPolicyEngine
from src.saver.storage.base import Tier
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager


def test_executor_load_priority_is_deterministic_with_both_workers_occupied():
    for iteration in range(30):
        release = [threading.Event(), threading.Event()]
        started = [threading.Event(), threading.Event()]
        executor = DualPriorityBlockExecutor(
            read_workers=1, write_workers=1, max_queued_tasks=2
        )
        try:
            load_started, release_load = threading.Event(), threading.Event()
            blockers = [
                executor.submit(
                    "store",
                    lambda index=index: (
                        started[index].set(),
                        release[index].wait(),
                    ),
                )
                for index in range(2)
            ]
            assert all(event.wait(1) for event in started), iteration
            queued_store = executor.submit("store", lambda: "store")
            queued_load = executor.submit(
                "load",
                lambda: (load_started.set(), release_load.wait(), "load")[-1],
            )
            release[0].set()
            assert load_started.wait(1), iteration
            assert not queued_store.running() and not queued_store.done(), iteration
            release_load.set()
            assert queued_load.result(1) == "load", iteration
            release[1].set()
            assert queued_store.result(1) == "store"
            for future in blockers:
                future.result(1)
        finally:
            release_load.set()
            for event in release:
                event.set()
            executor.shutdown()


def test_executor_queue_full_and_cancel_are_observed_while_workers_are_occupied():
    release = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    observed = []
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=2
    )
    try:
        blockers = [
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
        canceled = executor.submit(
            "store", lambda: observed.append("ran"), job_id=91
        )
        surviving = executor.submit("load", lambda: "load")
        with pytest.raises(RuntimeError, match="full"):
            executor.submit("store", lambda: None)
        assert executor.cancel(91) is CancelDisposition.QUEUED_CANCELED
        assert canceled.cancelled()
        release[0].set()
        assert surviving.result(1) == "load"
        release[1].set()
        for future in blockers:
            future.result(1)
        assert observed == []
    finally:
        for event in release:
            event.set()
        executor.shutdown()


def test_executor_queued_cancel_immediately_releases_foreground_capacity():
    release = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=2,
    )
    try:
        running = [
            executor.submit(
                "load",
                lambda index=index: (
                    started[index].set(),
                    release[index].wait(),
                    index,
                )[-1],
            )
            for index in range(2)
        ]
        assert all(event.wait(1) for event in started)
        canceled = executor.submit("store", lambda: "never", job_id=77)
        waiting = executor.submit("store", lambda: "store")
        assert executor.queue_sizes() == (0, 2)
        assert executor.cancel(77) is CancelDisposition.QUEUED_CANCELED
        assert canceled.cancelled()
        assert executor.queue_sizes() == (0, 1)
        foreground = executor.submit("load", lambda: "foreground")
        assert executor.queue_sizes() == (1, 1)
        release[0].set()
        release[1].set()
        assert {future.result(1) for future in running} == {0, 1}
        assert foreground.result(1) == "foreground"
        assert waiting.result(1) == "store"
    finally:
        release[0].set()
        release[1].set()
        executor.shutdown()


def test_policy_contract_preserves_none_for_unobserved_costs_and_lru_has_no_learning():
    engine = SAVERPolicyEngine()
    signals = PolicySignals(key="k", token_count=16, is_complete=True)
    before = engine.weights()
    decision = engine.decide_store(signals)
    assert isinstance(decision, SAVERDecision)
    assert decision.target_tier in {Tier.CPU, Tier.SSD, None}
    assert signals.load_cost_us is None and signals.ssd_pressure is None
    # Decisions are data only; feedback is explicit and never implicit in a decision.
    assert engine.weights() == before


def test_policy_coordinator_exposes_physical_ssd_write_budgets():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
    )
    coordinator.update_ssd_stats(
        {
            "capacity_bytes": 8192,
            "used_bytes": 1024,
            "reserved_bytes": 2048,
            "pending_jobs": 3,
            "pending_read_jobs": 1,
            "pending_write_jobs": 2,
            "pending_write_bytes": 2048,
            "max_pending_write_jobs": 2,
            "max_pending_write_bytes": 4096,
        }
    )
    key = b"k" * 32 + (0).to_bytes(4, "big")
    signals = coordinator.snapshot(key)
    assert signals.pending_ssd_read_jobs == 1
    assert signals.pending_ssd_write_jobs == 2
    assert signals.pending_ssd_write_bytes == 2048
    assert signals.max_pending_ssd_write_jobs == 2
    assert signals.max_pending_ssd_write_bytes == 4096


def test_policy_coordinator_preserves_unknown_ssd_stats_and_emits_explanation():
    class Metrics:
        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        ssd_enabled=True,
    )
    coordinator.update_ssd_stats(
        {
            "capacity_bytes": 8192,
            "used_bytes": 1024,
            "reserved_bytes": 0,
        }
    )
    key = b"k" * 32 + (0).to_bytes(4, "big")
    signals = coordinator.snapshot(key)
    assert signals.pending_ssd_jobs is None
    assert signals.pending_ssd_read_jobs is None
    assert signals.pending_ssd_write_jobs is None
    assert signals.pending_ssd_write_bytes is None

    coordinator.decide_load(key, saved_tokens=16, req_id="request-1")
    event, fields = metrics.events[-1]
    assert event == "policy_decision"
    assert fields["metadata"]["schema"] == "saver.policy-decision-explanation.v1"
    assert "policy_parameters" in fields["metadata"]
    assert "cost_confidence" in fields["metadata"]


def test_policy_feedback_changes_only_explicitly_observed_key():
    engine = SAVERPolicyEngine()
    cold = engine.predict_reuse(PolicySignals(key="cold"))
    engine.record_feedback("hot", reused=True)
    assert engine.predict_reuse(PolicySignals(key="hot")) > cold
    assert engine.predict_reuse(PolicySignals(key="cold")) == cold


def test_expired_ghost_keeps_fresh_reuse_without_stale_eviction_blame():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
    )
    assert coordinator.eviction_engine is not None
    coordinator.eviction_engine.ghosts.feedback_half_life_steps = 1.0
    key = b"k" * 32 + (0).to_bytes(4, "big")
    coordinator.eviction_engine.ghosts.record_eviction(
        key,
        dimension_scores={"recency": 1.0},
        observation_step=0,
    )
    for index in range(16):
        coordinator.touch(
            [b"u" * 32 + index.to_bytes(4, "big")],
            req_id=f"unrelated-{index}",
        )

    action_before = coordinator.engine._action_weights.copy()
    ftrl_before = coordinator._weight_snapshot()
    coordinator.touch([key], req_id="request-1")
    action_after = coordinator.engine._action_weights

    assert coordinator.eviction_engine.ghosts.last_feedback_weight == 0.0
    assert coordinator.snapshot(key).reuse_count == 1
    assert action_after["load"] > action_before["load"]
    assert action_after["keep_cpu"] > action_before["keep_cpu"]
    assert action_after["drop"] == action_before["drop"]
    assert action_after["demote_ssd"] == action_before["demote_ssd"]
    assert coordinator._weight_snapshot() == ftrl_before


def test_lru_coordinator_does_not_learn_from_physical_action_results():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        policy_mode="lru",
    )
    key = b"k" * 32 + (0).to_bytes(4, "big")
    before = coordinator.engine.weights()
    coordinator.mark_load_result([key], success=False)
    coordinator.mark_ssd_result(key, success=False)
    coordinator.mark_ssd_skipped(key, reason="write_backpressure")
    assert coordinator.engine.weights() == before
    assert coordinator.engine.action_outcomes() == {
        "load": {
            "successes": 0,
            "failures": 0,
            "resource_skips": 0,
            "samples": 0,
            "adverse_rate": 0.0,
        },
        "store": {
            "successes": 0,
            "failures": 0,
            "resource_skips": 0,
            "samples": 0,
            "adverse_rate": 0.0,
        },
    }


def test_capacity_force_ssd_backing_is_explicit_and_auditable():
    class CpuOnlyEngine:
        @staticmethod
        def decide_store(_signals):
            return SAVERDecision(
                "store", True, Tier.CPU, 0.25, "cpu_only_test"
            )

    key = b"k" * 32 + (0).to_bytes(4, "big")
    normal = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="eager",
        store_admission_mode="all",
        engine=CpuOnlyEngine(),
    ).decide_store(key)
    assert normal.admit is True
    assert normal.target_tier is Tier.CPU
    assert normal.backing_tier is None

    forced = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="eager",
        store_admission_mode="all",
        diagnostic_force_ssd_backing=True,
        engine=CpuOnlyEngine(),
    ).decide_store(key)
    assert forced.admit is True
    assert forced.target_tier is Tier.CPU
    assert forced.backing_tier is Tier.SSD
    assert forced.reason == "capacity_diagnostic_forced_ssd_backing"
    assert forced.metadata == {
        "diagnostic_force_ssd_backing": True,
        "diagnostic_original_admit": True,
        "diagnostic_original_reason": "cpu_only_test",
        "diagnostic_original_target_tier": "CPU",
        "diagnostic_original_backing_tier": None,
    }


def test_partial_prefix_reservation_keeps_kv_groups_atomic_and_tail_separate():
    content_a, content_b = b"a" * 16, b"b" * 16
    keys = [content_a + group.to_bytes(4, "big") for group in range(2)] + [content_b + group.to_bytes(4, "big") for group in range(2)]
    selected, trailing = SAVERTieringOffloadingManager._bounded_prefix_keys(keys, 3)
    assert selected == set(keys[:2]) and trailing == set(keys[2:])
    positions = SAVERTieringOffloadingManager._logical_position_by_key(keys)
    assert positions[keys[0]] == positions[keys[1]] == 0
    assert positions[keys[2]] == positions[keys[3]] == 1


def test_promotion_owner_wait_and_reserved_refs_converge_after_release():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._promotion_reserved_refs, manager._promotion_queue = {}, __import__("collections").OrderedDict()
    manager._promotion_queue_hard_timeout_ns = 100
    manager._promotion_plans = {}
    key = b"k" * 20
    manager._hold_reserved_keys([key, key])
    assert manager._reserved_prefix_keys() == {key}
    wait = manager._enter_promotion_wait("r", 10)
    assert wait.deadline_ns == 110 and manager._promotion_queue_position("r") == 0
    manager._release_reserved_keys([key, key]); manager._clear_promotion_wait("r")
    assert manager._reserved_prefix_keys() == set()
    assert manager._promotion_queue_position("r") == -1
