"""Bounded I/O and policy boundaries that protect the live data plane."""

from __future__ import annotations

import threading

import pytest

from src.integration.vllm.offloading.io_executor import CancelDisposition, DualPriorityBlockExecutor
from src.saver.runtime.policy_engine import PolicySignals, SAVERDecision, SAVERPolicyEngine
from src.saver.storage.base import Tier
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager


def test_executor_load_priority_is_deterministic_with_store_workers_occupied():
    for iteration in range(30):
        release = [threading.Event(), threading.Event()]
        started = [threading.Event(), threading.Event()]
        executor = DualPriorityBlockExecutor(
            read_workers=2, write_workers=1, max_queued_tasks=2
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

            def store_after_foreground_load():
                assert load_started.is_set()
                return "store"

            queued_store = executor.submit("store", store_after_foreground_load)
            queued_load = executor.submit(
                "load",
                lambda: (load_started.set(), release_load.wait(), "load")[-1],
            )
            release[0].set()
            assert load_started.wait(1), iteration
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
        read_workers=2, write_workers=1, max_queued_tasks=2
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


def test_executor_single_read_worker_preserves_store_progress_during_shutdown():
    release_store = threading.Event()
    store_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=1,
        read_idle_grace_s=0,
    )

    def blocking_store():
        assert "-write-" in threading.current_thread().name
        store_started.set()
        release_store.wait()
        return "blocking-store"

    try:
        blocking = executor.submit("store", blocking_store)
        assert store_started.wait(1)
        queued = executor.submit("store", lambda: "queued-store")
        executor.shutdown(wait=False)
        with pytest.raises(RuntimeError, match="shutting down"):
            executor.submit("load", lambda: None)
        release_store.set()
        assert blocking.result(1) == "blocking-store"
        assert queued.result(1) == "queued-store"
        executor.shutdown()
    finally:
        release_store.set()
        executor.shutdown()


def test_executor_canceled_read_store_releases_its_reserved_helper_slot():
    release_read_store = threading.Event()
    release_write_store = threading.Event()
    release_fresh_store = threading.Event()
    read_store_started = threading.Event()
    write_store_started = threading.Event()
    fresh_store_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=2,
        write_workers=1,
        max_queued_tasks=2,
        read_idle_grace_s=0,
    )

    def running_store():
        if "-read-" in threading.current_thread().name:
            read_store_started.set()
            release_read_store.wait()
            return "read-store"
        write_store_started.set()
        release_write_store.wait()
        return "write-store"

    def fresh_store():
        assert "-read-" in threading.current_thread().name
        fresh_store_started.set()
        release_fresh_store.wait()
        return "fresh-store"

    try:
        blockers = [executor.submit("store", running_store) for _ in range(2)]
        assert read_store_started.wait(1)
        assert write_store_started.wait(1)
        canceled = executor.submit("store", lambda: pytest.fail("canceled store ran"), job_id=9)
        assert executor.cancel(9) is CancelDisposition.QUEUED_CANCELED
        assert canceled.cancelled()
        release_read_store.set()
        fresh = executor.submit("store", fresh_store)
        assert fresh_store_started.wait(1)
        release_fresh_store.set()
        release_write_store.set()
        assert fresh.result(1) == "fresh-store"
        assert {blocker.result(1) for blocker in blockers} == {
            "read-store",
            "write-store",
        }
    finally:
        release_read_store.set()
        release_write_store.set()
        release_fresh_store.set()
        executor.shutdown()


def test_executor_reserves_a_read_worker_when_stores_are_running_and_queued():
    release_read_store = threading.Event()
    release_write_store = threading.Event()
    release_queued_store = threading.Event()
    release_load = threading.Event()
    read_store_started = threading.Event()
    write_store_started = threading.Event()
    queued_store_started = threading.Event()
    load_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=2,
        write_workers=1,
        max_queued_tasks=2,
        read_idle_grace_s=0,
    )

    def running_store():
        if "-read-" in threading.current_thread().name:
            read_store_started.set()
            release_read_store.wait()
            return "read-store"
        write_store_started.set()
        release_write_store.wait()
        return "write-store"

    try:
        running_stores = [executor.submit("store", running_store) for _ in range(2)]
        assert read_store_started.wait(1)
        assert write_store_started.wait(1)
        queued_store = executor.submit(
            "store",
            lambda: (
                queued_store_started.set(),
                release_queued_store.wait(),
                "queued-store",
            )[-1],
        )
        load = executor.submit(
            "load",
            lambda: (load_started.set(), release_load.wait(), "load")[-1],
        )
        assert load_started.wait(1)
        assert not queued_store_started.is_set()
        assert not queued_store.running() and not queued_store.done()
        release_load.set()
        assert load.result(1) == "load"
        release_read_store.set()
        release_write_store.set()
        release_queued_store.set()
        assert {store.result(1) for store in running_stores} == {
            "read-store",
            "write-store",
        }
        assert queued_store.result(1) == "queued-store"
    finally:
        release_read_store.set()
        release_write_store.set()
        release_queued_store.set()
        release_load.set()
        executor.shutdown()


def test_executor_write_worker_eventually_runs_store_during_sustained_loads():
    release_read_load = threading.Event()
    release_write_load = threading.Event()
    release_store = threading.Event()
    read_load_started = threading.Event()
    write_load_started = threading.Event()
    store_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=4,
        max_load_burst=2,
    )

    def occupied_load():
        if "-read-" in threading.current_thread().name:
            read_load_started.set()
            release_read_load.wait()
            return "read-load"
        write_load_started.set()
        release_write_load.wait()
        return "write-load"

    def store_after_burst():
        assert "-write-" in threading.current_thread().name
        store_started.set()
        release_store.wait()
        return "store"

    try:
        initial_loads = [executor.submit("load", occupied_load) for _ in range(2)]
        assert read_load_started.wait(1)
        assert write_load_started.wait(1)
        store = executor.submit("store", store_after_burst)
        queued_loads = [executor.submit("load", lambda: "load") for _ in range(3)]
        release_write_load.set()
        assert store_started.wait(1)
        assert all(not load.done() for load in queued_loads)
        release_store.set()
        release_read_load.set()
        assert {load.result(1) for load in initial_loads} == {"read-load", "write-load"}
        assert store.result(1) == "store"
        assert [load.result(1) for load in queued_loads] == ["load"] * 3
    finally:
        release_read_load.set()
        release_write_load.set()
        release_store.set()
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


def test_policy_feedback_changes_only_explicitly_observed_key():
    engine = SAVERPolicyEngine()
    cold = engine.predict_reuse(PolicySignals(key="cold"))
    engine.record_feedback("hot", reused=True)
    assert engine.predict_reuse(PolicySignals(key="hot")) > cold
    assert engine.predict_reuse(PolicySignals(key="cold")) == cold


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
