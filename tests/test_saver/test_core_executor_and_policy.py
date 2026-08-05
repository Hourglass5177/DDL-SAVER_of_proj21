"""Bounded I/O and policy boundaries that protect the live data plane."""

from __future__ import annotations

import threading

import pytest
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading.io_executor import CancelDisposition, DualPriorityBlockExecutor
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.scoring.pace_learner import (
    PACE_ACCESS_PREFIX_HIT,
    PACE_ACCESS_SCATTER_HIT,
    PACE_COMPILED_STATE_CONTRACT,
)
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

    pace_coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="ghost-pace",
        metrics_mode="diagnostic",
    )
    assert pace_coordinator.policy_mode == "pace"
    assert isinstance(pace_coordinator.eviction_engine, PACEEvictionEngine)
    neutral_pace = pace_coordinator._diagnostic_policy_state_snapshot(
        candidate_count=0,
        requested_victims=0,
    )["pace"]
    assert neutral_pace["pressure_available"] is False
    assert neutral_pace["pressure"] == 0.5
    early = b"e" * 32 + (0).to_bytes(4, "big")
    body = b"b" * 32 + (0).to_bytes(4, "big")
    pace_coordinator.observe_request([early, body], "pace-request", 16)
    pace_coordinator.finish_request("pace-request")
    body_state = pace_coordinator._states[body]
    compact_meta = pace_coordinator._pace_candidate_meta(body, body_state)
    assert set(compact_meta) == {
        "last_access_step",
        "logical_content_id",
        "group_index",
        "expected_kv_groups",
        "pace_compiled_contract",
        "pace_compiled_only",
        "pace_chain_anchor_recency_clock",
    }
    assert compact_meta["pace_compiled_only"] is True
    assert pace_coordinator.eviction_engine.stage_access_role(
        pace_coordinator.content_id(early),
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
        observation_step=pace_coordinator._step,
        chain_generation=100,
    )
    pace_coordinator.eviction_engine.finish_feedback_chain(
        100,
        commit_allowed=True,
        current_pressure=pace_coordinator._pace_pressure(),
    )
    cache = SAVERAdvisoryCachePolicy(2, pace_coordinator)
    early_status = BlockStatus(0)
    body_status = BlockStatus(1)
    early_status.ref_cnt = 0
    body_status.ref_cnt = 0
    cache.insert(early, early_status)
    cache.insert(body, body_status)

    assert pace_coordinator.eviction_engine.ghosts.evicted_registry == {}
    victims = cache.evict(1, set())
    assert victims is not None
    assert [key for key, _block in victims] == [body]
    assert list(
        pace_coordinator.eviction_engine.ghosts.evicted_registry
    ) == [pace_coordinator.content_id(body)]
    updates_before = pace_coordinator.eviction_engine.learner.update_count
    pace_coordinator.observe_lookup(body, "pace-recall")
    pace_coordinator.touch([body], req_id="pace-recall")
    assert pace_coordinator.eviction_engine.learner.update_count == updates_before
    pace_coordinator.finish_request("pace-recall")
    assert pace_coordinator.eviction_engine.learner.update_count == (
        updates_before + 1
    )

    def commit_pace_ghost(coordinator, key, *, token_start):
        content_id = coordinator.content_id(key)
        lru_key = b"l" * 32 + (0).to_bytes(4, "big")
        lru_content_id = coordinator.content_id(lru_key)
        assert coordinator.eviction_engine.select_victims(
            [
                (
                    lru_key,
                    {
                        "logical_content_id": lru_content_id,
                        "group_index": 0,
                        "expected_kv_groups": 1,
                        "last_access_step": 0,
                        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                        "pace_compiled_only": True,
                        "pace_chain_anchor_recency_clock": 12,
                    },
                ),
                (
                    key,
                    {
                        "logical_content_id": content_id,
                        "group_index": 0,
                        "expected_kv_groups": 1,
                        "last_access_step": 1,
                        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                        "pace_compiled_only": True,
                        "pace_chain_anchor_recency_clock": 1,
                    },
                )
            ],
            1,
            Tier.CPU,
            current_step=1,
            pressure=1.0,
        ) == [key]
        assert coordinator.eviction_engine.record_eviction(
            key, observation_step=1
        )
        coordinator.eviction_engine.finalize_eviction_decision(
            selected=[key], applied=[key]
        )
        return content_id

    # Missing Prefix-Break classification consumes the logical Ghost but must
    # not become a hidden generic-policy Ghost/reuse update.
    unknown_coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="pace",
    )
    unknown_key = b"u" * 32 + (0).to_bytes(4, "big")
    unknown_content = commit_pace_ghost(
        unknown_coordinator, unknown_key, token_start=0
    )
    generic_before = unknown_coordinator.engine.weights()
    pace_updates_before = (
        unknown_coordinator.eviction_engine.learner.update_count
    )
    unknown_coordinator.touch([unknown_key], req_id="unclassified")
    assert unknown_content not in (
        unknown_coordinator.eviction_engine.ghosts.evicted_registry
    )
    assert unknown_coordinator.engine.weights() == generic_before
    assert unknown_coordinator.eviction_engine.learner.update_count == (
        pace_updates_before
    )

    # Post-break feedback reaches the unchanged generic backing learner only
    # with the same quarter-scaled decay used by PACE selected-blame learning.
    false_coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="pace",
    )
    false_key = b"f" * 32 + (0).to_bytes(4, "big")
    false_content = commit_pace_ghost(
        false_coordinator, false_key, token_start=16
    )
    false_coordinator.begin_request("post-break")
    false_generation = false_coordinator._pace_prefix_break_generations[
        "post-break"
    ]
    false_coordinator._pace_prefix_break_tracker.observe_group_result(
        "post-break",
        b"earlier-miss",
        generation=false_generation,
        logical_position=0,
        group_index=0,
        expected_groups=1,
        missed=True,
    )
    false_coordinator._pace_prefix_break_tracker.observe_group_result(
        "post-break",
        false_content,
        generation=false_generation,
        logical_position=1,
        group_index=0,
        expected_groups=1,
        missed=True,
    )
    generic_feedback = []
    original_record_feedback = false_coordinator.engine.record_feedback

    def capture_generic_feedback(key, **kwargs):
        generic_feedback.append((key, dict(kwargs)))
        return original_record_feedback(key, **kwargs)

    false_coordinator.engine.record_feedback = capture_generic_feedback
    false_coordinator.touch([false_key], req_id="post-break")
    assert generic_feedback[-1][1]["ghost_hit"] is True
    assert generic_feedback[-1][1]["ghost_feedback_weight"] == pytest.approx(
        false_coordinator.eviction_engine.ghosts.last_feedback_scale
    )
    assert false_coordinator.eviction_engine.ghosts.last_feedback_scale == (
        pytest.approx(
            0.25
            * false_coordinator.eviction_engine.ghosts.last_feedback_weight
        )
    )
    false_coordinator.finish_request("post-break")

    # The physical LRU window may interleave KV groups.  PACE must rank one
    # logical block once, return exactly n physical victims from that block,
    # and consume exactly one logical Ghost recall after all groups are ready.
    class PACERecorder:
        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append({"event": event, **fields})

    grouped_recorder = PACERecorder()
    grouped_pace = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="pace",
        metrics_mode="summary",
        metrics=grouped_recorder,
    )
    head_content = b"h" * 32
    tail_content = b"t" * 32
    head_keys = [
        head_content + group.to_bytes(4, "big") for group in range(2)
    ]
    tail_keys = [
        tail_content + group.to_bytes(4, "big") for group in range(2)
    ]
    grouped_pace.observe_request(
        [*head_keys, *tail_keys], "grouped-past", 16
    )
    grouped_pace.finish_request("grouped-past")
    assert grouped_pace.eviction_engine.stage_access_role(
        head_content,
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
        observation_step=grouped_pace._step,
        chain_generation=101,
    )
    grouped_pace.eviction_engine.finish_feedback_chain(
        101,
        commit_allowed=True,
        current_pressure=grouped_pace._pace_pressure(),
    )
    grouped_cache = SAVERAdvisoryCachePolicy(4, grouped_pace)
    for block_index, key in enumerate(
        [head_keys[0], tail_keys[0], head_keys[1], tail_keys[1]]
    ):
        status = BlockStatus(block_index)
        status.ref_cnt = 0
        grouped_cache.insert(key, status)
    grouped_victims = grouped_cache.evict(2, set())
    assert grouped_victims is not None
    assert [key for key, _block in grouped_victims] == tail_keys
    assert list(grouped_pace.eviction_engine.ghosts.evicted_registry) == [
        tail_content
    ]
    grouped_updates_before = grouped_pace.eviction_engine.learner.update_count
    for key in tail_keys:
        grouped_pace.observe_lookup(key, "grouped-recall")
    grouped_pace.touch(tail_keys, req_id="grouped-recall")
    assert grouped_pace.eviction_engine.learner.update_count == (
        grouped_updates_before
    )
    grouped_pace.finish_request("grouped-recall")
    assert grouped_pace.eviction_engine.learner.update_count == (
        grouped_updates_before + 1
    )
    assert grouped_pace.eviction_engine.ghosts.total_recalls == 1
    grouped_evictions = [
        event
        for event in grouped_recorder.events
        if event["event"] == "policy_feedback"
        and event.get("feedback") == "eviction"
    ]
    assert len(grouped_evictions) == 2
    assert all(event["learner_staged"] for event in grouped_evictions)
    assert not any(event["learner_committed"] for event in grouped_evictions)
    assert {event["logical_content_id"] for event in grouped_evictions} == {
        tail_content.hex()
    }
    grouped_terminal_feedback = [
        event
        for event in grouped_recorder.events
        if event["event"] == "policy_feedback_transaction_closed"
    ]
    assert len(grouped_terminal_feedback) == 1
    assert grouped_terminal_feedback[0]["learner_commit_count"] == 1
    assert grouped_terminal_feedback[0]["resident_shadow_count"] == 1
    grouped_recalls = [
        event
        for event in grouped_recorder.events
        if event["event"] == "policy_feedback"
        and event.get("feedback") == "ghost_hit"
    ]
    assert len(grouped_recalls) == 1
    assert grouped_recalls[0]["ghost_feedback_scope"] == "logical_content"

    grouped = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="pace",
        metrics_mode="diagnostic",
    )
    grouped_content = b"g" * 32
    grouped_key_0 = grouped_content + (0).to_bytes(4, "big")
    grouped_key_1 = grouped_content + (1).to_bytes(4, "big")
    grouped.mark_cpu_resident(grouped_key_0, True)
    grouped.mark_cpu_resident(grouped_key_1, False)
    grouped.observe_lookup(grouped_key_0, "partial-groups")
    assert grouped._pace_pressure_samples == 0
    assert grouped._pace_recent_miss_pressure is None
    assert grouped._pace_prefix_break_tracker.snapshot()["outcome_count"] == 0
    grouped.observe_lookup(grouped_key_1, "partial-groups")
    assert grouped._pace_pressure_samples == 1
    assert grouped._pace_recent_miss_pressure == 1.0
    assert grouped._pace_prefix_break_tracker.snapshot()["outcome_count"] == 1
    grouped.finish_request("partial-groups")

    grouped_hit = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="pace",
        metrics_mode="diagnostic",
    )
    grouped_hit.mark_cpu_resident(grouped_key_0, True)
    grouped_hit.mark_cpu_resident(grouped_key_1, True)
    grouped_hit.observe_lookup(grouped_key_0, "complete-groups")
    assert grouped_hit._pace_pressure_samples == 0
    grouped_hit.observe_lookup(grouped_key_1, "complete-groups")
    assert grouped_hit._pace_pressure_samples == 1
    assert grouped_hit._pace_recent_miss_pressure == 0.0
    # A successful complete logical result now remains pending long enough for
    # the true-ready boundary to consume its prefix/scatter access role.
    assert grouped_hit._pace_prefix_break_tracker.snapshot()["outcome_count"] == 1

    pending_engine = PACEEvictionEngine()
    pending_candidates = [
        (
            "pending",
            {
                "token_start": 16,
                "token_count": 16,
                "last_access_step": 0,
                "access_count": 1,
            },
        )
    ]
    assert pending_engine.select_victims(
        pending_candidates,
        1,
        Tier.CPU,
        current_step=1,
        pressure=1.0,
    ) == ["pending"]
    # Even an empty next decision is a transaction boundary and abandons the
    # previous unapplied proposal.
    assert pending_engine.select_victims(
        [],
        0,
        Tier.CPU,
        current_step=2,
        pressure=1.0,
    ) == []
    assert pending_engine.record_eviction("pending") is False
    assert pending_engine.ghosts.evicted_registry == {}

    fallback_saver = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="saver",
        metrics_mode="summary",
    )
    fallback_key = b"f" * 32 + (0).to_bytes(4, "big")
    fallback_saver.mark_cpu_resident(fallback_key, True)
    fallback_saver.record_eviction(fallback_key)
    assert fallback_saver.eviction_engine.ghosts.evicted_registry == {}


def test_ghost_pace_v12_anchor_hot_path_is_strict_and_transactional():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="pace")
    prefix_key = b"p" * 32 + (0).to_bytes(4, "big")
    suffix_key = b"s" * 32 + (0).to_bytes(4, "big")
    coordinator.observe_request([prefix_key, suffix_key], "active", 16)
    prefix_state = coordinator._states[prefix_key]
    assert coordinator.snapshot(prefix_key).dependent_count == 1
    assert not hasattr(prefix_state, "pace_frontier_tier")
    assert not hasattr(prefix_state, "pace_reuse_tier")

    shifted = SAVERPolicyCoordinator(block_tokens=16, policy_mode="pace")
    first = b"1" * 32 + (0).to_bytes(4, "big")
    second = b"2" * 32 + (0).to_bytes(4, "big")
    shifted.observe_request([first, second], "old-order", 16)
    shifted.finish_request("old-order")
    shifted.mark_cpu_resident(first, True)
    shifted.mark_cpu_resident(second, True)
    shifted.observe_request([second, first], "new-order", 16)
    for key in (second, first):
        shifted.observe_lookup(key, "new-order")
        shifted.touch([key], req_id="new-order")
    shifted.finish_request("new-order")
    shifted_anchor = shifted.eviction_engine.chain_anchor_recency
    assert shifted_anchor.snapshot()["order_aborts"] == 0
    second_clock = shifted_anchor.recency_clock(
        shifted.content_id(second), step=shifted._step
    )
    first_clock = shifted_anchor.recency_clock(
        shifted.content_id(first), step=shifted._step
    )
    assert second_clock == first_clock
    assert second_clock > 0

    engine = PACEEvictionEngine()
    assert engine.stage_access_role(
        "rolled-back",
        token_start=0,
        access_role=PACE_ACCESS_SCATTER_HIT,
        observation_step=1,
        chain_generation=9,
    )
    assert engine.chain_anchor_recency_clock("rolled-back", current_step=1) == 0
    engine.finish_feedback_chain(
        9, commit_allowed=False, current_pressure=1.0
    )
    assert engine.chain_anchor_recency_clock("rolled-back", current_step=1) == 0
    clock_only = PACEEvictionEngine()
    assert clock_only.stage_access_role(
        "aborted-before-finish",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
        observation_step=1,
        chain_generation=20,
    )
    assert clock_only.abort_feedback_chain(20, "descriptor_abort") is True
    assert clock_only.chain_anchor_recency.snapshot()["generation_clock"] == 0
    assert clock_only.finish_feedback_chain(
        20, commit_allowed=False, current_pressure=1.0
    ) == ()
    assert clock_only.chain_anchor_recency.snapshot()["generation_clock"] == 20
    candidates = [
        (
            "keep",
            {
                "last_access_step": 0,
                "logical_content_id": "keep",
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 12,
            },
        ),
        (
            "victim",
            {
                "last_access_step": 0,
                "logical_content_id": "victim",
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 1,
            },
        ),
    ]

    captured_weights = engine.compiled_weights(1.0)
    assert engine.select_victims(
        candidates,
        1,
        Tier.CPU,
        current_step=64,
        pressure=1.0,
        compiled_weights=captured_weights,
    ) == ["victim"]
    assert engine.ghosts.evicted_registry == {}
    assert engine.record_eviction("victim", observation_step=64)
    assert engine.finalize_eviction_decision(
        selected=["victim"], applied=["victim"]
    ) == {"ghosts": 1, "shadows": 1}
    assert list(engine.ghosts.evicted_registry) == ["victim"]
    assert engine.on_access(
        "victim",
        {
            "prefix_break_recall": "true",
            "pace_chain_generation": 1,
        },
        current_step=65,
    )
    assert engine.learner.update_count == 0
    assert engine.finish_feedback_chain(
        1,
        commit_allowed=True,
        current_pressure=1.0,
    )
    assert engine.learner.update_count == 1

    with pytest.raises(ValueError, match="stale"):
        engine.select_victims(
            candidates,
            1,
            Tier.CPU,
            current_step=66,
            pressure=1.0,
            compiled_weights=captured_weights,
        )

    raw_mixed = [(key, dict(meta)) for key, meta in candidates]
    raw_mixed[0][1]["reuse_count"] = 3
    with pytest.raises(ValueError, match="contains raw state"):
        engine.select_victims(
            raw_mixed,
            1,
            Tier.CPU,
            current_step=66,
            pressure=1.0,
        )

    stale_recency = [(key, dict(meta)) for key, meta in candidates]
    stale_recency[0][1]["pace_recency_tier"] = 0
    with pytest.raises(ValueError, match="legacy compiled"):
        engine.select_victims(
            stale_recency,
            1,
            Tier.CPU,
            current_step=66,
            pressure=1.0,
        )

    malformed_geometry = [(key, dict(meta)) for key, meta in candidates]
    malformed_geometry[0][1]["expected_kv_groups"] = True
    with pytest.raises(ValueError, match="must be an integer"):
        engine.select_victims(
            malformed_geometry,
            1,
            Tier.CPU,
            current_step=66,
            pressure=1.0,
        )

    third_compiled = {
        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
        "pace_compiled_only": True,
        "pace_chain_anchor_recency_clock": 2,
    }
    bypass_candidates = [
        *candidates,
        (
            "third",
            {
                "last_access_step": 0,
                "logical_content_id": "third",
                "group_index": 0,
                "expected_kv_groups": 1,
                **third_compiled,
            },
        ),
    ]
    bypass = PACEEvictionEngine()
    assert bypass.select_victims(
        bypass_candidates,
        2,
        Tier.CPU,
        current_step=64,
        pressure=0.0,
    ) == ["keep", "victim"]
    assert bypass.record_eviction("keep", observation_step=64)
    assert bypass.record_eviction("victim", observation_step=64)
    assert bypass.finalize_eviction_decision(
        selected=["keep", "victim"], applied=["keep", "victim"]
    ) == {"ghosts": 1, "shadows": 1}
    assert bypass.ghosts.evicted_registry["keep"]["selected_expert"] == (
        "recency"
    )


def test_ghost_pace_v12_ordinary_single_group_uses_trusted_pair_stream(monkeypatch):
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="pace")
    keys = [
        bytes([index + 1]) * 32 + (0).to_bytes(4, "big")
        for index in range(3)
    ]
    coordinator.observe_request(keys, "trusted-pairs", 16)
    coordinator.update_cpu_pressure(1.0)
    coordinator._pace_recent_miss_pressure = 1.0
    for index, key in enumerate(keys[:2]):
        coordinator.eviction_engine.stage_access_role(
            coordinator.content_id(key),
            token_start=index * 16,
            access_role=(
                PACE_ACCESS_PREFIX_HIT
                if index == 0
                else PACE_ACCESS_SCATTER_HIT
            ),
            observation_step=coordinator._step,
            chain_generation=1,
        )
    coordinator.eviction_engine.finish_feedback_chain(
        1, commit_allowed=True, current_pressure=1.0
    )

    def forbidden_metadata(*_args, **_kwargs):
        raise AssertionError("ordinary PACE allocated strict candidate metadata")

    monkeypatch.setattr(coordinator, "_pace_candidate_meta", forbidden_metadata)
    statuses = [(key, BlockStatus(index)) for index, key in enumerate(keys)]
    selected = coordinator.rank_eviction_candidates(statuses, 1)
    assert selected == [keys[2]]
    assert coordinator._eviction_meta == {keys[2]: {}}
    coordinator.record_eviction(keys[2])
    coordinator.record_eviction_decision_closed(
        decision_id=None,
        selected=[keys[2]],
        applied=[keys[2]],
    )
    assert coordinator.content_id(keys[2]) in (
        coordinator.eviction_engine.ghosts.evicted_registry
    )


def test_pace_request_binding_keeps_current_utility_diagnostic_compact():
    class EventRecorder:
        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append({"event": event, **fields})

    recorder = EventRecorder()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="pace",
        metrics_mode="diagnostic",
        metrics=recorder,
    )
    content_a = b"a" * 32
    content_b = b"b" * 32
    keys_a = [content_a + group.to_bytes(4, "big") for group in range(2)]
    keys_b = [content_b + group.to_bytes(4, "big") for group in range(2)]
    ordered_keys = [keys_a[0], keys_b[0], keys_a[1], keys_b[1]]
    coordinator.observe_request(ordered_keys, "active", 16)

    candidates = []
    for block_index, key in enumerate(ordered_keys):
        status = BlockStatus(block_index)
        status.ref_cnt = 0
        candidates.append((key, status))
    selected = coordinator.rank_eviction_candidates(candidates, 1)
    coordinator.record_eviction_decision(
        resident_blocks=candidates,
        protected=set(),
        candidates=candidates,
        selected=selected,
        n=1,
        capacity_blocks=4,
        candidate_limit=64,
        native_scan_window_truncated=False,
    )
    decision = next(
        event
        for event in recorder.events
        if event["event"] == "policy_eviction_decision"
    )
    expected_dependents = {
        coordinator.key_text(key): int(key in keys_a) for key in ordered_keys
    }
    for row in decision["candidate_signals"]:
        signals = row["policy_signals"]
        assert signals["dependent_count"] == expected_dependents[row["key_id"]]
        assert "pace_compiled_raw_state" not in signals
        assert "pace_position_known" not in signals
        assert signals["pace_compiled_contract"] == (
            PACE_COMPILED_STATE_CONTRACT
        )
        assert signals["pace_compiled_only"] is True
        assert signals["pace_chain_anchor_recency_clock"] == 0


def test_pace_incremental_lookup_does_not_compile_v6_frontier_state():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="pace",
        metrics_mode="diagnostic",
    )
    keys = [bytes([index]) * 32 + (0).to_bytes(4, "big") for index in range(16)]
    for key in keys:
        coordinator.observe_lookup(key, "incremental")

    first_state = coordinator._states[keys[0]]
    assert coordinator.snapshot(keys[0]).dependent_count == 15
    assert not hasattr(first_state, "pace_dependent_count")
    assert not hasattr(first_state, "pace_frontier_tier")
    assert set(coordinator._pace_candidate_meta(keys[0], first_state)) == {
        "last_access_step",
        "logical_content_id",
        "group_index",
        "expected_kv_groups",
        "pace_compiled_contract",
        "pace_compiled_only",
        "pace_chain_anchor_recency_clock",
    }


@pytest.mark.parametrize("pressure", [0.0, 1.0])
@pytest.mark.parametrize(
    "defect",
    [
        "missing_anchor_clock",
        "legacy_recency",
        "invalid_compiled_only",
        "invalid_anchor_clock",
        "malformed_geometry",
    ],
)
def test_ghost_pace_v12_coverage_defects_fail_closed_at_all_pressures(pressure, defect):
    engine = PACEEvictionEngine()
    metadata = {
        "last_access_step": 0,
        "logical_content_id": "bad",
        "group_index": 0,
        "expected_kv_groups": 1,
    }
    valid_metadata = {
        "last_access_step": 0,
        "logical_content_id": "good",
        "group_index": 0,
        "expected_kv_groups": 1,
        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
        "pace_compiled_only": True,
        "pace_chain_anchor_recency_clock": 7,
    }
    if defect == "missing_anchor_clock":
        metadata["pace_compiled_contract"] = PACE_COMPILED_STATE_CONTRACT
        metadata["pace_compiled_only"] = True
    elif defect == "legacy_recency":
        metadata["pace_recency_tier"] = 4
    else:
        metadata.update(
            {
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 7,
            }
        )
        if defect == "invalid_compiled_only":
            metadata["pace_compiled_only"] = False
        elif defect == "invalid_anchor_clock":
            metadata["pace_chain_anchor_recency_clock"] = 1 << 63
        else:
            metadata["expected_kv_groups"] = True

    with pytest.raises(ValueError):
        engine.select_victims(
            [("good", valid_metadata), ("bad", metadata)],
            2,
            Tier.CPU,
            current_step=8,
            pressure=pressure,
        )
    assert engine._pending_evictions == {}
    assert engine._selection_count == 0
    assert engine._lru_bypass_count == 0
    assert engine.record_eviction("good") is False
    assert engine.record_eviction("bad") is False
    assert engine.ghosts.evicted_registry == {}


def test_pace_scheduler_access_step_closes_snapshot_without_changing_recall():
    engine = PACEEvictionEngine()
    candidate = [
        (
            "victim",
            {
                "last_access_step": 0,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 12,
            },
        ),
        (
            "utility-victim",
            {
                "last_access_step": 9,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 1,
            },
        ),
    ]
    assert engine.select_victims(
        candidate,
        1,
        Tier.CPU,
        current_step=10,
        pressure=0.0,
    ) == ["victim"]
    assert engine.record_eviction("victim", observation_step=10)
    engine.finalize_eviction_decision(
        selected=["victim"], applied=["victim"]
    )
    assert engine.on_access(
        "victim",
        {
            "prefix_break_recall": "true",
            "pace_chain_generation": 1,
        },
        current_step=14,
    ) is True
    assert engine.ghosts.last_feedback_weight == pytest.approx(2 ** (-4 / 64))
    assert engine.learner.update_count == 0
    assert engine.finish_feedback_chain(
        1,
        commit_allowed=True,
        current_pressure=0.0,
    )
    assert engine.learner.update_count == 1
    assert engine.ghosts.total_recalls == 1
    assert engine.on_access("victim", current_step=12) is False
    assert engine.learner.update_count == 1
    assert engine.ghosts.total_recalls == 1

    snapshot = engine.snapshot(pressure=0.0, pressure_available=True)
    assert snapshot["current_step"] == 14
    restored = PACEEvictionEngine.from_snapshot(
        snapshot, selection_only=True
    )
    assert restored.snapshot(pressure=0.0)["current_step"] == 14
    assert restored.on_access("missing") is False
    assert restored.snapshot(pressure=0.0)["current_step"] == 15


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
