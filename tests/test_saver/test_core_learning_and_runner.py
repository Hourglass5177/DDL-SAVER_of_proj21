"""Minimal checks for optional learner isolation and runner identity helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.scoring.ghost_tracker import GhostTracker
from src.runtime.saver_bench import _effective_policy_mode, _saver_same_boundary_request_id, _single_result_policy_config
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator


def test_ghost_events_are_consumed_once_and_ftrl_update_is_bounded():
    ghosts, learner = GhostTracker(), FTRLLearner()
    ghosts.record_eviction("block", layer=0, dimension_scores={"recency": 2})
    assert ghosts.check_ghost("block") == (True, 0)
    pending = ghosts.consume_pending(0)
    before = learner.get_weights(0).copy()
    assert learner.update(0, pending)
    assert np.isclose(learner.get_weights(0).sum(), 1)
    assert not learner.update(0, ghosts.consume_pending(0))
    assert not np.array_equal(before, learner.get_weights(0))


def test_lru_disables_learning_events_while_saver_keeps_explicit_feedback_path():
    lru = SAVEREvictionEngine(shared_state=False)
    lru.disable_ftrl_updates()
    before = lru.ftrl.get_weights(0).copy()
    lru.record_eviction("x", {"token_start": 0})
    assert lru.on_access("x") is True
    assert np.array_equal(lru.ftrl.get_weights(0), before)
    saver = SAVEREvictionEngine(shared_state=False)
    saver.record_eviction("x", {"token_start": 0})
    assert saver.on_access("x") is True


def test_summary_policy_telemetry_batches_hot_events_without_losing_counts():
    class Metrics:
        mode = "summary"

        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(block_tokens=16, metrics=metrics)
    for _ in range(3):
        coordinator._record(
            "policy_decision",
            action="load",
            accepted=True,
            target_tier="GPU",
            backing_tier="none",
            reason="accepted",
            unavailable_fields=["load_cost_us"],
        )
        coordinator._record(
            "policy_feedback",
            feedback="reuse",
            success=True,
        )
    assert metrics.events == []
    coordinator.flush_metric_summary()
    assert metrics.events == [
        (
            "policy_decision",
            {
                "action": "load",
                "accepted": True,
                "target_tier": "GPU",
                "backing_tier": "none",
                "reason": "accepted",
                "unavailable_fields": ["load_cost_us"],
                "decision_count": 3,
                "logical_blocks": 0,
                "physical_blocks": 0,
                "batched": True,
            },
        ),
        (
            "policy_feedback",
            {
                "feedback": "reuse",
                "success": True,
                "event_count": 3,
                "batched": True,
            },
        ),
    ]


def test_lru_summary_flushes_each_finished_request_instead_of_growing_by_id():
    class Metrics:
        mode = "summary"

        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="lru",
    )
    coordinator._record(
        "policy_decision",
        request_id="first",
        action="store",
        accepted=True,
        target_tier="CPU",
        backing_tier="none",
        reason="accepted",
        unavailable_fields=[],
    )
    coordinator.finish_request("first")
    assert coordinator._metric_summary == {}
    assert metrics.events[0][1]["request_id"] == "first"

    coordinator._record(
        "policy_decision",
        request_id="second",
        action="store",
        accepted=True,
        target_tier="CPU",
        backing_tier="none",
        reason="accepted",
        unavailable_fields=[],
    )
    coordinator.finish_request("second")
    assert coordinator._metric_summary == {}
    assert [fields["request_id"] for _event, fields in metrics.events] == [
        "first",
        "second",
    ]


def test_runner_policy_identity_and_pair_request_ids_are_explicit_and_unique():
    saver_args = SimpleNamespace(connector_mode="saver-offload", no_ghost_ftrl=False)
    lru_args = SimpleNamespace(connector_mode="saver-offload", ablation="no_ghost_ftrl")
    assert _effective_policy_mode(saver_args.connector_mode, None) == "saver"
    assert _effective_policy_mode(lru_args.connector_mode, "no_ghost_ftrl") == "lru"
    assert _single_result_policy_config(lru_args)["effective_policy_mode"] == "lru"
    assert _saver_same_boundary_request_id(0, "primer") != _saver_same_boundary_request_id(0, "candidate")


def test_same_boundary_gate_rejects_candidate_with_gpu_local_tokens_before_promotion():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    try:
        manager.bind_diagnostic_candidate(request_id="candidate", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=1, require_gpu_local_absent=True)
    except ValueError as error:
        assert str(error) == "gpu_local_tokens_present"
    else:
        raise AssertionError("GPU-local candidate must fail closed")
    assert manager._diagnostic_candidates["candidate"].failed_reason == "gpu_local_tokens_present"


def test_same_boundary_binding_is_idempotent_but_conflict_closes_candidate():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    base = dict(request_id="r", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=0, require_gpu_local_absent=True)
    assert manager.bind_diagnostic_candidate(**base) is True
    assert manager.bind_diagnostic_candidate(**base) is True
    changed = dict(base, pair_nonce="other")
    assert manager.bind_diagnostic_candidate(**changed) is False
    assert "r" in manager._promotion_bypass


@pytest.mark.parametrize("field, value", [("schema", "wrong"), ("pair_index", True), ("gpu_local_tokens", True), ("require_gpu_local_absent", False)])
def test_same_boundary_binding_rejects_malformed_identity(field, value):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    values = dict(request_id="r", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=0, require_gpu_local_absent=True)
    values[field] = value
    with pytest.raises(ValueError, match="invalid"):
        manager.bind_diagnostic_candidate(**values)
