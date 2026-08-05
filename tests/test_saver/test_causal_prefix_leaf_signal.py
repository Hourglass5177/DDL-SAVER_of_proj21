from __future__ import annotations

from copy import deepcopy

import pytest

from experiments.policy_replay.causal_prefix_leaf_signal import (
    BlockGeometry,
    CausalPrefixTopology,
    ResidentBlock,
    build_causal_prefix_leaf_report,
    build_signal_gate,
    replay_causal_prefix_leaf_signal,
    select_causal_prefix_leaf,
)
from experiments.policy_replay.contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    ContractError,
)


def _rows(requests):
    rows = []
    for request_index, (request_id, content_ids) in enumerate(requests):
        for position, content_id in enumerate(content_ids):
            rows.append(
                {
                    "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
                    "event_seq": len(rows),
                    "request_id": request_id,
                    "arrival_offset_us": request_index,
                    "logical_content_id": content_id,
                    "token_start": position * 16,
                    "token_count": 16,
                    "expected_group_indices": [0],
                    "logical_bytes": 16,
                    "access_kind": "request_logical_block",
                    "metadata": {
                        "phase": "shift",
                        "scenario": "rag",
                    },
                }
            )
    return rows


def _block(content_id):
    return ResidentBlock(
        content_id=content_id,
        geometry=BlockGeometry(16, 16, (0,)),
        last_access_event_seq=0,
    )


def _baseline(replay, access_sha="a" * 64, capacity=32):
    return {
        "identity": {
            "policy_id": "lru-reference.v1",
            "trace_role": "calibration",
            "replay_mode": "logical_production_bounded",
            "capacity_bytes": capacity,
            "access_stream_sha256": access_sha,
        },
        "metrics": deepcopy(replay["metrics"]["lru"]),
    }


def _segment(eligible, continuous):
    return {
        "request_count": 1,
        "eligible_prefix_tokens": eligible,
        "ordinary_hit_tokens": continuous,
        "continuous_prefix_hit_tokens": continuous,
        "ordinary_hit_rate": continuous / eligible,
        "continuous_prefix_hit_rate": continuous / eligible,
    }


def test_current_request_edges_are_invisible_until_next_request():
    replay = replay_causal_prefix_leaf_signal(
        _rows((("r0", ("a", "b", "x")), ("r1", ("a",)))),
        capacity_bytes=32,
    )
    assert replay["selection"]["capacity_decision_count"] == 2
    assert replay["selection"]["adaptive_leaf_action_count"] == 1
    assert replay["selection"]["fallback_reason_counts"] == {
        "no_reachable_descendant": 1
    }


def test_selector_chooses_oldest_reachable_descendant_leaf_and_no_edge_is_lru():
    topology = CausalPrefixTopology()
    window = [_block("a"), _block("b"), _block("c")]
    no_edge = select_causal_prefix_leaf(
        window,
        topology=topology,
        incoming_geometry=BlockGeometry(16, 16, (0,)),
        required_free_bytes=16,
    )
    assert no_edge.selected_content_id == "a"
    topology.commit_request(("a", "b", "c"))
    leaf = select_causal_prefix_leaf(
        window,
        topology=topology,
        incoming_geometry=BlockGeometry(16, 16, (0,)),
        required_free_bytes=16,
    )
    assert leaf.selected_content_id == "c"
    assert leaf.adaptive is True


def test_conflicting_edge_is_censored_and_partial_transaction_fails_closed():
    topology = CausalPrefixTopology()
    topology.commit_request(("a", "b"))
    topology.commit_request(("c", "b"))
    assert topology.parent_of("b") == "a"
    assert topology.snapshot()["edge_censor_count"] == 1

    rows = _rows((("r0", ("a", "b")),))
    rows[1]["token_start"] = 32
    with pytest.raises(ContractError, match="token positions"):
        replay_causal_prefix_leaf_signal(rows, capacity_bytes=32)


def test_rolling_metrics_follow_the_candidate_resident_loop():
    replay = replay_causal_prefix_leaf_signal(
        _rows((("r0", ("a", "b")), ("r1", ("x",)), ("r2", ("a", "b")))),
        capacity_bytes=32,
    )
    assert replay["metrics"]["lru"]["overall"][
        "continuous_prefix_hit_tokens"
    ] == 0
    assert replay["metrics"]["candidate"]["overall"][
        "continuous_prefix_hit_tokens"
    ] == 16


def test_baseline_mismatch_prevents_adjudication():
    replay = replay_causal_prefix_leaf_signal(
        _rows((("r0", ("a", "b")), ("r1", ("a",)))),
        capacity_bytes=32,
    )
    baseline = _baseline(replay)
    baseline["metrics"]["overall"]["ordinary_hit_tokens"] += 16
    with pytest.raises(ContractError, match="baseline mismatch"):
        build_causal_prefix_leaf_report(
            replay,
            baseline_evaluation=baseline,
            access_sha256="a" * 64,
            baseline_evaluation_sha256="b" * 64,
            capacity_bytes=32,
            repository_commit="c" * 40,
            repository_dirty=True,
            argv=["runner"],
        )


def test_fixed_signal_gate_requires_every_preregistered_threshold():
    scenarios = ("agent", "code", "cold", "conversation", "multi", "rag")
    baseline = {
        "overall": _segment(10_000, 5_000),
        "by_phase": {
            phase: _segment(10_000, 5_000)
            for phase in ("shift", "adapt", "recall")
        },
        "by_scenario": {
            scenario: _segment(10_000, 5_000) for scenario in scenarios
        },
    }
    candidate = {
        "overall": _segment(10_000, 5_050),
        "by_phase": {
            phase: _segment(10_000, 5_100)
            for phase in ("shift", "adapt", "recall")
        },
        "by_scenario": {
            scenario: _segment(10_000, 5_050) for scenario in scenarios
        },
    }
    passed = build_signal_gate(
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        adaptive_leaf_action_count=1_000,
        baseline_exact=True,
    )
    assert passed["signal_go"] is True
    failed = build_signal_gate(
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        adaptive_leaf_action_count=999,
        baseline_exact=True,
    )
    assert failed["signal_go"] is False
