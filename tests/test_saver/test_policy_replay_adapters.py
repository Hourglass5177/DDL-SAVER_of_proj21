"""Contract tests for offline-only replacement policy adapters."""

from __future__ import annotations

import math

import pytest

from experiments.policy_replay.__main__ import build_parser, main as policy_replay_main
from experiments.policy_replay.artifacts import build_cost_profile
from experiments.policy_replay.contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    load_json,
    write_json,
    write_jsonl,
)
from experiments.policy_replay.materialize import build_access_stream
from experiments.policy_replay.policies import (
    ByteAwareARCPolicy,
    SIEVEPolicy,
    ValueDensityPolicy,
    create_policy,
)
from experiments.policy_replay.replay import (
    EvictionContext,
    LRUPolicy,
    PolicyAccessEvent,
    ReplayConfig,
    ReplayError,
    ReplayFeedback,
    ResidentCandidate,
    VictimDecision,
    replay_access_stream,
)


def _event(
    event_seq: int,
    content_id: str,
    *,
    logical_bytes: int = 1,
    token_count: int = 1,
) -> PolicyAccessEvent:
    return PolicyAccessEvent(
        event_seq=event_seq,
        arrival_offset_us=event_seq,
        logical_content_id=content_id,
        token_start=event_seq,
        token_count=token_count,
        expected_group_indices=(0,),
        logical_bytes=logical_bytes,
    )


def _candidate(
    content_id: str,
    *,
    logical_bytes: int = 1,
    last_access_event_seq: int = 0,
    access_count: int = 1,
) -> ResidentCandidate:
    return ResidentCandidate(
        logical_content_id=content_id,
        logical_bytes=logical_bytes,
        token_count=1,
        expected_group_indices=(0,),
        last_access_event_seq=last_access_event_seq,
        access_count=access_count,
    )


def _context(
    candidates: tuple[ResidentCandidate, ...],
    *,
    event_seq: int,
    required_free_bytes: int = 1,
    truncated: bool = False,
) -> EvictionContext:
    return EvictionContext(
        decision_seq=0,
        event_seq=event_seq,
        required_free_bytes=required_free_bytes,
        resident_set_hash="resident-hash",
        candidates=candidates,
        candidate_window_truncated=truncated,
    )


def _insert(policy, event: PolicyAccessEvent) -> None:
    policy.on_access(event)
    policy.on_feedback(
        ReplayFeedback(
            event.event_seq,
            "miss_insert",
            True,
            (event.logical_content_id,),
        )
    )


def _hit(policy, event: PolicyAccessEvent) -> None:
    policy.on_access(event)
    policy.on_feedback(
        ReplayFeedback(
            event.event_seq,
            "hit",
            True,
            (event.logical_content_id,),
        )
    )


def _cost_profile(*, model: str = "tiny-model", recompute_us: float | None = 100.0):
    samples = []
    if recompute_us is not None:
        samples.append(
            {
                "action": "recompute",
                "duration_us": recompute_us,
                "unit": "physical_logical_block",
            }
        )
    return build_cost_profile(
        identity={
            "commit": "test",
            "model": model,
            "context": "unit",
            "resource": "cpu-replay",
        },
        samples=samples,
    )


def _access_row(event_seq: int, content_id: str, *, logical_bytes: int = 1):
    return {
        "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
        "event_seq": event_seq,
        "request_id": f"request-{event_seq}",
        "arrival_offset_us": event_seq,
        "logical_content_id": content_id,
        "token_start": 0,
        "token_count": 1,
        "expected_group_indices": [0],
        "logical_bytes": logical_bytes,
        "access_kind": "request_logical_block",
        "metadata": {},
    }


def _qwen_prefix_chain_phase_shift_rows():
    """Small replay vector shaped like the diagnosed Qwen prefix chains.

    Every request has three shared 16-token chain blocks followed by two
    request-unique tail blocks.  Four requests reuse one phase prefix before
    the workload moves to a disjoint prefix family.  Five logical blocks fit
    in the cache, matching one complete request but not both phases.
    """

    rows = []
    event_seq = 0
    logical_block_bytes = 2_359_296
    for phase in range(2):
        prefix = [f"phase-{phase}-prefix-{index}" for index in range(3)]
        for request_index in range(4):
            request_id = f"phase-{phase}-request-{request_index}"
            content_ids = prefix + [
                f"phase-{phase}-request-{request_index}-tail-{index}"
                for index in range(2)
            ]
            for block_index, content_id in enumerate(content_ids):
                rows.append(
                    {
                        "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
                        "event_seq": event_seq,
                        "request_id": request_id,
                        "arrival_offset_us": request_index + phase * 4,
                        "logical_content_id": content_id,
                        "token_start": block_index * 16,
                        "token_count": 16,
                        "expected_group_indices": [0],
                        "logical_bytes": logical_block_bytes,
                        "access_kind": "request_logical_block",
                        "metadata": {
                            "diagnostic_shape": "qwen-prefix-chain-phase-shift",
                        },
                    }
                )
                event_seq += 1
    return rows


def test_sieve_hit_only_marks_visited_and_scan_clears_before_eviction():
    policy = SIEVEPolicy()
    for sequence, content_id in enumerate(("a", "b", "c")):
        _insert(policy, _event(sequence, content_id))
    assert policy._queue == ["a", "b", "c"]

    _hit(policy, _event(3, "a"))
    assert policy._queue == ["a", "b", "c"]
    assert policy._visited["a"] is True

    decision = policy.select_victims(
        _context(
            tuple(_candidate(content_id) for content_id in ("a", "b", "c")),
            event_seq=4,
        )
    )
    assert decision.logical_content_ids == ("b",)
    assert decision.candidate_scores == {"a": None, "b": 2, "c": None}
    assert policy.last_scan_steps == 2
    assert decision.policy_state_digest

    policy.on_feedback(ReplayFeedback(4, "evict", True, ("b",)))
    assert policy._queue == ["a", "c"]
    assert policy._visited["a"] is False


def test_sieve_releases_variable_bytes_and_respects_bounded_candidates():
    policy = SIEVEPolicy()
    for sequence, (content_id, size) in enumerate(
        (("a", 4), ("b", 2), ("c", 3))
    ):
        _insert(policy, _event(sequence, content_id, logical_bytes=size))
    decision = policy.select_victims(
        _context(
            (
                _candidate("b", logical_bytes=2),
                _candidate("c", logical_bytes=3),
            ),
            event_seq=3,
            required_free_bytes=5,
            truncated=True,
        )
    )
    assert decision.logical_content_ids == ("b", "c")
    assert decision.reason == "sieve_first_unvisited_bounded"


def test_sieve_replay_is_semantically_deterministic():
    rows = [
        _access_row(0, "a"),
        _access_row(1, "b"),
        _access_row(2, "c"),
        _access_row(3, "a"),
        _access_row(4, "d"),
    ]
    first = replay_access_stream(
        rows,
        policy=SIEVEPolicy(),
        config=ReplayConfig(capacity_bytes=3),
    )
    second = replay_access_stream(
        rows,
        policy=SIEVEPolicy(),
        config=ReplayConfig(capacity_bytes=3),
    )
    assert first.decision_rows[0]["selected_logical_ids"] == ["b"]
    assert (
        first.summary["decision_semantic_sha256"]
        == second.summary["decision_semantic_sha256"]
    )


def test_qwen_prefix_chain_phase_shift_freezes_sieve_regression_and_density_recovery():
    rows = _qwen_prefix_chain_phase_shift_rows()
    capacity_bytes = 5 * 2_359_296
    results = {
        name: replay_access_stream(
            rows,
            policy=policy,
            config=ReplayConfig(capacity_bytes=capacity_bytes),
        )
        for name, policy in (
            ("lru", LRUPolicy()),
            ("sieve", SIEVEPolicy()),
            ("value-density", ValueDensityPolicy()),
        )
    }

    assert results["lru"].summary["logical_hits"] == 18
    assert results["sieve"].summary["logical_hits"] == 9
    assert results["value-density"].summary["logical_hits"] == 18
    assert all(
        not row["fallback_reason"]
        for result in results.values()
        for row in result.decision_rows
    )

    # At the second phase, exact SIEVE preserves the old visited prefix long
    # enough that the hand starts evicting the newly inserted phase prefix.
    sieve_decision = next(
        row
        for row in results["sieve"].decision_rows
        if row["event_seq"] == 22
    )
    assert sieve_decision["selected_logical_ids"] == ["phase-1-prefix-0"]
    assert {
        "phase-0-prefix-0",
        "phase-0-prefix-1",
        "phase-0-prefix-2",
    }.issubset(sieve_decision["candidate_window_ids"])
    assert all(
        sieve_decision["candidate_scores"][f"phase-0-prefix-{index}"] is None
        for index in range(3)
    )

    # The no-cost path keeps cost scores unknown, but inverse-cubic historical
    # frequency decay makes the stale count-four prefix less valuable than a
    # recently inserted count-one prefix.
    density_decision = next(
        row
        for row in results["value-density"].decision_rows
        if row["event_seq"] == 22
    )
    candidates = {
        row["logical_content_id"]: row
        for row in density_decision["candidate_rows"]
    }
    assert density_decision["selected_logical_ids"] == ["phase-0-prefix-1"]
    assert candidates["phase-0-prefix-1"]["access_count"] == 4
    assert candidates["phase-1-prefix-0"]["access_count"] == 1
    assert (
        density_decision["reason"]
        == "value_density_cost_unavailable_decayed_frequency_recency"
    )


def test_byte_aware_arc_tracks_t1_t2_ghosts_and_adapts_p():
    policy = ByteAwareARCPolicy()
    _insert(policy, _event(0, "a"))
    _insert(policy, _event(1, "b"))
    _hit(policy, _event(2, "a"))
    assert list(policy._t1) == ["b"]
    assert list(policy._t2) == ["a"]

    policy.on_access(_event(3, "c"))
    decision = policy.select_victims(
        _context(
            (_candidate("b"), _candidate("a", last_access_event_seq=2, access_count=2)),
            event_seq=3,
        )
    )
    assert decision.logical_content_ids == ("b",)
    policy.on_feedback(ReplayFeedback(3, "evict", True, ("b",)))
    policy.on_feedback(ReplayFeedback(3, "miss_insert", True, ("c",)))
    assert list(policy._b1) == ["b"]

    policy.on_access(_event(4, "b"))
    assert policy._p_bytes > 0
    policy.on_feedback(ReplayFeedback(4, "miss_insert", True, ("b",)))
    assert "b" not in policy._b1
    assert "b" in policy._t2


def test_byte_aware_arc_releases_multiple_sizes_and_stays_in_candidate_window():
    policy = ByteAwareARCPolicy()
    _insert(policy, _event(0, "a", logical_bytes=3))
    _insert(policy, _event(1, "b", logical_bytes=2))
    _hit(policy, _event(2, "a", logical_bytes=3))
    policy.on_access(_event(3, "c", logical_bytes=4))
    decision = policy.select_victims(
        _context(
            (
                _candidate("b", logical_bytes=2),
                _candidate("a", logical_bytes=3, access_count=2),
            ),
            event_seq=3,
            required_free_bytes=4,
        )
    )
    assert decision.logical_content_ids == ("b", "a")

    bounded = ByteAwareARCPolicy()
    _insert(bounded, _event(0, "a"))
    _insert(bounded, _event(1, "b"))
    _hit(bounded, _event(2, "a"))
    bounded.on_access(_event(3, "c"))
    bounded_decision = bounded.select_victims(
        _context(
            (_candidate("a", access_count=2),),
            event_seq=3,
            truncated=True,
        )
    )
    assert bounded_decision.logical_content_ids == ("a",)
    assert bounded_decision.reason.endswith("_bounded")


def test_value_density_uses_observed_recompute_cost_without_future_fields():
    policy = ValueDensityPolicy(
        _cost_profile(),
        expected_model="tiny-model",
    )
    policy.on_access(_event(0, "cold"))
    policy.on_access(_event(1, "hot"))
    policy.on_access(_event(2, "hot"))
    decision = policy.select_victims(
        _context(
            (
                _candidate("cold", last_access_event_seq=0, access_count=1),
                _candidate("hot", last_access_event_seq=2, access_count=3),
            ),
            event_seq=5,
        )
    )
    assert decision.logical_content_ids == ("cold",)
    assert all(
        score is not None and math.isfinite(score)
        for score in decision.candidate_scores.values()
    )
    assert (
        decision.candidate_scores["cold"]
        < decision.candidate_scores["hot"]
    )
    assert decision.policy_state_digest


def test_value_density_missing_cost_is_null_and_model_mismatch_fails_closed():
    policy = ValueDensityPolicy()
    decision = policy.select_victims(
        _context(
            (
                _candidate("newer", last_access_event_seq=3, access_count=2),
                _candidate("older", last_access_event_seq=0, access_count=1),
            ),
            event_seq=4,
        )
    )
    assert decision.logical_content_ids == ("older",)
    assert set(decision.candidate_scores.values()) == {None}
    assert (
        decision.reason
        == "value_density_cost_unavailable_decayed_frequency_recency"
    )

    with pytest.raises(ReplayError, match="model"):
        ValueDensityPolicy(
            _cost_profile(model="wrong-model"),
            expected_model="tiny-model",
        )


def test_value_density_history_fingerprint_is_bounded_and_deterministic():
    policies = [
        ValueDensityPolicy(max_history=2),
        ValueDensityPolicy(max_history=2),
    ]
    for policy in policies:
        for event in (
            _event(0, "a"),
            _event(1, "b"),
            _event(2, "a"),
            _event(3, "c"),
        ):
            policy.on_access(event)
        assert list(policy._history) == ["a", "c"]

    context = _context(
        (
            _candidate("a", last_access_event_seq=2, access_count=2),
            _candidate("c", last_access_event_seq=3, access_count=1),
        ),
        event_seq=4,
    )
    decisions = [policy.select_victims(context) for policy in policies]
    assert decisions[0].policy_state_digest == decisions[1].policy_state_digest
    assert policies[0]._history_fingerprint == policies[1]._history_fingerprint
    assert policies[0]._history_fingerprint != 0

    with pytest.raises(ValueError, match="frequency_decay_power"):
        ValueDensityPolicy(frequency_decay_power=0)


def test_policy_factory_and_cli_expose_only_offline_adapter_inputs():
    assert isinstance(create_policy("sieve"), SIEVEPolicy)
    assert isinstance(create_policy("arc"), ByteAwareARCPolicy)
    assert isinstance(create_policy("value-density"), ValueDensityPolicy)
    with pytest.raises(ReplayError, match="does not accept"):
        create_policy("sieve", cost_profile=_cost_profile())

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "replay",
            "--access",
            "access.jsonl",
            "--access-manifest",
            "access.manifest.json",
            "--capacity-bytes",
            "1024",
            "--policy",
            "value-density",
            "--cost-profile",
            "cost.json",
            "--output-dir",
            "out",
        ]
    )
    assert parsed.policy == "value-density"
    assert str(parsed.cost_profile) == "cost.json"


def test_cli_runs_all_offline_adapters_end_to_end(tmp_path):
    class TinyTokenizer:
        def encode(self, prompt, add_special_tokens=False):
            assert add_special_tokens is False
            return [int(value) for value in prompt.split()]

    tokenizer_identity = {
        "name_or_path": "tiny",
        "class": "TinyTokenizer",
        "vocab_size": 32,
    }
    requests = [
        {
            "request_id": "r1",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 0.0,
            "scenario": "unit",
        },
        {
            "request_id": "r2",
            "prompt": "5 6 7 8",
            "prompt_tokens": 4,
            "arrival_offset_ms": 1.0,
            "scenario": "unit",
        },
        {
            "request_id": "r3",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 2.0,
            "scenario": "unit",
        },
    ]
    rows, manifest = build_access_stream(
        requests,
        {
            "trace_sha256": "a" * 64,
            "trace_schema_version": "saver.adaptive-trace.v3",
            "tokenizer": tokenizer_identity,
        },
        tokenizer=TinyTokenizer(),
        geometry_identity={
            "model": "tiny-model",
            "revision": "frozen",
            "tokenizer": tokenizer_identity,
            "logical_content_id_algorithm": (
                "saver.policy-content-chain-sha256.v1"
            ),
            "native_hash_algorithm": "sha256",
            "namespace_identity": "test-namespace",
            "block_tokens": 2,
            "kv_group_count": 1,
            "row_bytes": 16,
            "logical_block_bytes": 16,
            "source": "unit-test-reviewed-geometry",
        },
    )
    access_path = tmp_path / "access.jsonl"
    manifest_path = tmp_path / "access.manifest.json"
    cost_path = tmp_path / "cost.json"
    write_jsonl(access_path, rows)
    write_json(manifest_path, manifest)
    write_json(cost_path, _cost_profile())

    semantic_hashes = {}
    for policy_name in ("sieve", "arc", "value-density"):
        output_dir = tmp_path / policy_name
        argv = [
            "replay",
            "--access",
            str(access_path),
            "--access-manifest",
            str(manifest_path),
            "--capacity-bytes",
            "32",
            "--policy",
            policy_name,
            "--output-dir",
            str(output_dir),
        ]
        if policy_name == "value-density":
            argv.extend(["--cost-profile", str(cost_path)])
        assert policy_replay_main(argv) == 0
        summary = load_json(output_dir / "replay-summary.json")
        assert summary["policy_id"]
        assert summary["decision_count"] > 0
        assert summary["decision_semantic_sha256"]
        semantic_hashes[policy_name] = summary["decision_semantic_sha256"]
    assert len(set(semantic_hashes.values())) == 3


def test_invalid_adapter_selection_stably_falls_back_to_lru():
    class InvalidPolicy:
        policy_id = "invalid-test.v1"
        is_oracle_policy = False
        fail_closed = False

        def on_access(self, event):
            del event

        def select_victims(self, context):
            return VictimDecision((), reason="invalid")

        def on_feedback(self, feedback):
            del feedback

    rows = [
        _access_row(0, "a"),
        _access_row(1, "b"),
        _access_row(2, "c"),
    ]
    result = replay_access_stream(
        rows,
        policy=InvalidPolicy(),
        config=ReplayConfig(capacity_bytes=2),
    )
    decision = result.decision_rows[0]
    assert decision["selected_logical_ids"] == ["a"]
    assert (
        decision["fallback_reason"]
        == "invalid_or_insufficient_policy_selection"
    )
