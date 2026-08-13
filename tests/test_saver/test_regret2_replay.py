from __future__ import annotations

import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from experiments.run_competition_metrics import (
    main as competition_metrics_main,
    parse_args as parse_competition_metrics_args,
)
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
    write_canonical_bundle,
)
from experiments.workload_generation.scenarios import (
    build_regret2_extension_point,
    build_regret2_long_trace_point,
    build_regret2_mechanism_point,
    build_regret2_smoke_point,
)
from src.runtime.adaptive_trace import (
    adapt_trace_fixture,
    build_event_stream,
    build_scored_windows,
    load_trace_fixture,
)
from src.runtime.competition_metrics import (
    assess_regret2_replay,
    build_scored_request_windows,
    compare_offline_replays,
    select_scored_request_ids,
)
from src.runtime.native_runner import (
    build_run_contract,
    parse_args as parse_native_args,
    run_offline_replay,
)
from src.runtime.prefix_reuse_metrics import (
    OfflineReplayConfig,
    replay_policies,
)
from src.saver.engine.expected_recovery import (
    CandidateSnapshot,
    ExpectedRecoveryPlanner,
)
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentRecoveryMetadata,
    ResidentValue,
    _PriorityQueue,
)


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


@pytest.mark.parametrize(
    ("builder", "request_count", "session_count", "phase_counts", "parent_count"),
    (
        (build_regret2_mechanism_point, 16, 4, (4, 4, 4, 4), 12),
        (build_regret2_smoke_point, 64, 16, (16, 16, 16, 16), 48),
        (build_regret2_long_trace_point, 480, 64, (96, 96, 96, 96, 96), 80),
        (build_regret2_extension_point, 800, 100, (100, 175, 175, 175, 175), 400),
    ),
)
def test_regret2_workloads_have_real_lineage_lcp_distance_and_windows(
    builder,
    request_count: int,
    session_count: int,
    phase_counts: tuple[int, ...],
    parent_count: int,
):
    tokenizer = _CharacterTokenizer()
    point = builder()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    manifest = build_canonical_manifest(
        point,
        rows,
        tokenizer,
        request_rate=3.0,
    )
    events = build_event_stream(
        rows,
        tokenizer=tokenizer,
        block_tokens=point.block_tokens,
    )

    assert len(rows) == request_count
    assert len({row["session_id"] for row in rows}) == session_count
    assert tuple(Counter(row["phase"] for row in rows).values()) == phase_counts
    assert list(dict.fromkeys(row["phase"] for row in rows)) == [
        f"epoch-{index}" for index in range(point.epoch_count or 0)
    ]
    assert sum(bool(row["parent_request_id"]) for row in rows) == parent_count

    by_id = {row["request_id"]: row for row in rows}
    for row in rows:
        parent_id = row["parent_request_id"]
        if parent_id:
            parent = by_id[parent_id]
            assert row["prompt"].startswith(parent["prompt"])
            assert row["parent_token_lcp_tokens"] == parent["prompt_tokens"]
            assert row["parent_eligible_reuse_tokens"] == (
                parent["prompt_tokens"] // point.block_tokens * point.block_tokens
            )
        if row["reuse_distance_requests"] is not None:
            assert row["token_lcp_tokens"] >= point.block_tokens
            assert row["reuse_distance_requests"] > 0

    assert events
    assert [event["event_seq"] for event in events] == list(range(len(events)))
    assert [event["event_time_us"] for event in events] == sorted(
        event["event_time_us"] for event in events
    )
    assert list(dict.fromkeys(event["phase"] for event in events)) == list(
        manifest["arrival_process"]["phase_order"]
    )
    assert manifest["event_stream"]["path"] == "events.jsonl"
    if request_count == 480:
        assert len(manifest["scored_windows"]) == 10
        assert all(
            len(window["request_ids"]) == 48
            for window in manifest["scored_windows"]
        )
        assert [window["score"] for window in manifest["scored_windows"]] == [
            False,
            False,
            True,
            True,
            True,
            True,
            True,
            True,
            True,
            True,
        ]
        assert {
            row["phase"] for row in rows[:96]
        } == {"epoch-0"}
        assert len({row["score_window"] for row in rows[:96]}) == 2
        window_text = " ".join(
            window["window_id"] for window in manifest["scored_windows"][2:]
        )
        for semantic in ("stable", "branch", "drift", "pressure", "migration"):
            assert semantic in window_text
    else:
        assert [
            window["window_id"] for window in manifest["scored_windows"]
        ] == list(manifest["arrival_process"]["phase_order"])
        assert manifest["scored_windows"][0]["score"] is False
        assert all(
            window["score"] is True
            for window in manifest["scored_windows"][1:]
        )


def test_local_trace_adapters_use_only_caller_fixtures(tmp_path: Path):
    records = [
        {
            "id": "turn-0",
            "conversation_id": "conversation-a",
            "messages": [{"role": "user", "content": "hello"}],
            "timestamp_ms": 0,
        },
        {
            "id": "turn-1",
            "conversation_id": "conversation-a",
            "turn": 2,
            "text": "continue",
            "timestamp_ms": 10,
        },
    ]
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(records), encoding="utf-8")

    for adapter in ("tracelab", "mooncake", "sharegpt"):
        adapted = adapt_trace_fixture(records, adapter=adapter)
        loaded = load_trace_fixture(fixture, adapter=adapter)
        assert adapted == loaded
        assert all(row["fixture_only"] is True for row in adapted)
        assert {row["adapter"] for row in adapted} == {adapter}
        assert adapted[1]["parent_request_id"] == "turn-0"
        assert adapted[0]["prompt"] == "hello"

    single_conversation = tmp_path / "single-conversation.json"
    single_conversation.write_text(
        json.dumps(
            {
                "id": "sharegpt-fixture",
                "conversations": [
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert len(load_trace_fixture(single_conversation, adapter="sharegpt")) == 1


def _event_rows(content_ids: list[str]) -> list[dict[str, object]]:
    rows = []
    for event_seq, content_id in enumerate(content_ids):
        window = "warmup" if event_seq < len(content_ids) - 1 else "score"
        rows.append(
            {
                "event_seq": event_seq,
                "event_time_us": event_seq,
                "request_id": f"request-{event_seq}",
                "request_index": event_seq,
                "phase": window,
                "window_id": window,
                "logical_content_id": content_id,
                "token_count": 1,
                "logical_bytes": 1,
            }
        )
    return rows


def test_same_event_stream_replay_scores_windows_and_keeps_tier_sources():
    events = _event_rows(["A", "A", "A", "B", "C", "B"])
    original = [dict(row) for row in events]
    windows = [
        {"window_id": "warmup", "score": False},
        {"window_id": "score", "score": True},
    ]
    results = replay_policies(
        events,
        policies=("lru", "last-copy", "current-chain", "regret2", "oracle"),
        config=OfflineReplayConfig(capacity_blocks=2, block_tokens=1),
        scored_windows=windows,
    )

    assert events == original
    assert {result["event_count"] for result in results.values()} == {len(events)}
    assert results["lru"]["R_phys"] == 1.0
    assert results["current-chain"]["R_phys"] == 0.0
    assert results["regret2"]["R_phys"] == 1.0
    assert results["oracle"]["R_phys"] == 1.0
    assert results["regret2"]["expert_disagreements"] == 1
    assert all(result["eligible_tokens"] == 1 for result in results.values())
    assert all(result["physical_reused_tokens"] <= 1 for result in results.values())
    assert results["lru"]["scored_windows"][0]["eligible_tokens"] == 0

    tier_events = _event_rows(["A", "B", "C", "D", "A"])
    tier_results = replay_policies(
        tier_events,
        policies=("lru", "oracle"),
        config=OfflineReplayConfig(
            gpu_blocks=2,
            cpu_blocks=1,
            ssd_blocks=1,
            block_tokens=1,
        ),
        scored_windows=windows,
    )
    assert tier_results["lru"]["R_phys"] == 1.0
    assert tier_results["lru"]["external_recovery_rate"] == 1.0
    assert tier_results["lru"]["tier_sources"]["ssd"]["tokens"] == 1
    assert tier_results["lru"]["tier_sources"]["ssd_promotion"]["tokens"] == 1
    assert tier_results["lru"]["all_event_tier_sources"]["recompute"]["tokens"] == 4
    assert tier_results["oracle"]["tier_sources"]["gpu"]["tokens"] == 1
    assert tier_results["oracle"]["external_recovery_rate"] == 0.0
    assert "M_recovery" not in tier_results["lru"]

    continuous_events = [
        {
            "event_seq": 0,
            "event_time_us": 0,
            "request_id": "warmup-request",
            "request_index": 0,
            "phase": "warmup",
            "window_id": "warmup",
            "logical_content_id": "B",
            "token_count": 1,
            "logical_bytes": 1,
        },
        {
            "event_seq": 1,
            "event_time_us": 1,
            "request_id": "scored-request",
            "request_index": 1,
            "phase": "score",
            "window_id": "score",
            "logical_content_id": "A",
            "token_count": 1,
            "logical_bytes": 1,
        },
        {
            "event_seq": 2,
            "event_time_us": 2,
            "request_id": "scored-request",
            "request_index": 1,
            "phase": "score",
            "window_id": "score",
            "logical_content_id": "B",
            "token_count": 1,
            "logical_bytes": 1,
        },
    ]
    continuous = replay_policies(
        continuous_events,
        policies=("lru",),
        config=OfflineReplayConfig(capacity_blocks=2, block_tokens=1),
        scored_windows=windows,
    )["lru"]
    assert continuous["ordinary_physical_reused_tokens"] == 1
    assert continuous["physical_reused_tokens"] == 0
    assert continuous["R_phys"] == 0.0


def test_offline_regret2_closes_exact_application_then_feedback_on_clean_finish():
    result = replay_policies(
        _event_rows(list("AAABCBA")),
        policies=("regret2",),
        config=OfflineReplayConfig(capacity_blocks=2, block_tokens=1),
        scored_windows=[
            {"window_id": "warmup", "score": False},
            {"window_id": "score", "score": True},
        ],
    )["regret2"]

    arbitration = next(
        decision
        for decision in result["decision_trace"]
        if decision["regret2_token"] is not None
    )
    assert arbitration["expert_choice"] == {
        "lru": "A",
        "reuse_prefix": "B",
    }
    assert arbitration["selected_logical_ids"] == arbitration[
        "applied_logical_ids"
    ]
    assert arbitration["regret2_applied"] is True
    assert result["pre_score_feedback_count"] == 1
    assert result["post_score_feedback_count"] == 1
    assert result["regret2_state"]["applied"] == 1
    assert result["regret2_state"]["selected_pending"] == 0
    assert result["regret2_state"]["applied_pending_clean"] == 0
    assert result["regret2_state"]["tiers"]["gpu"][
        "feedback_updates"
    ] == 2
    assert result["regret2_state"]["attribution_modes"] == {
        "factual": 1,
        "counterfactual": 1,
        "overlap": 0,
        "legacy": 0,
    }


def test_offline_regret2_is_per_tier_and_agreement_does_not_arbitrate():
    per_tier = replay_policies(
        _event_rows(list("AABHFCEGHBGA")),
        policies=("regret2",),
        config=OfflineReplayConfig(
            gpu_blocks=2,
            cpu_blocks=2,
            ssd_blocks=2,
            block_tokens=1,
        ),
    )["regret2"]
    state = per_tier["regret2_state"]
    arbitrations = [
        decision
        for decision in per_tier["decision_trace"]
        if decision["regret2_token"] is not None
    ]

    assert {decision["tier"] for decision in arbitrations} == {
        "gpu",
        "cpu",
        "ssd",
    }
    assert state["arbitrations"] == state["disagreements"] == 3
    assert state["applied"] == 3
    assert all(
        tier_state["feedback_updates"] > 0
        for tier_state in state["tiers"].values()
    )
    assert all(
        decision["selected_logical_ids"]
        == decision["applied_logical_ids"]
        and decision["regret2_applied"] is True
        for decision in arbitrations
    )

    agreement = replay_policies(
        _event_rows(list("ABC")),
        policies=("regret2",),
        config=OfflineReplayConfig(capacity_blocks=1, block_tokens=1),
    )["regret2"]
    assert agreement["decision_count"] == 2
    assert agreement["regret2_state"]["arbitrations"] == 0
    assert agreement["regret2_state"]["applied"] == 0
    assert agreement["regret2_state"]["open_decisions"] == 0
    assert all(
        decision["regret2_token"] is None
        and decision["regret2_applied"] is None
        for decision in agreement["decision_trace"]
    )


def test_comparison_recovery_multiple_uses_continuous_physical_tokens():
    comparison = compare_offline_replays(
        {
            "lru": {
                "R_phys": 0.4,
                "physical_reused_tokens": 40,
                "external_recovery_rate": 0.3,
            },
            "oracle": {
                "R_phys": 0.5,
                "physical_reused_tokens": 50,
                "external_recovery_rate": 0.1,
            },
        }
    )
    assert comparison["policies"]["lru"]["M_recovery"] == 1.0
    assert comparison["policies"]["oracle"]["M_recovery"] == 1.25
    assert comparison["oracle_headroom"] == 10
    assert comparison["oracle_headroom_relative"] == 0.25


def test_formal_trace_has_oracle_headroom_and_feedback_before_scoring():
    tokenizer = _CharacterTokenizer()
    point = build_regret2_long_trace_point()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    manifest = build_canonical_manifest(
        point,
        rows,
        tokenizer,
        request_rate=3.0,
    )
    events = build_event_stream(
        rows,
        tokenizer=tokenizer,
        block_tokens=point.block_tokens,
    )
    replays = replay_policies(
        events,
        config=OfflineReplayConfig(
            gpu_blocks=160,
            cpu_blocks=192,
            ssd_blocks=224,
            block_tokens=point.block_tokens,
        ),
        scored_windows=manifest["scored_windows"],
    )
    assessment = assess_regret2_replay(replays)
    assert assessment["oracle_headroom_relative"] >= 0.05
    assert assessment["formal_evidence"]["pre_score_feedback_count"] >= 16
    assert assessment["stop_before_native"] is False


def test_generic_scored_windows_do_not_encode_capacity_shape():
    rows = [
        {"request_id": "a", "phase": "epoch-0", "score_window": "warmup"},
        {"request_id": "b", "phase": "epoch-0", "score_window": "warmup"},
        {"request_id": "c", "phase": "epoch-1", "score_window": "scored"},
    ]
    windows = build_scored_request_windows(rows, scored_phases=("scored",))
    assert windows == [
        {
            "window_id": "warmup",
            "phase": "epoch-0",
            "score": False,
            "start_request_index": 0,
            "end_request_index": 1,
            "request_ids": ["a", "b"],
        },
        {
            "window_id": "scored",
            "phase": "epoch-1",
            "score": True,
            "start_request_index": 2,
            "end_request_index": 2,
            "request_ids": ["c"],
        },
    ]
    assert select_scored_request_ids(rows, windows) == ("c",)
    assert (
        build_scored_windows(
            rows,
            scored_phases=("scored",),
            window_field="score_window",
        )[1]["score"]
        is True
    )


def test_offline_runner_cli_and_contract_use_local_event_bundle(tmp_path: Path):
    tokenizer = _CharacterTokenizer()
    trace, manifest_path, manifest = write_canonical_bundle(
        build_regret2_mechanism_point(),
        tmp_path / "bundle",
        tokenizer,
        request_rate=3.0,
    )
    report = run_offline_replay(trace, manifest_path=manifest_path)
    assert report["request_count"] == 16
    assert report["event_count"] > report["request_count"]
    assert set(report["policies"]) == {
        "lru",
        "last-copy",
        "current-chain",
        "regret2",
        "oracle",
    }

    args = parse_competition_metrics_args(
        [
            "regret2",
            "--trace",
            str(trace),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "cli"),
        ]
    )
    assert args.command == "regret2"
    assert competition_metrics_main(
        [
            "regret2",
            "--trace",
            str(trace),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "cli"),
        ]
    ) == 0
    cli_report = json.loads(
        (tmp_path / "cli" / "regret2.json").read_text(encoding="utf-8")
    )
    assert cli_report["trace_profile"]["formal_performance_point"] is False
    assert cli_report["trace_profile"]["severe_degradation_smoke"] is False

    native_args = parse_native_args(
        [
            "--model-path",
            str(tmp_path / "model"),
            "--trace",
            str(trace),
            "--output-dir",
            str(tmp_path / "native"),
            "--policy",
            "lru",
        ]
    )
    contract = build_run_contract(native_args, trace, manifest_path, manifest)
    assert contract["trace_path"] == str(trace.resolve())
    assert contract["manifest_path"] == str(manifest_path.resolve())
    assert contract["manifest_point_id"] == "regret2-mechanism-16"

    regret2_args = parse_native_args(
        [
            "--model-path",
            str(tmp_path / "model"),
            "--trace",
            str(trace),
            "--output-dir",
            str(tmp_path / "native-regret2"),
            "--policy",
            "regret2",
        ]
    )
    assert regret2_args.policy == "regret2"


def test_regret2_engine_commits_clean_feedback_and_discards_abort():
    engine = Regret2Engine()
    lru = Regret2Plan("lru", (b"a",), (1,))
    reuse_prefix = Regret2Plan("reuse_prefix", (b"b",), (1,))

    decision = engine.select("gpu", "request-1", (lru, reuse_prefix))
    assert decision is not None
    assert decision.expert == "lru"
    assert decision.disagreement is True
    assert engine.close_applied(decision.token, (b"a",), (1,)) is True
    committed = engine.finish_request("request-1", commit_allowed=True)
    assert committed.published_decisions == 1

    assert engine.observe_recall("request-2", b"b", source="recompute") == 1
    feedback = engine.finish_request("request-2", commit_allowed=True)
    assert feedback.feedback_updates == 1

    aborted_decision = engine.select("cpu", "request-3", (lru, reuse_prefix))
    assert aborted_decision is not None
    assert engine.close_applied(aborted_decision.token, (b"a",), (1,)) is True
    aborted = engine.finish_request("request-3", commit_allowed=False)
    assert aborted.published_decisions == 0
    summary = engine.state_summary()
    assert summary["disagreements"] == 2
    assert summary["aborts"] == 1
    assert summary["tiers"]["gpu"]["feedback_updates"] == 1


def test_resident_index_reaches_complete_groups_beyond_oldest_64():
    index = ResidentCandidateIndex()
    for ordinal in range(96):
        content = f"content-{ordinal:03d}"
        index.publish_member(
            "cpu",
            content,
            0,
            f"key-{ordinal:03d}",
            1,
            ResidentValue(
                reuse_count=100 if ordinal < 95 else 0,
                request_seen_count=2,
                token_start=ordinal * 16,
                last_access_step=ordinal,
            ),
        )

    plans = index.plans("cpu", 1, lambda _candidate: True)
    assert plans is not None
    lru, reuse_prefix = plans
    assert lru.logical_content_ids == ("content-000",)
    assert reuse_prefix.logical_content_ids == ("content-095",)
    assert index.state_summary()["tiers"]["cpu"] == {
        "member_groups": 96,
        "complete_groups": 96,
        "lru_queue_entries": 96,
        "value_queue_entries": 96,
    }


def test_priority_queue_ordered_iteration_matches_repeated_pop():
    randomizer = random.Random(17)
    insertion_order = list(range(192))
    randomizer.shuffle(insertion_order)
    queue = _PriorityQueue()
    pop_queue = _PriorityQueue()
    for ordinal in insertion_order:
        item = (
            f"content-{ordinal:03d}",
            (randomizer.randrange(12), randomizer.randrange(12)),
            randomizer.randrange(24),
        )
        for target in (queue, pop_queue):
            target.set(*item)

    heap_before = list(queue._heap)
    positions_before = dict(queue._positions)
    expected = []
    while len(pop_queue):
        expected.append(pop_queue.pop())

    assert list(queue.iter_ordered()) == expected
    assert queue._heap == heap_before
    assert queue._positions == positions_before


def test_resident_index_plan_is_repeatable_and_non_destructive():
    index = ResidentCandidateIndex()
    for group_index in range(2):
        index.publish_member(
            "cpu",
            "oversize",
            group_index,
            f"oversize-key-{group_index}",
            2,
            ResidentValue(),
        )
    for logical_content_id in ("illegal", "selected"):
        index.publish_member(
            "cpu",
            logical_content_id,
            0,
            f"{logical_content_id}-key",
            1,
            ResidentValue(),
        )

    def queue_state():
        return {
            expert: (list(queue._heap), dict(queue._positions))
            for expert, queue in (
                ("lru", index._lru_heaps["cpu"]),
                ("reuse_prefix", index._value_heaps["cpu"]),
            )
        }

    state_before = queue_state()
    clocks_before = (
        index._event_sequence,
        index._residency_epoch_sequence,
        {
            logical_content_id: (
                group.version,
                group.lru_event,
                group.residency_epoch,
            )
            for logical_content_id, group in index._groups["cpu"].items()
        },
    )
    examined = []

    def legal(candidate):
        examined.append(candidate.logical_content_id)
        return candidate.logical_content_id != "illegal"

    first = index.plan("cpu", "lru", 1, legal)
    first_examined = list(examined)
    examined.clear()
    second = index.plan("cpu", "lru", 1, legal)

    assert first is not None
    assert first.logical_content_ids == ("selected",)
    assert second == first
    assert first_examined == ["illegal", "selected"]
    assert examined == first_examined
    assert queue_state() == state_before
    assert (
        index._event_sequence,
        index._residency_epoch_sequence,
        {
            logical_content_id: (
                group.version,
                group.lru_event,
                group.residency_epoch,
            )
            for logical_content_id, group in index._groups["cpu"].items()
        },
    ) == clocks_before

    examined.clear()
    exact = index.plan("cpu", "lru", 2, legal)
    assert exact is not None
    assert exact.logical_content_ids == ("oversize",)
    assert examined == ["oversize"]

    examined.clear()
    assert index.plan("cpu", "lru", 4, legal) is None
    assert examined == ["oversize", "illegal", "selected"]
    assert queue_state() == state_before

    examined.clear()
    assert index.plan("cpu", "lru", 0, legal).candidates == ()
    assert index.plan("cpu", "lru", -1, legal) is None
    assert examined == []


def test_resident_index_snapshot_legal_is_complete_filtered_repeatable_and_read_only():
    index = ResidentCandidateIndex()
    index.publish_member(
        "cpu", "first", 0, "first-key", 1, ResidentValue(token_start=1)
    )
    index.publish_member("cpu", "incomplete", 0, "incomplete-key-0", 2, ResidentValue())
    index.publish_member(
        "cpu", "multi", 0, "multi-key-0", 2, ResidentValue(token_start=2)
    )
    index.publish_member(
        "cpu", "multi", 1, "multi-key-1", 2, ResidentValue(token_start=3)
    )
    index.publish_member(
        "cpu", "filtered", 0, "filtered-key", 1, ResidentValue(token_start=4)
    )
    index.publish_member(
        "cpu", "stale", 0, "stale-key", 1, ResidentValue(token_start=5)
    )
    # Leave a complete group behind an old queue version.  The public update
    # operations keep this invariant themselves; this models an entry that
    # a read-side snapshot must reject if one ever reaches the queue.
    index._groups["cpu"]["stale"].version -= 1

    def mutable_state():
        return {
            "summary": index.state_summary(),
            "event_sequence": index._event_sequence,
            "residency_epoch_sequence": index._residency_epoch_sequence,
            "groups": {
                tier: {
                    logical_content_id: (
                        group.expected_group_count,
                        dict(group.physical_keys),
                        dict(group.values),
                        group.lru_event,
                        group.version,
                        group.residency_epoch,
                    )
                    for logical_content_id, group in groups.items()
                }
                for tier, groups in index._groups.items()
            },
            "queues": {
                queue_name: {
                    tier: (tuple(queue._heap), dict(queue._positions))
                    for tier, queue in queues.items()
                }
                for queue_name, queues in (
                    ("lru", index._lru_heaps),
                    ("value", index._value_heaps),
                )
            },
        }

    plans_before = index.plans("cpu", 1, lambda _candidate: True)
    state_before = mutable_state()
    examined = []

    def legal(candidate):
        examined.append(candidate.logical_content_id)
        return candidate.logical_content_id != "filtered"

    first = index.snapshot_legal("CPU", legal)
    first_examined = list(examined)
    state_after_first = mutable_state()
    examined.clear()
    second = index.snapshot_legal("cpu", legal)

    assert tuple(candidate.logical_content_id for candidate in first) == (
        "first",
        "multi",
    )
    assert first[0].physical_keys == ("first-key",)
    assert first[1].physical_keys == ("multi-key-0", "multi-key-1")
    assert first_examined == ["first", "multi", "filtered"]
    assert second == first
    assert examined == first_examined
    assert state_after_first == state_before
    assert mutable_state() == state_before

    all_candidates = index.snapshot_legal("cpu", lambda _candidate: True)
    assert tuple(candidate.logical_content_id for candidate in all_candidates) == (
        "first",
        "multi",
        "filtered",
    )
    assert index.snapshot_legal("unknown", lambda _candidate: True) == ()
    assert mutable_state() == state_before

    plans_after = index.plans("cpu", 1, lambda _candidate: True)
    assert plans_after == plans_before


def test_resident_index_skips_value_plan_when_lru_is_impossible(monkeypatch):
    index = ResidentCandidateIndex()
    calls = []

    def plan(tier, expert, required_units, legal):
        del tier, required_units, legal
        calls.append(expert)
        return None

    monkeypatch.setattr(index, "plan", plan)

    assert index.plans("cpu", 1, lambda _candidate: True) is None
    assert calls == ["lru"]


def _expected_recovery_snapshot(candidate, *, clean_serial=64):
    recovery = candidate.recovery
    assert recovery is not None
    return CandidateSnapshot(
        content_id=candidate.logical_content_id,
        release_units=candidate.release_units,
        reuse_count=recovery.reuse_count,
        clean_seen_count=recovery.clean_seen_count,
        clean_age=clean_serial - recovery.last_clean_serial,
        lru_event=candidate.lru_event,
        token_start=candidate.value.token_start,
        epoch=candidate.residency_epoch,
        fallback_source=recovery.fallback_source,
        fallback_cost=recovery.fallback_cost,
    )


def test_expected_recovery_hit_probability_precedes_fallback_cost():
    planner = ExpectedRecoveryPlanner()
    cold_expensive = CandidateSnapshot(
        "cold-expensive",
        1,
        clean_age=64,
        fallback_cost=1.0,
    )
    hot_cheap = CandidateSnapshot(
        "hot-cheap",
        1,
        clean_age=0,
        fallback_cost=0.01,
    )

    plan = planner.plan(
        "expected_recovery_cost", (hot_cheap, cold_expensive), 1
    )

    assert plan is not None
    assert planner.p(cold_expensive) < planner.p(hot_cheap)
    assert planner.erc(cold_expensive) > planner.erc(hot_cheap)
    assert plan.content_ids == ("cold-expensive",)


def test_expected_recovery_cost_breaks_exact_hit_probability_ties():
    planner = ExpectedRecoveryPlanner()
    expensive = CandidateSnapshot(
        "expensive",
        1,
        reuse_count=2,
        clean_seen_count=3,
        clean_age=17,
        fallback_cost=0.9,
    )
    cheap = CandidateSnapshot(
        "cheap",
        1,
        reuse_count=2,
        clean_seen_count=3,
        clean_age=17,
        fallback_cost=0.1,
    )

    plan = planner.plan("expected_recovery_cost", (expensive, cheap), 1)

    assert plan is not None
    assert planner.p(expensive) == planner.p(cheap)
    assert plan.content_ids == ("cheap",)


def test_expected_recovery_plan_minimizes_hit_probability_mass():
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        CandidateSnapshot(
            content_id,
            2,
            clean_age=clean_age,
            fallback_cost=fallback_cost,
        )
        for content_id, clean_age, fallback_cost in (
            ("coldest-expensive", 64, 1.0),
            ("colder-expensive", 48, 0.9),
            ("warmer-cheap", 24, 0.01),
            ("hot-cheap", 8, 0.01),
        )
    )

    plan = planner.plan("expected_recovery_cost", candidates, 4)

    assert plan is not None
    assert plan.content_ids == ("coldest-expensive", "colder-expensive")
    selected_mass = sum(
        planner.p(candidate) * candidate.release_units
        for candidate in plan.candidates
    )
    alternative_masses = (
        sum(planner.p(candidate) * candidate.release_units for candidate in choice)
        for choice in combinations(candidates, len(plan.candidates))
    )
    assert all(selected_mass <= mass for mass in alternative_masses)


def test_resident_recovery_plan_matches_frozen_planner_without_group_scan():
    index = ResidentCandidateIndex(enable_expected_recovery=True)
    evidence = {
        "fresh-cheap": ResidentRecoveryMetadata(2, 3, 64, "cpu", 0.4),
        "stale-costly": ResidentRecoveryMetadata(2, 3, 32, "cpu", 0.5),
        "expensive": ResidentRecoveryMetadata(2, 3, 63, "cpu", 0.9),
        "cold": ResidentRecoveryMetadata(0, 1, 56, "recompute", 1.0),
    }
    for ordinal, (content_id, recovery) in enumerate(evidence.items()):
        index.publish_member(
            "cpu",
            content_id,
            0,
            f"key-{content_id}",
            1,
            ResidentValue(token_start=ordinal * 7),
        )
        index.update_recovery_metadata("cpu", content_id, recovery)
    index.touch("cpu", "later-lru")

    legal_ids = frozenset(evidence)
    candidates = index.snapshot_legal(
        "cpu", lambda candidate: candidate.logical_content_id in legal_ids
    )
    expected = ExpectedRecoveryPlanner().plan(
        "expected_recovery_cost",
        tuple(_expected_recovery_snapshot(item) for item in candidates),
        2,
    )
    assert expected is not None

    class _NoResidentTableIteration(dict):
        def __iter__(self):
            raise AssertionError("recovery planning scanned resident groups")

        def items(self):
            raise AssertionError("recovery planning scanned resident groups")

        def values(self):
            raise AssertionError("recovery planning scanned resident groups")

    index._groups["cpu"] = _NoResidentTableIteration(index._groups["cpu"])
    actual = index.recovery_plan(
        "cpu", 2, lambda candidate: candidate.logical_content_id in legal_ids
    )

    assert actual is not None
    assert actual.expert == "expected_recovery_cost"
    assert actual.logical_content_ids == expected.content_ids
    assert actual.logical_content_ids == ("cold", "stale-costly")


def test_resident_recovery_randomized_incremental_order_matches_planner():
    randomizer = random.Random(412)
    planner = ExpectedRecoveryPlanner()
    index = ResidentCandidateIndex(enable_expected_recovery=True)
    contents = [f"recovery-{ordinal:03d}" for ordinal in range(48)]

    for ordinal, content_id in enumerate(contents):
        index.publish_member(
            "ssd",
            content_id,
            0,
            f"key-{ordinal}",
            1,
            ResidentValue(token_start=randomizer.randrange(256)),
        )
        seen = randomizer.randrange(12)
        index.update_recovery_metadata(
            "ssd",
            content_id,
            ResidentRecoveryMetadata(
                reuse_count=randomizer.randrange(seen + 1),
                clean_seen_count=seen,
                last_clean_serial=randomizer.randrange(65),
                fallback_source="cpu_primary",
                fallback_cost=randomizer.randrange(11) / 10,
            ),
        )

    for _ in range(96):
        content_id = randomizer.choice(contents)
        if randomizer.randrange(3) == 0:
            index.touch("ssd", content_id)
        elif randomizer.randrange(2) == 0:
            index.refresh_member(
                "ssd",
                content_id,
                0,
                ResidentValue(token_start=randomizer.randrange(256)),
            )
        else:
            seen = randomizer.randrange(12)
            index.update_recovery_metadata(
                "ssd",
                content_id,
                ResidentRecoveryMetadata(
                    reuse_count=randomizer.randrange(seen + 1),
                    clean_seen_count=seen,
                    last_clean_serial=randomizer.randrange(65),
                    fallback_source="cpu_primary",
                    fallback_cost=randomizer.randrange(11) / 10,
                ),
            )

        legal_ids = frozenset(
            content for content in contents if randomizer.randrange(4)
        )
        required_units = randomizer.randrange(1, len(legal_ids) + 1)
        candidates = index.snapshot_legal(
            "ssd", lambda item: item.logical_content_id in legal_ids
        )
        expected = planner.plan(
            "expected_recovery_cost",
            tuple(_expected_recovery_snapshot(item) for item in candidates),
            required_units,
        )
        actual = index.recovery_plan(
            "ssd",
            required_units,
            lambda item: item.logical_content_id in legal_ids,
        )

        assert expected is not None
        assert actual is not None
        assert actual.logical_content_ids == expected.content_ids


def test_resident_recovery_is_opt_in_fail_closed_and_clock_isolated():
    default = ResidentCandidateIndex()
    default.publish_member(
        "cpu", "default", 0, "default-key", 1, ResidentValue()
    )
    default_plans = default.plans("cpu", 1, lambda _candidate: True)
    default_summary = default.state_summary()

    assert default_plans is not None
    assert tuple(plan.expert for plan in default_plans) == (
        "lru",
        "reuse_prefix",
    )
    assert default.recovery_plan("cpu", 1, lambda _candidate: True) is None
    assert "recovery_event_sequence" not in default_summary
    assert "recovery_queue_entries" not in default_summary["tiers"]["cpu"]
    with pytest.raises(RuntimeError, match="disabled"):
        default.update_recovery_metadata(
            "cpu", "default", ResidentRecoveryMetadata(fallback_cost=0.5)
        )
    with pytest.raises(ValueError, match="unknown resident expert"):
        default.plan("cpu", "not-an-expert", 1, lambda _candidate: True)
    assert default.plans("cpu", 1, lambda _candidate: True) == default_plans
    assert default.state_summary() == default_summary

    index = ResidentCandidateIndex(enable_expected_recovery=True)
    for content_id in ("known", "unknown"):
        index.publish_member(
            "cpu", content_id, 0, f"{content_id}-key", 1, ResidentValue()
        )
    lru_value_state = {
        name: (tuple(queue._heap), dict(queue._positions))
        for name, queue in (
            ("lru", index._lru_heaps["cpu"]),
            ("value", index._value_heaps["cpu"]),
        )
    }
    base_clocks = (
        index.event_sequence,
        index._residency_epoch_sequence,
        {
            content_id: (group.version, group.lru_event)
            for content_id, group in index._groups["cpu"].items()
        },
    )

    index.update_recovery_metadata(
        "cpu",
        "known",
        ResidentRecoveryMetadata(fallback_source="cpu", fallback_cost=0.2),
    )
    assert index.recovery_plan("cpu", 1, lambda _candidate: True) is None
    index.update_recovery_metadata(
        "cpu",
        "unknown",
        ResidentRecoveryMetadata(fallback_source="cpu", fallback_cost=0.8),
    )
    plan = index.recovery_plan("cpu", 1, lambda _candidate: True)

    assert plan is not None
    assert plan.logical_content_ids == ("known",)
    binary_plans = index.plans("cpu", 1, lambda _candidate: True)
    assert binary_plans is not None
    assert tuple(item.expert for item in binary_plans) == (
        "lru",
        "reuse_prefix",
    )
    assert index.recovery_event_sequence == 2
    assert {
        name: (tuple(queue._heap), dict(queue._positions))
        for name, queue in (
            ("lru", index._lru_heaps["cpu"]),
            ("value", index._value_heaps["cpu"]),
        )
    } == lru_value_state
    assert (
        index.event_sequence,
        index._residency_epoch_sequence,
        {
            content_id: (group.version, group.lru_event)
            for content_id, group in index._groups["cpu"].items()
        },
    ) == base_clocks
