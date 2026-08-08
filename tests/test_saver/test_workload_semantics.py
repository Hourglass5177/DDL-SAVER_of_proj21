from __future__ import annotations

from collections import Counter

from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
)
from experiments.workload_generation.scenarios import build_native_workloads


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _points():
    return {point.point_id: point for point in build_native_workloads()}


def test_suite_restores_growth_branch_stable_scan_and_drift_semantics():
    points = _points()
    assert set(points) == {
        "tier-growing-recall",
        "conversation-growing-recall",
        "agent-branching-recall",
        "low-stable-long-prefix",
        "hot-cold-scan",
        "gradual-drift",
    }
    tier = points["tier-growing-recall"]
    conversation = points["conversation-growing-recall"]
    agent = points["agent-branching-recall"]
    scan = points["hot-cold-scan"]
    drift = points["gradual-drift"]
    assert sum(node.parent_id is not None for node in tier.nodes) == 42
    assert sum(node.parent_id is not None for node in conversation.nodes) == 31
    assert sum(node.parent_id is not None for node in agent.nodes) == 6
    assert sum(node.parent_id is not None for node in scan.nodes) == 22
    assert sum(node.parent_id is not None for node in drift.nodes) == 36
    assert {request.phase for request in points["gradual-drift"].requests} >= {
        "learn",
        "transition-1",
        "transition-2",
        "shift",
        "recall",
    }


def test_only_stable_guardrail_repeats_an_exact_content_leaf():
    points = _points()
    stable = points["low-stable-long-prefix"]
    assert len(stable.requests) == 12
    assert len({request.leaf_id for request in stable.requests}) == 1
    for point_id, point in points.items():
        if point_id == "low-stable-long-prefix":
            continue
        assert len({request.leaf_id for request in point.requests}) == len(
            point.requests
        )


def test_scan_and_drift_advance_growing_sessions_instead_of_replaying_prefixes():
    points = _points()
    scan = points["hot-cold-scan"]
    assert len(scan.requests) == 48
    kinds = [
        "cold" if request.tenant_id == "cold-scan" else "hot"
        for request in scan.requests
    ]
    assert Counter(kinds) == {"hot": 24, "cold": 24}
    assert any(left == right for left, right in zip(kinds, kinds[1:]))
    rebuilt_scan = _points()["hot-cold-scan"]
    assert rebuilt_scan.requests == scan.requests

    drift = points["gradual-drift"]
    expected_mixes = {
        "learn": (6, 2),
        "transition-1": (4, 4),
        "transition-2": (2, 6),
        "shift": (1, 7),
        "recall": (6, 2),
    }
    for phase, expected in expected_mixes.items():
        requests = [request for request in drift.requests if request.phase == phase]
        old_count = sum("drift-old" in request.tenant_id for request in requests)
        assert (old_count, len(requests) - old_count) == expected


def test_growing_conversation_contains_previous_full_prompt_and_resumes_after_shift():
    point = _points()["conversation-growing-recall"]
    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    by_id = {row["request_id"]: row for row in rows}
    lengths_by_session: dict[str, list[int]] = {}
    for row in rows:
        lengths_by_session.setdefault(row["session_id"], []).append(row["prompt_tokens"])
        parent_id = row["parent_request_id"]
        if parent_id:
            assert row["prompt"].startswith(by_id[parent_id]["prompt"])
            assert row["eligible_reuse_tokens"] >= by_id[parent_id]["prompt_tokens"]
    for lengths in lengths_by_session.values():
        assert lengths == sorted(lengths)
        assert len(lengths) == len(set(lengths))
    phases = [row["phase"] for row in rows]
    assert phases.index("shift") < phases.index("recall")
    assert rows[phases.index("recall")]["session_id"] == "session-a"


def test_tier_point_crosses_declared_gpu_cpu_and_ssd_zones():
    point = _points()["tier-growing-recall"]
    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    by_id = {row["request_id"]: row for row in rows}
    expected_counts = {
        "gpu-fit": 10,
        "cpu-spill": 18,
        "ssd-spill": 12,
        "recall": 8,
    }
    for phase, expected_count in expected_counts.items():
        requests = [request for request in point.requests if request.phase == phase]
        assert len(requests) == expected_count
        roots = {
            point.content_path(request.leaf_id)[0].content_id for request in requests
        }
        assert len(roots) == 2
    assert len({request.leaf_id for request in point.requests}) == len(point.requests)
    for row in rows:
        parent_id = row["parent_request_id"]
        if parent_id:
            assert row["prompt"].startswith(by_id[parent_id]["prompt"])
            assert row["prompt_tokens"] > by_id[parent_id]["prompt_tokens"]

    manifest = build_canonical_manifest(
        point,
        rows,
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    pressure = manifest["resource_pool"]["tier_pressure_contract"]
    assert pressure["capacity_blocks"] == {"gpu": 160, "cpu": 160, "ssd": 256}
    assert pressure["working_set_blocks_by_phase"] == {
        "gpu-fit": 128,
        "cpu-spill": 320,
        "ssd-spill": 464,
        "recall": 528,
    }
    assert pressure["expected_zone_by_phase"] == {
        "gpu-fit": "gpu",
        "cpu-spill": "cpu",
        "ssd-spill": "ssd",
        "recall": "ssd",
    }


def test_independent_roots_do_not_share_one_complete_prefix_block():
    point = _points()["tier-growing-recall"]
    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    first_by_root = {}
    for row in rows:
        first_by_root.setdefault(row["content_path"][0], row)
    prefixes = [row["prompt"][: point.block_tokens] for row in first_by_root.values()]
    assert len(prefixes) == len(set(prefixes))
