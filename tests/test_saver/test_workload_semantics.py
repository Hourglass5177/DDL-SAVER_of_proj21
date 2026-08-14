from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from experiments.workload_generation.__main__ import main as workload_main
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
)
from experiments.workload_generation.scenarios import (
    build_active_kv_workloads,
    build_capacity_point,
    build_native_workloads,
    build_regret2_point,
    build_regret2_workloads,
)


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _points():
    return {point.point_id: point for point in build_native_workloads()}


def _phase_requests(point, phase: str):
    return [request for request in point.requests if request.phase == phase]


def _token_lcp(left: list[int], right: list[int]) -> int:
    return next(
        (
            index
            for index, (left_token, right_token) in enumerate(
                zip(left, right, strict=False)
            )
            if left_token != right_token
        ),
        min(len(left), len(right)),
    )


def test_suite_restores_growth_branch_stable_scan_and_drift_semantics():
    points = _points()
    assert set(points) == {
        "tier-growing-recall",
        "conversation-growing-recall",
        "agent-branching-recall",
        "low-stable-long-prefix",
        "hot-cold-scan",
        "gradual-drift",
        "high-stable-hot-cold",
        "rag-long-doc",
        "multi-tenant-abrupt-recall",
        "agent-model-switch",
    }
    tier = points["tier-growing-recall"]
    conversation = points["conversation-growing-recall"]
    agent = points["agent-branching-recall"]
    scan = points["hot-cold-scan"]
    drift = points["gradual-drift"]
    assert len(tier.requests) == 48
    assert sum(request.parent_request_id is not None for request in tier.requests) == 42
    assert sum(node.parent_id is not None for node in tier.nodes) == 42
    assert sum(node.parent_id is not None for node in conversation.nodes) == 21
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


def test_growth_points_advance_content_instead_of_replaying_exact_leaves():
    points = _points()
    for point_id in (
        "tier-growing-recall",
        "conversation-growing-recall",
        "agent-branching-recall",
        "hot-cold-scan",
        "gradual-drift",
    ):
        point = points[point_id]
        assert len({request.leaf_id for request in point.requests}) == len(
            point.requests
        )
    stable = points["low-stable-long-prefix"]
    assert len(stable.requests) == 12
    assert len({request.leaf_id for request in stable.requests}) == 1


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
            assert row["eligible_reuse_tokens"] == by_id[parent_id]["prefix_tokens"]
            assert row["depends_on_request_id"] == parent_id
    for lengths in lengths_by_session.values():
        assert lengths == sorted(lengths)
        assert len(lengths) == len(set(lengths))
    phases = [row["phase"] for row in rows]
    assert phases.index("shift") < phases.index("recall")
    assert rows[phases.index("recall")]["session_id"] == "session-a"
    assert len(rows) == 24
    assert Counter(phases) == {"learn": 14, "shift": 8, "recall": 2}
    assert {row["suffix_tokens"] for row in rows} == {1}
    assert all(row["prompt"].endswith(("\n", " |")) for row in rows)
    assert max(row["prompt_tokens"] for row in rows) == 1985

    manifest = build_canonical_manifest(
        point,
        rows,
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    pressure = manifest["resource_pool"]["tier_pressure_contract"]
    assert pressure["capacity_blocks"] == {"gpu": 160, "cpu": 192, "ssd": 224}
    assert pressure["working_set_blocks_by_phase"] == {
        "learn": 240,
        "shift": 364,
        "recall": 372,
    }
    assert pressure["expected_zone_by_phase"] == {
        "learn": "cpu",
        "shift": "ssd",
        "recall": "ssd",
    }
    assert manifest["output_probe"] == {
        "required": True,
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "score_phases": ["recall"],
        "target_request_id": "conversation-growing-recall-session-b-turn-08",
        "expected_source": "any_reused",
    }


def test_agent_branching_is_bounded_independent_tier_heldout():
    point = _points()["agent-branching-recall"]
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    by_id = {row["request_id"]: row for row in rows}

    assert [
        (request.request_id, request.parent_request_id)
        for request in point.requests
    ] == [
        ("agent-branching-recall-root", None),
        ("agent-branching-recall-search", "agent-branching-recall-root"),
        ("agent-branching-recall-deploy", "agent-branching-recall-root"),
        (
            "agent-branching-recall-search-failed",
            "agent-branching-recall-search",
        ),
        (
            "agent-branching-recall-deploy-failed",
            "agent-branching-recall-deploy",
        ),
        *((f"agent-branching-recall-noise-{index}", None) for index in range(4)),
        (
            "agent-branching-recall-search-retry",
            "agent-branching-recall-search-failed",
        ),
        *((f"agent-branching-recall-noise-{index}", None) for index in range(4, 8)),
        (
            "agent-branching-recall-deploy-retry",
            "agent-branching-recall-deploy-failed",
        ),
    ]
    assert {
        node.block_count
        for node in point.nodes
        if node.content_id.startswith("tool-noise-")
    } == {48}
    assert {request.suffix_blocks for request in point.requests} == {0}
    assert {request.suffix_tokens for request in point.requests} == {1}
    assert max(row["prefix_tokens"] for row in rows) == 1984
    assert max(row["prompt_tokens"] for row in rows) == 1985
    assert max(
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in rows
    ) == 127
    for row in rows:
        parent_id = row["parent_request_id"]
        if parent_id:
            assert row["prompt"].startswith(by_id[parent_id]["prompt"])

    manifest = build_canonical_manifest(point, rows, tokenizer, request_rate=3.0)
    assert manifest["arrival_process"] == {
        "kind": "fixed_rate",
        "request_rate": 3.0,
        "phase_barriers": True,
        "phase_order": [
            "learn",
            "pressure-1",
            "feedback",
            "pressure-2",
            "recall",
        ],
    }
    pressure = manifest["resource_pool"]["tier_pressure_contract"]
    assert pressure["capacity_blocks"] == {"gpu": 160, "cpu": 192, "ssd": 224}
    assert pressure["working_set_blocks_by_phase"] == {
        "learn": 152,
        "pressure-1": 344,
        "feedback": 360,
        "pressure-2": 552,
        "recall": 568,
    }
    assert pressure["expected_zone_by_phase"] == {
        "learn": "gpu",
        "pressure-1": "cpu",
        "feedback": "ssd",
        "pressure-2": "ssd",
        "recall": "ssd",
    }
    assert manifest["output_probe"] == {
        "required": True,
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "score_phases": ["feedback", "recall"],
        "target_request_id": "agent-branching-recall-deploy-retry",
        "expected_source": "any_reused",
    }


def test_active_kv_points_materialize_exact_parent_chains_and_active_lengths():
    tokenizer = _CharacterTokenizer()
    points = {point.point_id: point for point in build_active_kv_workloads()}
    long_point = points["active-kv-long"]
    boundary_point = points["active-kv-boundary"]
    capacity_point = points["active-kv-capacity"]
    branch_point = points["active-kv-shared-branch"]

    long_rows = materialize_canonical_rows(
        long_point, tokenizer, request_rate=3.0
    )
    long_manifest = build_canonical_manifest(
        long_point, long_rows, tokenizer, request_rate=3.0
    )
    assert long_manifest["output_probe"]["comparison_mode"] == (
        "measured_target_vs_inherited_gpu_reference"
    )
    assert long_manifest["output_probe"]["expected_source"] == (
        "active_cpu_stream"
    )
    assert [node.block_count for node in long_point.nodes] == [80, 80, 90]
    assert [row["prefix_tokens"] for row in long_rows] == [1280, 2560, 4000]
    assert [row["prompt_tokens"] for row in long_rows] == [1281, 2561, 4001]
    assert [
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in long_rows
    ] == [83, 163, 253]
    assert [row["eligible_reuse_tokens"] for row in long_rows] == [0, 1280, 2560]
    assert [row["parent_request_id"] for row in long_rows] == [
        "",
        "active-kv-long-root",
        "active-kv-long-middle",
    ]

    boundary_rows = materialize_canonical_rows(
        boundary_point, tokenizer, request_rate=3.0
    )
    assert [node.block_count for node in boundary_point.nodes] == [80, 76]
    assert [row["prefix_tokens"] for row in boundary_rows] == [1280, 2496]
    assert [row["prompt_tokens"] for row in boundary_rows] == [1281, 2497]
    assert [
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in boundary_rows
    ] == [83, 159]
    assert [row["eligible_reuse_tokens"] for row in boundary_rows] == [0, 1280]
    assert boundary_rows[1]["parent_request_id"] == "active-kv-boundary-root"

    capacity_rows = materialize_canonical_rows(
        capacity_point, tokenizer, request_rate=3.0
    )
    assert [node.block_count for node in capacity_point.nodes] == [100, 92, 92]
    assert [row["prefix_tokens"] for row in capacity_rows] == [1600, 3072, 4544]
    assert [row["prompt_tokens"] for row in capacity_rows] == [1601, 3073, 4545]
    assert [
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in capacity_rows
    ] == [103, 195, 287]
    assert [row["eligible_reuse_tokens"] for row in capacity_rows] == [
        0,
        1600,
        3072,
    ]
    assert [row["parent_request_id"] for row in capacity_rows] == [
        "",
        "active-kv-capacity-root",
        "active-kv-capacity-middle",
    ]

    assert [
        point.resource_pool.capacity_bytes
        for point in (long_point, boundary_point, capacity_point)
    ] == [254, 160, 288]

    branch_rows = materialize_canonical_rows(
        branch_point, tokenizer, request_rate=3.0
    )
    assert [node.block_count for node in branch_point.nodes] == [156, 36, 36]
    assert [row["prefix_tokens"] for row in branch_rows] == [2496, 3072, 3072]
    assert [row["prompt_tokens"] for row in branch_rows] == [2497, 3073, 3073]
    assert [
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in branch_rows
    ] == [159, 195, 195]
    assert [row["eligible_reuse_tokens"] for row in branch_rows] == [
        0,
        2496,
        2496,
    ]
    assert [row["arrival_offset_ms"] for row in branch_rows] == pytest.approx(
        [0.0, 1000.0 / 3.0, 1000.0 / 3.0]
    )
    assert [row["parent_request_id"] for row in branch_rows] == [
        "",
        "active-kv-shared-branch-root",
        "active-kv-shared-branch-root",
    ]
    assert [row["depends_on_request_id"] for row in branch_rows] == [
        "",
        "active-kv-shared-branch-root",
        "active-kv-shared-branch-root",
    ]
    assert branch_point.resource_pool.capacity_bytes == 238

    for rows in (long_rows, boundary_rows, capacity_rows, branch_rows):
        assert {row["suffix_tokens"] for row in rows} == {1}
        assert {row["output_tokens"] for row in rows} == {32}

    for rows in (long_rows, boundary_rows, capacity_rows):
        assert [row["arrival_offset_ms"] for row in rows] == pytest.approx(
            [index * 1000.0 / 3.0 for index in range(len(rows))]
        )
        by_id = {row["request_id"]: row for row in rows}
        for row in rows[1:]:
            parent = by_id[row["parent_request_id"]]
            parent_ids = tokenizer.encode(parent["prompt"])
            child_ids = tokenizer.encode(row["prompt"])
            lcp = next(
                (
                    index
                    for index, (left, right) in enumerate(
                        zip(parent_ids, child_ids, strict=False)
                    )
                    if left != right
                ),
                min(len(parent_ids), len(child_ids)),
            )
            assert lcp >= parent["prefix_tokens"]


def test_active_kv_tier_growing_reuses_order_with_streaming_geometry():
    baseline = _points()["tier-growing-recall"]
    point = {
        candidate.point_id: candidate for candidate in build_active_kv_workloads()
    }["active-kv-tier-growing"]

    assert len(point.requests) == 52
    assert point.nodes[: len(baseline.nodes)] == baseline.nodes
    for expected, actual in zip(baseline.requests, point.requests[4:], strict=True):
        request_id = expected.request_id.replace(
            baseline.point_id, point.point_id, 1
        )
        parent_request_id = (
            expected.parent_request_id.replace(
                baseline.point_id, point.point_id, 1
            )
            if expected.parent_request_id
            else None
        )
        assert actual == replace(
            expected,
            request_id=request_id,
            timestamp=expected.timestamp + 4,
            scenario="active_kv_tier_growing",
            parent_request_id=parent_request_id,
        )

    active_nodes = point.nodes[len(baseline.nodes) :]
    assert [
        sum(node.block_count for node in point.content_path(active_node.content_id))
        for active_node in active_nodes
    ] == [80, 156, 248]
    assert point.resource_pool.capacity_bytes == 576
    assert point.tier_capacity is None

    rows = materialize_canonical_rows(
        point, _CharacterTokenizer(), request_rate=3.0
    )
    active_rows = rows[:4]
    assert [row["phase"] for row in rows] == ["active-context"] * 4 + [
        request.phase for request in baseline.requests
    ]
    assert [row["prefix_tokens"] for row in active_rows] == [
        1280,
        2496,
        2496,
        3968,
    ]
    assert [row["prompt_tokens"] for row in active_rows] == [
        1281,
        2497,
        2497,
        3969,
    ]
    assert [
        (row["prompt_tokens"] + row["output_tokens"] + 15) // 16
        for row in active_rows
    ] == [83, 159, 159, 251]
    assert [row["depends_on_request_id"] for row in active_rows] == [
        "",
        "active-kv-tier-growing-active-root",
        "active-kv-tier-growing-active-middle",
        "active-kv-tier-growing-active-middle-repeat",
    ]
    target = active_rows[-1]
    assert target["eligible_reuse_tokens"] == 2496
    assert target["scenario"] == "active_kv_tier_growing"
    assert [row["arrival_offset_ms"] for row in rows] == pytest.approx(
        [index * 1000.0 / 3.0 for index in range(52)]
    )

    manifest = build_canonical_manifest(
        point, rows, _CharacterTokenizer(), request_rate=3.0
    )
    assert manifest["output_probe"] == {
        "required": True,
        "comparison_mode": "measured_target_vs_inherited_gpu_reference",
        "score_phases": ["active-context", "cpu-recall", "recall"],
        "target_request_id": "active-kv-tier-growing-active-target",
        "expected_source": "active_cpu_stream",
    }


def test_active_kv_point_is_explicitly_selectable_without_changing_default_suite(
    tmp_path, monkeypatch
):
    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _CharacterTokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=_AutoTokenizer),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "workload-generation",
            "--point",
            "active-kv-tier-growing",
            "--model-path",
            str(tmp_path / "model"),
            "--request-rate",
            "3",
            "--output-dir",
            str(tmp_path / "workloads"),
        ],
    )

    assert workload_main() == 0
    suite = json.loads((tmp_path / "workloads" / "suite.json").read_text())
    assert [point["point_id"] for point in suite["points"]] == [
        "active-kv-tier-growing"
    ]


def test_tier_point_crosses_declared_gpu_cpu_and_ssd_zones():
    point = _points()["tier-growing-recall"]
    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    by_id = {row["request_id"]: row for row in rows}
    root_blocks = {
        node.content_id: node.block_count
        for node in point.nodes
        if node.parent_id is None
    }
    assert root_blocks == {
        "tier-gpu-a-turn-01": 32,
        "tier-gpu-b-turn-01": 32,
        "tier-cpu-c-turn-01": 29,
        "tier-cpu-d-turn-01": 29,
        "tier-ssd-e-turn-01": 32,
        "tier-ssd-f-turn-01": 32,
    }
    expected_counts = {
        "gpu-fit": 10,
        "cpu-spill": 18,
        "cpu-recall": 2,
        "ssd-spill": 12,
        "recall": 6,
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
    assert by_id[point.output_probe_request_id]["prompt"].endswith("A" * 64)

    manifest = build_canonical_manifest(
        point,
        rows,
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    pressure = manifest["resource_pool"]["tier_pressure_contract"]
    assert pressure["capacity_blocks"] == {"gpu": 160, "cpu": 192, "ssd": 224}
    synthetic_working_set = pressure["working_set_blocks_by_phase"]
    assert synthetic_working_set["gpu-fit"] <= 160
    assert 160 < synthetic_working_set["cpu-spill"] <= 352
    assert 160 < synthetic_working_set["cpu-recall"] <= 352
    assert 352 < synthetic_working_set["ssd-spill"] <= 576
    assert 352 < synthetic_working_set["recall"] <= 576
    assert pressure["expected_zone_by_phase"] == {
        "gpu-fit": "gpu",
        "cpu-spill": "cpu",
        "cpu-recall": "cpu",
        "ssd-spill": "ssd",
        "recall": "ssd",
    }
    assert manifest["output_probe"] == {
        "required": True,
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "score_phases": ["cpu-recall", "recall"],
        "target_request_id": "tier-growing-recall-tier-gpu-b-turn-09",
        "expected_source": "any_reused",
    }


def test_independent_roots_do_not_share_any_complete_prefix_block():
    point = _points()["tier-growing-recall"]
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    first_by_root = {}
    for row in rows:
        first_by_root.setdefault(row["content_path"][0], row)
    blocks_by_root = []
    for row in first_by_root.values():
        token_ids = tokenizer.encode(row["prompt"])[: row["prefix_tokens"]]
        blocks_by_root.append(
            {
                tuple(token_ids[start : start + point.block_tokens])
                for start in range(0, len(token_ids), point.block_tokens)
            }
        )
    for index, blocks in enumerate(blocks_by_root):
        assert all(
            not blocks & prior_blocks
            for prior_blocks in blocks_by_root[:index]
        )


def test_capacity_family_changes_only_blocks_per_root():
    smaller = build_capacity_point(480)
    larger = build_capacity_point(960)
    assert len(smaller.nodes) == len(larger.nodes) == 12
    assert {node.block_count for node in smaller.nodes} == {80}
    assert {node.block_count for node in larger.nodes} == {160}
    assert len(smaller.requests) == len(larger.requests) == 60
    assert [
        (request.request_id, request.phase, request.leaf_id)
        for request in smaller.requests
    ] == [
        (request.request_id, request.phase, request.leaf_id)
        for request in larger.requests
    ]
    expected = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
    assert [
        int(request.leaf_id.rsplit("-", 1)[1])
        for request in smaller.requests[:12]
    ] == expected
    sequences = {
        phase: [
            request.leaf_id
            for request in smaller.requests
            if request.phase == phase
        ]
        for phase in ("learn", "shift", "recall", "reshift", "rerecall")
    }
    assert all(
        len(sequence) == 12 and set(Counter(sequence).values()) == {2}
        for sequence in sequences.values()
    )
    assert sequences["learn"] == sequences["recall"] == sequences["rerecall"]
    assert sequences["shift"] == sequences["reshift"]
    native_points = build_native_workloads()
    one_token_suffix_point_ids = {
        "conversation-growing-recall",
        "agent-branching-recall",
        "low-stable-long-prefix",
        "high-stable-hot-cold",
        "rag-long-doc",
        "multi-tenant-abrupt-recall",
    }
    assert {
        request.suffix_blocks
        for point in native_points
        if point.point_id not in one_token_suffix_point_ids
        for request in point.requests
    } == {4}
    one_token_suffix_points = {
        point.point_id: point
        for point in native_points
        if point.point_id in one_token_suffix_point_ids
    }
    assert all(
        {request.suffix_blocks for request in point.requests} == {0}
        for point in one_token_suffix_points.values()
    )
    assert {
        request.suffix_tokens
        for point in native_points
        if point.point_id not in one_token_suffix_points
        for request in point.requests
    } == {None}
    assert all(
        {request.suffix_tokens for request in point.requests} == {1}
        for point in one_token_suffix_points.values()
    )

    rows = materialize_canonical_rows(smaller, _CharacterTokenizer(), request_rate=3.0)
    manifest = build_canonical_manifest(
        smaller,
        rows,
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    assert manifest["score_phases"] == ["recall", "rerecall"]
    assert manifest["capacity_experiment"] == {
        "schema_version": "saver.capacity-single-variable.v1",
        "variable": "scored_working_set_blocks",
        "value": 480,
        "scored_working_set_blocks": 480,
        "pressure_blocks": 480,
        "pressure_root_count": 6,
        "pressure_relationship": "equal_independent_shift_roots",
        "invariant_id": "fixed-6-score-roots-equal-pressure-5-phases-v4",
        "score_grain": "first_request_per_root_per_phase",
        "score_root_count_per_barrier": 6,
        "score_request_ids": [
            "canonical-capacity-0024",
            "canonical-capacity-0025",
            "canonical-capacity-0026",
            "canonical-capacity-0027",
            "canonical-capacity-0028",
            "canonical-capacity-0029",
            "canonical-capacity-0048",
            "canonical-capacity-0049",
            "canonical-capacity-0050",
            "canonical-capacity-0051",
            "canonical-capacity-0052",
            "canonical-capacity-0053",
        ],
        "score_request_ids_by_phase": {
            "recall": [
                "canonical-capacity-0024",
                "canonical-capacity-0025",
                "canonical-capacity-0026",
                "canonical-capacity-0027",
                "canonical-capacity-0028",
                "canonical-capacity-0029",
            ],
            "rerecall": [
                "canonical-capacity-0048",
                "canonical-capacity-0049",
                "canonical-capacity-0050",
                "canonical-capacity-0051",
                "canonical-capacity-0052",
                "canonical-capacity-0053",
            ],
        },
    }
    assert len(rows) == 60
    assert {request.suffix_blocks for request in smaller.requests} == {0}
    assert {request.suffix_tokens for request in smaller.requests} == {1}
    assert {row["suffix_tokens"] for row in rows} == {1}
    assert all(row["prompt_tokens"] == row["prefix_tokens"] + 1 for row in rows)
    assert {row["prompt_tokens"] for row in rows} == {
        80 * smaller.block_tokens + 1
    }
    score_ids = set(manifest["capacity_experiment"]["score_request_ids"])
    assert all(
        row["eligible_reuse_tokens"] == row["prefix_tokens"]
        for row in rows
        if row["request_id"] in score_ids
    )
    assert manifest["output_probe"]["target_request_id"] is None
    assert manifest["output_probe"]["expected_source"] == "any_reused"

    assert build_capacity_point(6).nodes[0].block_count == 1
    with pytest.raises(ValueError, match="divide evenly across 6 roots"):
        build_capacity_point(7)


def test_capacity_720_scores_first_request_for_each_root_after_each_barrier():
    point = build_capacity_point(720)
    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    manifest = build_canonical_manifest(
        point,
        rows,
        _CharacterTokenizer(),
        request_rate=3.0,
    )

    score_ids = manifest["capacity_experiment"]["score_request_ids"]
    assert score_ids[:6] == [
        "canonical-capacity-0024",
        "canonical-capacity-0025",
        "canonical-capacity-0026",
        "canonical-capacity-0027",
        "canonical-capacity-0028",
        "canonical-capacity-0029",
    ]
    assert score_ids[6:] == [
        "canonical-capacity-0048",
        "canonical-capacity-0049",
        "canonical-capacity-0050",
        "canonical-capacity-0051",
        "canonical-capacity-0052",
        "canonical-capacity-0053",
    ]


def test_restored_fixed_prefix_and_model_route_coverage():
    points = _points()
    abrupt = points["multi-tenant-abrupt-recall"]
    phases = {
        phase: [request.leaf_id for request in abrupt.requests if request.phase == phase]
        for phase in ("learn", "shift", "recall")
    }
    assert phases["learn"] == phases["recall"]
    assert set(phases["learn"]).isdisjoint(phases["shift"])

    rag = points["rag-long-doc"]
    assert {request.leaf_id for request in rag.requests if request.phase == "recall"} == {
        "rag-hot-doc-a",
        "rag-hot-doc-b",
    }

    switch = points["agent-model-switch"]
    assert switch.resource_pool.shared_namespaces == ("model-a", "model-b")
    assert {request.model_route for request in switch.requests} == {
        "model-a",
        "model-b",
    }
    assert all(request.model_route == request.namespace for request in switch.requests)


def test_fixed_guardrails_use_bounded_prompts_and_frozen_tier_pressure():
    tokenizer = _CharacterTokenizer()
    points = _points()
    low = points["low-stable-long-prefix"]
    assert [node.block_count for node in low.nodes] == [120]
    assert len(low.requests) == 12
    expected = {
        "high-stable-hot-cold": {
            "nodes": {80: 2, 24: 16},
            "phases": {"learn": 8, "pressure": 16, "recall": 8},
            "working_set": {"learn": 256, "pressure": 448, "recall": 544},
            "zones": {"learn": "cpu", "pressure": "ssd", "recall": "ssd"},
            "probe": "high-stable-hot-cold-0030",
        },
        "rag-long-doc": {
            "nodes": {96: 2, 30: 12},
            "phases": {"learn": 2, "shift": 12, "recall": 4},
            "working_set": {"learn": 192, "shift": 552, "recall": 552},
            "zones": {"learn": "cpu", "shift": "ssd", "recall": "ssd"},
            "probe": "rag-long-doc-0017",
        },
        "multi-tenant-abrupt-recall": {
            "nodes": {96: 4},
            "phases": {"learn": 16, "shift": 16, "recall": 16},
            "working_set": {"learn": 192, "shift": 384, "recall": 384},
            "zones": {"learn": "cpu", "shift": "ssd", "recall": "ssd"},
            "probe": "multi-tenant-abrupt-recall-0047",
        },
    }

    for point_id in (low.point_id, *expected):
        point = points[point_id]
        rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
        assert point.resource_pool.capacity_bytes == 576
        assert {(request.suffix_blocks, request.suffix_tokens) for request in point.requests} == {
            (0, 1)
        }
        assert max(row["prompt_tokens"] for row in rows) < 2048
        if point_id == low.point_id:
            continue
        contract = expected[point_id]
        assert Counter(node.block_count for node in point.nodes) == contract["nodes"]
        assert Counter(request.phase for request in point.requests) == contract["phases"]
        manifest = build_canonical_manifest(point, rows, tokenizer, request_rate=3.0)
        pressure = manifest["resource_pool"]["tier_pressure_contract"]
        assert pressure["capacity_blocks"] == {
            "gpu": 160,
            "cpu": 192,
            "ssd": 224,
        }
        assert pressure["working_set_blocks_by_phase"] == contract["working_set"]
        assert pressure["expected_zone_by_phase"] == contract["zones"]
        probe = manifest["output_probe"]
        assert probe["target_request_id"] == contract["probe"]
        assert probe["expected_source"] == "any_reused"


def test_every_suite_point_has_an_explicit_same_server_output_probe():
    tokenizer = _CharacterTokenizer()
    for point in build_native_workloads():
        rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
        manifest = build_canonical_manifest(
            point, rows, tokenizer, request_rate=3.0
        )
        probe = manifest["output_probe"]
        assert probe["required"] is True
        assert probe["comparison_mode"] == (
            "measured_target_vs_same_boundary_gpu_reference"
        )
        assert probe["target_request_id"] in {
            request.request_id for request in point.requests
        }
        target = next(
            request
            for request in point.requests
            if request.request_id == probe["target_request_id"]
        )
        assert not point.score_phases or target.phase in point.score_phases
        assert probe["expected_source"] in {
            "gpu_local",
            "ssd_promotion",
            "any_external",
            "any_reused",
        }
        pool = manifest["resource_pool"]
        if point.tier_capacity is None:
            assert pool["binding"] == "descriptive_only"
            assert pool["enforced_by_runner"] is False
            assert pool["design_capacity_blocks"] == (
                point.resource_pool.capacity_bytes
            )
        else:
            assert pool["binding"] == "native_tier_geometry_required"
            assert pool["enforced_by_runner"] is True


def test_regret2_qualification_workloads_are_registered_as_fixed_10x48_windows(
    monkeypatch, capsys
):
    expected_phases = {
        "regret2-scan-drift-480": (
            "old-hot-warm",
            "pressure",
            "old-recall",
            "scan-a",
            "old-new-36-12",
            "scan-b",
            "old-new-12-36",
            "new-stable",
            "return-36-12",
            "old-rerecall",
        ),
        "regret2-branch-tier-480": (
            "agent-root-warmup",
            "tier-pressure",
            "branch-a",
            "branch-b-failure",
            "branch-a-recall",
            "ssd-pressure",
            "branch-b-retry",
            "tool-scan",
            "branch-a-return",
            "branch-b-return",
        ),
        "regret2-stable-rag-480": (
            "stable-hot-warmup",
            "cold-doc-pressure",
            "hot-recall",
            "retrieval-scan-a",
            "secondary-stable",
            "retrieval-scan-b",
            "hot-secondary-mix",
            "retrieval-scan-c",
            "hot-return",
            "hot-rerecall",
        ),
    }
    registered = {point.point_id: point for point in build_regret2_workloads()}
    assert "regret2-long-480" in registered

    for point_id, phase_order in expected_phases.items():
        point = build_regret2_point(point_id)
        assert registered[point_id] == point
        assert len(point.requests) == 480
        assert list(dict.fromkeys(request.phase for request in point.requests)) == list(
            phase_order
        )
        assert Counter(request.phase for request in point.requests) == {
            phase: 48 for phase in phase_order
        }
        assert tuple(request.score_window for request in point.requests) == tuple(
            request.phase for request in point.requests
        )
        assert point.score_phases == phase_order[2:]
        assert point.scored_window_phases == phase_order[2:]
        rebuilt = build_regret2_point(point_id)
        assert rebuilt.nodes == point.nodes
        assert rebuilt.requests == point.requests

    monkeypatch.setattr(sys, "argv", ["workload-generation", "--list"])
    assert workload_main() == 0
    listed = set(capsys.readouterr().out.splitlines())
    assert set(expected_phases) <= listed


def test_regret2_scan_drift_materializes_fixed_recall_and_mix_accesses():
    point = build_regret2_point("regret2-scan-drift-480")
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    assert len({row["session_id"] for row in rows}) == point.session_count == 32

    def leaves(phase: str) -> list[str]:
        return [request.leaf_id for request in _phase_requests(point, phase)]

    assert leaves("old-hot-warm") == leaves("old-recall") == leaves("old-rerecall")
    expected_mix = {
        "old-new-36-12": (36, 12),
        "old-new-12-36": (12, 36),
        "return-36-12": (36, 12),
    }
    for phase, counts in expected_mix.items():
        phase_leaves = leaves(phase)
        old_count = sum("-old-" in leaf for leaf in phase_leaves)
        assert (old_count, len(phase_leaves) - old_count) == counts
    assert leaves("old-new-36-12") == leaves("return-36-12")

    assert {
        node.block_count
        for node in point.nodes
        if "-old-" in node.content_id or "-new-" in node.content_id
    } == {12}
    scan_leaves = {
        request.leaf_id
        for phase in ("pressure", "scan-a", "scan-b")
        for request in _phase_requests(point, phase)
    }
    assert len(scan_leaves) == 144
    assert {point.node_map()[leaf].block_count for leaf in scan_leaves} == {8}

    materialized_by_phase = {
        phase: [row for row in rows if row["phase"] == phase]
        for phase in ("old-hot-warm", "pressure", "scan-a", "scan-b")
    }
    assert all(
        row["eligible_reuse_tokens"] == 192
        for row in materialized_by_phase["old-hot-warm"][16:]
    )
    assert all(
        row["eligible_reuse_tokens"] == 0
        for phase in ("pressure", "scan-a", "scan-b")
        for row in materialized_by_phase[phase]
    )


def test_regret2_scan_drift_shadow_adds_only_an_unscored_observation_tail():
    point = build_regret2_point("regret2-scan-drift-shadow-544")
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    manifest = build_canonical_manifest(point, rows, tokenizer, request_rate=3.0)

    assert len(point.requests) == len(rows) == 544
    cooldown = _phase_requests(point, "feedback-cooldown")
    assert len(cooldown) == 64
    assert len({request.leaf_id for request in cooldown}) == 16
    assert [request.leaf_id for request in cooldown[:16]] * 4 == [
        request.leaf_id for request in cooldown
    ]
    assert point.score_phases == tuple(
        window["window_id"] for window in manifest["scored_windows"][2:10]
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
        False,
    ]
    assert len(
        {
            request_id
            for window in manifest["scored_windows"]
            if window["score"] is True
            for request_id in window["request_ids"]
        }
    ) == 384


def test_regret2_recovery_cost_contrast_has_equal_frequency_and_tier_pressure():
    point = build_regret2_point("regret2-recovery-cost-contrast")
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    manifest = build_canonical_manifest(point, rows, tokenizer, request_rate=3.0)

    assert len(point.requests) == len(rows) == 544
    phases = tuple(dict.fromkeys(request.phase for request in point.requests))
    assert [len(_phase_requests(point, phase)) for phase in phases] == [
        *([48] * 10),
        64,
    ]
    assert [zone for _phase, zone in point.tier_capacity.expected_zone_by_phase] == [
        "ssd",
        "ssd",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
        "overflow",
    ]
    assert point.output_probe is True
    assert point.output_probe_request_id is None
    assert point.output_probe_expected_source == "any_external"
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
        False,
    ]

    candidate_phases = set(phases[:10])
    candidates = {
        request.leaf_id
        for request in point.requests
        if "-candidate-" in request.leaf_id
    }
    assert len(candidates) == 24
    for phase in candidate_phases:
        counts = {
            leaf: sum(
                request.phase == phase and request.leaf_id == leaf
                for request in point.requests
            )
            for leaf in candidates
        }
        assert set(counts.values()) == {1}
    assert {
        point.node_map()[leaf].block_count for leaf in candidates
    } == {8}
    assert all(
        point.node_map()[leaf].parent_id is None
        for leaf in candidates
    )
    pressure = manifest["resource_pool"]["tier_pressure_contract"]
    assert list(pressure["working_set_blocks_by_phase"].values()) == [
        384, 576, 640, 640, 640, 640, 640, 640, 640, 640, 640
    ]
    assert point.session_count == len({row["session_id"] for row in rows}) == 80

    for phase in phases[4:10]:
        phase_requests = _phase_requests(point, phase)
        assert len(phase_requests) == 48
        for slot in range(12):
            deep, cpu, pressure_a, pressure_b = phase_requests[
                slot * 4 : slot * 4 + 4
            ]
            assert "-candidate-s-" in deep.leaf_id
            assert "-candidate-c-" in cpu.leaf_id
            assert deep.leaf_id.rsplit("-", 1)[-1] == cpu.leaf_id.rsplit("-", 1)[-1]
            assert "-pressure-" in pressure_a.leaf_id
            assert "-pressure-" in pressure_b.leaf_id


def test_regret2_branch_tier_has_real_growth_edges_and_materialized_parent_lcp():
    point = build_regret2_point("regret2-branch-tier-480")
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    by_id = {row["request_id"]: row for row in rows}
    assert len({row["session_id"] for row in rows}) == point.session_count == 16

    assert sum(node.parent_id is not None for node in point.nodes) == 64
    parent_rows = [row for row in rows if row["parent_request_id"]]
    assert len(parent_rows) == 64
    expected_prefix_tokens = {
        "branch-a": 256,
        "branch-b": 256,
        "branch-b-failure": 384,
        "branch-b-retry": 512,
    }
    for row in parent_rows:
        parent = by_id[row["parent_request_id"]]
        parent_ids = tokenizer.encode(parent["prompt"])
        child_ids = tokenizer.encode(row["prompt"])
        assert child_ids[: len(parent_ids)] == parent_ids
        assert row["parent_token_lcp_tokens"] == len(parent_ids)
        assert _token_lcp(parent_ids, child_ids) == len(parent_ids)
        kind = next(
            kind
            for kind in sorted(expected_prefix_tokens, key=len, reverse=True)
            if f"-{kind}-" in row["prefix_group"]
        )
        assert row["prefix_tokens"] == expected_prefix_tokens[kind]
        assert row["prompt_tokens"] == expected_prefix_tokens[kind] + 1

    agent_zero = [
        row
        for row in rows
        if row["session_id"] == "agent-000"
        and row["prefix_group"].removeprefix(f"{point.point_id}-").startswith(
            ("agent-root-", "branch-")
        )
    ]
    assert sorted(set(row["prefix_tokens"] for row in agent_zero)) == [
        192,
        256,
        384,
        512,
    ]
    assert [
        request.leaf_id for request in _phase_requests(point, "branch-a")
    ] == [
        request.leaf_id for request in _phase_requests(point, "branch-a-recall")
    ] == [
        request.leaf_id for request in _phase_requests(point, "branch-a-return")
    ]
    assert [
        request.leaf_id for request in _phase_requests(point, "branch-b-retry")
    ] == [
        request.leaf_id for request in _phase_requests(point, "branch-b-return")
    ]
    for phase in ("tier-pressure", "ssd-pressure", "tool-scan"):
        phase_requests = _phase_requests(point, phase)
        assert len({request.leaf_id for request in phase_requests}) == 48
        assert {
            point.node_map()[request.leaf_id].block_count for request in phase_requests
        } == {8}


def test_regret2_stable_rag_replays_stable_roots_and_keeps_retrieval_one_shot():
    point = build_regret2_point("regret2-stable-rag-480")
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    assert len({row["session_id"] for row in rows}) == point.session_count == 16

    assert Counter(node.block_count for node in point.nodes) == {12: 16, 8: 192}

    def leaves(phase: str) -> list[str]:
        return [request.leaf_id for request in _phase_requests(point, phase)]

    assert (
        leaves("stable-hot-warmup")
        == leaves("hot-recall")
        == leaves("hot-return")
        == leaves("hot-rerecall")
    )
    mixed = leaves("hot-secondary-mix")
    assert sum("-hot-" in leaf for leaf in mixed) == 24
    assert sum("-secondary-" in leaf for leaf in mixed) == 24

    retrieval_phases = (
        "cold-doc-pressure",
        "retrieval-scan-a",
        "retrieval-scan-b",
        "retrieval-scan-c",
    )
    retrieval_requests = [
        request
        for phase in retrieval_phases
        for request in _phase_requests(point, phase)
    ]
    assert len({request.leaf_id for request in retrieval_requests}) == 192
    assert all(
        point.node_map()[request.leaf_id].block_count == 8
        for request in retrieval_requests
    )

    retrieval_ids = {request.request_id for request in retrieval_requests}
    assert all(
        row["eligible_reuse_tokens"] == 0
        for row in rows
        if row["request_id"] in retrieval_ids
    )
    hot_warm_rows = [row for row in rows if row["phase"] == "stable-hot-warmup"]
    assert all(row["eligible_reuse_tokens"] == 192 for row in hot_warm_rows[8:])
