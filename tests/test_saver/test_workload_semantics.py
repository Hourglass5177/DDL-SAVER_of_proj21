from __future__ import annotations

from collections import Counter

from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
)
from experiments.workload_generation.scenarios import (
    build_capacity_point,
    build_native_workloads,
)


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
        "high-stable-hot-cold",
        "rag-long-doc",
        "multi-tenant-abrupt-recall",
        "agent-model-switch",
        "request-preemption-stress",
        "rag-preemption-burst",
        "agent-preemption-burst",
    }
    tier = points["tier-growing-recall"]
    conversation = points["conversation-growing-recall"]
    agent = points["agent-branching-recall"]
    scan = points["hot-cold-scan"]
    drift = points["gradual-drift"]
    assert len(tier.requests) == 48
    assert sum(request.parent_request_id is not None for request in tier.requests) == 42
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


def test_request_preemption_stress_has_multi_victim_decode_overlap():
    point = _points()["request-preemption-stress"]
    warmup = [request for request in point.requests if request.phase == "warmup"]
    stress = [request for request in point.requests if request.phase == "stress"]

    assert len(warmup) == len(stress) == 8
    assert all(request.parent_request_id is None for request in warmup)
    assert all(request.parent_request_id is not None for request in stress)
    assert {request.tenant_id for request in warmup} == {
        request.tenant_id for request in stress
    }
    assert {request.output_tokens for request in warmup} == {32}
    assert {request.output_tokens for request in stress} == {512}
    assert [
        sum(node.block_count for node in point.content_path(request.leaf_id))
        for request in stress
    ] == [40, 48, 56, 64, 72, 80, 88, 96]
    assert point.resource_pool.capacity_bytes == 520
    assert point.output_probe_request_id == stress[0].request_id
    assert point.output_probe_expected_source == "any_reused"

    rows = materialize_canonical_rows(
        point, _CharacterTokenizer(), request_rate=16.0
    )
    stress_rows = [row for row in rows if row["phase"] == "stress"]
    assert all(row["depends_on_request_id"] for row in stress_rows)
    assert all(row["eligible_reuse_tokens"] > 0 for row in stress_rows)
    assert [row["prompt_tokens"] // point.block_tokens for row in stress_rows] == [
        44,
        52,
        60,
        68,
        76,
        84,
        92,
        100,
    ]
    assert sum(
        row["prompt_tokens"] // point.block_tokens
        + row["output_tokens"] // point.block_tokens
        for row in stress_rows
    ) == 832

    manifest = build_canonical_manifest(
        point, rows, _CharacterTokenizer(), request_rate=16.0
    )
    assert manifest["arrival_process"] == {
        "kind": "fixed_rate",
        "request_rate": 16.0,
        "phase_barriers": True,
        "phase_order": ["warmup", "stress"],
    }


def test_rag_preemption_burst_has_multiple_large_realistic_victims():
    point = _points()["rag-preemption-burst"]
    stress = [request for request in point.requests if request.phase == "stress"]

    assert len(stress) == 6
    assert [request.output_tokens for request in stress] == [
        384,
        512,
        384,
        512,
        384,
        512,
    ]
    assert point.resource_pool.capacity_bytes == 680
    rows = materialize_canonical_rows(
        point, _CharacterTokenizer(), request_rate=12.0
    )
    stress_rows = [row for row in rows if row["phase"] == "stress"]
    assert [row["prompt_tokens"] // point.block_tokens for row in stress_rows] == [
        84,
        92,
        104,
        112,
        124,
        132,
    ]
    final_blocks = [
        row["prompt_tokens"] // point.block_tokens
        + row["output_tokens"] // point.block_tokens
        for row in stress_rows
    ]
    assert final_blocks == [108, 124, 128, 144, 148, 164]
    assert sum(final_blocks) == 816
    assert sum(blocks >= 816 - 680 for blocks in final_blocks) == 3


def test_agent_preemption_burst_requires_a_multi_victim_sequence():
    point = _points()["agent-preemption-burst"]
    stress = [request for request in point.requests if request.phase == "stress"]

    assert len(stress) == 10
    assert point.resource_pool.capacity_bytes == 560
    rows = materialize_canonical_rows(
        point, _CharacterTokenizer(), request_rate=20.0
    )
    stress_rows = [row for row in rows if row["phase"] == "stress"]
    final_blocks = [
        row["prompt_tokens"] // point.block_tokens
        + row["output_tokens"] // point.block_tokens
        for row in stress_rows
    ]
    assert final_blocks == [52, 64, 76, 88, 100, 72, 84, 96, 108, 120]
    projected_shortfall = sum(final_blocks) - point.resource_pool.capacity_bytes
    assert projected_shortfall == 300
    assert max(final_blocks) < projected_shortfall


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
            assert row["eligible_reuse_tokens"] >= by_id[parent_id]["prompt_tokens"]
            assert row["depends_on_request_id"] == parent_id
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


def test_independent_roots_do_not_share_one_complete_token_block():
    point = _points()["tier-growing-recall"]
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    first_by_root = {}
    for row in rows:
        first_by_root.setdefault(row["content_path"][0], row)
    prefixes = [
        tuple(tokenizer.encode(row["prompt"])[: point.block_tokens])
        for row in first_by_root.values()
    ]
    assert len(prefixes) == len(set(prefixes))


def test_capacity_family_changes_only_blocks_per_root():
    smaller = build_capacity_point(960)
    larger = build_capacity_point(1200)
    assert len(smaller.nodes) == len(larger.nodes) == 12
    assert {node.block_count for node in smaller.nodes} == {80}
    assert {node.block_count for node in larger.nodes} == {100}
    assert len(smaller.requests) == len(larger.requests) == 60
    assert [
        (request.request_id, request.phase, request.leaf_id)
        for request in smaller.requests
    ] == [
        (request.request_id, request.phase, request.leaf_id)
        for request in larger.requests
    ]
    expected = [0, 1, 0, 2, 0, 3, 1, 4, 0, 5, 1, 2]
    assert [
        int(request.leaf_id.rsplit("-", 1)[1])
        for request in smaller.requests[:12]
    ] == expected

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
        "variable": "working_set_blocks",
        "value": 960,
        "invariant_id": "fixed-12-roots-5-phases-v1",
    }
    assert manifest["output_probe"]["target_request_id"] == (
        "canonical-capacity-0059"
    )
    assert manifest["output_probe"]["expected_source"] == "any_reused"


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
