from __future__ import annotations

from copy import deepcopy

import pytest

from experiments.policy_replay.contracts import ContractError
from experiments.policy_replay.workload_quality import build_workload_quality
from experiments.workload_generation.contracts import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    build_manifest,
    materialize_canonical_rows,
    materialize_lookup_rows,
    write_canonical_bundle,
)
from experiments.workload_generation.scenarios import (
    build_policy_workload_suite,
    build_tier_aware_native_point,
    build_tier_weighted_native_point,
)
from experiments.workload_generation.tier_pressure import (
    audit_two_tier_lru_pressure,
    estimate_two_class_service_demand,
)


def _point(point_id: str) -> WorkloadPointSpec:
    return next(
        point
        for point in build_policy_workload_suite().points
        if point.point_id == point_id
    )


def test_suite_has_one_calibration_and_eight_deterministic_points():
    first = build_policy_workload_suite()
    second = build_policy_workload_suite()

    assert len(first.points) == 8
    assert sum(point.role == "calibration" for point in first.points) == 1
    assert [point.point_id for point in first.points] == [
        point.point_id for point in second.points
    ]
    for left, right in zip(first.points, second.points, strict=True):
        assert materialize_lookup_rows(left) == materialize_lookup_rows(right)


def test_content_parent_chain_and_namespace_define_reuse_identity():
    conversation = materialize_lookup_rows(_point("conversation-growing-prefix"))
    session_zero = [
        row for row in conversation if row["tenant_id"] == "session-0"
    ]
    assert session_zero[1]["chunk_hashes"][:48] == session_zero[0][
        "chunk_hashes"
    ][:48]
    assert session_zero[1]["chunk_hashes"][-4:] != session_zero[0][
        "chunk_hashes"
    ][-4:]

    switched = materialize_lookup_rows(_point("agent-model-switch"))
    model_a = {
        content_id
        for row in switched
        if row["namespace"] == "model-a"
        for content_id in row["chunk_hashes"]
    }
    model_b = {
        content_id
        for row in switched
        if row["namespace"] == "model-b"
        for content_id in row["chunk_hashes"]
    }
    assert model_a.isdisjoint(model_b)


def test_calibration_has_prefix_headroom_and_dense_feedback():
    point = _point("multi-tenant-abrupt-recall")
    rows = materialize_lookup_rows(point)
    quality = build_workload_quality(rows, build_manifest(point, rows))

    assert quality["gates"]["calibration_go"] is True
    assert quality["gates"]["required_phase_positive"] == {
        "learn": True,
        "shift": True,
        "recall": True,
    }
    prefix = quality["headroom"]["results"]["bounded_prefix_future"]
    ordinary = quality["headroom"]["results"]["bounded_belady"]
    assert prefix["non_lru_decision_count"] >= 1000
    assert prefix["metrics"]["overall"]["continuous_prefix_hit_tokens"] > ordinary[
        "metrics"
    ]["overall"]["continuous_prefix_hit_tokens"]
    assert quality["headroom"]["deltas_vs_lru"]["bounded_prefix_future"][
        "overall"
    ]["continuous_prefix_hit_rate_pp"] >= 5.0


def test_native_tier_pressure_point_exceeds_both_tiers_before_recall():
    point = build_tier_aware_native_point()
    rows = materialize_lookup_rows(point)
    canonical = materialize_canonical_rows(
        point,
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    audit = audit_two_tier_lru_pressure(
        rows,
        gpu_capacity_blocks=727,
        cpu_capacity_blocks=455,
    )

    assert len(rows) == 48
    assert {row["prompt_tokens"] for row in rows} == {3904}
    assert {row["prompt_tokens"] for row in canonical} == {3904}
    assert {row["prefix_tokens"] for row in canonical} == {3840}
    assert 3840 <= canonical[5]["eligible_reuse_tokens"] < 3904
    assert canonical[-1]["arrival_offset_ms"] == pytest.approx(47000 / 3)
    assert audit["input"] == {
        "request_count": 48,
        "gpu_capacity_blocks": 727,
        "cpu_capacity_blocks": 455,
        "combined_capacity_blocks": 1182,
        "max_request_blocks": 244,
    }
    assert audit["shared_working_set_blocks_by_phase"] == {
        "learn": 1200,
        "shift": 1200,
        "recall": 1200,
    }
    assert audit["gates"]["go"] is True
    assert audit["pre_recall"]["cpu_eviction_blocks"] >= 64
    assert audit["pre_recall"]["ghost_recall_blocks"] > 0


def test_native_tier_weighted_point_preserves_pressure_and_service_proxy():
    point = build_tier_weighted_native_point()
    rows = materialize_lookup_rows(point)
    audit = audit_two_tier_lru_pressure(
        rows,
        gpu_capacity_blocks=727,
        cpu_capacity_blocks=455,
    )
    service = estimate_two_class_service_demand(
        audit,
        gpu_local_seconds=0.150,
        non_gpu_local_seconds=0.550,
        offered_rps=3.0,
        capacity_multiplier=1.1,
    )

    assert len(rows) == 48
    assert {row["prompt_tokens"] for row in rows} == {3904}
    assert audit["shared_working_set_blocks_by_phase"] == {
        "learn": 1200,
        "shift": 1200,
        "recall": 1200,
    }
    assert audit["pre_recall"] == {
        "cpu_eviction_blocks": 1826,
        "ghost_recall_blocks": 480,
        "ghost_recall_per_cpu_eviction": pytest.approx(480 / 1826),
        "first_ghost_recall_request_index": 14,
    }
    assert audit["request_mix"] == {
        "gpu_local_prefix_requests": 30,
        "non_gpu_local_prefix_requests": 18,
        "non_gpu_local_fraction": 0.375,
    }
    assert audit["gates"]["go"] is True
    assert service["weighted_service_seconds"] == pytest.approx(0.300)
    assert service["projected_capacity_rps"] == pytest.approx(10 / 3)
    assert service["screen_passed"] is True


def test_quality_rejects_trace_manifest_drift():
    point = _point("low-stable-long-prefix")
    rows = materialize_lookup_rows(point)
    manifest = build_manifest(point, rows)
    changed = deepcopy(rows)
    changed[0]["request_id"] = "changed"

    with pytest.raises(ContractError, match="request order mismatch"):
        build_workload_quality(changed, manifest)


def test_shared_pool_handles_mixed_namespace_block_bytes():
    point = _point("agent-model-switch")
    rows = materialize_lookup_rows(point)
    quality = build_workload_quality(rows, build_manifest(point, rows))

    assert quality["namespace_integrity"]["cross_namespace_hash_count"] == 0
    assert quality["headroom"]["input"]["capacity_blocks"] == 640
    for result in quality["headroom"]["results"].values():
        assert result["decision_resident_pressure"]["max"] <= 1.0


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def test_canonical_materializer_preserves_parent_prefix():
    point = WorkloadPointSpec(
        point_id="canonical-micro",
        role="adaptability",
        block_tokens=2,
        nodes=(
            ContentNode("root", None, 2),
            ContentNode("child", "root", 2),
        ),
        requests=(
            RequestSpec(
                "root-request",
                0.0,
                "root",
                1,
                2,
                "learn",
                "micro",
            ),
            RequestSpec(
                "child-request",
                1.0,
                "child",
                1,
                2,
                "recall",
                "micro",
            ),
        ),
        resource_pool=ResourcePoolSpec("micro-pool", 16, ("model-a",)),
        description="canonical micro",
    )

    rows = materialize_canonical_rows(point, _CharacterTokenizer())

    assert rows[0]["prompt_tokens"] == 6
    assert rows[1]["prompt_tokens"] == 10
    assert rows[1]["prompt"].startswith(rows[0]["prompt"][:4])
    assert rows[0]["analysis_metadata"]["phase"] == "learn"


def test_canonical_materializer_uses_request_order_for_fixed_rate(tmp_path):
    point = WorkloadPointSpec(
        point_id="canonical-rate",
        role="adaptability",
        block_tokens=2,
        nodes=(
            ContentNode("root", None, 2),
            ContentNode("child", "root", 2),
        ),
        requests=(
            RequestSpec("first", 0.0, "root", 1, 2, "learn", "micro"),
            RequestSpec("second", 1.0, "child", 1, 2, "recall", "micro"),
            RequestSpec("third", 99.0, "root", 1, 2, "recall", "micro"),
        ),
        resource_pool=ResourcePoolSpec("micro-pool", 16, ("model-a",)),
        description="canonical rate",
    )
    tokenizer = _CharacterTokenizer()

    rows = materialize_canonical_rows(point, tokenizer, request_rate=3.0)
    manifest = build_canonical_manifest(
        point,
        rows,
        tokenizer,
        request_rate=3.0,
    )
    trace_path, manifest_path, written = write_canonical_bundle(
        point,
        tmp_path,
        tokenizer,
        request_rate=3.0,
    )

    assert [row["arrival_offset_ms"] for row in rows] == pytest.approx(
        [0.0, 1000.0 / 3.0, 2000.0 / 3.0]
    )
    assert rows[1]["prompt_tokens"] == len(tokenizer.encode(rows[1]["prompt"]))
    source = next(row for row in rows if row["request_id"] == "first")
    child = next(row for row in rows if row["request_id"] == "second")
    source_ids = tokenizer.encode(source["prompt"])
    child_ids = tokenizer.encode(child["prompt"])
    actual_lcp = next(
        (
            index
            for index, (left, right) in enumerate(zip(source_ids, child_ids))
            if left != right
        ),
        min(len(source_ids), len(child_ids)),
    )
    assert child["eligible_reuse_tokens"] == actual_lcp
    assert manifest["trace_schema_version"] == "saver.policy-workload-canonical.v1"
    assert written == manifest
    assert trace_path.name == "requests.jsonl"
    assert manifest_path.name == "manifest.json"
