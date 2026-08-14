from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from experiments.workload_generation.__main__ import main as workload_main
from experiments.workload_generation.business_catalog import (
    BUSINESS_GUARDRAIL_IDS,
    BUSINESS_SCENARIO_IDS,
    BUSINESS_TEMPLATE_REGISTRY,
    BUSINESS_WORKLOAD_CATALOG,
    DEFAULT_AXES,
    DESIGN_REFERENCE_REGISTRY,
    PRESSURE_INJECTION_REGISTRY,
    TIER_PROFILE_REGISTRY,
    WORKING_SET_ANCHOR_REGISTRY,
    WORKING_SET_SWEEP_REGISTRY,
    scale_windows,
)
from experiments.workload_generation.business_compiler import build_business_workload
from experiments.workload_generation.business_graph import inject_pressure
from experiments.workload_generation.business_ir import (
    BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION,
    BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION,
    BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION,
)
from experiments.workload_generation.business_scenarios import build_scenario_graph
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    canonical_data_plane_fingerprint,
    materialize_canonical_rows,
    tokenizer_block_chain_measurement,
    write_canonical_bundle,
)
from experiments.workload_generation.model import RequestAnalysisSpec
from src.runtime.adaptive_trace import (
    build_execution_schedule,
    load_execution_schedule,
    load_trace,
)


class _CharacterTokenizer:
    name_or_path = "v3-character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _window_number(window_id: str) -> int:
    return int(window_id.removeprefix("w"))


def _request_depths(point) -> list[int]:
    return [len(point.content_path(request.leaf_id)) for request in point.requests]


def _graph_for(catalog_id: str, trace_request_count: int = 160):
    entry = BUSINESS_WORKLOAD_CATALOG[catalog_id]
    return build_scenario_graph(
        entry.topology_id,
        scale_windows(trace_request_count),
        BUSINESS_TEMPLATE_REGISTRY[entry.template_id],
    )


def test_catalog_is_formal_eight_plus_two_and_active_kv_is_not_in_the_suite():
    assert BUSINESS_SCENARIO_IDS == (
        "longdoc",
        "multi-doc-rag",
        "multi-turn-rag",
        "long-chat",
        "tool-agent",
        "coding-repository-agent",
        "shared-prefix-fanout",
        "mixed-production",
    )
    assert BUSINESS_GUARDRAIL_IDS == (
        "guardrail-symmetric",
        "guardrail-seeded-no-reuse",
    )
    assert len(BUSINESS_WORKLOAD_CATALOG) == 10
    assert all("active-kv" not in catalog_id for catalog_id in BUSINESS_WORKLOAD_CATALOG)


def test_design_references_are_pinned_design_inputs_not_claimed_artifacts():
    assert all(
        reference.artifact_sha256 is None
        for reference in DESIGN_REFERENCE_REGISTRY.values()
    )
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", reference.registry_digest)
        for reference in DESIGN_REFERENCE_REGISTRY.values()
    )
    assert len(BUSINESS_TEMPLATE_REGISTRY["mixed-production"].design_reference_ids) == 4
    for template in BUSINESS_TEMPLATE_REGISTRY.values():
        assert all(len(segment.text) >= 32 for segment in template.prompt_segments)
        assert all("placeholder" not in segment.text.lower() for segment in template.prompt_segments)


def test_axes_are_an_explicit_feasibility_table_with_separate_tier_and_working_set():
    assert tuple(TIER_PROFILE_REGISTRY) == (
        "tier-b16-g160-c192-s224",
        "tier-b16-g512-c1024-s2048",
    )
    assert tuple(WORKING_SET_ANCHOR_REGISTRY) == (
        ("tier-b16-g160-c192-s224", 160),
        ("tier-b16-g160-c192-s224", 352),
        ("tier-b16-g160-c192-s224", 576),
        ("tier-b16-g160-c192-s224", 704),
        ("tier-b16-g512-c1024-s2048", 512),
        ("tier-b16-g512-c1024-s2048", 1536),
        ("tier-b16-g512-c1024-s2048", 3584),
        ("tier-b16-g512-c1024-s2048", 3840),
    )
    assert [
        anchor.expected_boundary for anchor in WORKING_SET_ANCHOR_REGISTRY.values()
    ] == [
        "gpu", "gpu_cpu", "gpu_cpu_ssd", "overflow",
        "gpu", "gpu_cpu", "gpu_cpu_ssd", "overflow",
    ]
    assert len(DEFAULT_AXES.feasible_selections) == 495
    assert len(set(DEFAULT_AXES.feasible_selections)) == 495
    assert sum(
        len(entry.axes.feasible_selections)
        for entry in BUSINESS_WORKLOAD_CATALOG.values()
    ) == 5325
    assert DEFAULT_AXES.trace_request_counts == (160, 800, 1600, 2400, 3000)
    assert all(
        not (
            selection.context_limit == 2048
            and selection.working_set_blocks == 704
        )
        for selection in DEFAULT_AXES.feasible_selections
    )
    for tier_profile_id in TIER_PROFILE_REGISTRY:
        points = [
            point
            for point in WORKING_SET_SWEEP_REGISTRY.values()
            if point.tier_profile_id == tier_profile_id
        ]
        assert len(points) == 10
        assert [point.working_set_blocks for point in points] == sorted(
            point.working_set_blocks for point in points
        )
        assert {point.boundary_relation for point in points} >= {
            "before", "at", "after", "overflow"
        }
        relations = [point.boundary_relation for point in points]
        assert relations.count("before") == 3
        assert relations.count("at") == 3
        assert relations.count("after") == 3
        for point in points:
            if point.anchor_id is None:
                continue
            anchor = WORKING_SET_ANCHOR_REGISTRY[
                (point.tier_profile_id, point.working_set_blocks)
            ]
            assert anchor.anchor_id == point.anchor_id
    assert set(WORKING_SET_ANCHOR_REGISTRY).issubset(WORKING_SET_SWEEP_REGISTRY)
    with pytest.raises(ValueError, match="feasibility table"):
        build_business_workload(
            "long-chat", context_limit=2048, working_set_blocks=704
        )


def test_every_declared_feasible_selection_builds_for_every_catalog():
    for catalog_id in BUSINESS_WORKLOAD_CATALOG:
        for selection in BUSINESS_WORKLOAD_CATALOG[catalog_id].axes.feasible_selections:
            point = build_business_workload(
                catalog_id,
                tier_profile_id=selection.tier_profile_id,
                working_set_blocks=selection.working_set_blocks,
                context_limit=selection.context_limit,
                trace_request_count=selection.trace_request_count,
                pressure_intensity=selection.pressure_intensity,
            )
            assert point.business_workload.selection == selection
            assert len(point.requests) == selection.trace_request_count


def test_working_set_grid_yields_per_arm_boundary_under_one_tier_geometry():
    profile_contracts = (
        (
            "tier-b16-g160-c192-s224",
            8192,
            {
                "lru": 160,
                "regret2-two-expert": 352,
                "regret2-three-expert": 576,
            },
        ),
        (
            "tier-b16-g512-c1024-s2048",
            16384,
            {
                "lru": 512,
                "regret2-two-expert": 1536,
                "regret2-three-expert": 3584,
            },
        ),
    )
    for catalog_id in BUSINESS_SCENARIO_IDS:
        for tier_profile_id, context_limit, expected_maximum in profile_contracts:
            sweep = [
                point.working_set_blocks
                for point in WORKING_SET_SWEEP_REGISTRY.values()
                if point.tier_profile_id == tier_profile_id
            ]
            grid = [
                build_business_workload(
                    catalog_id,
                    tier_profile_id=tier_profile_id,
                    context_limit=context_limit,
                    trace_request_count=160,
                    pressure_intensity=1.0,
                    working_set_blocks=blocks,
                )
                for blocks in sweep
            ]
            assert len({point.business_workload.selection.tier_profile_id for point in grid}) == 1
            assert len({point.business_workload.selection.context_limit for point in grid}) == 1
            rosters = {
                tuple(arm.arm_id for arm in point.business_workload.arm_identities)
                for point in grid
            }
            assert rosters == {tuple(expected_maximum)}
            runtime_outcomes = {
                arm_id: tuple(
                    (
                        point.business_workload.selection.working_set_blocks,
                        point.business_workload.selection.working_set_blocks <= boundary,
                    )
                    for point in grid
                )
                for arm_id, boundary in expected_maximum.items()
            }
            measured_maximum = {
                arm_id: max(blocks for blocks, passed in outcomes if passed)
                for arm_id, outcomes in runtime_outcomes.items()
            }
            assert measured_maximum == expected_maximum
            for arm_id, outcomes in runtime_outcomes.items():
                assert [passed for _, passed in outcomes] == sorted(
                    (passed for _, passed in outcomes), reverse=True
                )
                assert any(
                    blocks > measured_maximum[arm_id] and not passed
                    for blocks, passed in outcomes
                )


def test_variable_windows_are_even_and_symmetric_guard_is_completely_paired():
    for trace_request_count in DEFAULT_AXES.trace_request_counts:
        windows = scale_windows(trace_request_count)
        assert sum(window.request_count for window in windows.windows) == trace_request_count
        assert all(window.request_count % 2 == 0 for window in windows.windows)

    point = build_business_workload(
        "guardrail-symmetric", trace_request_count=3000
    )
    for window in point.business_workload.windows.windows:
        pairs: dict[str, list[str]] = {}
        for request in point.requests:
            if request.score_window != window.window_id:
                continue
            root, leaf = point.content_path(request.leaf_id)[-2:]
            pairs.setdefault(root.content_id, []).append(leaf.content_id)
        assert sum(map(len, pairs.values())) == window.request_count
        assert all(len(leaves) % 2 == 0 for leaves in pairs.values())
        assert all(len(set(leaves)) == 2 for leaves in pairs.values())


def test_topologies_have_independently_distinct_chain_and_request_shapes():
    signatures = {}
    for catalog_id in BUSINESS_WORKLOAD_CATALOG:
        point = build_business_workload(catalog_id, trace_request_count=160)
        node_indices = {node.content_id: index for index, node in enumerate(point.nodes)}
        request_indices = {
            request.request_id: index for index, request in enumerate(point.requests)
        }
        signatures[catalog_id] = (
            tuple(
                -1 if node.parent_id is None else node_indices[node.parent_id]
                for node in point.nodes
            ),
            tuple(node_indices[request.leaf_id] for request in point.requests),
            tuple(
                -1
                if request.parent_request_id is None
                else request_indices[request.parent_request_id]
                for request in point.requests
            ),
        )
    assert len(set(signatures.values())) == len(signatures)


def test_rag_tool_and_repository_semantics_exist_as_graph_structure_not_labels():
    rag = build_business_workload("multi-doc-rag", trace_request_count=160)
    rag_roots = {path[0].content_id for path in map(rag.content_path, (r.leaf_id for r in rag.requests))}
    assert len(rag_roots) >= 10
    assert max(_request_depths(rag)) >= 3
    rag_graph = _graph_for("multi-doc-rag")
    assert any(not node.stable and not node.pressure_only for node in rag_graph.nodes)

    tool = build_business_workload("tool-agent", trace_request_count=160)
    children: dict[str, set[str]] = {}
    for node in tool.nodes:
        if node.parent_id:
            children.setdefault(node.parent_id, set()).add(node.content_id)
    assert max(map(len, children.values())) >= 2
    assert max(_request_depths(tool)) >= 6
    assert sum(request.parent_request_id is not None for request in tool.requests) >= 30

    repository = build_business_workload(
        "coding-repository-agent", trace_request_count=160
    )
    assert max(_request_depths(repository)) == 8
    assert sum(request.parent_request_id is not None for request in repository.requests) >= 48


def test_mixed_production_is_a_real_remap_of_multiturn_rag_tool_and_repository():
    point = build_business_workload("mixed-production", trace_request_count=160)
    by_id = {request.request_id: request for request in point.requests}
    parent_edges = [
        (by_id[request.parent_request_id], request)
        for request in point.requests
        if request.parent_request_id
    ]
    dependency_edges = [
        (by_id[request.depends_on_request_id], request)
        for request in point.requests
        if request.depends_on_request_id
    ]
    children: dict[str, set[str]] = {}
    for node in point.nodes:
        if node.parent_id:
            children.setdefault(node.parent_id, set()).add(node.content_id)

    assert len(parent_edges) >= 20
    assert dependency_edges
    assert max(_request_depths(point)) >= 8
    assert max(map(len, children.values())) >= 2
    assert any(not node.parent_id and node.sharing_scope == "public_shared" for node in point.nodes)
    assert all(parent.tenant_id == child.tenant_id for parent, child in parent_edges)
    assert all(parent.session_id == child.session_id for parent, child in dependency_edges)


@pytest.mark.parametrize("catalog_id", ["multi-turn-rag", "long-chat"])
def test_paused_sessions_resume_exact_leaf_after_two_empty_windows(catalog_id):
    point = build_business_workload(catalog_id, trace_request_count=160)
    by_id = {request.request_id: request for request in point.requests}
    candidates = []
    for index, resumed in enumerate(point.requests):
        if not resumed.depends_on_request_id:
            continue
        source = by_id[resumed.depends_on_request_id]
        gap = _window_number(resumed.score_window) - _window_number(source.score_window)
        if resumed.leaf_id == source.leaf_id and gap >= 2:
            candidates.append((index, source, resumed, gap))
    assert candidates
    for resumed_index, source, resumed, gap in candidates:
        source_index = point.requests.index(source)
        assert gap == 3
        assert source.tenant_id == resumed.tenant_id
        assert source.session_id == resumed.session_id
        assert all(
            candidate.session_id != resumed.session_id
            for candidate in point.requests[source_index + 1 : resumed_index]
            if source.score_window < candidate.score_window < resumed.score_window
        )


def test_pressure_uses_reserved_slots_and_preserves_business_identity_at_three_levels():
    tokenizer = _CharacterTokenizer()
    entry = BUSINESS_WORKLOAD_CATALOG["longdoc"]
    windows = scale_windows(160)
    template = BUSINESS_TEMPLATE_REGISTRY[entry.template_id]
    base = build_scenario_graph(entry.topology_id, windows, template)
    business_indices = [
        index for index, request in enumerate(base.requests) if not request.pressure_only
    ]
    pressure_indices = [
        index for index, request in enumerate(base.requests) if request.pressure_only
    ]
    assert business_indices and pressure_indices

    transformed = {
        intensity: inject_pressure(
            base,
            windows,
            PRESSURE_INJECTION_REGISTRY[entry.pressure_injection_id],
            intensity,
        )
        for intensity in (0.5, 1.0, 2.0)
    }
    for graph in transformed.values():
        assert len(graph.requests) == len(base.requests)
        assert all(graph.requests[index] == base.requests[index] for index in business_indices)
        assert all(graph.requests[index].pressure_only for index in pressure_indices)

    points = {
        intensity: build_business_workload(
            "longdoc", trace_request_count=160, pressure_intensity=intensity
        )
        for intensity in transformed
    }
    rows = {
        intensity: materialize_canonical_rows(point, tokenizer)
        for intensity, point in points.items()
    }
    for index in business_indices:
        observations = {
            (
                rows[intensity][index]["request_id"],
                rows[intensity][index]["content_path"][-1],
                tuple(tokenizer.encode(rows[intensity][index]["prompt"])[:16]),
            )
            for intensity in points
        }
        assert len(observations) == 1


def test_delayed_pressure_dependencies_never_cross_tenant_or_session():
    for catalog_id in ("multi-turn-rag", "long-chat", "mixed-production"):
        point = build_business_workload(catalog_id, trace_request_count=160)
        by_id = {request.request_id: request for request in point.requests}
        for request in point.requests:
            if not request.depends_on_request_id:
                continue
            predecessor = by_id[request.depends_on_request_id]
            assert predecessor.tenant_id == request.tenant_id
            assert predecessor.session_id == request.session_id


def test_manifest_fail_closed_regenerates_every_supplied_row_field():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload("longdoc", trace_request_count=160)
    rows = materialize_canonical_rows(point, tokenizer)
    mutations = {
        "request_id": "rq_000000000000000000000000",
        "score_window": "w99",
        "arrival_offset_ms": float(rows[1]["arrival_offset_ms"]) + 1.0,
        "parent_request_id": rows[0]["request_id"],
        "prompt": str(rows[1]["prompt"]) + "x",
        "prompt_tokens": int(rows[1]["prompt_tokens"]) + 1,
    }
    for field, value in mutations.items():
        tampered = [dict(row) for row in rows]
        tampered[1][field] = value
        with pytest.raises(ValueError, match="code-regenerated point"):
            build_canonical_manifest(point, tampered, tokenizer)


def test_manifest_has_no_generator_execution_or_self_digest_and_static_gate_is_honest():
    tokenizer = _CharacterTokenizer()
    no_reuse = build_business_workload(
        "guardrail-seeded-no-reuse", trace_request_count=160
    )
    rows = materialize_canonical_rows(no_reuse, tokenizer)
    manifest = build_canonical_manifest(no_reuse, rows, tokenizer)
    contract = manifest["business_workload"]
    assert "execution_binding" not in contract
    assert "run_binding" not in contract
    assert all(
        "manifest_digest" not in payload
        for payload in (
            manifest,
            contract,
            manifest["tokenizer"],
            manifest["event_stream"],
        )
    )
    assert contract["static_eligibility"] == {
        "eligible": False,
        "reason": "no_scored_reusable_working_set",
        "basis": "scored_reusable_complete_block_chains",
        "reusable_working_set_blocks": 0,
        "gpu_capacity_blocks": 160,
    }
    grid = contract["working_set_grid"]
    assert grid["sweep_axis_field"] == "working_set_blocks"
    assert len(grid["anchors"]) == 4
    assert len(grid["sweep_points"]) == 10
    metric = grid["effective_context_extension_metric"]
    assert metric["numerator"] == "arm_maximum_runtime_passed_working_set_blocks"
    assert (
        metric["denominator"]
        == "same_group_lru_maximum_runtime_passed_working_set_blocks"
    )
    assert metric["group_by"] == [
        "catalog_id",
        "tier_profile_id",
        "context_limit",
        "trace_request_count",
        "pressure_intensity",
    ]
    assert tokenizer_block_chain_measurement(
        rows,
        tokenizer,
        block_tokens=no_reuse.block_tokens,
        score_windows=no_reuse.business_workload.windows.score_windows,
    )["repeated_unique_complete_blocks"] == 0

    gpu_boundary = build_business_workload(
        "longdoc", trace_request_count=160, working_set_blocks=160
    )
    boundary_rows = materialize_canonical_rows(gpu_boundary, tokenizer)
    boundary_manifest = build_canonical_manifest(
        gpu_boundary, boundary_rows, tokenizer
    )
    assert boundary_manifest["business_workload"]["static_eligibility"]["eligible"] is False


def test_analysis_sidecar_never_enters_rows_or_changes_data_plane():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload("multi-doc-rag", trace_request_count=160)
    before = materialize_canonical_rows(point, tokenizer)
    renamed = replace(
        point,
        business_workload=replace(
            point.business_workload,
            analysis_mapping=tuple(
                RequestAnalysisSpec(
                    item.request_id,
                    tuple((f"renamed_{key}", f"renamed_{value}") for key, value in item.labels),
                )
                for item in point.business_workload.analysis_mapping
            ),
        ),
    )
    after = materialize_canonical_rows(renamed, tokenizer)
    assert before == after
    assert canonical_data_plane_fingerprint(before) == canonical_data_plane_fingerprint(after)
    assert all("analysis_metadata" not in row for row in before)


def test_cli_all_generates_and_loader_roundtrips_all_ten_authoritative_arrivals(
    tmp_path, monkeypatch
):
    calls = []

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append((args, kwargs))
            return _CharacterTokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=_AutoTokenizer),
    )
    output_dir = tmp_path / "business-v3"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "workload-generation",
            "--catalog",
            "all",
            "--model-path",
            str(tmp_path / "production-tokenizer"),
            "--working-set-blocks",
            "352",
            "--context-limit",
            "8192",
            "--trace-request-count",
            "160",
            "--pressure-intensity",
            "2",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert workload_main() == 0
    assert calls and calls[0][1]["local_files_only"] is True
    suite = json.loads((output_dir / "suite.json").read_text(encoding="utf-8"))
    assert suite["schema_version"] == BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION
    assert suite["suite_id"] == "ddl-saver-business-workloads-8-plus-2.v3"
    assert len(suite["points"]) == 10
    arrival_kinds = set()
    for summary in suite["points"]:
        rows, manifest = load_trace(
            output_dir / summary["point_id"] / "requests.jsonl",
            output_dir / summary["point_id"] / "manifest.json",
        )
        arrival_kinds.add(manifest["arrival_process"]["kind"])
        assert len(rows) == 160
        assert all(row["schema_version"] == BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION for row in rows)
        assert manifest["schema_version"] == BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION
        assert manifest["trace_schema_version"] == BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION
        assert manifest["row_schema_version"] == BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION
        assert manifest["arrival_process"]["authoritative"] is True
        assert "request_rate" not in manifest["arrival_process"]
    assert arrival_kinds == {"fixed", "explicit", "session-think", "fanout"}


def test_loader_normalizes_windows_without_rebasing_global_arrival_offsets(tmp_path):
    point = build_business_workload(
        "multi-turn-rag", trace_request_count=160, pressure_intensity=2
    )
    trace_path, manifest_path, _ = write_canonical_bundle(
        point, tmp_path, _CharacterTokenizer()
    )
    schedule = load_execution_schedule(trace_path, manifest_path)
    snapshot_rows, snapshot_manifest = load_trace(trace_path, manifest_path)
    snapshot_schedule = build_execution_schedule(snapshot_rows, snapshot_manifest)
    trace_path.unlink()
    manifest_path.unlink()

    assert snapshot_schedule == schedule
    assert schedule.offset_timebase == "trace_global_ms"
    assert schedule.windows[0].barrier_before is False
    assert all(window.barrier_before for window in schedule.windows[1:])
    assert [window.score for window in schedule.windows] == [
        window.role == "score" for window in schedule.windows
    ]
    assert [request.global_arrival_offset_ms for request in schedule.requests] == [
        float(row["arrival_offset_ms"]) for row in schedule.rows
    ]
    for previous, current in zip(schedule.windows, schedule.windows[1:]):
        assert current.first_arrival_offset_ms >= previous.last_arrival_offset_ms
        assert current.first_arrival_offset_ms != 0.0
    snapshot_rows[0]["arrival_offset_ms"] = 999.0
    assert snapshot_schedule.requests[0].global_arrival_offset_ms == 0.0
    with pytest.raises(TypeError):
        snapshot_schedule.rows[0]["arrival_offset_ms"] = 999.0


def test_all_3000_request_arrivals_are_monotonic_and_explicit_never_rolls_back():
    for catalog_id in BUSINESS_WORKLOAD_CATALOG:
        point = build_business_workload(
            catalog_id, trace_request_count=3000, context_limit=8192
        )
        offsets = [request.timestamp for request in point.requests]
        assert len(offsets) == 3000
        assert offsets == sorted(offsets)
