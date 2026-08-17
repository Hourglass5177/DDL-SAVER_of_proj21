"""Fail-closed materialization for registered business-workload v3 points."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from src.runtime.adaptive_trace import (
    _fit_suffix_to_prompt,
    _fit_text,
    build_scored_windows,
    iter_event_stream,
    summarize_event_stream,
)
from src.runtime.benchmark_arms import (
    benchmark_arm_registry_payload as _benchmark_arm_registry_payload,
)

from .business_ir import (
    BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION,
    BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION,
    BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION,
)
from .model import (
    ContentNode,
    WorkloadPointSpec,
)


class TokenizerLike(Protocol):
    name_or_path: str

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            stream.write("\n")


def _content_seed(
    kind: str,
    namespace: str,
    identity: str,
    *,
    ordinal: int | None = None,
) -> str:
    position = 0 if ordinal is None else ordinal
    return f"{position:08d} {identity} {namespace} DDL SAVER {kind}. "


def _semantic_seed(segments: tuple[Any, ...]) -> str:
    return "\n\n".join(str(segment.text).strip() for segment in segments)


def _lcp(left: list[int], right: list[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def _row_prompt_token_ids(
    row: dict[str, Any], tokenizer: TokenizerLike
) -> list[int]:
    recorded = row.get("prompt_token_ids")
    if isinstance(recorded, list):
        return [int(value) for value in recorded]
    return list(tokenizer.encode(str(row["prompt"]), add_special_tokens=False))


def _registered_output_probe_target(point: WorkloadPointSpec) -> str:
    contract = point.business_workload
    if contract is None:
        raise ValueError("scenario output probe needs a business workload contract")
    candidates = [
        item.request_id
        for item in contract.analysis_mapping
        if dict(item.labels).get("output_probe_target") == "true"
    ]
    if len(candidates) != 1:
        raise ValueError("scenario must register exactly one output probe target")
    return candidates[0]


def _select_output_probe_request_id(
    rows: list[dict[str, Any]],
    *,
    block_tokens: int,
    score_phases: tuple[str, ...],
    semantic_target_request_id: str,
) -> str:
    score = set(score_phases)
    target = next(
        (
            row
            for row in rows
            if str(row["request_id"]) == semantic_target_request_id
        ),
        None,
    )
    if target is None:
        raise ValueError("scenario output probe target is not materialized")
    if target["score_window"] not in score:
        raise ValueError("scenario output probe target must be in a score window")
    if int(target["eligible_reuse_tokens"]) < block_tokens:
        raise ValueError("scenario output probe target has no complete reusable block")
    return semantic_target_request_id


class _PrefixTrieIndex:
    """Exact earliest-source LCP index with linear token traversal."""

    def __init__(self) -> None:
        self._children: list[dict[int, int]] = [{}]
        self._earliest_request: list[int | None] = [None]

    def query_and_insert(
        self, token_ids: list[int], request_index: int
    ) -> tuple[int | None, int]:
        node_index = 0
        best_source: int | None = None
        lcp_tokens = 0
        for token_id in token_ids:
            child_index = self._children[node_index].get(token_id)
            if child_index is None:
                break
            node_index = child_index
            lcp_tokens += 1
            best_source = self._earliest_request[node_index]

        node_index = 0
        for token_id in token_ids:
            child_index = self._children[node_index].get(token_id)
            if child_index is None:
                child_index = len(self._children)
                self._children[node_index][token_id] = child_index
                self._children.append({})
                self._earliest_request.append(None)
            node_index = child_index
            if self._earliest_request[node_index] is None:
                self._earliest_request[node_index] = request_index
        return best_source, lcp_tokens


class _CompletePrefixIndex:
    """Intern complete token prefixes through direct tuple equality."""

    def __init__(self) -> None:
        self._roots: dict[tuple[str, str], int] = {}
        self._children: list[dict[tuple[int, ...], int]] = []

    def path(
        self,
        *,
        namespace: str,
        model_route: str,
        token_ids: list[int],
        block_tokens: int,
    ) -> tuple[int, ...]:
        root = (namespace, model_route)
        node = self._roots.get(root)
        if node is None:
            node = len(self._children)
            self._roots[root] = node
            self._children.append({})
        result: list[int] = []
        complete_count = len(token_ids) // block_tokens
        for offset in range(0, complete_count * block_tokens, block_tokens):
            block = tuple(token_ids[offset : offset + block_tokens])
            child = self._children[node].get(block)
            if child is None:
                child = len(self._children)
                self._children[node][block] = child
                self._children.append({})
            node = child
            result.append(node)
        return tuple(result)


def tokenizer_prefix_measurement(
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    *,
    block_tokens: int,
    score_windows: tuple[str, ...],
) -> dict[str, Any]:
    """Measure complete APC prefixes using the loaded token blocks directly."""
    if block_tokens <= 0 or not score_windows:
        raise ValueError("token prefix measurement needs geometry and scores")
    score_set = set(score_windows)
    observations_in_score: Counter[int] = Counter()
    cumulative_observations: Counter[int] = Counter()
    cumulative_reusable_by_window: dict[str, int] = {}
    unique_by_window: dict[str, set[int]] = {}
    cold_by_window: dict[str, set[int]] = {}
    seen_before: set[int] = set()
    prefixes = _CompletePrefixIndex()
    prior_window: str | None = None
    for row in rows:
        window = str(row["score_window"])
        if prior_window is not None and window != prior_window:
            cumulative_reusable_by_window[prior_window] = sum(
                count >= 2 for count in cumulative_observations.values()
            )
        token_ids = _row_prompt_token_ids(row, tokenizer)
        path = prefixes.path(
            namespace=str(row["namespace"]),
            model_route=str(row["model_route"]),
            token_ids=token_ids,
            block_tokens=block_tokens,
        )
        prefix_nodes = set(path)
        unique_by_window.setdefault(window, set()).update(prefix_nodes)
        cold_by_window.setdefault(window, set()).update(prefix_nodes - seen_before)
        seen_before.update(prefix_nodes)
        cumulative_observations.update(path)
        if window in score_set:
            observations_in_score.update(path)
        prior_window = window
    if prior_window is not None:
        cumulative_reusable_by_window[prior_window] = sum(
            count >= 2 for count in cumulative_observations.values()
        )
    repeated = {
        identity
        for identity, count in observations_in_score.items()
        if count >= 2
    }
    return {
        "basis": "tokenizer_complete_token_prefixes",
        "event_logical_content_id_used": False,
        "score_reuse_threshold": 2,
        "repeated_unique_complete_blocks": len(repeated),
        "progressive_reusable_blocks_by_window": {
            window: cumulative_reusable_by_window.get(window, 0)
            for window in unique_by_window
        },
        "instantaneous_unique_blocks_by_window": {
            window: len(unique_by_window.get(window, set()))
            for window in unique_by_window
        },
        "cold_first_observation_blocks_by_window": {
            window: len(cold_by_window.get(window, set()))
            for window in cold_by_window
        },
    }
def _tokenized_footprint(
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    block_tokens: int,
) -> dict[str, Any]:
    """Count complete APC prefixes through direct token-block equality."""
    seen_paths: set[int] = set()
    prefixes = _CompletePrefixIndex()
    complete_blocks_by_request: dict[str, int] = {}
    cumulative_by_phase: dict[str, int] = {}
    for row in rows:
        token_ids = _row_prompt_token_ids(row, tokenizer)
        block_count = len(token_ids) // block_tokens
        complete_blocks_by_request[str(row["request_id"])] = block_count
        seen_paths.update(
            prefixes.path(
                namespace=str(row["namespace"]),
                model_route=str(row["model_route"]),
                token_ids=token_ids,
                block_tokens=block_tokens,
            )
        )
        cumulative_by_phase[str(row["phase"])] = len(seen_paths)
    return {
        "basis": "complete_token_blocks",
        "complete_blocks_by_request": complete_blocks_by_request,
        "cumulative_unique_blocks_by_phase": cumulative_by_phase,
    }


def materialize_canonical_rows(
    point: WorkloadPointSpec,
    tokenizer: TokenizerLike,
) -> list[dict[str, Any]]:
    """Materialize native-ready v3 text from the registered content graph."""
    point.validate()
    if point.business_workload is None or point.arrival_process is None:
        raise ValueError("only registered business-workload v3 points are supported")
    node_text: dict[str, tuple[str, int]] = {}
    nodes = point.node_map()

    def materialize_node(node: ContentNode) -> tuple[str, int]:
        cached = node_text.get(node.content_id)
        if cached is not None:
            return cached
        path = point.content_path(node.content_id)
        target = sum(item.block_count for item in path) * point.block_tokens
        root_id = path[0].content_id
        root_ordinal = next(
            index for index, item in enumerate(nodes.values(), start=1)
            if item.content_id == root_id
        )
        node_ordinal = next(
            index for index, item in enumerate(nodes.values(), start=1)
            if item.content_id == node.content_id
        )
        seed = _content_seed(
            "root", node.namespace, root_id, ordinal=root_ordinal
        )
        if node.parent_id is not None:
            seed = _content_seed(
                "extension", node.namespace, node.content_id, ordinal=node_ordinal
            )
        semantic_text = _semantic_seed(node.prompt_segments)
        if semantic_text:
            seed += semantic_text + " "
        seed += "Preserve this deterministic prefix for cache workload evaluation. "
        if node.parent_id is None:
            result = _fit_text(tokenizer, seed, target)
        else:
            parent_text, _ = materialize_node(nodes[node.parent_id])
            tail, count = _fit_suffix_to_prompt(tokenizer, parent_text, seed, target)
            result = (parent_text + tail, count)
        if result[1] != target:
            raise ValueError("canonical content node did not reach its target length")
        node_text[node.content_id] = result
        return result

    rows: list[dict[str, Any]] = []
    reuse_indices: dict[tuple[str, str, str], _PrefixTrieIndex] = {}
    first_block_owner: dict[tuple[int, ...], str] = {}
    prompt_token_ids_by_request: dict[str, list[int]] = {}
    seen_validation_groups: set[str] = set()
    for request_index, request in enumerate(point.requests):
        node = nodes[request.leaf_id]
        parent_token_ids: list[int] | None = None
        if request.parent_request_id is not None:
            try:
                parent_token_ids = prompt_token_ids_by_request[request.parent_request_id]
            except KeyError as exc:
                raise ValueError("request parent prompt was not materialized") from exc
            prefix, prefix_tokens = materialize_node(node)
        else:
            prefix, prefix_tokens = materialize_node(node)
        suffix_tokens = (
            request.suffix_tokens
            if request.suffix_tokens is not None
            else request.suffix_blocks * point.block_tokens
        )
        prompt_target = prefix_tokens + suffix_tokens
        if suffix_tokens == 0:
            suffix = ""
            prompt_tokens = prefix_tokens
        elif suffix_tokens == 1:
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            suffix = ""
            prompt_tokens = prefix_tokens
            for boundary in ("\n", " |"):
                prompt_ids = tokenizer.encode(
                    prefix + boundary, add_special_tokens=False
                )
                if (
                    len(prompt_ids) == prompt_target
                    and prompt_ids[:prefix_tokens] == prefix_ids
                ):
                    suffix = boundary
                    prompt_tokens = len(prompt_ids)
                    break
        else:
            suffix_seed = _semantic_seed(request.prompt_segments) or (
                f"Request {request.request_id} asks for the next deterministic action. "
            )
            suffix, prompt_tokens = _fit_suffix_to_prompt(
                tokenizer,
                prefix,
                suffix_seed,
                prompt_target,
            )
        if prompt_tokens != prompt_target:
            raise ValueError("canonical request did not reach its target length")
        prompt = prefix + suffix
        prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        if len(prompt_ids) != prompt_target:
            raise ValueError("materialized prompt token IDs disagree with its target length")
        parent_lcp = (
            _lcp(parent_token_ids, prompt_ids)
            if parent_token_ids is not None
            else None
        )
        content_path = tuple(
            node.content_id for node in point.content_path(request.leaf_id)
        )
        root_id = content_path[0]
        first_block = tuple(prompt_ids[: point.block_tokens])
        prior_root = first_block_owner.setdefault(first_block, root_id)
        if prior_root != root_id:
            raise ValueError(
                "independent content roots share a complete prefix block: "
                f"{prior_root}, {root_id}"
            )
        reuse_index = reuse_indices.setdefault(
            (request.namespace, request.model_route, root_id),
            _PrefixTrieIndex(),
        )
        best_source_index, best_lcp = reuse_index.query_and_insert(
            prompt_ids, request_index
        )
        validation_group = (
            f"{request.namespace}:{request.model_route}:{content_path[0]}"
        )
        first_observation = validation_group not in seen_validation_groups
        seen_validation_groups.add(validation_group)
        row = {
            "schema_version": BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION,
            "request_id": request.request_id,
            "arrival_offset_ms": request.timestamp,
            "prompt": prompt,
            "prompt_token_ids": list(prompt_ids),
            "prompt_tokens": len(prompt_ids),
            "prefix_tokens": prefix_tokens,
            "suffix_tokens": suffix_tokens,
            "output_tokens": request.output_tokens,
            "block_tokens": point.block_tokens,
            "namespace": request.namespace,
            "resource_pool": point.resource_pool.pool_id,
            "phase": request.phase,
            "scenario": request.scenario,
            "tenant_id": request.tenant_id,
            "session_id": request.session_id or request.tenant_id,
            "shared_identity_id": request.shared_identity_id or "",
            "model_route": request.model_route,
            "prefix_group": request.leaf_id,
            "parent_request_id": request.parent_request_id or "",
            "depends_on_request_id": (
                request.depends_on_request_id
                or request.parent_request_id
                or ""
            ),
            "content_path": list(content_path),
            "expected_reuse_class": (
                "shared_prefix" if best_source_index is not None else "cold"
            ),
            "eligible_reuse_tokens": (
                best_lcp // point.block_tokens * point.block_tokens
            ),
            "token_lcp_tokens": best_lcp,
            "parent_token_lcp_tokens": parent_lcp,
            "parent_eligible_reuse_tokens": (
                parent_lcp // point.block_tokens * point.block_tokens
                if parent_lcp is not None
                else 0
            ),
            "reuse_distance_requests": (
                request_index - best_source_index
                if best_source_index is not None
                else None
            ),
            "reuse_source_request_id": (
                rows[best_source_index]["request_id"]
                if best_source_index is not None
                else ""
            ),
            "validation_group": validation_group,
            "validation_role": (
                "first_observation" if first_observation else "repeat_observation"
            ),
            "epoch": request.epoch,
            "score_window": request.score_window or request.phase,
            "event_time_us": round(request.timestamp * 1000.0),
        }
        rows.append(row)
        prompt_token_ids_by_request[request.request_id] = prompt_ids
    return rows


def _build_business_workload_contract(
    point: WorkloadPointSpec,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
) -> dict[str, Any]:
    from .business_catalog import (
        BUSINESS_TEMPLATE_REGISTRY,
        BUSINESS_WORKLOAD_CATALOG,
        DESIGN_REFERENCE_REGISTRY,
        PRESSURE_INJECTION_REGISTRY,
        TIER_PROFILE_REGISTRY,
        WORKING_SET_ANCHOR_REGISTRY,
        WORKING_SET_SWEEP_REGISTRY,
    )
    from .business_compiler import validate_business_workload_point

    validate_business_workload_point(point)
    contract = point.business_workload
    if contract is None:
        raise ValueError("business workload contract is missing")
    entry = BUSINESS_WORKLOAD_CATALOG[contract.catalog_id]
    template = BUSINESS_TEMPLATE_REGISTRY[entry.template_id]
    pressure = PRESSURE_INJECTION_REGISTRY[entry.pressure_injection_id]
    profile = TIER_PROFILE_REGISTRY[contract.selection.tier_profile_id]
    block_measurement = tokenizer_prefix_measurement(
        rows,
        tokenizer,
        block_tokens=point.block_tokens,
        score_windows=contract.windows.score_windows,
    )
    max_prompt_tokens = max(int(row["prompt_tokens"]) for row in rows)
    max_request_tokens = max(
        int(row["prompt_tokens"]) + int(row["output_tokens"])
        for row in rows
    )
    if max_prompt_tokens >= contract.selection.context_limit:
        raise ValueError("business workload reaches the selected context limit")
    windows = [
        {
            "window_id": window.window_id,
            "role": window.role,
            "score": window.role == "score",
            "barrier_before": index > 0,
            "request_count": window.request_count,
            "request_ids": list(window.request_ids),
        }
        for index, window in enumerate(contract.windows.windows)
    ]
    reusable_blocks = int(block_measurement["repeated_unique_complete_blocks"])
    if reusable_blocks == 0:
        static_eligibility = {
            "eligible": False,
            "reason": "no_scored_reusable_working_set",
            "basis": "scored_reusable_complete_token_prefixes",
            "reusable_working_set_blocks": 0,
            "gpu_capacity_blocks": profile.tier_blocks[0],
        }
    else:
        static_eligibility = {
            "eligible": reusable_blocks > profile.tier_blocks[0],
            "reason": (
                "reusable_working_set_exceeds_gpu_capacity"
                if reusable_blocks > profile.tier_blocks[0]
                else "reusable_working_set_fits_gpu_capacity"
            ),
            "basis": "scored_reusable_complete_token_prefixes",
            "reusable_working_set_blocks": reusable_blocks,
            "gpu_capacity_blocks": profile.tier_blocks[0],
        }
    return {
        "schema_version": contract.schema_version,
        "catalog_id": contract.catalog_id,
        "template_id": contract.template_id,
        "topology_id": contract.topology_id,
        "reportable": contract.reportable,
        "pressure_injection": {
            "injection_id": pressure.injection_id,
            "mechanism": pressure.mechanism,
            "intensity": contract.selection.pressure_intensity,
            "registered_intensity_levels": list(pressure.intensity_levels),
        },
        "design_references": [
            {
                "reference_id": reference.reference_id,
                "revision": reference.revision,
                "url": reference.url,
                "semantic_use": reference.semantic_use,
            }
            for reference in (
                DESIGN_REFERENCE_REGISTRY[reference_id]
                for reference_id in contract.design_reference_ids
            )
        ],
        "prompt_segments": [asdict(segment) for segment in template.prompt_segments],
        "axis_selection": asdict(contract.selection),
        "registered_axes": asdict(entry.axes),
        "tier_profile": asdict(profile),
        "working_set_grid": {
            "fixed_dimensions": [
                "catalog_id",
                "tier_profile_id",
                "context_limit",
                "trace_request_count",
                "pressure_intensity",
            ],
            "anchors": [
                asdict(anchor)
                for anchor in WORKING_SET_ANCHOR_REGISTRY.values()
                if anchor.tier_profile_id == contract.selection.tier_profile_id
            ],
            "sweep_axis_field": "working_set_blocks",
            "sweep_points": [
                asdict(sweep_point)
                for sweep_point in WORKING_SET_SWEEP_REGISTRY.values()
                if sweep_point.tier_profile_id
                == contract.selection.tier_profile_id
            ],
            "arm_boundary_metric": "maximum_equivalent_reusable_working_set_blocks",
            "effective_context_extension_metric": {
                "name": "cross_request_effective_context_extension_multiplier",
                "numerator": (
                    "arm_maximum_of_window_reusable_blocks_times_"
                    "continuous_physical_prefix_reuse_rate"
                ),
                "denominator": (
                    "same_group_vllm_apc_maximum_of_window_reusable_blocks_"
                    "times_continuous_physical_prefix_reuse_rate"
                ),
                "group_by": [
                    "catalog_id",
                    "tier_profile_id",
                    "context_limit",
                    "trace_request_count",
                    "pressure_intensity",
                ],
                "source": "physical_runtime_store_load_telemetry",
            },
            "same_point_required_across_arms": True,
            "cross_scenario_averaging_allowed": False,
            "cross_tier_profile_ratio_allowed": False,
        },
        "windows": windows,
        "catalog_revision": entry.catalog_revision,
        "working_set": block_measurement,
        "static_eligibility": static_eligibility,
        "analysis_contract": {
            "mapping_location": "manifest_only",
            "policy_visible": False,
            "trace_contains_analysis_labels": False,
        },
        "analysis_mapping": {
            item.request_id: item.label_map()
            for item in contract.analysis_mapping
        },
        "identity_contract": {
            "request_and_content_ids_opaque": True,
            "tenant_private_and_shared_planes_explicit": True,
        },
        "benchmark_arms": _benchmark_arm_registry_payload(),
        "actual_geometry": {
            "request_count": len(rows),
            "max_prompt_tokens": max_prompt_tokens,
            "max_request_tokens": max_request_tokens,
        },
    }


def _validate_rows_against_registered_point(
    point: WorkloadPointSpec,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
) -> WorkloadPointSpec:
    from .business_compiler import build_business_workload

    contract = point.business_workload
    if contract is None:
        raise ValueError("only registered business-workload v3 points are supported")
    selection = contract.selection
    regenerated = build_business_workload(
        contract.catalog_id,
        tier_profile_id=selection.tier_profile_id,
        working_set_blocks=selection.working_set_blocks,
        context_limit=selection.context_limit,
        trace_request_count=selection.trace_request_count,
        pressure_intensity=selection.pressure_intensity,
    )
    if point != regenerated:
        raise ValueError("supplied point differs from the code-regenerated point")
    expected_rows = materialize_canonical_rows(regenerated, tokenizer)
    if len(rows) != len(expected_rows):
        raise ValueError("supplied rows differ from the code-regenerated point count")
    for index, (actual, expected) in enumerate(zip(rows, expected_rows, strict=True)):
        if actual == expected:
            continue
        differing_fields = sorted(
            key
            for key in set(actual) | set(expected)
            if actual.get(key) != expected.get(key)
        )
        raise ValueError(
            "supplied rows differ from the code-regenerated point at "
            f"index {index}: {', '.join(differing_fields)}"
        )
    return regenerated


def build_canonical_manifest(
    point: WorkloadPointSpec,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
) -> dict[str, Any]:
    point = _validate_rows_against_registered_point(point, rows, tokenizer)
    phases: list[str] = []
    for row in rows:
        phase = str(row["phase"])
        if not phases or phases[-1] != phase:
            if phase in phases:
                raise ValueError("workload phases must be contiguous for barriers")
            phases.append(phase)
    resource_pool: dict[str, Any] = {
        "pool_id": point.resource_pool.pool_id,
        "shared_namespaces": list(point.resource_pool.shared_namespaces),
    }
    tokenized_footprint = _tokenized_footprint(rows, tokenizer, point.block_tokens)
    event_summary = summarize_event_stream(
        iter_event_stream(
            rows,
            tokenizer=tokenizer,
            block_tokens=point.block_tokens,
        ),
        scored_phases=(point.scored_window_phases or point.score_phases),
    )
    if point.tier_capacity is not None:
        tier = point.tier_capacity
        resource_pool.update(
            {
                "nominal_total_tier_blocks": point.resource_pool.capacity_bytes,
                "enforced_by_runner": True,
                "binding": "native_tier_geometry_required",
            }
        )
        working_set_by_phase = dict(
            tokenized_footprint["cumulative_unique_blocks_by_phase"]
        )
        gpu_limit = tier.gpu_blocks
        cpu_limit = gpu_limit + tier.cpu_blocks
        total_limit = cpu_limit + tier.ssd_blocks

        def pressure_zone(blocks: int) -> str:
            if blocks <= gpu_limit:
                return "gpu"
            if blocks <= cpu_limit:
                return "cpu"
            if blocks <= total_limit:
                return "ssd"
            return "overflow"

        observed_zone_by_phase = {
            phase: pressure_zone(blocks)
            for phase, blocks in working_set_by_phase.items()
        }
        expected_zone_by_phase = dict(tier.expected_zone_by_phase)
        if observed_zone_by_phase != expected_zone_by_phase:
            raise ValueError("tier workload does not reach its declared pressure zones")
        resource_pool["tier_pressure_contract"] = {
            "basis": "cumulative_unique_complete_token_blocks",
            "capacity_blocks": {
                "gpu": tier.gpu_blocks,
                "cpu": tier.cpu_blocks,
                "ssd": tier.ssd_blocks,
            },
            "cumulative_limits": {
                "gpu": gpu_limit,
                "gpu_cpu": cpu_limit,
                "gpu_cpu_ssd": total_limit,
            },
            "working_set_blocks_by_phase": working_set_by_phase,
            "expected_zone_by_phase": expected_zone_by_phase,
            "physical_qualification": {
                "ssd_spill_requires_completed_store": True,
                "recall_requires_completed_external_load": True,
            },
        }
    else:
        resource_pool.update(
            {
                "design_capacity_blocks": point.resource_pool.capacity_bytes,
                "enforced_by_runner": False,
                "binding": "descriptive_only",
            }
        )
    if point.arrival_process is None:
        raise ValueError("registered v3 point has no arrival process")
    arrival_process = point.arrival_process.manifest(len(rows))
    arrival_process.update(
        {
            "phase_barriers": True,
            "phase_order": phases,
            "offset_timebase": "trace_global_ms",
            "window_rebase_allowed": False,
        }
    )
    output_probe_request_id = (
        _select_output_probe_request_id(
            rows,
            block_tokens=point.block_tokens,
            score_phases=point.score_phases,
            semantic_target_request_id=_registered_output_probe_target(point),
        )
        if point.output_probe
        else None
    )
    output_probe_target = next(
        (
            row
            for row in rows
            if row["request_id"] == output_probe_request_id
        ),
        None,
    )
    output_probe_target_cached_tokens = (
        int(output_probe_target["eligible_reuse_tokens"])
        if output_probe_target is not None
        else None
    )
    output_probe_target_cached_blocks = (
        output_probe_target_cached_tokens // point.block_tokens
        if output_probe_target_cached_tokens is not None
        else None
    )
    manifest = {
        "schema_version": BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION,
        "trace_schema_version": BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION,
        "row_schema_version": BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION,
        "suite_schema_version": BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION,
        "point_id": point.point_id,
        "workload_scenario": point.point_id,
        "role": point.role,
        "description": point.description,
        "trace_kind": point.trace_kind,
        "session_count": point.session_count,
        "epoch_count": point.epoch_count,
        "request_count": len(rows),
        "request_order": [row["request_id"] for row in rows],
        "block_tokens": point.block_tokens,
        "arrival_process": arrival_process,
        "sampling": {
            "temperature": 0.0,
            "ignore_eos": True,
            "output_tokens_source": "per-request output_tokens",
        },
        "tokenizer": {
            "name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
            "class": type(tokenizer).__name__,
            "vocab_size": getattr(tokenizer, "vocab_size", None),
        },
        "tokenized_footprint": tokenized_footprint,
        "event_stream": {
            "path": "events.jsonl",
            **event_summary,
        },
        "scored_windows": build_scored_windows(
            rows,
            scored_phases=(point.scored_window_phases or point.score_phases),
            window_field="score_window",
        ),
        "score_phases": list(point.score_phases),
        "output_probe": {
            "required": point.output_probe,
            "comparison_mode": (
                "measured_target_vs_inherited_gpu_reference"
                if point.output_probe_expected_source == "active_cpu_stream"
                else "measured_target_vs_same_boundary_gpu_reference"
            ),
            "score_phases": list(point.score_phases),
            "target_request_id": output_probe_request_id,
            "target_cached_tokens": output_probe_target_cached_tokens,
            "target_cached_blocks": output_probe_target_cached_blocks,
            "expected_source": point.output_probe_expected_source,
        },
        "resource_pool": resource_pool,
        "claim_boundary": {
            "analysis_only": False,
            "synthetic_chunk_identity": False,
            "native_performance": False,
            "policy_visible_metadata": False,
        },
    }
    business_contract = _build_business_workload_contract(
        point,
        rows,
        tokenizer,
    )
    manifest["business_workload"] = business_contract
    return json.loads(json.dumps(manifest, ensure_ascii=False))


def write_canonical_bundle(
    point: WorkloadPointSpec,
    output_dir: Path,
    tokenizer: TokenizerLike,
) -> tuple[Path, Path, dict[str, Any]]:
    rows = materialize_canonical_rows(point, tokenizer)
    manifest = build_canonical_manifest(point, rows, tokenizer)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "requests.jsonl"
    manifest_path = output_dir / "manifest.json"
    write_jsonl(trace_path, rows)
    write_jsonl(
        output_dir / "events.jsonl",
        iter_event_stream(
            rows,
            tokenizer=tokenizer,
            block_tokens=point.block_tokens,
        ),
    )
    write_json(manifest_path, manifest)
    return trace_path, manifest_path, manifest


__all__ = [
    "build_canonical_manifest",
    "materialize_canonical_rows",
    "tokenizer_prefix_measurement",
    "write_canonical_bundle",
    "write_json",
]
