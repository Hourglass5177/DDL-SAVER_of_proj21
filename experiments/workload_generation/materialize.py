"""Materializers for the shared policy-workload scenario IR."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

from src.runtime.adaptive_trace import (
    _fit_suffix_to_prompt,
    _fit_text,
    build_event_stream,
    build_scored_windows,
    summarize_event_stream,
)

from .model import (
    WORKLOAD_CANONICAL_SCHEMA_VERSION,
    WORKLOAD_SUITE_SCHEMA_VERSION,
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _identity_seed(
    kind: str,
    namespace: str,
    identity: str,
    *,
    ordinal: int | None = None,
) -> str:
    # Repeat a root-specific high-entropy discriminator throughout fitted
    # content.  A short readable ordinal alone keeps the prefix LCP distinct
    # but allows later complete blocks of the repeated seed to collide across
    # roots, which is not a valid independent working set for the native cache.
    digest = hashlib.sha256(
        f"{kind}\0{namespace}\0{identity}".encode("utf-8")
    ).hexdigest()
    prefix = f"{ordinal:04d}" if ordinal is not None else identity
    return f"{digest} {prefix} {digest} "


def _lcp(left: list[int], right: list[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def _tokenized_footprint(
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    block_tokens: int,
) -> dict[str, Any]:
    """Count complete APC paths without persisting content identities."""
    seen_paths: set[tuple[str, str, tuple[tuple[int, ...], ...]]] = set()
    complete_blocks_by_request: dict[str, int] = {}
    cumulative_by_phase: dict[str, int] = {}
    for row in rows:
        token_ids = tokenizer.encode(str(row["prompt"]), add_special_tokens=False)
        block_count = len(token_ids) // block_tokens
        complete_blocks_by_request[str(row["request_id"])] = block_count
        blocks = tuple(
            tuple(token_ids[offset : offset + block_tokens])
            for offset in range(0, block_count * block_tokens, block_tokens)
        )
        for end in range(1, len(blocks) + 1):
            seen_paths.add(
                (
                    str(row["namespace"]),
                    str(row["model_route"]),
                    blocks[:end],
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
    *,
    request_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Materialize native-ready text from the same content graph.

    Prompts are materialized with the model tokenizer at the requested rate.
    """
    point.validate()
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
        seed = _identity_seed(
            "root", node.namespace, root_id, ordinal=root_ordinal
        )
        if node.parent_id is not None:
            seed = _identity_seed(
                "extension", node.namespace, node.content_id, ordinal=node_ordinal
            )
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

    if request_rate is not None and request_rate <= 0:
        raise ValueError("canonical request rate must be positive")

    rows: list[dict[str, Any]] = []
    token_ids_by_request: list[list[int]] = []
    content_paths_by_request: list[tuple[str, ...]] = []
    prompts_by_request: dict[str, str] = {}
    seen_validation_groups: set[str] = set()
    for request_index, request in enumerate(point.requests):
        node = nodes[request.leaf_id]
        parent_token_ids: list[int] | None = None
        if request.parent_request_id is not None:
            try:
                parent_prompt = prompts_by_request[request.parent_request_id]
            except KeyError as exc:
                raise ValueError("request parent prompt was not materialized") from exc
            parent_token_ids = tokenizer.encode(
                parent_prompt, add_special_tokens=False
            )
            prefix_target = (
                sum(item.block_count for item in point.content_path(request.leaf_id))
                * point.block_tokens
            )
            extension_seed = _identity_seed(
                "frozen-assistant-turn",
                request.namespace,
                request.leaf_id,
                ordinal=next(
                    index
                    for index, item in enumerate(nodes.values(), start=1)
                    if item.content_id == request.leaf_id
                ),
            )
            extension, prefix_tokens = _fit_suffix_to_prompt(
                tokenizer,
                parent_prompt,
                extension_seed,
                prefix_target,
            )
            prefix = parent_prompt + extension
            node_text[node.content_id] = (prefix, prefix_tokens)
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
        elif request.request_id == point.output_probe_request_id:
            anchor = (
                " A"
                if len(tokenizer.encode(" A", add_special_tokens=False)) == 1
                else "A"
            )
            suffix = anchor * suffix_tokens
            prompt_tokens = len(
                tokenizer.encode(prefix + suffix, add_special_tokens=False)
            )
        else:
            suffix_seed = _identity_seed(
                "request-suffix",
                request.namespace,
                request.request_id,
                ordinal=request_index + 1,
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
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        parent_lcp = (
            _lcp(parent_token_ids, prompt_ids)
            if parent_token_ids is not None
            else None
        )
        best_source_index: int | None = None
        best_lcp = 0
        content_path = tuple(
            node.content_id for node in point.content_path(request.leaf_id)
        )
        for prior_index, prior_ids in enumerate(token_ids_by_request):
            if (
                rows[prior_index]["namespace"] != request.namespace
                or rows[prior_index]["model_route"] != request.model_route
            ):
                continue
            prior_path = content_paths_by_request[prior_index]
            if (
                not prior_path
                or not content_path
                or prior_path[0] != content_path[0]
            ):
                continue
            lcp = _lcp(prior_ids, prompt_ids)
            if lcp > best_lcp:
                best_source_index = prior_index
                best_lcp = lcp
        validation_group = (
            f"{request.namespace}:{request.model_route}:{content_path[0]}"
        )
        first_observation = validation_group not in seen_validation_groups
        seen_validation_groups.add(validation_group)
        rows.append(
            {
                "schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
                "request_id": request.request_id,
                "arrival_offset_ms": (
                    request.timestamp * 1000.0 / request_rate
                    if request_rate is not None
                    else request.timestamp
                ),
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
                "prefix_tokens": prefix_tokens,
                "suffix_tokens": suffix_tokens,
                "output_tokens": request.output_tokens,
                "block_tokens": point.block_tokens,
                "namespace": request.namespace,
                "resource_pool": point.resource_pool.pool_id,
                "phase": request.phase,
                "scenario": request.scenario,
                "tenant_id": request.tenant_id,
                "session_id": request.tenant_id,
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
                "event_time_us": int(round(
                    (request.timestamp * 1_000_000.0 / request_rate)
                    if request_rate is not None
                    else request.timestamp * 1000.0
                )),
                "analysis_metadata": {
                    "phase": request.phase,
                    "scenario": request.scenario,
                    "tenant_id": request.tenant_id,
                    "model_route": request.model_route,
                },
            }
        )
        token_ids_by_request.append(prompt_ids)
        content_paths_by_request.append(content_path)
        prompts_by_request[request.request_id] = prompt

    for left_index, left_ids in enumerate(token_ids_by_request):
        left_root = content_paths_by_request[left_index][0]
        for right_index in range(left_index):
            right_root = content_paths_by_request[right_index][0]
            if left_root == right_root:
                continue
            if _lcp(left_ids, token_ids_by_request[right_index]) >= point.block_tokens:
                raise ValueError(
                    "independent content roots share a complete prefix block: "
                    f"{left_root}, {right_root}"
                )
            left_prefix_tokens = int(rows[left_index]["prefix_tokens"])
            right_prefix_tokens = int(rows[right_index]["prefix_tokens"])
            left_blocks = {
                tuple(left_ids[start : start + point.block_tokens])
                for start in range(0, left_prefix_tokens, point.block_tokens)
            }
            right_ids = token_ids_by_request[right_index]
            right_blocks = {
                tuple(right_ids[start : start + point.block_tokens])
                for start in range(0, right_prefix_tokens, point.block_tokens)
            }
            if left_blocks & right_blocks:
                raise ValueError(
                    "independent content roots share complete block content: "
                    f"{left_root}, {right_root}"
                )
    return rows


def build_canonical_manifest(
    point: WorkloadPointSpec,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    *,
    request_rate: float,
) -> dict[str, Any]:
    if request_rate <= 0:
        raise ValueError("canonical request rate must be positive")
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
    event_rows = build_event_stream(
        rows,
        tokenizer=tokenizer,
        block_tokens=point.block_tokens,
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
    manifest = {
        "schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
        "trace_schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
        "suite_schema_version": WORKLOAD_SUITE_SCHEMA_VERSION,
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
        "arrival_process": {
            "kind": "fixed_rate",
            "request_rate": request_rate,
            "phase_barriers": True,
            "phase_order": phases,
        },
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
            **summarize_event_stream(
                event_rows,
                scored_phases=(point.scored_window_phases or point.score_phases),
            ),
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
            "target_request_id": point.output_probe_request_id,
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
    if point.capacity_experiment is not None:
        score_phases = set(point.score_phases)
        node_by_id = {node.content_id: node for node in point.nodes}
        seen_roots: set[tuple[str, str]] = set()
        score_request_ids: list[str] = []
        score_request_ids_by_phase = {
            phase: [] for phase in point.score_phases
        }
        for request in point.requests:
            if request.phase not in score_phases:
                continue
            root_id = point.content_path(request.leaf_id)[0].content_id
            score_key = (request.phase, root_id)
            if score_key in seen_roots:
                continue
            seen_roots.add(score_key)
            score_request_ids.append(request.request_id)
            score_request_ids_by_phase[request.phase].append(request.request_id)
        scored_roots = {
            root_id for phase, root_id in seen_roots if phase == point.score_phases[0]
        }
        pressure_roots = {
            point.content_path(request.leaf_id)[0].content_id
            for request in point.requests
            if request.phase == "shift"
        }
        manifest["capacity_experiment"] = {
            "schema_version": "saver.capacity-single-variable.v1",
            "variable": "scored_working_set_blocks",
            "value": point.capacity_experiment.value,
            "scored_working_set_blocks": sum(
                node_by_id[root_id].block_count for root_id in scored_roots
            ),
            "pressure_blocks": sum(
                node_by_id[root_id].block_count for root_id in pressure_roots
            ),
            "pressure_root_count": len(pressure_roots),
            "pressure_relationship": "equal_independent_shift_roots",
            "invariant_id": point.capacity_experiment.invariant_id,
            "score_grain": point.capacity_experiment.score_grain,
            "score_root_count_per_barrier": len(seen_roots) // len(score_phases),
            "score_request_ids": score_request_ids,
            "score_request_ids_by_phase": score_request_ids_by_phase,
        }
    return manifest


def write_canonical_bundle(
    point: WorkloadPointSpec,
    output_dir: Path,
    tokenizer: TokenizerLike,
    *,
    request_rate: float,
) -> tuple[Path, Path, dict[str, Any]]:
    rows = materialize_canonical_rows(
        point,
        tokenizer,
        request_rate=request_rate,
    )
    manifest = build_canonical_manifest(
        point,
        rows,
        tokenizer,
        request_rate=request_rate,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "requests.jsonl"
    manifest_path = output_dir / "manifest.json"
    event_rows = build_event_stream(
        rows,
        tokenizer=tokenizer,
        block_tokens=point.block_tokens,
    )
    write_jsonl(trace_path, rows)
    write_jsonl(output_dir / "events.jsonl", event_rows)
    write_json(manifest_path, manifest)
    return trace_path, manifest_path, manifest


__all__ = [
    "build_canonical_manifest",
    "materialize_canonical_rows",
    "write_json",
    "write_canonical_bundle",
]
