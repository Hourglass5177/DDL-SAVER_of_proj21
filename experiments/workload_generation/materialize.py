"""Materializers for the shared policy-workload scenario IR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from src.runtime.adaptive_trace import _fit_suffix_to_prompt, _fit_text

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
        seed = (
            f"DDL SAVER namespace {node.namespace} content {node.content_id}. "
            "Preserve this deterministic prefix for cache workload evaluation. "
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
    seen_validation_groups: set[str] = set()
    for request_index, request in enumerate(point.requests):
        prefix, prefix_tokens = materialize_node(nodes[request.leaf_id])
        prompt_target = prefix_tokens + request.suffix_blocks * point.block_tokens
        suffix_seed = (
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
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        best_source_index: int | None = None
        best_lcp = 0
        content_path = tuple(
            node.content_id for node in point.content_path(request.leaf_id)
        )
        for prior_index, prior_ids in enumerate(token_ids_by_request):
            if rows[prior_index]["namespace"] != request.namespace:
                continue
            prior_path = content_paths_by_request[prior_index]
            if (
                not prior_path
                or not content_path
                or prior_path[0] != content_path[0]
            ):
                continue
            lcp = 0
            for left, right in zip(prior_ids, prompt_ids):
                if left != right:
                    break
                lcp += 1
            if lcp > best_lcp:
                best_source_index = prior_index
                best_lcp = lcp
        validation_group = f"{request.namespace}:{content_path[0]}"
        first_observation = validation_group not in seen_validation_groups
        seen_validation_groups.add(validation_group)
        rows.append(
            {
                "schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
                "request_id": request.request_id,
                "arrival_offset_ms": (
                    request_index * 1000.0 / request_rate
                    if request_rate is not None
                    else request.timestamp
                ),
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
                "prefix_tokens": prefix_tokens,
                "suffix_tokens": request.suffix_blocks * point.block_tokens,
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
                "expected_reuse_class": (
                    "shared_prefix" if best_source_index is not None else "cold"
                ),
                "eligible_reuse_tokens": best_lcp,
                "reuse_source_request_id": (
                    rows[best_source_index]["request_id"]
                    if best_source_index is not None
                    else ""
                ),
                "validation_group": validation_group,
                "validation_role": (
                    "first_observation" if first_observation else "repeat_observation"
                ),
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
    return {
        "schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
        "trace_schema_version": WORKLOAD_CANONICAL_SCHEMA_VERSION,
        "suite_schema_version": WORKLOAD_SUITE_SCHEMA_VERSION,
        "point_id": point.point_id,
        "workload_scenario": point.point_id,
        "role": point.role,
        "description": point.description,
        "request_count": len(rows),
        "request_order": [row["request_id"] for row in rows],
        "block_tokens": point.block_tokens,
        "arrival_process": {
            "kind": "fixed_rate",
            "request_rate": request_rate,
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
        "resource_pool": {
            "pool_id": point.resource_pool.pool_id,
            "capacity_bytes": point.resource_pool.capacity_bytes,
            "shared_namespaces": list(point.resource_pool.shared_namespaces),
        },
        "claim_boundary": {
            "analysis_only": False,
            "synthetic_chunk_identity": False,
            "native_performance": False,
            "policy_visible_metadata": False,
        },
    }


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
    write_jsonl(trace_path, rows)
    write_json(manifest_path, manifest)
    return trace_path, manifest_path, manifest


__all__ = [
    "build_canonical_manifest",
    "materialize_canonical_rows",
    "write_json",
    "write_canonical_bundle",
]
