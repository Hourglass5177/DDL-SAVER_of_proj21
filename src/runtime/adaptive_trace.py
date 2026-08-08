"""Canonical workload text fitting and loading."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Protocol


POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION = "saver.policy-workload-canonical.v2"


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


def _token_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _fit_text(
    tokenizer: TokenizerLike,
    seed_text: str,
    target_tokens: int,
) -> tuple[str, int]:
    if target_tokens <= 0:
        return "", 0
    seed_tokens = _token_ids(tokenizer, seed_text)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for workload text")
    source = seed_text * (math.ceil(target_tokens / len(seed_tokens)) + 2)
    while len(_token_ids(tokenizer, source)) < target_tokens:
        source += seed_text
    return _fit_boundary(tokenizer, "", source, target_tokens)


def _fit_suffix_to_prompt(
    tokenizer: TokenizerLike,
    prefix: str,
    suffix_seed: str,
    target_prompt_tokens: int,
) -> tuple[str, int]:
    prefix_tokens = len(_token_ids(tokenizer, prefix))
    if prefix_tokens >= target_prompt_tokens:
        raise ValueError("prefix leaves no suffix token budget")
    seed_tokens = _token_ids(tokenizer, suffix_seed)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for workload suffix")
    source = suffix_seed * (
        math.ceil((target_prompt_tokens - prefix_tokens) / len(seed_tokens)) + 2
    )
    while len(_token_ids(tokenizer, prefix + source)) < target_prompt_tokens:
        source += suffix_seed
    return _fit_boundary(tokenizer, prefix, source, target_prompt_tokens)


def _fit_boundary(
    tokenizer: TokenizerLike,
    prefix: str,
    source: str,
    target_tokens: int,
) -> tuple[str, int]:
    lower, upper = 1, len(source)
    best_text, best_count = "", len(_token_ids(tokenizer, prefix))
    while lower <= upper:
        middle = (lower + upper) // 2
        candidate = source[:middle]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count <= target_tokens:
            if count >= best_count:
                best_text, best_count = candidate, count
            lower = middle + 1
        else:
            upper = middle - 1
    for position in range(max(1, upper - 128), min(len(source), lower + 128) + 1):
        candidate = source[:position]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count == target_tokens:
            return candidate, count
        if count <= target_tokens and count > best_count:
            best_text, best_count = candidate, count
    if not best_text:
        raise ValueError("unable to fit workload text")
    return best_text, best_count


def load_trace(
    path: Path,
    manifest_path: Path | None = None,
) -> tuple[list[dict], dict]:
    """Load the one supported native workload format."""
    requests = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_file = manifest_path or path.with_name("manifest.json")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION:
        raise ValueError("only canonical workloads are supported")
    if len(requests) != int(manifest.get("request_count", -1)):
        raise ValueError("workload request count disagrees with manifest")
    expected_trace_sha = manifest.get("trace_sha256")
    if not isinstance(expected_trace_sha, str) or hashlib.sha256(
        path.read_bytes()
    ).hexdigest() != expected_trace_sha:
        raise ValueError("workload trace digest disagrees with manifest")
    request_ids = [row.get("request_id") for row in requests]
    if request_ids != manifest.get("request_order") or len(set(request_ids)) != len(request_ids):
        raise ValueError("workload request order is invalid")
    rate = float(manifest.get("arrival_process", {}).get("request_rate", 0))
    if rate <= 0:
        raise ValueError("workload request rate must be positive")
    required = {
        "request_id",
        "arrival_offset_ms",
        "prompt",
        "prompt_tokens",
        "output_tokens",
        "block_tokens",
        "eligible_reuse_tokens",
        "phase",
    }
    for row in requests:
        if not required.issubset(row):
            raise ValueError("canonical request is incomplete")
        if (
            not isinstance(row["prompt"], str)
            or not row["prompt"]
            or int(row["prompt_tokens"]) <= 0
            or int(row["output_tokens"]) <= 0
            or int(row["block_tokens"]) <= 0
            or int(row["eligible_reuse_tokens"]) < 0
            or float(row["arrival_offset_ms"]) < 0
        ):
            raise ValueError("canonical request geometry is invalid")
    seen: set[str] = set()
    for row in requests:
        request_id = str(row["request_id"])
        dependency_id = str(
            row.get("depends_on_request_id")
            or row.get("parent_request_id")
            or ""
        )
        if dependency_id and dependency_id not in seen:
            raise ValueError(f"request dependency does not precede {request_id}")
        seen.add(request_id)
    if [float(row["arrival_offset_ms"]) for row in requests] != sorted(
        float(row["arrival_offset_ms"]) for row in requests
    ):
        raise ValueError("canonical arrivals must be monotonic")
    arrival = manifest.get("arrival_process", {})
    if arrival.get("phase_barriers") is not True:
        raise ValueError("canonical workload must require phase barriers")
    observed_phases: list[str] = []
    for row in requests:
        phase = str(row["phase"])
        if not observed_phases or observed_phases[-1] != phase:
            if phase in observed_phases:
                raise ValueError("canonical workload phases must be contiguous")
            observed_phases.append(phase)
    if observed_phases != arrival.get("phase_order"):
        raise ValueError("workload phase order disagrees with manifest")
    return requests, manifest


def verify_canonical_token_lcp(
    requests: list[dict],
    tokenizer: TokenizerLike,
) -> dict[str, int | bool]:
    """Check materialized lengths and recorded parent-prefix LCPs."""
    tokens_by_id: dict[str, list[int]] = {}
    shared = 0
    for request in requests:
        request_id = str(request["request_id"])
        token_ids = _token_ids(tokenizer, str(request["prompt"]))
        if len(token_ids) != int(request["prompt_tokens"]):
            raise ValueError(f"token length mismatch for {request_id}")
        source_id = str(request.get("reuse_source_request_id") or "")
        if source_id:
            source = tokens_by_id.get(source_id)
            if source is None:
                raise ValueError(f"reuse source does not precede {request_id}")
            lcp = 0
            for left, right in zip(source, token_ids):
                if left != right:
                    break
                lcp += 1
            block_tokens = int(request["block_tokens"])
            eligible_lcp = lcp // block_tokens * block_tokens
            if eligible_lcp != int(request.get("eligible_reuse_tokens", -1)):
                raise ValueError(f"prefix LCP mismatch for {request_id}")
            if eligible_lcp < block_tokens:
                raise ValueError(f"recorded reuse is smaller than one block: {request_id}")
            shared += 1
        tokens_by_id[request_id] = token_ids
    return {
        "verified": True,
        "request_count": len(requests),
        "shared_prefix_request_count": shared,
    }


__all__ = [
    "POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION",
    "_fit_suffix_to_prompt",
    "_fit_text",
    "load_trace",
    "verify_canonical_token_lcp",
]
