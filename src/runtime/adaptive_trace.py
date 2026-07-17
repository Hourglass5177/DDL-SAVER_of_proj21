"""Versioned request traces for adaptive online-serving benchmarks."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


TRACE_SCHEMA_VERSION = "saver.adaptive-trace.v1"
MANIFEST_SCHEMA_VERSION = "saver.adaptive-trace-manifest.v1"
GENERATOR_VERSION = "1"
PHASES = ("cold_start", "learn", "shift", "adapt")
SCENARIOS = ("rag", "conversation", "agent", "code_scan", "multi_tenant", "mixed")


class TokenizerLike(Protocol):
    name_or_path: str

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


@dataclass
class TraceRequest:
    request_id: str
    scenario: str
    phase: str
    arrival_offset_ms: float
    tenant_id: str
    session_id: str
    turn_index: int
    prefix_group: str
    prefix_tokens: int
    suffix_tokens: int
    prompt_tokens: int
    output_tokens: int
    prompt: str
    expected_reuse_class: str
    validation_group: str
    validation_role: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SCENARIO_TEXT = {
    "rag": (
        "Retrieved knowledge base document. The service must ground every answer in "
        "the supplied revision, preserve identifiers, and distinguish observed facts "
        "from assumptions. Document shard {group} describes storage transactions, "
        "failure recovery, access control, and operational limits. "
    ),
    "conversation": (
        "Conversation history for session {group}. The user is iteratively designing "
        "a production inference service. Earlier turns establish resource constraints, "
        "correctness requirements, rejected alternatives, and unresolved decisions. "
        "The assistant must retain those decisions across a paused and resumed session. "
    ),
    "agent": (
        "Agent execution context {group}. Available tools include repository search, "
        "structured data lookup, test execution, and deployment inspection. Tool calls "
        "must respect ownership boundaries, retry only idempotent actions, and report "
        "partial failures without inventing successful results. "
    ),
    "code_scan": (
        "Repository analysis context {group}. The codebase contains request scheduling, "
        "cache admission, asynchronous storage, metrics aggregation, and recovery tests. "
        "Review data flow and concurrency invariants before proposing a narrow patch. "
    ),
    "multi_tenant": (
        "Shared hosted-service policy plus tenant workspace {group}. Common platform rules "
        "apply to every tenant, while private prompts, cache namespaces, quotas, and audit "
        "records must remain isolated. A request may reuse only compatible content. "
    ),
}

_QUERY_TEXT = {
    "rag": "Question {query}: identify the controlling evidence and state the answer briefly. ",
    "conversation": "Turn {query}: continue from the recorded constraints and decide the next action. ",
    "agent": "Step {query}: select the next safe tool action and explain the expected observation. ",
    "code_scan": "Review query {query}: locate the likely bottleneck and name the required regression test. ",
    "multi_tenant": "Tenant query {query}: answer using only this tenant's compatible context. ",
}


def _token_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _fit_text(tokenizer: TokenizerLike, seed_text: str, target_tokens: int) -> tuple[str, int]:
    if target_tokens <= 0:
        return "", 0
    seed_tokens = _token_ids(tokenizer, seed_text)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for non-empty trace text")
    repeats = max(2, math.ceil(target_tokens / len(seed_tokens)) + 2)
    source = seed_text * repeats
    while len(_token_ids(tokenizer, source)) < target_tokens:
        source += seed_text

    # Token-ID decode/encode is not length-preserving for every tokenizer.
    # Search a source-text boundary and measure the exact string vLLM will see.
    lower = 1
    upper = len(source)
    best_text = ""
    best_count = 0
    while lower <= upper:
        middle = (lower + upper) // 2
        candidate = source[:middle]
        count = len(_token_ids(tokenizer, candidate))
        if count <= target_tokens:
            if count >= best_count:
                best_text, best_count = candidate, count
            lower = middle + 1
        else:
            upper = middle - 1
    # BPE counts can move by more than one near a merge boundary. Scan a small
    # neighborhood so normal tokenizers reach the exact requested length.
    for position in range(max(1, upper - 64), min(len(source), lower + 64) + 1):
        candidate = source[:position]
        count = len(_token_ids(tokenizer, candidate))
        if count <= target_tokens and count > best_count:
            best_text, best_count = candidate, count
            if count == target_tokens:
                break
    if not best_text or best_count <= 0:
        raise ValueError("tokenizer round-trip erased generated trace text")
    return best_text, best_count


def _phase_for_index(index: int, count: int) -> str:
    return PHASES[min(len(PHASES) - 1, index * len(PHASES) // count)]


def _scenario_for_index(workload: str, index: int) -> str:
    if workload != "mixed":
        return workload
    return SCENARIOS[index % (len(SCENARIOS) - 1)]


def _group_for_request(scenario: str, phase: str, index: int) -> str:
    local = index % 8
    if phase in {"cold_start", "learn"}:
        hot = ("a", "a", "b", "a", "b", "a", "scan-1", "a")
    elif phase == "shift":
        hot = ("c", "c", "d", "c", "d", "c", "scan-2", "c")
    else:
        # Return to one old prefix periodically to measure cyclic adaptation.
        hot = ("c", "d", "c", "d", "c", "a", "c", "d")
    return f"{scenario}-{hot[local]}"


def _arrival_offsets_ms(count: int, request_rate: float, seed: int) -> list[float]:
    if request_rate <= 0:
        raise ValueError("request_rate must be positive")
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - runtime dependency of vLLM
        raise RuntimeError("numpy is required to reproduce vLLM arrival schedules") from exc
    rng = np.random.RandomState(seed)
    delays = rng.gamma(shape=1.0, scale=1.0 / request_rate, size=count)
    offsets = delays.cumsum()
    if offsets[-1] > 0:
        offsets *= (count / request_rate) / offsets[-1]
    return [round(float(value) * 1000.0, 6) for value in offsets]


def _tokenizer_identity(tokenizer: TokenizerLike) -> dict[str, Any]:
    return {
        "name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
        "class": type(tokenizer).__name__,
        "vocab_size": getattr(tokenizer, "vocab_size", None),
    }


def generate_trace(
    tokenizer: TokenizerLike,
    *,
    scenario: str,
    request_count: int,
    context_len: int,
    suffix_len: int,
    output_len: int,
    request_rate: float,
    seed: int,
) -> list[TraceRequest]:
    """Generate one deterministic, phase-labelled request trace."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unsupported scenario: {scenario}")
    if request_count < len(PHASES) * 2:
        raise ValueError("request_count must provide at least two requests per phase")
    if not 0 < suffix_len < context_len:
        raise ValueError("suffix_len must be positive and smaller than context_len")
    if output_len <= 0:
        raise ValueError("output_len must be positive")

    prefix_target = context_len - suffix_len
    offsets = _arrival_offsets_ms(request_count, request_rate, seed)
    prefix_cache: dict[tuple[str, str], tuple[str, int]] = {}
    seen_groups: Counter[str] = Counter()
    requests: list[TraceRequest] = []

    for index in range(request_count):
        phase = _phase_for_index(index, request_count)
        actual_scenario = _scenario_for_index(scenario, index)
        group = _group_for_request(actual_scenario, phase, index)
        tenant = (
            "shared"
            if actual_scenario != "multi_tenant"
            else f"tenant-{index % 3}"
        )
        if actual_scenario == "multi_tenant":
            group = f"{group}-{tenant}"
        prefix_key = (actual_scenario, group)
        if prefix_key not in prefix_cache:
            source = _SCENARIO_TEXT[actual_scenario].format(group=group)
            prefix_cache[prefix_key] = _fit_text(tokenizer, source, prefix_target)
        prefix, prefix_tokens = prefix_cache[prefix_key]

        # Repeating two query tails per prefix creates exact-output validation
        # pairs while retaining shared-prefix reuse across different tails.
        query_index = index % 2
        suffix_seed = _QUERY_TEXT[actual_scenario].format(query=query_index)
        suffix = ""
        suffix_tokens = 0
        prompt = ""
        prompt_tokens = 0
        for boundary_adjustment in range(33):
            suffix, suffix_tokens = _fit_text(
                tokenizer, suffix_seed, suffix_len + boundary_adjustment
            )
            prompt = prefix + suffix
            prompt_tokens = len(_token_ids(tokenizer, prompt))
            if prompt_tokens == context_len:
                break
        if prompt_tokens != context_len:
            raise ValueError(
                "unable to fit trace prompt to exact context length: "
                f"scenario={actual_scenario}, actual={prompt_tokens}, "
                f"target={context_len}"
            )
        # This is the suffix contribution in the combined prompt. Tokenizing
        # the suffix alone can differ at the prefix boundary for BPE models.
        suffix_tokens = prompt_tokens - prefix_tokens
        seen_groups[group] += 1
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        session = f"{tenant}-{group}"
        requests.append(
            TraceRequest(
                request_id=f"trace-{index:05d}",
                scenario=actual_scenario,
                phase=phase,
                arrival_offset_ms=offsets[index],
                tenant_id=tenant,
                session_id=session,
                turn_index=seen_groups[group] - 1,
                prefix_group=group,
                prefix_tokens=prefix_tokens,
                suffix_tokens=suffix_tokens,
                prompt_tokens=prompt_tokens,
                output_tokens=output_len,
                prompt=prompt,
                expected_reuse_class=(
                    "cold" if seen_groups[group] == 1 else "shared_prefix"
                ),
                validation_group=f"prompt-{digest}",
                validation_role="",
            )
        )

    validation_seen: Counter[str] = Counter()
    for request in requests:
        validation_seen[request.validation_group] += 1
        request.validation_role = (
            "first_observation"
            if validation_seen[request.validation_group] == 1
            else "repeat_observation"
        )
    validate_trace(requests)
    return requests


def validate_trace(requests: list[TraceRequest]) -> None:
    if not requests:
        raise ValueError("trace is empty")
    ids = [request.request_id for request in requests]
    if len(ids) != len(set(ids)):
        raise ValueError("trace request IDs must be unique")
    offsets = [request.arrival_offset_ms for request in requests]
    if offsets != sorted(offsets) or any(value < 0 for value in offsets):
        raise ValueError("arrival offsets must be non-negative and monotonic")
    if set(request.phase for request in requests) - set(PHASES):
        raise ValueError("trace contains an unsupported phase")
    if set(request.scenario for request in requests) - set(SCENARIOS):
        raise ValueError("trace contains an unsupported scenario")
    for request in requests:
        if not request.prompt or request.output_tokens <= 0:
            raise ValueError(f"invalid prompt/output length for {request.request_id}")
        if request.prefix_tokens <= 0 or request.suffix_tokens <= 0:
            raise ValueError(f"invalid token accounting for {request.request_id}")
        if request.prompt_tokens <= 0:
            raise ValueError(f"invalid prompt token count for {request.request_id}")
        if request.prefix_tokens + request.suffix_tokens != request.prompt_tokens:
            raise ValueError(f"inconsistent token accounting for {request.request_id}")
    reference_seen: set[str] = set()
    for request in requests:
        if request.validation_role == "first_observation":
            reference_seen.add(request.validation_group)
        elif request.validation_role == "repeat_observation":
            if request.validation_group not in reference_seen:
                raise ValueError("repeat observation appears before its first observation")
        else:
            raise ValueError(f"invalid validation role: {request.validation_role}")


def trace_jsonl_bytes(requests: list[TraceRequest]) -> bytes:
    validate_trace(requests)
    return b"".join(
        (json.dumps(request.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        for request in requests
    )


def build_manifest(
    requests: list[TraceRequest],
    *,
    tokenizer: TokenizerLike,
    workload_scenario: str,
    request_rate: float,
    seed: int,
    generator_commit: str,
) -> dict[str, Any]:
    payload = trace_jsonl_bytes(requests)
    phase_counts = Counter(request.phase for request in requests)
    scenario_counts = Counter(request.scenario for request in requests)
    reuse_counts = Counter(request.expected_reuse_class for request in requests)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "generator_commit": generator_commit,
        "workload_scenario": workload_scenario,
        "seed": seed,
        "request_count": len(requests),
        "arrival_process": {
            "type": "poisson-normalized-vllm",
            "request_rate": request_rate,
            "burstiness": 1.0,
        },
        "sampling": {
            "temperature": 0.0,
            "ignore_eos": True,
            "output_tokens_source": "per-request output_tokens",
        },
        "tokenizer": _tokenizer_identity(tokenizer),
        "phase_counts": dict(phase_counts),
        "scenario_counts": dict(scenario_counts),
        "reuse_class_counts": dict(reuse_counts),
        "prompt_tokens": {
            "min": min(r.prompt_tokens for r in requests),
            "max": max(r.prompt_tokens for r in requests),
        },
        "content": {
            "source": "deterministic synthetic engineering scenarios",
            "license": "project-authored",
        },
        "trace_sha256": hashlib.sha256(payload).hexdigest(),
    }


def write_trace_bundle(
    output_dir: Path,
    requests: list[TraceRequest],
    manifest: dict[str, Any],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "requests.jsonl"
    manifest_path = output_dir / "manifest.json"
    payload = trace_jsonl_bytes(requests)
    expected = manifest.get("trace_sha256")
    actual = hashlib.sha256(payload).hexdigest()
    if expected != actual:
        raise ValueError(f"manifest trace hash mismatch: expected={expected}, actual={actual}")
    temporary = trace_path.with_suffix(".jsonl.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, trace_path)
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    return trace_path, manifest_path


def load_trace(path: Path, manifest_path: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = path.read_bytes()
    requests = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if not requests:
        raise ValueError(f"trace is empty: {path}")
    manifest_file = manifest_path or path.with_name("manifest.json")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported adaptive trace manifest schema")
    if manifest.get("trace_schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError("unsupported adaptive trace request schema")
    actual = hashlib.sha256(payload).hexdigest()
    if manifest.get("trace_sha256") != actual:
        raise ValueError("trace does not match its manifest SHA256")
    if int(manifest.get("request_count", -1)) != len(requests):
        raise ValueError("trace request count does not match its manifest")
    try:
        typed_requests = [TraceRequest(**request) for request in requests]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"trace request schema is invalid: {exc}") from exc
    validate_trace(typed_requests)
    return requests, manifest
