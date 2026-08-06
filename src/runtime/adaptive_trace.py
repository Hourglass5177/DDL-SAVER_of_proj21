"""Versioned request traces for adaptive online-serving benchmarks."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


TRACE_SCHEMA_VERSION = "saver.adaptive-trace.v1"
MANIFEST_SCHEMA_VERSION = "saver.adaptive-trace-manifest.v1"
TRACE_SCHEMA_VERSION_V2 = "saver.adaptive-trace.v2"
MANIFEST_SCHEMA_VERSION_V2 = "saver.adaptive-trace-manifest.v2"
TRACE_SCHEMA_VERSION_V3 = "saver.adaptive-trace.v3"
MANIFEST_SCHEMA_VERSION_V3 = "saver.adaptive-trace-manifest.v3"
POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION = "saver.policy-workload-canonical.v1"
SUPPORTED_TRACE_SCHEMA_VERSIONS = (
    TRACE_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION_V2,
    TRACE_SCHEMA_VERSION_V3,
)
SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION_V2,
    MANIFEST_SCHEMA_VERSION_V3,
)
GENERATOR_VERSION = "7"
LAYOUT_VARIANT_CANONICAL = "canonical"
LAYOUT_VARIANT_POLICY_HELDOUT_V1 = "policy-heldout-v1"
LAYOUT_VARIANTS = (
    LAYOUT_VARIANT_CANONICAL,
    LAYOUT_VARIANT_POLICY_HELDOUT_V1,
)
POLICY_HELDOUT_CONTENT_SALT = "ddl-saver-policy-heldout-v1"
POLICY_HELDOUT_GENERATION = {
    "request_count": 480,
    "context_len": 4096,
    "suffix_len": 128,
    "output_len": 32,
    "arrival_profile": "high_burst",
    "request_rate": 2.0,
    "seed": 20260731,
}
PHASES = ("cold_start", "learn", "shift", "adapt")
SCENARIOS = ("rag", "conversation", "agent", "code_scan", "multi_tenant", "mixed")
MIXED_SCENARIOS = SCENARIOS[:-1]
FORMAL_MIXED_REQUEST_COUNT = len(PHASES) * len(MIXED_SCENARIOS) * 4
FORMAL_MIXED_ROLES = (
    "validation_first",
    "validation_repeat",
    "shared_tail",
    "phase_control",
)
FORMAL_V2_PHASES = ("cold_start", "learn", "shift", "adapt", "recall")
FORMAL_V2_SCENARIOS = (
    "rag",
    "conversation",
    "agent",
    "code_scan",
    "multi_tenant",
    "cold_hot_migration",
)
FORMAL_V2_ROLES = (
    "validation_first",
    "validation_repeat",
    "shared_tail_first",
    "shared_tail_second",
    "hot_reuse_1",
    "hot_reuse_2",
    "hot_reuse_3",
    "hot_reuse_4",
    "warm_reuse_first",
    "warm_reuse_second",
    "competing_first",
    "competing_second",
    "cold_noise_1",
    "cold_noise_2",
    "phase_control",
    "recall_probe",
)
FORMAL_V2_REQUEST_COUNT = (
    len(FORMAL_V2_PHASES) * len(FORMAL_V2_SCENARIOS) * len(FORMAL_V2_ROLES)
)
FORMAL_V3_PHASES = FORMAL_V2_PHASES
FORMAL_V3_SCENARIOS = FORMAL_V2_SCENARIOS
FORMAL_V3_ROLES = FORMAL_V2_ROLES
FORMAL_V3_REQUEST_COUNT = FORMAL_V2_REQUEST_COUNT
FORMAL_V3_MECHANISMS = {
    "rag": "hot_document_migration_and_similar_query_reuse",
    "conversation": "session_lineage_revisit_and_old_turn_reactivation",
    "agent": "shared_system_prefix_tool_branch_retry_and_regression",
    "code_scan": "repository_directory_locality_dependency_and_scan_reorder",
    "multi_tenant": "tenant_private_hotset_interference_and_fair_recall",
    "cold_hot_migration": "rate_shaped_working_set_a_to_b_to_a",
}
POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS = {
    phase: index + 1 for index, phase in enumerate(FORMAL_V3_PHASES)
}
ARRIVAL_PROFILES = {
    "low_pressure": {"type": "fixed", "burstiness": 1.0},
    "poisson": {"type": "normalized-gamma", "burstiness": 1.0},
    "high_burst": {"type": "normalized-gamma", "burstiness": 0.35},
}


class TokenizerLike(Protocol):
    name_or_path: str

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


class TraceContentAdapter(Protocol):
    """Supplies trace text without coupling generation to a corpus downloader."""

    def identity(self) -> dict[str, str]: ...

    def prefix_seed(self, scenario: str, group: str) -> str: ...

    def query_seed(self, scenario: str, query: str) -> str: ...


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
    workload_role: str = "legacy"
    prefix_sha256: str = ""
    prefix_text: str = ""
    scenario_mechanism: str = "legacy"
    mechanism_role: str = "legacy"
    prefix_family: str = ""
    parent_prefix_group: str = ""
    interference_class: str = "none"
    pressure_class: str = "guardrail"
    arrival_scale: float = 1.0
    state_id: str = "legacy"
    reuse_intent: str = "legacy"
    sharing_scope: str = "private"
    pressure_epoch: str = "legacy"
    eligible_reuse_tokens: int = 0
    reuse_source_request_id: str = ""
    reuse_lcp_token_ids_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # The prefix catalog is stored once in the manifest. Keeping the raw
        # text out of every JSONL row avoids duplicating a full context window.
        payload.pop("prefix_text")
        return payload


@dataclass(frozen=True)
class _ScenarioLayoutEntry:
    phase: str
    scenario: str
    prefix_group: str
    tenant_id: str
    session_id: str
    workload_role: str
    query_label: str
    mechanism_role: str
    prefix_family: str
    parent_prefix_group: str
    interference_class: str
    pressure_class: str
    arrival_scale: float = 1.0
    state_id: str = ""
    reuse_intent: str = ""
    sharing_scope: str = "private"
    pressure_epoch: str = ""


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
    "cold_hot_migration": (
        "Cache migration context {group}. The serving workload alternates between hot "
        "working sets, one-off cold scans, and later recalls of displaced prefixes. "
        "Migration must remain bounded, preserve complete blocks, and distinguish a "
        "physical restore from metadata-only discovery. "
    ),
}

_QUERY_TEXT = {
    "rag": "Question {query}: identify the controlling evidence and state the answer briefly. ",
    "conversation": "Turn {query}: continue from the recorded constraints and decide the next action. ",
    "agent": "Step {query}: select the next safe tool action and explain the expected observation. ",
    "code_scan": "Review query {query}: locate the likely bottleneck and name the required regression test. ",
    "multi_tenant": "Tenant query {query}: answer using only this tenant's compatible context. ",
    "cold_hot_migration": (
        "Migration query {query}: identify the active working set and the safe cache action. "
    ),
}


class SyntheticEngineeringContentAdapter:
    """Project-authored deterministic content used by the initial v2 contract."""

    def identity(self) -> dict[str, str]:
        return {
            "adapter": "synthetic-engineering-v1",
            "source": "deterministic synthetic engineering scenarios",
            "license": "project-authored",
        }

    def prefix_seed(self, scenario: str, group: str) -> str:
        return _SCENARIO_TEXT[scenario].format(group=group)

    def query_seed(self, scenario: str, query: str) -> str:
        return _QUERY_TEXT[scenario].format(query=query)


@dataclass(frozen=True)
class _SaltedTraceContentAdapter:
    """Isolate held-out content while preserving the base scenario semantics."""

    base: TraceContentAdapter
    content_salt: str

    def identity(self) -> dict[str, str]:
        identity = dict(self.base.identity())
        declared_salt = identity.get("content_salt")
        if declared_salt not in {None, self.content_salt}:
            raise ValueError("trace content adapter declares a conflicting content salt")
        identity["content_salt"] = self.content_salt
        return identity

    def prefix_seed(self, scenario: str, group: str) -> str:
        return self._salt(self.base.prefix_seed(scenario, group))

    def query_seed(self, scenario: str, query: str) -> str:
        return self._salt(self.base.query_seed(scenario, query))

    def _salt(self, seed: str) -> str:
        # A literal common salt prefix would manufacture cross-scenario token
        # reuse.  Domain-separate each seed instead, and append the digest so
        # the original scenario-specific leading tokens remain authoritative.
        digest = hashlib.sha256(
            f"{self.content_salt}\0{seed}".encode("utf-8")
        ).hexdigest()[:24]
        return f"{seed} {digest}"


def _validate_layout_variant(trace_version: str, layout_variant: str) -> None:
    if layout_variant not in LAYOUT_VARIANTS:
        raise ValueError(f"unsupported layout variant: {layout_variant}")
    if (
        layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1
        and trace_version != "v3"
    ):
        raise ValueError("policy-heldout-v1 layout requires trace version v3")


def _policy_heldout_layout_contract() -> dict[str, Any]:
    """Return the immutable ordering and content identity for held-out v3 traces."""
    scenario_order_by_phase = {
        phase: list(
            FORMAL_V3_SCENARIOS[offset:] + FORMAL_V3_SCENARIOS[:offset]
        )
        for phase, offset in POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS.items()
    }
    return {
        "name": LAYOUT_VARIANT_POLICY_HELDOUT_V1,
        "trace_version": "v3",
        "content_salt": POLICY_HELDOUT_CONTENT_SALT,
        "generation": dict(POLICY_HELDOUT_GENERATION),
        "ordering": "phase-major, scenario-left-rotated, role-major",
        "scenario_rotation_offsets": dict(POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS),
        "scenario_order_by_phase": scenario_order_by_phase,
        "roles": list(FORMAL_V3_ROLES),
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


def _fit_suffix_to_prompt(
    tokenizer: TokenizerLike,
    prefix: str,
    suffix_seed: str,
    target_prompt_tokens: int,
) -> tuple[str, int]:
    """Fit a suffix against the tokenized combined prompt boundary."""
    prefix_count = len(_token_ids(tokenizer, prefix))
    if prefix_count >= target_prompt_tokens:
        raise ValueError("prefix leaves no positive suffix token budget")
    seed_tokens = _token_ids(tokenizer, suffix_seed)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for non-empty suffix text")
    missing = target_prompt_tokens - prefix_count
    repeats = max(2, math.ceil(missing / len(seed_tokens)) + 2)
    source = suffix_seed * repeats
    while len(_token_ids(tokenizer, prefix + source)) < target_prompt_tokens:
        source += suffix_seed

    lower = 1
    upper = len(source)
    best_text = ""
    best_count = prefix_count
    while lower <= upper:
        middle = (lower + upper) // 2
        candidate = source[:middle]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count <= target_prompt_tokens:
            if count >= best_count:
                best_text, best_count = candidate, count
            lower = middle + 1
        else:
            upper = middle - 1
    for position in range(max(1, upper - 128), min(len(source), lower + 128) + 1):
        candidate = source[:position]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count <= target_prompt_tokens and count > best_count:
            best_text, best_count = candidate, count
        if count == target_prompt_tokens:
            return candidate, count
    if not best_text:
        raise ValueError("tokenizer round-trip erased generated suffix text")
    return best_text, best_count


def _token_lcp(token_sequences: list[list[int]]) -> list[int]:
    if not token_sequences:
        return []
    limit = min(len(tokens) for tokens in token_sequences)
    first = token_sequences[0]
    index = 0
    while index < limit and all(
        tokens[index] == first[index] for tokens in token_sequences[1:]
    ):
        index += 1
    return first[:index]


def _reconcile_prefix_token_accounting(
    tokenizer: TokenizerLike,
    requests: list[TraceRequest],
) -> None:
    """Cap declared prefixes by the actual token LCP of each prompt group."""
    members: dict[str, list[TraceRequest]] = defaultdict(list)
    for request in requests:
        members[request.prefix_group].append(request)
    for prefix_group, grouped in members.items():
        declared = {request.prefix_tokens for request in grouped}
        if len(declared) != 1:
            raise ValueError(
                f"prefix group has inconsistent declared token counts: {prefix_group}"
            )
        prompt_lcp = _token_lcp(
            [_token_ids(tokenizer, request.prompt) for request in grouped]
        )
        stable_prefix_tokens = min(next(iter(declared)), len(prompt_lcp))
        if stable_prefix_tokens <= 0:
            raise ValueError(
                f"prefix group has no stable prompt-token prefix: {prefix_group}"
            )
        for request in grouped:
            request.prefix_tokens = stable_prefix_tokens
            request.suffix_tokens = request.prompt_tokens - stable_prefix_tokens


def _token_ids_sha256(token_ids: list[int]) -> str:
    payload = json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_formal_v2_token_lcp(
    requests: list[TraceRequest] | list[dict[str, Any]],
    manifest: dict[str, Any],
    tokenizer: TokenizerLike,
) -> dict[str, Any]:
    """Re-tokenize a formal v2/v3 trace and prove every reported shared prefix."""
    trace_schema = manifest.get("trace_schema_version")
    if trace_schema not in {TRACE_SCHEMA_VERSION_V2, TRACE_SCHEMA_VERSION_V3}:
        raise ValueError("token-LCP verification requires a formal v2/v3 trace")
    tokenizer_identity = _tokenizer_identity(tokenizer)
    if manifest.get("tokenizer") != tokenizer_identity:
        raise ValueError(
            "formal trace tokenizer identity disagrees with runtime tokenizer"
        )
    catalog = manifest.get("prefix_catalog")
    if not isinstance(catalog, dict):
        raise ValueError("formal trace v2 manifest lacks a prefix catalog")
    members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    prompt_tokens_by_id: dict[str, list[int]] = {}
    for request in requests:
        request_id = str(_trace_field(request, "request_id"))
        prompt = str(_trace_field(request, "prompt"))
        token_ids = _token_ids(tokenizer, prompt)
        declared_prompt_tokens = _trace_field(request, "prompt_tokens")
        if (
            not isinstance(declared_prompt_tokens, int)
            or isinstance(declared_prompt_tokens, bool)
            or declared_prompt_tokens != len(token_ids)
        ):
            raise ValueError(
                "formal trace prompt token count disagrees with tokenizer: "
                f"{request_id}"
            )
        prompt_tokens_by_id[request_id] = token_ids
        members[str(_trace_field(request, "prefix_group"))].append(request)

    if set(catalog) != set(members):
        raise ValueError("formal trace prefix catalog groups disagree with requests")
    reduced_groups = 0
    reported_values: list[int] = []
    actual_values: list[int] = []
    for prefix_group, grouped in sorted(members.items()):
        entry = catalog.get(prefix_group)
        catalog_text = entry.get("text") if isinstance(entry, dict) else None
        catalog_sha = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(catalog_text, str) or not catalog_text:
            raise ValueError(
                f"formal trace prefix catalog has no text: {prefix_group}"
            )
        actual_catalog_sha = hashlib.sha256(
            catalog_text.encode("utf-8")
        ).hexdigest()
        if catalog_sha != actual_catalog_sha:
            raise ValueError(
                f"formal trace prefix catalog checksum mismatch: {prefix_group}"
            )
        for request in grouped:
            if (
                str(_trace_field(request, "prefix_sha256")) != catalog_sha
                or not str(_trace_field(request, "prompt")).startswith(catalog_text)
            ):
                raise ValueError(
                    "formal trace prompt/catalog binding is invalid: "
                    f"{_trace_field(request, 'request_id')}"
                )
        lcp_tokens = _token_lcp(
            [
                prompt_tokens_by_id[str(_trace_field(request, "request_id"))]
                for request in grouped
            ]
        )
        reported = {_trace_field(request, "prefix_tokens") for request in grouped}
        if (
            len(reported) != 1
            or not isinstance(entry, dict)
            or entry.get("reported_prefix_tokens") not in reported
            or entry.get("prompt_lcp_tokens") != len(lcp_tokens)
            or entry.get("prompt_lcp_token_ids_sha256")
            != _token_ids_sha256(lcp_tokens)
        ):
            raise ValueError(
                "formal trace token-LCP evidence disagrees with tokenizer: "
                f"{prefix_group}"
            )
        reported_tokens = next(iter(reported))
        if (
            not isinstance(reported_tokens, int)
            or isinstance(reported_tokens, bool)
            or reported_tokens <= 0
            or reported_tokens > len(lcp_tokens)
        ):
            raise ValueError(
                "formal trace reported prefix exceeds actual token LCP: "
                f"{prefix_group}"
            )
        reported_values.append(reported_tokens)
        actual_values.append(len(lcp_tokens))
        reduced_groups += reported_tokens < len(lcp_tokens)
    result = {
        "verified": True,
        "source": "runtime tokenizer recomputation",
        "trace_schema_version": trace_schema,
        "tokenizer": tokenizer_identity,
        "prefix_group_count": len(members),
        "reported_prefix_tokens_min": min(reported_values),
        "reported_prefix_tokens_max": max(reported_values),
        "prompt_lcp_tokens_min": min(actual_values),
        "prompt_lcp_tokens_max": max(actual_values),
        "reported_below_prompt_lcp_groups": reduced_groups,
    }
    if trace_schema == TRACE_SCHEMA_VERSION_V3:
        previous: list[
            tuple[TraceRequest | dict[str, Any], list[int]]
        ] = []
        for request in requests:
            request_id = str(_trace_field(request, "request_id"))
            current_tokens = prompt_tokens_by_id[request_id]
            best_source = ""
            best_lcp: list[int] = []
            for candidate, candidate_tokens in previous:
                if str(_trace_field(candidate, "prefix_family")) != str(
                    _trace_field(request, "prefix_family")
                ):
                    continue
                lcp = _token_lcp([candidate_tokens, current_tokens])
                if len(lcp) > len(best_lcp):
                    best_source = str(_trace_field(candidate, "request_id"))
                    best_lcp = lcp
            if (
                _trace_field(request, "eligible_reuse_tokens") != len(best_lcp)
                or str(_trace_field(request, "reuse_source_request_id"))
                != best_source
                or str(_trace_field(request, "reuse_lcp_token_ids_sha256"))
                != (_token_ids_sha256(best_lcp) if best_lcp else "")
            ):
                raise ValueError(
                    "formal trace eligible reuse evidence disagrees with tokenizer: "
                    f"{request_id}"
                )
            previous.append((request, current_tokens))

        lineage = manifest.get("prefix_lineage")
        if not isinstance(lineage, dict):
            raise ValueError("formal trace v3 manifest lacks prefix lineage")
        for scope_name, field in (
            ("families", "prefix_family"),
            ("parents", "parent_prefix_group"),
        ):
            grouped: dict[str, set[str]] = defaultdict(set)
            for request in requests:
                grouped[str(_trace_field(request, field))].add(
                    str(_trace_field(request, "prefix_group"))
                )
            recorded_scope = lineage.get(scope_name)
            if not isinstance(recorded_scope, dict) or set(recorded_scope) != set(
                grouped
            ):
                raise ValueError(
                    f"formal trace v3 {scope_name} lineage disagrees with requests"
                )
            for identity, groups in grouped.items():
                family_tokens = [
                    _token_ids(tokenizer, str(catalog[group]["text"]))
                    for group in sorted(groups)
                ]
                lcp_tokens = _token_lcp(family_tokens)
                recorded = recorded_scope.get(identity)
                if (
                    not isinstance(recorded, dict)
                    or recorded.get("prefix_groups") != sorted(groups)
                    or recorded.get("shared_prefix_tokens") != len(lcp_tokens)
                    or recorded.get("shared_prefix_token_ids_sha256")
                    != _token_ids_sha256(lcp_tokens)
                ):
                    raise ValueError(
                        "formal trace v3 lineage evidence disagrees with tokenizer: "
                        f"{scope_name}/{identity}"
                    )
        result["eligible_reuse_verified"] = True
        result["prefix_lineage_verified"] = True
    return result


def _phase_for_index(index: int, count: int) -> str:
    return PHASES[min(len(PHASES) - 1, index * len(PHASES) // count)]


def _scenario_for_index(workload: str, index: int) -> str:
    if workload != "mixed":
        return workload
    return MIXED_SCENARIOS[index % len(MIXED_SCENARIOS)]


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


def _arrival_offsets_ms(
    count: int,
    request_rate: float,
    seed: int,
    *,
    profile_id: str = "poisson",
    scales: list[float] | None = None,
) -> list[float]:
    if request_rate <= 0:
        raise ValueError("request_rate must be positive")
    profile = ARRIVAL_PROFILES.get(profile_id)
    if profile is None:
        raise ValueError(f"unsupported arrival profile: {profile_id}")
    if profile["type"] == "fixed":
        interval_ms = 1000.0 / request_rate
        delays_ms = [interval_ms] * count
    else:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - runtime dependency of vLLM
            raise RuntimeError(
                "numpy is required to reproduce vLLM arrival schedules"
            ) from exc
        rng = np.random.RandomState(seed)
        burstiness = float(profile["burstiness"])
        delays_ms = [
            float(value) * 1000.0
            for value in rng.gamma(
                shape=burstiness,
                scale=1.0 / (request_rate * burstiness),
                size=count,
            )
        ]
    if scales is not None:
        if len(scales) != count or any(
            not math.isfinite(scale) or scale <= 0 for scale in scales
        ):
            raise ValueError("arrival scales must be finite, positive and complete")
        if profile_id != "low_pressure":
            delays_ms = [
                delay_ms * scale
                for delay_ms, scale in zip(delays_ms, scales, strict=True)
            ]
    total_ms = sum(delays_ms)
    target_total_ms = count * 1000.0 / request_rate
    if total_ms <= 0:
        raise ValueError("arrival schedule has no positive duration")
    factor = target_total_ms / total_ms
    offsets: list[float] = []
    elapsed_ms = 0.0
    for delay_ms in delays_ms:
        elapsed_ms += delay_ms * factor
        offsets.append(round(elapsed_ms, 6))
    return offsets


def _arrival_profile_identity(
    requests: list[TraceRequest],
    *,
    profile_id: str,
    request_rate: float,
    seed: int,
    schedule_model: str = "uniform",
) -> dict[str, Any]:
    profile = ARRIVAL_PROFILES.get(profile_id)
    if profile is None:
        raise ValueError(f"unsupported arrival profile: {profile_id}")
    offsets = [request.arrival_offset_ms for request in requests]
    if schedule_model not in {"uniform", "scenario-state-v1"}:
        raise ValueError(f"unsupported arrival schedule model: {schedule_model}")
    scales = (
        [request.arrival_scale for request in requests]
        if schedule_model == "scenario-state-v1"
        else None
    )
    expected = _arrival_offsets_ms(
        len(requests),
        request_rate,
        seed,
        profile_id=profile_id,
        scales=scales,
    )
    if offsets != expected:
        raise ValueError("trace arrival offsets do not match the declared arrival profile")
    offsets_payload = json.dumps(
        offsets, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result = {
        "id": profile_id,
        "type": profile["type"],
        "request_rate": request_rate,
        "burstiness": profile["burstiness"],
        "seed": seed,
        "offsets_sha256": hashlib.sha256(offsets_payload).hexdigest(),
    }
    if schedule_model != "uniform":
        scale_payload = json.dumps(
            scales, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        result.update(
            {
                "schedule_model": schedule_model,
                "arrival_scales_sha256": hashlib.sha256(scale_payload).hexdigest(),
                "shaping_applied": profile_id != "low_pressure",
            }
        )
    return result


def _arrival_segments(requests: list[TraceRequest]) -> list[dict[str, Any]]:
    """Describe contiguous scenario/phase rate-shaping segments in request order."""
    segments: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        identity = (
            request.phase,
            request.scenario,
            request.pressure_epoch,
            request.arrival_scale,
        )
        if segments and segments[-1]["identity"] == identity:
            segments[-1]["end_index_exclusive"] = index + 1
            continue
        segments.append(
            {
                "identity": identity,
                "phase": request.phase,
                "scenario": request.scenario,
                "pressure_epoch": request.pressure_epoch,
                "arrival_scale": request.arrival_scale,
                "start_index": index,
                "end_index_exclusive": index + 1,
            }
        )
    for segment in segments:
        segment.pop("identity")
    return segments


def validate_v2_arrival_manifest(manifest: dict[str, Any]) -> None:
    """Require replay labels to describe the same immutable v2 schedule."""
    arrival_profile = manifest.get("arrival_profile")
    arrival_process = manifest.get("arrival_process")
    if not isinstance(arrival_profile, dict):
        raise ValueError("formal trace v2 manifest lacks arrival profile identity")
    if not isinstance(arrival_process, dict):
        raise ValueError("formal trace v2 manifest lacks arrival process identity")
    try:
        profile_rate = float(arrival_profile["request_rate"])
        process_rate = float(arrival_process["request_rate"])
        profile_burstiness = float(arrival_profile["burstiness"])
        process_burstiness = float(arrival_process["burstiness"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("formal trace v2 arrival process identity is invalid") from exc
    if not all(
        math.isfinite(value) and value > 0
        for value in (
            profile_rate,
            process_rate,
            profile_burstiness,
            process_burstiness,
        )
    ):
        raise ValueError("formal trace v2 arrival process values must be positive")
    if (
        str(arrival_process.get("type", ""))
        != str(arrival_profile.get("type", ""))
        or process_rate != profile_rate
        or process_burstiness != profile_burstiness
        or str(arrival_process.get("profile_id", ""))
        != str(arrival_profile.get("id", ""))
        or str(arrival_process.get("schedule_model", "uniform"))
        != str(arrival_profile.get("schedule_model", "uniform"))
    ):
        raise ValueError(
            "formal trace v2 arrival process disagrees with arrival profile"
        )


def _tokenizer_identity(tokenizer: TokenizerLike) -> dict[str, Any]:
    return {
        "name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
        "class": type(tokenizer).__name__,
        "vocab_size": getattr(tokenizer, "vocab_size", None),
    }


def _formal_mixed_layout() -> list[tuple[str, str, str, str, str, str]]:
    """Return the fixed 5-scenario x 4-phase x 4-role formal composition."""
    layout: list[tuple[str, str, str, str, str, str]] = []
    for phase in PHASES:
        for scenario in MIXED_SCENARIOS:
            # Tenant 0 owns A (cold/learn); tenant 1 owns B (shift/adapt).
            # This makes cross-tenant content identity impossible while leaving
            # each request-scoped pair and reuse observation tenant-local.
            tenant = (
                "tenant-0"
                if scenario == "multi_tenant" and phase in {"cold_start", "learn"}
                else "tenant-1" if scenario == "multi_tenant" else "shared"
            )
            primary_label = "a" if phase in {"cold_start", "learn"} else "b"

            def group(label: str, owner: str = tenant) -> str:
                base = f"{scenario}-{label}"
                return f"{base}-{owner}" if scenario == "multi_tenant" else base

            primary = group(primary_label)
            control_tenant = tenant
            if phase == "adapt" and scenario != "multi_tenant":
                # A deliberately controlled return to the pre-shift hot set.
                control = group("a")
            elif phase == "adapt" and scenario == "multi_tenant":
                # The return remains in tenant 0, which was the only owner of
                # A. The primary B observations stay tenant 1, so this cannot
                # turn a cross-tenant compatibility mistake into a "hit".
                control_tenant = "tenant-0"
                control = group("a", control_tenant)
            else:
                control = group(f"{phase}-control")
            # Put the role discriminator first: a short suffix must still
            # distinguish the exact pair from its same-prefix different tail.
            query_base = f"{phase}-{scenario}"
            layout.extend(
                [
                    (
                        phase,
                        scenario,
                        primary,
                        tenant,
                        "validation_first",
                        f"exact-{query_base}",
                    ),
                    (
                        phase,
                        scenario,
                        primary,
                        tenant,
                        "validation_repeat",
                        f"exact-{query_base}",
                    ),
                    (
                        phase,
                        scenario,
                        primary,
                        tenant,
                        "shared_tail",
                        f"shared-tail-{query_base}",
                    ),
                    (
                        phase,
                        scenario,
                        control,
                        control_tenant,
                        "phase_control",
                        f"control-{query_base}",
                    ),
                ]
            )
    return layout


def _formal_v2_layout() -> list[tuple[str, str, str, str, str, str]]:
    """Return the fixed 6-scenario x 5-phase x 16-role v2 composition."""
    layout: list[tuple[str, str, str, str, str, str]] = []
    primary_roles = FORMAL_V2_ROLES[:8]
    warm_roles = FORMAL_V2_ROLES[8:10]
    competing_roles = FORMAL_V2_ROLES[10:12]
    noise_roles = FORMAL_V2_ROLES[12:14]
    primary_by_phase = {
        "cold_start": "a",
        "learn": "a",
        "shift": "b",
        "adapt": "b",
        "recall": "a",
    }
    warm_by_phase = {
        "cold_start": "warm-a",
        "learn": "warm-a",
        "shift": "a",
        "adapt": "a",
        "recall": "b",
    }
    recall_by_phase = {
        "cold_start": "cold-recall-control",
        "learn": "a",
        "shift": "a",
        "adapt": "a",
        "recall": "b",
    }

    for phase in FORMAL_V2_PHASES:
        for scenario in FORMAL_V2_SCENARIOS:
            primary_label = primary_by_phase[phase]
            default_tenant = (
                "tenant-0"
                if scenario == "multi_tenant" and primary_label == "a"
                else "tenant-1" if scenario == "multi_tenant" else "shared"
            )

            def tenant_for(label: str) -> str:
                if scenario != "multi_tenant":
                    return "shared"
                if label in {"a", "warm-a"}:
                    return "tenant-0"
                if label in {"b", "warm-b"}:
                    return "tenant-1"
                return default_tenant

            def group(label: str) -> tuple[str, str]:
                tenant = tenant_for(label)
                base = f"{scenario}-{label}"
                if scenario == "multi_tenant":
                    base = f"{base}-{tenant}"
                return base, tenant

            primary_group, primary_tenant = group(primary_label)
            warm_group, warm_tenant = group(warm_by_phase[phase])
            competing_group, competing_tenant = group(f"competing-{phase}")
            control_group, control_tenant = group(f"control-{phase}")
            recall_group, recall_tenant = group(recall_by_phase[phase])

            exact_query = f"exact-{phase}-{scenario}"
            for role in primary_roles:
                query = (
                    exact_query
                    if role in {"validation_first", "validation_repeat"}
                    else f"{role}-{phase}-{scenario}"
                )
                layout.append(
                    (phase, scenario, primary_group, primary_tenant, role, query)
                )
            for role in warm_roles:
                layout.append(
                    (
                        phase,
                        scenario,
                        warm_group,
                        warm_tenant,
                        role,
                        f"{role}-{phase}-{scenario}",
                    )
                )
            for role in competing_roles:
                layout.append(
                    (
                        phase,
                        scenario,
                        competing_group,
                        competing_tenant,
                        role,
                        f"{role}-{phase}-{scenario}",
                    )
                )
            for role in noise_roles:
                noise_group, noise_tenant = group(f"{role}-{phase}")
                layout.append(
                    (
                        phase,
                        scenario,
                        noise_group,
                        noise_tenant,
                        role,
                        f"{role}-{phase}-{scenario}",
                    )
                )
            layout.extend(
                [
                    (
                        phase,
                        scenario,
                        control_group,
                        control_tenant,
                        "phase_control",
                        f"phase-control-{phase}-{scenario}",
                    ),
                    (
                        phase,
                        scenario,
                        recall_group,
                        recall_tenant,
                        "recall_probe",
                        f"recall-probe-{phase}-{scenario}",
                    ),
                ]
            )
    if len(layout) != FORMAL_V2_REQUEST_COUNT:
        raise AssertionError("formal v2 trace layout has an invalid request count")
    return layout


def _v3_group_identity(
    scenario: str,
    label: str,
) -> tuple[str, str, str, str, str]:
    """Resolve content, owner and hierarchy identities for one v3 state."""
    if scenario == "conversation":
        session_label, state = label.split(":", 1)
        session = f"conversation-{session_label}"
        if state.startswith("turn-"):
            turn = int(state.split("-", 1)[1])
            parent = (
                ""
                if turn <= 1
                else f"{session}-turn-{turn - 1}"
            )
        else:
            parent = ""
        return (
            f"conversation-{session_label}-{state}",
            "shared",
            session,
            session,
            parent,
        )
    if scenario == "multi_tenant":
        tenant_label, state = label.split(":", 1)
        tenant = f"tenant-{tenant_label[1:]}"
        return (
            f"multi_tenant-{tenant}-{state}",
            tenant,
            f"{tenant}-session",
            "multi_tenant-platform",
            f"{tenant}-private",
        )
    if scenario == "rag":
        document_label = (
            "doc-a"
            if label.startswith("doc-a")
            else "doc-b"
            if label.startswith("doc-b")
            else label
        )
        family = (
            "rag-retrieval-corpus"
            if document_label in {"doc-a", "doc-b"}
            else f"rag-{document_label}"
        )
        return (
            f"rag-{label}",
            "shared",
            "rag-query-stream",
            family,
            f"rag-{document_label}-document",
        )
    if scenario == "agent":
        parent_by_label = {
            "system-baseline": "agent-system-root",
            "plan-root": "agent-system-root",
            "search-branch": "agent-plan-root",
            "search-success": "agent-plan-root",
            "search-failed": "agent-plan-root",
            "search-failed-retry": "agent-search-failed",
            "deploy-branch": "agent-plan-root",
            "deploy-failed": "agent-plan-root",
            "deploy-failed-retry": "agent-deploy-failed",
        }
        parent = parent_by_label.get(label, "agent-plan-root")
        return (
            f"agent-{label}",
            "shared",
            "agent-run-0",
            "agent-shared-system",
            parent,
        )
    if scenario == "code_scan":
        directory = label.split("/", 1)[0]
        return (
            f"code_scan-{label.replace('/', '-')}",
            "shared",
            "repository-alpha-scan",
            "code_scan-repository-alpha",
            f"code_scan-repository-alpha-{directory}",
        )
    if scenario == "cold_hot_migration":
        family_label = (
            "set-a"
            if label.startswith("set-a")
            else "set-b"
            if label.startswith("set-b")
            else label
        )
        return (
            f"cold_hot_migration-{label}",
            "shared",
            "migration-stream",
            f"cold_hot_migration-{family_label}",
            f"cold_hot_migration-{family_label}-working-set",
        )
    raise ValueError(f"unsupported formal v3 scenario: {scenario}")


def _v3_phase_labels(scenario: str, phase: str) -> dict[str, str]:
    """Return scenario-specific working-set states instead of one A/B template."""
    states: dict[str, dict[str, tuple[str, str, str, str, str]]] = {
        "rag": {
            "primary": ("doc-a", "doc-a", "doc-b", "doc-b", "doc-a"),
            "warm": (
                "doc-a-neighbor",
                "doc-a-neighbor",
                "doc-a",
                "doc-a",
                "doc-b",
            ),
            "recall": ("cold-control", "doc-a", "doc-a", "doc-a", "doc-b"),
            "competing": (
                "trend-cold",
                "trend-learn",
                "doc-b-neighbor",
                "trend-adapt",
                "trend-recall",
            ),
            "control": (
                "control-cold",
                "control-learn",
                "control-shift",
                "control-adapt",
                "control-recall",
            ),
        },
        "conversation": {
            "primary": (
                "s0:turn-1",
                "s0:turn-2",
                "s1:turn-1",
                "s1:turn-2",
                "s0:turn-3",
            ),
            "warm": (
                "s0:turn-2",
                "s0:turn-3",
                "s1:turn-2",
                "s1:turn-3",
                "s0:turn-2",
            ),
            "recall": (
                "s2:cold-control",
                "s0:turn-1",
                "s0:turn-2",
                "s0:turn-2",
                "s1:turn-2",
            ),
            "competing": (
                "s2:interrupt-cold",
                "s2:interrupt-learn",
                "s0:paused-session",
                "s2:interrupt-adapt",
                "s1:paused-session",
            ),
            "control": (
                "s3:control-cold",
                "s3:control-learn",
                "s3:control-shift",
                "s3:control-adapt",
                "s3:control-recall",
            ),
        },
        "agent": {
            "primary": (
                "plan-root",
                "search-failed",
                "deploy-branch",
                "deploy-failed",
                "plan-root",
            ),
            "warm": (
                "system-baseline",
                "search-failed-retry",
                "plan-root",
                "deploy-failed-retry",
                "deploy-branch",
            ),
            "recall": (
                "control-cold",
                "plan-root",
                "search-failed-retry",
                "search-failed-retry",
                "deploy-branch",
            ),
            "competing": (
                "lookup-noise",
                "test-output",
                "search-branch",
                "deploy-output",
                "inspection-output",
            ),
            "control": (
                "control-cold",
                "control-learn",
                "control-shift",
                "control-adapt",
                "control-recall",
            ),
        },
        "code_scan": {
            "primary": (
                "core/scheduler",
                "core/storage",
                "tests/recovery",
                "core/metrics",
                "core/scheduler",
            ),
            "warm": (
                "core/config",
                "core/scheduler",
                "tests/fixtures",
                "core/storage",
                "core/metrics",
            ),
            "recall": (
                "docs/control-cold",
                "core/scheduler",
                "core/storage",
                "core/scheduler",
                "tests/recovery",
            ),
            "competing": (
                "vendor/scan-cold",
                "api/handlers",
                "docs/generated",
                "tests/bulk-scan",
                "api/handlers",
            ),
            "control": (
                "docs/control-cold",
                "docs/control-learn",
                "docs/control-shift",
                "docs/control-adapt",
                "docs/control-recall",
            ),
        },
        "multi_tenant": {
            "primary": (
                "t0:hot-a",
                "t0:hot-a",
                "t1:hot-b",
                "t1:hot-b",
                "t0:hot-a",
            ),
            "warm": (
                "t1:warm",
                "t2:warm",
                "t0:warm",
                "t2:warm",
                "t1:hot-b",
            ),
            "recall": (
                "t2:cold-control",
                "t0:hot-a",
                "t0:hot-a",
                "t0:hot-a",
                "t1:hot-b",
            ),
            "competing": (
                "t1:burst-cold",
                "t2:burst-learn",
                "t1:burst-shift",
                "t0:burst-adapt",
                "t2:burst-recall",
            ),
            "control": (
                "t2:control-cold",
                "t1:control-learn",
                "t2:control-shift",
                "t0:control-adapt",
                "t2:control-recall",
            ),
        },
        "cold_hot_migration": {
            "primary": ("set-a", "set-a", "set-b", "set-b", "set-a"),
            "warm": (
                "set-a-neighbor",
                "set-a-neighbor",
                "set-a",
                "set-a",
                "set-b",
            ),
            "recall": ("cold-control", "set-a", "set-a", "set-a", "set-b"),
            "competing": (
                "scan-cold",
                "scan-learn",
                "set-b-neighbor",
                "scan-adapt",
                "scan-recall",
            ),
            "control": (
                "control-cold",
                "control-learn",
                "control-shift",
                "control-adapt",
                "control-recall",
            ),
        },
    }
    phase_index = FORMAL_V3_PHASES.index(phase)
    return {
        category: labels[phase_index]
        for category, labels in states[scenario].items()
    }


def _v3_mechanism_role(scenario: str, category: str, phase: str) -> str:
    roles = {
        "rag": {
            "primary": "hot_document_query",
            "warm": "similar_document_query",
            "competing": "trending_document_interference",
            "noise": "one_off_document_noise",
            "control": "unrelated_document_control",
            "recall": "displaced_document_recall",
        },
        "conversation": {
            "primary": "active_session_turn",
            "warm": "earlier_turn_revisit",
            "competing": "other_session_interference",
            "noise": "isolated_one_off_session",
            "control": "session_isolation_control",
            "recall": "old_turn_reactivation",
        },
        "agent": {
            "primary": "active_tool_branch",
            "warm": "sibling_tool_branch",
            "competing": "tool_output_interference",
            "noise": "one_off_tool_result",
            "control": "independent_plan_control",
            "recall": "branch_regression",
        },
        "code_scan": {
            "primary": "active_file_scan",
            "warm": "directory_locality",
            "competing": "scan_order_interference",
            "noise": "generated_file_noise",
            "control": "independent_directory_control",
            "recall": "cross_file_dependency_revisit",
        },
        "multi_tenant": {
            "primary": "hot_tenant_request",
            "warm": "fairness_probe",
            "competing": "tenant_burst_interference",
            "noise": "cold_tenant_one_off",
            "control": "tenant_isolation_control",
            "recall": "cold_tenant_reactivation",
        },
        "cold_hot_migration": {
            "primary": "active_working_set",
            "warm": "previous_working_set_probe",
            "competing": "capacity_scan_interference",
            "noise": "one_off_cold_scan",
            "control": "migration_control",
            "recall": "old_hot_set_recall",
        },
    }
    return f"{roles[scenario][category]}:{phase}"


def _formal_v3_layout() -> list[_ScenarioLayoutEntry]:
    """Build six independent scenario state machines with one fixed outer shape."""
    layout: list[_ScenarioLayoutEntry] = []
    role_categories = {
        **{role: "primary" for role in FORMAL_V3_ROLES[:8]},
        **{role: "warm" for role in FORMAL_V3_ROLES[8:10]},
        **{role: "competing" for role in FORMAL_V3_ROLES[10:12]},
        **{role: "noise" for role in FORMAL_V3_ROLES[12:14]},
        "phase_control": "control",
        "recall_probe": "recall",
    }
    phase_pressure = {
        "cold_start": "guardrail",
        "learn": "evidence_building",
        "shift": "working_set_pressure",
        "adapt": "working_set_pressure",
        "recall": "migration_recall",
    }
    migration_arrival_scale = {
        "cold_start": 1.60,
        "learn": 0.90,
        "shift": 0.35,
        "adapt": 0.55,
        "recall": 1.10,
    }
    for phase in FORMAL_V3_PHASES:
        for scenario in FORMAL_V3_SCENARIOS:
            labels = _v3_phase_labels(scenario, phase)
            for role in FORMAL_V3_ROLES:
                category = role_categories[role]
                if category == "noise":
                    if scenario == "conversation":
                        label = f"s-noise-{phase}-{role}:one-off"
                    elif scenario == "multi_tenant":
                        label = f"t{0 if role.endswith('1') else 2}:noise-{phase}-{role}"
                    else:
                        label = f"noise-{phase}-{role}"
                else:
                    label = labels[category]
                group, tenant, session, family, parent = _v3_group_identity(
                    scenario, label
                )
                query_label = (
                    f"exact-{phase}-{scenario}"
                    if role in {"validation_first", "validation_repeat"}
                    else f"{role}-{phase}-{scenario}"
                )
                reuse_intent = (
                    "seed"
                    if role == "validation_first"
                    else "exact_repeat"
                    if role == "validation_repeat"
                    else "variant"
                    if role.startswith("shared_tail")
                    else "hot_repeat"
                    if role.startswith("hot_reuse")
                    else "warm_interference"
                    if category == "warm"
                    else "competing_interference"
                    if category == "competing"
                    else "noise"
                    if category == "noise"
                    else "control"
                    if category == "control"
                    else "seed_control"
                    if phase == "cold_start"
                    else "recall_probe"
                )
                layout.append(
                    _ScenarioLayoutEntry(
                        phase=phase,
                        scenario=scenario,
                        prefix_group=group,
                        tenant_id=tenant,
                        session_id=session,
                        workload_role=role,
                        query_label=query_label,
                        mechanism_role=_v3_mechanism_role(
                            scenario, category, phase
                        ),
                        prefix_family=family,
                        parent_prefix_group=parent,
                        interference_class=category,
                        pressure_class=phase_pressure[phase],
                        arrival_scale=(
                            migration_arrival_scale[phase]
                            if scenario == "cold_hot_migration"
                            else 1.0
                        ),
                        state_id=f"{scenario}:{phase}:{category}:{label}",
                        reuse_intent=reuse_intent,
                        sharing_scope=(
                            "public_parent_private_member"
                            if scenario == "multi_tenant"
                            else "session_private"
                            if scenario == "conversation"
                            else "content_shared"
                        ),
                        pressure_epoch=f"{phase}:epoch",
                    )
                )
    if len(layout) != FORMAL_V3_REQUEST_COUNT:
        raise AssertionError("formal v3 trace layout has an invalid request count")
    return layout


def _policy_heldout_v3_layout() -> list[_ScenarioLayoutEntry]:
    """Rotate scenarios by phase without changing the role order inside a cell."""
    canonical = _formal_v3_layout()
    entries_by_cell: dict[tuple[str, str], list[_ScenarioLayoutEntry]] = defaultdict(
        list
    )
    for entry in canonical:
        entries_by_cell[(entry.phase, entry.scenario)].append(entry)

    layout: list[_ScenarioLayoutEntry] = []
    for phase, offset in POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS.items():
        scenario_order = FORMAL_V3_SCENARIOS[offset:] + FORMAL_V3_SCENARIOS[:offset]
        for scenario in scenario_order:
            entries = entries_by_cell[(phase, scenario)]
            if [entry.workload_role for entry in entries] != list(FORMAL_V3_ROLES):
                raise AssertionError(
                    "canonical v3 layout has an invalid scenario/phase role order"
                )
            layout.extend(entries)
    if len(layout) != FORMAL_V3_REQUEST_COUNT:
        raise AssertionError("policy held-out v3 trace layout has an invalid request count")
    return layout


def _fit_hierarchical_prefix(
    tokenizer: TokenizerLike,
    adapter: TraceContentAdapter,
    entry: _ScenarioLayoutEntry,
    target_tokens: int,
) -> tuple[str, int]:
    """Materialize shared family and parent prefixes before exact member content."""
    if entry.scenario == "conversation" and "-turn-" in entry.prefix_group:
        turn = int(entry.prefix_group.rsplit("-turn-", 1)[1])
        root_target = max(1, int(target_tokens * 0.30))
        text, token_count = _fit_text(
            tokenizer,
            adapter.prefix_seed(entry.scenario, f"session-root {entry.prefix_family}"),
            root_target,
        )
        turn_targets = {
            1: max(root_target + 1, int(target_tokens * 0.46)),
            2: max(root_target + 2, int(target_tokens * 0.70)),
            3: target_tokens,
        }
        for turn_index in range(1, min(turn, 3) + 1):
            layer_target = turn_targets[turn_index]
            tail, token_count = _fit_suffix_to_prompt(
                tokenizer,
                text,
                adapter.prefix_seed(
                    entry.scenario,
                    f"session-turn {entry.prefix_family} turn-{turn_index}",
                ),
                layer_target,
            )
            text += tail
        return text, token_count
    if entry.scenario == "agent":
        family_target = max(1, int(target_tokens * 0.30))
        plan_target = max(family_target + 1, int(target_tokens * 0.46))
        branch_target = max(plan_target + 1, int(target_tokens * 0.70))
        family_text, _ = _fit_text(
            tokenizer,
            adapter.prefix_seed(
                entry.scenario, f"shared-family {entry.prefix_family}"
            ),
            family_target,
        )

        def extend(base: str, group: str, limit: int) -> tuple[str, int]:
            tail, count = _fit_suffix_to_prompt(
                tokenizer,
                base,
                adapter.prefix_seed(entry.scenario, f"exact-member {group}"),
                limit,
            )
            return base + tail, count

        plan_text, plan_tokens = extend(family_text, "agent-plan-root", plan_target)
        if entry.prefix_group in {"agent-system-baseline", "agent-plan-root"}:
            if entry.prefix_group == "agent-plan-root":
                return plan_text, plan_tokens
            return extend(
                family_text,
                entry.prefix_group,
                plan_target,
            )
        failed_parent_by_retry = {
            "agent-search-failed-retry": "agent-search-failed",
            "agent-deploy-failed-retry": "agent-deploy-failed",
        }
        failed_parent = failed_parent_by_retry.get(entry.prefix_group)
        if failed_parent is not None:
            failed_text, failed_tokens = extend(
                plan_text,
                failed_parent,
                branch_target,
            )
            if failed_tokens != branch_target:
                raise ValueError("unable to fit agent failure prefix exactly")
            return extend(failed_text, entry.prefix_group, target_tokens)
        return extend(
            plan_text,
            entry.prefix_group,
            branch_target,
        )
    family_target = max(1, int(target_tokens * 0.35))
    parent_target = max(family_target + 1, int(target_tokens * 0.68))
    family_seed = adapter.prefix_seed(
        entry.scenario, f"shared-family {entry.prefix_family}"
    )
    family_text, _ = _fit_text(tokenizer, family_seed, family_target)
    parent_seed = adapter.prefix_seed(
        entry.scenario, f"parent-scope {entry.parent_prefix_group}"
    )
    parent_tail, parent_tokens = _fit_suffix_to_prompt(
        tokenizer,
        family_text,
        parent_seed,
        parent_target,
    )
    parent_text = family_text + parent_tail
    member_seed = adapter.prefix_seed(
        entry.scenario, f"exact-member {entry.prefix_group}"
    )
    member_tail, prompt_tokens = _fit_suffix_to_prompt(
        tokenizer,
        parent_text,
        member_seed,
        target_tokens,
    )
    if parent_tokens != parent_target or prompt_tokens != target_tokens:
        raise ValueError("unable to fit formal v3 hierarchical prefix exactly")
    return parent_text + member_tail, prompt_tokens


def _annotate_v3_eligible_reuse(
    tokenizer: TokenizerLike,
    requests: list[TraceRequest],
) -> None:
    """Bind each row to the best earlier token-prefix source without predicting hits."""
    previous: list[tuple[TraceRequest, list[int]]] = []
    for request in requests:
        current_tokens = _token_ids(tokenizer, request.prompt)
        best_source: TraceRequest | None = None
        best_lcp: list[int] = []
        for candidate, candidate_tokens in previous:
            if candidate.prefix_family != request.prefix_family:
                continue
            lcp = _token_lcp([candidate_tokens, current_tokens])
            if len(lcp) > len(best_lcp):
                best_source = candidate
                best_lcp = lcp
        request.eligible_reuse_tokens = len(best_lcp)
        request.reuse_source_request_id = (
            best_source.request_id if best_source is not None and best_lcp else ""
        )
        request.reuse_lcp_token_ids_sha256 = (
            _token_ids_sha256(best_lcp) if best_lcp else ""
        )
        request.expected_reuse_class = (
            "shared_prefix" if best_lcp else "cold"
        )
        previous.append((request, current_tokens))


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
    trace_version: str = "v1",
    arrival_profile: str = "poisson",
    content_adapter: TraceContentAdapter | None = None,
    layout_variant: str = LAYOUT_VARIANT_CANONICAL,
) -> list[TraceRequest]:
    """Generate one deterministic, phase-labelled request trace."""
    if trace_version not in {"v1", "v2", "v3"}:
        raise ValueError(f"unsupported trace version: {trace_version}")
    _validate_layout_variant(trace_version, layout_variant)
    supported_scenarios = set(SCENARIOS) | {"cold_hot_migration"}
    if scenario not in supported_scenarios:
        raise ValueError(f"unsupported scenario: {scenario}")
    if trace_version == "v2" and scenario != "mixed":
        raise ValueError("formal trace v2 must use the mixed workload scenario")
    if trace_version == "v2" and request_count != FORMAL_V2_REQUEST_COUNT:
        raise ValueError(
            f"formal trace v2 requires {FORMAL_V2_REQUEST_COUNT} requests, "
            f"got {request_count}"
        )
    if trace_version == "v3" and scenario != "mixed":
        raise ValueError("scenario-specific trace v3 must use the mixed workload scenario")
    if trace_version == "v3" and request_count != FORMAL_V3_REQUEST_COUNT:
        raise ValueError(
            f"scenario-specific trace v3 requires {FORMAL_V3_REQUEST_COUNT} requests, "
            f"got {request_count}"
        )
    minimum_phases = (
        FORMAL_V3_PHASES
        if trace_version == "v3"
        else FORMAL_V2_PHASES
        if trace_version == "v2"
        else PHASES
    )
    if request_count < len(minimum_phases) * 2:
        raise ValueError("request_count must provide at least two requests per phase")
    if not 0 < suffix_len < context_len:
        raise ValueError("suffix_len must be positive and smaller than context_len")
    if output_len <= 0:
        raise ValueError("output_len must be positive")
    if layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1:
        actual_generation = {
            "request_count": request_count,
            "context_len": context_len,
            "suffix_len": suffix_len,
            "output_len": output_len,
            "arrival_profile": arrival_profile,
            "request_rate": float(request_rate),
            "seed": seed,
        }
        if actual_generation != POLICY_HELDOUT_GENERATION:
            raise ValueError(
                "policy-heldout-v1 generation parameters are frozen: "
                f"{POLICY_HELDOUT_GENERATION}"
            )

    adapter = content_adapter or SyntheticEngineeringContentAdapter()
    if layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1:
        if type(adapter) is not SyntheticEngineeringContentAdapter:
            raise ValueError(
                "policy-heldout-v1 requires the frozen synthetic content adapter"
            )
        adapter = _SaltedTraceContentAdapter(adapter, POLICY_HELDOUT_CONTENT_SALT)
    if trace_version == "v3":
        layout: list[
            _ScenarioLayoutEntry | tuple[str, str, str, str, str, str]
        ] = (
            _policy_heldout_v3_layout()
            if layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1
            else _formal_v3_layout()
        )
    elif trace_version == "v2":
        layout = _formal_v2_layout()
    elif scenario == "mixed" and request_count == FORMAL_MIXED_REQUEST_COUNT:
        layout = _formal_mixed_layout()
    else:
        layout = []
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
            layout.append(
                (
                    phase,
                    actual_scenario,
                    group,
                    tenant,
                    "legacy",
                    str(index % 2),
                )
            )
    if len(layout) != request_count:
        raise AssertionError("trace layout length does not match request_count")

    prefix_target = context_len - suffix_len
    arrival_scales = (
        [entry.arrival_scale for entry in layout if isinstance(entry, _ScenarioLayoutEntry)]
        if trace_version == "v3"
        else None
    )
    offsets = _arrival_offsets_ms(
        request_count,
        request_rate,
        seed,
        profile_id=arrival_profile,
        scales=arrival_scales,
    )
    prefix_cache: dict[tuple[str, str], tuple[str, int]] = {}
    seen_groups: Counter[str] = Counter()
    seen_sessions: Counter[str] = Counter()
    requests: list[TraceRequest] = []

    for index, layout_entry in enumerate(layout):
        if isinstance(layout_entry, _ScenarioLayoutEntry):
            phase = layout_entry.phase
            actual_scenario = layout_entry.scenario
            group = layout_entry.prefix_group
            tenant = layout_entry.tenant_id
            session = layout_entry.session_id
            workload_role = layout_entry.workload_role
            query_label = layout_entry.query_label
        else:
            (
                phase,
                actual_scenario,
                group,
                tenant,
                workload_role,
                query_label,
            ) = layout_entry
            session = f"{tenant}-{group}"
        prefix_key = (actual_scenario, group)
        if prefix_key not in prefix_cache:
            if isinstance(layout_entry, _ScenarioLayoutEntry):
                prefix_cache[prefix_key] = _fit_hierarchical_prefix(
                    tokenizer,
                    adapter,
                    layout_entry,
                    prefix_target,
                )
            else:
                source = adapter.prefix_seed(actual_scenario, group)
                prefix_cache[prefix_key] = _fit_text(
                    tokenizer, source, prefix_target
                )
        prefix, prefix_tokens = prefix_cache[prefix_key]

        # Repeating two query tails per prefix creates exact-output validation
        # pairs while retaining shared-prefix reuse across different tails.
        suffix_seed = adapter.query_seed(actual_scenario, query_label)
        if trace_version in {"v2", "v3"}:
            # Put the discriminator before scenario prose so short suffixes
            # cannot collapse distinct workload roles into accidental repeats.
            suffix_seed = f"{query_label}. {suffix_seed}"
        suffix, prompt_tokens = _fit_suffix_to_prompt(
            tokenizer,
            prefix,
            suffix_seed,
            context_len,
        )
        prompt = prefix + suffix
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
        seen_sessions[session] += 1
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        requests.append(
            TraceRequest(
                request_id=f"trace-{index:05d}",
                scenario=actual_scenario,
                phase=phase,
                arrival_offset_ms=offsets[index],
                tenant_id=tenant,
                session_id=session,
                turn_index=(
                    seen_sessions[session] - 1
                    if trace_version == "v3"
                    else seen_groups[group] - 1
                ),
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
                workload_role=workload_role,
                prefix_sha256=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                prefix_text=prefix,
                scenario_mechanism=(
                    FORMAL_V3_MECHANISMS[actual_scenario]
                    if trace_version == "v3"
                    else "legacy"
                ),
                mechanism_role=(
                    layout_entry.mechanism_role
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "legacy"
                ),
                prefix_family=(
                    layout_entry.prefix_family
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else ""
                ),
                parent_prefix_group=(
                    layout_entry.parent_prefix_group
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else ""
                ),
                interference_class=(
                    layout_entry.interference_class
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "none"
                ),
                pressure_class=(
                    layout_entry.pressure_class
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "guardrail"
                ),
                arrival_scale=(
                    layout_entry.arrival_scale
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else 1.0
                ),
                state_id=(
                    layout_entry.state_id
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "legacy"
                ),
                reuse_intent=(
                    layout_entry.reuse_intent
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "legacy"
                ),
                sharing_scope=(
                    layout_entry.sharing_scope
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "private"
                ),
                pressure_epoch=(
                    layout_entry.pressure_epoch
                    if isinstance(layout_entry, _ScenarioLayoutEntry)
                    else "legacy"
                ),
            )
        )

    _reconcile_prefix_token_accounting(tokenizer, requests)
    if trace_version == "v3":
        _annotate_v3_eligible_reuse(tokenizer, requests)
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


def _trace_field(request: TraceRequest | dict[str, Any], field: str) -> Any:
    return request[field] if isinstance(request, dict) else getattr(request, field)


def _trace_has_field(request: TraceRequest | dict[str, Any], field: str) -> bool:
    return field in request if isinstance(request, dict) else hasattr(request, field)


def formal_mixed_coverage(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    require_prefix_catalog: bool = False,
) -> dict[str, Any]:
    """Describe whether a trace satisfies the fixed formal mixed-workload contract.

    The function intentionally returns serializable evidence even for an invalid
    diagnostic trace. ``validate_formal_mixed_trace`` turns its errors into a
    hard gate for non-diagnostic benchmark runs.
    """
    errors: list[str] = []
    if len(requests) != FORMAL_MIXED_REQUEST_COUNT:
        errors.append(
            "formal mixed trace requires "
            f"{FORMAL_MIXED_REQUEST_COUNT} requests, got {len(requests)}"
        )

    required_fields = (
        "request_id",
        "phase",
        "scenario",
        "workload_role",
        "tenant_id",
        "prefix_group",
        "validation_group",
        "validation_role",
        "prompt",
        "prefix_sha256",
    )
    coverable_requests: list[TraceRequest | dict[str, Any]] = []
    for index, request in enumerate(requests):
        missing = [field for field in required_fields if not _trace_has_field(request, field)]
        if missing:
            request_id = (
                _trace_field(request, "request_id")
                if _trace_has_field(request, "request_id")
                else f"index-{index}"
            )
            errors.append(
                f"formal mixed request {request_id} lacks required fields: {', '.join(missing)}"
            )
            continue
        coverable_requests.append(request)

    cells: dict[tuple[str, str], list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    role_counts: Counter[str] = Counter()
    tenant_counts: Counter[str] = Counter()
    prefix_tenants: dict[str, set[str]] = defaultdict(set)
    validation_tenants: dict[str, set[str]] = defaultdict(set)
    validation_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    prefix_hashes: dict[str, set[str]] = defaultdict(set)
    for request in coverable_requests:
        phase = str(_trace_field(request, "phase"))
        scenario = str(_trace_field(request, "scenario"))
        role = str(_trace_field(request, "workload_role"))
        tenant = str(_trace_field(request, "tenant_id"))
        prefix_group = str(_trace_field(request, "prefix_group"))
        validation_group = str(_trace_field(request, "validation_group"))
        prefix_sha256 = str(_trace_field(request, "prefix_sha256"))
        cells[(phase, scenario)].append(request)
        role_counts[role] += 1
        tenant_counts[tenant] += 1
        if scenario == "multi_tenant":
            prefix_tenants[prefix_group].add(tenant)
            validation_tenants[validation_group].add(tenant)
        validation_members[validation_group].append(request)
        prefix_hashes[prefix_group].add(prefix_sha256)
        if not prefix_sha256:
            errors.append(f"formal mixed request {_trace_field(request, 'request_id')} has empty prefix_sha256")

    cell_summaries: dict[str, dict[str, Any]] = {}
    valid_pairs = 0
    valid_shared_tails = 0
    first_by_cell: dict[tuple[str, str], TraceRequest | dict[str, Any]] = {}
    control_by_cell: dict[tuple[str, str], TraceRequest | dict[str, Any]] = {}
    for phase in PHASES:
        for scenario in MIXED_SCENARIOS:
            cell_key = (phase, scenario)
            cell = cells.get(cell_key, [])
            label = f"{phase}/{scenario}"
            roles = Counter(str(_trace_field(request, "workload_role")) for request in cell)
            cell_summaries[label] = {
                "request_count": len(cell),
                "role_counts": {
                    role: roles.get(role, 0) for role in FORMAL_MIXED_ROLES
                },
                "tenant_ids": sorted(
                    {str(_trace_field(request, "tenant_id")) for request in cell}
                ),
            }
            if len(cell) != len(FORMAL_MIXED_ROLES):
                errors.append(f"{label} requires four requests, got {len(cell)}")
            unexpected_roles = sorted(set(roles) - set(FORMAL_MIXED_ROLES))
            if unexpected_roles:
                errors.append(f"{label} has unsupported roles: {unexpected_roles}")
            for role in FORMAL_MIXED_ROLES:
                if roles.get(role, 0) != 1:
                    errors.append(
                        f"{label} requires exactly one {role}, got {roles.get(role, 0)}"
                    )

            by_role = {
                role: [
                    request
                    for request in cell
                    if _trace_field(request, "workload_role") == role
                ]
                for role in FORMAL_MIXED_ROLES
            }
            if all(len(by_role[role]) == 1 for role in FORMAL_MIXED_ROLES):
                first = by_role["validation_first"][0]
                repeat = by_role["validation_repeat"][0]
                shared_tail = by_role["shared_tail"][0]
                control = by_role["phase_control"][0]
                first_by_cell[cell_key] = first
                control_by_cell[cell_key] = control
                first_validation_group = str(_trace_field(first, "validation_group"))
                pair_members = validation_members[first_validation_group]
                expected_pair_ids = {
                    str(_trace_field(first, "request_id")),
                    str(_trace_field(repeat, "request_id")),
                }
                pair_validation_group_is_valid = (
                    first_validation_group
                    == str(_trace_field(repeat, "validation_group"))
                    and len(pair_members) == 2
                    and {
                        str(_trace_field(request, "request_id"))
                        for request in pair_members
                    }
                    == expected_pair_ids
                )
                pair_is_valid = (
                    _trace_field(first, "prompt") == _trace_field(repeat, "prompt")
                    and _trace_field(first, "tenant_id")
                    == _trace_field(repeat, "tenant_id")
                    and _trace_field(first, "prefix_group")
                    == _trace_field(repeat, "prefix_group")
                    and _trace_field(first, "prefix_sha256")
                    == _trace_field(repeat, "prefix_sha256")
                    and _trace_field(first, "validation_role") == "first_observation"
                    and _trace_field(repeat, "validation_role") == "repeat_observation"
                    and pair_validation_group_is_valid
                )
                shared_tail_validation_group_is_valid = (
                    len(
                        validation_members[
                            str(_trace_field(shared_tail, "validation_group"))
                        ]
                    )
                    == 1
                )
                shared_tail_is_valid = (
                    _trace_field(first, "prefix_group")
                    == _trace_field(shared_tail, "prefix_group")
                    and _trace_field(first, "tenant_id")
                    == _trace_field(shared_tail, "tenant_id")
                    and _trace_field(first, "prefix_sha256")
                    == _trace_field(shared_tail, "prefix_sha256")
                    and _trace_field(first, "prompt")
                    != _trace_field(shared_tail, "prompt")
                    and _trace_field(shared_tail, "validation_role")
                    == "first_observation"
                    and shared_tail_validation_group_is_valid
                )
                control_validation_group_is_valid = (
                    len(
                        validation_members[
                            str(_trace_field(control, "validation_group"))
                        ]
                    )
                    == 1
                )
                control_validation_role_is_valid = (
                    _trace_field(control, "validation_role") == "first_observation"
                )
                cell_summaries[label]["exact_validation_pair"] = pair_is_valid
                cell_summaries[label]["shared_prefix_different_tail"] = shared_tail_is_valid
                cell_summaries[label]["phase_control_validation_singleton"] = (
                    control_validation_group_is_valid and control_validation_role_is_valid
                )
                if pair_is_valid:
                    valid_pairs += 1
                else:
                    errors.append(f"{label} exact validation pair is invalid")
                if shared_tail_is_valid:
                    valid_shared_tails += 1
                else:
                    errors.append(f"{label} shared-prefix different-tail observation is invalid")
                if not (
                    control_validation_group_is_valid and control_validation_role_is_valid
                ):
                    errors.append(
                        f"{label} phase control validation group is not a singleton"
                    )
                if scenario == "multi_tenant":
                    for request in (first, repeat, shared_tail, control):
                        prefix_group = str(_trace_field(request, "prefix_group"))
                        tenant = str(_trace_field(request, "tenant_id"))
                        if prefix_tenants[prefix_group] != {tenant}:
                            errors.append(
                                f"{label} prefix group crosses tenants: {prefix_group}"
                            )
                        validation_group = str(_trace_field(request, "validation_group"))
                        if validation_tenants[validation_group] != {tenant}:
                            errors.append(
                                f"{label} validation group crosses tenants: {validation_group}"
                            )

    unknown_cells = sorted(
        f"{phase}/{scenario}"
        for phase, scenario in cells
        if phase not in PHASES or scenario not in MIXED_SCENARIOS
    )
    if unknown_cells:
        errors.append(f"formal mixed trace has unsupported cells: {unknown_cells}")

    prefix_catalog_validated = isinstance(prefix_catalog, dict)
    if prefix_catalog is not None and not isinstance(prefix_catalog, dict):
        errors.append("formal mixed trace prefix catalog must be a JSON object")
        prefix_catalog = None
    if require_prefix_catalog and prefix_catalog is None:
        errors.append("formal mixed trace manifest lacks a prefix catalog")
    if prefix_catalog is not None:
        for prefix_group, hashes in sorted(prefix_hashes.items()):
            entry = prefix_catalog.get(prefix_group)
            if not isinstance(entry, dict):
                errors.append(f"prefix catalog lacks group: {prefix_group}")
                continue
            catalog_prefix = entry.get("text")
            catalog_sha256 = entry.get("sha256")
            if not isinstance(catalog_prefix, str) or not catalog_prefix:
                errors.append(f"prefix catalog has no text for group: {prefix_group}")
                continue
            actual_catalog_sha256 = hashlib.sha256(
                catalog_prefix.encode("utf-8")
            ).hexdigest()
            if catalog_sha256 != actual_catalog_sha256 or hashes != {catalog_sha256}:
                errors.append(f"prefix catalog checksum mismatch for group: {prefix_group}")
                continue
            for request in coverable_requests:
                if _trace_field(request, "prefix_group") != prefix_group:
                    continue
                if not str(_trace_field(request, "prompt")).startswith(catalog_prefix):
                    errors.append(
                        "prompt does not begin with cataloged prefix: "
                        f"{_trace_field(request, 'request_id')}"
                    )

    cyclic_return_scenarios: list[str] = []
    multi_tenant_owners: dict[str, Any] = {
        "a_owner": None,
        "b_owner": None,
        "cold_learn_same_owner": False,
        "shift_adapt_same_owner": False,
        "a_and_b_are_isolated": False,
        "adapt_return_uses_a_owner": False,
    }
    for scenario in MIXED_SCENARIOS:
        required = {
            phase: first_by_cell.get((phase, scenario)) for phase in PHASES
        }
        control = control_by_cell.get(("adapt", scenario))
        if any(value is None for value in required.values()) or control is None:
            continue
        cold = required["cold_start"]
        learn = required["learn"]
        shift = required["shift"]
        adapt = required["adapt"]
        assert cold is not None and learn is not None and shift is not None and adapt is not None
        cold_group = _trace_field(cold, "prefix_group")
        if _trace_field(learn, "prefix_group") != cold_group:
            errors.append(f"{scenario} learn does not repeat cold-start hot set A")
        if _trace_field(shift, "prefix_group") == cold_group:
            errors.append(f"{scenario} shift does not introduce distinct hot set B")
        if _trace_field(adapt, "prefix_group") != _trace_field(shift, "prefix_group"):
            errors.append(f"{scenario} adapt does not repeat shifted hot set B")
        if _trace_field(control, "prefix_group") != cold_group:
            errors.append(f"{scenario} adapt control does not return to cold-start hot set A")
        else:
            cyclic_return_scenarios.append(scenario)
        if scenario == "multi_tenant":
            a_owner = str(_trace_field(cold, "tenant_id"))
            b_owner = str(_trace_field(shift, "tenant_id"))
            cold_learn_same_owner = str(_trace_field(learn, "tenant_id")) == a_owner
            shift_adapt_same_owner = str(_trace_field(adapt, "tenant_id")) == b_owner
            a_and_b_are_isolated = a_owner != b_owner
            adapt_return_uses_a_owner = str(_trace_field(control, "tenant_id")) == a_owner
            multi_tenant_owners = {
                "a_owner": a_owner,
                "b_owner": b_owner,
                "cold_learn_same_owner": cold_learn_same_owner,
                "shift_adapt_same_owner": shift_adapt_same_owner,
                "a_and_b_are_isolated": a_and_b_are_isolated,
                "adapt_return_uses_a_owner": adapt_return_uses_a_owner,
            }
            if not cold_learn_same_owner:
                errors.append("multi_tenant learn does not retain A owner")
            if not shift_adapt_same_owner:
                errors.append("multi_tenant adapt does not retain B owner")
            if not a_and_b_are_isolated:
                errors.append("multi_tenant A and B hot sets use the same tenant")
            if not adapt_return_uses_a_owner:
                errors.append("multi_tenant adapt return does not use A owner")

    cross_tenant_prefix_groups = sorted(
        group for group, tenants in prefix_tenants.items() if len(tenants) != 1
    )
    cross_tenant_validation_groups = sorted(
        group for group, tenants in validation_tenants.items() if len(tenants) != 1
    )
    if cross_tenant_prefix_groups:
        errors.append(
            "multi_tenant prefix groups cross tenants: "
            + ", ".join(cross_tenant_prefix_groups)
        )
    if cross_tenant_validation_groups:
        errors.append(
            "multi_tenant validation groups cross tenants: "
            + ", ".join(cross_tenant_validation_groups)
        )

    return {
        "contract": "formal-mixed-v1",
        "formal_mixed": not errors,
        "expected_request_count": FORMAL_MIXED_REQUEST_COUNT,
        "request_count": len(requests),
        "prefix_catalog_validated": prefix_catalog_validated,
        "phase_scenario_cells": cell_summaries,
        "workload_role_counts": {
            role: role_counts.get(role, 0)
            for role in (*FORMAL_MIXED_ROLES, "legacy")
        },
        "exact_validation_pair_count": valid_pairs,
        "shared_prefix_different_tail_count": valid_shared_tails,
        "cyclic_return_scenarios": cyclic_return_scenarios,
        "tenant_counts": dict(sorted(tenant_counts.items())),
        "multi_tenant": {
            "cross_tenant_prefix_groups": cross_tenant_prefix_groups,
            "cross_tenant_validation_groups": cross_tenant_validation_groups,
            "hot_set_owners": multi_tenant_owners,
        },
        "errors": errors,
    }


def formal_v2_coverage(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    require_prefix_catalog: bool = False,
) -> dict[str, Any]:
    """Return reproducible evidence for the 480-request adaptive trace contract."""
    errors: list[str] = []
    if len(requests) != FORMAL_V2_REQUEST_COUNT:
        errors.append(
            f"formal trace v2 requires {FORMAL_V2_REQUEST_COUNT} requests, "
            f"got {len(requests)}"
        )
    required_fields = (
        "request_id",
        "phase",
        "scenario",
        "workload_role",
        "tenant_id",
        "prefix_group",
        "validation_group",
        "validation_role",
        "prompt",
        "prefix_sha256",
        "prefix_tokens",
        "suffix_tokens",
        "prompt_tokens",
        "expected_reuse_class",
    )
    coverable: list[TraceRequest | dict[str, Any]] = []
    for index, request in enumerate(requests):
        missing = [field for field in required_fields if not _trace_has_field(request, field)]
        if missing:
            request_id = (
                _trace_field(request, "request_id")
                if _trace_has_field(request, "request_id")
                else f"index-{index}"
            )
            errors.append(
                f"formal v2 request {request_id} lacks required fields: "
                + ", ".join(missing)
            )
            continue
        coverable.append(request)

    cells: dict[tuple[str, str], list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    role_counts: Counter[str] = Counter()
    tenant_counts: Counter[str] = Counter()
    prefix_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    prefix_hashes: dict[str, set[str]] = defaultdict(set)
    prefix_token_counts: dict[str, set[int]] = defaultdict(set)
    prefix_tenants: dict[str, set[str]] = defaultdict(set)
    validation_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    validation_tenants: dict[str, set[str]] = defaultdict(set)
    reuse_class_counts: Counter[str] = Counter()
    reuse_mismatches: list[str] = []
    seen_prefix_identities: set[tuple[str, str, str]] = set()
    for request in coverable:
        phase = str(_trace_field(request, "phase"))
        scenario = str(_trace_field(request, "scenario"))
        role = str(_trace_field(request, "workload_role"))
        tenant = str(_trace_field(request, "tenant_id"))
        prefix_group = str(_trace_field(request, "prefix_group"))
        validation_group = str(_trace_field(request, "validation_group"))
        prefix_sha256 = str(_trace_field(request, "prefix_sha256"))
        prefix_identity = (prefix_group, prefix_sha256, tenant)
        actual_reuse_class = str(_trace_field(request, "expected_reuse_class"))
        expected_reuse_class = (
            "shared_prefix" if prefix_identity in seen_prefix_identities else "cold"
        )
        reuse_class_counts[actual_reuse_class] += 1
        if actual_reuse_class != expected_reuse_class:
            reuse_mismatches.append(str(_trace_field(request, "request_id")))
        seen_prefix_identities.add(prefix_identity)
        cells[(phase, scenario)].append(request)
        role_counts[role] += 1
        tenant_counts[tenant] += 1
        prefix_members[prefix_group].append(request)
        prefix_hashes[prefix_group].add(prefix_sha256)
        prefix_token_value = _trace_field(request, "prefix_tokens")
        if (
            not isinstance(prefix_token_value, int)
            or isinstance(prefix_token_value, bool)
            or prefix_token_value <= 0
        ):
            errors.append(
                f"formal v2 request {_trace_field(request, 'request_id')} "
                "has invalid prefix_tokens"
            )
        else:
            prefix_token_counts[prefix_group].add(prefix_token_value)
        validation_members[validation_group].append(request)
        if scenario == "multi_tenant":
            prefix_tenants[prefix_group].add(tenant)
            validation_tenants[validation_group].add(tenant)
        if not prefix_sha256:
            errors.append(
                f"formal v2 request {_trace_field(request, 'request_id')} "
                "has empty prefix_sha256"
            )
    if reuse_mismatches:
        errors.append(
            "formal trace v2 reuse classes disagree with prefix observation order: "
            + ", ".join(reuse_mismatches[:8])
        )
    inconsistent_prefix_groups = sorted(
        group for group, hashes in prefix_hashes.items() if len(hashes) != 1
    )
    if inconsistent_prefix_groups:
        errors.append(
            "formal trace v2 prefix groups map to multiple hashes: "
            + ", ".join(inconsistent_prefix_groups)
        )

    expected_cells = {
        (phase, scenario)
        for phase in FORMAL_V2_PHASES
        for scenario in FORMAL_V2_SCENARIOS
    }
    unknown_cells = sorted(
        f"{phase}/{scenario}" for phase, scenario in set(cells) - expected_cells
    )
    missing_cells = sorted(
        f"{phase}/{scenario}" for phase, scenario in expected_cells - set(cells)
    )
    if unknown_cells:
        errors.append(f"formal trace v2 has unsupported cells: {unknown_cells}")
    if missing_cells:
        errors.append(f"formal trace v2 lacks cells: {missing_cells}")

    cell_summaries: dict[str, dict[str, Any]] = {}
    primary_by_cell: dict[tuple[str, str], TraceRequest | dict[str, Any]] = {}
    warm_by_cell: dict[tuple[str, str], TraceRequest | dict[str, Any]] = {}
    recall_by_cell: dict[tuple[str, str], TraceRequest | dict[str, Any]] = {}
    exact_pair_count = 0
    singleton_validation_count = 0
    noise_singleton_count = 0
    primary_roles = FORMAL_V2_ROLES[:8]
    warm_roles = FORMAL_V2_ROLES[8:10]
    competing_roles = FORMAL_V2_ROLES[10:12]
    singleton_roles = FORMAL_V2_ROLES[2:]

    def same_identity(items: list[TraceRequest | dict[str, Any]]) -> bool:
        return len(
            {
                (
                    str(_trace_field(item, "prefix_group")),
                    str(_trace_field(item, "prefix_sha256")),
                    str(_trace_field(item, "tenant_id")),
                )
                for item in items
            }
        ) == 1

    for phase in FORMAL_V2_PHASES:
        for scenario in FORMAL_V2_SCENARIOS:
            cell_key = (phase, scenario)
            cell = cells.get(cell_key, [])
            label = f"{phase}/{scenario}"
            roles = Counter(str(_trace_field(item, "workload_role")) for item in cell)
            cell_summaries[label] = {
                "request_count": len(cell),
                "role_counts": {role: roles.get(role, 0) for role in FORMAL_V2_ROLES},
                "tenant_ids": sorted(
                    {str(_trace_field(item, "tenant_id")) for item in cell}
                ),
            }
            if len(cell) != len(FORMAL_V2_ROLES):
                errors.append(
                    f"{label} requires {len(FORMAL_V2_ROLES)} requests, got {len(cell)}"
                )
            unexpected_roles = sorted(set(roles) - set(FORMAL_V2_ROLES))
            if unexpected_roles:
                errors.append(f"{label} has unsupported roles: {unexpected_roles}")
            for role in FORMAL_V2_ROLES:
                if roles.get(role, 0) != 1:
                    errors.append(
                        f"{label} requires exactly one {role}, got {roles.get(role, 0)}"
                    )
            by_role = {
                role: [
                    item
                    for item in cell
                    if str(_trace_field(item, "workload_role")) == role
                ]
                for role in FORMAL_V2_ROLES
            }
            if not all(len(by_role[role]) == 1 for role in FORMAL_V2_ROLES):
                continue
            first = by_role["validation_first"][0]
            repeat = by_role["validation_repeat"][0]
            primary_items = [by_role[role][0] for role in primary_roles]
            warm_items = [by_role[role][0] for role in warm_roles]
            competing_items = [by_role[role][0] for role in competing_roles]
            primary_by_cell[cell_key] = first
            warm_by_cell[cell_key] = warm_items[0]
            recall_by_cell[cell_key] = by_role["recall_probe"][0]

            pair_group = str(_trace_field(first, "validation_group"))
            pair_is_valid = (
                same_identity([first, repeat])
                and _trace_field(first, "prompt") == _trace_field(repeat, "prompt")
                and pair_group == str(_trace_field(repeat, "validation_group"))
                and len(validation_members[pair_group]) == 2
                and _trace_field(first, "validation_role") == "first_observation"
                and _trace_field(repeat, "validation_role") == "repeat_observation"
            )
            if pair_is_valid:
                exact_pair_count += 1
            else:
                errors.append(f"{label} exact validation pair is invalid")
            if not same_identity(primary_items):
                errors.append(f"{label} primary hot roles do not share one prefix identity")
            if not same_identity(warm_items):
                errors.append(f"{label} warm roles do not share one prefix identity")
            if not same_identity(competing_items):
                errors.append(f"{label} competing roles do not share one prefix identity")

            cell_singletons = 0
            for role in singleton_roles:
                item = by_role[role][0]
                validation_group = str(_trace_field(item, "validation_group"))
                if (
                    len(validation_members[validation_group]) == 1
                    and _trace_field(item, "validation_role") == "first_observation"
                ):
                    singleton_validation_count += 1
                    cell_singletons += 1
                else:
                    errors.append(f"{label} {role} validation group is not a singleton")
            for role in ("cold_noise_1", "cold_noise_2"):
                item = by_role[role][0]
                prefix_group = str(_trace_field(item, "prefix_group"))
                if len(prefix_members[prefix_group]) == 1:
                    noise_singleton_count += 1
                else:
                    errors.append(f"{label} {role} prefix is not globally cold and unique")
            cell_summaries[label].update(
                {
                    "exact_validation_pair": pair_is_valid,
                    "singleton_validation_roles": cell_singletons,
                    "primary_prefix_group": str(_trace_field(first, "prefix_group")),
                    "warm_prefix_group": str(_trace_field(warm_items[0], "prefix_group")),
                    "competing_prefix_group": str(
                        _trace_field(competing_items[0], "prefix_group")
                    ),
                    "recall_prefix_group": str(
                        _trace_field(by_role["recall_probe"][0], "prefix_group")
                    ),
                }
            )

    transition_summaries: dict[str, dict[str, Any]] = {}
    for scenario in FORMAL_V2_SCENARIOS:
        primary = {
            phase: primary_by_cell.get((phase, scenario))
            for phase in FORMAL_V2_PHASES
        }
        warm = {
            phase: warm_by_cell.get((phase, scenario))
            for phase in FORMAL_V2_PHASES
        }
        recall = {
            phase: recall_by_cell.get((phase, scenario))
            for phase in FORMAL_V2_PHASES
        }
        if any(item is None for item in (*primary.values(), *warm.values(), *recall.values())):
            continue
        groups = {
            phase: str(_trace_field(primary[phase], "prefix_group"))
            for phase in FORMAL_V2_PHASES
        }
        warm_groups = {
            phase: str(_trace_field(warm[phase], "prefix_group"))
            for phase in FORMAL_V2_PHASES
        }
        recall_groups = {
            phase: str(_trace_field(recall[phase], "prefix_group"))
            for phase in FORMAL_V2_PHASES
        }
        transition_ok = (
            groups["cold_start"] == groups["learn"]
            and groups["shift"] == groups["adapt"]
            and groups["cold_start"] != groups["shift"]
            and groups["recall"] == groups["cold_start"]
            and warm_groups["cold_start"] == warm_groups["learn"]
            and warm_groups["shift"] == groups["cold_start"]
            and warm_groups["adapt"] == groups["cold_start"]
            and warm_groups["recall"] == groups["shift"]
            and recall_groups["learn"] == groups["cold_start"]
            and recall_groups["shift"] == groups["cold_start"]
            and recall_groups["adapt"] == groups["cold_start"]
            and recall_groups["recall"] == groups["shift"]
        )
        transition_summaries[scenario] = {
            "valid": transition_ok,
            "primary_groups": groups,
            "warm_groups": warm_groups,
            "recall_groups": recall_groups,
        }
        if not transition_ok:
            errors.append(f"{scenario} does not satisfy the A-to-B-to-A recall contract")

    cross_tenant_prefix_groups = sorted(
        group for group, tenants in prefix_tenants.items() if len(tenants) != 1
    )
    cross_tenant_validation_groups = sorted(
        group for group, tenants in validation_tenants.items() if len(tenants) != 1
    )
    if cross_tenant_prefix_groups:
        errors.append(
            "multi_tenant prefix groups cross tenants: "
            + ", ".join(cross_tenant_prefix_groups)
        )
    if cross_tenant_validation_groups:
        errors.append(
            "multi_tenant validation groups cross tenants: "
            + ", ".join(cross_tenant_validation_groups)
        )

    prefix_catalog_validated = isinstance(prefix_catalog, dict)
    if prefix_catalog is not None and not isinstance(prefix_catalog, dict):
        errors.append("formal trace v2 prefix catalog must be a JSON object")
        prefix_catalog = None
    if require_prefix_catalog and prefix_catalog is None:
        errors.append("formal trace v2 manifest lacks a prefix catalog")
    if prefix_catalog is not None:
        extra_catalog_groups = sorted(set(prefix_catalog) - set(prefix_hashes))
        if extra_catalog_groups:
            errors.append(
                "prefix catalog has unreferenced groups: "
                + ", ".join(extra_catalog_groups)
            )
        for prefix_group, hashes in sorted(prefix_hashes.items()):
            entry = prefix_catalog.get(prefix_group)
            if not isinstance(entry, dict):
                errors.append(f"prefix catalog lacks group: {prefix_group}")
                continue
            catalog_prefix = entry.get("text")
            catalog_sha256 = entry.get("sha256")
            if not isinstance(catalog_prefix, str) or not catalog_prefix:
                errors.append(f"prefix catalog has no text for group: {prefix_group}")
                continue
            actual_sha256 = hashlib.sha256(catalog_prefix.encode("utf-8")).hexdigest()
            if catalog_sha256 != actual_sha256 or hashes != {catalog_sha256}:
                errors.append(f"prefix catalog checksum mismatch for group: {prefix_group}")
                continue
            reported_tokens = entry.get("reported_prefix_tokens")
            prompt_lcp_tokens = entry.get("prompt_lcp_tokens")
            lcp_sha256 = entry.get("prompt_lcp_token_ids_sha256")
            token_evidence_valid = (
                isinstance(reported_tokens, int)
                and not isinstance(reported_tokens, bool)
                and reported_tokens > 0
                and isinstance(prompt_lcp_tokens, int)
                and not isinstance(prompt_lcp_tokens, bool)
                and prompt_lcp_tokens >= reported_tokens
                and isinstance(lcp_sha256, str)
                and len(lcp_sha256) == 64
                and prefix_token_counts[prefix_group] == {reported_tokens}
            )
            if not token_evidence_valid:
                errors.append(
                    "prefix catalog token-LCP evidence mismatch for group: "
                    f"{prefix_group}"
                )
                continue
            for request in prefix_members[prefix_group]:
                if not str(_trace_field(request, "prompt")).startswith(catalog_prefix):
                    errors.append(
                        "prompt does not begin with cataloged prefix: "
                        f"{_trace_field(request, 'request_id')}"
                    )

    return {
        "contract": "formal-adaptive-v2",
        "formal_mixed": not errors,
        "expected_request_count": FORMAL_V2_REQUEST_COUNT,
        "request_count": len(requests),
        "prefix_catalog_validated": prefix_catalog_validated,
        "phase_scenario_cells": cell_summaries,
        "workload_role_counts": {
            role: role_counts.get(role, 0) for role in FORMAL_V2_ROLES
        },
        "exact_validation_pair_count": exact_pair_count,
        "singleton_validation_count": singleton_validation_count,
        "cold_noise_singleton_count": noise_singleton_count,
        "prefix_reuse": {
            "unique_prefix_groups": len(prefix_members),
            "reused_prefix_groups": sum(
                1 for members in prefix_members.values() if len(members) > 1
            ),
            "reuse_class_counts": dict(sorted(reuse_class_counts.items())),
            "reuse_class_mismatches": reuse_mismatches,
            "transition_scenarios": transition_summaries,
        },
        "tenant_counts": dict(sorted(tenant_counts.items())),
        "multi_tenant": {
            "cross_tenant_prefix_groups": cross_tenant_prefix_groups,
            "cross_tenant_validation_groups": cross_tenant_validation_groups,
        },
        "errors": errors,
    }


def validate_formal_v2_trace(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    require_prefix_catalog: bool = False,
) -> dict[str, Any]:
    coverage = formal_v2_coverage(
        requests,
        prefix_catalog=prefix_catalog,
        require_prefix_catalog=require_prefix_catalog,
    )
    if not coverage["formal_mixed"]:
        raise ValueError(
            "formal trace v2 coverage failed: " + "; ".join(coverage["errors"])
        )
    return coverage


def formal_v3_coverage(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    prefix_lineage: dict[str, Any] | None = None,
    require_catalogs: bool = False,
) -> dict[str, Any]:
    """Validate the scenario-specific state machines without predicting policy wins."""
    errors: list[str] = []
    required_fields = (
        "request_id",
        "phase",
        "scenario",
        "workload_role",
        "tenant_id",
        "session_id",
        "turn_index",
        "prefix_group",
        "validation_group",
        "validation_role",
        "prompt",
        "prefix_sha256",
        "prefix_tokens",
        "suffix_tokens",
        "prompt_tokens",
        "expected_reuse_class",
        "scenario_mechanism",
        "mechanism_role",
        "prefix_family",
        "parent_prefix_group",
        "interference_class",
        "pressure_class",
        "arrival_scale",
        "state_id",
        "reuse_intent",
        "sharing_scope",
        "pressure_epoch",
        "eligible_reuse_tokens",
        "reuse_source_request_id",
        "reuse_lcp_token_ids_sha256",
    )
    if len(requests) != FORMAL_V3_REQUEST_COUNT:
        errors.append(
            f"scenario-specific trace v3 requires {FORMAL_V3_REQUEST_COUNT} "
            f"requests, got {len(requests)}"
        )
    coverable: list[TraceRequest | dict[str, Any]] = []
    for index, request in enumerate(requests):
        missing = [
            field for field in required_fields if not _trace_has_field(request, field)
        ]
        if missing:
            errors.append(
                f"formal v3 request index-{index} lacks required fields: "
                + ", ".join(missing)
            )
        else:
            coverable.append(request)

    expected_layout = {
        (entry.phase, entry.scenario, entry.workload_role): entry
        for entry in _formal_v3_layout()
    }
    cells: dict[tuple[str, str], list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    prefix_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    prefix_hashes: dict[str, set[str]] = defaultdict(set)
    validation_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    family_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    parent_members: dict[str, list[TraceRequest | dict[str, Any]]] = defaultdict(list)
    request_positions: dict[str, int] = {}
    request_by_id: dict[str, TraceRequest | dict[str, Any]] = {}
    first_group_positions: dict[str, int] = {}
    scenario_primary_groups: dict[str, list[str]] = defaultdict(list)
    mechanism_counts: Counter[str] = Counter()
    pressure_epoch_counts: Counter[str] = Counter()
    for index, request in enumerate(coverable):
        request_id = str(_trace_field(request, "request_id"))
        phase = str(_trace_field(request, "phase"))
        scenario = str(_trace_field(request, "scenario"))
        role = str(_trace_field(request, "workload_role"))
        prefix_group = str(_trace_field(request, "prefix_group"))
        prefix_family = str(_trace_field(request, "prefix_family"))
        parent = str(_trace_field(request, "parent_prefix_group"))
        expected = expected_layout.get((phase, scenario, role))
        request_positions[request_id] = index
        request_by_id[request_id] = request
        first_group_positions.setdefault(prefix_group, index)
        cells[(phase, scenario)].append(request)
        prefix_members[prefix_group].append(request)
        prefix_hashes[prefix_group].add(str(_trace_field(request, "prefix_sha256")))
        validation_members[str(_trace_field(request, "validation_group"))].append(
            request
        )
        family_members[prefix_family].append(request)
        parent_members[parent].append(request)
        mechanism_counts[str(_trace_field(request, "scenario_mechanism"))] += 1
        pressure_epoch_counts[str(_trace_field(request, "pressure_epoch"))] += 1
        if expected is None:
            errors.append(
                f"unsupported formal v3 cell/role: {phase}/{scenario}/{role}"
            )
            continue
        expected_metadata = {
            "prefix_group": expected.prefix_group,
            "tenant_id": expected.tenant_id,
            "session_id": expected.session_id,
            "mechanism_role": expected.mechanism_role,
            "prefix_family": expected.prefix_family,
            "parent_prefix_group": expected.parent_prefix_group,
            "interference_class": expected.interference_class,
            "pressure_class": expected.pressure_class,
            "arrival_scale": expected.arrival_scale,
            "state_id": expected.state_id,
            "reuse_intent": expected.reuse_intent,
            "sharing_scope": expected.sharing_scope,
            "pressure_epoch": expected.pressure_epoch,
        }
        mismatches = [
            field
            for field, value in expected_metadata.items()
            if _trace_field(request, field) != value
        ]
        if (
            _trace_field(request, "scenario_mechanism")
            != FORMAL_V3_MECHANISMS[scenario]
        ):
            mismatches.append("scenario_mechanism")
        if mismatches:
            errors.append(
                f"{request_id} disagrees with the {scenario} state machine: "
                + ", ".join(sorted(set(mismatches)))
            )

    exact_pair_count = 0
    noise_singleton_count = 0
    cell_summaries: dict[str, dict[str, Any]] = {}
    for phase in FORMAL_V3_PHASES:
        for scenario in FORMAL_V3_SCENARIOS:
            cell = cells.get((phase, scenario), [])
            label = f"{phase}/{scenario}"
            by_role = {
                str(_trace_field(request, "workload_role")): request
                for request in cell
            }
            missing_roles = sorted(set(FORMAL_V3_ROLES) - set(by_role))
            extra_roles = sorted(set(by_role) - set(FORMAL_V3_ROLES))
            if len(cell) != len(FORMAL_V3_ROLES) or missing_roles or extra_roles:
                errors.append(
                    f"{label} has invalid role coverage: "
                    f"missing={missing_roles}, extra={extra_roles}"
                )
                continue
            first = by_role["validation_first"]
            repeat = by_role["validation_repeat"]
            validation_group = str(_trace_field(first, "validation_group"))
            pair_valid = (
                _trace_field(first, "prompt") == _trace_field(repeat, "prompt")
                and _trace_field(first, "prefix_group")
                == _trace_field(repeat, "prefix_group")
                and validation_group
                == str(_trace_field(repeat, "validation_group"))
                and len(validation_members[validation_group]) == 2
                and _trace_field(first, "validation_role") == "first_observation"
                and _trace_field(repeat, "validation_role") == "repeat_observation"
            )
            if pair_valid:
                exact_pair_count += 1
            else:
                errors.append(f"{label} exact validation pair is invalid")
            for role in ("cold_noise_1", "cold_noise_2"):
                group = str(_trace_field(by_role[role], "prefix_group"))
                if len(prefix_members[group]) == 1:
                    noise_singleton_count += 1
                else:
                    errors.append(f"{label} {role} is not globally unique")
            primary_group = str(_trace_field(first, "prefix_group"))
            scenario_primary_groups[scenario].append(primary_group)
            cell_summaries[label] = {
                "request_count": len(cell),
                "primary_prefix_group": primary_group,
                "session_ids": sorted(
                    {str(_trace_field(item, "session_id")) for item in cell}
                ),
                "tenant_ids": sorted(
                    {str(_trace_field(item, "tenant_id")) for item in cell}
                ),
                "unique_prefix_groups": len(
                    {str(_trace_field(item, "prefix_group")) for item in cell}
                ),
                "pressure_class": str(_trace_field(first, "pressure_class")),
            }

    inconsistent_groups = sorted(
        group for group, hashes in prefix_hashes.items() if len(hashes) != 1
    )
    if inconsistent_groups:
        errors.append(
            "formal v3 prefix groups map to multiple hashes: "
            + ", ".join(inconsistent_groups)
        )

    eligible_reuse_count = 0
    partial_reuse_count = 0
    probe_contracts: list[dict[str, Any]] = []
    for request in coverable:
        request_id = str(_trace_field(request, "request_id"))
        eligible = _trace_field(request, "eligible_reuse_tokens")
        source_id = str(_trace_field(request, "reuse_source_request_id"))
        lcp_sha = str(_trace_field(request, "reuse_lcp_token_ids_sha256"))
        if (
            not isinstance(eligible, int)
            or isinstance(eligible, bool)
            or eligible < 0
            or eligible > int(_trace_field(request, "prompt_tokens"))
        ):
            errors.append(f"{request_id} has invalid eligible_reuse_tokens")
            continue
        expected_class = "shared_prefix" if eligible > 0 else "cold"
        if _trace_field(request, "expected_reuse_class") != expected_class:
            errors.append(f"{request_id} has inconsistent expected_reuse_class")
        if eligible > 0:
            eligible_reuse_count += 1
            source = request_by_id.get(source_id)
            if (
                source is None
                or request_positions.get(source_id, len(coverable))
                >= request_positions[request_id]
                or (
                    source is not None
                    and _trace_field(source, "prefix_family")
                    != _trace_field(request, "prefix_family")
                )
                or len(lcp_sha) != 64
            ):
                errors.append(f"{request_id} has an invalid prior reuse source")
            if eligible < int(_trace_field(request, "prefix_tokens")):
                partial_reuse_count += 1
        elif source_id or lcp_sha:
            errors.append(f"{request_id} declares a source for zero eligible reuse")
        if _trace_field(request, "reuse_intent") == "recall_probe":
            if eligible <= 0:
                errors.append(f"{request_id} recall probe has no prior reuse source")
            probe_contracts.append(
                {
                    "request_id": request_id,
                    "scenario": str(_trace_field(request, "scenario")),
                    "state_id": str(_trace_field(request, "state_id")),
                    "prefix_group": str(_trace_field(request, "prefix_group")),
                    "reuse_source_request_id": source_id,
                    "eligible_reuse_tokens": eligible,
                }
            )

    multi_groups = {
        group: {
            str(_trace_field(item, "tenant_id"))
            for item in grouped
            if _trace_field(item, "scenario") == "multi_tenant"
        }
        for group, grouped in prefix_members.items()
    }
    cross_tenant_prefix_groups = sorted(
        group for group, tenants in multi_groups.items() if len(tenants) > 1
    )
    if cross_tenant_prefix_groups:
        errors.append(
            "multi-tenant private prefix groups cross tenants: "
            + ", ".join(cross_tenant_prefix_groups)
        )
    cross_tenant_private_parents = sorted(
        parent
        for parent, grouped in parent_members.items()
        if any(_trace_field(item, "scenario") == "multi_tenant" for item in grouped)
        and len({str(_trace_field(item, "tenant_id")) for item in grouped}) > 1
    )
    if cross_tenant_private_parents:
        errors.append(
            "multi-tenant private parents cross tenants: "
            + ", ".join(cross_tenant_private_parents)
        )

    if require_catalogs and not isinstance(prefix_catalog, dict):
        errors.append("formal v3 manifest lacks a prefix catalog")
    if require_catalogs and not isinstance(prefix_lineage, dict):
        errors.append("formal v3 manifest lacks prefix lineage")
    if isinstance(prefix_catalog, dict):
        if set(prefix_catalog) != set(prefix_members):
            errors.append("formal v3 prefix catalog groups disagree with requests")
        for group, hashes in prefix_hashes.items():
            entry = prefix_catalog.get(group)
            if not isinstance(entry, dict):
                errors.append(f"formal v3 prefix catalog mismatch: {group}")
                continue
            catalog_text = entry.get("text")
            catalog_sha = entry.get("sha256")
            if not isinstance(catalog_text, str) or not catalog_text:
                errors.append(f"formal v3 prefix catalog has no text: {group}")
                continue
            actual_sha = hashlib.sha256(catalog_text.encode("utf-8")).hexdigest()
            reported_tokens = entry.get("reported_prefix_tokens")
            prompt_lcp_tokens = entry.get("prompt_lcp_tokens")
            prompt_lcp_sha = entry.get("prompt_lcp_token_ids_sha256")
            evidence_valid = (
                catalog_sha == actual_sha
                and hashes == {catalog_sha}
                and isinstance(reported_tokens, int)
                and not isinstance(reported_tokens, bool)
                and reported_tokens > 0
                and isinstance(prompt_lcp_tokens, int)
                and not isinstance(prompt_lcp_tokens, bool)
                and prompt_lcp_tokens >= reported_tokens
                and isinstance(prompt_lcp_sha, str)
                and len(prompt_lcp_sha) == 64
                and {
                    int(_trace_field(item, "prefix_tokens"))
                    for item in prefix_members[group]
                }
                == {reported_tokens}
            )
            if not evidence_valid:
                errors.append(f"formal v3 prefix catalog mismatch: {group}")
                continue
            for request in prefix_members[group]:
                if not str(_trace_field(request, "prompt")).startswith(catalog_text):
                    errors.append(
                        "formal v3 prompt does not begin with cataloged prefix: "
                        f"{_trace_field(request, 'request_id')}"
                    )
        for group, grouped in prefix_members.items():
            parent_group = str(_trace_field(grouped[0], "parent_prefix_group"))
            if parent_group == group:
                errors.append(f"formal v3 prefix group is its own parent: {group}")
                continue
            if parent_group not in prefix_members:
                continue
            if first_group_positions[parent_group] >= first_group_positions[group]:
                errors.append(
                    "formal v3 parent prefix first appears after its child: "
                    f"{parent_group} -> {group}"
                )
            parent_entry = prefix_catalog.get(parent_group)
            child_entry = prefix_catalog.get(group)
            if (
                not isinstance(parent_entry, dict)
                or not isinstance(child_entry, dict)
                or not str(child_entry.get("text", "")).startswith(
                    str(parent_entry.get("text", ""))
                )
                or int(child_entry.get("reported_prefix_tokens", 0))
                <= int(parent_entry.get("reported_prefix_tokens", 0))
            ):
                errors.append(
                    "formal v3 child prefix is not a strict parent extension: "
                    f"{parent_group} -> {group}"
                )
        for request in coverable:
            if _trace_field(request, "scenario") != "conversation":
                continue
            parent_group = str(_trace_field(request, "parent_prefix_group"))
            parent_entry = prefix_catalog.get(parent_group)
            child_entry = prefix_catalog.get(
                str(_trace_field(request, "prefix_group"))
            )
            if parent_entry is None:
                continue
            if (
                not isinstance(parent_entry, dict)
                or not isinstance(child_entry, dict)
                or not str(child_entry.get("text", "")).startswith(
                    str(parent_entry.get("text", ""))
                )
                or int(child_entry.get("reported_prefix_tokens", 0))
                <= int(parent_entry.get("reported_prefix_tokens", 0))
            ):
                errors.append(
                    "conversation prefix lineage is not a strict parent extension: "
                    f"{_trace_field(request, 'prefix_group')}"
                )
        for failed_group, retry_group in (
            ("agent-search-failed", "agent-search-failed-retry"),
            ("agent-deploy-failed", "agent-deploy-failed-retry"),
        ):
            if failed_group not in prefix_members or retry_group not in prefix_members:
                errors.append(
                    f"agent failure/retry lineage is incomplete: {failed_group}"
                )
                continue
            if first_group_positions[failed_group] >= first_group_positions[retry_group]:
                errors.append(
                    f"agent retry precedes its failure: {failed_group} -> {retry_group}"
                )
    lineage_validated = False
    if isinstance(prefix_lineage, dict):
        lineage_validated = True
        for scope_name, expected_members in (
            ("families", family_members),
            ("parents", parent_members),
        ):
            scope = prefix_lineage.get(scope_name)
            if not isinstance(scope, dict) or set(scope) != set(expected_members):
                errors.append(f"formal v3 {scope_name} lineage identities disagree")
                continue
            for identity, grouped in expected_members.items():
                entry = scope.get(identity)
                expected_groups = sorted(
                    {str(_trace_field(item, "prefix_group")) for item in grouped}
                )
                if (
                    not isinstance(entry, dict)
                    or entry.get("prefix_groups") != expected_groups
                    or not isinstance(entry.get("shared_prefix_tokens"), int)
                    or entry.get("shared_prefix_tokens", 0) <= 0
                    or len(str(entry.get("shared_prefix_token_ids_sha256", ""))) != 64
                ):
                    errors.append(
                        f"formal v3 {scope_name} lineage mismatch: {identity}"
                    )

    working_set_epochs: dict[str, dict[str, Any]] = {}
    for phase in FORMAL_V3_PHASES:
        epoch_rows = [
            request
            for request in coverable
            if _trace_field(request, "phase") == phase
        ]
        working_set_epochs[phase] = {
            "request_count": len(epoch_rows),
            "unique_full_prefix_units": len(
                {str(_trace_field(item, "prefix_group")) for item in epoch_rows}
            ),
            "reused_full_prefix_units": sum(
                1
                for group in {
                    str(_trace_field(item, "prefix_group")) for item in epoch_rows
                }
                if len(prefix_members[group]) > 1
            ),
            "pressure_class": (
                str(_trace_field(epoch_rows[0], "pressure_class"))
                if epoch_rows
                else ""
            ),
        }

    def normalized_topology(scenario: str) -> str:
        rows = [
            request
            for request in coverable
            if str(_trace_field(request, "scenario")) == scenario
        ]

        def identities(field: str) -> dict[str, int]:
            result: dict[str, int] = {}
            for row in rows:
                value = str(_trace_field(row, field))
                result.setdefault(value, len(result))
            return result

        groups = identities("prefix_group")
        families = identities("prefix_family")
        parents = identities("parent_prefix_group")
        tenants = identities("tenant_id")
        sessions = identities("session_id")
        encoded = []
        for row in rows:
            group = str(_trace_field(row, "prefix_group"))
            parent = str(_trace_field(row, "parent_prefix_group"))
            encoded.append(
                (
                    str(_trace_field(row, "phase")),
                    str(_trace_field(row, "workload_role")),
                    groups[group],
                    families[str(_trace_field(row, "prefix_family"))],
                    (
                        "member",
                        groups[parent],
                    )
                    if parent in groups
                    else ("external", parents[parent]),
                    tenants[str(_trace_field(row, "tenant_id"))],
                    sessions[str(_trace_field(row, "session_id"))],
                    str(_trace_field(row, "interference_class")),
                    str(_trace_field(row, "reuse_intent")),
                    str(_trace_field(row, "sharing_scope")),
                )
            )
        return hashlib.sha256(
            json.dumps(encoded, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    topology_signatures = {
        scenario: normalized_topology(scenario)
        for scenario in FORMAL_V3_SCENARIOS
    }
    if len(set(topology_signatures.values())) != len(FORMAL_V3_SCENARIOS):
        errors.append(
            "formal v3 scenarios contain label-only isomorphic state machines"
        )
    migration_scales = {
        float(_trace_field(request, "arrival_scale"))
        for request in coverable
        if _trace_field(request, "scenario") == "cold_hot_migration"
    }
    non_migration_scales = {
        float(_trace_field(request, "arrival_scale"))
        for request in coverable
        if _trace_field(request, "scenario") != "cold_hot_migration"
    }
    if len(migration_scales) <= 1 or non_migration_scales != {1.0}:
        errors.append("formal v3 migration arrival-pressure mechanism is not distinct")

    return {
        "contract": "scenario-adaptive-v3",
        "scenario_specific": not errors,
        "expected_request_count": FORMAL_V3_REQUEST_COUNT,
        "request_count": len(requests),
        "scenario_mechanisms": dict(FORMAL_V3_MECHANISMS),
        "phase_scenario_cells": cell_summaries,
        "scenario_primary_signatures": dict(
            sorted(scenario_primary_groups.items())
        ),
        "scenario_topology_sha256": dict(sorted(topology_signatures.items())),
        "exact_validation_pair_count": exact_pair_count,
        "cold_noise_singleton_count": noise_singleton_count,
        "eligible_reuse_request_count": eligible_reuse_count,
        "partial_reuse_request_count": partial_reuse_count,
        "probe_contracts": probe_contracts,
        "working_set_contract": {
            "unit": "unique_full_logical_prefix_before_runtime_geometry",
            "epochs": working_set_epochs,
            "runtime_calibration_required": True,
            "actual_capacity_claim_eligible": False,
        },
        "mechanism_counts": dict(sorted(mechanism_counts.items())),
        "pressure_epoch_counts": dict(sorted(pressure_epoch_counts.items())),
        "multi_tenant": {
            "cross_tenant_private_prefix_groups": cross_tenant_prefix_groups,
            "cross_tenant_private_parents": cross_tenant_private_parents,
            "public_family": "multi_tenant-platform",
        },
        "prefix_lineage_validated": lineage_validated,
        "prefix_catalog_sha256": (
            hashlib.sha256(
                json.dumps(
                    prefix_catalog,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if isinstance(prefix_catalog, dict)
            else ""
        ),
        "prefix_lineage_sha256": (
            hashlib.sha256(
                json.dumps(
                    prefix_lineage,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if isinstance(prefix_lineage, dict)
            else ""
        ),
        "errors": errors,
    }


def validate_formal_v3_trace(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    prefix_lineage: dict[str, Any] | None = None,
    require_catalogs: bool = False,
) -> dict[str, Any]:
    coverage = formal_v3_coverage(
        requests,
        prefix_catalog=prefix_catalog,
        prefix_lineage=prefix_lineage,
        require_catalogs=require_catalogs,
    )
    if not coverage["scenario_specific"]:
        raise ValueError(
            "scenario-specific trace v3 coverage failed: "
            + "; ".join(coverage["errors"])
        )
    return coverage


def formal_v3_state_machine_contract() -> dict[str, Any]:
    """Return the canonical manifest identity for the v3 state-machine layout."""
    return {
        "phases": list(FORMAL_V3_PHASES),
        "scenario_mechanisms": dict(FORMAL_V3_MECHANISMS),
        "ordering": "phase-major, scenario-major, role-major",
    }


def validate_formal_v3_manifest_contract(
    manifest: dict[str, Any],
    coverage: dict[str, Any],
) -> None:
    """Fail closed when derived v3 manifest claims disagree with trace rows."""
    if manifest.get("state_machine") != formal_v3_state_machine_contract():
        raise ValueError(
            "formal trace v3 state machine manifest contract disagrees with requests"
        )
    if manifest.get("pressure_contract") != coverage.get("working_set_contract"):
        raise ValueError(
            "formal trace v3 pressure contract disagrees with validated working set"
        )


def validate_v3_layout_variant_manifest(
    manifest: dict[str, Any],
    requests: list[TraceRequest] | list[dict[str, Any]],
) -> None:
    """Bind a v3 bundle to either the historical or held-out row layout."""
    layout_variant = manifest.get("layout_variant", LAYOUT_VARIANT_CANONICAL)
    if layout_variant == LAYOUT_VARIANT_CANONICAL:
        if "layout_contract" in manifest:
            raise ValueError("canonical trace manifest must not declare a layout contract")
        return
    if layout_variant != LAYOUT_VARIANT_POLICY_HELDOUT_V1:
        raise ValueError("formal trace v3 manifest has an unsupported layout variant")
    if manifest.get("layout_contract") != _policy_heldout_layout_contract():
        raise ValueError("policy held-out layout contract disagrees with its manifest")
    if (
        manifest.get("seed") != POLICY_HELDOUT_GENERATION["seed"]
        or manifest.get("request_count")
        != POLICY_HELDOUT_GENERATION["request_count"]
        or manifest.get("prompt_tokens")
        != {
            "min": POLICY_HELDOUT_GENERATION["context_len"],
            "max": POLICY_HELDOUT_GENERATION["context_len"],
        }
        or manifest.get("arrival_process", {}).get("profile_id")
        != POLICY_HELDOUT_GENERATION["arrival_profile"]
        or float(manifest.get("arrival_process", {}).get("request_rate", -1))
        != POLICY_HELDOUT_GENERATION["request_rate"]
        or any(
            int(_trace_field(request, "output_tokens"))
            != POLICY_HELDOUT_GENERATION["output_len"]
            for request in requests
        )
    ):
        raise ValueError("policy held-out trace disagrees with frozen generation parameters")
    content = manifest.get("content")
    if (
        not isinstance(content, dict)
        or content.get("content_salt") != POLICY_HELDOUT_CONTENT_SALT
    ):
        raise ValueError("policy held-out trace manifest lacks its fixed content salt")
    expected_order = [
        (entry.phase, entry.scenario, entry.workload_role)
        for entry in _policy_heldout_v3_layout()
    ]
    actual_order = [
        (
            str(_trace_field(request, "phase")),
            str(_trace_field(request, "scenario")),
            str(_trace_field(request, "workload_role")),
        )
        for request in requests
    ]
    if actual_order != expected_order:
        raise ValueError("policy held-out trace rows disagree with the layout contract")


def validate_formal_mixed_trace(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    prefix_lineage: dict[str, Any] | None = None,
    require_prefix_catalog: bool = False,
    trace_schema_version: str | None = None,
) -> dict[str, Any]:
    """Raise when a mixed trace is not eligible for a formal benchmark run."""
    looks_like_v3 = any(
        _trace_has_field(request, "scenario_mechanism")
        and _trace_field(request, "scenario_mechanism") != "legacy"
        for request in requests
    )
    if trace_schema_version == TRACE_SCHEMA_VERSION_V3 or looks_like_v3:
        return validate_formal_v3_trace(
            requests,
            prefix_catalog=prefix_catalog,
            prefix_lineage=prefix_lineage,
            require_catalogs=require_prefix_catalog,
        )
    if len(requests) == FORMAL_V2_REQUEST_COUNT or any(
        _trace_has_field(request, "phase")
        and _trace_field(request, "phase") == "recall"
        for request in requests
    ):
        return validate_formal_v2_trace(
            requests,
            prefix_catalog=prefix_catalog,
            require_prefix_catalog=require_prefix_catalog,
        )
    coverage = formal_mixed_coverage(
        requests,
        prefix_catalog=prefix_catalog,
        require_prefix_catalog=require_prefix_catalog,
    )
    if not coverage["formal_mixed"]:
        raise ValueError(
            "formal mixed trace coverage failed: " + "; ".join(coverage["errors"])
        )
    return coverage


def validate_trace(requests: list[TraceRequest]) -> None:
    if not requests:
        raise ValueError("trace is empty")
    ids = [request.request_id for request in requests]
    if len(ids) != len(set(ids)):
        raise ValueError("trace request IDs must be unique")
    offsets = [request.arrival_offset_ms for request in requests]
    if offsets != sorted(offsets) or any(value < 0 for value in offsets):
        raise ValueError("arrival offsets must be non-negative and monotonic")
    supported_phases = set(PHASES) | set(FORMAL_V2_PHASES)
    if set(request.phase for request in requests) - supported_phases:
        raise ValueError("trace contains an unsupported phase")
    supported_scenarios = set(SCENARIOS) | set(FORMAL_V2_SCENARIOS)
    if set(request.scenario for request in requests) - supported_scenarios:
        raise ValueError("trace contains an unsupported scenario")
    supported_roles = {*FORMAL_MIXED_ROLES, *FORMAL_V2_ROLES, "legacy"}
    for request in requests:
        if not request.prompt or request.output_tokens <= 0:
            raise ValueError(f"invalid prompt/output length for {request.request_id}")
        if request.prefix_tokens <= 0 or request.suffix_tokens <= 0:
            raise ValueError(f"invalid token accounting for {request.request_id}")
        if request.prompt_tokens <= 0:
            raise ValueError(f"invalid prompt token count for {request.request_id}")
        if request.prefix_tokens + request.suffix_tokens != request.prompt_tokens:
            raise ValueError(f"inconsistent token accounting for {request.request_id}")
        if request.workload_role not in supported_roles:
            raise ValueError(f"invalid workload role: {request.workload_role}")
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


def _build_prefix_catalog(
    requests: list[TraceRequest],
    tokenizer: TokenizerLike,
) -> dict[str, dict[str, Any]]:
    """Store prefix text and conservative prompt-token LCP evidence."""
    catalog: dict[str, dict[str, Any]] = {}
    members: dict[str, list[TraceRequest]] = defaultdict(list)
    for request in requests:
        if not request.prefix_text:
            continue
        members[request.prefix_group].append(request)
        entry = {
            "sha256": request.prefix_sha256,
            "text": request.prefix_text,
        }
        existing = catalog.get(request.prefix_group)
        if existing is not None and any(
            existing.get(field) != value for field, value in entry.items()
        ):
            raise ValueError(
                "one prefix group maps to inconsistent prefix text: "
                f"{request.prefix_group}"
            )
        catalog[request.prefix_group] = entry
    for prefix_group, grouped in members.items():
        reported = {request.prefix_tokens for request in grouped}
        if len(reported) != 1:
            raise ValueError(
                f"prefix group has inconsistent reported token counts: {prefix_group}"
            )
        lcp_tokens = _token_lcp(
            [_token_ids(tokenizer, request.prompt) for request in grouped]
        )
        reported_tokens = next(iter(reported))
        if reported_tokens > len(lcp_tokens):
            raise ValueError(
                "reported prefix exceeds the actual prompt-token LCP: "
                f"{prefix_group} reported={reported_tokens} actual={len(lcp_tokens)}"
            )
        catalog[prefix_group].update(
            {
                "reported_prefix_tokens": reported_tokens,
                "prompt_lcp_tokens": len(lcp_tokens),
                "prompt_lcp_token_ids_sha256": _token_ids_sha256(lcp_tokens),
            }
        )
    return dict(sorted(catalog.items()))


def _build_prefix_lineage_catalog(
    requests: list[TraceRequest],
    tokenizer: TokenizerLike,
) -> dict[str, Any]:
    """Record token-LCP evidence for v3 family and parent sharing scopes."""
    family_members: dict[str, list[TraceRequest]] = defaultdict(list)
    parent_members: dict[str, list[TraceRequest]] = defaultdict(list)
    for request in requests:
        family_members[request.prefix_family].append(request)
        parent_members[request.parent_prefix_group].append(request)

    def summarize(
        members: dict[str, list[TraceRequest]],
    ) -> dict[str, dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        for identity, grouped in sorted(members.items()):
            prefix_by_group: dict[str, str] = {}
            for request in grouped:
                prefix_by_group.setdefault(request.prefix_group, request.prefix_text)
            token_sequences = [
                _token_ids(tokenizer, text)
                for text in prefix_by_group.values()
            ]
            lcp_tokens = _token_lcp(token_sequences)
            summaries[identity] = {
                "prefix_groups": sorted(prefix_by_group),
                "tenant_ids": sorted({request.tenant_id for request in grouped}),
                "shared_prefix_tokens": len(lcp_tokens),
                "shared_prefix_token_ids_sha256": _token_ids_sha256(lcp_tokens),
            }
        return summaries

    return {
        "families": summarize(family_members),
        "parents": summarize(parent_members),
    }


def build_manifest(
    requests: list[TraceRequest],
    *,
    tokenizer: TokenizerLike,
    workload_scenario: str,
    request_rate: float,
    seed: int,
    generator_commit: str,
    trace_version: str = "v1",
    arrival_profile: str = "poisson",
    content_identity: dict[str, str] | None = None,
    layout_variant: str = LAYOUT_VARIANT_CANONICAL,
) -> dict[str, Any]:
    if trace_version not in {"v1", "v2", "v3"}:
        raise ValueError(f"unsupported trace version: {trace_version}")
    _validate_layout_variant(trace_version, layout_variant)
    payload = trace_jsonl_bytes(requests)
    phase_counts = Counter(request.phase for request in requests)
    scenario_counts = Counter(request.scenario for request in requests)
    reuse_counts = Counter(request.expected_reuse_class for request in requests)
    prefix_catalog = _build_prefix_catalog(requests, tokenizer)
    prefix_lineage = (
        _build_prefix_lineage_catalog(requests, tokenizer)
        if trace_version == "v3"
        else None
    )
    if trace_version == "v3":
        if workload_scenario != "mixed":
            raise ValueError(
                "scenario-specific trace v3 manifest must use workload_scenario=mixed"
            )
        coverage = validate_formal_v3_trace(
            requests,
            prefix_catalog=prefix_catalog,
            prefix_lineage=prefix_lineage,
            require_catalogs=True,
        )
        schema_version = MANIFEST_SCHEMA_VERSION_V3
        trace_schema_version = TRACE_SCHEMA_VERSION_V3
        arrival_identity = _arrival_profile_identity(
            requests,
            profile_id=arrival_profile,
            request_rate=request_rate,
            seed=seed,
            schedule_model="scenario-state-v1",
        )
        arrival_process = {
            "type": arrival_identity["type"],
            "request_rate": request_rate,
            "burstiness": arrival_identity["burstiness"],
            "profile_id": arrival_profile,
            "schedule_model": "scenario-state-v1",
        }
        content = content_identity or SyntheticEngineeringContentAdapter().identity()
    elif trace_version == "v2":
        if workload_scenario != "mixed":
            raise ValueError("formal trace v2 manifest must use workload_scenario=mixed")
        coverage = validate_formal_v2_trace(
            requests, prefix_catalog=prefix_catalog, require_prefix_catalog=True
        )
        schema_version = MANIFEST_SCHEMA_VERSION_V2
        trace_schema_version = TRACE_SCHEMA_VERSION_V2
        arrival_identity = _arrival_profile_identity(
            requests,
            profile_id=arrival_profile,
            request_rate=request_rate,
            seed=seed,
        )
        arrival_process = {
            "type": arrival_identity["type"],
            "request_rate": request_rate,
            "burstiness": arrival_identity["burstiness"],
            "profile_id": arrival_profile,
        }
        content = content_identity or SyntheticEngineeringContentAdapter().identity()
    else:
        coverage = (
            formal_mixed_coverage(requests, prefix_catalog=prefix_catalog)
            if workload_scenario == "mixed"
            else {
                "contract": "formal-mixed-v1",
                "formal_mixed": False,
                "reason": "workload_scenario is not mixed",
            }
        )
        schema_version = MANIFEST_SCHEMA_VERSION
        trace_schema_version = TRACE_SCHEMA_VERSION
        arrival_identity = None
        arrival_process = {
            "type": "poisson-normalized-vllm",
            "request_rate": request_rate,
            "burstiness": 1.0,
        }
        content = content_identity or {
            "source": "deterministic synthetic engineering scenarios",
            "license": "project-authored",
        }
    if layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1:
        content = dict(content)
        if content != SyntheticEngineeringContentAdapter().identity():
            raise ValueError(
                "policy-heldout-v1 manifest requires the frozen content identity"
            )
        content["content_salt"] = POLICY_HELDOUT_CONTENT_SALT
    manifest = {
        "schema_version": schema_version,
        "trace_schema_version": trace_schema_version,
        "generator_version": GENERATOR_VERSION,
        "generator_commit": generator_commit,
        "workload_scenario": workload_scenario,
        "seed": seed,
        "request_count": len(requests),
        "arrival_process": arrival_process,
        "sampling": {
            "temperature": 0.0,
            "ignore_eos": True,
            "output_tokens_source": "per-request output_tokens",
        },
        "tokenizer": _tokenizer_identity(tokenizer),
        "phase_counts": dict(phase_counts),
        "scenario_counts": dict(scenario_counts),
        "reuse_class_counts": dict(reuse_counts),
        "prefix_catalog": prefix_catalog,
        "coverage": coverage,
        "prompt_tokens": {
            "min": min(r.prompt_tokens for r in requests),
            "max": max(r.prompt_tokens for r in requests),
        },
        "content": content,
        "trace_sha256": hashlib.sha256(payload).hexdigest(),
    }
    if prefix_lineage is not None:
        manifest["prefix_lineage"] = prefix_lineage
        manifest["state_machine"] = formal_v3_state_machine_contract()
        manifest["pressure_contract"] = json.loads(
            json.dumps(coverage["working_set_contract"])
        )
        manifest["arrival_segments"] = _arrival_segments(requests)
    if arrival_identity is not None:
        manifest["arrival_profile"] = arrival_identity
    if layout_variant == LAYOUT_VARIANT_POLICY_HELDOUT_V1:
        manifest["layout_variant"] = layout_variant
        manifest["layout_contract"] = _policy_heldout_layout_contract()
        validate_v3_layout_variant_manifest(manifest, requests)
    return manifest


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
    manifest_schema = manifest.get("schema_version")
    trace_schema = manifest.get("trace_schema_version")
    if manifest_schema == POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION:
        if trace_schema != POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION:
            raise ValueError("canonical workload manifest/request schemas disagree")
        actual = hashlib.sha256(payload).hexdigest()
        if manifest.get("trace_sha256") != actual:
            raise ValueError("canonical workload does not match its manifest SHA256")
        if int(manifest.get("request_count", -1)) != len(requests):
            raise ValueError("canonical workload request count disagrees with manifest")
        request_ids = [request.get("request_id") for request in requests]
        if request_ids != manifest.get("request_order"):
            raise ValueError("canonical workload request order disagrees with manifest")
        if any(not isinstance(value, str) or not value for value in request_ids):
            raise ValueError("canonical workload request IDs must be non-empty")
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("canonical workload request IDs must be unique")
        try:
            request_rate = float(manifest["arrival_process"]["request_rate"])
            block_tokens = int(manifest["block_tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("canonical workload geometry is invalid") from exc
        if not math.isfinite(request_rate) or request_rate <= 0 or block_tokens <= 0:
            raise ValueError("canonical workload geometry is invalid")
        required = {
            "schema_version",
            "request_id",
            "arrival_offset_ms",
            "prompt",
            "prompt_tokens",
            "prefix_tokens",
            "suffix_tokens",
            "output_tokens",
            "block_tokens",
            "namespace",
            "resource_pool",
            "phase",
            "scenario",
            "tenant_id",
            "session_id",
            "model_route",
            "prefix_group",
            "expected_reuse_class",
            "eligible_reuse_tokens",
            "reuse_source_request_id",
            "validation_group",
            "validation_role",
            "analysis_metadata",
        }
        seen_ids: set[str] = set()
        for index, request in enumerate(requests):
            if not required.issubset(request):
                raise ValueError("canonical workload request fields are incomplete")
            try:
                arrival_offset_ms = float(request["arrival_offset_ms"])
                prompt_tokens = int(request["prompt_tokens"])
                prefix_tokens = int(request["prefix_tokens"])
                suffix_tokens = int(request["suffix_tokens"])
                output_tokens = int(request["output_tokens"])
                eligible_tokens = int(request["eligible_reuse_tokens"])
                row_block_tokens = int(request["block_tokens"])
            except (TypeError, ValueError) as exc:
                raise ValueError("canonical workload request geometry is invalid") from exc
            expected_offset = index * 1000.0 / request_rate
            if (
                request.get("schema_version")
                != POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION
                or not isinstance(request.get("prompt"), str)
                or not request["prompt"]
                or not math.isfinite(arrival_offset_ms)
                or not math.isclose(arrival_offset_ms, expected_offset)
                or prompt_tokens <= 0
                or prefix_tokens <= 0
                or suffix_tokens <= 0
                or prefix_tokens + suffix_tokens != prompt_tokens
                or prompt_tokens % block_tokens
                or output_tokens <= 0
                or row_block_tokens != block_tokens
                or eligible_tokens < 0
                or eligible_tokens > prompt_tokens
                or request.get("expected_reuse_class")
                not in {"cold", "shared_prefix"}
                or request.get("validation_role")
                not in {"first_observation", "repeat_observation"}
            ):
                raise ValueError("canonical workload request geometry is invalid")
            source_id = request.get("reuse_source_request_id")
            if not isinstance(source_id, str) or (source_id and source_id not in seen_ids):
                raise ValueError("canonical workload reuse source must precede request")
            seen_ids.add(str(request["request_id"]))
        return requests, manifest
    if manifest_schema not in SUPPORTED_MANIFEST_SCHEMA_VERSIONS:
        raise ValueError("unsupported adaptive trace manifest schema")
    if trace_schema not in SUPPORTED_TRACE_SCHEMA_VERSIONS:
        raise ValueError("unsupported adaptive trace request schema")
    expected_schema_pair = {
        MANIFEST_SCHEMA_VERSION: TRACE_SCHEMA_VERSION,
        MANIFEST_SCHEMA_VERSION_V2: TRACE_SCHEMA_VERSION_V2,
        MANIFEST_SCHEMA_VERSION_V3: TRACE_SCHEMA_VERSION_V3,
    }
    if expected_schema_pair[manifest_schema] != trace_schema:
        raise ValueError("adaptive trace manifest/request schema versions disagree")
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
    if manifest_schema in {
        MANIFEST_SCHEMA_VERSION_V2,
        MANIFEST_SCHEMA_VERSION_V3,
    }:
        arrival_profile = manifest.get("arrival_profile")
        validate_v2_arrival_manifest(manifest)
        assert isinstance(arrival_profile, dict)
        try:
            expected_arrival = _arrival_profile_identity(
                typed_requests,
                profile_id=str(arrival_profile.get("id")),
                request_rate=float(arrival_profile.get("request_rate")),
                seed=int(arrival_profile.get("seed")),
                schedule_model=(
                    str(arrival_profile.get("schedule_model", "uniform"))
                    if manifest_schema == MANIFEST_SCHEMA_VERSION_V3
                    else "uniform"
                ),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"formal trace v2 arrival profile identity is invalid: {exc}"
            ) from exc
        if arrival_profile != expected_arrival:
            raise ValueError("formal trace v2 arrival profile identity is invalid")
        coverage = (
            validate_formal_v3_trace(
                typed_requests,
                prefix_catalog=manifest.get("prefix_catalog"),
                prefix_lineage=manifest.get("prefix_lineage"),
                require_catalogs=True,
            )
            if manifest_schema == MANIFEST_SCHEMA_VERSION_V3
            else validate_formal_v2_trace(
                typed_requests,
                prefix_catalog=manifest.get("prefix_catalog"),
                require_prefix_catalog=True,
            )
        )
        if (
            manifest_schema == MANIFEST_SCHEMA_VERSION_V3
            and manifest.get("arrival_segments") != _arrival_segments(typed_requests)
        ):
            raise ValueError("formal trace v3 arrival segments disagree with requests")
        if manifest_schema == MANIFEST_SCHEMA_VERSION_V3:
            validate_formal_v3_manifest_contract(manifest, coverage)
            validate_v3_layout_variant_manifest(manifest, typed_requests)
        if manifest.get("coverage") != coverage:
            raise ValueError("formal trace coverage disagrees with its manifest")
    return requests, manifest


def verify_canonical_token_lcp(
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
    tokenizer: TokenizerLike,
) -> dict[str, Any]:
    """Recompute canonical prompt lengths and recorded prior-request LCPs."""
    if manifest.get("schema_version") != POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION:
        raise ValueError("token-LCP verification requires a canonical workload")
    if manifest.get("tokenizer") != _tokenizer_identity(tokenizer):
        raise ValueError("canonical workload tokenizer disagrees with runtime tokenizer")
    token_ids_by_request: dict[str, list[int]] = {}
    shared_requests = 0
    for request in requests:
        request_id = str(request["request_id"])
        token_ids = _token_ids(tokenizer, str(request["prompt"]))
        if len(token_ids) != int(request["prompt_tokens"]):
            raise ValueError(
                f"canonical prompt token count disagrees with tokenizer: {request_id}"
            )
        source_id = str(request.get("reuse_source_request_id") or "")
        recorded_lcp = int(request.get("eligible_reuse_tokens", 0) or 0)
        if source_id:
            source_ids = token_ids_by_request.get(source_id)
            if source_ids is None:
                raise ValueError("canonical LCP source does not precede its request")
            actual_lcp = 0
            for left, right in zip(source_ids, token_ids):
                if left != right:
                    break
                actual_lcp += 1
            if actual_lcp != recorded_lcp or recorded_lcp <= 0:
                raise ValueError(
                    f"canonical parent-prefix LCP disagrees with tokenizer: {request_id}"
                )
            shared_requests += 1
        elif recorded_lcp != 0:
            raise ValueError("canonical cold request declares reusable tokens")
        token_ids_by_request[request_id] = token_ids
    return {
        "verified": True,
        "eligible_reuse_verified": True,
        "prefix_lineage_verified": True,
        "request_count": len(requests),
        "shared_prefix_request_count": shared_requests,
        "source": "runtime tokenizer recomputation",
        "tokenizer": _tokenizer_identity(tokenizer),
    }


# Generic names for new callers; legacy aliases remain import-compatible.
verify_formal_token_lcp = verify_formal_v2_token_lcp
validate_versioned_arrival_manifest = validate_v2_arrival_manifest
