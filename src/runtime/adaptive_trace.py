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
GENERATOR_VERSION = "3"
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
    workload_role: str = "legacy"
    prefix_sha256: str = ""
    prefix_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # The prefix catalog is stored once in the manifest. Keeping the raw
        # text out of every JSONL row avoids duplicating a full context window.
        payload.pop("prefix_text")
        return payload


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

    if scenario == "mixed" and request_count == FORMAL_MIXED_REQUEST_COUNT:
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
    offsets = _arrival_offsets_ms(request_count, request_rate, seed)
    prefix_cache: dict[tuple[str, str], tuple[str, int]] = {}
    seen_groups: Counter[str] = Counter()
    requests: list[TraceRequest] = []

    for index, (
        phase,
        actual_scenario,
        group,
        tenant,
        workload_role,
        query_label,
    ) in enumerate(layout):
        prefix_key = (actual_scenario, group)
        if prefix_key not in prefix_cache:
            source = _SCENARIO_TEXT[actual_scenario].format(group=group)
            prefix_cache[prefix_key] = _fit_text(tokenizer, source, prefix_target)
        prefix, prefix_tokens = prefix_cache[prefix_key]

        # Repeating two query tails per prefix creates exact-output validation
        # pairs while retaining shared-prefix reuse across different tails.
        suffix_seed = _QUERY_TEXT[actual_scenario].format(query=query_label)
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
                workload_role=workload_role,
                prefix_sha256=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                prefix_text=prefix,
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


def validate_formal_mixed_trace(
    requests: list[TraceRequest] | list[dict[str, Any]],
    *,
    prefix_catalog: dict[str, Any] | None = None,
    require_prefix_catalog: bool = False,
) -> dict[str, Any]:
    """Raise when a mixed trace is not eligible for a formal benchmark run."""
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
        if request.workload_role not in {*FORMAL_MIXED_ROLES, "legacy"}:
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


def _build_prefix_catalog(requests: list[TraceRequest]) -> dict[str, dict[str, str]]:
    """Store each generated prefix once so formal replay can verify it."""
    catalog: dict[str, dict[str, str]] = {}
    for request in requests:
        if not request.prefix_text:
            continue
        entry = {
            "sha256": request.prefix_sha256,
            "text": request.prefix_text,
        }
        existing = catalog.get(request.prefix_group)
        if existing is not None and existing != entry:
            raise ValueError(
                "one prefix group maps to inconsistent prefix text: "
                f"{request.prefix_group}"
            )
        catalog[request.prefix_group] = entry
    return dict(sorted(catalog.items()))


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
    prefix_catalog = _build_prefix_catalog(requests)
    coverage = (
        formal_mixed_coverage(requests, prefix_catalog=prefix_catalog)
        if workload_scenario == "mixed"
        else {
            "contract": "formal-mixed-v1",
            "formal_mixed": False,
            "reason": "workload_scenario is not mixed",
        }
    )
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
        "prefix_catalog": prefix_catalog,
        "coverage": coverage,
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
