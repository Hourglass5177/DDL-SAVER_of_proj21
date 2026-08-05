"""Decision-oriented analysis for offline replacement-policy replay.

Ordinary block hits are useful diagnostics, but a decoder can reuse only the
complete, gap-free prefix available from token position zero.  This module
therefore reconstructs the rolling resident set and reports both quantities
without treating isolated hits after the first request miss as saved context.
"""

from __future__ import annotations

import math
import platform
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import (
    COST_PROFILE_SCHEMA_VERSION,
    POLICY_ALPHA_SELECTION_SCHEMA_VERSION,
    POLICY_COMPARISON_SCHEMA_VERSION,
    POLICY_EVALUATION_SCHEMA_VERSION,
    POLICY_EVAL_RUN_SCHEMA_VERSION,
    ContractError,
    jsonl_bytes,
    sha256_bytes,
    sha256_json,
    validate_access_stream,
    validate_cost_profile,
    validate_decision_trace,
    validate_policy_comparison,
    validate_policy_alpha_selection,
    validate_policy_eval_run,
    validate_policy_evaluation,
)
from .materialize import (
    build_oracle_sidecar,
    validate_policy_calibration_access_authority,
    validate_policy_heldout_access_authority,
)
from .replay import (
    AccessEvent,
    BeladyPolicy,
    LRUPolicy,
    ReplayConfig,
    ReplayError,
    _ResidentBlock,
    decision_semantic_sha256,
    reconstruct_eviction_context,
    replay_access_stream,
)


CALIBRATION_MIN_CONTINUOUS_PREFIX_GAIN_RATE = 0.0025
MAX_CANDIDATE_TOTAL_WALL_P95_RATIO_VS_LRU = 3.0


@dataclass
class _Segment:
    request_ids: set[str] = field(default_factory=set)
    eligible_prefix_tokens: int = 0
    ordinary_hit_tokens: int = 0
    continuous_prefix_hit_tokens: int = 0

    def add(
        self,
        *,
        request_id: str,
        token_count: int,
        hit: bool,
        continuous_hit: bool,
    ) -> None:
        self.request_ids.add(request_id)
        self.eligible_prefix_tokens += token_count
        if hit:
            self.ordinary_hit_tokens += token_count
        if continuous_hit:
            self.continuous_prefix_hit_tokens += token_count

    def as_dict(self) -> dict[str, int | float | None]:
        denominator = self.eligible_prefix_tokens
        return {
            "request_count": len(self.request_ids),
            "eligible_prefix_tokens": denominator,
            "ordinary_hit_tokens": self.ordinary_hit_tokens,
            "continuous_prefix_hit_tokens": self.continuous_prefix_hit_tokens,
            "ordinary_hit_rate": (
                self.ordinary_hit_tokens / denominator if denominator else None
            ),
            "continuous_prefix_hit_rate": (
                self.continuous_prefix_hit_tokens / denominator
                if denominator
                else None
            ),
        }


def _percentile(values: Sequence[int], percentile: float) -> float | None:
    """Return a deterministic linearly interpolated percentile."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def build_policy_eval_run(
    *,
    run_id: str,
    trace_role: str,
    argv: Sequence[str],
    repository_commit: str,
    repository_dirty: bool,
    access_manifest: Mapping[str, Any],
    access_stream_sha256: str,
    access_manifest_sha256: str,
    decision_trace_sha256: str,
    oracle_sha256: str | None,
    cost_profile_sha256: str | None,
    policy_id: str,
    is_oracle: bool,
    adapter_source_sha256: str,
    policy_config: Mapping[str, Any],
    capacity_bytes: int,
    replay_mode: str,
    replay_started_ns: int,
    replay_finished_ns: int,
) -> dict[str, Any]:
    """Build the provenance manifest emitted beside one decision trace."""
    geometry = dict(access_manifest["geometry"])
    manifest = {
        "schema_version": POLICY_EVAL_RUN_SCHEMA_VERSION,
        "run_id": run_id,
        "trace_role": trace_role,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "argv": list(argv),
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "repository": {
            "commit": repository_commit,
            "dirty": repository_dirty,
        },
        "inputs": {
            "access_stream_sha256": access_stream_sha256,
            "access_manifest_sha256": access_manifest_sha256,
            "decision_trace_sha256": decision_trace_sha256,
            "trace_sha256": access_manifest["trace_identity"]["trace_sha256"],
            "layout_variant": access_manifest["trace_identity"].get(
                "layout_variant",
                "canonical",
            ),
            "layout_contract_sha256": access_manifest["trace_identity"].get(
                "layout_contract_sha256"
            ),
            "oracle_sha256": oracle_sha256,
            "cost_profile_sha256": cost_profile_sha256,
        },
        "model": {
            "id": geometry["model"],
            "revision": geometry["revision"],
            "tokenizer": geometry["tokenizer"],
        },
        "geometry": geometry,
        "policy": {
            "policy_id": policy_id,
            "is_oracle": is_oracle,
            "adapter_source_sha256": adapter_source_sha256,
            "config": dict(policy_config),
        },
        "capacity_bytes": capacity_bytes,
        "replay_mode": replay_mode,
        "timing": {
            "clock": "perf_counter_ns",
            "replay_started_ns": replay_started_ns,
            "replay_finished_ns": replay_finished_ns,
            "replay_elapsed_ns": replay_finished_ns - replay_started_ns,
        },
    }
    validate_policy_eval_run(manifest)
    return manifest


def _reconstruct_hits(
    access_rows: Sequence[Mapping[str, Any]],
    decision_rows: Sequence[Mapping[str, Any]],
    *,
    capacity_bytes: int,
    replay_mode: str,
) -> tuple[_Segment, dict[str, _Segment], dict[str, _Segment]]:
    decision_by_event = {
        int(decision["event_seq"]): decision for decision in decision_rows
    }
    resident: OrderedDict[str, _ResidentBlock] = OrderedDict()
    used_bytes = 0
    prefix_open_by_request: dict[str, bool] = {}
    overall = _Segment()
    by_phase: dict[str, _Segment] = {}
    by_scenario: dict[str, _Segment] = {}
    consumed_decisions: set[int] = set()

    for row in access_rows:
        event = AccessEvent.from_row(row)
        event_seq = int(row["event_seq"])
        request_id = str(row["request_id"])
        content_id = str(row["logical_content_id"])
        logical_bytes = int(row["logical_bytes"])
        token_count = int(row["token_count"])
        metadata = row["metadata"]
        phase = str(metadata.get("phase", "unknown"))
        scenario = str(metadata.get("scenario", "unknown"))
        if request_id not in prefix_open_by_request:
            if int(row["token_start"]) != 0:
                raise ContractError("request prefix analysis must begin at token_start zero")
            prefix_open_by_request[request_id] = True

        hit = content_id in resident
        continuous_hit = hit and prefix_open_by_request[request_id]
        if not hit:
            prefix_open_by_request[request_id] = False
        for segment in (
            overall,
            by_phase.setdefault(phase, _Segment()),
            by_scenario.setdefault(scenario, _Segment()),
        ):
            segment.add(
                request_id=request_id,
                token_count=token_count,
                hit=hit,
                continuous_hit=continuous_hit,
            )

        decision = decision_by_event.get(event_seq)
        if hit:
            if decision is not None:
                raise ContractError("decision trace records an eviction on a resident hit")
            existing = resident[content_id]
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.expected_group_indices
                != event.expected_group_indices
                or existing.token_count != event.token_count
            ):
                raise ContractError(
                    "one logical content ID changes geometry during analysis"
                )
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            resident.move_to_end(content_id)
            continue

        required_free = max(0, used_bytes + logical_bytes - capacity_bytes)
        if required_free:
            if decision is None:
                raise ContractError("decision trace misses a required eviction")
            if int(decision["required_free_bytes"]) != required_free:
                raise ContractError("decision required_free_bytes differs from reconstruction")
            try:
                context, all_residents = reconstruct_eviction_context(
                    resident,
                    event=event,
                    required_free_bytes=required_free,
                    capacity_bytes=capacity_bytes,
                    replay_mode=replay_mode,
                    decision_seq=len(consumed_decisions),
                )
            except ReplayError as exc:
                raise ContractError(
                    f"decision context cannot be reconstructed: {exc}"
                ) from exc
            expected_candidate_rows = [
                {
                    "logical_content_id": candidate.logical_content_id,
                    "logical_bytes": candidate.logical_bytes,
                    "token_count": candidate.token_count,
                    "expected_group_indices": list(
                        candidate.expected_group_indices
                    ),
                    "last_access_event_seq": candidate.last_access_event_seq,
                    "access_count": candidate.access_count,
                }
                for candidate in context.candidates
            ]
            expected_candidate_ids = [
                candidate.logical_content_id for candidate in context.candidates
            ]
            if (
                int(decision["decision_seq"]) != context.decision_seq
                or decision["replay_mode"] != replay_mode
                or decision["resident_set_hash"] != context.resident_set_hash
                or int(decision["eligible_candidate_count"])
                != len(all_residents)
                or list(decision["candidate_window_ids"])
                != expected_candidate_ids
                or list(decision["candidate_rows"])
                != expected_candidate_rows
                or bool(decision["candidate_window_truncated"])
                != context.candidate_window_truncated
                or (
                    "pressure_snapshot" in decision
                    and decision["pressure_snapshot"]
                    != context.pressure_snapshot.as_row()
                )
                or (
                    "candidate_window_contract" in decision
                    and decision["candidate_window_contract"]
                    != context.candidate_window_contract.as_row()
                )
            ):
                raise ContractError(
                    "decision candidate context differs from access-derived replay state"
                )
            for selected_id in decision["selected_logical_ids"]:
                if selected_id not in resident:
                    raise ContractError("decision selects a non-resident logical block")
                used_bytes -= resident.pop(selected_id).logical_bytes
            consumed_decisions.add(event_seq)
        elif decision is not None:
            raise ContractError("decision trace contains an eviction without capacity pressure")
        resident[content_id] = _ResidentBlock(
            logical_content_id=content_id,
            logical_bytes=logical_bytes,
            token_count=token_count,
            expected_group_indices=tuple(
                int(value) for value in row["expected_group_indices"]
            ),
            last_access_event_seq=event_seq,
            access_count=1,
        )
        used_bytes += logical_bytes
        if used_bytes > capacity_bytes:
            raise ContractError("decision trace leaves the reconstructed resident over capacity")

    if consumed_decisions != set(decision_by_event):
        raise ContractError("decision trace has unconsumed decision rows")
    return overall, by_phase, by_scenario


def analyze_policy_run(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    decision_rows: Sequence[Mapping[str, Any]],
    run_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    decision_trace_sha256: str | None = None,
    run_manifest_sha256: str,
    cost_profile: Mapping[str, Any] | None = None,
    cost_profile_sha256: str | None = None,
    cost_samples: Sequence[Mapping[str, Any]] | None = None,
    cost_samples_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a validated evaluation from exact access/decision/run artifacts."""
    validate_access_stream(access_rows, access_manifest)
    validate_decision_trace(decision_rows)
    validate_policy_eval_run(run_manifest)
    if access_manifest_sha256 != sha256_json(access_manifest):
        raise ContractError(
            "access manifest SHA differs from canonical manifest authority"
        )
    if run_manifest_sha256 != sha256_json(run_manifest):
        raise ContractError(
            "run manifest SHA differs from canonical run authority"
        )
    access_stream_sha256 = sha256_bytes(jsonl_bytes(access_rows))
    actual_decision_sha = sha256_bytes(jsonl_bytes(decision_rows))
    if decision_trace_sha256 is not None and actual_decision_sha != decision_trace_sha256:
        raise ContractError("decision trace SHA differs from supplied artifact identity")
    inputs = run_manifest["inputs"]
    if (
        inputs["access_stream_sha256"] != access_stream_sha256
        or inputs["access_manifest_sha256"] != access_manifest_sha256
        or inputs["decision_trace_sha256"] != actual_decision_sha
    ):
        raise ContractError("run manifest does not bind the supplied replay artifacts")
    if dict(run_manifest["geometry"]) != dict(access_manifest["geometry"]):
        raise ContractError("run manifest geometry differs from access manifest")
    trace_identity = access_manifest["trace_identity"]
    expected_layout_variant = trace_identity.get("layout_variant", "canonical")
    expected_layout_contract_sha = trace_identity.get("layout_contract_sha256")
    if (
        inputs["trace_sha256"] != trace_identity["trace_sha256"]
        or inputs["layout_variant"] != expected_layout_variant
        or inputs["layout_contract_sha256"] != expected_layout_contract_sha
    ):
        raise ContractError("run manifest trace/layout differs from access manifest")
    if (
        run_manifest["model"]["id"] != access_manifest["geometry"]["model"]
        or run_manifest["model"]["revision"]
        != access_manifest["geometry"]["revision"]
        or dict(run_manifest["model"]["tokenizer"])
        != dict(access_manifest["geometry"]["tokenizer"])
    ):
        raise ContractError("run manifest model identity differs from access manifest")

    policy_id = str(run_manifest["policy"]["policy_id"])
    if decision_rows and any(row["policy_id"] != policy_id for row in decision_rows):
        raise ContractError("run manifest policy differs from decision trace")
    overall, by_phase, by_scenario = _reconstruct_hits(
        access_rows,
        decision_rows,
        capacity_bytes=int(run_manifest["capacity_bytes"]),
        replay_mode=str(run_manifest["replay_mode"]),
    )
    cpu_values = [int(row["decision_cpu_ns"]) for row in decision_rows]
    cpu_sum_ns = sum(cpu_values)
    total_wall_values = [
        int(row.get("timing_ns", {}).get("decision_total_wall_ns", row["decision_cpu_ns"]))
        for row in decision_rows
    ]
    total_wall_sum_ns = sum(total_wall_values)
    rows_with_total_wall = sum("timing_ns" in row for row in decision_rows)
    if rows_with_total_wall == len(decision_rows):
        decision_timing_scope = "decision_total_wall"
    elif rows_with_total_wall == 0:
        decision_timing_scope = "select_wall_legacy_fallback"
    else:
        decision_timing_scope = "mixed_total_wall_with_select_wall_legacy_fallback"
    semantic_sha = decision_semantic_sha256(decision_rows)

    cost_available = False
    recompute_us_per_token: float | None = None
    cpu_load_us_per_token: float | None = None
    if cost_profile is not None:
        validate_cost_profile(cost_profile)
        if cost_profile["schema_version"] != COST_PROFILE_SCHEMA_VERSION:
            raise ContractError(
                "policy evaluation requires cost-profile.v2 with cpu_load"
            )
        if cost_samples is None or cost_samples_sha256 is None:
            raise ContractError(
                "policy evaluation requires raw cost samples authority"
            )
        actual_cost_samples_sha256 = sha256_bytes(
            jsonl_bytes(cost_samples)
        )
        if (
            actual_cost_samples_sha256 != cost_samples_sha256
            or cost_profile["samples_sha256"]
            != actual_cost_samples_sha256
        ):
            raise ContractError(
                "cost profile does not bind the supplied raw samples"
            )
        from .artifacts import build_cost_profile

        rebuilt_cost_profile = build_cost_profile(
            identity=cost_profile["identity"],
            samples=cost_samples,
        )
        if rebuilt_cost_profile != dict(cost_profile):
            raise ContractError(
                "cost profile differs from raw sample re-aggregation"
            )
        if cost_profile_sha256 is None:
            raise ContractError("cost profile bytes SHA is required when a profile is supplied")
        if cost_profile_sha256 != sha256_json(cost_profile):
            raise ContractError(
                "cost profile SHA differs from canonical cost authority"
            )
        if inputs["cost_profile_sha256"] != cost_profile_sha256:
            raise ContractError("run manifest does not bind the supplied cost profile")
        cost_identity = cost_profile["identity"]
        if cost_identity["commit"] != run_manifest["repository"]["commit"]:
            raise ContractError("cost profile commit differs from replay repository commit")
        if cost_identity["model"] != run_manifest["model"]["id"]:
            raise ContractError("cost profile model differs from replay model")
        optional_identity_fields = {
            "revision": run_manifest["model"]["revision"],
            "tokenizer": run_manifest["model"]["tokenizer"],
            "geometry": run_manifest["geometry"],
            "geometry_sha256": sha256_json(run_manifest["geometry"]),
        }
        for field, expected in optional_identity_fields.items():
            if field in cost_identity and cost_identity[field] != expected:
                raise ContractError(f"cost profile {field} differs from replay identity")
        for field in (
            "block_tokens",
            "kv_group_count",
            "row_bytes",
            "logical_block_bytes",
        ):
            if (
                field in cost_identity
                and cost_identity[field] != run_manifest["geometry"][field]
            ):
                raise ContractError(f"cost profile {field} differs from replay geometry")
        request_tokens: dict[str, int] = {}
        for row in access_rows:
            request_id = str(row["request_id"])
            request_tokens[request_id] = request_tokens.get(request_id, 0) + int(
                row["token_count"]
            )
        expected_context = max(request_tokens.values(), default=0)
        try:
            profiled_context = int(cost_profile["identity"]["context"])
        except (TypeError, ValueError) as exc:
            raise ContractError("cost profile context must be an integer token count") from exc
        if profiled_context != expected_context:
            raise ContractError("cost profile context differs from replay context")
        recompute_p50 = cost_profile["actions"]["recompute"]["p50_us"]
        cpu_load_p50 = cost_profile["actions"]["cpu_load"]["p50_us"]
        if recompute_p50 is not None and cpu_load_p50 is not None:
            recompute_us_per_token = float(recompute_p50) / int(
                run_manifest["geometry"]["block_tokens"]
            )
            cpu_load_us_per_token = float(cpu_load_p50) / int(
                run_manifest["geometry"]["block_tokens"]
            )
            cost_available = True
    elif inputs["cost_profile_sha256"] is not None:
        raise ContractError("run manifest binds a cost profile that was not supplied")

    continuous_tokens = overall.continuous_prefix_hit_tokens
    avoided_recompute_us = (
        continuous_tokens * recompute_us_per_token
        if recompute_us_per_token is not None
        else None
    )
    cpu_load_us = (
        continuous_tokens * cpu_load_us_per_token
        if cpu_load_us_per_token is not None
        else None
    )
    decision_cpu_us = cpu_sum_ns / 1_000.0
    decision_wall_us = total_wall_sum_ns / 1_000.0
    net_prefix_saved_us = (
        avoided_recompute_us - cpu_load_us - decision_wall_us
        if avoided_recompute_us is not None and cpu_load_us is not None
        else None
    )
    expected_semantic = run_manifest["policy"]["config"].get(
        "expected_semantic_sha256"
    )
    semantic_stable = (
        isinstance(expected_semantic, str) and expected_semantic == semantic_sha
    )
    oracle_policy = bool(run_manifest["policy"]["is_oracle"])
    fallback_count = sum(row["fallback_reason"] is not None for row in decision_rows)
    qualification = {
        "oracle_policy": oracle_policy,
        "repository_clean": not bool(run_manifest["repository"]["dirty"]),
        "fallback_free": fallback_count == 0,
        "cost_available": cost_available,
        "semantic_stable": semantic_stable,
        "logical_replay_candidate_eligible": (
            not oracle_policy
            and not bool(run_manifest["repository"]["dirty"])
            and fallback_count == 0
            and cost_available
            and semantic_stable
        ),
        "native_candidate_eligible": False,
    }
    report = {
        "schema_version": POLICY_EVALUATION_SCHEMA_VERSION,
        "identity": {
            "run_manifest_sha256": run_manifest_sha256,
            "access_stream_sha256": access_stream_sha256,
            "decision_trace_sha256": actual_decision_sha,
            "decision_semantic_sha256": semantic_sha,
            "cost_profile_sha256": cost_profile_sha256,
            "policy_id": policy_id,
            "trace_role": run_manifest["trace_role"],
            "replay_mode": run_manifest["replay_mode"],
            "capacity_bytes": run_manifest["capacity_bytes"],
            "geometry_sha256": sha256_json(run_manifest["geometry"]),
            "policy_config": dict(run_manifest["policy"]["config"]),
        },
        "metrics": {
            "overall": overall.as_dict(),
            "by_phase": {
                name: segment.as_dict()
                for name, segment in sorted(by_phase.items())
            },
            "by_scenario": {
                name: segment.as_dict()
                for name, segment in sorted(by_scenario.items())
            },
            "decision_cpu": {
                "count": len(cpu_values),
                "sum_ns": cpu_sum_ns,
                "mean_ns": (cpu_sum_ns / len(cpu_values)) if cpu_values else None,
                "p50_ns": _percentile(cpu_values, 0.50),
                "p95_ns": _percentile(cpu_values, 0.95),
                "p99_ns": _percentile(cpu_values, 0.99),
            },
            "decision_timing": {
                "scope": decision_timing_scope,
                "count": len(total_wall_values),
                "sum_ns": total_wall_sum_ns,
                "mean_ns": (
                    total_wall_sum_ns / len(total_wall_values)
                    if total_wall_values
                    else None
                ),
                "p50_ns": _percentile(total_wall_values, 0.50),
                "p95_ns": _percentile(total_wall_values, 0.95),
                "p99_ns": _percentile(total_wall_values, 0.99),
            },
            "fallback_count": fallback_count,
            "truncated_decision_count": sum(
                bool(row["candidate_window_truncated"]) for row in decision_rows
            ),
            "cost": {
                "scope": "logical_replay_proxy_not_native_performance",
                "available": cost_available,
                "recompute_us_per_token": recompute_us_per_token,
                "cpu_load_us_per_token": cpu_load_us_per_token,
                "avoided_recompute_us": avoided_recompute_us,
                "cpu_load_us": cpu_load_us,
                "decision_cpu_us": decision_cpu_us,
                "decision_wall_us": decision_wall_us,
                "decision_timing_scope": decision_timing_scope,
                "net_prefix_saved_us": net_prefix_saved_us,
            },
        },
        "qualification": qualification,
    }
    validate_policy_evaluation(report)
    return report


def _same_comparison_identity(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    belady: Mapping[str, Any],
    *,
    access_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    cost_profile_sha256: str,
    baseline_run_manifest: Mapping[str, Any],
    candidate_run_manifest: Mapping[str, Any],
    bounded_belady_run_manifest: Mapping[str, Any],
) -> bool:
    """Check every authority that defines a fair three-way comparison."""
    expected_access_stream_sha = access_manifest["access_stream_sha256"]
    trace_identity = access_manifest["trace_identity"]
    expected_layout_variant = trace_identity.get("layout_variant", "canonical")
    expected_layout_contract_sha = trace_identity.get("layout_contract_sha256")
    expected_geometry_sha = sha256_json(access_manifest["geometry"])
    reports = (baseline, candidate, belady)
    run_manifests = (
        baseline_run_manifest,
        candidate_run_manifest,
        bounded_belady_run_manifest,
    )
    if not all(
        report["identity"]["access_stream_sha256"] == expected_access_stream_sha
        and report["identity"]["geometry_sha256"] == expected_geometry_sha
        and report["identity"]["cost_profile_sha256"] == cost_profile_sha256
        for report in reports
    ):
        return False
    expected: tuple[Any, ...] | None = None
    for run_manifest in run_manifests:
        inputs = run_manifest["inputs"]
        current = (
            inputs["access_stream_sha256"],
            inputs["access_manifest_sha256"],
            inputs["trace_sha256"],
            inputs["layout_variant"],
            inputs["layout_contract_sha256"],
            sha256_json(run_manifest["geometry"]),
            run_manifest["repository"]["commit"],
            run_manifest["trace_role"],
            run_manifest["capacity_bytes"],
            run_manifest["replay_mode"],
            inputs["cost_profile_sha256"],
        )
        if expected is None:
            expected = current
        elif current != expected:
            return False
    return expected == (
        expected_access_stream_sha,
        access_manifest_sha256,
        trace_identity["trace_sha256"],
        expected_layout_variant,
        expected_layout_contract_sha,
        expected_geometry_sha,
        baseline_run_manifest["repository"]["commit"],
        baseline_run_manifest["trace_role"],
        baseline_run_manifest["capacity_bytes"],
        baseline_run_manifest["replay_mode"],
        cost_profile_sha256,
    )


def _policy_config_without_repeat(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = dict(config)
    normalized.pop("expected_semantic_sha256", None)
    return normalized


def _assert_run_reproduces_from_sources(
    *,
    role: str,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    decision_rows: Sequence[Mapping[str, Any]],
    run_manifest: Mapping[str, Any],
    cost_profile: Mapping[str, Any],
) -> None:
    """Re-run one supported policy and bind every decision semantic to sources."""
    policy_id = str(run_manifest["policy"]["policy_id"])
    if role == "baseline":
        if policy_id != LRUPolicy.policy_id:
            raise ContractError("comparison baseline must be the LRU reference")
        policy: Any = LRUPolicy()
        allow_oracle = False
    elif role == "bounded_belady":
        if policy_id != BeladyPolicy.policy_id:
            raise ContractError("comparison ceiling must be bounded Belady")
        oracle_rows, _ = build_oracle_sidecar(access_rows)
        policy = BeladyPolicy.from_oracle_rows(oracle_rows)
        allow_oracle = True
    else:
        if policy_id in {
            "ghost-pace.v1",
            "ghost-pace.v2",
            "ghost-pace.v3",
            "ghost-pace.v4",
            "ghost-pace.v5",
            "ghost-pace.v6",
            "ghost-pace.v7",
            "ghost-pace.v8",
            "ghost-pace.v9",
            "ghost-pace.v10",
            "ghost-pace.v11",
        }:
            raise ContractError(
                f"{policy_id} is historical read-only and cannot be "
                "reconstructed from sources"
            )
        if bool(run_manifest["policy"]["is_oracle"]):
            raise ContractError("candidate replay cannot use oracle policy")
        allow_oracle = False
        try:
            from .policies import create_policy

            diagnostic = run_manifest["trace_role"] == "diagnostic"
            diagnostic_event_seq = run_manifest["policy"]["config"].get(
                "diagnostic_event_seq"
            )
            uses_cost = policy_id not in {
                "sieve-exact.v1",
                "arc-byte-aware.v1",
                "arc-lru-window.v2",
                "ghost-pace.v12",
            }
            policy = create_policy(
                policy_id,
                cost_profile=cost_profile if uses_cost else None,
                expected_model=str(access_manifest["geometry"]["model"]),
                alpha=float(
                    run_manifest["policy"]["config"].get("alpha", 2)
                ),
                diagnostic=diagnostic,
                diagnostic_event_seq=diagnostic_event_seq,
            )
        except (ReplayError, TypeError, ValueError) as exc:
            raise ContractError(
                f"candidate policy cannot be reconstructed: {exc}"
            ) from exc
    actual_config = dict(getattr(policy, "policy_config", {}))
    recorded_config = _policy_config_without_repeat(
        run_manifest["policy"]["config"]
    )
    if actual_config != recorded_config:
        raise ContractError(
            f"{role} policy config differs from reconstructed adapter"
        )
    try:
        reproduced = replay_access_stream(
            access_rows,
            policy=policy,
            config=ReplayConfig(
                capacity_bytes=int(run_manifest["capacity_bytes"]),
                mode=str(run_manifest["replay_mode"]),
                allow_oracle_policy=allow_oracle,
                diagnostic=(run_manifest["trace_role"] == "diagnostic"),
                diagnostic_event_seq=(
                    run_manifest["policy"]["config"].get(
                        "diagnostic_event_seq"
                    )
                ),
            ),
        )
    except ReplayError as exc:
        raise ContractError(f"{role} replay cannot be reproduced: {exc}") from exc
    if decision_semantic_sha256(reproduced.decision_rows) != (
        decision_semantic_sha256(decision_rows)
    ):
        raise ContractError(
            f"{role} decision semantics differ from source-derived replay"
        )


def _validate_heldout_preregistration(
    *,
    alpha_selection: Mapping[str, Any],
    alpha_selection_sha256: str,
    calibration_winner_run_manifest: Mapping[str, Any],
    calibration_winner_run_manifest_sha256: str,
    candidate_run_manifest: Mapping[str, Any],
) -> None:
    validate_policy_alpha_selection(alpha_selection)
    validate_policy_eval_run(calibration_winner_run_manifest)
    if alpha_selection_sha256 != sha256_json(alpha_selection):
        raise ContractError("alpha selection SHA differs from canonical authority")
    if calibration_winner_run_manifest_sha256 != sha256_json(
        calibration_winner_run_manifest
    ):
        raise ContractError(
            "calibration winner run SHA differs from canonical authority"
        )
    selection_identity = alpha_selection["identity"]
    winner_policy = calibration_winner_run_manifest["policy"]
    candidate_policy = candidate_run_manifest["policy"]
    if (
        selection_identity["selected_run_manifest_sha256"]
        != calibration_winner_run_manifest_sha256
        or calibration_winner_run_manifest["trace_role"] != "calibration"
        or calibration_winner_run_manifest["repository"]["dirty"]
        or winner_policy["is_oracle"]
        or selection_identity["repository_commit"]
        != calibration_winner_run_manifest["repository"]["commit"]
        or selection_identity["policy_id"] != winner_policy["policy_id"]
        or selection_identity["adapter_source_sha256"]
        != winner_policy["adapter_source_sha256"]
        or selection_identity["selected_policy_config"]
        != _policy_config_without_repeat(winner_policy["config"])
        or selection_identity["geometry_sha256"]
        != sha256_json(calibration_winner_run_manifest["geometry"])
        or selection_identity["capacity_bytes"]
        != calibration_winner_run_manifest["capacity_bytes"]
    ):
        raise ContractError(
            "alpha selection does not bind the supplied calibration winner"
        )
    if (
        candidate_run_manifest["trace_role"] != "heldout"
        or candidate_run_manifest["repository"]["commit"]
        != selection_identity["repository_commit"]
        or candidate_run_manifest["capacity_bytes"]
        != selection_identity["capacity_bytes"]
        or sha256_json(candidate_run_manifest["geometry"])
        != selection_identity["geometry_sha256"]
        or candidate_policy["policy_id"] != selection_identity["policy_id"]
        or candidate_policy["adapter_source_sha256"]
        != selection_identity["adapter_source_sha256"]
        or _policy_config_without_repeat(candidate_policy["config"])
        != selection_identity["selected_policy_config"]
    ):
        raise ContractError(
            "heldout candidate differs from the calibration-frozen winner"
        )


def compare_policy_evaluations(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    cost_profile: Mapping[str, Any],
    cost_profile_sha256: str,
    cost_samples: Sequence[Mapping[str, Any]],
    cost_samples_sha256: str,
    baseline_decision_rows: Sequence[Mapping[str, Any]],
    baseline_decision_trace_sha256: str,
    baseline_run_manifest: Mapping[str, Any],
    baseline_run_manifest_sha256: str,
    candidate_decision_rows: Sequence[Mapping[str, Any]],
    candidate_decision_trace_sha256: str,
    candidate_run_manifest: Mapping[str, Any],
    candidate_run_manifest_sha256: str,
    bounded_belady_decision_rows: Sequence[Mapping[str, Any]],
    bounded_belady_decision_trace_sha256: str,
    bounded_belady_run_manifest: Mapping[str, Any],
    bounded_belady_run_manifest_sha256: str,
    heldout_trace_requests: Sequence[Mapping[str, Any]] | None = None,
    heldout_trace_manifest: Mapping[str, Any] | None = None,
    heldout_trace_manifest_sha256: str | None = None,
    heldout_model_path: Path | None = None,
    alpha_selection: Mapping[str, Any] | None = None,
    alpha_selection_sha256: str | None = None,
    calibration_winner_run_manifest: Mapping[str, Any] | None = None,
    calibration_winner_run_manifest_sha256: str | None = None,
    require_source_reproduction: bool = False,
) -> dict[str, Any]:
    """Reconstruct and compare LRU, candidate, and bounded Belady runs.

    This public entry intentionally accepts no evaluation artifacts.  A caller
    must provide the common access/manifest/cost authority and the raw decision
    trace plus run manifest for each role, so qualification cannot be claimed
    from editable aggregate JSON.
    """
    baseline = analyze_policy_run(
        access_rows=access_rows,
        access_manifest=access_manifest,
        decision_rows=baseline_decision_rows,
        run_manifest=baseline_run_manifest,
        access_manifest_sha256=access_manifest_sha256,
        decision_trace_sha256=baseline_decision_trace_sha256,
        run_manifest_sha256=baseline_run_manifest_sha256,
        cost_profile=cost_profile,
        cost_profile_sha256=cost_profile_sha256,
        cost_samples=cost_samples,
        cost_samples_sha256=cost_samples_sha256,
    )
    candidate = analyze_policy_run(
        access_rows=access_rows,
        access_manifest=access_manifest,
        decision_rows=candidate_decision_rows,
        run_manifest=candidate_run_manifest,
        access_manifest_sha256=access_manifest_sha256,
        decision_trace_sha256=candidate_decision_trace_sha256,
        run_manifest_sha256=candidate_run_manifest_sha256,
        cost_profile=cost_profile,
        cost_profile_sha256=cost_profile_sha256,
        cost_samples=cost_samples,
        cost_samples_sha256=cost_samples_sha256,
    )
    bounded_belady = analyze_policy_run(
        access_rows=access_rows,
        access_manifest=access_manifest,
        decision_rows=bounded_belady_decision_rows,
        run_manifest=bounded_belady_run_manifest,
        access_manifest_sha256=access_manifest_sha256,
        decision_trace_sha256=bounded_belady_decision_trace_sha256,
        run_manifest_sha256=bounded_belady_run_manifest_sha256,
        cost_profile=cost_profile,
        cost_profile_sha256=cost_profile_sha256,
        cost_samples=cost_samples,
        cost_samples_sha256=cost_samples_sha256,
    )
    heldout_source_verified = False
    source_reproduced = False
    if candidate["identity"]["trace_role"] == "heldout":
        if (
            heldout_trace_requests is None
            or heldout_trace_manifest is None
            or heldout_trace_manifest_sha256 is None
            or heldout_model_path is None
            or alpha_selection is None
            or alpha_selection_sha256 is None
            or calibration_winner_run_manifest is None
            or calibration_winner_run_manifest_sha256 is None
        ):
            raise ContractError(
                "heldout comparison requires upstream trace/tokenizer and "
                "calibration preregistration authority"
            )
        validate_policy_heldout_access_authority(
            access_rows=access_rows,
            access_manifest=access_manifest,
            trace_requests=heldout_trace_requests,
            trace_manifest=heldout_trace_manifest,
            trace_manifest_sha256=heldout_trace_manifest_sha256,
            model_path=heldout_model_path,
        )
        _validate_heldout_preregistration(
            alpha_selection=alpha_selection,
            alpha_selection_sha256=alpha_selection_sha256,
            calibration_winner_run_manifest=calibration_winner_run_manifest,
            calibration_winner_run_manifest_sha256=(
                calibration_winner_run_manifest_sha256
            ),
            candidate_run_manifest=candidate_run_manifest,
        )
        heldout_source_verified = True
    if (
        require_source_reproduction
        or candidate["identity"]["trace_role"] == "heldout"
    ):
        for role, decisions, run in (
            ("baseline", baseline_decision_rows, baseline_run_manifest),
            ("candidate", candidate_decision_rows, candidate_run_manifest),
            (
                "bounded_belady",
                bounded_belady_decision_rows,
                bounded_belady_run_manifest,
            ),
        ):
            _assert_run_reproduces_from_sources(
                role=role,
                access_rows=access_rows,
                access_manifest=access_manifest,
                decision_rows=decisions,
                run_manifest=run,
                cost_profile=cost_profile,
            )
        source_reproduced = True
    return _compare_reconstructed_evaluations(
        baseline=baseline,
        candidate=candidate,
        bounded_belady=bounded_belady,
        baseline_sha256=sha256_json(baseline),
        candidate_sha256=sha256_json(candidate),
        bounded_belady_sha256=sha256_json(bounded_belady),
        identity_match=_same_comparison_identity(
            baseline,
            candidate,
            bounded_belady,
            access_manifest=access_manifest,
            access_manifest_sha256=access_manifest_sha256,
            cost_profile_sha256=cost_profile_sha256,
            baseline_run_manifest=baseline_run_manifest,
            candidate_run_manifest=candidate_run_manifest,
            bounded_belady_run_manifest=bounded_belady_run_manifest,
        ),
        heldout_source_verified=heldout_source_verified,
        source_reproduced=source_reproduced,
    )


def _compare_reconstructed_evaluations(
    *,
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    bounded_belady: Mapping[str, Any],
    baseline_sha256: str,
    candidate_sha256: str,
    bounded_belady_sha256: str,
    identity_match: bool,
    heldout_source_verified: bool,
    source_reproduced: bool = False,
) -> dict[str, Any]:
    """Apply comparison gates to evaluations regenerated from raw authority."""
    for report in (baseline, candidate, bounded_belady):
        validate_policy_evaluation(report)
    if baseline["identity"]["policy_id"] != "lru-reference.v1":
        raise ContractError("policy comparison baseline must be lru-reference.v1")
    if not bounded_belady["qualification"]["oracle_policy"]:
        raise ContractError("policy comparison ceiling must be an oracle evaluation")

    baseline_overall = baseline["metrics"]["overall"]
    candidate_overall = candidate["metrics"]["overall"]
    belady_overall = bounded_belady["metrics"]["overall"]
    baseline_net = baseline["metrics"]["cost"]["net_prefix_saved_us"]
    candidate_net = candidate["metrics"]["cost"]["net_prefix_saved_us"]
    net_delta = (
        float(candidate_net) - float(baseline_net)
        if candidate_net is not None and baseline_net is not None
        else None
    )
    baseline_rate = baseline_overall["continuous_prefix_hit_rate"]
    candidate_rate = candidate_overall["continuous_prefix_hit_rate"]
    continuous_prefix_gain_rate = (
        float(candidate_rate) - float(baseline_rate)
        if candidate_rate is not None and baseline_rate is not None
        else None
    )
    baseline_p95 = baseline["metrics"].get(
        "decision_timing",
        baseline["metrics"]["decision_cpu"],
    )["p95_ns"]
    candidate_p95 = candidate["metrics"].get(
        "decision_timing",
        candidate["metrics"]["decision_cpu"],
    )["p95_ns"]
    gates = {
        "identity_match": identity_match,
        # This is an authority precondition, not evidence that a heldout trace
        # was executed.  Calibration/diagnostic traces satisfy it because no
        # heldout authority is required for those roles.
        "heldout_authority_satisfied_if_required": (
            candidate["identity"]["trace_role"] != "heldout"
            or heldout_source_verified
        ),
        "primary_capacity_and_mode": (
            candidate["identity"]["capacity_bytes"] == 1_073_479_680
            and candidate["identity"]["replay_mode"]
            == "logical_production_bounded"
        ),
        "candidate_non_oracle": (
            not baseline["qualification"]["oracle_policy"]
            and not candidate["qualification"]["oracle_policy"]
            and bounded_belady["qualification"]["oracle_policy"]
        ),
        "repository_clean": all(
            report["qualification"]["repository_clean"]
            for report in (baseline, candidate, bounded_belady)
        ),
        "fallback_free": all(
            report["qualification"]["fallback_free"]
            for report in (baseline, candidate, bounded_belady)
        ),
        "semantic_stable": (
            source_reproduced
            or all(
                report["qualification"]["semantic_stable"]
                for report in (baseline, candidate, bounded_belady)
            )
        ),
        "cost_available": all(
            report["qualification"]["cost_available"]
            for report in (baseline, candidate, bounded_belady)
        ),
        "continuous_prefix_above_lru": (
            candidate_overall["continuous_prefix_hit_tokens"]
            > baseline_overall["continuous_prefix_hit_tokens"]
        ),
        "calibration_minimum_continuous_prefix_gain": (
            continuous_prefix_gain_rate is not None
            and continuous_prefix_gain_rate
            >= CALIBRATION_MIN_CONTINUOUS_PREFIX_GAIN_RATE
        ),
        "candidate_total_wall_p95_within_lru_3x": (
            baseline_p95 is not None
            and candidate_p95 is not None
            and float(candidate_p95)
            <= float(baseline_p95)
            * MAX_CANDIDATE_TOTAL_WALL_P95_RATIO_VS_LRU
        ),
        "net_prefix_saved_above_lru": (
            net_delta is not None and net_delta > 0
        ),
        "does_not_exceed_bounded_belady_ordinary_ceiling": (
            candidate_overall["continuous_prefix_hit_tokens"]
            <= belady_overall["ordinary_hit_tokens"]
        ),
    }
    gates["logical_replay_candidate_eligible"] = all(gates.values())
    gates["native_ab_qualified"] = False

    warnings: list[str] = []
    for dimension in ("by_phase", "by_scenario"):
        baseline_segments = baseline["metrics"][dimension]
        candidate_segments = candidate["metrics"][dimension]
        for name in sorted(set(baseline_segments) & set(candidate_segments)):
            baseline_rate = baseline_segments[name]["continuous_prefix_hit_rate"]
            candidate_rate = candidate_segments[name]["continuous_prefix_hit_rate"]
            if (
                baseline_rate is not None
                and candidate_rate is not None
                and baseline_rate > 0
                and candidate_rate < baseline_rate * 0.95
            ):
                warnings.append(
                    f"{dimension}.{name}: continuous prefix hit rate regresses by more than 5%"
                )
    report = {
        "schema_version": POLICY_COMPARISON_SCHEMA_VERSION,
        "identity": {
            "baseline_evaluation_sha256": baseline_sha256,
            "candidate_evaluation_sha256": candidate_sha256,
            "bounded_belady_evaluation_sha256": bounded_belady_sha256,
            "trace_role": candidate["identity"]["trace_role"],
            "gate_contract": {
                "continuous_prefix_gain_min_pp": 0.25,
                "candidate_total_wall_p95_max_lru_ratio": (
                    MAX_CANDIDATE_TOTAL_WALL_P95_RATIO_VS_LRU
                ),
                "scope": "frozen_calibration_thresholds_consumed_unchanged_by_heldout",
            },
        },
        "deltas": {
            "ordinary_hit_tokens_vs_lru": (
                candidate_overall["ordinary_hit_tokens"]
                - baseline_overall["ordinary_hit_tokens"]
            ),
            "continuous_prefix_hit_tokens_vs_lru": (
                candidate_overall["continuous_prefix_hit_tokens"]
                - baseline_overall["continuous_prefix_hit_tokens"]
            ),
            "continuous_prefix_hit_tokens_below_belady_ordinary_ceiling": (
                belady_overall["ordinary_hit_tokens"]
                - candidate_overall["continuous_prefix_hit_tokens"]
            ),
            # Ordinary Belady remains the mathematical ceiling gate.  Export
            # the like-for-like continuous metric separately so prefix-policy
            # headroom is not hidden by that conservative upper bound.
            "continuous_prefix_hit_tokens_below_belady_continuous": (
                belady_overall["continuous_prefix_hit_tokens"]
                - candidate_overall["continuous_prefix_hit_tokens"]
            ),
            "decision_cpu_us_vs_lru": (
                candidate["metrics"]["decision_cpu"]["sum_ns"]
                - baseline["metrics"]["decision_cpu"]["sum_ns"]
            )
            / 1_000.0,
            "decision_total_wall_us_vs_lru": (
                float(candidate["metrics"].get(
                    "decision_timing",
                    candidate["metrics"]["decision_cpu"],
                )["sum_ns"])
                - float(baseline["metrics"].get(
                    "decision_timing",
                    baseline["metrics"]["decision_cpu"],
                )["sum_ns"])
            )
            / 1_000.0,
            "continuous_prefix_hit_rate_pp_vs_lru": (
                continuous_prefix_gain_rate * 100.0
                if continuous_prefix_gain_rate is not None
                else None
            ),
            "net_prefix_saved_us_vs_lru": net_delta,
        },
        "gates": gates,
        "warnings": warnings,
    }
    validate_policy_comparison(report)
    return report


def select_prefix_density_alpha(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    cost_profile: Mapping[str, Any],
    cost_profile_sha256: str,
    cost_samples: Sequence[Mapping[str, Any]],
    cost_samples_sha256: str,
    decision_rows_by_alpha: Mapping[int, Sequence[Mapping[str, Any]]],
    decision_trace_sha256_by_alpha: Mapping[int, str],
    run_manifests_by_alpha: Mapping[int, Mapping[str, Any]],
    run_manifest_sha256_by_alpha: Mapping[int, str],
    calibration_trace_requests: Sequence[Mapping[str, Any]] | None = None,
    calibration_trace_manifest: Mapping[str, Any] | None = None,
    calibration_trace_manifest_sha256: str | None = None,
    calibration_model_path: Path | None = None,
) -> dict[str, Any]:
    """Rebuild the frozen alpha grid before applying its selection rule."""
    required_alphas = {1, 2, 3}
    if any(
        set(values) != required_alphas
        for values in (
            decision_rows_by_alpha,
            decision_trace_sha256_by_alpha,
            run_manifests_by_alpha,
            run_manifest_sha256_by_alpha,
        )
    ):
        raise ContractError("prefix-density calibration requires alpha 1, 2, and 3")
    if (
        calibration_trace_requests is None
        or calibration_trace_manifest is None
        or calibration_trace_manifest_sha256 is None
        or calibration_model_path is None
    ):
        raise ContractError(
            "prefix-density calibration requires upstream "
            "trace/tokenizer authority"
        )
    validate_policy_calibration_access_authority(
        access_rows=access_rows,
        access_manifest=access_manifest,
        trace_requests=calibration_trace_requests,
        trace_manifest=calibration_trace_manifest,
        trace_manifest_sha256=calibration_trace_manifest_sha256,
        model_path=calibration_model_path,
    )
    for alpha in (1, 2, 3):
        _assert_run_reproduces_from_sources(
            role="candidate",
            access_rows=access_rows,
            access_manifest=access_manifest,
            decision_rows=decision_rows_by_alpha[alpha],
            run_manifest=run_manifests_by_alpha[alpha],
            cost_profile=cost_profile,
        )
    evaluations_by_alpha = {
        alpha: analyze_policy_run(
            access_rows=access_rows,
            access_manifest=access_manifest,
            decision_rows=decision_rows_by_alpha[alpha],
            run_manifest=run_manifests_by_alpha[alpha],
            access_manifest_sha256=access_manifest_sha256,
            decision_trace_sha256=decision_trace_sha256_by_alpha[alpha],
            run_manifest_sha256=run_manifest_sha256_by_alpha[alpha],
            cost_profile=cost_profile,
            cost_profile_sha256=cost_profile_sha256,
            cost_samples=cost_samples,
            cost_samples_sha256=cost_samples_sha256,
        )
        for alpha in (1, 2, 3)
    }
    evaluation_sha256_by_alpha = {
        alpha: sha256_json(evaluation)
        for alpha, evaluation in evaluations_by_alpha.items()
    }
    _validate_shared_alpha_authority(
        access_manifest=access_manifest,
        access_manifest_sha256=access_manifest_sha256,
        cost_profile_sha256=cost_profile_sha256,
        run_manifests_by_alpha=run_manifests_by_alpha,
    )
    return _select_reconstructed_prefix_density_alpha(
        evaluations_by_alpha=evaluations_by_alpha,
        evaluation_sha256_by_alpha=evaluation_sha256_by_alpha,
        run_manifests_by_alpha=run_manifests_by_alpha,
        run_manifest_sha256_by_alpha=run_manifest_sha256_by_alpha,
    )


def _validate_shared_alpha_authority(
    *,
    access_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    cost_profile_sha256: str,
    run_manifests_by_alpha: Mapping[int, Mapping[str, Any]],
) -> None:
    """Reject calibration grids that drift in any frozen run identity."""
    trace_identity = access_manifest["trace_identity"]
    expected = (
        access_manifest["access_stream_sha256"],
        access_manifest_sha256,
        trace_identity["trace_sha256"],
        trace_identity.get("layout_variant", "canonical"),
        trace_identity.get("layout_contract_sha256"),
        sha256_json(access_manifest["geometry"]),
        "calibration",
        "logical_production_bounded",
        cost_profile_sha256,
    )
    repository_commit: str | None = None
    capacity_bytes: int | None = None
    for alpha in (1, 2, 3):
        run_manifest = run_manifests_by_alpha[alpha]
        inputs = run_manifest["inputs"]
        current = (
            inputs["access_stream_sha256"],
            inputs["access_manifest_sha256"],
            inputs["trace_sha256"],
            inputs["layout_variant"],
            inputs["layout_contract_sha256"],
            sha256_json(run_manifest["geometry"]),
            run_manifest["trace_role"],
            run_manifest["replay_mode"],
            inputs["cost_profile_sha256"],
        )
        if current != expected:
            raise ContractError("prefix-density alpha runs do not share frozen authority")
        if repository_commit is None:
            repository_commit = run_manifest["repository"]["commit"]
            capacity_bytes = int(run_manifest["capacity_bytes"])
        elif (
            run_manifest["repository"]["commit"] != repository_commit
            or int(run_manifest["capacity_bytes"]) != capacity_bytes
        ):
            raise ContractError("prefix-density alpha runs differ in commit or capacity")


def _select_reconstructed_prefix_density_alpha(
    *,
    evaluations_by_alpha: Mapping[int, Mapping[str, Any]],
    evaluation_sha256_by_alpha: Mapping[int, str],
    run_manifests_by_alpha: Mapping[int, Mapping[str, Any]],
    run_manifest_sha256_by_alpha: Mapping[int, str],
) -> dict[str, Any]:
    """Apply the frozen one-shot rule to evaluations rebuilt from authority."""
    frozen_identity: tuple[Any, ...] | None = None
    rows: list[dict[str, Any]] = []
    for alpha in (1, 2, 3):
        evaluation = evaluations_by_alpha[alpha]
        validate_policy_evaluation(evaluation)
        identity = evaluation["identity"]
        if (
            identity["policy_id"] != "lhd-inspired-prefix-density.v3"
            or identity["trace_role"] != "calibration"
            or identity["replay_mode"] != "logical_production_bounded"
            or identity["policy_config"].get("alpha") != alpha
        ):
            raise ContractError("prefix-density alpha evaluation identity is invalid")
        qualification = evaluation["qualification"]
        if (
            qualification["oracle_policy"]
            or not qualification["repository_clean"]
            or not qualification["fallback_free"]
            or not qualification["semantic_stable"]
            or not qualification["cost_available"]
            or not qualification["logical_replay_candidate_eligible"]
        ):
            raise ContractError(
                "prefix-density alpha grid contains an unqualified run"
            )
        current_identity = (
            identity["access_stream_sha256"],
            identity["replay_mode"],
            identity["capacity_bytes"],
            identity["geometry_sha256"],
            identity["cost_profile_sha256"],
        )
        if frozen_identity is None:
            frozen_identity = current_identity
        elif current_identity != frozen_identity:
            raise ContractError("prefix-density alpha evaluations do not share inputs")
        net = evaluation["metrics"]["cost"]["net_prefix_saved_us"]
        p95 = evaluation["metrics"].get(
            "decision_timing",
            evaluation["metrics"]["decision_cpu"],
        )["p95_ns"]
        if net is None or p95 is None:
            raise ContractError("prefix-density alpha selection requires cost and decisions")
        rows.append(
            {
                "alpha": alpha,
                "net_prefix_saved_us": float(net),
                "decision_cpu_p95_ns": float(p95),
                "evaluation_sha256": evaluation_sha256_by_alpha[alpha],
            }
        )
    rows.sort(
        key=lambda row: (
            -row["net_prefix_saved_us"],
            row["decision_cpu_p95_ns"],
            row["alpha"],
        )
    )
    assert frozen_identity is not None
    selected_alpha = int(rows[0]["alpha"])
    selected_run = run_manifests_by_alpha[selected_alpha]
    selected_config = _policy_config_without_repeat(
        selected_run["policy"]["config"]
    )
    report = {
        "schema_version": POLICY_ALPHA_SELECTION_SCHEMA_VERSION,
        "identity": {
            "access_stream_sha256": frozen_identity[0],
            "replay_mode": frozen_identity[1],
            "capacity_bytes": frozen_identity[2],
            "geometry_sha256": frozen_identity[3],
            "evaluation_sha256_by_alpha": {
                str(alpha): evaluation_sha256_by_alpha[alpha]
                for alpha in (1, 2, 3)
            },
            "repository_commit": selected_run["repository"]["commit"],
            "policy_id": selected_run["policy"]["policy_id"],
            "adapter_source_sha256": selected_run["policy"][
                "adapter_source_sha256"
            ],
            "selected_policy_config": selected_config,
            "selected_run_manifest_sha256": run_manifest_sha256_by_alpha[
                selected_alpha
            ],
        },
        "ranking": rows,
        "selected_alpha": selected_alpha,
        "selection_rule": (
            "max_net_prefix_saved_us_then_min_decision_cpu_p95_ns_then_min_alpha"
        ),
    }
    validate_policy_alpha_selection(report)
    return report
