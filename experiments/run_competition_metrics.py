#!/usr/bin/env python3
"""Run competition-grade throughput and effective-context measurements.

Throughput follows the online-serving convention used by ``vllm bench serve``:
Poisson arrivals, explicit TTFT/E2E SLOs, and a binary search for maximum
sustainable request goodput. Effective context measures the largest reusable
KV working set at a fixed per-request context length, using exponential
bracketing and binary search over unique filler requests.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Collection

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.runtime.adaptive_metrics import (
    _analyze_trace_outputs,
    _apply_cross_mode_output_diagnostics,
    _finalize_reuse_ledger,
    _boundary_points,
    _cross_mode_output_equivalence,
    _median_point_fields,
    _pareto_relations,
    _policy_events_by_phase,
    _system_overhead,
    _trace_request_match,
    build_native_physical_prefix_reuse,
)
from src.runtime.artifacts import (
    load_jsonl_objects,
    sha256_file,
    write_sha256_manifest as _write_sha256_manifest,
)
from src.runtime.adaptive_trace import (
    POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION,
    SCENARIOS,
    TRACE_SCHEMA_VERSION_V2,
    TRACE_SCHEMA_VERSION_V3,
    build_manifest,
    generate_trace,
    load_trace,
    validate_formal_mixed_trace,
    validate_formal_v3_manifest_contract,
    verify_formal_token_lcp,
    verify_canonical_token_lcp,
    validate_versioned_arrival_manifest,
    write_trace_bundle,
)
from src.runtime.competition_metrics import (
    build_competition_scorecard,
    relative_improvement,
    search_integer_boundary,
    search_sustainable_rate,
)
from src.runtime.saver_bench import (
    _SAVER_CAPACITY_CONNECTOR_MODULE,
    _SAVER_CAPACITY_CONNECTOR_NAME,
    _SystemMetricsSampler,
    _combine_lmcache_snapshots,
    _collect_saver_internals,
    _delta_lmcache_metrics,
    _load_config,
    _parse_lmcache_prometheus,
    _single_result_store_frontier_config,
    _single_result_store_probation_config,
    _start_server,
    _terminate_owned_server,
)
from src.saver.engine.tier_exchange import TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY
from src.saver.engine.tier_joint import TIER_JOINT_CHAIN_SURVIVAL_IDENTITY


EXACT_TRACE_REPLAY_SCHEMA_VERSION = "saver.exact-trace-replay.v3"
PROMOTION_SHADOW_TRACE_SHA256 = (
    "a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582"
)
_ARRIVAL_TIMING_DISTRIBUTION_FIELDS = (
    "count",
    "mean",
    "p50",
    "p95",
    "p99",
    "max",
)
_ARRIVAL_TIMING_SEGMENTS = (
    "deadline_wakeup_lag_ms",
    "semaphore_client_queue_ms",
    "semaphore_acquire_to_http_started_ms",
)
_ARRIVAL_TIMING_ROW_FIELDS = {
    "request_id",
    "scheduled_offset_s",
    "deadline_wakeup_offset_s",
    "semaphore_acquired_offset_s",
    "dispatch_offset_s",
    "http_started_offset_s",
    *_ARRIVAL_TIMING_SEGMENTS,
}
_THROUGHPUT_MEASUREMENT_FIELDS = (
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "total_token_throughput",
    "request_goodput",
)


def _throughput_measurement_failures(raw: Any) -> list[str]:
    """Return missing, non-finite, or negative throughput evidence fields."""
    if not isinstance(raw, dict):
        return ["raw"]

    def invalid_fields(source: Any, prefix: str) -> list[str]:
        if not isinstance(source, dict):
            return [prefix.rstrip(".")]
        failures = []
        for field in _THROUGHPUT_MEASUREMENT_FIELDS:
            value = source.get(field)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                failures.append(f"{prefix}{field}")
        return failures

    failures = invalid_fields(raw, "raw.")
    if "steady_state" in raw:
        failures.extend(
            invalid_fields(raw["steady_state"], "raw.steady_state.")
        )
    return failures


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()


def _qualified_commit_evidence(
    args: argparse.Namespace,
    *,
    git_commit: Any,
    git_dirty: Any,
) -> dict[str, Any]:
    """Bind every non-diagnostic point to its qualification commit."""
    actual = str(git_commit or "")
    expected = str(getattr(args, "_qualified_git_commit", None) or "")
    diagnostic = bool(getattr(args, "diagnostic", False))
    connectivity_only = bool(getattr(args, "connectivity_only", False))
    required = not diagnostic
    clean_identified = bool(actual) and git_dirty is False
    matches = bool(expected) and actual == expected
    passed = (
        True
        if not required
        else clean_identified and (matches if not connectivity_only else True)
    )
    if passed:
        reason = ""
    elif not clean_identified:
        reason = (
            "point is not from a clean identified commit: "
            f"actual={actual or 'missing'}, dirty={git_dirty}"
        )
    elif not expected and not connectivity_only:
        reason = "formal point has no qualified commit binding"
    else:
        reason = (
            "point commit differs from qualification: "
            f"expected={expected}, actual={actual}, dirty={git_dirty}"
        )
    return {
        "required": required,
        "passed": passed,
        "expected_commit": expected or None,
        "actual_commit": actual or None,
        "git_dirty": git_dirty,
        "reason": reason,
    }


def _prepare_trace(args: argparse.Namespace, root: Path) -> tuple[Path, dict[str, Any]]:
    """Load or materialize the immutable request content used by every mode."""
    args._trace_token_lcp_verification = None
    if args.trace_path:
        trace_path = Path(args.trace_path).expanduser().resolve()
        requests, manifest = load_trace(trace_path)
        if args.num_prompts is None:
            args.num_prompts = len(requests)
        elif len(requests) != args.num_prompts:
            raise RuntimeError(
                f"trace has {len(requests)} requests, expected {args.num_prompts}"
            )
        canonical = (
            manifest.get("schema_version")
            == POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION
        )
        incompatible = [] if canonical else [
            str(request.get("request_id"))
            for request in requests
            if int(request.get("prompt_tokens", -1)) != args.context_len
            or int(request.get("prefix_tokens", -1)) <= 0
            or int(request.get("prefix_tokens", -1))
            > args.context_len - args.suffix_len
            or int(request.get("suffix_tokens", -1)) < args.suffix_len
            or int(request.get("prefix_tokens", -1))
            + int(request.get("suffix_tokens", -1))
            != int(request.get("prompt_tokens", -1))
            or int(request.get("output_tokens", -1)) != args.output_len
        ]
        if incompatible:
            raise RuntimeError(
                "trace request lengths do not match the formal configuration: "
                + ", ".join(incompatible[:5])
            )
        if canonical:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            args._trace_token_lcp_verification = verify_canonical_token_lcp(
                requests,
                manifest,
                tokenizer,
            )
            args.context_len = max(int(row["prompt_tokens"]) for row in requests)
            args.suffix_len = max(int(row["suffix_tokens"]) for row in requests)
            args.output_len = max(int(row["output_tokens"]) for row in requests)
        elif manifest.get("trace_schema_version") in {
            TRACE_SCHEMA_VERSION_V2,
            TRACE_SCHEMA_VERSION_V3,
        }:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            args._trace_token_lcp_verification = verify_formal_token_lcp(
                requests,
                manifest,
                tokenizer,
            )
        return trace_path, manifest

    if args.num_prompts is None:
        args.num_prompts = 80

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    # Arrival offsets describe the normalized unit-rate schedule. vLLM rescales
    # this same seeded Gamma vector to every offered rate during boundary search.
    requests = generate_trace(
        tokenizer,
        scenario=args.workload_scenario,
        request_count=args.num_prompts,
        context_len=args.context_len,
        suffix_len=args.suffix_len,
        output_len=args.output_len,
        request_rate=1.0,
        seed=args.seed,
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario=args.workload_scenario,
        request_rate=1.0,
        seed=args.seed,
        generator_commit=_git_commit(),
    )
    trace_path, _ = write_trace_bundle(root / "trace", requests, manifest)
    return trace_path, manifest


def _validate_trace_contract(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    """Enforce the workload contract before a formal benchmark can start."""
    if (
        manifest.get("schema_version")
        == POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION
    ):
        verification = getattr(args, "_trace_token_lcp_verification", None) or {}
        if verification.get("verified") is not True:
            raise RuntimeError(
                "canonical workload lacks runtime tokenizer-backed LCP verification"
            )
        return
    if manifest.get("workload_scenario") != args.workload_scenario:
        raise RuntimeError(
            "trace workload scenario does not match --workload-scenario: "
            f"{manifest.get('workload_scenario')!r} != {args.workload_scenario!r}"
        )
    if args.diagnostic or args.workload_scenario != "mixed":
        return
    coverage = validate_formal_mixed_trace(
        requests,
        prefix_catalog=manifest.get("prefix_catalog"),
        prefix_lineage=manifest.get("prefix_lineage"),
        require_prefix_catalog=True,
        trace_schema_version=str(manifest.get("trace_schema_version", "")),
    )
    recorded_coverage = manifest.get("coverage")
    if recorded_coverage != coverage:
        raise RuntimeError(
            "formal mixed trace manifest is missing or disagrees with the "
            "validated composition coverage"
        )
    if manifest.get("trace_schema_version") == TRACE_SCHEMA_VERSION_V3:
        try:
            validate_formal_v3_manifest_contract(manifest, coverage)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
    token_lcp = getattr(args, "_trace_token_lcp_verification", None) or {}
    trace_schema = manifest.get("trace_schema_version")
    if (
        trace_schema in {TRACE_SCHEMA_VERSION_V2, TRACE_SCHEMA_VERSION_V3}
        and token_lcp.get("verified") is not True
    ):
        raise RuntimeError(
            "formal trace lacks runtime tokenizer-backed token-LCP verification"
        )
    if trace_schema == TRACE_SCHEMA_VERSION_V3 and (
        token_lcp.get("eligible_reuse_verified") is not True
        or token_lcp.get("prefix_lineage_verified") is not True
    ):
        raise RuntimeError(
            "formal trace v3 lacks runtime eligible-reuse or lineage verification"
        )


def _parse_modes(raw: str, *, diagnostic: bool) -> list[str]:
    modes = [part.strip() for part in raw.split(",") if part.strip()]
    formal_modes = {"saver-offload", "lmcache-cpu", "apc", "native"}
    diagnostic_only_modes = {"vllm-cpu-offload"}
    allowed = formal_modes | (diagnostic_only_modes if diagnostic else set())
    invalid = sorted(set(modes) - allowed)
    if invalid or not modes:
        if not diagnostic:
            diagnostic_only = sorted(set(modes) & diagnostic_only_modes)
            if diagnostic_only:
                raise ValueError(
                    "diagnostic-only modes require --diagnostic: "
                    + ", ".join(diagnostic_only)
                )
        raise ValueError(f"invalid modes: {invalid or modes}")
    return modes


def _load_gate_map(items: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--gate-result must use MODE=PATH")
        mode, raw_path = item.split("=", 1)
        result[mode.strip()] = Path(raw_path).expanduser().resolve()
    return result


def _gate_counter(value: Any, *, field: str, positive: bool = False) -> int:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or not float(value).is_integer()
    ):
        raise RuntimeError(f"gate field {field} must be a finite integer")
    result = int(value)
    if result < (1 if positive else 0):
        bound = "positive" if positive else "non-negative"
        raise RuntimeError(f"gate field {field} must be {bound}")
    return result


def _gate_positive_float(value: Any, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise RuntimeError(f"gate has no finite positive {field}")
    return float(value)


def _validate_gate(mode: str, path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("config", {}).get("connector_mode") != mode:
        raise RuntimeError(f"gate connector mismatch for {mode}: {path}")
    if payload.get("phase", {}).get("num_errors", 1) != 0:
        raise RuntimeError(f"gate has request errors for {mode}: {path}")
    if payload.get("validation", {}).get("exact_match") is not True:
        raise RuntimeError(f"gate is not exact for {mode}: {path}")
    commit = str(payload.get("config", {}).get("metrics_git_commit") or "")
    dirty = payload.get("config", {}).get("metrics_git_dirty")
    if not commit or dirty is not False:
        raise RuntimeError(f"gate is not from a clean identified commit for {mode}: {path}")
    metrics = payload.get("metrics", {})
    if metrics.get("cache_hit_valid") is not True:
        raise RuntimeError(f"gate cache-hit metric is invalid for {mode}: {path}")
    try:
        hit_tokens = _gate_counter(
            metrics.get("cache_hit_tokens"), field="cache_hit_tokens"
        )
        eligible_tokens = _gate_counter(
            metrics.get("cache_eligible_tokens"),
            field="cache_eligible_tokens",
            positive=True,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"invalid cache-hit counters for {mode}: {path}: {exc}") from exc
    if hit_tokens > eligible_tokens:
        raise RuntimeError(f"gate cache-hit tokens exceed denominator for {mode}: {path}")
    hit_rate = metrics.get("cache_hit_rate")
    expected_rate = hit_tokens / eligible_tokens
    if (
        not isinstance(hit_rate, (int, float))
        or isinstance(hit_rate, bool)
        or not math.isfinite(float(hit_rate))
        or not 0.0 <= float(hit_rate) <= 1.0
        or abs(float(hit_rate) - expected_rate) > 1e-9
    ):
        raise RuntimeError(f"gate cache-hit ratio is internally inconsistent for {mode}: {path}")
    for field in ("avg_ttft_cold_ms", "avg_ttft_warm_ms"):
        try:
            _gate_positive_float(metrics.get(field), field=field)
        except RuntimeError as exc:
            raise RuntimeError(f"{exc} for {mode}: {path}") from exc
    if mode == "saver-offload":
        gate = payload.get("functional_evidence_gate", {})
        if gate.get("passed") is not True:
            raise RuntimeError(f"SAVER physical gate did not pass: {path}")
        tier_latency = payload.get("saver", {}).get("tier_latency_us", {})
        for event in ("ssd_load_complete", "cpu_to_gpu_complete"):
            try:
                _gate_counter(
                    tier_latency.get(event, {}).get("count"),
                    field=f"saver.tier_latency_us.{event}.count",
                    positive=True,
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"SAVER gate lacks {event} latency samples: {path}: {exc}"
                ) from exc
        saver_tokens = _gate_counter(
            payload.get("saver", {}).get("external_hit_tokens"),
            field="saver.external_hit_tokens",
        )
        external_tokens = _gate_counter(
            metrics.get("external_cache_hit_tokens"),
            field="metrics.external_cache_hit_tokens",
        )
        if (
            metrics.get("cache_hit_metric_source")
            != "saver_external_hit_tokens"
            or hit_tokens != external_tokens
            or hit_tokens != saver_tokens
        ):
            raise RuntimeError(f"SAVER gate cache-hit counters disagree: {path}")
    elif mode == "lmcache-cpu":
        lmcache = payload.get("lmcache", {})
        external_tokens = _gate_counter(
            metrics.get("external_cache_hit_tokens"),
            field="metrics.external_cache_hit_tokens",
        )
        physical_tokens = _gate_counter(
            lmcache.get("hit_tokens"), field="lmcache.hit_tokens"
        )
        retrieve_count = _gate_counter(
            lmcache.get("retrieve_count"),
            field="lmcache.retrieve_count",
            positive=True,
        )
        if (
            metrics.get("cache_hit_metric_source")
            != "lmcache_physical_retrieved_tokens"
            or hit_tokens <= 0
            or hit_tokens != external_tokens
            or hit_tokens != physical_tokens
            or retrieve_count <= 0
        ):
            raise RuntimeError(f"LMCache gate lacks physical retrieve evidence: {path}")
    elif mode == "apc":
        api_tokens = _gate_counter(
            metrics.get("api_cache_hit_tokens"),
            field="metrics.api_cache_hit_tokens",
        )
        external_tokens = _gate_counter(
            metrics.get("external_cache_hit_tokens"),
            field="metrics.external_cache_hit_tokens",
        )
        if (
            metrics.get("cache_hit_metric_source") != "api_cached_tokens"
            or api_tokens <= 0
            or hit_tokens != api_tokens
            or external_tokens != 0
        ):
            raise RuntimeError(f"APC gate lacks consistent physical cached-token evidence: {path}")
    elif mode == "native":
        api_tokens = _gate_counter(
            metrics.get("api_cache_hit_tokens"),
            field="metrics.api_cache_hit_tokens",
        )
        external_tokens = _gate_counter(
            metrics.get("external_cache_hit_tokens"),
            field="metrics.external_cache_hit_tokens",
        )
        if (
            metrics.get("cache_hit_metric_source") != "api_cached_tokens"
            or api_tokens != 0
            or external_tokens != 0
            or hit_tokens != 0
        ):
            raise RuntimeError(f"native gate unexpectedly exercised APC: {path}")
    config = payload.get("config", {})
    return {
        "path": str(path),
        "verified": True,
        "run_id": payload.get("config", {}).get("run_id"),
        "commit": commit,
        "dirty": dirty,
        "exact_match": True,
        "model_identity": {
            key: config.get(key)
            for key in ("model", "model_path", "served_model_name")
        },
        # Qualification workloads may need mode-specific pressure: for
        # example, SAVER must reach SSD while LMCache CPU must retain a
        # recoverable prefix. Formal comparisons are made by this orchestrator
        # with one shared args object, not by comparing gate timings.
        "qualification_config": {
            key: config.get(key)
            for key in (
                "workload",
                "context_len",
                "output_len",
                "gpu_util",
                "workload_gpu_blocks",
                "capacity_fillers",
                "max_model_len",
                "max_num_seqs",
                "lmcache_cpu_gb",
                "saver_ssd_gb",
            )
        },
        "kv_cache_hit": {
            "rate": metrics.get("cache_hit_rate"),
            "tokens": metrics.get("cache_hit_tokens"),
            "eligible_tokens": metrics.get("cache_eligible_tokens"),
            "source": metrics.get("cache_hit_metric_source"),
            "valid": metrics.get("cache_hit_valid"),
            "verified": True,
            "unavailable_reason": "",
            "api": {
                "rate": metrics.get("api_cache_hit_rate"),
                "tokens": metrics.get("api_cache_hit_tokens"),
            },
            "external": {
                "rate": metrics.get("external_cache_hit_rate"),
                "tokens": metrics.get("external_cache_hit_tokens"),
            },
        },
        "access_latency": {
            "cold_ttft_ms": metrics.get("avg_ttft_cold_ms"),
            "recovery_ttft_ms": metrics.get("avg_ttft_warm_ms"),
            "cold_e2e_ms": metrics.get("avg_e2e_cold_ms"),
            "recovery_e2e_ms": metrics.get("avg_e2e_warm_ms"),
            "by_phase": metrics.get("latency_by_phase", {}),
            "tier_latency_us": payload.get("saver", {}).get(
                "tier_latency_us", {}
            ),
            "ssd_phase_latency_us": payload.get("saver", {}).get(
                "ssd_phase_latency_us", {}
            ),
            "ssd_durability_counts": payload.get("saver", {}).get(
                "ssd_durability_counts", {}
            ),
            "lmcache_retrieve_mean_latency_us": payload.get("lmcache", {}).get(
                "retrieve_mean_latency_us"
            ),
            "lmcache_retrieve_to_gpu_mean_latency_us": payload.get(
                "lmcache", {}
            ).get("retrieve_to_gpu_mean_latency_us"),
        },
        "recompute_profile": payload.get("phase", {}).get("recompute_profile"),
    }


def _saver_physical_reuse_evidence(saver: dict[str, Any]) -> dict[str, Any]:
    """Classify external reuse without requiring every point to reach SSD."""
    saved_blocks = int(saver.get("save_count", 0) or 0)
    external_tokens = int(saver.get("external_hit_tokens", 0) or 0)
    demote_count = int(saver.get("demote_count", 0) or 0)
    promote_count = int(saver.get("promote_count", 0) or 0)
    tier_chain = saver.get("observed_window_tier_chain", {})
    ssd_gpu_completed = int(
        tier_chain.get("ssd_to_gpu_completed_keys", 0) or 0
    )
    physical_reuse = external_tokens > 0 and (
        saved_blocks > 0 or promote_count > 0
    )
    ssd_roundtrip = demote_count > 0 and promote_count > 0
    return {
        "passed": physical_reuse,
        "saved_blocks": saved_blocks,
        "external_hit_tokens": external_tokens,
        "demote_count": demote_count,
        "promote_count": promote_count,
        "ssd_to_gpu_completed_keys": ssd_gpu_completed,
        "reuse_tier": (
            "ssd"
            if physical_reuse and ssd_gpu_completed > 0
            else "cpu"
            if physical_reuse and promote_count == 0
            else "cpu_or_ssd_unattributed"
            if physical_reuse
            else None
        ),
        "ssd_roundtrip_exercised": ssd_roundtrip,
    }


def _promotion_shadow_evidence(
    saver: dict[str, Any],
    raw: dict[str, Any],
    recompute_profile: dict[str, Any] | None,
    *,
    required: bool,
) -> dict[str, Any]:
    """Select at most one execution-data-plane route from audited headroom.

    The four values are deliberately ceilings, not performance claims.  A
    candidate is unlocked only when its observable ceiling reaches 5% of the
    steady wall-clock window.  Missing attribution fails closed.
    """

    priority = (
        "completion_queue",
        "shared_zero_increment_join",
        "producer_supersession",
        "late_cpu_binding",
    )
    if not required:
        return {
            "schema_version": "saver.promotion-shadow-selection.v1",
            "required": False,
            "passed": True,
            "reason": "",
            "decision": "not_requested",
            "selected_route": None,
        }
    funnel = saver.get("promotion_execution_funnel")
    if not isinstance(funnel, dict):
        return {
            "schema_version": "saver.promotion-shadow-selection.v1",
            "required": True,
            "passed": False,
            "reason": "promotion execution funnel is missing",
            "decision": "invalid",
            "selected_route": None,
        }
    reasons: list[str] = []
    if funnel.get("available") is not True:
        reasons.append("promotion execution funnel is unavailable")
    if funnel.get("valid") is not True:
        reasons.extend(
            str(reason)
            for reason in funnel.get("invalid_reasons", [])
            if str(reason)
        )
    if funnel.get("aggregate_external_hit_excluded") is not True:
        reasons.append("aggregate external hit was not explicitly excluded")
    steady = raw.get("steady_state")
    duration_s = (
        steady.get("duration") if isinstance(steady, dict) else None
    )
    try:
        duration_s = float(duration_s)
    except (TypeError, ValueError):
        duration_s = -1.0
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        reasons.append("steady-state duration is missing or invalid")

    opportunities = funnel.get("opportunities")
    if not isinstance(opportunities, dict):
        opportunities = {}
        reasons.append("promotion opportunity summaries are missing")
    potential_us: dict[str, float | None] = {}
    for route in priority:
        row = opportunities.get(route)
        value = (
            row.get("conservative_potential_us")
            if isinstance(row, dict)
            else None
        )
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = -1.0
        potential_us[route] = (
            numeric if math.isfinite(numeric) and numeric >= 0.0 else None
        )

    request_ids = raw.get("request_ids")
    warmup_excluded = (
        steady.get("warmup_requests_excluded")
        if isinstance(steady, dict)
        else None
    )
    request_id_resolution = {
        route: {
            "direct": 0,
            "cmpl_exact": 0,
            "cmpl_envelope": 0,
            "unmatched": 0,
            "ambiguous": 0,
            "invalid": 0,
        }
        for route in (
            "shared_zero_increment_join",
            "producer_supersession",
            "late_cpu_binding",
        )
    }
    if (
        not isinstance(request_ids, list)
        or not all(isinstance(value, str) and value for value in request_ids)
        or len(set(request_ids)) != len(request_ids)
        or not isinstance(warmup_excluded, int)
        or isinstance(warmup_excluded, bool)
        or warmup_excluded < 0
        or warmup_excluded >= len(request_ids)
    ):
        reasons.append("steady-state request identity boundary is invalid")
        request_index: dict[str, int] = {}
        steady_start_index = 0
    else:
        request_index = {
            request_id: index for index, request_id in enumerate(request_ids)
        }
        steady_start_index = warmup_excluded

    def resolve_steady_request(
        request_id: Any, route: str
    ) -> bool | None:
        """Resolve exact/vLLM-envelope IDs without silently dropping events."""
        if not isinstance(request_id, str) or not request_id:
            request_id_resolution[route]["invalid"] += 1
            reasons.append(f"{route} request identity is malformed")
            return None
        index, resolution = _trace_request_match(request_id, request_index)
        request_id_resolution[route][resolution] += 1
        if index is None:
            reasons.append(f"{route} request identity is {resolution}")
            return None
        return index >= steady_start_index

    def union_us(intervals: list[tuple[int, int]]) -> float:
        ordered = sorted(
            (start, finish)
            for start, finish in intervals
            if start > 0 and finish > start
        )
        if not ordered:
            return 0.0
        total_ns = 0
        active_start, active_finish = ordered[0]
        for start, finish in ordered[1:]:
            if start <= active_finish:
                active_finish = max(active_finish, finish)
                continue
            total_ns += active_finish - active_start
            active_start, active_finish = start, finish
        total_ns += active_finish - active_start
        return total_ns / 1_000.0

    for route in ("shared_zero_increment_join", "producer_supersession"):
        row = opportunities.get(route, {})
        observations = (
            row.get("interval_observations", [])
            if isinstance(row, dict)
            else None
        )
        unresolved = (
            int(row.get("unresolved_event_count", 0) or 0)
            if isinstance(row, dict)
            else 1
        )
        if not isinstance(observations, list) or unresolved:
            potential_us[route] = None
            continue
        intervals: list[tuple[int, int]] = []
        valid = True
        for observation in observations:
            try:
                start_ns = int(observation["start_timestamp_ns"])
                finish_ns = int(observation["finish_timestamp_ns"])
            except (KeyError, TypeError, ValueError):
                valid = False
                break
            if route == "producer_supersession":
                raw_beneficiaries = observation.get("beneficiary_request_ids")
                if (
                    not isinstance(raw_beneficiaries, list)
                    or not raw_beneficiaries
                    or not all(
                        isinstance(value, str) and value
                        for value in raw_beneficiaries
                    )
                ):
                    valid = False
                    break
                beneficiary_memberships = [
                    resolve_steady_request(value, route)
                    for value in raw_beneficiaries
                ]
                if any(value is None for value in beneficiary_memberships):
                    valid = False
                    break
                belongs_to_steady = any(beneficiary_memberships)
            else:
                belongs_to_steady = resolve_steady_request(
                    observation.get("request_id"), route
                )
                if belongs_to_steady is None:
                    valid = False
                    break
            if start_ns <= 0 or finish_ns <= start_ns:
                valid = False
                break
            if belongs_to_steady:
                intervals.append((start_ns, finish_ns))
        potential_us[route] = union_us(intervals) if valid else None

    late_row = opportunities.get("late_cpu_binding", {})
    late_observations = (
        late_row.get("observations", [])
        if isinstance(late_row, dict)
        else None
    )
    try:
        profile_us = float(
            (recompute_profile or {})["saver_recompute_cost_us"]
        )
        profile_tokens = int(
            (recompute_profile or {})["saver_recompute_tokens"]
        )
    except (KeyError, TypeError, ValueError):
        profile_us = -1.0
        profile_tokens = 0
    late_intervals: list[tuple[int, int]] = []
    late_derivable = isinstance(late_observations, list)
    if late_derivable:
        for observation in late_observations:
            if not isinstance(observation, dict):
                late_derivable = False
                break
            belongs_to_steady = resolve_steady_request(
                observation.get("request_id"), "late_cpu_binding"
            )
            if belongs_to_steady is None:
                late_derivable = False
                break
            if not belongs_to_steady:
                continue
            recompute_us = observation.get("recompute_cost_us")
            if recompute_us is None:
                try:
                    saved_tokens = int(observation["saved_tokens"])
                except (KeyError, TypeError, ValueError):
                    late_derivable = False
                    break
                if (
                    saved_tokens <= 0
                    or not math.isfinite(profile_us)
                    or profile_us <= 0.0
                    or profile_tokens <= 0
                ):
                    late_derivable = False
                    break
                recompute_ceiling_us = profile_us * saved_tokens / profile_tokens
            else:
                try:
                    recompute_ceiling_us = float(recompute_us)
                except (TypeError, ValueError):
                    late_derivable = False
                    break
            load_us = observation.get("load_cost_us")
            try:
                load_floor_us = 0.0 if load_us is None else float(load_us)
                event_ns = int(observation["timestamp_ns"])
            except (KeyError, TypeError, ValueError):
                late_derivable = False
                break
            if (
                not math.isfinite(recompute_ceiling_us)
                or recompute_ceiling_us < 0.0
                or not math.isfinite(load_floor_us)
                or load_floor_us < 0.0
                or event_ns <= 0
            ):
                late_derivable = False
                break
            ceiling_us = max(0.0, recompute_ceiling_us - load_floor_us)
            late_intervals.append(
                (event_ns, event_ns + int(ceiling_us * 1_000.0))
            )
    potential_us["late_cpu_binding"] = (
        union_us(late_intervals) if late_derivable else None
    )

    completion = opportunities.get("completion_queue", {})
    if (
        not isinstance(completion, dict)
        or completion.get("summary_seen") is not True
    ):
        reasons.append("SSD completion polling summary is missing")
    missing_routes = [
        route for route, value in potential_us.items() if value is None
    ]
    if missing_routes:
        reasons.append(
            "unresolved promotion headroom: " + ", ".join(missing_routes)
        )
    completion_observation_us = (
        completion.get("observation_elapsed_us")
        if isinstance(completion, dict)
        else None
    )
    try:
        completion_observation_us = float(completion_observation_us)
    except (TypeError, ValueError):
        completion_observation_us = -1.0
    if (
        not math.isfinite(completion_observation_us)
        or completion_observation_us <= 0.0
    ):
        reasons.append("completion polling observation window is invalid")
    denominator_us = {
        route: (
            completion_observation_us
            if route == "completion_queue"
            else duration_s * 1_000_000.0
        )
        for route in priority
    }
    fractions = {
        route: (
            value / denominator_us[route]
            if value is not None
            and denominator_us[route] > 0.0
            else None
        )
        for route, value in potential_us.items()
    }
    if reasons:
        return {
            "schema_version": "saver.promotion-shadow-selection.v1",
            "required": True,
            "passed": False,
            "reason": "; ".join(sorted(set(reasons))),
            "decision": "invalid",
            "selected_route": None,
            "steady_duration_s": duration_s if duration_s > 0.0 else None,
            "potential_us": potential_us,
            "route_denominator_us": denominator_us,
            "headroom_fraction": fractions,
            "request_id_resolution": request_id_resolution,
        }

    maximum = max(float(value) for value in fractions.values())
    selected_route = next(
        route
        for route in priority
        if float(fractions[route]) >= maximum - 0.01
    )
    decision = "candidate" if maximum >= 0.05 else "no_go"
    return {
        "schema_version": "saver.promotion-shadow-selection.v1",
        "required": True,
        "passed": True,
        "reason": "",
        "decision": decision,
        "threshold_fraction": 0.05,
        "tie_window_fraction": 0.01,
        "tie_priority": list(priority),
        "selected_route": selected_route if decision == "candidate" else None,
        "maximum_headroom_fraction": maximum,
        "steady_duration_s": duration_s,
        "potential_us": potential_us,
        "route_denominator_us": denominator_us,
        "headroom_fraction": fractions,
        "request_id_resolution": request_id_resolution,
        "interpretation": (
            "selection ceiling only; requires fixed A/B before any performance claim"
        ),
    }


_GHOST_CLOCK_ATTRIBUTION_SCHEMA_VERSION = (
    "saver.external-gpu-source-attribution.v1"
)
_GHOST_CLOCK_LOGICAL_COMPLETION_FIELDS = (
    "completed_logical_blocks",
    "completed_logical_tokens",
)
_GHOST_CLOCK_PHYSICAL_COMPLETION_FIELDS = (
    "completed_physical_key_blocks",
    "completed_physical_key_tokens",
    "worker_cpu_to_gpu_physical_key_blocks",
    "worker_cpu_to_gpu_physical_key_tokens",
)
_GHOST_CLOCK_SOURCE_TOTAL_FIELDS = (
    "cpu_primary_logical_blocks",
    "cpu_primary_logical_tokens",
    "ssd_promotion_logical_blocks",
    "ssd_promotion_logical_tokens",
    "cpu_primary_physical_key_blocks",
    "cpu_primary_physical_key_tokens",
    "ssd_promotion_physical_key_blocks",
    "ssd_promotion_physical_key_tokens",
)


def _ghost_clock_ab_evidence(
    args: argparse.Namespace,
    mode: str,
    saver: Any,
) -> dict[str, Any]:
    """Require the metrics consumer's compact completed-load attribution."""
    requested = mode == "saver-offload" and bool(
        getattr(args, "saver_ghost_clock_ab", False)
    )
    clock_mode = str(
        getattr(args, "saver_ghost_clock_mode", "scheduler")
    ).lower()
    saver_data = saver if isinstance(saver, dict) else {}
    funnel = saver_data.get("promotion_execution_funnel")
    funnel_data = funnel if isinstance(funnel, dict) else {}
    attribution = funnel_data.get("external_gpu_source_attribution")
    attribution_data = attribution if isinstance(attribution, dict) else {}
    totals = {
        field: attribution_data.get(field)
        for field in (
            *_GHOST_CLOCK_LOGICAL_COMPLETION_FIELDS,
            *_GHOST_CLOCK_PHYSICAL_COMPLETION_FIELDS,
            *_GHOST_CLOCK_SOURCE_TOTAL_FIELDS,
        )
    }
    reasons: list[str] = []
    resolved_request_ids: list[str] = []

    def integer(value: Any, *, positive: bool) -> bool:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and (value > 0 if positive else value >= 0)
        )

    if requested:
        if funnel_data.get("available") is not True:
            reasons.append("ghost-clock A/B promotion_execution_funnel is unavailable")
        if funnel_data.get("valid") is not True:
            reasons.append("ghost-clock A/B promotion_execution_funnel is invalid")
        if not isinstance(attribution, dict):
            reasons.append("ghost-clock A/B external_gpu_source_attribution is missing")
        else:
            if (
                attribution_data.get("schema_version")
                != _GHOST_CLOCK_ATTRIBUTION_SCHEMA_VERSION
            ):
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution has an "
                    "unsupported schema_version"
                )
            if attribution_data.get("available") is not True:
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution is unavailable"
                )
            if attribution_data.get("valid") is not True:
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution is invalid"
                )
            invalid_positive_fields = [
                field
                for field in (
                    *_GHOST_CLOCK_LOGICAL_COMPLETION_FIELDS,
                    *_GHOST_CLOCK_PHYSICAL_COMPLETION_FIELDS,
                )
                if not integer(attribution_data.get(field), positive=True)
            ]
            invalid_source_fields = [
                field
                for field in _GHOST_CLOCK_SOURCE_TOTAL_FIELDS
                if not integer(attribution_data.get(field), positive=False)
            ]
            if invalid_positive_fields:
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution requires "
                    "positive completion fields: "
                    + ", ".join(invalid_positive_fields)
                )
            if invalid_source_fields:
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution requires "
                    "non-negative source totals: "
                    + ", ".join(invalid_source_fields)
                )
            if not invalid_positive_fields and (
                totals["completed_physical_key_blocks"]
                != totals["worker_cpu_to_gpu_physical_key_blocks"]
                or totals["completed_physical_key_tokens"]
                != totals["worker_cpu_to_gpu_physical_key_tokens"]
            ):
                reasons.append(
                    "ghost-clock A/B external_gpu_source_attribution completion "
                    "physical totals do not close worker CPU-to-GPU totals"
                )
            if not invalid_positive_fields and not invalid_source_fields:
                for dimension in ("blocks", "tokens"):
                    if (
                        totals[f"cpu_primary_logical_{dimension}"]
                        + totals[f"ssd_promotion_logical_{dimension}"]
                        != totals[f"completed_logical_{dimension}"]
                    ):
                        reasons.append(
                            "ghost-clock A/B external_gpu_source_attribution "
                            f"logical {dimension} source totals do not close"
                        )
                    if (
                        totals[f"cpu_primary_physical_key_{dimension}"]
                        + totals[f"ssd_promotion_physical_key_{dimension}"]
                        != totals[f"completed_physical_key_{dimension}"]
                    ):
                        reasons.append(
                            "ghost-clock A/B external_gpu_source_attribution "
                            f"physical {dimension} source totals do not close"
                        )

            signatures = attribution_data.get("completed_request_signatures")
            requests = list(getattr(args, "_trace_requests", []) or [])
            request_index = {
                str(request.get("request_id", "")): index
                for index, request in enumerate(requests)
                if isinstance(request, dict)
                and isinstance(request.get("request_id"), str)
                and request["request_id"]
            }
            if not isinstance(signatures, list) or not signatures:
                reasons.append(
                    "ghost-clock A/B completed_request_signatures is missing or empty"
                )
            elif not request_index:
                reasons.append("ghost-clock A/B trace request identities are unavailable")
            else:
                resolved_indices: set[int] = set()
                for signature in signatures:
                    request_id = (
                        signature.get("request_id")
                        if isinstance(signature, dict)
                        else None
                    )
                    if not isinstance(request_id, str) or not request_id:
                        reasons.append(
                            "ghost-clock A/B completed request signature is malformed"
                        )
                        continue
                    index, resolution = _trace_request_match(request_id, request_index)
                    if index is None:
                        reasons.append(
                            "ghost-clock A/B completed request identity is "
                            + resolution
                        )
                        continue
                    if index in resolved_indices:
                        reasons.append(
                            "ghost-clock A/B completed request identity is duplicated"
                        )
                        continue
                    resolved_indices.add(index)
                    resolved_request_ids.append(request_id)
    return {
        "schema_version": "saver.ghost-clock-ab-evidence.v1",
        "requested": requested,
        "mode": clock_mode,
        "connector_mode": mode,
        "passed": not reasons,
        "reason": "" if requested and not reasons else (
            "; ".join(reasons) if reasons else "not requested"
        ),
        "promotion_execution_funnel": {
            "available": funnel_data.get("available"),
            "valid": funnel_data.get("valid"),
        },
        "external_gpu_source_attribution": {
            "schema_version": attribution_data.get("schema_version"),
            "available": attribution_data.get("available"),
            "valid": attribution_data.get("valid"),
            "resolved_request_ids": resolved_request_ids,
        },
        "attribution_totals": totals,
    }


def _observed_reuse_tier(mode: str, point: dict[str, Any]) -> str:
    """Report observed reuse without turning connectivity into a hit gate."""
    if mode == "saver-offload":
        return str(
            point.get("saver_physical_reuse", {}).get("reuse_tier")
            or "none_observed"
        )
    if mode == "lmcache-cpu":
        lmcache = point.get("lmcache", {})
        if (
            lmcache.get("available") is True
            and int(lmcache.get("hit_tokens", 0) or 0) > 0
        ):
            return "cpu"
        return "none_observed"
    aggregate = (
        point.get("trace", {})
        .get("reuse_ledger", {})
        .get("aggregate", {})
    )
    physical_tokens = aggregate.get("physical_hit_tokens")
    if mode == "apc" and isinstance(physical_tokens, int) and physical_tokens > 0:
        return "gpu_apc"
    return "none_observed"


def _connectivity_evidence(
    args: argparse.Namespace,
    mode: str,
    point: dict[str, Any],
) -> dict[str, Any]:
    """Validate one locked versioned trace point without making a performance claim."""
    requests = list(getattr(args, "_trace_requests", []) or [])
    manifest = dict(getattr(args, "_trace_manifest", {}) or {})
    trace = point.get("trace", {}) if isinstance(point.get("trace"), dict) else {}
    request_ids = [str(request.get("request_id", "")) for request in requests]
    runtime_prompt_sha256 = {
        str(request.get("request_id", "")): hashlib.sha256(
            str(request.get("prompt", "")).encode("utf-8")
        ).hexdigest()
        for request in requests
    }
    materialized_rows: list[dict[str, Any]] = []
    materialized_trace_sha256: str | None = None
    try:
        trace_path = Path(str(getattr(args, "_trace_path")))
        materialized_trace_sha256 = sha256_file(trace_path)
        materialized_rows, parse_errors = load_jsonl_objects([trace_path])
        if parse_errors:
            raise ValueError("materialized trace contains malformed JSONL")
    except (OSError, TypeError, ValueError):
        materialized_rows = []
        materialized_trace_sha256 = None
    frozen_prompt_sha256 = {
        str(request.get("request_id", "")): hashlib.sha256(
            str(request.get("prompt", "")).encode("utf-8")
        ).hexdigest()
        for request in materialized_rows
    }
    output_sha256 = trace.get("request_output_sha256", {})
    phase_summary = trace.get("phase_summary", {})
    expected_phases = {str(request.get("phase", "")) for request in requests}
    identity = trace.get("request_identity", {})
    replay = trace.get("arrival_replay_evidence", {})
    token_lcp = getattr(args, "_trace_token_lcp_verification", None) or {}
    arrival_contract_consistent = True
    try:
        validate_versioned_arrival_manifest(manifest)
    except ValueError:
        arrival_contract_consistent = False
    checks = {
        "point_core_passed": point.get("passed") is True,
        "trace_schema_versioned": (
            manifest.get("trace_schema_version")
            in {TRACE_SCHEMA_VERSION_V2, TRACE_SCHEMA_VERSION_V3}
        ),
        "low_pressure_profile": (
            manifest.get("arrival_profile", {}).get("id") == "low_pressure"
        ),
        "arrival_process_matches_profile": arrival_contract_consistent,
        "token_lcp_verified": token_lcp.get("verified") is True,
        "v3_extended_lcp_verified": (
            manifest.get("trace_schema_version") != TRACE_SCHEMA_VERSION_V3
            or (
                token_lcp.get("eligible_reuse_verified") is True
                and token_lcp.get("prefix_lineage_verified") is True
            )
        ),
        "exact_arrival_replay": replay.get("passed") is True,
        "request_identity": (
            identity.get("available") is True
            and identity.get("matches") is True
            and identity.get("response_available") is True
            and identity.get("response_matches") is True
        ),
        "materialized_trace_sha256": (
            bool(materialized_trace_sha256)
            and materialized_trace_sha256 == manifest.get("trace_sha256")
        ),
        "prompt_sha256_bound_to_materialized_rows": (
            bool(request_ids)
            and materialized_rows == requests
            and set(frozen_prompt_sha256) == set(request_ids)
            and runtime_prompt_sha256 == frozen_prompt_sha256
            and all(len(value) == 64 for value in frozen_prompt_sha256.values())
        ),
        "output_sha256_complete": (
            isinstance(output_sha256, dict)
            and set(output_sha256) == set(request_ids)
            and all(
                isinstance(value, str) and len(value) == 64
                for value in output_sha256.values()
            )
        ),
        "phase_session_tenant_identity": (
            bool(requests)
            and all(
                str(request.get(field, "")).strip()
                for request in requests
                for field in ("phase", "session_id", "tenant_id")
            )
            and set(phase_summary) == expected_phases
            and sum(
                int(summary.get("request_count", 0) or 0)
                for summary in phase_summary.values()
            )
            == len(requests)
        ),
        "process_tree_resources": point.get("resource", {}).get("valid") is True,
        "clean_identified_commit": (
            bool(point.get("git_commit")) and point.get("git_dirty") is False
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "schema_version": "saver.trace-connectivity-evidence.v1",
        "passed": not failed,
        "checks": checks,
        "failed_checks": failed,
        "reason": "" if not failed else "failed connectivity checks: " + ", ".join(failed),
        "request_count": len(requests),
        "request_prompt_sha256": frozen_prompt_sha256,
        "request_prompt_sha256_source": (
            "materialized JSONL rows bound by manifest trace_sha256"
        ),
        "request_output_sha256": output_sha256,
        "actual_reuse_tier": _observed_reuse_tier(mode, point),
        "performance_claim_eligible": False,
    }


def _same_boundary_correctness_gate(
    same_boundary_correctness: Any,
    *,
    required: bool,
) -> dict[str, Any]:
    """Fail closed unless a formal point has same-boundary correctness proof."""
    evidence = {
        "required": required,
        "same_boundary_correctness": same_boundary_correctness,
    }
    if not required:
        return {
            **evidence,
            "passed": True,
            "reason": (
                "same-boundary payload correctness is not required for "
                "connectivity-only or diagnostic point"
            ),
        }
    if not isinstance(same_boundary_correctness, dict):
        return {
            **evidence,
            "passed": False,
            "reason": "same-boundary payload correctness evidence must be a dict",
        }
    if same_boundary_correctness.get("available") is not True:
        return {
            **evidence,
            "passed": False,
            "reason": "same-boundary payload correctness evidence is unavailable",
        }
    if same_boundary_correctness.get("passed") is not True:
        return {
            **evidence,
            "passed": False,
            "reason": "same-boundary payload correctness check failed",
        }
    return {**evidence, "passed": True, "reason": ""}


def _abort_failed_formal_same_boundary_gate(
    gate: Any,
    *,
    required: bool,
) -> None:
    """Stop a rate search when required same-boundary proof is unavailable."""
    if not required:
        return
    if not isinstance(gate, dict):
        reason = "same-boundary correctness gate is missing from the point"
    elif gate.get("required") is not True:
        reason = "formal point did not mark same-boundary correctness as required"
    elif gate.get("passed") is True:
        return
    else:
        reason = str(gate.get("reason") or "same-boundary evidence failed")
    raise RuntimeError(
        "formal point failed required same-boundary payload correctness gate: "
        f"{reason}"
    )


def _policy_attribution_evidence(
    mode: str,
    policy_events: dict[str, Any],
    trace_requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Require request attribution only where a versioned SAVER trace exists."""
    if mode != "saver-offload":
        return {"passed": True, "reason": "not applicable"}
    if not trace_requests:
        return {"passed": True, "reason": "no versioned trace to attribute"}
    if policy_events.get("available") is not True:
        return {"passed": False, "reason": "SAVER policy telemetry is unavailable"}
    if int(policy_events.get("foreign_run_event_count", 0) or 0) > 0:
        return {
            "passed": False,
            "reason": "SAVER policy telemetry contains foreign-run records",
        }
    if int(policy_events.get("request_scoped_action_event_count", 0) or 0) <= 0:
        return {
            "passed": False,
            "reason": "SAVER policy telemetry has no request-attributed action events",
        }
    return {"passed": True, "reason": ""}


def _exact_trace_replay_evidence(
    raw: dict[str, Any],
    manifest: dict[str, Any],
    trace_requests: list[dict[str, Any]],
    *,
    expected_offered_rate: float | None = None,
    max_dispatch_lag_ms: float = 250.0,
    max_semaphore_queue_p95_ms: float = 1.0,
    max_semaphore_queue_p99_ms: float = 5.0,
    max_deadline_wakeup_p99_ms: float = 5.0,
    max_dispatch_lag_p99_ms: float = 5.0,
) -> dict[str, Any]:
    """Prove that a formal point replayed the immutable trace arrival plan."""
    if not trace_requests:
        return {
            "passed": True,
            "applicable": False,
            "reason": "no versioned trace was requested",
        }

    expected_ids = [str(request["request_id"]) for request in trace_requests]
    replay = raw.get("arrival_replay")
    replay = replay if isinstance(replay, dict) else {}
    scaled_offsets_sha = replay.get("scaled_offsets_sha256")
    dispatch_lag = replay.get("max_dispatch_lag_ms")
    raw_schema_version = raw.get("schema_version")

    def valid_timing_distribution(value: Any) -> bool:
        if not isinstance(value, dict):
            return False
        if set(value) != set(_ARRIVAL_TIMING_DISTRIBUTION_FIELDS):
            return False
        count = value.get("count")
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count != len(expected_ids)
        ):
            return False
        try:
            metrics = {
                name: float(value[name])
                for name in _ARRIVAL_TIMING_DISTRIBUTION_FIELDS
                if name != "count"
            }
        except (KeyError, TypeError, ValueError):
            return False
        if any(not math.isfinite(metric) or metric < 0.0 for metric in metrics.values()):
            return False
        return bool(
            metrics["p50"] <= metrics["p95"] <= metrics["p99"] <= metrics["max"]
            and metrics["mean"] <= metrics["max"]
        )

    arrival_timing = {
        segment: replay.get(segment) for segment in _ARRIVAL_TIMING_SEGMENTS
    }
    recomputed_arrival_timing: dict[str, dict[str, float | int]] = {}
    recomputed_dispatch_lag_timing: dict[str, float | int] | None = None
    recomputed_dispatch_lag_ms: float | None = None
    per_request_timing_valid = False
    completion_integrity_valid = False

    def percentile(values: list[float], quantile: float) -> float:
        ordered = sorted(values)
        position = (len(ordered) - 1) * quantile
        lower = int(position)
        upper = min(len(ordered) - 1, lower + 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    def timing_distribution(values: list[float]) -> dict[str, float | int]:
        return {
            "count": len(values),
            "mean": statistics.mean(values),
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99),
            "max": max(values),
        }

    def distributions_match(
        reported: Any,
        recomputed: dict[str, float | int],
    ) -> bool:
        if not valid_timing_distribution(reported):
            return False
        return all(
            reported[field] == recomputed[field]
            if field == "count"
            else math.isclose(
                float(reported[field]),
                float(recomputed[field]),
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
            for field in _ARRIVAL_TIMING_DISTRIBUTION_FIELDS
        )

    try:
        manifest_rate = float(manifest["arrival_process"]["request_rate"])
        offered_rate = float(replay["offered_rate"])
        reported_manifest_rate = float(replay["manifest_rate"])
        reported_scale = float(replay["scale"])
        expected_scale = manifest_rate / offered_rate
        scaled_offsets = [
            float(request["arrival_offset_ms"]) * expected_scale / 1000.0
            for request in trace_requests
        ]
        offsets_payload = json.dumps(
            scaled_offsets, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        expected_offsets_sha = hashlib.sha256(offsets_payload).hexdigest()
        timing_rows = replay["per_request_timing"]
        start_times = raw["start_times"]
        if (
            not isinstance(timing_rows, list)
            or len(timing_rows) != len(expected_ids)
            or not isinstance(start_times, list)
            or len(start_times) != len(expected_ids)
        ):
            raise ValueError("per-request arrival timing cardinality mismatch")
        segment_values = {
            segment: [] for segment in _ARRIVAL_TIMING_SEGMENTS
        }
        dispatch_lags: list[float] = []
        for index, (row, expected_id, scheduled_offset) in enumerate(
            zip(timing_rows, expected_ids, scaled_offsets)
        ):
            if not isinstance(row, dict) or set(row) != _ARRIVAL_TIMING_ROW_FIELDS:
                raise ValueError("invalid per-request arrival timing row")
            if row.get("request_id") != expected_id:
                raise ValueError("per-request arrival timing identity mismatch")
            numeric = {
                field: float(row[field])
                for field in _ARRIVAL_TIMING_ROW_FIELDS
                if field != "request_id"
            }
            start_time = float(start_times[index])
            if any(
                not math.isfinite(value) or value < 0.0
                for value in (*numeric.values(), start_time)
            ):
                raise ValueError("arrival timing contains invalid clock values")
            scheduled = numeric["scheduled_offset_s"]
            woke = numeric["deadline_wakeup_offset_s"]
            acquired = numeric["semaphore_acquired_offset_s"]
            dispatched = numeric["dispatch_offset_s"]
            http_started = numeric["http_started_offset_s"]
            if (
                not math.isclose(
                    scheduled, scheduled_offset, rel_tol=1e-9, abs_tol=1e-9
                )
                or not math.isclose(
                    dispatched, start_time, rel_tol=1e-9, abs_tol=1e-9
                )
                or not (woke <= acquired <= dispatched <= http_started)
            ):
                raise ValueError("arrival timing order or offsets are inconsistent")
            recomputed_segments = {
                "deadline_wakeup_lag_ms": max(
                    0.0, (woke - scheduled) * 1000.0
                ),
                "semaphore_client_queue_ms": (acquired - woke) * 1000.0,
                "semaphore_acquire_to_http_started_ms": (
                    http_started - acquired
                )
                * 1000.0,
            }
            if any(
                not math.isclose(
                    numeric[segment],
                    value,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
                for segment, value in recomputed_segments.items()
            ):
                raise ValueError("arrival timing segments do not match clocks")
            for segment, value in recomputed_segments.items():
                segment_values[segment].append(value)
            dispatch_lags.append(max(0.0, (dispatched - scheduled) * 1000.0))
        recomputed_arrival_timing = {
            segment: timing_distribution(values)
            for segment, values in segment_values.items()
        }
        recomputed_dispatch_lag_timing = timing_distribution(dispatch_lags)
        recomputed_dispatch_lag_ms = max(dispatch_lags)
        per_request_timing_valid = bool(
            all(
                distributions_match(
                    arrival_timing[segment],
                    recomputed_arrival_timing[segment],
                )
                for segment in _ARRIVAL_TIMING_SEGMENTS
            )
            and isinstance(dispatch_lag, (int, float))
            and not isinstance(dispatch_lag, bool)
            and math.isfinite(float(dispatch_lag))
            and math.isclose(
                float(dispatch_lag),
                recomputed_dispatch_lag_ms,
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
        )
        rate_fields_valid = bool(
            manifest_rate > 0
            and offered_rate > 0
            and math.isfinite(manifest_rate)
            and math.isfinite(offered_rate)
            and (
                expected_offered_rate is None
                or math.isclose(offered_rate, float(expected_offered_rate))
            )
            and math.isclose(reported_manifest_rate, manifest_rate)
            and math.isclose(reported_scale, expected_scale)
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        expected_offsets_sha = None
        rate_fields_valid = False

    try:
        completion_integrity = raw["completion_integrity"]
        if not isinstance(completion_integrity, dict):
            raise ValueError("completion integrity evidence must be an object")
        boolean_fields = (
            "success",
            "stream_done",
            "usage_authoritative",
            "right_censored",
        )
        expected_output_lens = [
            int(request["output_tokens"]) for request in trace_requests
        ]
        completion_integrity_valid = bool(
            set(completion_integrity)
            == {
                "success",
                "finish_reasons",
                "stream_done",
                "usage_authoritative",
                "right_censored",
                "generated_text_sha256",
            }
            and all(
                isinstance(completion_integrity[field], list)
                and len(completion_integrity[field]) == len(expected_ids)
                for field in completion_integrity
            )
            and all(
                all(isinstance(value, bool) for value in completion_integrity[field])
                for field in boolean_fields
            )
            and all(
                isinstance(reason, str)
                for reason in completion_integrity["finish_reasons"]
            )
            and isinstance(raw.get("generated_texts"), list)
            and len(raw["generated_texts"]) == len(expected_ids)
            and all(
                isinstance(value, str) and value
                for value in raw["generated_texts"]
            )
            and all(
                isinstance(digest, str) and len(digest) == 64
                for digest in completion_integrity["generated_text_sha256"]
            )
            and completion_integrity["generated_text_sha256"]
            == [
                hashlib.sha256(value.encode("utf-8")).hexdigest()
                for value in raw["generated_texts"]
            ]
            and completion_integrity["success"] == [True] * len(expected_ids)
            and all(
                reason in {"stop", "length"}
                for reason in completion_integrity["finish_reasons"]
            )
            and completion_integrity["stream_done"]
            == [True] * len(expected_ids)
            and completion_integrity["usage_authoritative"]
            == [True] * len(expected_ids)
            and completion_integrity["right_censored"]
            == [False] * len(expected_ids)
            and raw.get("output_lens") == expected_output_lens
            and raw.get("errors") == [""] * len(expected_ids)
            and raw.get("offered") == len(expected_ids)
            and raw.get("completed") == len(expected_ids)
            and raw.get("failed") == 0
            and raw.get("right_censored") == 0
        )
    except (KeyError, TypeError, ValueError):
        completion_integrity_valid = False
    checks = {
        "schema_version": raw_schema_version == EXACT_TRACE_REPLAY_SCHEMA_VERSION,
        "trace_sha256": (
            bool(manifest.get("trace_sha256"))
            and replay.get("trace_sha256") == manifest.get("trace_sha256")
        ),
        "request_ids": raw.get("request_ids") == expected_ids,
        "response_ids": raw.get("response_ids") == expected_ids,
        "completion_integrity": completion_integrity_valid,
        "arrival_rate_and_scale": rate_fields_valid,
        "scaled_offsets_sha256": (
            expected_offsets_sha is not None
            and scaled_offsets_sha == expected_offsets_sha
        ),
        "dispatch_lag": (
            per_request_timing_valid
            and recomputed_dispatch_lag_ms is not None
            and recomputed_dispatch_lag_ms <= float(max_dispatch_lag_ms)
        ),
        "semaphore_queue_p95": (
            per_request_timing_valid
            and float(
                recomputed_arrival_timing["semaphore_client_queue_ms"]["p95"]
            )
            <= float(max_semaphore_queue_p95_ms)
        ),
        "semaphore_queue_p99": (
            per_request_timing_valid
            and float(
                recomputed_arrival_timing["semaphore_client_queue_ms"]["p99"]
            )
            <= float(max_semaphore_queue_p99_ms)
        ),
        "deadline_wakeup_p99": (
            per_request_timing_valid
            and float(
                recomputed_arrival_timing["deadline_wakeup_lag_ms"]["p99"]
            )
            <= float(max_deadline_wakeup_p99_ms)
        ),
        "dispatch_lag_p99": (
            per_request_timing_valid
            and recomputed_dispatch_lag_timing is not None
            and float(recomputed_dispatch_lag_timing["p99"])
            <= float(max_dispatch_lag_p99_ms)
        ),
        **{
            segment: (
                per_request_timing_valid
                and segment in recomputed_arrival_timing
            )
            for segment in _ARRIVAL_TIMING_SEGMENTS
        },
    }
    failed = [name for name, valid in checks.items() if not valid]
    if raw_schema_version in {
        "saver.exact-trace-replay.v1",
        "saver.exact-trace-replay.v2",
    }:
        schema_reason = (
            f"legacy exact replay schema {raw_schema_version.rsplit('.', 1)[-1]} "
            "is fail-closed; rerun with "
            f"{EXACT_TRACE_REPLAY_SCHEMA_VERSION}"
        )
    elif raw_schema_version != EXACT_TRACE_REPLAY_SCHEMA_VERSION:
        schema_reason = (
            "unsupported exact replay schema "
            f"{raw_schema_version!r}; required {EXACT_TRACE_REPLAY_SCHEMA_VERSION}"
        )
    else:
        schema_reason = ""
    return {
        "passed": not failed,
        "applicable": True,
        "reason": (
            ""
            if not failed
            else "; ".join(
                value
                for value in (
                    schema_reason,
                    "invalid exact replay evidence: " + ", ".join(failed),
                )
                if value
            )
        ),
        "checks": checks,
        "schema_version": raw_schema_version,
        "required_schema_version": EXACT_TRACE_REPLAY_SCHEMA_VERSION,
        "legacy_schema_fail_closed": raw_schema_version
        in {
            "saver.exact-trace-replay.v1",
            "saver.exact-trace-replay.v2",
        },
        "trace_sha256": replay.get("trace_sha256"),
        "scaled_offsets_sha256": scaled_offsets_sha,
        "expected_scaled_offsets_sha256": expected_offsets_sha,
        "max_dispatch_lag_ms": dispatch_lag,
        "max_dispatch_lag_limit_ms": max_dispatch_lag_ms,
        "dispatch_lag_timing": recomputed_dispatch_lag_timing,
        "arrival_timing_limits_ms": {
            "semaphore_client_queue_p95": max_semaphore_queue_p95_ms,
            "semaphore_client_queue_p99": max_semaphore_queue_p99_ms,
            "deadline_wakeup_lag_p99": max_deadline_wakeup_p99_ms,
            "dispatch_lag_p99": max_dispatch_lag_p99_ms,
        },
        "arrival_timing": arrival_timing,
        "recomputed_arrival_timing": recomputed_arrival_timing,
        "per_request_timing_valid": per_request_timing_valid,
        "completion_integrity_valid": completion_integrity_valid,
        "recomputed_max_dispatch_lag_ms": recomputed_dispatch_lag_ms,
    }


def _server_args(args: argparse.Namespace, mode: str, run_dir: Path, port: int):
    config = _load_config(args.config)
    return SimpleNamespace(
        _cfg=config,
        model=args.model,
        model_path=args.model_path,
        served_model_name=args.served_model_name,
        port=port,
        max_model_len=max(
            args.max_model_len,
            args.context_len + args.output_len + args.context_margin,
        ),
        gpu_memory_utilization=args.gpu_memory_utilization,
        workload_gpu_blocks=getattr(args, "workload_gpu_blocks", None),
        num_gpu_blocks_override=getattr(args, "workload_gpu_blocks", None),
        max_num_seqs=args.max_num_seqs,
        connector_mode=mode,
        lmcache_cpu_gb=args.cpu_gb,
        saver_ssd_gb=args.ssd_gb,
        saver_ssd_root=(
            str(run_dir / "ssd")
            if mode == "saver-offload" and args.saver_persistence_mode == "restart"
            else None
        ),
        saver_model_fingerprint=None,
        saver_ssd_fault_mode="none",
        wsl=args.wsl,
        enable_prefix_caching=mode == "apc",
        compression=False,
        compression_config="none",
        # The formal policy-pair runner selects the controlled LRU path via
        # this existing SAVER ablation.  Other competition modes deliberately
        # retain the normal online SAVER policy.
        ablation=getattr(args, "_saver_policy_ablation", None),
        enable_mlt=False,
        mlt_mode=args.mlt_mode,
        native_cpu_ops=args.native_cpu_ops,
        disable_chunked_prefill=bool(
            getattr(args, "disable_chunked_prefill", False)
        ),
        mlt_staging_pool_mb=args.mlt_staging_pool_mb,
        saver_store_admission_mode=getattr(
            args, "saver_store_admission_mode", "adaptive"
        ),
        saver_store_probation_tokens=getattr(
            args, "saver_store_probation_tokens", None
        ),
        saver_store_frontier_growth_factor=getattr(
            args, "saver_store_frontier_growth_factor", None
        ),
        saver_backing_max_active_requests=getattr(
            args, "saver_backing_max_active_requests", 0
        ),
        saver_backing_max_inflight_jobs=getattr(
            args, "saver_backing_max_inflight_jobs", 1
        ),
        promotion_max_owners=getattr(args, "promotion_max_owners", 2),
        promotion_reserve_ratio=getattr(args, "promotion_reserve_ratio", 1.0),
        promotion_queue_hard_timeout_s=getattr(
            args, "promotion_queue_hard_timeout_s", 1.0
        ),
        promotion_queue_safety_factor=getattr(
            args, "promotion_queue_safety_factor", 2.0
        ),
        promotion_max_waiters=getattr(args, "promotion_max_waiters", 64),
        metrics_mode=(
            "diagnostic"
            if mode == "saver-offload"
            and (
                bool(getattr(args, "saver_promotion_shadow", False))
                or bool(getattr(args, "saver_ghost_clock_ab", False))
                or (
                    getattr(args, "_trace_manifest", {}).get("schema_version")
                    == POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION
                )
            )
            else None
        ),
        saver_ghost_clock_mode=getattr(
            args, "saver_ghost_clock_mode", "scheduler"
        ),
        saver_ghost_clock_ab=getattr(args, "saver_ghost_clock_ab", False),
        saver_policy_mode=(
            getattr(args, "_saver_policy_mode", None)
            or getattr(args, "saver_policy_mode", None)
            if mode == "saver-offload"
            else None
        ),
        kv_cache_dtype=args.kv_cache_dtype,
        enable_request_id_headers=bool(getattr(args, "_trace_path", None)),
        workload="serving_goodput",
        require_offload_roundtrip=False,
        require_mlt_roundtrip=False,
        output_dir=str(run_dir),
        runtime_parent=str(run_dir / "server-runtime"),
    )


def _find_saved_result(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("*.json"))
    exact = run_dir / "vllm-result.json"
    if exact.is_file():
        return exact
    candidates = [path for path in candidates if path.name != "point_result.json"]
    if len(candidates) != 1:
        raise RuntimeError(f"cannot identify vLLM result in {run_dir}")
    return candidates[0]


def _scrape_lmcache_metrics_sync(port_start: int) -> dict[str, Any]:
    snapshots: list[dict[str, Any]] = []
    failures: list[str] = []
    for port in (port_start, port_start + 1):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/metrics", timeout=5
            ) as response:
                snapshot = _parse_lmcache_prometheus(
                    response.read().decode("utf-8", errors="replace")
                )
            if snapshot.get("available"):
                snapshot["port"] = port
                snapshots.append(snapshot)
            else:
                failures.append(f"port {port}: {snapshot.get('reason', 'unavailable')}")
        except Exception as exc:
            failures.append(f"port {port}: {type(exc).__name__}: {exc}")
    return _combine_lmcache_snapshots(snapshots, failures)


def _vllm_cli_command() -> list[str]:
    """Return a directly-executable vLLM CLI command prefix.

    Conda environments can expose the installed ``vllm`` module without
    placing its console-script wrapper on ``PATH``.  Prefer the wrapper beside
    the active interpreter before falling back to the package's verified
    ``vllm.entrypoints.cli.main`` module entry point.  Both fallbacks preserve
    the environment selected by the runner.
    """
    vllm_cli = shutil.which("vllm")
    if vllm_cli:
        return [vllm_cli]
    interpreter_cli = Path(sys.executable).with_name("vllm")
    if interpreter_cli.is_file() and os.access(interpreter_cli, os.X_OK):
        return [str(interpreter_cli)]
    return [sys.executable, "-m", "vllm.entrypoints.cli.main"]


def _build_vllm_bench_command(
    args: argparse.Namespace,
    *,
    mode: str,
    offered_rps: float,
    attempt: int,
    port: int,
    run_dir: Path,
    vllm_cli: str | list[str],
) -> list[str]:
    """Build one deterministic, fixed-length online-serving probe."""
    trace_path = getattr(args, "_trace_path", None)
    trace_manifest = getattr(args, "_trace_manifest", {}) or {}
    if trace_path:
        trace_file = Path(trace_path)
        command = [
            sys.executable,
            str(REPO / "experiments" / "replay_adaptive_trace.py"),
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--model",
            args.served_model_name,
            "--trace-path",
            str(trace_file),
            "--manifest-path",
            str(trace_file.with_name("manifest.json")),
            "--request-rate",
            str(offered_rps),
            "--num-prompts",
            str(args.num_prompts),
            "--max-concurrency",
            str(args.max_concurrency),
            "--ttft-slo-ms",
            str(args.ttft_slo_ms),
            "--e2e-slo-ms",
            str(args.e2e_slo_ms),
            "--output",
            str(run_dir / "vllm-result.json"),
        ]
        profile = getattr(args, "_saver_recompute_profile", None)
        if mode == "saver-offload" and profile:
            command.extend(
                [
                    "--kv-transfer-params-json",
                    json.dumps(
                        profile,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                ]
            )
        return command

    cli_prefix = [vllm_cli] if isinstance(vllm_cli, str) else list(vllm_cli)
    command = [
        *cli_prefix,
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        f"http://127.0.0.1:{port}",
        "--endpoint",
        "/v1/completions",
        "--model",
        args.served_model_name,
        "--tokenizer",
        args.model_path,
    ]
    command.extend(
        [
            "--dataset-name",
            "prefix_repetition",
            "--prefix-repetition-num-prefixes",
            str(args.num_prefixes),
            "--prefix-repetition-prefix-len",
            str(args.context_len - args.suffix_len),
            "--prefix-repetition-suffix-len",
            str(args.suffix_len),
            "--prefix-repetition-output-len",
            str(args.output_len),
        ]
    )
    command.extend(
        [
            "--num-prompts",
            str(args.num_prompts),
            "--num-warmups",
            str(args.num_warmups),
            "--request-rate",
            str(offered_rps),
            "--burstiness",
            "1.0",
            "--max-concurrency",
            str(args.max_concurrency),
            "--seed",
            str(args.seed),
            "--temperature",
            "0",
            "--ignore-eos",
            "--goodput",
            f"ttft:{args.ttft_slo_ms}",
            f"e2el:{args.e2e_slo_ms}",
            "--percentile-metrics",
            "ttft,e2el",
            "--metric-percentiles",
            "50,95,99",
            "--save-result",
            "--save-detailed",
            "--result-dir",
            str(run_dir),
            "--result-filename",
            "vllm-result.json",
            "--metadata",
            f"connector_mode={mode}",
            f"offered_rps={offered_rps}",
            f"attempt={attempt}",
            f"trace_sha256={trace_manifest.get('trace_sha256', 'calibration')}",
        ]
    )
    profile = getattr(args, "_saver_recompute_profile", None)
    if mode == "saver-offload" and profile:
        command.extend(
            [
                "--extra-body",
                json.dumps(
                    {"kv_transfer_params": profile},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            ]
        )
    return command


def _derive_recompute_profile(
    raw: dict[str, Any],
    *,
    target_tokens: int,
    expected_samples: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive a scoped cold-prefill profile from sequential native requests."""
    completed = int(raw.get("completed", 0) or 0)
    failed = int(raw.get("failed", expected_samples - completed) or 0)
    input_lens = [int(value) for value in raw.get("input_lens", [])]
    ttfts = [float(value) for value in raw.get("ttfts", [])]
    if completed != expected_samples or failed != 0:
        raise RuntimeError(
            "recompute calibration did not complete cleanly: "
            f"completed={completed}, failed={failed}, expected={expected_samples}"
        )
    if len(input_lens) != expected_samples or len(ttfts) != expected_samples:
        raise RuntimeError(
            "recompute calibration lacks per-request input length or TTFT samples"
        )
    if any(tokens < target_tokens for tokens in input_lens):
        raise RuntimeError(
            "recompute calibration prompt is shorter than the reusable prefix: "
            f"minimum={min(input_lens)}, target={target_tokens}"
        )
    if any(not math.isfinite(ttft) or ttft <= 0.0 for ttft in ttfts):
        raise RuntimeError("recompute calibration contains invalid TTFT samples")

    per_token_us = [
        ttft_s * 1_000_000.0 / tokens
        for tokens, ttft_s in zip(input_lens, ttfts, strict=True)
    ]
    profile_tokens = int(statistics.median(input_lens))
    profile_cost_us = statistics.median(per_token_us) * profile_tokens
    profile = {
        "saver_recompute_cost_us": profile_cost_us,
        "saver_recompute_tokens": profile_tokens,
        "saver_recompute_source": "native_no_apc_same_context_median",
    }
    evidence = {
        "target_reusable_prefix_tokens": target_tokens,
        "sample_count": expected_samples,
        "input_tokens": input_lens,
        "ttft_us": [ttft * 1_000_000.0 for ttft in ttfts],
        "per_token_us": per_token_us,
        "median_input_tokens": profile_tokens,
        "median_ttft_us": statistics.median(ttfts) * 1_000_000.0,
    }
    return profile, evidence


def _needs_recompute_calibration(
    args: argparse.Namespace,
    modes: Collection[str],
    *,
    profile_available: bool,
) -> bool:
    """Return whether this run must measure a real cold-prefill profile.

    A fixed policy or ghost-clock connectivity pair is itself a policy
    calibration: both points need the same observed recompute cost so
    cost-aware decisions do not silently collapse to the
    ``cost_unavailable`` compatibility path. Other connectivity checks remain
    lightweight.
    """
    return (
        not profile_available
        and args.phase in {"throughput", "all"}
        and "saver-offload" in modes
        and (
            not args.connectivity_only
            or bool(getattr(args, "saver_policy_pair", False))
            or bool(getattr(args, "saver_ghost_clock_pair", False))
        )
    )


def _build_recompute_calibration_command(
    args: argparse.Namespace,
    *,
    port: int,
    run_dir: Path,
    vllm_cli: str | list[str],
) -> list[str]:
    """Build a low-load native/no-APC trace matching the formal context."""
    calibration_args = SimpleNamespace(**vars(args))
    calibration_args.num_prefixes = args.recompute_calibration_samples
    calibration_args.num_prompts = args.recompute_calibration_samples
    calibration_args.num_warmups = 0
    calibration_args.max_concurrency = 1
    calibration_args.output_len = 1
    calibration_args._saver_recompute_profile = None
    calibration_args._trace_path = None
    calibration_args._trace_manifest = None
    return _build_vllm_bench_command(
        calibration_args,
        mode="native",
        offered_rps=args.recompute_calibration_rps,
        attempt=0,
        port=port,
        run_dir=run_dir,
        vllm_cli=vllm_cli,
    )


def _run_recompute_calibration(
    args: argparse.Namespace,
    root: Path,
    *,
    expected_commit: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure cold-prefill cost once on an isolated native/no-APC server."""
    run_dir = root / "recompute-calibration"
    run_dir.mkdir(parents=True, exist_ok=False)
    port = args.port_base
    server_args = _server_args(args, "native", run_dir, port)
    server = None
    command: list[str] = []
    started = time.monotonic()
    try:
        server = _start_server(server_args)
        if expected_commit is not None and (
            server_args._git_commit != expected_commit
            or server_args._git_dirty is not False
        ):
            raise RuntimeError(
                "formal recompute calibration must use the qualified clean commit: "
                f"expected={expected_commit}, actual={server_args._git_commit}, "
                f"dirty={server_args._git_dirty}"
            )
        command = _build_recompute_calibration_command(
            args,
            port=port,
            run_dir=run_dir,
            vllm_cli=_vllm_cli_command(),
        )
        _atomic_json(run_dir / "command.json", {"argv": command})
        process = subprocess.run(
            command,
            cwd=REPO,
            text=True,
            capture_output=True,
            timeout=args.point_timeout_s,
        )
        (run_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        if process.returncode != 0:
            raise RuntimeError(
                f"native recompute calibration exited {process.returncode}"
            )
        raw = json.loads(_find_saved_result(run_dir).read_text(encoding="utf-8"))
        target_tokens = args.context_len - args.suffix_len
        profile, samples = _derive_recompute_profile(
            raw,
            target_tokens=target_tokens,
            expected_samples=args.recompute_calibration_samples,
        )
        evidence = {
            "schema_version": "saver.recompute-calibration.v1",
            "status": "passed",
            "method": "sequential native requests with prefix caching disabled",
            "connector_mode": "native",
            "prefix_caching": False,
            "context_len": args.context_len,
            "suffix_len": args.suffix_len,
            "output_len": 1,
            "request_rate": args.recompute_calibration_rps,
            "max_concurrency": 1,
            "git_commit": server_args._git_commit,
            "git_dirty": server_args._git_dirty,
            "profile": profile,
            "samples": samples,
            "elapsed_s": time.monotonic() - started,
        }
        _atomic_json(run_dir / "recompute_calibration.json", evidence)
        return profile, evidence
    except Exception as exc:
        evidence = {
            "schema_version": "saver.recompute-calibration.v1",
            "status": "failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "command": command,
            "elapsed_s": time.monotonic() - started,
        }
        _atomic_json(run_dir / "recompute_calibration.json", evidence)
        raise
    finally:
        if server is not None:
            _terminate_owned_server(server)


def _point_ssd_roots(run_dir: Path) -> list[Path]:
    candidates = [run_dir / "ssd"]
    candidates.extend(sorted((run_dir / "server-runtime").glob("*/ssd")))
    return list(dict.fromkeys(path.resolve() for path in candidates))


def _ensure_point_disk_budget(run_dir: Path, ssd_gb: float) -> None:
    required = int(float(ssd_gb) * 1024**3) + 64 * 1024**2
    available = shutil.disk_usage(run_dir).free
    if available < required:
        raise OSError(
            errno.ENOSPC,
            "point filesystem lacks configured SSD capacity: "
            f"required={required}, available={available}, path={run_dir}",
        )


def _cleanup_point_ssd(
    run_dir: Path,
    *,
    retain: bool,
    deferred_reason: str = "",
) -> None:
    """Remove reproducible KV payloads after preserving point evidence."""
    roots = _point_ssd_roots(run_dir)
    existing = [path for path in roots if path.exists()]
    marker = {
        "path": str(existing[0] if len(existing) == 1 else run_dir),
        "paths": [str(path) for path in existing],
        "existed": bool(existing),
        "retained": bool(retain),
        "removed": False,
        "error": "",
        "cleanup_deferred": bool(deferred_reason),
        "deferred_reason": deferred_reason,
    }
    if existing and not retain:
        try:
            for path in existing:
                shutil.rmtree(path)
            marker["removed"] = True
        except OSError as exc:
            marker["error"] = f"{type(exc).__name__}: {exc}"
    _atomic_json(run_dir / "ssd_payload_cleanup.json", marker)


def _run_goodput_point(
    args: argparse.Namespace,
    mode: str,
    offered_rps: float,
    attempt: int,
    run_dir: Path,
    port: int,
) -> dict[str, Any]:
    connectivity_only = bool(getattr(args, "connectivity_only", False))
    same_boundary_gate = _same_boundary_correctness_gate(
        None,
        required=(
            not connectivity_only and not bool(getattr(args, "diagnostic", False))
        ),
    )
    policy_identity = _saver_policy_identity(args, mode)
    run_dir.mkdir(parents=True, exist_ok=False)
    server_args = _server_args(args, mode, run_dir, port)
    server = None
    resource_sampler: _SystemMetricsSampler | None = None
    resource: dict[str, Any] = {}
    command: list[str] = []
    commit_evidence: dict[str, Any] = {
        "required": not bool(getattr(args, "diagnostic", False)),
        "passed": False,
        "reason": "server did not publish commit identity",
    }
    shutdown_evidence: dict[str, Any] | None = None
    ghost_clock_ab_evidence = _ghost_clock_ab_evidence(args, mode, {})
    started = time.monotonic()
    startup_s: float | None = None
    try:
        if mode == "saver-offload":
            _ensure_point_disk_budget(run_dir, args.ssd_gb)
        server = _start_server(server_args)
        startup_s = time.monotonic() - started
        commit_evidence = _qualified_commit_evidence(
            args,
            git_commit=server_args._git_commit,
            git_dirty=server_args._git_dirty,
        )
        if not commit_evidence["passed"]:
            raise RuntimeError(commit_evidence["reason"])
        lmcache_before = (
            _scrape_lmcache_metrics_sync(port + 1000)
            if mode == "lmcache-cpu" else {}
        )
        command = _build_vllm_bench_command(
            args,
            mode=mode,
            offered_rps=offered_rps,
            attempt=attempt,
            port=port,
            run_dir=run_dir,
            vllm_cli=_vllm_cli_command(),
        )
        command_path = run_dir / "command.json"
        _atomic_json(
            command_path,
            {
                "argv": command,
                "offered_rps": offered_rps,
                "policy_identity": policy_identity,
            },
        )
        resource_sampler = _SystemMetricsSampler(
            server.pid, interval_s=args.resource_sample_interval_s
        )
        resource_sampler.start()
        process = subprocess.run(
            command,
            cwd=REPO,
            text=True,
            capture_output=True,
            timeout=args.point_timeout_s,
        )
        resource = resource_sampler.stop()
        resource_sampler = None
        resource["startup_s"] = startup_s
        (run_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        if process.returncode != 0:
            raise RuntimeError(f"vllm bench serve exited {process.returncode}")
        raw = json.loads(_find_saved_result(run_dir).read_text(encoding="utf-8"))
        trace_analysis = _analyze_trace_outputs(
            raw,
            getattr(args, "_trace_requests", []),
            ttft_slo_ms=args.ttft_slo_ms,
            e2e_slo_ms=args.e2e_slo_ms,
        )
        same_boundary_gate = _same_boundary_correctness_gate(
            trace_analysis.get("same_boundary_correctness"),
            required=(
                not connectivity_only and not bool(getattr(args, "diagnostic", False))
            ),
        )
        replay_evidence = _exact_trace_replay_evidence(
            raw,
            getattr(args, "_trace_manifest", {}),
            getattr(args, "_trace_requests", []),
            expected_offered_rate=offered_rps,
            max_dispatch_lag_ms=float(
                getattr(args, "max_dispatch_lag_ms", 250.0)
            ),
            max_semaphore_queue_p95_ms=float(
                getattr(args, "max_semaphore_queue_p95_ms", 1.0)
            ),
            max_semaphore_queue_p99_ms=float(
                getattr(args, "max_semaphore_queue_p99_ms", 5.0)
            ),
            max_deadline_wakeup_p99_ms=float(
                getattr(args, "max_deadline_wakeup_p99_ms", 5.0)
            ),
            max_dispatch_lag_p99_ms=float(
                getattr(args, "max_dispatch_lag_p99_ms", 5.0)
            ),
        )
        # LMCache 0.4.7 publishes request stats on a 10-second logger tick.
        # Other modes do not pay this telemetry-only delay.
        settle_seconds = (
            max(args.settle_seconds, 11.0)
            if mode == "lmcache-cpu"
            else args.settle_seconds
        )
        time.sleep(settle_seconds)
        if (
            server is not None
            and mode == "saver-offload"
            and bool(getattr(args, "saver_promotion_shadow", False))
        ):
            # The bounded poll summary is emitted when the tier closes.  The
            # client and resource window are already complete, so stop the
            # owned server before reading telemetry and let the normal finally
            # block remain an idempotent fallback.
            shutdown_evidence = _terminate_owned_server(server)
            if shutdown_evidence.get("group_absent") is True:
                server = None
            if shutdown_evidence.get("clean") is not True:
                raise RuntimeError(
                    "shadow server shutdown did not converge cleanly: "
                    + str(shutdown_evidence)
                )
        saver = _collect_saver_internals(
            server_args._metrics_path, server_args._metrics_run_id
        )
        ghost_clock_ab_evidence = _ghost_clock_ab_evidence(args, mode, saver)
        promotion_shadow = _promotion_shadow_evidence(
            saver,
            raw,
            getattr(args, "_saver_recompute_profile", None),
            required=(
                mode == "saver-offload"
                and bool(getattr(args, "saver_promotion_shadow", False))
            ),
        )
        policy_phase = (
            _policy_events_by_phase(
                server_args._metrics_path,
                server_args._metrics_run_id,
                getattr(args, "_trace_requests", []),
            )
            if mode == "saver-offload"
            else {
                "available": False,
                "reason": "policy telemetry only applies to saver-offload",
                "assigned_event_count": 0,
                "request_scoped_action_event_count": 0,
                "unassigned_event_count": 0,
                "foreign_run_event_count": 0,
                "resolution_counts": {},
                "by_phase": {},
            }
        )
        policy_attribution = _policy_attribution_evidence(
            mode,
            policy_phase,
            getattr(args, "_trace_requests", []),
        )
        lmcache = (
            _delta_lmcache_metrics(
                lmcache_before, _scrape_lmcache_metrics_sync(port + 1000)
            )
            if mode == "lmcache-cpu" else {}
        )
        trace_analysis["reuse_ledger"] = _finalize_reuse_ledger(
            trace_analysis["reuse_ledger"],
            mode,
            saver=saver,
            lmcache=lmcache,
        )
        physical_prefix_reuse = None
        if (
            getattr(args, "_trace_manifest", {}).get("schema_version")
            == POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION
        ):
            physical_prefix_reuse = build_native_physical_prefix_reuse(
                raw,
                getattr(args, "_trace_requests", []),
                saver if mode == "saver-offload" else {},
            )
        completed = int(raw.get("completed", 0) or 0)
        failed = int(raw.get("failed", args.num_prompts - completed) or 0)
        throughput = float(raw.get("request_throughput", 0.0) or 0.0)
        goodput = float(raw.get("request_goodput", 0.0) or 0.0)
        slo_fraction = goodput / max(throughput, 1e-12)
        keeps_up = throughput >= offered_rps * args.min_achieved_fraction
        resource_valid = resource.get("valid") is True
        metrics_parse_valid = (
            mode != "saver-offload"
            or int(saver.get("parse_error_count", 0) or 0) == 0
        )
        physical = True
        physical_reason = ""
        saver_reuse = {}
        if mode == "saver-offload":
            saver_reuse = _saver_physical_reuse_evidence(saver)
            physical = bool(saver_reuse["passed"])
            if not physical and not connectivity_only:
                physical_reason = (
                    "SAVER point did not exercise physical external recovery"
                )
        elif mode == "lmcache-cpu":
            physical = (
                lmcache.get("available") is True
                and int(lmcache.get("hit_tokens", 0) or 0) > 0
                and float(lmcache.get("retrieve_count", 0) or 0) > 0
            )
            if not physical and not connectivity_only:
                physical_reason = "LMCache point did not exercise physical retrieval"
        clean_commit_identity = bool(server_args._git_commit) and (
            server_args._git_dirty is False
        )
        throughput_measurement_failures = _throughput_measurement_failures(raw)
        measurement_valid = (
            completed == args.num_prompts
            and failed == 0
            and physical
            and trace_analysis["integrity_passed"]
            and replay_evidence["passed"]
            and metrics_parse_valid
            and policy_attribution["passed"]
            and resource_valid
            and clean_commit_identity
            and promotion_shadow["passed"]
            and ghost_clock_ab_evidence["passed"]
            and not throughput_measurement_failures
        )
        measurement_reasons = []
        if completed != args.num_prompts or failed:
            measurement_reasons.append(f"completed={completed}, failed={failed}")
        if physical_reason:
            measurement_reasons.append(physical_reason)
        if not trace_analysis["integrity_passed"]:
            measurement_reasons.append("trace integrity validation failed")
        if not replay_evidence["passed"]:
            measurement_reasons.append(replay_evidence["reason"])
        if not metrics_parse_valid:
            measurement_reasons.append("SAVER raw metrics contain malformed JSONL")
        if not policy_attribution["passed"]:
            measurement_reasons.append(policy_attribution["reason"])
        if not resource_valid:
            measurement_reasons.append("point lacks valid process-tree resource samples")
        if not clean_commit_identity:
            measurement_reasons.append("point lacks clean identified commit evidence")
        if not promotion_shadow["passed"]:
            measurement_reasons.append(promotion_shadow["reason"])
        if not ghost_clock_ab_evidence["passed"]:
            measurement_reasons.append(ghost_clock_ab_evidence["reason"])
        if throughput_measurement_failures:
            measurement_reasons.append(
                "invalid raw throughput metrics: "
                + ", ".join(throughput_measurement_failures)
            )
        slo_sustainable = bool(
            slo_fraction >= args.slo_success_fraction and keeps_up
        )
        passed = (
            completed == args.num_prompts
            and failed == 0
            and (connectivity_only or slo_fraction >= args.slo_success_fraction)
            and (connectivity_only or keeps_up)
            and (connectivity_only or physical)
            and trace_analysis["integrity_passed"]
            and same_boundary_gate["passed"]
            and replay_evidence["passed"]
            and metrics_parse_valid
            and (connectivity_only or policy_attribution["passed"])
            and (resource_valid or getattr(args, "diagnostic", False))
            and commit_evidence["passed"]
            and promotion_shadow["passed"]
            and ghost_clock_ab_evidence["passed"]
            and not throughput_measurement_failures
        )
        reasons = []
        if completed != args.num_prompts or failed:
            reasons.append(f"completed={completed}, failed={failed}")
        if not connectivity_only and slo_fraction < args.slo_success_fraction:
            reasons.append(f"SLO fraction={slo_fraction:.4f}")
        if not connectivity_only and not keeps_up:
            reasons.append(f"achieved/offered={throughput / offered_rps:.4f}")
        if physical_reason:
            reasons.append(physical_reason)
        if not trace_analysis["integrity_passed"]:
            reasons.append(
                "trace integrity validation failed: "
                f"pairs={trace_analysis['validation_pair_count']}, "
                f"input_length_mismatches="
                f"{trace_analysis['input_length_mismatch_count']}, "
                f"output_length_mismatches="
                f"{trace_analysis['output_length_mismatch_count']}"
            )
        if not same_boundary_gate["passed"]:
            reasons.append(same_boundary_gate["reason"])
        if not replay_evidence["passed"]:
            reasons.append(replay_evidence["reason"])
        if not metrics_parse_valid:
            reasons.append(
                "SAVER raw metrics contain malformed JSONL records: "
                f"{int(saver.get('parse_error_count', 0) or 0)}"
            )
        if not connectivity_only and not policy_attribution["passed"]:
            reasons.append(policy_attribution["reason"])
        if not resource_valid and not getattr(args, "diagnostic", False):
            reasons.append("formal point lacks valid process-tree resource samples")
        if not commit_evidence["passed"]:
            reasons.append(commit_evidence["reason"])
        if not promotion_shadow["passed"]:
            reasons.append(promotion_shadow["reason"])
        if not ghost_clock_ab_evidence["passed"]:
            reasons.append(ghost_clock_ab_evidence["reason"])
        if throughput_measurement_failures:
            reasons.append(
                "invalid raw throughput metrics: "
                + ", ".join(throughput_measurement_failures)
            )
        result = {
            "schema_version": (
                "saver.trace-connectivity-point.v1"
                if connectivity_only
                else "saver.serving-goodput.v2"
            ),
            "mode": mode,
            "policy_identity": policy_identity,
            "offered_rps": offered_rps,
            "attempt": attempt,
            "passed": passed,
            "reason": "; ".join(reasons),
            "diagnostic_only": bool(getattr(args, "diagnostic", False)),
            "performance_claim_eligible": (
                passed and not bool(getattr(args, "diagnostic", False))
            ),
            "measurement_valid": measurement_valid,
            "measurement_reason": "; ".join(measurement_reasons),
            "slo_sustainable": slo_sustainable,
            "slo_success_fraction": slo_fraction,
            "keeps_up": keeps_up,
            "raw": raw,
            "saver": saver,
            "promotion_shadow": promotion_shadow,
            "ghost_clock_ab_evidence": ghost_clock_ab_evidence,
            "saver_physical_reuse": saver_reuse,
            "physical_prefix_reuse": physical_prefix_reuse,
            "lmcache": lmcache,
            "trace": {
                "path": str(getattr(args, "_trace_path", "")),
                "sha256": getattr(args, "_trace_manifest", {}).get("trace_sha256"),
                **trace_analysis,
                "arrival_replay_evidence": replay_evidence,
                "policy_events_by_phase": policy_phase,
                "policy_attribution": policy_attribution,
            },
            "resource": resource,
            "system_overhead": _system_overhead(resource, saver, completed),
            "run_id": server_args._metrics_run_id,
            "git_commit": server_args._git_commit,
            "git_dirty": server_args._git_dirty,
            "qualified_commit_evidence": commit_evidence,
            "same_boundary_correctness_gate": same_boundary_gate,
            "owned_server_shutdown": shutdown_evidence,
            "elapsed_s": time.monotonic() - started,
            "recompute_profile": (
                getattr(args, "_saver_recompute_profile", None)
                if mode == "saver-offload"
                else None
            ),
        }
        _atomic_json(run_dir / "point_result.json", result)
        return result
    except Exception as exc:
        if resource_sampler is not None:
            resource = resource_sampler.stop()
            resource_sampler = None
            resource["startup_s"] = startup_s
        result = {
            "schema_version": (
                "saver.trace-connectivity-point.v1"
                if connectivity_only
                else "saver.serving-goodput.v2"
            ),
            "mode": mode,
            "policy_identity": policy_identity,
            "offered_rps": offered_rps,
            "attempt": attempt,
            "passed": False,
            "measurement_valid": False,
            "measurement_reason": f"{type(exc).__name__}: {exc}",
            "slo_sustainable": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "diagnostic_only": bool(getattr(args, "diagnostic", False)),
            "performance_claim_eligible": False,
            "command": command,
            "resource": resource,
            "git_commit": getattr(server_args, "_git_commit", None),
            "git_dirty": getattr(server_args, "_git_dirty", None),
            "qualified_commit_evidence": commit_evidence,
            "same_boundary_correctness_gate": same_boundary_gate,
            "ghost_clock_ab_evidence": ghost_clock_ab_evidence,
            "owned_server_shutdown": shutdown_evidence,
            "elapsed_s": time.monotonic() - started,
        }
        _atomic_json(run_dir / "point_result.json", result)
        return result
    finally:
        try:
            if server is not None:
                final_shutdown = _terminate_owned_server(server)
                if not isinstance(final_shutdown, dict):
                    final_shutdown = {
                        "available": False,
                        "clean": False,
                        "group_absent": False,
                        "failure_code": "shutdown_evidence_missing",
                    }
                if shutdown_evidence is None:
                    shutdown_evidence = final_shutdown
                if final_shutdown.get("group_absent") is True:
                    server = None
        finally:
            if mode == "saver-offload":
                # Never remove a live server's SQLite/run-slab files.  A
                # failed ownership/teardown check preserves the payload for
                # diagnosis and avoids inducing secondary I/O corruption.
                _cleanup_point_ssd(
                    run_dir,
                    retain=bool(args.retain_point_ssd or server is not None),
                    deferred_reason=(
                        "owned_server_process_group_not_confirmed_absent"
                        if server is not None
                        else ""
                    ),
                )


def _median_for_rate(
    points: list[dict[str, Any]], rate: float, field: str
) -> float | None:
    values = [
        float(point.get("raw", {}).get(field))
        for point in points
        if point.get("passed")
        and abs(float(point.get("offered_rps", -1)) - rate) < 1e-6
        and point.get("raw", {}).get(field) is not None
    ]
    return statistics.median(values) if values else None


def _manifest_request_rate(manifest: dict[str, Any]) -> float:
    try:
        rate = float(manifest["arrival_process"]["request_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "connectivity trace manifest has no valid arrival request rate"
        ) from exc
    if not math.isfinite(rate) or rate <= 0:
        raise RuntimeError(
            "connectivity trace manifest request rate must be finite and positive"
        )
    return rate


def _require_ghost_clock_pair_one_rps(manifest: dict[str, Any]) -> float:
    """Fail closed unless the reviewed ghost-clock trace is locked to 1 RPS."""
    try:
        rate = _manifest_request_rate(manifest)
    except RuntimeError as exc:
        raise SystemExit(
            "--saver-ghost-clock-pair requires a finite positive 1 RPS "
            "trace manifest"
        ) from exc
    if not math.isclose(rate, 1.0):
        raise SystemExit(
            "--saver-ghost-clock-pair requires the locked trace arrival "
            "rate to be 1 RPS"
        )
    return 1.0


_SAVER_POLICY_PAIR_VARIANTS: tuple[tuple[str, str | None], ...] = (
    ("saver", None),
    ("lru", "no_ghost_ftrl"),
)
_SAVER_GHOST_CLOCK_PAIR_VARIANTS = ("scheduler", "local_access")


def _saver_policy_identity(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    """Persist the exact SAVER policy selector used by a benchmark point."""
    ablation = getattr(args, "_saver_policy_ablation", None)
    if mode != "saver-offload":
        return {
            "connector_mode": mode,
            "policy_mode": None,
            "strategy_identity": None,
            "ablation": None,
            "ghost_clock_mode": None,
            "ghost_clock_ab": False,
            "saver_policy_pair": False,
        }
    requested_policy_mode = (
        getattr(args, "_saver_policy_mode", None)
        or getattr(args, "saver_policy_mode", None)
        or "saver"
    )
    if requested_policy_mode not in {"saver", "pace", "lru", "chain"}:
        raise ValueError("SAVER policy mode must be saver, pace, lru, or chain")
    inferred_policy_mode = (
        "lru" if ablation == "no_ghost_ftrl" else requested_policy_mode
    )
    ghost_clock_mode = str(
        getattr(args, "saver_ghost_clock_mode", "scheduler")
    ).lower()
    ghost_clock_ab = getattr(args, "saver_ghost_clock_ab", False)
    ghost_clock_pair = bool(getattr(args, "saver_ghost_clock_pair", False))
    if ghost_clock_mode not in {"scheduler", "local_access"}:
        raise ValueError(
            "saver_ghost_clock_mode must be scheduler or local_access"
        )
    if not isinstance(ghost_clock_ab, bool):
        raise ValueError("saver_ghost_clock_ab must be boolean")
    if ghost_clock_ab and not (
        inferred_policy_mode == "saver"
        and bool(getattr(args, "diagnostic", False))
    ):
        raise ValueError(
            "ghost-clock A/B requires saver policy and --diagnostic"
        )
    if ghost_clock_mode == "local_access" and not ghost_clock_ab:
        raise ValueError(
            "local_access ghost clock requires --saver-ghost-clock-ab"
        )
    if ghost_clock_mode == "local_access" and not ghost_clock_pair:
        raise ValueError(
            "local_access ghost clock is reserved for --saver-ghost-clock-pair"
        )
    if (
        getattr(args, "_saver_policy_mode", None) is not None
        and requested_policy_mode != inferred_policy_mode
    ):
        raise ValueError(
            "SAVER policy identity disagrees with its ablation: "
            f"policy_mode={requested_policy_mode!r}, ablation={ablation!r}"
        )
    return {
        "connector_mode": mode,
        "policy_mode": inferred_policy_mode,
        "strategy_identity": (
            (
                TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY
                if (
                    float(getattr(args, "ssd_gb", 0.0)) > 0.0
                    and getattr(args, "saver_store_admission_mode", "adaptive")
                    == "adaptive"
                    and getattr(args, "saver_persistence_mode", "run") == "run"
                )
                else TIER_JOINT_CHAIN_SURVIVAL_IDENTITY
            )
            if inferred_policy_mode == "chain"
            else None
        ),
        "ablation": ablation,
        "ghost_clock_mode": ghost_clock_mode,
        "ghost_clock_ab": ghost_clock_ab,
        "saver_policy_pair": bool(getattr(args, "saver_policy_pair", False)),
        "saver_ghost_clock_pair": ghost_clock_pair,
        "pair_contract_sha256": getattr(
            args, "_saver_policy_pair_contract_sha256", None
        )
        or getattr(args, "_saver_ghost_clock_pair_contract_sha256", None),
    }


def _saver_policy_pair_contract(args: argparse.Namespace) -> dict[str, Any]:
    """Freeze every non-policy condition shared by the two SAVER points."""
    manifest = dict(getattr(args, "_trace_manifest", {}) or {})
    offered_rps = _manifest_request_rate(manifest)
    if bool(getattr(args, "saver_ghost_clock_pair", False)):
        offered_rps = 1.0
    return {
        "connector_mode": "saver-offload",
        "trace": {
            "sha256": manifest.get("trace_sha256"),
            "schema_version": manifest.get("trace_schema_version"),
            "arrival_profile": manifest.get("arrival_profile"),
            "arrival_process": manifest.get("arrival_process"),
        },
        "arrival": {
            "offered_rps": offered_rps,
            "offsets_rescaled": False,
            "max_dispatch_lag_ms": args.max_dispatch_lag_ms,
            "max_semaphore_queue_p95_ms": getattr(
                args, "max_semaphore_queue_p95_ms", 1.0
            ),
            "max_semaphore_queue_p99_ms": getattr(
                args, "max_semaphore_queue_p99_ms", 5.0
            ),
            "max_deadline_wakeup_p99_ms": getattr(
                args, "max_deadline_wakeup_p99_ms", 5.0
            ),
            "max_dispatch_lag_p99_ms": getattr(
                args, "max_dispatch_lag_p99_ms", 5.0
            ),
        },
        "slo": {
            "ttft_slo_ms": args.ttft_slo_ms,
            "e2e_slo_ms": args.e2e_slo_ms,
            "slo_success_fraction": args.slo_success_fraction,
            "min_achieved_fraction": args.min_achieved_fraction,
        },
        "resources": {
            "model": args.model,
            "model_path": args.model_path,
            "served_model_name": args.served_model_name,
            "context_len": args.context_len,
            "suffix_len": args.suffix_len,
            "output_len": args.output_len,
            "max_model_len": args.max_model_len,
            "context_margin": args.context_margin,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs,
            "max_concurrency": args.max_concurrency,
            "cpu_gb": args.cpu_gb,
            "ssd_gb": args.ssd_gb,
            "saver_persistence_mode": args.saver_persistence_mode,
            "mlt_mode": args.mlt_mode,
            "native_cpu_ops": args.native_cpu_ops,
            "mlt_staging_pool_mb": args.mlt_staging_pool_mb,
            "kv_cache_dtype": args.kv_cache_dtype,
            "saver_store_admission_mode": args.saver_store_admission_mode,
            **_single_result_store_probation_config(args),
            **_single_result_store_frontier_config(args),
            "saver_backing_max_active_requests": (
                args.saver_backing_max_active_requests
            ),
            "saver_backing_max_inflight_jobs": (
                args.saver_backing_max_inflight_jobs
            ),
            "promotion_max_owners": args.promotion_max_owners,
            "promotion_reserve_ratio": args.promotion_reserve_ratio,
            "promotion_queue_hard_timeout_s": (
                args.promotion_queue_hard_timeout_s
            ),
            "promotion_queue_safety_factor": (
                args.promotion_queue_safety_factor
            ),
            "promotion_max_waiters": args.promotion_max_waiters,
            "wsl": args.wsl,
            "port_base": args.port_base,
        },
        "recompute_profile": getattr(args, "_saver_recompute_profile", None),
    }


def _policy_pair_contract_sha256(contract: dict[str, Any]) -> str:
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _policy_identity_matches(
    actual: Any,
    expected: dict[str, Any],
) -> bool:
    """Require a point artifact to retain the selected SAVER policy exactly."""
    return isinstance(actual, dict) and all(
        actual.get(field) == value for field, value in expected.items()
    )


def _read_point_command_policy_identity(root: Path) -> dict[str, Any]:
    """Read the point command's persisted policy selector without raising."""
    path = root / "saver-offload" / "point" / "command.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "path": str(path),
            "policy_identity": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    identity = payload.get("policy_identity") if isinstance(payload, dict) else None
    return {
        "path": str(path),
        "policy_identity": identity if isinstance(identity, dict) else None,
        "error": "" if isinstance(identity, dict) else "policy_identity is missing",
    }


def _run_saver_policy_pair_connectivity(
    args: argparse.Namespace,
    root: Path,
) -> dict[str, Any]:
    """Run SAVER and its controlled LRU policy on one locked versioned trace.

    This is intentionally a two-point connectivity gate, rather than a
    sustainable-rate search: both policies must replay the manifest's exact
    arrival plan, and this artifact makes no performance or cross-connector
    claim.
    """
    contract = _saver_policy_pair_contract(args)
    contract_sha256 = _policy_pair_contract_sha256(contract)
    # Preserve the shared fingerprint on the base Namespace before copying it
    # so the two variants differ only in the policy selector below.
    args._saver_policy_pair_contract_sha256 = contract_sha256
    policies: dict[str, Any] = {}
    reasons: list[str] = []
    variant_differences: dict[str, list[str]] = {}
    for policy_mode, ablation in _SAVER_POLICY_PAIR_VARIANTS:
        policy_args = argparse.Namespace(**vars(args))
        policy_args._saver_policy_mode = policy_mode
        policy_args._saver_policy_ablation = ablation
        identity = _saver_policy_identity(policy_args, "saver-offload")
        differences = sorted(
            key
            for key in set(vars(args)) | set(vars(policy_args))
            if getattr(args, key, None) != getattr(policy_args, key, None)
        )
        variant_differences[policy_mode] = differences
        connectivity = run_connectivity(
            policy_args,
            "saver-offload",
            root / policy_mode,
        )
        point = connectivity.get("point")
        point = point if isinstance(point, dict) else {}
        command_evidence = _read_point_command_policy_identity(
            root / policy_mode
        )
        policies[policy_mode] = {
            "policy_identity": identity,
            "pair_contract_sha256": contract_sha256,
            "connectivity": connectivity,
            "actual_point_evidence": {
                "git_commit": point.get("git_commit"),
                "git_dirty": point.get("git_dirty"),
                "policy_identity": point.get("policy_identity"),
                "command": command_evidence,
            },
        }
        if connectivity.get("passed") is not True:
            reasons.append(
                f"{policy_mode}: {connectivity.get('reason') or 'connectivity failed'}"
            )

    expected_differences = {
        "saver": ["_saver_policy_mode"],
        "lru": ["_saver_policy_ablation", "_saver_policy_mode"],
    }
    actual_commits = {
        policy_mode: {
            "git_commit": entry["actual_point_evidence"]["git_commit"],
            "git_dirty": entry["actual_point_evidence"]["git_dirty"],
        }
        for policy_mode, entry in policies.items()
    }
    clean_commits = [
        record["git_commit"]
        for record in actual_commits.values()
        if isinstance(record["git_commit"], str)
        and bool(record["git_commit"].strip())
        and record["git_dirty"] is False
    ]
    common_commit = (
        clean_commits[0]
        if len(clean_commits) == len(_SAVER_POLICY_PAIR_VARIANTS)
        and len(set(clean_commits)) == 1
        else None
    )
    pairing_checks = {
        "exact_policy_variants": list(policies) == ["saver", "lru"],
        "same_connector_mode": all(
            entry["policy_identity"]["connector_mode"] == "saver-offload"
            for entry in policies.values()
        ),
        "same_pair_contract": all(
            entry["pair_contract_sha256"] == contract_sha256
            for entry in policies.values()
        ),
        "all_points_performance_claim_ineligible": all(
            entry["connectivity"].get("performance_claim_eligible") is False
            for entry in policies.values()
        ),
        "same_clean_point_commit": common_commit is not None,
        "point_policy_identity_matches_selector": all(
            _policy_identity_matches(
                entry["actual_point_evidence"]["policy_identity"],
                entry["policy_identity"],
            )
            for entry in policies.values()
        ),
        "command_policy_identity_matches_selector": all(
            _policy_identity_matches(
                entry["actual_point_evidence"]["command"]["policy_identity"],
                entry["policy_identity"],
            )
            for entry in policies.values()
        ),
        "policy_selector_only_difference": (
            variant_differences == expected_differences
        ),
        "no_cross_connector_comparison": True,
        "performance_claim_ineligible": True,
    }
    failed_checks = [name for name, passed in pairing_checks.items() if not passed]
    if failed_checks:
        reasons.append("invalid policy-pair contract: " + ", ".join(failed_checks))
    return {
        "schema_version": "saver.saver-policy-pair-connectivity-run.v1",
        "passed": not reasons,
        "reason": "; ".join(reasons),
        "point_count": len(policies),
        "performance_claim_eligible": False,
        "cross_connector_comparison_performed": False,
        "policy_pair": {
            "kind": "same-saver-data-plane-policy-pair",
            "shared_contract": contract,
            "shared_contract_sha256": contract_sha256,
            "variant_differences": variant_differences,
            "actual_commit_evidence": {
                "common_git_commit": common_commit,
                "by_policy": actual_commits,
            },
            "pairing_checks": pairing_checks,
        },
        "policies": policies,
    }


def _run_saver_ghost_clock_pair_connectivity(
    args: argparse.Namespace,
    root: Path,
) -> dict[str, Any]:
    """Run the scheduler-clock control before the engine-local clock variant.

    This diagnostic is intentionally ordered and fail-closed.  The local-clock
    point is never started unless the scheduler-clock point has independently
    established a complete, clean and identifiable connectivity artifact.
    """
    contract = _saver_policy_pair_contract(args)
    contract_sha256 = _policy_pair_contract_sha256(contract)
    args._saver_ghost_clock_pair_contract_sha256 = contract_sha256
    clocks: dict[str, Any] = {}
    reasons: list[str] = []

    def run_clock(clock_mode: str) -> dict[str, Any]:
        clock_args = argparse.Namespace(**vars(args))
        clock_args.saver_ghost_clock_mode = clock_mode
        clock_args.saver_ghost_clock_ab = True
        identity = _saver_policy_identity(clock_args, "saver-offload")
        connectivity = run_connectivity(
            clock_args,
            "saver-offload",
            root / clock_mode,
        )
        point = connectivity.get("point")
        point = point if isinstance(point, dict) else {}
        command_evidence = _read_point_command_policy_identity(
            root / clock_mode
        )
        return {
            "policy_identity": identity,
            "pair_contract_sha256": contract_sha256,
            "connectivity": connectivity,
            "actual_point_evidence": {
                "git_commit": point.get("git_commit"),
                "git_dirty": point.get("git_dirty"),
                "policy_identity": point.get("policy_identity"),
                "trace_sha256": (
                    point.get("trace", {}).get("sha256")
                    if isinstance(point.get("trace"), dict)
                    else None
                ),
                "recompute_profile": point.get("recompute_profile"),
                "measurement_valid": point.get("measurement_valid"),
                "ghost_clock_ab_evidence": point.get(
                    "ghost_clock_ab_evidence"
                ),
                "command": command_evidence,
            },
        }

    scheduler = run_clock("scheduler")
    clocks["scheduler"] = scheduler
    scheduler_actual = scheduler["actual_point_evidence"]
    scheduler_ghost_evidence = scheduler_actual["ghost_clock_ab_evidence"]
    scheduler_gate_checks = {
        "connectivity_passed": scheduler["connectivity"].get("passed") is True,
        "measurement_valid": scheduler_actual["measurement_valid"] is True,
        "ghost_clock_evidence": (
            isinstance(scheduler_ghost_evidence, dict)
            and scheduler_ghost_evidence.get("passed") is True
        ),
        "clean_point_commit": (
            isinstance(scheduler_actual["git_commit"], str)
            and bool(scheduler_actual["git_commit"].strip())
            and scheduler_actual["git_dirty"] is False
        ),
        "point_policy_identity_matches_selector": _policy_identity_matches(
            scheduler_actual["policy_identity"], scheduler["policy_identity"]
        ),
        "command_policy_identity_matches_selector": _policy_identity_matches(
            scheduler_actual["command"]["policy_identity"],
            scheduler["policy_identity"],
        ),
        "trace_matches_shared_contract": (
            scheduler_actual["trace_sha256"] == contract["trace"]["sha256"]
        ),
        "recompute_matches_shared_contract": (
            scheduler_actual["recompute_profile"] == contract["recompute_profile"]
        ),
    }
    failed_scheduler_checks = [
        name for name, passed in scheduler_gate_checks.items() if not passed
    ]
    if failed_scheduler_checks:
        reason = "scheduler control gate failed: " + ", ".join(
            failed_scheduler_checks
        )
        reasons.append(reason)
        clocks["local_access"] = {
            "status": "not_run",
            "reason": reason,
        }
        return {
            "schema_version": "saver.saver-ghost-clock-pair-connectivity-run.v1",
            "passed": False,
            "reason": "; ".join(reasons),
            "point_count": 1,
            "performance_claim_eligible": False,
            "cross_connector_comparison_performed": False,
            "ghost_clock_pair": {
                "kind": "same-saver-ghost-clock-connectivity-pair",
                "shared_contract": contract,
                "shared_contract_sha256": contract_sha256,
                "scheduler_gate_checks": scheduler_gate_checks,
                "local_access": clocks["local_access"],
            },
            "clocks": clocks,
        }

    local_access = run_clock("local_access")
    clocks["local_access"] = local_access
    identities = {
        clock_mode: entry["policy_identity"]
        for clock_mode, entry in clocks.items()
    }
    identity_differences = sorted(
        field
        for field in set(identities["scheduler"]) | set(identities["local_access"])
        if identities["scheduler"].get(field)
        != identities["local_access"].get(field)
    )
    actual_commits = {
        clock_mode: {
            "git_commit": entry["actual_point_evidence"]["git_commit"],
            "git_dirty": entry["actual_point_evidence"]["git_dirty"],
        }
        for clock_mode, entry in clocks.items()
    }
    clean_commits = [
        record["git_commit"]
        for record in actual_commits.values()
        if isinstance(record["git_commit"], str)
        and bool(record["git_commit"].strip())
        and record["git_dirty"] is False
    ]
    common_commit = (
        clean_commits[0]
        if len(clean_commits) == len(_SAVER_GHOST_CLOCK_PAIR_VARIANTS)
        and len(set(clean_commits)) == 1
        else None
    )
    pairing_checks = {
        "exact_clock_variants": list(clocks) == list(
            _SAVER_GHOST_CLOCK_PAIR_VARIANTS
        ),
        "both_connectivity_passed": all(
            entry["connectivity"].get("passed") is True
            for entry in clocks.values()
        ),
        "both_measurements_valid": all(
            entry["actual_point_evidence"]["measurement_valid"] is True
            for entry in clocks.values()
        ),
        "both_ghost_evidence_passed": all(
            isinstance(
                entry["actual_point_evidence"]["ghost_clock_ab_evidence"], dict
            )
            and entry["actual_point_evidence"]["ghost_clock_ab_evidence"].get(
                "passed"
            )
            is True
            for entry in clocks.values()
        ),
        "same_clean_point_commit": common_commit is not None,
        "same_trace_sha256": all(
            entry["actual_point_evidence"]["trace_sha256"]
            == contract["trace"]["sha256"]
            for entry in clocks.values()
        ),
        "same_recompute_profile": all(
            entry["actual_point_evidence"]["recompute_profile"]
            == contract["recompute_profile"]
            for entry in clocks.values()
        ),
        "same_pair_contract": all(
            entry["pair_contract_sha256"] == contract_sha256
            for entry in clocks.values()
        ),
        "point_policy_identity_matches_selector": all(
            _policy_identity_matches(
                entry["actual_point_evidence"]["policy_identity"],
                entry["policy_identity"],
            )
            for entry in clocks.values()
        ),
        "command_policy_identity_matches_selector": all(
            _policy_identity_matches(
                entry["actual_point_evidence"]["command"]["policy_identity"],
                entry["policy_identity"],
            )
            for entry in clocks.values()
        ),
        "clock_selector_only_difference": identity_differences
        == ["ghost_clock_mode"],
        "all_points_performance_claim_ineligible": all(
            entry["connectivity"].get("performance_claim_eligible") is False
            for entry in clocks.values()
        ),
        "no_cross_connector_comparison": True,
        "performance_claim_ineligible": True,
    }
    failed_checks = [name for name, passed in pairing_checks.items() if not passed]
    if failed_checks:
        reasons.append(
            "invalid ghost-clock pair contract: " + ", ".join(failed_checks)
        )
    return {
        "schema_version": "saver.saver-ghost-clock-pair-connectivity-run.v1",
        "passed": not reasons,
        "reason": "; ".join(reasons),
        "point_count": len(clocks),
        "performance_claim_eligible": False,
        "cross_connector_comparison_performed": False,
        "ghost_clock_pair": {
            "kind": "same-saver-ghost-clock-connectivity-pair",
            "shared_contract": contract,
            "shared_contract_sha256": contract_sha256,
            "variant_differences": identity_differences,
            "actual_commit_evidence": {
                "common_git_commit": common_commit,
                "by_clock": actual_commits,
            },
            "scheduler_gate_checks": scheduler_gate_checks,
            "pairing_checks": pairing_checks,
        },
        "clocks": clocks,
    }


def run_connectivity(
    args: argparse.Namespace,
    mode: str,
    root: Path,
) -> dict[str, Any]:
    """Run exactly one point at the immutable trace's original arrival rate."""
    offered_rps = _manifest_request_rate(getattr(args, "_trace_manifest", {}) or {})
    run_dir = root / mode / "point"
    point = _run_goodput_point(
        args,
        mode,
        offered_rps,
        1,
        run_dir,
        args.port_base,
    )
    evidence = _connectivity_evidence(args, mode, point)
    point["connectivity_evidence"] = evidence
    point["passed"] = evidence["passed"]
    if not point.get("reason") and not evidence["passed"]:
        point["reason"] = evidence["reason"]
    _atomic_json(run_dir / "point_result.json", point)
    return {
        "schema_version": "saver.trace-connectivity-run.v1",
        "passed": evidence["passed"],
        "reason": evidence["reason"],
        "mode": mode,
        "policy_identity": _saver_policy_identity(args, mode),
        "point_count": 1,
        "offered_rps": offered_rps,
        "arrival_rate_source": "locked_trace_manifest",
        "arrival_offsets_rescaled": False,
        "search_performed": False,
        "cross_mode_comparison_performed": False,
        "performance_claim_eligible": False,
        "actual_reuse_tier": evidence["actual_reuse_tier"],
        "evidence": evidence,
        "point": point,
    }


def run_throughput(args: argparse.Namespace, modes: list[str], root: Path) -> dict:
    fixed_rates = getattr(args, "_throughput_diagnostic_rates", [])
    if bool(getattr(args, "diagnostic", False)) and fixed_rates:
        return _run_fixed_throughput_diagnostic(args, modes, root, fixed_rates)

    mode_summaries: dict[str, Any] = {}
    all_points: dict[str, list[dict[str, Any]]] = {}
    point_index = 0
    for mode in modes:
        points: list[dict[str, Any]] = []

        def probe(rate: float, attempt: int) -> tuple[bool, str]:
            nonlocal point_index
            point_index += 1
            run_dir = root / mode / f"p{point_index:03d}-rps{rate:.6f}-a{attempt}"
            point = _run_goodput_point(
                args,
                mode,
                rate,
                attempt,
                run_dir,
                args.port_base + point_index,
            )
            points.append(point)
            _abort_failed_formal_same_boundary_gate(
                point.get("same_boundary_correctness_gate"),
                required=not bool(getattr(args, "diagnostic", False)),
            )
            return bool(point.get("passed")), str(point.get("reason", ""))

        boundary = search_sustainable_rate(
            probe,
            start_rps=args.start_rps,
            max_rps=args.max_rps,
            relative_precision=args.rate_precision,
            confirmations=args.throughput_confirmations,
        )
        all_points[mode] = points
        rate = boundary.max_passing
        mode_summaries[mode] = {
            "search": boundary.to_dict(),
            "max_sustainable_rps": rate,
            "request_goodput_rps": (
                _median_for_rate(points, rate, "request_goodput")
                if rate is not None else None
            ),
            "output_throughput_tok_s": (
                _median_for_rate(points, rate, "output_throughput")
                if rate is not None else None
            ),
            "total_token_throughput_tok_s": (
                _median_for_rate(points, rate, "total_token_throughput")
                if rate is not None else None
            ),
        }
        boundary_points = _boundary_points(points, rate)
        mode_summaries[mode]["resource_at_boundary"] = _median_point_fields(
            boundary_points,
            "resource",
            (
                "cpu_core_seconds",
                "cpu_pct",
                "cpu_pct_p50",
                "cpu_pct_p95",
                "cpu_pct_normalized",
                "cpu_saturation_fraction",
                "cpu_rss_idle_mb",
                "cpu_rss_peak_mb",
                "cpu_rss_delta_mb",
                "gpu_mem_idle_mb",
                "gpu_mem_peak_mb",
                "gpu_mem_delta_mb",
                "gpu_sm_util_pct_mean",
                "gpu_sm_util_pct_p50",
                "gpu_sm_util_pct_p95",
                "process_read_delta_bytes",
                "process_write_delta_bytes",
                "startup_s",
                "sampler_collection_time_s",
                "sampler_collection_p95_ms",
                "sampler_duty_fraction",
            ),
        )
        mode_summaries[mode]["system_overhead_at_boundary"] = _median_point_fields(
            boundary_points,
            "system_overhead",
            (
                "cpu_core_seconds_per_request",
                "process_read_bytes_per_request",
                "process_write_bytes_per_request",
                "physical_movement_bytes_per_request",
                "movement_amplification_per_restore_byte",
                "observed_ssd_read_write_ratio",
            ),
        )
        representative = boundary_points[-1] if boundary_points else {}
        mode_summaries[mode]["phase_summary_at_boundary"] = representative.get(
            "trace", {}
        ).get("phase_summary", {})
        mode_summaries[mode]["adaptation_at_boundary"] = representative.get(
            "trace", {}
        ).get("adaptation", {})
        _atomic_json(root / "throughput-progress.json", {
            "modes": mode_summaries,
            "points": all_points,
        })

    for mode, summary in mode_summaries.items():
        summary["primary_throughput_metric"] = "request_goodput_rps"
        summary["improvement_vs"] = {}
        for baseline_mode, baseline in mode_summaries.items():
            if baseline_mode == mode:
                continue
            summary["improvement_vs"][baseline_mode] = {
                "request_goodput": relative_improvement(
                    summary.get("request_goodput_rps"),
                    baseline.get("request_goodput_rps"),
                ),
                "max_sustainable_rps": relative_improvement(
                    summary.get("max_sustainable_rps"),
                    baseline.get("max_sustainable_rps"),
                ),
                "output_token_throughput": relative_improvement(
                    summary.get("output_throughput_tok_s"),
                    baseline.get("output_throughput_tok_s"),
                ),
                "total_token_throughput": relative_improvement(
                    summary.get("total_token_throughput_tok_s"),
                    baseline.get("total_token_throughput_tok_s"),
                ),
            }
        summary["headline_baseline"] = args.throughput_baseline
        summary["headline_improvement"] = summary["improvement_vs"].get(
            args.throughput_baseline
        )
    output_equivalence = _cross_mode_output_equivalence(
        mode_summaries, all_points, args.throughput_baseline
    )
    _apply_cross_mode_output_diagnostics(mode_summaries, output_equivalence)
    return {
        "modes": mode_summaries,
        "points": all_points,
        "cross_mode_output_equivalence": output_equivalence,
        "pareto_relations": _pareto_relations(mode_summaries),
    }


def _run_fixed_throughput_diagnostic(
    args: argparse.Namespace,
    modes: list[str],
    root: Path,
    rates: list[float],
) -> dict[str, Any]:
    """Run reviewed fixed rates without silently turning diagnostics into a search."""
    points: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    point_index = 0
    confirmations = int(args.throughput_diagnostic_confirmations)
    for mode in modes:
        mode_points: list[dict[str, Any]] = []
        fixed_points: list[dict[str, Any]] = []
        for rate in rates:
            rate_points: list[dict[str, Any]] = []
            for attempt in range(1, confirmations + 1):
                point_index += 1
                run_dir = (
                    root
                    / mode
                    / f"fixed-p{point_index:03d}-rps{rate:.6f}-a{attempt}"
                )
                point = _run_goodput_point(
                    args,
                    mode,
                    rate,
                    attempt,
                    run_dir,
                    args.port_base + point_index,
                )
                mode_points.append(point)
                rate_points.append(point)
                raw_failures = _throughput_measurement_failures(
                    point.get("raw")
                )
                if point.get("measurement_valid") is True and raw_failures:
                    prior_reason = str(point.get("measurement_reason") or "")
                    point["measurement_valid"] = False
                    point["measurement_reason"] = "; ".join(
                        value
                        for value in (
                            prior_reason,
                            "invalid raw throughput metrics: "
                            + ", ".join(raw_failures),
                        )
                        if value
                    )
                if point.get("measurement_valid") is not True:
                    points[mode] = mode_points
                    _atomic_json(
                        root / "throughput-diagnostic-progress.json",
                        {"modes": summaries, "points": points},
                    )
                    raise RuntimeError(
                        "fixed throughput diagnostic stopped at invalid "
                        f"measurement: mode={mode}, rate={rate}, "
                        f"attempt={attempt}, reason="
                        f"{point.get('measurement_reason') or point.get('reason', '')}"
                    )
            measured = [
                point
                for point in rate_points
                if point.get("measurement_valid") is True
            ]
            sustainable = [
                point
                for point in measured
                if point.get("slo_sustainable") is True
            ]

            def median_raw(field: str, *, steady: bool = False) -> float | None:
                if not measured:
                    raise RuntimeError(
                        "fixed throughput diagnostic has no valid measurements"
                    )
                if steady:
                    steady_presence = [
                        isinstance(point.get("raw"), dict)
                        and "steady_state" in point["raw"]
                        for point in measured
                    ]
                    if not any(steady_presence):
                        return None
                    if not all(steady_presence):
                        raise RuntimeError(
                            "fixed throughput diagnostic has inconsistent "
                            "steady-state metrics"
                        )
                values = []
                for point in measured:
                    raw = point.get("raw", {})
                    raw_failures = _throughput_measurement_failures(raw)
                    if raw_failures:
                        raise RuntimeError(
                            "fixed throughput diagnostic aggregation found "
                            "invalid raw throughput metrics: "
                            + ", ".join(raw_failures)
                        )
                    source = raw.get("steady_state", {}) if steady else raw
                    value = source.get(field)
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or float(value) < 0.0
                    ):
                        source_name = "steady_state" if steady else "raw"
                        raise RuntimeError(
                            "fixed throughput diagnostic aggregation found "
                            f"invalid {source_name}.{field}"
                        )
                    values.append(float(value))
                return statistics.median(values)

            fixed_points.append(
                {
                    "offered_rps": rate,
                    "attempts": len(rate_points),
                    "measurement_valid_attempts": len(measured),
                    "all_attempts_measurement_valid": (
                        len(measured) == len(rate_points)
                    ),
                    "slo_sustainable_attempts": len(sustainable),
                    "all_attempts_slo_sustainable": (
                        len(sustainable) == len(rate_points)
                    ),
                    # Retain this historical field for readers that treated
                    # it as the SLO result; evidence validity is separate.
                    "passing_attempts": len(sustainable),
                    "all_attempts_passed": len(sustainable) == len(rate_points),
                    "request_throughput_rps": median_raw(
                        "request_throughput"
                    ),
                    "input_throughput_tok_s": median_raw(
                        "input_throughput"
                    ),
                    "output_throughput_tok_s": median_raw(
                        "output_throughput"
                    ),
                    "total_token_throughput_tok_s": median_raw(
                        "total_token_throughput"
                    ),
                    "request_goodput_rps": median_raw("request_goodput"),
                    "steady_state": {
                        "request_throughput_rps": median_raw(
                            "request_throughput", steady=True
                        ),
                        "input_throughput_tok_s": median_raw(
                            "input_throughput", steady=True
                        ),
                        "output_throughput_tok_s": median_raw(
                            "output_throughput", steady=True
                        ),
                        "total_token_throughput_tok_s": median_raw(
                            "total_token_throughput", steady=True
                        ),
                        "request_goodput_rps": median_raw(
                            "request_goodput", steady=True
                        ),
                    },
                }
            )
        points[mode] = mode_points
        summaries[mode] = {
            "fixed_points": fixed_points,
            "all_points_passed": all(
                point["all_attempts_passed"] for point in fixed_points
            ),
            "evidence_valid": all(
                point["all_attempts_measurement_valid"]
                for point in fixed_points
            ),
            "max_sustainable_rps": None,
            "headline_improvement": None,
            "performance_claim_eligible": False,
        }
        _atomic_json(
            root / "throughput-diagnostic-progress.json",
            {"modes": summaries, "points": points},
        )
    return {
        "schema_version": "saver.fixed-throughput-diagnostic.v1",
        "diagnostic_only": True,
        "search_performed": False,
        "performance_claim_eligible": False,
        "fixed_rates_rps": rates,
        "confirmations": confirmations,
        "modes": summaries,
        "points": points,
        "reason": (
            "fixed diagnostic points calibrate measurement and candidate "
            "direction; they do not establish maximum sustainable goodput"
        ),
    }


def _read_working_set_tokens(
    run_dir: Path,
    payload: dict[str, Any] | None = None,
) -> int | None:
    contract = (
        payload.get("config", {}).get("workload_contract", {})
        if isinstance(payload, dict)
        else {}
    )
    if isinstance(contract, dict):
        cacheable = contract.get("working_set_cacheable_tokens")
        if (
            isinstance(cacheable, int)
            and not isinstance(cacheable, bool)
            and cacheable > 0
        ):
            return cacheable
    # Raw prompt lengths include vLLM's deliberately uncached final token.
    # Without the served-geometry contract, returning a larger number would
    # silently overstate effective reusable context.
    return None


def _read_capacity_recovery_coverage(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "request_samples.jsonl"
    if not path.is_file():
        return {
            "request_count": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "mean_fraction": None,
            "min_fraction": None,
        }
    samples, parse_errors = load_jsonl_objects([path])
    if parse_errors:
        raise RuntimeError(
            f"capacity request samples contain {len(parse_errors)} malformed records"
        )
    recovery = [
        sample for sample in samples if sample.get("metric_role") == "recovery"
    ]
    fractions = [
        int(sample.get("cached_tokens", 0) or 0)
        / max(1, int(sample.get("prompt_tokens", 0) or 0))
        for sample in recovery
    ]
    return {
        "request_count": len(recovery),
        "prompt_tokens": sum(
            int(sample.get("prompt_tokens", 0) or 0) for sample in recovery
        ),
        "cached_tokens": sum(
            int(sample.get("cached_tokens", 0) or 0) for sample in recovery
        ),
        "mean_fraction": statistics.mean(fractions) if fractions else None,
        "min_fraction": min(fractions) if fractions else None,
    }


def _capacity_reuse_source(recovery_cached: int, external: int) -> str | None:
    """Classify physical reuse across the complete GPU and external hierarchy."""
    if external > 0:
        return "external"
    if recovery_cached > 0:
        return "gpu-apc"
    return None


def _performance_claim_eligible_single_result(payload: dict[str, Any]) -> bool:
    """Reject diagnostic artifacts before formal capacity aggregation."""
    return not (
        payload.get("diagnostic_only") is True
        or payload.get("performance_claim_eligible") is False
    )


def _capacity_boundary_server_contract(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed unless a capacity diagnostic records its forced storage mode."""
    config = payload.get("config")
    if not isinstance(config, dict):
        config = {}
    contract = config.get("saver_capacity_boundary_server_contract")
    if not isinstance(contract, dict):
        contract = {}
    diagnostic_connector = contract.get("diagnostic_connector")
    cpu_pool = contract.get("cpu_pool")
    if not isinstance(cpu_pool, dict):
        cpu_pool = {}
    try:
        requested_gib = float(cpu_pool["requested_gib"])
        effective_gib = float(cpu_pool["effective_gib"])
        minimum_gib = float(cpu_pool["minimum_gib"])
        materialization_blocks = int(cpu_pool["materialization_blocks"])
        pool_blocks = int(cpu_pool["pool_blocks"])
        bytes_per_token = int(cpu_pool["geometry_bytes_per_token"])
        block_tokens = int(cpu_pool["geometry_block_tokens"])
        expected_minimum_gib = (
            pool_blocks * block_tokens * bytes_per_token / 1024**3
        )
        cpu_pool_valid = bool(
            all(math.isfinite(value) and value >= 0 for value in (
                requested_gib,
                effective_gib,
                minimum_gib,
            ))
            and materialization_blocks > 0
            and pool_blocks == materialization_blocks
            and cpu_pool.get("drain_strategy")
            == "per-prefix-ssd-store-manifest-v1"
            and bytes_per_token > 0
            and block_tokens > 0
            and cpu_pool.get("geometry_source") == "local_huggingface_config"
            and cpu_pool.get("geometry_dtype") in {
                "float16", "bfloat16", "float32"
            }
            and math.isclose(minimum_gib, expected_minimum_gib)
            and math.isclose(effective_gib, max(requested_gib, minimum_gib))
        )
    except (KeyError, TypeError, ValueError):
        cpu_pool_valid = False
    config_cpu_pool_matches = bool(
        cpu_pool_valid
        and all(
            config.get(f"capacity_boundary_cpu_pool_{config_name}")
            == cpu_pool.get(pool_name)
            for config_name, pool_name in (
                ("requested_gib", "requested_gib"),
                ("effective_gib", "effective_gib"),
                ("minimum_gib", "minimum_gib"),
                ("materialization_blocks", "materialization_blocks"),
                ("blocks", "pool_blocks"),
                ("drain_strategy", "drain_strategy"),
                ("geometry_source", "geometry_source"),
                ("geometry_dtype", "geometry_dtype"),
                ("geometry_bytes_per_token", "geometry_bytes_per_token"),
                ("geometry_block_tokens", "geometry_block_tokens"),
            )
        )
    )
    checks = {
        "config_capacity_boundary_diagnostic=true": (
            config.get("capacity_boundary_diagnostic") is True
        ),
        "config_connector_mode=saver-offload": (
            config.get("connector_mode") == "saver-offload"
        ),
        "config_backing_mode=eager": config.get("saver_backing_mode") == "eager",
        "config_store_admission_mode=all": (
            config.get("saver_store_admission_mode") == "all"
        ),
        "config_metrics_mode=diagnostic": (
            config.get("metrics_mode") == "diagnostic"
        ),
        "contract_connector_mode=saver-offload": (
            contract.get("connector_mode") == "saver-offload"
        ),
        "contract_requested_backing_mode_recorded": (
            "requested_backing_mode" in contract
            and contract.get("requested_backing_mode") in {None, "eager", "deferred"}
        ),
        "contract_requested_store_admission_mode_recorded": (
            "requested_store_admission_mode" in contract
            and contract.get("requested_store_admission_mode") in {None, "adaptive", "all"}
        ),
        "contract_requested_metrics_mode=diagnostic": (
            contract.get("requested_metrics_mode") == "diagnostic"
        ),
        "contract_backing_mode=eager": contract.get("backing_mode") == "eager",
        "contract_store_admission_mode=all": (
            contract.get("store_admission_mode") == "all"
        ),
        "contract_metrics_mode=diagnostic": (
            contract.get("metrics_mode") == "diagnostic"
        ),
        "contract_diagnostic_force_ssd_backing=true": (
            contract.get("diagnostic_force_ssd_backing") is True
        ),
        "contract_capacity_connector": (
            isinstance(diagnostic_connector, dict)
            and diagnostic_connector.get("name") == _SAVER_CAPACITY_CONNECTOR_NAME
            and diagnostic_connector.get("module") == _SAVER_CAPACITY_CONNECTOR_MODULE
            and diagnostic_connector.get("gate_mode") == "capacity-boundary-v1"
        ),
        "contract_capacity_cpu_pool": cpu_pool_valid,
        "config_capacity_cpu_pool_matches_contract": config_cpu_pool_matches,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "server_contract": contract or None,
        "cpu_pool": cpu_pool or None,
    }


def _capacity_point_classification(
    *,
    process_returncode: int,
    payload: dict[str, Any],
    client_contract_passed: bool,
    physical_coverage_passed: bool,
    exact: bool,
    errors: int,
    resource_valid: bool,
    commit_evidence_passed: bool,
    server_contract_passed: bool = False,
) -> str:
    """Classify a fixed capacity diagnostic without inventing a boundary."""
    capacity_evidence = payload.get("capacity_boundary_evidence", {})
    evidence_classification = (
        str(capacity_evidence.get("classification", "invalid_measurement"))
        if isinstance(capacity_evidence, dict)
        else "invalid_measurement"
    )
    common_gates = bool(
        process_returncode == 0
        and exact
        and errors == 0
        and client_contract_passed
        and resource_valid
        and commit_evidence_passed
        and server_contract_passed
    )
    if (
        not common_gates
        or not physical_coverage_passed
        or evidence_classification != "pass"
    ):
        return "invalid_measurement"
    return "pass"


def _capacity_point_contract(
    args: argparse.Namespace,
    *,
    capacity_boundary_diagnostic: bool,
) -> tuple[str, float]:
    if capacity_boundary_diagnostic:
        return "saver.capacity-boundary.v1", 1.0
    return "saver.effective-context.v2", float(args.capacity_hit_fraction)


def _build_capacity_command(
    args: argparse.Namespace,
    mode: str,
    fillers: int,
    run_dir: Path,
    port: int,
    *,
    capacity_boundary_diagnostic: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        "src/runtime/saver_bench.py",
        "--config",
        args.config,
        "--model",
        args.model,
        "--model-path",
        args.model_path,
        "--served-model-name",
        args.served_model_name,
        "--connector-mode",
        mode,
        "--workload",
        "working_set_reuse",
        "--context-len",
        str(args.context_len),
        "--output-len",
        str(args.output_len),
        "--max-model-len",
        str(max(args.max_model_len, args.context_len + args.output_len + args.context_margin)),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--lmcache-cpu-gb",
        str(args.cpu_gb),
        "--saver-ssd-gb",
        str(args.ssd_gb),
        "--capacity-fillers",
        str(fillers),
        "--mlt-mode",
        args.mlt_mode,
        "--native-cpu-ops",
        args.native_cpu_ops,
        "--mlt-staging-pool-mb",
        str(args.mlt_staging_pool_mb),
        "--saver-store-admission-mode",
        str(getattr(args, "saver_store_admission_mode", "adaptive")),
        "--saver-backing-max-active-requests",
        str(getattr(args, "saver_backing_max_active_requests", 0)),
        "--saver-backing-max-inflight-jobs",
        str(getattr(args, "saver_backing_max_inflight_jobs", 1)),
        "--promotion-max-owners",
        str(getattr(args, "promotion_max_owners", 2)),
        "--promotion-reserve-ratio",
        str(getattr(args, "promotion_reserve_ratio", 1.0)),
        "--promotion-queue-hard-timeout-s",
        str(getattr(args, "promotion_queue_hard_timeout_s", 1.0)),
        "--promotion-queue-safety-factor",
        str(getattr(args, "promotion_queue_safety_factor", 2.0)),
        "--promotion-max-waiters",
        str(getattr(args, "promotion_max_waiters", 64)),
        "--port",
        str(port),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(run_dir),
        "--runtime-parent",
        str(run_dir / "server-runtime"),
    ]
    if mode == "saver-offload" and getattr(args, "saver_policy_mode", None):
        command.extend(["--saver-policy-mode", args.saver_policy_mode])
    if capacity_boundary_diagnostic:
        if mode != "saver-offload":
            raise ValueError(
                "capacity-boundary diagnostic is only supported by saver-offload"
            )
        command.extend(["--capacity-boundary-diagnostic", "--metrics-mode", "diagnostic"])
    if mode == "saver-offload" and args.saver_persistence_mode == "restart":
        command.extend(["--saver-ssd-root", str(run_dir / "ssd")])
    if args.kv_cache_dtype:
        command.extend(["--kv-cache-dtype", args.kv_cache_dtype])
    if getattr(args, "saver_store_probation_tokens", None) is not None:
        command.extend(
            [
                "--saver-store-probation-tokens",
                str(args.saver_store_probation_tokens),
            ]
        )
    if getattr(args, "saver_store_frontier_growth_factor", None) is not None:
        command.extend(
            [
                "--saver-store-frontier-growth-factor",
                str(args.saver_store_frontier_growth_factor),
            ]
        )
    if args.wsl:
        command.append("--wsl")
    return command


def _run_capacity_point(
    args: argparse.Namespace,
    mode: str,
    fillers: int,
    attempt: int,
    run_dir: Path,
    port: int,
    *,
    capacity_boundary_diagnostic: bool = False,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=False)
    command = _build_capacity_command(
        args,
        mode,
        fillers,
        run_dir,
        port,
        capacity_boundary_diagnostic=capacity_boundary_diagnostic,
    )
    started = time.monotonic()
    try:
        if mode == "saver-offload":
            _ensure_point_disk_budget(run_dir, args.ssd_gb)
        process = subprocess.run(
            command,
            cwd=REPO,
            text=True,
            capture_output=True,
            timeout=args.point_timeout_s,
        )
        (run_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        result_path = run_dir / "single_result.json"
        payload = json.loads(result_path.read_text()) if result_path.is_file() else {}
        diagnostic_only = not _performance_claim_eligible_single_result(payload)
        exact = payload.get("validation", {}).get("exact_match") is True
        errors = int(payload.get("phase", {}).get("num_errors", 1) or 0)
        recovery_cached = int(
            payload.get("validation", {}).get("recovery_cached_tokens", 0) or 0
        )
        recovery_coverage = _read_capacity_recovery_coverage(run_dir)
        capacity_evidence = payload.get("capacity_boundary_evidence", {})
        if not isinstance(capacity_evidence, dict):
            capacity_evidence = {}
        client_contract_passed = (
            capacity_evidence.get("client_contract_passed") is True
        )
        server_contract_evidence = (
            _capacity_boundary_server_contract(payload)
            if capacity_boundary_diagnostic
            else None
        )
        physical_coverage_passed = (
            capacity_evidence.get("passed") is True
        )
        external = int(
            payload.get("metrics", {}).get("external_cache_hit_tokens", 0) or 0
        )
        saver = payload.get("saver", {})
        resource = payload.get("system", {})
        demote_count = int(saver.get("demote_count", 0) or 0)
        promote_count = int(saver.get("promote_count", 0) or 0)
        ssd_gpu_completed = int(
            saver.get("observed_window_tier_chain", {}).get(
                "ssd_to_gpu_completed_keys", 0
            )
            or 0
        )
        reuse_source = _capacity_reuse_source(recovery_cached, external)
        min_recovery_fraction = recovery_coverage.get("min_fraction")
        resource_valid = resource.get("valid") is True
        commit_evidence = _qualified_commit_evidence(
            args,
            git_commit=payload.get("config", {}).get("metrics_git_commit"),
            git_dirty=payload.get("config", {}).get("metrics_git_dirty"),
        )
        if capacity_boundary_diagnostic:
            classification = _capacity_point_classification(
                process_returncode=process.returncode,
                payload=payload,
                client_contract_passed=client_contract_passed,
                physical_coverage_passed=physical_coverage_passed,
                exact=exact,
                errors=errors,
                resource_valid=resource_valid,
                commit_evidence_passed=commit_evidence["passed"],
                server_contract_passed=bool(
                    server_contract_evidence
                    and server_contract_evidence.get("passed") is True
                ),
            )
            passed = classification == "pass"
        else:
            physical_reuse = (
                reuse_source is not None
                and recovery_coverage.get("request_count") == fillers
                and min_recovery_fraction is not None
                and float(min_recovery_fraction) >= args.capacity_hit_fraction
            )
            passed = bool(
                process.returncode == 0
                and not diagnostic_only
                and exact
                and errors == 0
                and physical_reuse
                and (resource_valid or getattr(args, "diagnostic", False))
                and commit_evidence["passed"]
            )
            classification = "pass" if passed else "invalid_measurement"
        server_contract_reason = (
            f"server_contract={server_contract_evidence.get('passed')}, "
            if isinstance(server_contract_evidence, dict)
            else ""
        )
        reason = ""
        if not passed:
            reason = (
                f"exit={process.returncode}, exact={exact}, errors={errors}, "
                f"classification={classification}, "
                f"client_contract={client_contract_passed}, "
                f"{server_contract_reason}"
                f"physical_coverage={physical_coverage_passed}, "
                f"recovery_cached_diagnostic={recovery_cached}, external={external}, "
                f"recovery_requests={recovery_coverage.get('request_count')}/{fillers}, "
                f"min_hit_fraction_diagnostic={min_recovery_fraction}, "
                f"diagnostic_only={diagnostic_only}, "
                f"resource_valid={resource_valid}, "
                f"commit={commit_evidence['reason'] or 'valid'}"
            )
        point_schema, required_hit_fraction = _capacity_point_contract(
            args,
            capacity_boundary_diagnostic=capacity_boundary_diagnostic,
        )
        point = {
            "schema_version": point_schema,
            "mode": mode,
            "fillers": fillers,
            "attempt": attempt,
            "passed": passed,
            "classification": classification,
            "boundary_eligible_failure": classification == "capacity_exhausted",
            "reason": reason,
            "diagnostic_only_artifact": diagnostic_only,
            "working_set_tokens": _read_working_set_tokens(run_dir, payload),
            "recovery_cached_tokens": recovery_cached,
            "external_hit_tokens": external,
            "physical_reuse_source": reuse_source,
            "recovery_coverage": recovery_coverage,
            "capacity_boundary_evidence": capacity_evidence,
            "required_min_hit_fraction": required_hit_fraction,
            "saver_demote_count": demote_count,
            "saver_promote_count": promote_count,
            "saver_ssd_to_gpu_completed_keys": ssd_gpu_completed,
            "saver_reuse_tier": (
                "ssd"
                if external > 0 and ssd_gpu_completed > 0
                else "cpu"
                if external > 0 and promote_count == 0
                else "cpu_or_ssd_unattributed"
                if external > 0
                else None
            ),
            "resource": resource,
            "system_overhead": _system_overhead(
                resource,
                saver,
                int(payload.get("phase", {}).get("num_success", 0) or 0),
            ),
            "git_commit": payload.get("config", {}).get("metrics_git_commit"),
            "git_dirty": payload.get("config", {}).get("metrics_git_dirty"),
            "qualified_commit_evidence": commit_evidence,
            "elapsed_s": time.monotonic() - started,
            "command": command,
        }
        if capacity_boundary_diagnostic:
            point["capacity_boundary_server_contract"] = server_contract_evidence
    except Exception as exc:
        point_schema, _required_hit_fraction = _capacity_point_contract(
            args,
            capacity_boundary_diagnostic=capacity_boundary_diagnostic,
        )
        point = {
            "schema_version": point_schema,
            "mode": mode,
            "fillers": fillers,
            "attempt": attempt,
            "passed": False,
            "classification": "invalid_measurement",
            "boundary_eligible_failure": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "elapsed_s": time.monotonic() - started,
            "command": command,
        }
    _atomic_json(run_dir / "capacity_point.json", point)
    if mode == "saver-offload":
        _cleanup_point_ssd(run_dir, retain=args.retain_point_ssd)
    return point


def _run_fixed_capacity_diagnostic(
    args: argparse.Namespace,
    modes: list[str],
    root: Path,
) -> dict:
    if modes != ["saver-offload"]:
        raise RuntimeError(
            "capacity-boundary diagnostic requires exactly --modes saver-offload"
        )
    fillers = getattr(args, "capacity_diagnostic_fillers", None)
    if fillers is None or int(fillers) <= 0:
        raise RuntimeError(
            "capacity-boundary diagnostic requires --capacity-diagnostic-fillers"
        )
    root.mkdir(parents=True, exist_ok=False)
    point = _run_capacity_point(
        args,
        "saver-offload",
        int(fillers),
        1,
        root / "saver-offload" / f"fixed-fill{int(fillers)}-a1",
        args.port_base + 1,
        capacity_boundary_diagnostic=True,
    )
    classification = str(point.get("classification", "invalid_measurement"))
    return {
        "schema_version": "saver.capacity-boundary.v1",
        "diagnostic_only": True,
        "performance_claim_eligible": False,
        "search_performed": False,
        "fixed_fillers": int(fillers),
        "point": point,
        "boundary_status": (
            "fixed_point_pass" if classification == "pass" else classification
        ),
        "boundary_eligible_failure": False,
        "effective_context_tokens": None,
        "context_extension_factor": None,
        "reason": (
            "one fixed diagnostic point cannot establish an effective-context "
            "boundary or a context-extension factor"
        ),
    }


def run_capacity(args: argparse.Namespace, modes: list[str], root: Path) -> dict:
    """Run an explicit fixed diagnostic, or retain the formal search path."""
    fixed_fillers = getattr(args, "capacity_diagnostic_fillers", None)
    if bool(getattr(args, "diagnostic", False)) and fixed_fillers is not None:
        return _run_fixed_capacity_diagnostic(args, modes, root)

    requested_modes = list(modes)
    modes = [
        mode for mode in modes
        if mode in {"saver-offload", "lmcache-cpu", "apc"}
    ]
    unavailable = {
        mode: "native mode has no KV reuse capacity"
        for mode in requested_modes
        if mode not in modes
    }
    if args.capacity_baseline not in modes:
        raise RuntimeError("capacity baseline must be one of the non-native modes")
    summaries: dict[str, Any] = {}
    all_points: dict[str, list[dict[str, Any]]] = {}
    point_index = 0
    for mode in modes:
        points: list[dict[str, Any]] = []

        def probe(fillers: int, attempt: int) -> tuple[bool, str]:
            nonlocal point_index
            point_index += 1
            run_dir = root / mode / f"p{point_index:03d}-fill{fillers}-a{attempt}"
            point = _run_capacity_point(
                args, mode, fillers, attempt, run_dir, args.port_base + point_index
            )
            points.append(point)
            return bool(point.get("passed")), str(point.get("reason", ""))

        boundary = search_integer_boundary(
            probe,
            start=args.start_fillers,
            maximum=args.max_fillers,
            resolution=args.filler_resolution,
            confirmations=args.capacity_confirmations,
        )
        max_fillers = boundary.max_passing
        matching = [
            point for point in points
            if point.get("passed") and point.get("fillers") == max_fillers
            and point.get("working_set_tokens") is not None
        ]
        working_set = (
            int(statistics.median(point["working_set_tokens"] for point in matching))
            if matching else None
        )
        boundary_censored = (
            boundary.max_passing is not None and boundary.first_failing is None
        )
        summaries[mode] = {
            "search": boundary.to_dict(),
            "boundary_censored": boundary_censored,
            "max_reusable_fillers": None if boundary_censored else max_fillers,
            "effective_context_tokens": None if boundary_censored else working_set,
            "reusable_fillers_lower_bound": max_fillers,
            "effective_context_tokens_lower_bound": working_set,
            "boundary_physical_reuse_sources": sorted({
                str(point["physical_reuse_source"])
                for point in matching
                if point.get("physical_reuse_source")
            }),
            "boundary_external_hit_tokens": (
                int(statistics.median(
                    int(point.get("external_hit_tokens", 0) or 0)
                    for point in matching
                ))
                if matching else None
            ),
            "boundary_saver_promote_count": (
                int(statistics.median(
                    int(point.get("saver_promote_count", 0) or 0)
                    for point in matching
                ))
                if matching and mode == "saver-offload" else None
            ),
            "resource_at_boundary": _median_point_fields(
                matching,
                "resource",
                (
                    "cpu_core_seconds",
                    "cpu_pct_mean",
                    "cpu_pct_p50",
                    "cpu_pct_p95",
                    "cpu_pct_normalized",
                    "cpu_saturation_fraction",
                    "cpu_rss_delta_mb",
                    "gpu_mem_delta_mb",
                    "gpu_sm_util_pct_mean",
                    "gpu_sm_util_pct_p50",
                    "gpu_sm_util_pct_p95",
                    "process_read_bytes",
                    "process_write_bytes",
                    "server_startup_s",
                    "sampler_collection_time_s",
                    "sampler_collection_p95_ms",
                    "sampler_duty_fraction",
                ),
            ),
        }
        all_points[mode] = points
        _atomic_json(root / "capacity-progress.json", {
            "modes": summaries,
            "points": all_points,
        })

    baseline_tokens = summaries[args.capacity_baseline]["effective_context_tokens"]
    for summary in summaries.values():
        tokens = summary.get("effective_context_tokens")
        summary["context_extension_factor"] = (
            tokens / baseline_tokens
            if tokens is not None and baseline_tokens and baseline_tokens > 0
            else None
        )
        summary["semantic_scope"] = "reusable_completed-prefix_kv_working_set"
        summary["active_request_context_extension_factor"] = None
        summary["active_request_context_note"] = (
            "external prefix caching does not extend vLLM's active request max_model_len"
        )
    return {"modes": summaries, "unavailable": unavailable, "points": all_points}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["throughput", "capacity", "all"], default="all")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", default="qwen3-4b")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--modes", default="saver-offload,lmcache-cpu,apc,native")
    parser.add_argument("--gate-result", action="append", default=[])
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument(
        "--saver-ghost-clock-mode",
        choices=["scheduler", "local_access"],
        default="scheduler",
        help=(
            "Ghost feedback clock for an isolated diagnostic A/B; local_access "
            "requires --diagnostic and --saver-ghost-clock-ab"
        ),
    )
    parser.add_argument(
        "--saver-ghost-clock-ab",
        action="store_true",
        help=(
            "internal ghost-clock evidence selector; use "
            "--saver-ghost-clock-pair for the diagnostic A/B"
        ),
    )
    parser.add_argument(
        "--saver-ghost-clock-pair",
        action="store_true",
        help=(
            "run scheduler-clock control then engine-local-clock SAVER as an "
            "ordered diagnostic connectivity-only pair"
        ),
    )
    parser.add_argument(
        "--saver-promotion-shadow",
        action="store_true",
        help=(
            "run the single locked 8 RPS SAVER promotion execution-funnel "
            "diagnostic and select at most one structural data-plane route"
        ),
    )
    parser.add_argument(
        "--saver-policy-pair",
        action="store_true",
        help=(
            "run SAVER online policy and controlled SAVER-LRU on the same "
            "locked versioned low_pressure trace as a non-performance connectivity pair"
        ),
    )
    parser.add_argument(
        "--saver-policy-mode",
        choices=["saver", "pace", "lru", "chain"],
        default=None,
        help=(
            "explicit SAVER replacement selector persisted in every point; "
            "chain selects second-touch CPU/SSD staging and exact reclaim in "
            "run+adaptive SSD configurations"
        ),
    )
    parser.add_argument(
        "--connectivity-only",
        action="store_true",
        help=(
            "strict locked versioned trace connectivity gate: run exactly one mode "
            "and one point at the manifest arrival rate; no search, comparison, "
            "capacity result, or performance claim"
        ),
    )
    parser.add_argument(
        "--disable-chunked-prefill",
        action="store_true",
        help=(
            "diagnostic only: pass --no-enable-chunked-prefill to the "
            "vLLM server"
        ),
    )
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--context-margin", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument(
        "--workload-gpu-blocks",
        type=int,
        default=None,
        help=(
            "fix vLLM's physical GPU KV block count via its public "
            "--num-gpu-blocks-override option"
        ),
    )
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--cpu-gb", type=float, default=0.25)
    parser.add_argument("--ssd-gb", type=float, default=4.0)
    parser.add_argument(
        "--saver-persistence-mode",
        choices=["run", "restart"],
        default="run",
        help=(
            "run uses point-scoped fast durability; restart enables strict "
            "cross-service persistence and is not the formal performance default"
        ),
    )
    parser.add_argument("--mlt-mode", choices=["off", "auto", "on"], default="auto")
    parser.add_argument(
        "--native-cpu-ops", choices=["off", "auto", "on"], default="auto"
    )
    parser.add_argument("--mlt-staging-pool-mb", type=float, default=64.0)
    parser.add_argument(
        "--saver-store-admission-mode",
        choices=["adaptive", "all"],
        default="adaptive",
    )
    parser.add_argument(
        "--saver-store-probation-tokens",
        type=int,
        default=None,
        help=(
            "Explicit first-owner frontier tokens; omitted uses 64 logical "
            "blocks only for run+adaptive+deferred, otherwise 16"
        ),
    )
    parser.add_argument(
        "--saver-store-frontier-growth-factor",
        type=int,
        default=None,
        help=(
            "Canonical-owner adaptive frontier growth; defaults to geometric "
            "4 only for run+adaptive+deferred, otherwise legacy linear 1"
        ),
    )
    parser.add_argument("--saver-backing-max-active-requests", type=int, default=0)
    parser.add_argument("--saver-backing-max-inflight-jobs", type=int, default=1)
    parser.add_argument("--promotion-max-owners", type=int, default=2)
    parser.add_argument("--promotion-reserve-ratio", type=float, default=1.0)
    parser.add_argument("--promotion-queue-hard-timeout-s", type=float, default=1.0)
    parser.add_argument("--promotion-queue-safety-factor", type=float, default=2.0)
    parser.add_argument("--promotion-max-waiters", type=int, default=64)
    parser.add_argument(
        "--recompute-cost-us",
        type=float,
        default=None,
        help="Measured cold TTFT for --recompute-cost-tokens (diagnostic only)",
    )
    parser.add_argument("--recompute-cost-tokens", type=int, default=None)
    parser.add_argument("--recompute-calibration-samples", type=int, default=5)
    parser.add_argument("--recompute-calibration-rps", type=float, default=0.5)
    parser.add_argument("--kv-cache-dtype", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wsl", action="store_true")
    parser.add_argument("--port-base", type=int, default=19100)
    parser.add_argument("--point-timeout-s", type=int, default=900)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument(
        "--retain-point-ssd",
        action="store_true",
        help="retain multi-GiB SAVER SSD payloads after each benchmark point",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=None,
        help="defaults to the supplied trace length, or 80 without a trace",
    )
    parser.add_argument(
        "--num-warmups",
        type=int,
        default=0,
        help="explicit client warmups; formal online-adaptation runs default to zero",
    )
    parser.add_argument("--num-prefixes", type=int, default=16)
    parser.add_argument("--trace-path", default=None)
    parser.add_argument(
        "--workload-scenario", choices=SCENARIOS, default="mixed"
    )
    parser.add_argument(
        "--mode-order-policy", choices=["seeded", "given"], default="seeded"
    )
    parser.add_argument("--mode-order-seed", type=int, default=20260717)
    parser.add_argument("--resource-sample-interval-s", type=float, default=0.5)
    parser.add_argument("--max-dispatch-lag-ms", type=float, default=250.0)
    parser.add_argument("--max-semaphore-queue-p95-ms", type=float, default=1.0)
    parser.add_argument("--max-semaphore-queue-p99-ms", type=float, default=5.0)
    parser.add_argument("--max-deadline-wakeup-p99-ms", type=float, default=5.0)
    parser.add_argument("--max-dispatch-lag-p99-ms", type=float, default=5.0)
    parser.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    parser.add_argument("--e2e-slo-ms", type=float, default=5000.0)
    parser.add_argument("--slo-success-fraction", type=float, default=0.99)
    parser.add_argument("--min-achieved-fraction", type=float, default=0.90)
    parser.add_argument("--start-rps", type=float, default=1.0)
    parser.add_argument("--max-rps", type=float, default=16.0)
    parser.add_argument("--rate-precision", type=float, default=0.10)
    parser.add_argument("--throughput-confirmations", type=int, default=2)
    parser.add_argument(
        "--throughput-diagnostic-rates",
        default=None,
        help=(
            "diagnostic-only comma-separated locked RPS points; bypasses "
            "the sustainable-rate search"
        ),
    )
    parser.add_argument(
        "--throughput-diagnostic-confirmations",
        type=int,
        default=1,
        help="attempts per locked diagnostic RPS point",
    )
    parser.add_argument("--throughput-baseline", default="native")
    parser.add_argument("--start-fillers", type=int, default=1)
    parser.add_argument("--max-fillers", type=int, default=256)
    parser.add_argument("--filler-resolution", type=int, default=1)
    parser.add_argument("--capacity-confirmations", type=int, default=3)
    parser.add_argument("--capacity-hit-fraction", type=float, default=0.95)
    parser.add_argument("--capacity-baseline", default="apc")
    parser.add_argument(
        "--capacity-diagnostic-fillers",
        type=int,
        default=None,
        help=(
            "one explicit working-set size for saver.capacity-boundary.v1; "
            "does not run a search or produce a context factor"
        ),
    )
    return parser.parse_args()


def _parse_throughput_diagnostic_rates(args) -> list[float]:
    if args.throughput_diagnostic_rates is None:
        return []
    if not args.diagnostic or args.phase != "throughput":
        raise SystemExit(
            "--throughput-diagnostic-rates requires --diagnostic and "
            "--phase throughput"
        )
    try:
        rates = [
            float(value.strip())
            for value in args.throughput_diagnostic_rates.split(",")
            if value.strip()
        ]
    except ValueError as exc:
        raise SystemExit(
            "--throughput-diagnostic-rates must contain numbers"
        ) from exc
    if (
        not rates
        or any(not math.isfinite(rate) or rate <= 0 for rate in rates)
        or len(set(rates)) != len(rates)
    ):
        raise SystemExit(
            "--throughput-diagnostic-rates must be unique positive numbers"
        )
    return sorted(rates)


def main() -> None:
    args = _parse_args()
    if args.saver_ghost_clock_ab:
        raise SystemExit(
            "--saver-ghost-clock-ab is internal; use "
            "--saver-ghost-clock-pair"
        )
    if args.saver_ghost_clock_mode != "scheduler" and not args.saver_ghost_clock_pair:
        raise SystemExit(
            "--saver-ghost-clock-mode local_access is reserved for "
            "--saver-ghost-clock-pair"
        )
    if args.saver_ghost_clock_pair and args.saver_ghost_clock_mode != "scheduler":
        raise SystemExit(
            "--saver-ghost-clock-pair fixes the control selector to scheduler"
        )
    if args.saver_ghost_clock_pair and args.saver_policy_pair:
        raise SystemExit(
            "--saver-ghost-clock-pair is incompatible with --saver-policy-pair"
        )
    if args.saver_policy_pair and args.saver_policy_mode is not None:
        raise SystemExit(
            "--saver-policy-pair owns its saver/lru selectors; do not combine "
            "it with --saver-policy-mode"
        )
    if args.saver_ghost_clock_pair and args.saver_policy_mode not in {None, "saver"}:
        raise SystemExit(
            "--saver-ghost-clock-pair requires --saver-policy-mode saver"
        )
    if args.saver_ghost_clock_pair and not args.diagnostic:
        raise SystemExit("--saver-ghost-clock-pair requires --diagnostic")
    if args.saver_ghost_clock_pair and not args.connectivity_only:
        raise SystemExit(
            "--saver-ghost-clock-pair requires --connectivity-only; it does "
            "not run a search or make a performance claim"
        )
    if args.saver_ghost_clock_pair and args.phase != "throughput":
        raise SystemExit("--saver-ghost-clock-pair requires --phase throughput")
    if args.saver_policy_pair and not args.connectivity_only:
        raise SystemExit(
            "--saver-policy-pair requires --connectivity-only; it does not "
            "run a rate search or make a performance claim"
        )
    if args.connectivity_only and args.diagnostic and not args.saver_ghost_clock_pair:
        raise SystemExit("--connectivity-only cannot be combined with --diagnostic")
    if args.connectivity_only and args.phase != "throughput":
        raise SystemExit("--connectivity-only requires --phase throughput")
    if args.connectivity_only and not args.trace_path:
        raise SystemExit("--connectivity-only requires a locked --trace-path")
    if args.connectivity_only and args.workload_scenario != "mixed":
        raise SystemExit("--connectivity-only requires --workload-scenario mixed")
    if args.connectivity_only and args.gate_result:
        raise SystemExit(
            "--connectivity-only does not consume formal --gate-result artifacts"
        )
    if args.disable_chunked_prefill and not args.diagnostic:
        raise SystemExit(
            "--disable-chunked-prefill is diagnostic-only; formal runs must "
            "keep the default vLLM chunked-prefill setting"
        )
    if args.context_len <= args.suffix_len:
        raise SystemExit("--context-len must exceed --suffix-len")
    if args.num_prompts is not None and args.num_prompts <= 0:
        raise SystemExit("--num-prompts must be positive")
    if not 0 < args.capacity_hit_fraction <= 1:
        raise SystemExit("--capacity-hit-fraction must be in (0, 1]")
    if args.promotion_max_owners <= 0:
        raise SystemExit("--promotion-max-owners must be positive")
    if (
        args.saver_store_probation_tokens is not None
        and args.saver_store_probation_tokens <= 0
    ):
        raise SystemExit("--saver-store-probation-tokens must be positive")
    if (
        args.saver_store_frontier_growth_factor is not None
        and args.saver_store_frontier_growth_factor <= 0
    ):
        raise SystemExit(
            "--saver-store-frontier-growth-factor must be positive"
        )
    if args.saver_backing_max_active_requests < 0:
        raise SystemExit("--saver-backing-max-active-requests cannot be negative")
    if args.saver_backing_max_inflight_jobs <= 0:
        raise SystemExit("--saver-backing-max-inflight-jobs must be positive")
    if not 0 < args.promotion_reserve_ratio <= 1:
        raise SystemExit("--promotion-reserve-ratio must be in (0, 1]")
    if args.promotion_queue_hard_timeout_s <= 0:
        raise SystemExit("--promotion-queue-hard-timeout-s must be positive")
    if args.promotion_queue_safety_factor <= 0:
        raise SystemExit("--promotion-queue-safety-factor must be positive")
    if args.promotion_max_waiters <= 0:
        raise SystemExit("--promotion-max-waiters must be positive")
    if (args.recompute_cost_us is None) != (args.recompute_cost_tokens is None):
        raise SystemExit(
            "--recompute-cost-us and --recompute-cost-tokens must be provided together"
        )
    if args.recompute_cost_us is not None and not args.diagnostic:
        raise SystemExit(
            "formal runs calibrate recompute cost automatically on a native "
            "same-context trace; explicit calibration is diagnostic-only"
        )
    if args.recompute_calibration_samples < 3:
        raise SystemExit("--recompute-calibration-samples must be at least 3")
    if args.recompute_calibration_rps <= 0:
        raise SystemExit("--recompute-calibration-rps must be positive")
    if args.resource_sample_interval_s <= 0:
        raise SystemExit("--resource-sample-interval-s must be positive")
    if args.max_dispatch_lag_ms <= 0:
        raise SystemExit("--max-dispatch-lag-ms must be positive")
    for name in (
        "max_semaphore_queue_p95_ms",
        "max_semaphore_queue_p99_ms",
        "max_deadline_wakeup_p99_ms",
        "max_dispatch_lag_p99_ms",
    ):
        if float(getattr(args, name)) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.max_semaphore_queue_p95_ms > args.max_semaphore_queue_p99_ms:
        raise SystemExit(
            "--max-semaphore-queue-p95-ms cannot exceed "
            "--max-semaphore-queue-p99-ms"
        )
    if not args.diagnostic and args.num_warmups != 0:
        raise SystemExit("formal online-adaptation runs require --num-warmups 0")
    args._throughput_diagnostic_rates = _parse_throughput_diagnostic_rates(args)
    if args.throughput_diagnostic_confirmations <= 0:
        raise SystemExit(
            "--throughput-diagnostic-confirmations must be positive"
        )
    modes = _parse_modes(args.modes, diagnostic=args.diagnostic)
    if args.saver_policy_mode is not None and "saver-offload" not in modes:
        raise SystemExit(
            "--saver-policy-mode requires saver-offload in --modes"
        )
    if args.capacity_diagnostic_fillers is not None and args.saver_policy_mode is not None:
        raise SystemExit(
            "--capacity-diagnostic-fillers owns deterministic LRU and rejects "
            "--saver-policy-mode"
        )
    if args.saver_promotion_shadow and args.saver_policy_mode not in {None, "saver"}:
        raise SystemExit(
            "--saver-promotion-shadow requires --saver-policy-mode saver"
        )
    if args.saver_ghost_clock_pair and modes != ["saver-offload"]:
        raise SystemExit(
            "--saver-ghost-clock-pair requires exactly --modes saver-offload"
        )
    if args.saver_promotion_shadow:
        shadow_contract = {
            "diagnostic": args.diagnostic is True,
            "throughput_phase": args.phase == "throughput",
            "saver_only": modes == ["saver-offload"],
            "locked_trace": bool(args.trace_path),
            "one_8rps_point": args._throughput_diagnostic_rates == [8.0],
            "one_confirmation": args.throughput_diagnostic_confirmations == 1,
            "context_4096": args.context_len == 4096,
            "output_1": args.output_len == 1,
            "max_model_len_8192": args.max_model_len == 8192,
            "gpu_utilization_045": math.isclose(
                args.gpu_memory_utilization, 0.45
            ),
            "max_num_seqs_4": args.max_num_seqs == 4,
            "max_concurrency_16": args.max_concurrency == 16,
            "cpu_025_gib": math.isclose(args.cpu_gb, 0.25),
            "ssd_4_gib": math.isclose(args.ssd_gb, 4.0),
            "run_persistence": args.saver_persistence_mode == "run",
            "mlt_off": args.mlt_mode == "off",
            "adaptive_store": args.saver_store_admission_mode == "adaptive",
            "backing_0_1": (
                args.saver_backing_max_active_requests == 0
                and args.saver_backing_max_inflight_jobs == 1
            ),
            "promotion_2_1": (
                args.promotion_max_owners == 2
                and math.isclose(args.promotion_reserve_ratio, 1.0)
            ),
            "80_requests": args.num_prompts == 80,
            "zero_warmups": args.num_warmups == 0,
            "recompute_4096": (
                args.recompute_cost_us is not None
                and args.recompute_cost_us > 0.0
                and args.recompute_cost_tokens == 4096
            ),
        }
        failed_shadow_contract = [
            name for name, passed in shadow_contract.items() if not passed
        ]
        if failed_shadow_contract:
            raise SystemExit(
                "--saver-promotion-shadow contract failed: "
                + ", ".join(failed_shadow_contract)
            )
    if args.saver_policy_pair and modes != ["saver-offload"]:
        raise SystemExit(
            "--saver-policy-pair requires exactly --modes saver-offload"
        )
    if args.connectivity_only and len(modes) != 1:
        raise SystemExit("--connectivity-only requires exactly one --modes entry")
    if (
        not args.diagnostic
        and args.workload_scenario == "mixed"
        and not args.trace_path
    ):
        raise SystemExit(
            "formal mixed runs require a pre-materialized --trace-path; "
            "generate and review the versioned JSONL/manifest first"
        )
    if args.mode_order_policy == "seeded":
        random.Random(args.mode_order_seed).shuffle(modes)
    args._mode_execution_order = list(modes)
    if (
        not args.connectivity_only
        and args.phase in {"throughput", "all"}
        and args.throughput_baseline not in modes
    ):
        raise SystemExit("throughput baseline must be included in --modes")
    root = Path(args.output_root).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"output root must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)

    trace_path: Path | None = None
    trace_manifest: dict[str, Any] | None = None
    if args.phase in {"throughput", "all"}:
        trace_path, trace_manifest = _prepare_trace(args, root)
        trace_requests, verified_manifest = load_trace(trace_path)
        if verified_manifest != trace_manifest:
            raise SystemExit("trace manifest changed after tokenizer verification")
        if args.saver_ghost_clock_pair:
            _require_ghost_clock_pair_one_rps(verified_manifest)
        if (
            args.saver_promotion_shadow
            and (
                verified_manifest.get("trace_sha256")
                != PROMOTION_SHADOW_TRACE_SHA256
                or sha256_file(trace_path) != PROMOTION_SHADOW_TRACE_SHA256
            )
        ):
            raise SystemExit(
                "--saver-promotion-shadow requires the reviewed 8 RPS "
                f"trace SHA {PROMOTION_SHADOW_TRACE_SHA256}"
            )
        try:
            _validate_trace_contract(args, trace_requests, verified_manifest)
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        args._trace_path = str(trace_path)
        args._trace_manifest = trace_manifest
        args._trace_requests = trace_requests
        if (
            args.connectivity_only
            and trace_manifest.get("trace_schema_version")
            not in {TRACE_SCHEMA_VERSION_V2, TRACE_SCHEMA_VERSION_V3}
        ):
            raise SystemExit(
                "--connectivity-only requires a v2 or v3 trace manifest"
            )
        if (
            args.connectivity_only
            and trace_manifest.get("arrival_profile", {}).get("id")
            != "low_pressure"
        ):
            raise SystemExit(
                "--connectivity-only requires a locked low_pressure arrival profile"
            )
    else:
        if args.num_prompts is None:
            args.num_prompts = 80
        args._trace_path = None
        args._trace_manifest = None
        args._trace_requests = []

    gates: dict[str, Any] = {}
    args._qualified_git_commit = None
    if not args.diagnostic and not args.connectivity_only:
        gate_map = _load_gate_map(args.gate_result)
        missing = [mode for mode in modes if mode not in gate_map]
        if missing:
            raise SystemExit(f"formal run requires --gate-result for: {missing}")
        gates = {mode: _validate_gate(mode, gate_map[mode]) for mode in modes}
        commits = {gate["commit"] for gate in gates.values()}
        if len(commits) != 1:
            raise SystemExit("formal gate results must come from the same clean commit")
        args._qualified_git_commit = next(iter(commits))
        logical_models = {
            gate["model_identity"].get("model") for gate in gates.values()
        }
        if logical_models != {args.model}:
            raise SystemExit(
                "formal gates must qualify the requested logical model on one clean commit"
            )

    recompute_profile = None
    if args.recompute_cost_us is not None:
        if args.recompute_cost_us <= 0 or args.recompute_cost_tokens <= 0:
            raise SystemExit("explicit recompute calibration must be positive")
        recompute_profile = {
            "saver_recompute_cost_us": float(args.recompute_cost_us),
            "saver_recompute_tokens": int(args.recompute_cost_tokens),
            "saver_recompute_source": "explicit_measured_cold_ttft",
        }
    recompute_calibration = None
    if _needs_recompute_calibration(
        args,
        modes,
        profile_available=recompute_profile is not None,
    ):
        expected_commit = next(iter({gate["commit"] for gate in gates.values()}), None)
        recompute_profile, recompute_calibration = _run_recompute_calibration(
            args,
            root,
            expected_commit=expected_commit,
        )
    args._saver_recompute_profile = recompute_profile

    if args.connectivity_only:
        connectivity = (
            _run_saver_ghost_clock_pair_connectivity(args, root / "connectivity")
            if args.saver_ghost_clock_pair
            else (
                _run_saver_policy_pair_connectivity(args, root / "connectivity")
                if args.saver_policy_pair
                else run_connectivity(
                    args,
                    modes[0],
                    root / "connectivity",
                )
            )
        )
        report = {
            "schema_version": (
                "saver.saver-ghost-clock-pair-connectivity.v1"
                if args.saver_ghost_clock_pair
                else (
                    "saver.saver-policy-pair-connectivity.v1"
                    if args.saver_policy_pair
                    else "saver.trace-connectivity.v1"
                )
            ),
            "method": {
                "kind": (
                    "locked-versioned-saver-ghost-clock-pair-connectivity-only"
                    if args.saver_ghost_clock_pair
                    else (
                        "locked-versioned-saver-policy-pair-connectivity-only"
                        if args.saver_policy_pair
                        else "locked-versioned-trace-connectivity-only"
                    )
                ),
                "point_count": connectivity["point_count"],
                "search_performed": False,
                "cross_mode_comparison_performed": False,
                "cross_connector_comparison_performed": False,
                "performance_claim_eligible": False,
            },
            "trace": {
                "path": str(trace_path),
                "manifest": trace_manifest,
                "token_lcp_verification": getattr(
                    args, "_trace_token_lcp_verification", None
                ),
            },
            "config": {
                key: value
                for key, value in vars(args).items()
                if not key.startswith("_")
            },
            "connectivity": connectivity,
            "policy_pair": (
                connectivity.get("policy_pair") if args.saver_policy_pair else None
            ),
            "ghost_clock_pair": (
                connectivity.get("ghost_clock_pair")
                if args.saver_ghost_clock_pair
                else None
            ),
            "evidence_status": {
                "formal_performance": False,
                "connectivity_gate": True,
                "passed": connectivity["passed"],
                "performance_claim_eligible": False,
                "native_linux_required": True,
            },
        }
        _atomic_json(root / "competition_metrics.json", report)
        _write_sha256_manifest(root)
        if not connectivity["passed"]:
            raise SystemExit(connectivity["reason"] or "connectivity gate failed")
        return

    report: dict[str, Any] = {
        "schema_version": "saver.competition-metrics.v2",
        "method": {
            "throughput": "Poisson request-rate search under TTFT/E2E SLO",
            "effective_context": (
                "maximum physically reusable KV working-set tokens at fixed "
                "per-request context, exponential bracket plus binary search"
            ),
            "mode_execution_order": list(modes),
            "mode_order_policy": args.mode_order_policy,
            "mode_order_seed": args.mode_order_seed,
        },
        "gates": gates,
        "recompute_profile": recompute_profile,
        "recompute_calibration": recompute_calibration,
        "trace": {
            "path": str(trace_path) if trace_path else None,
            "manifest": trace_manifest,
            "token_lcp_verification": getattr(
                args, "_trace_token_lcp_verification", None
            ),
        },
        "config": {
            key: value for key, value in vars(args).items() if not key.startswith("_")
        },
    }
    if args.phase in {"throughput", "all"}:
        report["throughput"] = run_throughput(args, modes, root / "throughput")
    if args.phase in {"capacity", "all"}:
        report["effective_context"] = run_capacity(
            args, modes, root / "effective-context"
        )
    throughput_modes = report.get("throughput", {}).get("modes", {})
    report["evidence_status"] = {
        "formal": not args.diagnostic,
        "trace_verified": bool(trace_manifest),
        "throughput_modes_valid": (
            all(summary.get("evidence_valid") is True for summary in throughput_modes.values())
            if throughput_modes
            else None
        ),
        "note": (
            "native Linux execution is still required before making performance claims"
        ),
    }
    if (
        args.phase == "capacity"
        and args.diagnostic
        and args.capacity_diagnostic_fillers is not None
    ):
        report["scorecard"] = {
            "available": False,
            "reason": "fixed capacity diagnostic does not establish a boundary",
        }
    elif args.diagnostic and args._throughput_diagnostic_rates:
        report["scorecard"] = {
            "available": False,
            "reason": (
                "fixed throughput diagnostics do not establish a sustainable "
                "goodput boundary"
            ),
        }
    else:
        report["scorecard"] = build_competition_scorecard(
            report,
            modes=modes,
            throughput_baseline=args.throughput_baseline,
            capacity_baseline=args.capacity_baseline,
        )
    _atomic_json(root / "competition_metrics.json", report)


if __name__ == "__main__":
    main()
