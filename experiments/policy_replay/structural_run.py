"""One-shot, authority-bound runner for the structural Signal Audit."""

from __future__ import annotations

import copy
import inspect
import json
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import build_cost_profile
from .authority import (
    baseline_carry_forward_eligibility,
    benchmark_bundle_lock_sha256,
    validate_baseline_carry_forward,
    validate_baseline_performance_authority,
    validate_benchmark_bundle_lock,
)
from .contracts import (
    COST_PROFILE_SCHEMA_VERSION,
    ContractError,
    jsonl_bytes,
    load_json,
    sha256_bytes,
    sha256_json,
    validate_cost_profile,
    validate_policy_evaluation,
    write_json,
    write_jsonl,
)
from .evaluation import analyze_policy_run, build_policy_eval_run
from .materialize import load_access_artifact
from .replay import ReplayConfig, replay_access_stream
from .structural_audit import CausalSurvivalAuditPolicy
from .structural_gate import (
    EXTERNAL_LOGICAL_COST_PROXY_SCHEMA_VERSION,
    build_structural_adjudication,
)


def _repository_identity() -> tuple[str, bool]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(f"cannot observe structural repository identity: {exc}") from exc
    if not commit:
        raise ContractError("structural repository commit is empty")
    return commit, dirty


def _source_sha256(policy: CausalSurvivalAuditPolicy) -> str:
    adapter_path = inspect.getsourcefile(type(policy))
    core_path = inspect.getsourcefile(type(policy.ranker))
    if adapter_path is None or core_path is None:
        raise ContractError("cannot bind structural adapter/core source")
    return sha256_json(
        {
            "adapter_sha256": sha256_bytes(Path(adapter_path).read_bytes()),
            "core_sha256": sha256_bytes(Path(core_path).read_bytes()),
        }
    )


def _baseline_evaluation_view(
    evaluation: Any,
) -> tuple[dict[str, Any], bool]:
    """Validate raw evidence or sanitize only the historical native claim."""
    try:
        validate_policy_evaluation(evaluation)
    except ContractError as original_error:
        if (
            not isinstance(evaluation, dict)
            or not isinstance(evaluation.get("qualification"), dict)
            or evaluation["qualification"].get("native_candidate_eligible")
            is not True
        ):
            raise ContractError(
                "structural baseline evaluation is invalid and has no compatible "
                "legacy native claim"
            ) from original_error
        compatible = copy.deepcopy(evaluation)
        compatible["qualification"]["native_candidate_eligible"] = False
        try:
            validate_policy_evaluation(compatible)
        except ContractError as compatibility_error:
            raise ContractError(
                "structural baseline evaluation has errors beyond the compatible "
                "legacy native claim"
            ) from compatibility_error
        return compatible, True
    return evaluation, False


def _parse_jsonl_bytes(payload: bytes, *, label: str) -> list[dict[str, Any]]:
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ContractError(f"{label} is not UTF-8 JSONL") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(
                f"invalid {label} JSONL at line {line_number}: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise ContractError(
                f"{label} JSONL row {line_number} must be an object"
            )
        rows.append(row)
    return rows


def _expected_context_tokens(
    access_rows: Sequence[Mapping[str, Any]],
) -> int:
    request_tokens: dict[str, int] = {}
    for row in access_rows:
        request_id = str(row["request_id"])
        request_tokens[request_id] = request_tokens.get(request_id, 0) + int(
            row["token_count"]
        )
    return max(request_tokens.values(), default=0)


def validate_external_logical_cost_inputs(
    *,
    cost_profile_path: Path,
    cost_samples_path: Path,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    performance_authority: Mapping[str, Any],
    candidate_repository_commit: str,
) -> dict[str, Any]:
    """Validate a carried action-cost profile without relaxing commit contracts."""
    validate_baseline_performance_authority(performance_authority)
    profile_bytes = cost_profile_path.read_bytes()
    samples_bytes = cost_samples_path.read_bytes()
    try:
        profile = json.loads(profile_bytes)
    except (TypeError, ValueError) as exc:
        raise ContractError("structural cost profile is not valid JSON") from exc
    if not isinstance(profile, dict):
        raise ContractError("structural cost profile must be an object")
    validate_cost_profile(profile)
    if profile.get("schema_version") != COST_PROFILE_SCHEMA_VERSION:
        raise ContractError("structural external cost profile must use v2")

    samples = _parse_jsonl_bytes(samples_bytes, label="structural cost samples")
    profile_sha = sha256_bytes(profile_bytes)
    canonical_profile_sha = sha256_json(profile)
    samples_sha = sha256_bytes(samples_bytes)
    canonical_samples_sha = sha256_bytes(jsonl_bytes(samples))
    if profile_sha != canonical_profile_sha:
        raise ContractError("structural cost profile bytes are not canonical")
    if samples_sha != canonical_samples_sha:
        raise ContractError("structural cost samples bytes are not canonical")
    if profile_sha != performance_authority["cost_profile_sha256"]:
        raise ContractError(
            "structural supplied cost profile differs from baseline performance "
            "authority"
        )
    if profile.get("samples_sha256") != samples_sha:
        raise ContractError("structural cost profile does not bind raw samples")

    rebuilt = build_cost_profile(identity=profile["identity"], samples=samples)
    if rebuilt != profile:
        raise ContractError(
            "structural cost profile differs from raw sample re-aggregation"
        )

    geometry = access_manifest["geometry"]
    identity = profile["identity"]
    expected_identity = {
        "model": geometry["model"],
        "revision": geometry["revision"],
        "tokenizer": geometry["tokenizer"],
        "geometry": geometry,
    }
    for field, expected in expected_identity.items():
        if identity.get(field) != expected:
            raise ContractError(
                f"structural external cost {field} differs from candidate"
            )
    expected_geometry_sha = sha256_json(geometry)
    if (
        "geometry_sha256" in identity
        and identity["geometry_sha256"] != expected_geometry_sha
    ):
        raise ContractError(
            "structural external cost geometry SHA differs from candidate"
        )
    for field in (
        "block_tokens",
        "kv_group_count",
        "row_bytes",
        "logical_block_bytes",
    ):
        if field in identity and identity[field] != geometry[field]:
            raise ContractError(
                f"structural external cost {field} differs from candidate"
            )
    context = identity.get("context")
    if isinstance(context, bool):
        raise ContractError("structural external cost context must be an integer")
    try:
        context_tokens = int(context)
    except (TypeError, ValueError) as exc:
        raise ContractError(
            "structural external cost context must be an integer"
        ) from exc
    expected_context = _expected_context_tokens(access_rows)
    if context_tokens != expected_context:
        raise ContractError(
            "structural external cost context differs from candidate"
        )
    source_commit = identity.get("commit")
    if not isinstance(source_commit, str) or not source_commit:
        raise ContractError("structural external cost commit must be observed")
    if (
        not isinstance(candidate_repository_commit, str)
        or not candidate_repository_commit
    ):
        raise ContractError("structural candidate commit must be observed")

    return {
        "profile": profile,
        "samples": samples,
        "profile_bytes": profile_bytes,
        "samples_bytes": samples_bytes,
        "cost_profile_sha256": profile_sha,
        "cost_samples_sha256": samples_sha,
        "cost_profile_commit": source_commit,
        "candidate_repository_commit": candidate_repository_commit,
        "model_id": geometry["model"],
        "model_revision": geometry["revision"],
        "tokenizer_sha256": sha256_json(geometry["tokenizer"]),
        "geometry_sha256": expected_geometry_sha,
        "block_tokens": int(geometry["block_tokens"]),
        "context_tokens": context_tokens,
    }


def build_candidate_external_logical_cost_proxy(
    *,
    validated_cost: Mapping[str, Any],
    candidate_evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply carried per-block costs to a no-cost candidate evaluation."""
    validate_policy_evaluation(candidate_evaluation)
    if (
        candidate_evaluation["identity"]["cost_profile_sha256"] is not None
        or candidate_evaluation["metrics"]["cost"]["available"]
        or candidate_evaluation["metrics"]["cost"]["net_prefix_saved_us"]
        is not None
    ):
        raise ContractError("structural candidate evaluation must remain no-cost")
    timing = candidate_evaluation["metrics"].get("decision_timing")
    if not isinstance(timing, Mapping) or timing.get("scope") != "decision_total_wall":
        raise ContractError(
            "structural external proxy requires current total-wall timing"
        )
    total_wall_sum_ns = int(timing["sum_ns"])
    if total_wall_sum_ns <= 0:
        raise ContractError(
            "structural external proxy requires positive total-wall timing"
        )

    profile = validated_cost["profile"]
    recompute_p50 = profile["actions"]["recompute"]["p50_us"]
    cpu_load_p50 = profile["actions"]["cpu_load"]["p50_us"]
    if recompute_p50 is None or cpu_load_p50 is None:
        raise ContractError(
            "structural external proxy requires recompute and cpu_load P50"
        )
    continuous_tokens = int(
        candidate_evaluation["metrics"]["overall"][
            "continuous_prefix_hit_tokens"
        ]
    )
    block_tokens = int(validated_cost["block_tokens"])
    recompute_p50_us = float(recompute_p50)
    cpu_load_p50_us = float(cpu_load_p50)
    avoided_recompute_us = (
        continuous_tokens / block_tokens * recompute_p50_us
    )
    cpu_load_us = continuous_tokens / block_tokens * cpu_load_p50_us
    decision_total_wall_us = total_wall_sum_ns / 1_000.0
    net_prefix_saved_us = (
        avoided_recompute_us - cpu_load_us - decision_total_wall_us
    )
    return {
        "schema_version": EXTERNAL_LOGICAL_COST_PROXY_SCHEMA_VERSION,
        "scope": "external_logical_proxy_not_native_performance",
        "source": {
            "cost_profile_sha256": validated_cost["cost_profile_sha256"],
            "cost_samples_sha256": validated_cost["cost_samples_sha256"],
            "cost_profile_commit": validated_cost["cost_profile_commit"],
            "candidate_repository_commit": validated_cost[
                "candidate_repository_commit"
            ],
            "commit_equality_exempted": True,
        },
        "identity": {
            "model_id": validated_cost["model_id"],
            "model_revision": validated_cost["model_revision"],
            "tokenizer_sha256": validated_cost["tokenizer_sha256"],
            "geometry_sha256": validated_cost["geometry_sha256"],
            "block_tokens": block_tokens,
            "context_tokens": validated_cost["context_tokens"],
        },
        "formula": {
            "expression": (
                "continuous_prefix_hit_tokens / block_tokens * "
                "(recompute_p50_us_per_block - cpu_load_p50_us_per_block) "
                "- decision_total_wall_sum_ns / 1000"
            ),
            "continuous_prefix_hit_tokens": continuous_tokens,
            "recompute_p50_us_per_block": recompute_p50_us,
            "cpu_load_p50_us_per_block": cpu_load_p50_us,
            "avoided_recompute_us": avoided_recompute_us,
            "cpu_load_us": cpu_load_us,
            "decision_total_wall_sum_ns": total_wall_sum_ns,
            "decision_total_wall_us": decision_total_wall_us,
            "net_prefix_saved_us": net_prefix_saved_us,
        },
        "claim_boundary": {
            "logical_proxy_only": True,
            "native_performance": False,
            "physical_hit": False,
            "goodput_or_throughput": False,
        },
    }


def run_structural_signal_audit(
    *,
    access_path: Path,
    access_manifest_path: Path,
    bundle_lock_path: Path,
    baseline_carry_forward_path: Path,
    baseline_current_identity_path: Path,
    baseline_evaluation_path: Path,
    capacity_bytes: int,
    output_dir: Path,
    run_id: str,
    argv: list[str],
    cost_profile_path: Path | None = None,
    cost_samples_path: Path | None = None,
) -> dict[str, Any]:
    """Run exactly one calibration candidate and emit compact gate evidence."""
    failed_analysis_dir = Path(f"{output_dir}.failed-analysis")
    if output_dir.exists():
        raise ContractError("structural output directory must not already exist")
    if failed_analysis_dir.exists():
        raise ContractError(
            "structural failed-analysis directory must not already exist"
        )
    if not output_dir.parent.exists():
        output_dir.parent.mkdir(parents=True)
    if not run_id:
        raise ContractError("structural run ID must be non-empty")
    if capacity_bytes <= 0:
        raise ContractError("structural capacity must be positive")
    if (cost_profile_path is None) != (cost_samples_path is None):
        raise ContractError("structural cost profile and samples must be supplied together")

    access_rows, access_manifest = load_access_artifact(
        access_path,
        access_manifest_path,
    )
    access_sha = str(access_manifest["access_stream_sha256"])
    access_manifest_sha = sha256_bytes(access_manifest_path.read_bytes())
    bundle_lock = load_json(bundle_lock_path)
    validate_benchmark_bundle_lock(bundle_lock)
    bundle_sha = benchmark_bundle_lock_sha256(bundle_lock)
    if (
        bundle_lock["policy_access"]["payload_sha256"] != access_sha
        or bundle_lock["policy_access"]["manifest_sha256"]
        != access_manifest_sha
    ):
        raise ContractError("structural bundle lock differs from access authority")
    geometry = access_manifest["geometry"]
    trace_identity = access_manifest["trace_identity"]
    workload = bundle_lock["workload"]
    if (
        bundle_lock["trace"]["payload_sha256"]
        != trace_identity["trace_sha256"]
        or bundle_lock["trace"]["schema_version"]
        != trace_identity["trace_schema_version"]
        or workload["model_id"] != geometry["model"]
        or workload["model_revision"] != geometry["revision"]
        or workload["tokenizer_sha256"] != sha256_json(geometry["tokenizer"])
        or workload["geometry_sha256"] != sha256_json(geometry)
        or workload["arrival_sha256"]
        != trace_identity["arrival_identity_sha256"]
        or workload["lane"] != "policy_replay"
        or workload["capacity_bytes"] != capacity_bytes
        or workload["replay_mode"] != "logical_production_bounded"
        or workload["argv_sha256"] != sha256_json(argv)
        or workload["argv"] != argv
    ):
        raise ContractError("structural bundle workload differs from access manifest")

    baseline_authority = load_json(baseline_carry_forward_path)
    validate_baseline_carry_forward(baseline_authority)
    current_identity = load_json(baseline_current_identity_path)
    authority_decision = baseline_carry_forward_eligibility(
        baseline_authority,
        current_identity=current_identity,
        expected_scope=(
            "performance" if cost_profile_path is not None else "semantic"
        ),
    )
    if not authority_decision["eligible"]:
        mismatches = ", ".join(authority_decision["mismatches"])
        raise ContractError(
            f"structural LRU carry-forward is ineligible: {mismatches}"
        )
    baseline_evaluation_bytes = baseline_evaluation_path.read_bytes()
    baseline_evaluation_sha = sha256_bytes(baseline_evaluation_bytes)
    if baseline_authority["result_sha256"] != baseline_evaluation_sha:
        raise ContractError("structural baseline authority does not bind evaluation")
    try:
        raw_baseline_evaluation = json.loads(baseline_evaluation_bytes)
    except (TypeError, ValueError) as exc:
        raise ContractError("structural baseline evaluation is not valid JSON") from exc
    baseline_evaluation, baseline_native_claim_sanitized = (
        _baseline_evaluation_view(raw_baseline_evaluation)
    )
    if baseline_authority["identity"]["bundle_lock_sha256"] != bundle_sha:
        raise ContractError("structural baseline authority binds another bundle")
    if baseline_evaluation["identity"]["access_stream_sha256"] != access_sha:
        raise ContractError("structural baseline evaluation binds another access stream")
    if baseline_evaluation["identity"]["geometry_sha256"] != sha256_json(geometry):
        raise ContractError("structural baseline evaluation binds another geometry")
    if baseline_evaluation["identity"]["trace_role"] != "calibration":
        raise ContractError("structural Signal Audit accepts calibration only")
    if int(baseline_evaluation["identity"]["capacity_bytes"]) != capacity_bytes:
        raise ContractError("structural capacity differs from frozen LRU")
    if baseline_evaluation["identity"]["replay_mode"] != (
        "logical_production_bounded"
    ):
        raise ContractError("structural baseline must use production-bounded replay")

    repository_commit, repository_dirty = _repository_identity()
    validated_cost = None
    if cost_profile_path is not None and cost_samples_path is not None:
        validated_cost = validate_external_logical_cost_inputs(
            cost_profile_path=cost_profile_path,
            cost_samples_path=cost_samples_path,
            access_rows=access_rows,
            access_manifest=access_manifest,
            performance_authority=baseline_authority["performance"],
            candidate_repository_commit=repository_commit,
        )

    staging = Path(
        tempfile.mkdtemp(prefix=".structural-signal-", dir=output_dir.parent)
    )
    replay_completed = False
    decision_sha = None
    run_manifest_sha = None
    policy_snapshot_sha = None
    candidate_evaluation_sha = None
    external_proxy_sha = None
    decision_count = None
    try:
        policy = CausalSurvivalAuditPolicy()
        replay_started_ns = time.perf_counter_ns()
        result = replay_access_stream(
            access_rows,
            policy=policy,
            config=ReplayConfig(
                capacity_bytes=capacity_bytes,
                mode="logical_production_bounded",
            ),
        )
        replay_finished_ns = time.perf_counter_ns()
        replay_completed = True
        decision_count = len(result.decision_rows)

        # Close replay artifacts before any external proxy or adjudication.
        decision_path = staging / "decision-trace.jsonl"
        decision_sha = write_jsonl(decision_path, list(result.decision_rows))
        run_manifest = build_policy_eval_run(
            run_id=run_id,
            trace_role="calibration",
            argv=argv,
            repository_commit=repository_commit,
            repository_dirty=repository_dirty,
            access_manifest=access_manifest,
            access_stream_sha256=access_sha,
            access_manifest_sha256=access_manifest_sha,
            decision_trace_sha256=decision_sha,
            oracle_sha256=None,
            cost_profile_sha256=None,
            policy_id=policy.policy_id,
            is_oracle=False,
            adapter_source_sha256=_source_sha256(policy),
            policy_config=policy.policy_config,
            capacity_bytes=capacity_bytes,
            replay_mode="logical_production_bounded",
            replay_started_ns=replay_started_ns,
            replay_finished_ns=replay_finished_ns,
        )
        run_manifest_path = staging / "run-manifest.json"
        run_manifest_sha = write_json(run_manifest_path, run_manifest)
        policy_snapshot = policy.snapshot()
        policy_snapshot_path = staging / "policy-state.json"
        policy_snapshot_sha = write_json(policy_snapshot_path, policy_snapshot)
        candidate_evaluation = analyze_policy_run(
            access_rows=access_rows,
            access_manifest=access_manifest,
            decision_rows=result.decision_rows,
            run_manifest=run_manifest,
            access_manifest_sha256=access_manifest_sha,
            decision_trace_sha256=decision_sha,
            run_manifest_sha256=run_manifest_sha,
        )
        evaluation_path = staging / "evaluation.json"
        candidate_evaluation_sha = write_json(
            evaluation_path,
            candidate_evaluation,
        )

        candidate_external_proxy = None
        if validated_cost is not None:
            (staging / "external-cost-profile.json").write_bytes(
                validated_cost["profile_bytes"]
            )
            (staging / "external-cost-samples.jsonl").write_bytes(
                validated_cost["samples_bytes"]
            )
            candidate_external_proxy = (
                build_candidate_external_logical_cost_proxy(
                    validated_cost=validated_cost,
                    candidate_evaluation=candidate_evaluation,
                )
            )
            external_proxy_sha = write_json(
                staging / "external-cost-proxy.json",
                candidate_external_proxy,
            )
        adjudication = build_structural_adjudication(
            access_rows=access_rows,
            baseline_evaluation=baseline_evaluation,
            candidate_evaluation=candidate_evaluation,
            candidate_decisions=result.decision_rows,
            policy_snapshot=policy_snapshot,
            baseline_authority_eligible=True,
            bundle_lock_sha256=bundle_sha,
            baseline_evaluation_sha256=baseline_evaluation_sha,
            candidate_evaluation_sha256=candidate_evaluation_sha,
            baseline_performance_authority=baseline_authority["performance"],
            baseline_native_claim_sanitized=baseline_native_claim_sanitized,
            candidate_external_cost_proxy=candidate_external_proxy,
        )
        adjudication_path = staging / "adjudication.json"
        adjudication_sha = write_json(adjudication_path, adjudication)
        compact = {
            "schema_version": "saver.structural-signal-run-summary.v1",
            "run_id": run_id,
            "repository": {
                "commit": repository_commit,
                "dirty": repository_dirty,
            },
            "bundle_lock_sha256": bundle_sha,
            "baseline_authority_eligible": True,
            "baseline_native_claim_sanitized": (
                baseline_native_claim_sanitized
            ),
            "baseline_performance_source_authority_sha256": (
                None
                if baseline_authority["performance"] is None
                else baseline_authority["performance"][
                    "source_authority_sha256"
                ]
            ),
            "decision_trace_sha256": decision_sha,
            "decision_semantic_sha256": result.summary[
                "decision_semantic_sha256"
            ],
            "run_manifest_sha256": run_manifest_sha,
            "evaluation_sha256": candidate_evaluation_sha,
            "policy_state_sha256": policy_snapshot_sha,
            "external_cost_proxy_sha256": external_proxy_sha,
            "adjudication_sha256": adjudication_sha,
            "signal_go": adjudication["decision"]["signal_go"],
            "fast_go": adjudication["decision"]["fast_go"],
            "heldout_authorized": False,
            "native_ab_authorized": False,
        }
        write_json(staging / "summary.json", compact)
        staging.rename(output_dir)
        return {
            "output_dir": str(output_dir),
            **compact,
        }
    except Exception as exc:
        if not replay_completed:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        if failed_analysis_dir.exists():
            raise ContractError(
                "structural failed-analysis directory appeared during run"
            ) from exc
        failure = {
            "schema_version": "saver.structural-failed-analysis.v1",
            "run_id": run_id,
            "repository": {
                "commit": repository_commit,
                "dirty": repository_dirty,
            },
            "replay_completed": True,
            "decision_count": decision_count,
            "postprocess_ready": all(
                value is not None
                for value in (
                    decision_sha,
                    run_manifest_sha,
                    policy_snapshot_sha,
                    candidate_evaluation_sha,
                )
            ),
            "bundle_lock_sha256": bundle_sha,
            "baseline_evaluation_sha256": baseline_evaluation_sha,
            "artifacts": {
                "decision_trace_sha256": decision_sha,
                "run_manifest_sha256": run_manifest_sha,
                "policy_state_sha256": policy_snapshot_sha,
                "evaluation_sha256": candidate_evaluation_sha,
                "external_cost_profile_sha256": (
                    None
                    if validated_cost is None
                    else validated_cost["cost_profile_sha256"]
                ),
                "external_cost_samples_sha256": (
                    None
                    if validated_cost is None
                    else validated_cost["cost_samples_sha256"]
                ),
                "external_cost_proxy_sha256": external_proxy_sha,
            },
            "exception": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
        write_json(staging / "failure.json", failure)
        staging.rename(failed_analysis_dir)
        raise


__all__ = [
    "build_candidate_external_logical_cost_proxy",
    "run_structural_signal_audit",
    "validate_external_logical_cost_inputs",
]
