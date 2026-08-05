"""One-shot, authority-bound runner for the structural Signal Audit."""

from __future__ import annotations

import copy
import inspect
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .authority import (
    baseline_carry_forward_eligibility,
    benchmark_bundle_lock_sha256,
    validate_baseline_carry_forward,
    validate_benchmark_bundle_lock,
)
from .contracts import (
    ContractError,
    load_json,
    load_jsonl,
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
from .structural_gate import build_structural_adjudication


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
    if output_dir.exists():
        raise ContractError("structural output directory must not already exist")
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

    cost_profile = None
    cost_samples = None
    cost_profile_sha = None
    cost_samples_sha = None
    if cost_profile_path is not None and cost_samples_path is not None:
        cost_profile_bytes = cost_profile_path.read_bytes()
        try:
            cost_profile = json.loads(cost_profile_bytes)
        except (TypeError, ValueError) as exc:
            raise ContractError("structural cost profile is not valid JSON") from exc
        validate_cost_profile(cost_profile)
        cost_samples = load_jsonl(cost_samples_path)
        cost_profile_sha = sha256_bytes(cost_profile_bytes)
        cost_samples_sha = sha256_bytes(cost_samples_path.read_bytes())
        performance_authority = baseline_authority["performance"]
        if cost_profile_sha != performance_authority["cost_profile_sha256"]:
            raise ContractError(
                "structural supplied cost profile differs from baseline "
                "performance authority"
            )

    staging = Path(
        tempfile.mkdtemp(prefix=".structural-signal-", dir=output_dir.parent)
    )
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
        decision_path = staging / "decision-trace.jsonl"
        decision_sha = write_jsonl(decision_path, list(result.decision_rows))
        repository_commit, repository_dirty = _repository_identity()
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
            cost_profile_sha256=cost_profile_sha,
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
        candidate_evaluation = analyze_policy_run(
            access_rows=access_rows,
            access_manifest=access_manifest,
            decision_rows=result.decision_rows,
            run_manifest=run_manifest,
            access_manifest_sha256=access_manifest_sha,
            decision_trace_sha256=decision_sha,
            run_manifest_sha256=run_manifest_sha,
            cost_profile=cost_profile,
            cost_profile_sha256=cost_profile_sha,
            cost_samples=cost_samples,
            cost_samples_sha256=cost_samples_sha,
        )
        performance_authority = baseline_authority["performance"]
        if performance_authority is not None:
            if (
                candidate_evaluation["identity"]["cost_profile_sha256"]
                != performance_authority["cost_profile_sha256"]
            ):
                raise ContractError(
                    "structural candidate cost identity differs from baseline "
                    "performance authority"
                )
            if candidate_evaluation["metrics"]["decision_timing"]["scope"] != (
                "decision_total_wall"
            ):
                raise ContractError(
                    "structural performance candidate lacks current total-wall timing"
                )
        evaluation_path = staging / "evaluation.json"
        candidate_evaluation_sha = write_json(
            evaluation_path,
            candidate_evaluation,
        )
        policy_snapshot = policy.snapshot()
        policy_snapshot_path = staging / "policy-state.json"
        policy_snapshot_sha = write_json(policy_snapshot_path, policy_snapshot)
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
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = ["run_structural_signal_audit"]
