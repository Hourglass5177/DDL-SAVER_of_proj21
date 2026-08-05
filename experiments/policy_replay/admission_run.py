"""Authority-bound one-shot runner for adaptive prefix admission analysis."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.saver.scoring.prefix_admission import AdaptivePrefixAdmission

from . import admission_contract, admission_gate, admission_replay
from .admission_contract import ADMISSION_RUN_SCHEMA_VERSION
from .admission_gate import (
    build_admission_adjudication,
    build_admission_external_cost_proxy,
)
from .admission_replay import iter_access_jsonl, replay_admission_stream
from .authority import (
    baseline_carry_forward_eligibility,
    benchmark_bundle_lock_sha256,
    validate_baseline_carry_forward,
    validate_benchmark_bundle_lock,
)
from .contracts import (
    ContractError,
    load_json,
    sha256_bytes,
    sha256_json,
    write_json,
)
from .structural_run import (
    _baseline_evaluation_view,
    _repository_identity,
    validate_external_logical_cost_inputs,
)


def _source_sha256(policy: AdaptivePrefixAdmission) -> str:
    paths = {
        "core": inspect.getsourcefile(type(policy)),
        "contract": inspect.getsourcefile(admission_contract),
        "replay": inspect.getsourcefile(admission_replay),
        "gate": inspect.getsourcefile(admission_gate),
        "runner": __file__,
    }
    if any(path is None for path in paths.values()):
        raise ContractError("cannot bind admission source identity")
    return sha256_json(
        {
            name: sha256_bytes(Path(path).read_bytes())
            for name, path in sorted(paths.items())
            if path is not None
        }
    )


def _validate_lane_identity(
    *,
    bundle: dict[str, Any],
    access_manifest: dict[str, Any],
    access_manifest_sha256: str,
    capacity_bytes: int,
) -> None:
    geometry = access_manifest["geometry"]
    trace = access_manifest["trace_identity"]
    workload = bundle["workload"]
    if (
        bundle["policy_access"]["payload_sha256"]
        != access_manifest["access_stream_sha256"]
        or bundle["policy_access"]["manifest_sha256"]
        != access_manifest_sha256
        or bundle["trace"]["payload_sha256"] != trace["trace_sha256"]
        or workload["model_id"] != geometry["model"]
        or workload["model_revision"] != geometry["revision"]
        or workload["tokenizer_sha256"] != sha256_json(geometry["tokenizer"])
        or workload["geometry_sha256"] != sha256_json(geometry)
        or workload["arrival_sha256"] != trace["arrival_identity_sha256"]
        or workload["lane"] != "policy_replay"
        or workload["capacity_bytes"] != capacity_bytes
        or workload["replay_mode"] != "logical_production_bounded"
        or workload["workload_gpu_blocks"] is not None
    ):
        raise ContractError("admission candidate differs from frozen LRU lane")


def run_admission_analysis(
    *,
    access_path: Path,
    access_manifest_path: Path,
    bundle_lock_path: Path,
    baseline_carry_forward_path: Path,
    baseline_current_identity_path: Path,
    baseline_evaluation_path: Path,
    capacity_bytes: int,
    run_id: str,
    cost_profile_path: Path,
    cost_samples_path: Path,
    output_dir: Path,
    argv: list[str],
) -> dict[str, Any]:
    """Run one streaming candidate and atomically publish compact evidence."""
    failed_analysis_dir = Path(f"{output_dir}.failed-analysis")
    if output_dir.exists() or failed_analysis_dir.exists():
        raise ContractError(
            "admission output and failed-analysis directories must be new"
        )
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("admission capacity must be positive")
    if not run_id:
        raise ContractError("admission run ID must be non-empty")
    if not argv or any(not isinstance(item, str) or not item for item in argv):
        raise ContractError("admission argv must be fully observed")

    repository_commit, repository_dirty = _repository_identity()
    if repository_dirty:
        raise ContractError("admission runner requires a clean repository")

    access_manifest_bytes = access_manifest_path.read_bytes()
    access_manifest_sha = sha256_bytes(access_manifest_bytes)
    access_manifest = load_json(access_manifest_path)
    bundle = load_json(bundle_lock_path)
    validate_benchmark_bundle_lock(bundle)
    bundle_sha = benchmark_bundle_lock_sha256(bundle)
    _validate_lane_identity(
        bundle=bundle,
        access_manifest=access_manifest,
        access_manifest_sha256=access_manifest_sha,
        capacity_bytes=capacity_bytes,
    )

    authority = load_json(baseline_carry_forward_path)
    validate_baseline_carry_forward(authority)
    current_identity = load_json(baseline_current_identity_path)
    authority_decision = baseline_carry_forward_eligibility(
        authority,
        current_identity=current_identity,
        expected_scope="performance",
    )
    if not authority_decision["eligible"]:
        raise ContractError(
            "admission LRU carry-forward is ineligible: "
            + ", ".join(authority_decision["mismatches"])
        )
    if authority["identity"]["bundle_lock_sha256"] != bundle_sha:
        raise ContractError("admission LRU authority binds another bundle")

    baseline_bytes = baseline_evaluation_path.read_bytes()
    baseline_sha = sha256_bytes(baseline_bytes)
    if authority["result_sha256"] != baseline_sha:
        raise ContractError("admission LRU authority does not bind evaluation")
    try:
        raw_baseline = json.loads(baseline_bytes)
    except (TypeError, ValueError) as exc:
        raise ContractError("admission LRU evaluation is not valid JSON") from exc
    baseline, baseline_native_claim_sanitized = _baseline_evaluation_view(
        raw_baseline
    )
    baseline_identity = baseline["identity"]
    if (
        baseline_identity["policy_id"] != "lru-reference.v1"
        or baseline_identity["access_stream_sha256"]
        != access_manifest["access_stream_sha256"]
        or baseline_identity["geometry_sha256"]
        != sha256_json(access_manifest["geometry"])
        or baseline_identity["trace_role"] != "calibration"
        or baseline_identity["replay_mode"] != "logical_production_bounded"
        or baseline_identity["capacity_bytes"] != capacity_bytes
    ):
        raise ContractError("admission frozen LRU evaluation identity differs")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".admission-run-", dir=output_dir.parent)
    )
    replay_completed = False
    artifact_shas: dict[str, str] = {}
    candidate: dict[str, Any] | None = None
    try:
        policy = AdaptivePrefixAdmission()
        source_sha = _source_sha256(policy)
        replay_started_ns = time.perf_counter_ns()
        candidate = replay_admission_stream(
            iter_access_jsonl(access_path),
            access_manifest=access_manifest,
            access_manifest_sha256=access_manifest_sha,
            capacity_bytes=capacity_bytes,
            policy=policy,
            policy_source_sha256=source_sha,
            repository_clean=True,
        )
        replay_finished_ns = time.perf_counter_ns()
        replay_completed = True
        artifact_shas["evaluation_sha256"] = write_json(
            staging / "evaluation.json", candidate
        )
        artifact_shas["policy_state_sha256"] = write_json(
            staging / "policy-state.json", candidate["policy_state"]
        )

        # The shared validator consumes only request_id/token_count from access
        # rows.  This reducer projection preserves its exact max-context input
        # without a second access-stream pass or materialization.
        context_tokens = candidate["metrics"]["admission"]["max_request_tokens"]
        validated_cost = validate_external_logical_cost_inputs(
            cost_profile_path=cost_profile_path,
            cost_samples_path=cost_samples_path,
            access_rows=[
                {
                    "request_id": "admission-max-context-reducer",
                    "token_count": context_tokens,
                }
            ],
            access_manifest=access_manifest,
            performance_authority=authority["performance"],
            candidate_repository_commit=repository_commit,
        )
        profile = validated_cost["profile"]
        proxy = build_admission_external_cost_proxy(
            candidate_evaluation=candidate,
            cost_profile_sha256=validated_cost["cost_profile_sha256"],
            cost_samples_sha256=validated_cost["cost_samples_sha256"],
            cost_profile_commit=validated_cost["cost_profile_commit"],
            candidate_repository_commit=repository_commit,
            block_tokens=int(access_manifest["geometry"]["block_tokens"]),
            recompute_p50_us_per_block=float(
                profile["actions"]["recompute"]["p50_us"]
            ),
            cpu_load_p50_us_per_block=float(
                profile["actions"]["cpu_load"]["p50_us"]
            ),
        )
        artifact_shas["external_cost_proxy_sha256"] = write_json(
            staging / "external-cost-proxy.json", proxy
        )
        adjudication = build_admission_adjudication(
            baseline_evaluation=baseline,
            candidate_evaluation=candidate,
            baseline_authority_eligible=True,
            bundle_lock_sha256=bundle_sha,
            baseline_evaluation_sha256=baseline_sha,
            candidate_evaluation_sha256=artifact_shas["evaluation_sha256"],
            baseline_performance_authority=authority["performance"],
            candidate_external_cost_proxy=proxy,
            baseline_native_claim_sanitized=baseline_native_claim_sanitized,
        )
        artifact_shas["adjudication_sha256"] = write_json(
            staging / "adjudication.json", adjudication
        )
        run_manifest = {
            "schema_version": ADMISSION_RUN_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "argv": list(argv),
            "repository": {
                "commit": repository_commit,
                "dirty": False,
            },
            "environment": {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "cpu_affinity": (
                    sorted(os.sched_getaffinity(0))
                    if hasattr(os, "sched_getaffinity")
                    else None
                ),
            },
            "inputs": {
                "access_stream_sha256": access_manifest[
                    "access_stream_sha256"
                ],
                "access_manifest_sha256": access_manifest_sha,
                "bundle_lock_sha256": bundle_sha,
                "baseline_carry_forward_sha256": sha256_bytes(
                    baseline_carry_forward_path.read_bytes()
                ),
                "baseline_current_identity_sha256": sha256_bytes(
                    baseline_current_identity_path.read_bytes()
                ),
                "baseline_evaluation_sha256": baseline_sha,
                "cost_profile_sha256": validated_cost[
                    "cost_profile_sha256"
                ],
                "cost_samples_sha256": validated_cost[
                    "cost_samples_sha256"
                ],
            },
            "baseline_lane": {
                "argv": list(bundle["workload"]["argv"]),
                "argv_sha256": bundle["workload"]["argv_sha256"],
                "runner_and_metric_contract_unchanged": True,
                "candidate_runner_isolated": True,
            },
            "candidate": {
                "policy_id": policy.policy_id,
                "scoring_contract": policy.scoring_contract,
                "source_sha256": source_sha,
                "capacity_bytes": capacity_bytes,
                "admission_replay_mode": candidate["identity"][
                    "admission_replay_mode"
                ],
            },
            "timing": {
                "clock": "perf_counter_ns",
                "replay_started_ns": replay_started_ns,
                "replay_finished_ns": replay_finished_ns,
                "replay_elapsed_ns": replay_finished_ns - replay_started_ns,
            },
            "artifacts": dict(artifact_shas),
            "claim_boundary": {
                "analysis_only": True,
                "logical_proxy_only": True,
                "heldout_authorized": False,
                "native_ab_authorized": False,
            },
        }
        artifact_shas["run_manifest_sha256"] = write_json(
            staging / "run-manifest.json", run_manifest
        )
        summary = {
            "schema_version": "saver.analysis-prefix-admission-summary.v1",
            "run_id": run_id,
            "repository": run_manifest["repository"],
            "bundle_lock_sha256": bundle_sha,
            "baseline_authority_eligible": True,
            "baseline_native_claim_sanitized": (
                baseline_native_claim_sanitized
            ),
            "decision_semantic_sha256": candidate["identity"][
                "decision_semantic_sha256"
            ],
            "artifact_sha256": dict(artifact_shas),
            "fast_go": adjudication["decision"]["fast_go"],
            "heldout_authorized": False,
            "native_ab_authorized": False,
        }
        artifact_shas["summary_sha256"] = write_json(
            staging / "summary.json", summary
        )
        staging.rename(output_dir)
        return {"output_dir": str(output_dir), **summary}
    except Exception as exc:
        if not replay_completed:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        failure = {
            "schema_version": "saver.analysis-prefix-admission-failure.v1",
            "run_id": run_id,
            "repository": {
                "commit": repository_commit,
                "dirty": False,
            },
            "replay_completed": True,
            "candidate_evaluation_available": candidate is not None,
            "artifact_sha256": dict(artifact_shas),
            "exception": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
        write_json(staging / "failure.json", failure)
        staging.rename(failed_analysis_dir)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access", required=True, type=Path)
    parser.add_argument("--access-manifest", required=True, type=Path)
    parser.add_argument("--bundle-lock", required=True, type=Path)
    parser.add_argument("--baseline-carry-forward", required=True, type=Path)
    parser.add_argument("--baseline-current-identity", required=True, type=Path)
    parser.add_argument("--baseline-evaluation", required=True, type=Path)
    parser.add_argument("--capacity-bytes", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cost-profile", required=True, type=Path)
    parser.add_argument("--cost-samples", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        result = run_admission_analysis(
            access_path=args.access,
            access_manifest_path=args.access_manifest,
            bundle_lock_path=args.bundle_lock,
            baseline_carry_forward_path=args.baseline_carry_forward,
            baseline_current_identity_path=args.baseline_current_identity,
            baseline_evaluation_path=args.baseline_evaluation,
            capacity_bytes=args.capacity_bytes,
            run_id=args.run_id,
            cost_profile_path=args.cost_profile,
            cost_samples_path=args.cost_samples,
            output_dir=args.output_dir,
            argv=recorded_argv,
        )
    except (ContractError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "run_admission_analysis"]
