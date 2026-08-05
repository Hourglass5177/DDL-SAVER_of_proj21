"""CLI for deterministic, policy-isolated offline replay artifacts."""

from __future__ import annotations

import argparse
import inspect
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .artifacts import (
    build_cost_profile,
    normalize_native_gpu_events,
    reconcile_physical_sources,
)
from .contracts import (
    ContractError,
    load_json,
    load_jsonl,
    sha256_bytes,
    validate_access_stream,
    validate_cost_profile,
    validate_decision_trace,
    validate_native_reference_snapshot,
    validate_oracle_sidecar,
    validate_physical_reconciliation,
    validate_policy_comparison,
    validate_policy_alpha_selection,
    validate_policy_eval_run,
    validate_policy_evaluation,
    validate_policy_window_analysis,
    validate_policy_window_comparison,
    write_json,
    write_jsonl,
)
from .evaluation import (
    analyze_policy_run,
    build_policy_eval_run,
    compare_policy_evaluations,
    select_prefix_density_alpha,
)
from .materialize import (
    _load_verified_v3_trace,
    load_access_artifact,
    load_oracle_artifact,
    materialize_v3_trace,
)
from .native_snapshot import (
    build_native_reference_snapshot,
    reproduce_native_reference_snapshot,
)
from .replay import BeladyPolicy, LRUPolicy, ReplayConfig, ReplayError, replay_access_stream
from .window_analysis import write_policy_window_reports


def _path(value: str) -> Path:
    return Path(value)


def _add_access_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--access", required=True, type=_path)
    parser.add_argument("--access-manifest", required=True, type=_path)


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
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(f"unable to observe repository identity: {exc}") from exc
    if not commit:
        raise ContractError("repository HEAD identity is empty")
    return commit, bool(status.strip())


def _policy_source_sha256(policy: Any) -> str:
    source_path = inspect.getsourcefile(type(policy))
    if source_path is None:
        raise ContractError("unable to identify policy adapter source")
    return sha256_bytes(Path(source_path).read_bytes())


def _materialize(args: argparse.Namespace) -> dict[str, Any]:
    geometry = load_json(args.geometry_json)
    result = materialize_v3_trace(
        trace_path=args.trace,
        trace_manifest_path=args.trace_manifest,
        model_path=args.model_path,
        output_dir=args.output_dir,
        geometry_identity=geometry,
    )
    return {
        "access": str(result.access_path),
        "access_manifest": str(result.access_manifest_path),
        "oracle": str(result.oracle_path),
        "oracle_manifest": str(result.oracle_manifest_path),
        "access_stream_sha256": result.access_stream_sha256,
        "oracle_sha256": result.oracle_sha256,
    }


def _replay(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    cost_profile = None
    cost_profile_sha = None
    if args.cost_profile is not None:
        cost_profile = load_json(args.cost_profile)
        validate_cost_profile(cost_profile)
        cost_profile_sha = sha256_bytes(args.cost_profile.read_bytes())
    oracle_sha = None
    if args.diagnostic_event_seq is not None and args.trace_role != "diagnostic":
        raise ReplayError(
            "--diagnostic-event-seq requires --trace-role diagnostic"
        )
    if args.policy == "lru":
        policy = LRUPolicy()
        allow_oracle = False
    elif args.policy == "belady":
        if args.oracle is None or args.oracle_manifest is None:
            raise ContractError("Belady replay requires --oracle and --oracle-manifest")
        oracle_rows, _ = load_oracle_artifact(
            args.oracle, args.oracle_manifest, access_rows=access_rows
        )
        policy = BeladyPolicy.from_oracle_rows(oracle_rows)
        allow_oracle = True
        oracle_sha = sha256_bytes(args.oracle.read_bytes())
    elif args.policy in {
        "sieve",
        "arc",
        "arc-lru-window",
        "arc-lru-window.v2",
        "arc-byte-aware.v1",
        "value-density",
        "value-density-v2",
        "prefix-density-v3",
        "ghost-pace",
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
        "ghost-pace.v12",
        "pace",
    }:
        from .policies import create_policy

        policy = create_policy(
            args.policy,
            cost_profile=(
                None
                if args.policy
                in {
                    "sieve",
                    "arc",
                    "arc-lru-window",
                    "arc-lru-window.v2",
                    "arc-byte-aware.v1",
                    "ghost-pace",
                    "ghost-pace.v3",
                    "ghost-pace.v4",
                    "ghost-pace.v5",
                    "ghost-pace.v6",
                    "ghost-pace.v7",
                    "ghost-pace.v8",
                    "ghost-pace.v9",
                    "ghost-pace.v10",
                    "ghost-pace.v11",
                    "ghost-pace.v12",
                    "pace",
                }
                else cost_profile
            ),
            expected_model=str(access_manifest["geometry"]["model"]),
            alpha=args.alpha,
            diagnostic=args.trace_role == "diagnostic",
            diagnostic_event_seq=args.diagnostic_event_seq,
        )
        allow_oracle = False
    else:
        raise ReplayError(
            "current SAVER has no safe logical-stream adapter: native resident/candidate, "
            "protected/ref, backing and GPU-completion snapshots are required"
        )
    replay_started_ns = time.perf_counter_ns()
    result = replay_access_stream(
        access_rows,
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=args.capacity_bytes,
            mode=args.mode,
            allow_oracle_policy=allow_oracle,
            diagnostic=args.trace_role == "diagnostic",
            diagnostic_event_seq=args.diagnostic_event_seq,
        ),
    )
    replay_finished_ns = time.perf_counter_ns()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = args.output_dir / "decision-trace.jsonl"
    summary_path = args.output_dir / "replay-summary.json"
    run_manifest_path = args.output_dir / "run-manifest.json"
    decision_sha = write_jsonl(decision_path, list(result.decision_rows))
    repository_commit, repository_dirty = _repository_identity()
    policy_config = dict(getattr(policy, "policy_config", {}))
    if args.expected_semantic_sha256 is not None:
        policy_config["expected_semantic_sha256"] = args.expected_semantic_sha256
    run_manifest = build_policy_eval_run(
        run_id=args.run_id,
        trace_role=args.trace_role,
        argv=getattr(args, "recorded_argv", ()),
        repository_commit=repository_commit,
        repository_dirty=repository_dirty,
        access_manifest=access_manifest,
        access_stream_sha256=sha256_bytes(args.access.read_bytes()),
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        decision_trace_sha256=decision_sha,
        oracle_sha256=oracle_sha,
        cost_profile_sha256=cost_profile_sha,
        policy_id=str(policy.policy_id),
        is_oracle=bool(policy.is_oracle_policy),
        adapter_source_sha256=_policy_source_sha256(policy),
        policy_config=policy_config,
        capacity_bytes=args.capacity_bytes,
        replay_mode=args.mode,
        replay_started_ns=replay_started_ns,
        replay_finished_ns=replay_finished_ns,
    )
    run_manifest_sha = write_json(run_manifest_path, run_manifest)
    summary = dict(result.summary)
    summary["access_stream_sha256"] = sha256_bytes(args.access.read_bytes())
    summary["decision_trace_sha256"] = decision_sha
    summary["run_manifest_sha256"] = run_manifest_sha
    write_json(summary_path, summary)
    return {
        "decision_trace": str(decision_path),
        "run_manifest": str(run_manifest_path),
        "summary": str(summary_path),
        **summary,
    }


def _analyze(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    cost_profile = (
        load_json(args.cost_profile)
        if args.cost_profile is not None
        else None
    )
    report = analyze_policy_run(
        access_rows=access_rows,
        access_manifest=access_manifest,
        decision_rows=load_jsonl(args.decision_trace),
        run_manifest=load_json(args.run_manifest),
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        decision_trace_sha256=sha256_bytes(args.decision_trace.read_bytes()),
        run_manifest_sha256=sha256_bytes(args.run_manifest.read_bytes()),
        cost_profile=cost_profile,
        cost_profile_sha256=(
            sha256_bytes(args.cost_profile.read_bytes())
            if args.cost_profile is not None
            else None
        ),
        cost_samples=(
            load_jsonl(args.cost_samples)
            if args.cost_samples is not None
            else None
        ),
        cost_samples_sha256=(
            sha256_bytes(args.cost_samples.read_bytes())
            if args.cost_samples is not None
            else None
        ),
    )
    sha = write_json(args.output, report)
    return {
        "evaluation": str(args.output),
        "sha256": sha,
        "policy_id": report["identity"]["policy_id"],
        **report["metrics"]["overall"],
        **report["qualification"],
    }


def _structural_signal(args: argparse.Namespace) -> dict[str, Any]:
    from .structural_run import run_structural_signal_audit

    return run_structural_signal_audit(
        access_path=args.access,
        access_manifest_path=args.access_manifest,
        bundle_lock_path=args.bundle_lock,
        baseline_carry_forward_path=args.baseline_carry_forward,
        baseline_current_identity_path=args.baseline_current_identity,
        baseline_evaluation_path=args.baseline_evaluation,
        capacity_bytes=args.capacity_bytes,
        output_dir=args.output_dir,
        run_id=args.run_id,
        argv=list(args.recorded_argv),
        cost_profile_path=args.cost_profile,
        cost_samples_path=args.cost_samples,
    )


def _headroom_audit(args: argparse.Namespace) -> dict[str, Any]:
    from .headroom_audit import write_headroom_audit

    return write_headroom_audit(
        access_path=args.access,
        access_manifest_path=args.access_manifest,
        capacity_bytes=args.capacity_bytes,
        output_path=args.output,
    )


def _headroom_audit_lmcache(args: argparse.Namespace) -> dict[str, Any]:
    from .headroom_audit import write_lmcache_headroom_audit

    return write_lmcache_headroom_audit(
        trace_path=args.trace,
        capacity_blocks=args.capacity_blocks,
        output_path=args.output,
    )


def _workload_quality(args: argparse.Namespace) -> dict[str, Any]:
    from .workload_quality import write_workload_quality

    return write_workload_quality(
        trace_path=args.trace,
        manifest_path=args.manifest,
        output_path=args.output,
    )


def _chain_survival_signal_lmcache(args: argparse.Namespace) -> dict[str, Any]:
    from .chain_survival import write_chain_survival_signal_lmcache

    return write_chain_survival_signal_lmcache(
        trace_path=args.trace,
        capacity_blocks=args.capacity_blocks,
        baseline_headroom_path=args.baseline_headroom,
        output_path=args.output,
        recorded_argv=args.recorded_argv,
        policy_id=args.policy_id,
    )


def _chain_survival_net_fast(args: argparse.Namespace) -> dict[str, Any]:
    from .chain_survival_net import write_chain_survival_net_fast

    return write_chain_survival_net_fast(
        signal_path=args.signal,
        cost_profile_path=args.cost_profile,
        output_path=args.output,
        recorded_argv=args.recorded_argv,
    )


def _compare(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    baseline_run_manifest = load_json(args.baseline_run_manifest)
    candidate_run_manifest = load_json(args.candidate_run_manifest)
    bounded_belady_run_manifest = load_json(args.bounded_belady_run_manifest)
    heldout_requests = None
    heldout_manifest = None
    heldout_trace_manifest_sha256 = None
    alpha_selection = None
    alpha_selection_sha256 = None
    calibration_winner_run_manifest = None
    calibration_winner_run_manifest_sha256 = None
    if candidate_run_manifest["trace_role"] == "heldout":
        heldout_arguments = {
            "--trace": args.trace,
            "--trace-manifest": args.trace_manifest,
            "--model-path": args.model_path,
            "--alpha-selection": args.alpha_selection,
            "--calibration-winner-run-manifest": (
                args.calibration_winner_run_manifest
            ),
        }
        missing = [name for name, value in heldout_arguments.items() if value is None]
        if missing:
            raise ContractError(
                "heldout comparison requires " + ", ".join(missing)
            )
        heldout_requests, heldout_manifest = _load_verified_v3_trace(
            args.trace,
            args.trace_manifest,
        )
        heldout_trace_manifest_sha256 = sha256_bytes(
            args.trace_manifest.read_bytes()
        )
        alpha_selection = load_json(args.alpha_selection)
        alpha_selection_sha256 = sha256_bytes(
            args.alpha_selection.read_bytes()
        )
        calibration_winner_run_manifest = load_json(
            args.calibration_winner_run_manifest
        )
        calibration_winner_run_manifest_sha256 = sha256_bytes(
            args.calibration_winner_run_manifest.read_bytes()
        )
    report = compare_policy_evaluations(
        access_rows=access_rows,
        access_manifest=access_manifest,
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        cost_profile=load_json(args.cost_profile),
        cost_profile_sha256=sha256_bytes(args.cost_profile.read_bytes()),
        cost_samples=load_jsonl(args.cost_samples),
        cost_samples_sha256=sha256_bytes(args.cost_samples.read_bytes()),
        baseline_decision_rows=load_jsonl(args.baseline_decision_trace),
        baseline_decision_trace_sha256=sha256_bytes(
            args.baseline_decision_trace.read_bytes()
        ),
        baseline_run_manifest=baseline_run_manifest,
        baseline_run_manifest_sha256=sha256_bytes(
            args.baseline_run_manifest.read_bytes()
        ),
        candidate_decision_rows=load_jsonl(args.candidate_decision_trace),
        candidate_decision_trace_sha256=sha256_bytes(
            args.candidate_decision_trace.read_bytes()
        ),
        candidate_run_manifest=candidate_run_manifest,
        candidate_run_manifest_sha256=sha256_bytes(
            args.candidate_run_manifest.read_bytes()
        ),
        bounded_belady_decision_rows=load_jsonl(
            args.bounded_belady_decision_trace
        ),
        bounded_belady_decision_trace_sha256=sha256_bytes(
            args.bounded_belady_decision_trace.read_bytes()
        ),
        bounded_belady_run_manifest=bounded_belady_run_manifest,
        bounded_belady_run_manifest_sha256=sha256_bytes(
            args.bounded_belady_run_manifest.read_bytes()
        ),
        heldout_trace_requests=heldout_requests,
        heldout_trace_manifest=heldout_manifest,
        heldout_trace_manifest_sha256=heldout_trace_manifest_sha256,
        heldout_model_path=args.model_path,
        alpha_selection=alpha_selection,
        alpha_selection_sha256=alpha_selection_sha256,
        calibration_winner_run_manifest=calibration_winner_run_manifest,
        calibration_winner_run_manifest_sha256=(
            calibration_winner_run_manifest_sha256
        ),
        require_source_reproduction=True,
    )
    sha = write_json(args.output, report)
    return {
        "comparison": str(args.output),
        "sha256": sha,
        **report["deltas"],
        **report["gates"],
    }


def _materialize_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    physical = None
    if args.physical_reconciliation is not None:
        physical = load_json(args.physical_reconciliation)
        validate_physical_reconciliation(physical)
    snapshot = build_native_reference_snapshot(
        access_rows=access_rows,
        access_manifest=access_manifest,
        native_events=load_jsonl(args.raw_events),
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        physical_reconciliation=physical,
    )
    sha = write_json(args.output, snapshot)
    return {
        "native_reference_snapshot": str(args.output),
        "sha256": sha,
        "decision_count": len(snapshot["decisions"]),
    }


def _select_alpha(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    decision_paths = {
        1: args.alpha_1_decision_trace,
        2: args.alpha_2_decision_trace,
        3: args.alpha_3_decision_trace,
    }
    run_manifest_paths = {
        1: args.alpha_1_run_manifest,
        2: args.alpha_2_run_manifest,
        3: args.alpha_3_run_manifest,
    }
    calibration_requests, calibration_manifest = _load_verified_v3_trace(
        args.trace,
        args.trace_manifest,
    )
    report = select_prefix_density_alpha(
        access_rows=access_rows,
        access_manifest=access_manifest,
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        cost_profile=load_json(args.cost_profile),
        cost_profile_sha256=sha256_bytes(args.cost_profile.read_bytes()),
        cost_samples=load_jsonl(args.cost_samples),
        cost_samples_sha256=sha256_bytes(args.cost_samples.read_bytes()),
        decision_rows_by_alpha={
            alpha: load_jsonl(path) for alpha, path in decision_paths.items()
        },
        decision_trace_sha256_by_alpha={
            alpha: sha256_bytes(path.read_bytes())
            for alpha, path in decision_paths.items()
        },
        run_manifests_by_alpha={
            alpha: load_json(path) for alpha, path in run_manifest_paths.items()
        },
        run_manifest_sha256_by_alpha={
            alpha: sha256_bytes(path.read_bytes())
            for alpha, path in run_manifest_paths.items()
        },
        calibration_trace_requests=calibration_requests,
        calibration_trace_manifest=calibration_manifest,
        calibration_trace_manifest_sha256=sha256_bytes(
            args.trace_manifest.read_bytes()
        ),
        calibration_model_path=args.model_path,
    )
    sha = write_json(args.output, report)
    return {
        "alpha_selection": str(args.output),
        "sha256": sha,
        "selected_alpha": report["selected_alpha"],
    }


def _reference_replay(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, access_manifest = load_access_artifact(
        args.access,
        args.access_manifest,
    )
    report = reproduce_native_reference_snapshot(
        load_json(args.snapshot),
        access_rows=access_rows,
        access_manifest=access_manifest,
        native_events=load_jsonl(args.raw_events),
        access_manifest_sha256=sha256_bytes(args.access_manifest.read_bytes()),
        physical_reconciliation=(
            load_json(args.physical_reconciliation)
            if args.physical_reconciliation is not None
            else None
        ),
    )
    sha = write_json(args.output, report)
    if not report["valid"]:
        raise ContractError(
            f"native reference replay mismatch; diagnostic report written to {args.output}"
        )
    return {
        "native_reference_replay": str(args.output),
        "sha256": sha,
        **{
            field: report[field]
            for field in (
                "decision_count",
                "matched_decision_count",
                "match_rate",
                "valid",
                "authority_qualified",
            )
        },
    }


def _cost_profile(args: argparse.Namespace) -> dict[str, Any]:
    profile = build_cost_profile(
        identity=load_json(args.identity_json), samples=load_jsonl(args.samples)
    )
    sha = write_json(args.output, profile)
    return {"cost_profile": str(args.output), "sha256": sha}


def _compare_windows(args: argparse.Namespace) -> dict[str, Any]:
    return write_policy_window_reports(
        output_dir=args.output_dir,
        access_stream=args.access,
        access_manifest=args.access_manifest,
        bounded_decision_trace=args.bounded_decision_trace,
        bounded_run_manifest=args.bounded_run_manifest,
        bounded_evaluation=args.bounded_evaluation,
        full_decision_trace=args.full_decision_trace,
        full_run_manifest=args.full_run_manifest,
        full_evaluation=args.full_evaluation,
    )


def _reconcile(args: argparse.Namespace) -> dict[str, Any]:
    access_rows, _ = load_access_artifact(args.access, args.access_manifest)
    normalized_events = normalize_native_gpu_events(
        access_rows=access_rows,
        native_events=load_jsonl(args.raw_events),
    )
    report = reconcile_physical_sources(
        access_rows=access_rows,
        normalized_gpu_events=normalized_events,
    )
    sha = write_json(args.output, report)
    if not report["summary"]["valid"]:
        raise ContractError(
            f"physical reconciliation failed closed; diagnostic report written to {args.output}"
        )
    return {"physical_reconciliation": str(args.output), "sha256": sha, **report["summary"]}


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    if args.kind == "access":
        rows = load_jsonl(args.input)
        manifest = load_json(args.manifest)
        validate_access_stream(rows, manifest)
    elif args.kind == "oracle":
        if args.access is None or args.access_manifest is None:
            raise ContractError("oracle validation requires --access and --access-manifest")
        access_rows, _ = load_access_artifact(args.access, args.access_manifest)
        validate_oracle_sidecar(load_jsonl(args.input), load_json(args.manifest), access_rows=access_rows)
    elif args.kind == "decision":
        validate_decision_trace(load_jsonl(args.input))
    elif args.kind == "cost":
        validate_cost_profile(load_json(args.input))
    elif args.kind == "run":
        validate_policy_eval_run(load_json(args.input))
    elif args.kind == "evaluation":
        validate_policy_evaluation(load_json(args.input))
    elif args.kind == "comparison":
        validate_policy_comparison(load_json(args.input))
    elif args.kind == "window-analysis":
        validate_policy_window_analysis(load_json(args.input))
    elif args.kind == "window-comparison":
        validate_policy_window_comparison(load_json(args.input))
    elif args.kind == "alpha-selection":
        validate_policy_alpha_selection(load_json(args.input))
    elif args.kind == "snapshot":
        validate_native_reference_snapshot(load_json(args.input))
    else:
        validate_physical_reconciliation(load_json(args.input))
    return {"validated": args.kind, "input": str(args.input)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    materialize = subparsers.add_parser("materialize", help="verify v3 and emit access/oracle artifacts")
    materialize.add_argument("--trace", required=True, type=_path)
    materialize.add_argument("--trace-manifest", required=True, type=_path)
    materialize.add_argument("--model-path", required=True, type=_path)
    materialize.add_argument(
        "--geometry-json",
        required=True,
        type=_path,
        help=(
            "frozen data-layer geometry identity with model/revision/tokenizer, "
            "logical chain algorithm, native hash/namespace, groups, bytes and source"
        ),
    )
    materialize.add_argument("--output-dir", required=True, type=_path)
    materialize.set_defaults(handler=_materialize)

    replay = subparsers.add_parser("replay", help="run logical CPU replacement replay")
    _add_access_arguments(replay)
    replay.add_argument("--capacity-bytes", required=True, type=int)
    replay.add_argument(
        "--mode",
        choices=("logical_full_resident", "logical_production_bounded"),
        default="logical_production_bounded",
    )
    replay.add_argument(
        "--policy",
        choices=(
            "lru",
            "belady",
            "current-saver",
            "sieve",
            "arc",
            "arc-lru-window",
            "arc-lru-window.v2",
            "arc-byte-aware.v1",
            "value-density",
            "value-density-v2",
            "prefix-density-v3",
            "ghost-pace",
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
            "ghost-pace.v12",
            "pace",
        ),
        required=True,
    )
    replay.add_argument("--oracle", type=_path)
    replay.add_argument("--oracle-manifest", type=_path)
    replay.add_argument("--cost-profile", type=_path)
    replay.add_argument("--alpha", type=int, choices=(1, 2, 3), default=2)
    replay.add_argument("--run-id", required=True)
    replay.add_argument(
        "--trace-role",
        required=True,
        choices=("calibration", "heldout", "diagnostic"),
    )
    replay.add_argument(
        "--expected-semantic-sha256",
        help="semantic SHA from the pre-registered deterministic repeat",
    )
    replay.add_argument(
        "--diagnostic-event-seq",
        type=int,
        help=(
            "emit the complete Ghost-PACE candidate table only for this "
            "event; requires --trace-role diagnostic"
        ),
    )
    replay.add_argument("--output-dir", required=True, type=_path)
    replay.set_defaults(handler=_replay)

    structural = subparsers.add_parser(
        "structural-signal",
        help="run one authority-bound calibration Signal Audit",
    )
    _add_access_arguments(structural)
    structural.add_argument("--bundle-lock", required=True, type=_path)
    structural.add_argument(
        "--baseline-carry-forward",
        required=True,
        type=_path,
    )
    structural.add_argument(
        "--baseline-current-identity",
        required=True,
        type=_path,
    )
    structural.add_argument(
        "--baseline-evaluation",
        required=True,
        type=_path,
    )
    structural.add_argument("--capacity-bytes", required=True, type=int)
    structural.add_argument("--run-id", required=True)
    structural.add_argument("--cost-profile", type=_path)
    structural.add_argument("--cost-samples", type=_path)
    structural.add_argument("--output-dir", required=True, type=_path)
    structural.set_defaults(handler=_structural_signal)

    headroom = subparsers.add_parser(
        "headroom-audit",
        help="summarize analysis-only LRU and bounded/full Belady headroom",
    )
    _add_access_arguments(headroom)
    headroom.add_argument("--capacity-bytes", required=True, type=int)
    headroom.add_argument("--output", required=True, type=_path)
    headroom.set_defaults(handler=_headroom_audit)

    headroom_lmcache = subparsers.add_parser(
        "headroom-audit-lmcache",
        help="summarize analysis-only headroom from LMCache lookup-hash JSONL",
    )
    headroom_lmcache.add_argument("--trace", required=True, type=_path)
    headroom_lmcache.add_argument("--capacity-blocks", required=True, type=int)
    headroom_lmcache.add_argument("--output", required=True, type=_path)
    headroom_lmcache.set_defaults(handler=_headroom_audit_lmcache)

    workload_quality = subparsers.add_parser(
        "workload-quality",
        help="qualify one policy-workload trace before policy execution",
    )
    workload_quality.add_argument("--trace", required=True, type=_path)
    workload_quality.add_argument("--manifest", required=True, type=_path)
    workload_quality.add_argument("--output", required=True, type=_path)
    workload_quality.set_defaults(handler=_workload_quality)

    chain_survival = subparsers.add_parser(
        "chain-survival-signal-lmcache",
        help="run the summary-only ghost-chain-survival LMCache Signal",
    )
    chain_survival.add_argument("--trace", required=True, type=_path)
    chain_survival.add_argument("--capacity-blocks", required=True, type=int)
    chain_survival.add_argument(
        "--baseline-headroom", required=True, type=_path
    )
    chain_survival.add_argument("--output", required=True, type=_path)
    chain_survival.add_argument(
        "--policy-id",
        default="ghost-chain-survival.v1",
        choices=(
            "ghost-chain-survival.v1",
            "ghost-chain-survival-evidence-gated-takeover.v1",
        ),
    )
    chain_survival.set_defaults(handler=_chain_survival_signal_lmcache)

    chain_survival_net = subparsers.add_parser(
        "chain-survival-net-fast",
        help="apply the frozen external logical cost proxy to one Signal",
    )
    chain_survival_net.add_argument("--signal", required=True, type=_path)
    chain_survival_net.add_argument(
        "--cost-profile", required=True, type=_path
    )
    chain_survival_net.add_argument("--output", required=True, type=_path)
    chain_survival_net.set_defaults(handler=_chain_survival_net_fast)

    analyze = subparsers.add_parser(
        "analyze",
        help="measure ordinary hits, continuous usable prefix, and net saved cost",
    )
    _add_access_arguments(analyze)
    analyze.add_argument("--decision-trace", required=True, type=_path)
    analyze.add_argument("--run-manifest", required=True, type=_path)
    analyze.add_argument("--cost-profile", type=_path)
    analyze.add_argument("--cost-samples", type=_path)
    analyze.add_argument("--output", required=True, type=_path)
    analyze.set_defaults(handler=_analyze)

    compare = subparsers.add_parser(
        "compare",
        help="rebuild and gate one candidate against LRU and bounded Belady",
    )
    _add_access_arguments(compare)
    compare.add_argument(
        "--trace",
        type=_path,
        help="required only when candidate trace-role is heldout",
    )
    compare.add_argument(
        "--trace-manifest",
        type=_path,
        help="required only when candidate trace-role is heldout",
    )
    compare.add_argument(
        "--model-path",
        type=_path,
        help="required only when candidate trace-role is heldout",
    )
    compare.add_argument(
        "--alpha-selection",
        type=_path,
        help="required only when candidate trace-role is heldout",
    )
    compare.add_argument(
        "--calibration-winner-run-manifest",
        type=_path,
        help="required only when candidate trace-role is heldout",
    )
    compare.add_argument("--cost-profile", required=True, type=_path)
    compare.add_argument("--cost-samples", required=True, type=_path)
    compare.add_argument("--baseline-decision-trace", required=True, type=_path)
    compare.add_argument("--baseline-run-manifest", required=True, type=_path)
    compare.add_argument("--candidate-decision-trace", required=True, type=_path)
    compare.add_argument("--candidate-run-manifest", required=True, type=_path)
    compare.add_argument("--bounded-belady-decision-trace", required=True, type=_path)
    compare.add_argument("--bounded-belady-run-manifest", required=True, type=_path)
    compare.add_argument("--output", required=True, type=_path)
    compare.set_defaults(handler=_compare)

    compare_windows = subparsers.add_parser(
        "compare-windows",
        help="stream and compare one policy's bounded/full replay artifacts",
    )
    _add_access_arguments(compare_windows)
    compare_windows.add_argument("--bounded-decision-trace", required=True, type=_path)
    compare_windows.add_argument("--bounded-run-manifest", required=True, type=_path)
    compare_windows.add_argument("--bounded-evaluation", required=True, type=_path)
    compare_windows.add_argument("--full-decision-trace", required=True, type=_path)
    compare_windows.add_argument("--full-run-manifest", required=True, type=_path)
    compare_windows.add_argument("--full-evaluation", required=True, type=_path)
    compare_windows.add_argument("--output-dir", required=True, type=_path)
    compare_windows.set_defaults(handler=_compare_windows)

    alpha = subparsers.add_parser(
        "select-alpha",
        help="rebuild and select prefix-density alpha from the calibration grid",
    )
    _add_access_arguments(alpha)
    alpha.add_argument("--trace", required=True, type=_path)
    alpha.add_argument("--trace-manifest", required=True, type=_path)
    alpha.add_argument("--model-path", required=True, type=_path)
    alpha.add_argument("--cost-profile", required=True, type=_path)
    alpha.add_argument("--cost-samples", required=True, type=_path)
    for value in (1, 2, 3):
        alpha.add_argument(
            f"--alpha-{value}-decision-trace",
            required=True,
            type=_path,
        )
        alpha.add_argument(
            f"--alpha-{value}-run-manifest",
            required=True,
            type=_path,
        )
    alpha.add_argument("--output", required=True, type=_path)
    alpha.set_defaults(handler=_select_alpha)

    snapshot = subparsers.add_parser(
        "materialize-snapshot",
        help="join raw native decision telemetry to the frozen access authority",
    )
    _add_access_arguments(snapshot)
    snapshot.add_argument("--raw-events", required=True, type=_path)
    snapshot.add_argument("--physical-reconciliation", type=_path)
    snapshot.add_argument("--output", required=True, type=_path)
    snapshot.set_defaults(handler=_materialize_snapshot)

    reference = subparsers.add_parser(
        "reference-replay",
        help="rebuild then independently reproduce native LRU/current-SAVER decisions",
    )
    _add_access_arguments(reference)
    reference.add_argument("--snapshot", required=True, type=_path)
    reference.add_argument("--raw-events", required=True, type=_path)
    reference.add_argument("--physical-reconciliation", type=_path)
    reference.add_argument("--output", required=True, type=_path)
    reference.set_defaults(handler=_reference_replay)

    cost = subparsers.add_parser("cost-profile", help="build an observed action cost profile")
    cost.add_argument("--identity-json", required=True, type=_path)
    cost.add_argument("--samples", required=True, type=_path)
    cost.add_argument("--output", required=True, type=_path)
    cost.set_defaults(handler=_cost_profile)

    reconcile = subparsers.add_parser(
        "reconcile",
        help="validate raw native GPU events and reconcile physical sources",
    )
    _add_access_arguments(reconcile)
    reconcile.add_argument(
        "--raw-events",
        required=True,
        type=_path,
        help=(
            "merged native metrics JSONL; the existing source aggregator "
            "must validate worker/promotion closure"
        ),
    )
    reconcile.add_argument("--output", required=True, type=_path)
    reconcile.set_defaults(handler=_reconcile)

    validate = subparsers.add_parser("validate", help="validate a v1 artifact")
    validate.add_argument(
        "--kind",
        required=True,
        choices=(
            "access",
            "oracle",
            "decision",
            "cost",
            "reconciliation",
            "run",
            "evaluation",
            "comparison",
            "window-analysis",
            "window-comparison",
            "alpha-selection",
            "snapshot",
        ),
    )
    validate.add_argument("--input", required=True, type=_path)
    validate.add_argument("--manifest", type=_path)
    validate.add_argument("--access", type=_path)
    validate.add_argument("--access-manifest", type=_path)
    validate.set_defaults(handler=_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.recorded_argv = list(sys.argv[1:] if argv is None else argv)
    if args.command == "validate" and args.kind in {"access", "oracle"} and args.manifest is None:
        parser.error("--manifest is required for access/oracle validation")
    try:
        result = args.handler(args)
    except (ContractError, ReplayError, OSError) as exc:
        parser.error(str(exc))
    import json

    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
