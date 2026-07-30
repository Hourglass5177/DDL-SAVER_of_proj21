"""CLI for deterministic, policy-isolated offline replay artifacts."""

from __future__ import annotations

import argparse
import sys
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
    validate_oracle_sidecar,
    validate_physical_reconciliation,
    write_json,
    write_jsonl,
)
from .materialize import (
    load_access_artifact,
    load_oracle_artifact,
    materialize_v3_trace,
)
from .policies import create_policy
from .replay import BeladyPolicy, LRUPolicy, ReplayConfig, ReplayError, replay_access_stream


def _path(value: str) -> Path:
    return Path(value)


def _add_access_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--access", required=True, type=_path)
    parser.add_argument("--access-manifest", required=True, type=_path)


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
    if args.policy == "lru":
        if args.cost_profile is not None:
            raise ContractError("LRU replay does not accept --cost-profile")
        policy = LRUPolicy()
        allow_oracle = False
    elif args.policy == "belady":
        if args.cost_profile is not None:
            raise ContractError("Belady replay does not accept --cost-profile")
        if args.oracle is None or args.oracle_manifest is None:
            raise ContractError("Belady replay requires --oracle and --oracle-manifest")
        oracle_rows, _ = load_oracle_artifact(
            args.oracle, args.oracle_manifest, access_rows=access_rows
        )
        policy = BeladyPolicy.from_oracle_rows(oracle_rows)
        allow_oracle = True
    elif args.policy in {"sieve", "arc", "value-density"}:
        cost_profile = (
            load_json(args.cost_profile)
            if args.cost_profile is not None
            else None
        )
        expected_model = str(access_manifest["geometry"]["model"])
        policy = create_policy(
            args.policy,
            cost_profile=cost_profile,
            expected_model=expected_model,
        )
        allow_oracle = False
    else:
        raise ReplayError(
            "current SAVER has no safe logical-stream adapter: native resident/candidate, "
            "protected/ref, backing and GPU-completion snapshots are required"
        )
    result = replay_access_stream(
        access_rows,
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=args.capacity_bytes,
            mode=args.mode,
            allow_oracle_policy=allow_oracle,
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = args.output_dir / "decision-trace.jsonl"
    summary_path = args.output_dir / "replay-summary.json"
    decision_sha = write_jsonl(decision_path, list(result.decision_rows))
    summary = dict(result.summary)
    summary["access_stream_sha256"] = sha256_bytes(args.access.read_bytes())
    summary["decision_trace_sha256"] = decision_sha
    write_json(summary_path, summary)
    return {"decision_trace": str(decision_path), "summary": str(summary_path), **summary}


def _cost_profile(args: argparse.Namespace) -> dict[str, Any]:
    profile = build_cost_profile(
        identity=load_json(args.identity_json), samples=load_jsonl(args.samples)
    )
    sha = write_json(args.output, profile)
    return {"cost_profile": str(args.output), "sha256": sha}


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
        default="logical_full_resident",
    )
    replay.add_argument(
        "--policy",
        choices=(
            "lru",
            "belady",
            "current-saver",
            "sieve",
            "arc",
            "value-density",
        ),
        required=True,
    )
    replay.add_argument("--oracle", type=_path)
    replay.add_argument("--oracle-manifest", type=_path)
    replay.add_argument(
        "--cost-profile",
        type=_path,
        help=(
            "validated observed cost profile; accepted only by value-density"
        ),
    )
    replay.add_argument("--output-dir", required=True, type=_path)
    replay.set_defaults(handler=_replay)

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
    validate.add_argument("--kind", required=True, choices=("access", "oracle", "decision", "cost", "reconciliation"))
    validate.add_argument("--input", required=True, type=_path)
    validate.add_argument("--manifest", type=_path)
    validate.add_argument("--access", type=_path)
    validate.add_argument("--access-manifest", type=_path)
    validate.set_defaults(handler=_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
