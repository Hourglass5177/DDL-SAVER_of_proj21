#!/usr/bin/env python3
"""Run and summarize native LRU/chain competition measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.runtime.competition_metrics import (
    BoundaryResult,
    CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    ProbeRecord,
    assess_capacity_candidate,
    assess_exclusive_staging_candidate,
    build_competition_scorecard,
    evaluate_capacity_point,
    evaluate_slo,
    fixed_point_summary,
    search_integer_boundary,
    search_sustainable_rate,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_capacity_contract(trace: Path, value: int) -> str:
    manifest = _read_json(trace.with_name("manifest.json"))
    contract = manifest.get("capacity_experiment")
    if (
        not isinstance(contract, dict)
        or contract.get("schema_version") != "saver.capacity-single-variable.v1"
        or contract.get("variable")
        not in {
            "working_set_prefixes",
            "working_set_blocks",
            "reusable_working_set_blocks",
            "blocks_per_root",
        }
        or int(contract.get("value", -1)) != value
        or not isinstance(contract.get("invariant_id"), str)
        or not contract["invariant_id"]
    ):
        raise RuntimeError("capacity trace lacks a single-variable capacity contract")
    return str(contract["invariant_id"])


def build_native_command(
    args: argparse.Namespace,
    *,
    policy: str,
    trace: Path,
    output_dir: Path,
    request_rate: float | None,
    reference_result: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "src.runtime.native_runner",
        "--model-path",
        str(args.model_path),
        "--trace",
        str(trace),
        "--output-dir",
        str(output_dir),
        "--policy",
        policy,
        "--cpu-gb",
        str(args.cpu_gb),
        "--ssd-gb",
        str(args.ssd_gb),
        "--port",
        str(args.port),
    ]
    if args.manifest is not None:
        command.extend(["--manifest", str(args.manifest)])
    if args.gpu_blocks is not None:
        command.extend(["--gpu-blocks", str(args.gpu_blocks)])
    if request_rate is not None:
        command.extend(["--request-rate", str(request_rate)])
    if reference_result is not None:
        command.extend(["--reference-result", str(reference_result)])
    for route in getattr(args, "model_route", ()):
        command.extend(["--model-route", route])
    command.extend(args.native_arg)
    return command


def run_native(
    args: argparse.Namespace,
    *,
    policy: str,
    trace: Path,
    output_dir: Path,
    request_rate: float | None = None,
    reference_result: Path | None = None,
    accept_failed_point: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    command = build_native_command(
        args,
        policy=policy,
        trace=trace,
        output_dir=output_dir,
        request_rate=request_rate,
        reference_result=reference_result,
    )
    started_ns = time.time_ns()
    completed = subprocess.run(command, cwd=REPO, check=False)
    if completed.returncode != 0 and not accept_failed_point:
        raise RuntimeError(f"native runner exited {completed.returncode}")
    result_path = output_dir / "result.json"
    requests_path = output_dir / "requests.jsonl"
    if (
        not result_path.exists()
        or not requests_path.exists()
        or result_path.stat().st_mtime_ns < started_ns
        or requests_path.stat().st_mtime_ns < started_ns
    ):
        raise RuntimeError(
            "native runner completed without fresh artifacts"
        )
    result = _read_json(result_path)
    rows = _read_jsonl(requests_path)
    return result, rows


def _run_ab(args: argparse.Namespace) -> dict[str, Any]:
    root = args.output_dir
    lru_dir = args.lru_dir or root / "lru"
    if args.lru_dir is None:
        lru, lru_rows = run_native(
            args,
            policy="lru",
            trace=args.trace,
            output_dir=lru_dir,
            request_rate=args.request_rate,
        )
    else:
        lru = _read_json(lru_dir / "result.json")
        lru_rows = _read_jsonl(lru_dir / "requests.jsonl")
    chain_dir = root / "chain"
    chain, chain_rows = run_native(
        args,
        policy="chain",
        trace=args.trace,
        output_dir=chain_dir,
        request_rate=args.request_rate,
        reference_result=lru_dir,
    )
    if lru.get("run_contract") != chain.get("run_contract"):
        raise RuntimeError("inherited LRU run contract does not match candidate")
    manifest_path = getattr(args, "manifest", None) or args.trace.with_name(
        "manifest.json"
    )
    manifest = _read_json(manifest_path) if manifest_path.exists() else {}
    report = {
        "schema_version": "saver.competition-ab.v2",
        "audit_contract": "saver.native-ab-audited.v2",
        "fixed_point": fixed_point_summary(
            lru,
            chain,
            lru_rows,
            chain_rows,
            role=str(manifest.get("role") or "adaptability"),
            score_phases=tuple(manifest.get("score_phases") or ()),
        ),
        "results": {
            "lru": str((lru_dir / "result.json").resolve()),
            "chain": str((chain_dir / "result.json").resolve()),
        },
        "inherited_lru": args.lru_dir is not None,
    }
    _write_json(root / "competition.json", report)
    return report


def _run_throughput(args: argparse.Namespace) -> dict[str, Any]:
    root = args.output_dir / "throughput"
    reference_by_rate: dict[float, Path] = {}
    boundaries: dict[str, BoundaryResult[float]] = {}
    evidence: dict[str, list[dict[str, Any]]] = {"lru": [], "chain": []}
    for policy in ("lru", "chain"):

        def probe(rate: float, attempt: int) -> tuple[bool, str]:
            point = root / policy / f"{rate:g}-rps" / f"attempt-{attempt}"
            rounded_rate = round(rate, 6)
            reference = reference_by_rate.get(rounded_rate)
            if policy == "chain" and reference is None:
                reference = root / "lru-reference" / f"{rate:g}-rps" / f"attempt-{attempt}"
                run_native(
                    args,
                    policy="lru",
                    trace=args.trace,
                    output_dir=reference,
                    request_rate=rate,
                )
                reference_by_rate[rounded_rate] = reference
            result, rows = run_native(
                args,
                policy=policy,
                trace=args.trace,
                output_dir=point,
                request_rate=rate,
                reference_result=reference if policy == "chain" else None,
            )
            if policy == "lru":
                reference_by_rate[rounded_rate] = point
            assessment = evaluate_slo(
                result,
                rows,
                offered_rps=rate,
                ttft_p95_s=args.ttft_p95_s,
                e2e_p95_s=args.e2e_p95_s,
                minimum_goodput_ratio=args.minimum_goodput_ratio,
            )
            evidence[policy].append(
                {
                    "rate": rate,
                    "attempt": attempt,
                    "result": str((point / "result.json").resolve()),
                    "slo": assessment,
                }
            )
            return bool(assessment["passed"]), ",".join(assessment["failures"])

        boundaries[policy] = search_sustainable_rate(
            probe,
            start_rps=args.start_rps,
            max_rps=args.max_rps,
            relative_precision=args.relative_precision,
            confirmations=args.confirmations,
        )
    report = build_competition_scorecard(throughput=boundaries)
    report["same_rate_reference_contract"] = True
    report["evidence"] = evidence
    _write_json(args.output_dir / "throughput.json", report)
    return report


def _run_capacity(args: argparse.Namespace) -> dict[str, Any]:
    root = args.output_dir / "capacity"
    reference_by_value: dict[
        int, tuple[Path, dict[str, Any], list[dict[str, Any]]]
    ] = {}
    boundaries: dict[str, BoundaryResult[int]] = {}
    evidence: dict[str, list[dict[str, Any]]] = {"lru": [], "chain": []}
    capacity_invariant_id: str | None = None
    for policy in ("lru", "chain"):

        def probe(value: int, attempt: int) -> tuple[bool, str]:
            nonlocal capacity_invariant_id
            trace = Path(str(args.trace).format(value=value))
            invariant_id = validate_capacity_contract(trace, value)
            manifest = _read_json(trace.with_name("manifest.json"))
            score_phases = tuple(manifest.get("score_phases") or ())
            if capacity_invariant_id is None:
                capacity_invariant_id = invariant_id
            elif capacity_invariant_id != invariant_id:
                raise RuntimeError("capacity traces do not share one invariant contract")
            point = root / policy / str(value) / f"attempt-{attempt}"
            if policy == "chain" and value not in reference_by_value:
                reference_point = root / "lru-reference" / str(value)
                reference_result, reference_rows = run_native(
                    args,
                    policy="lru",
                    trace=trace,
                    output_dir=reference_point,
                    request_rate=args.request_rate,
                    accept_failed_point=True,
                )
                reference_by_value[value] = (
                    reference_point,
                    reference_result,
                    reference_rows,
                )
            reference = reference_by_value.get(value)
            result, rows = run_native(
                args,
                policy=policy,
                trace=trace,
                output_dir=point,
                request_rate=args.request_rate,
                reference_result=(
                    reference[0] if policy == "chain" and reference is not None else None
                ),
                accept_failed_point=True,
            )
            if policy == "lru" and value not in reference_by_value:
                reference_by_value[value] = (point, result, rows)
                reference = reference_by_value[value]
            offered_rps = float(
                args.request_rate or result["requests"]["request_rate"]
            )
            assessment = evaluate_capacity_point(
                result,
                rows,
                policy=policy,
                offered_rps=offered_rps,
                lru_reference=reference[1] if reference is not None else None,
                minimum_reuse_rate=args.minimum_reuse_rate,
                score_phases=score_phases,
            )
            passed = bool(assessment["passed"])
            reason = ",".join(assessment["failures"])
            evidence[policy].append(
                {
                    "working_set": value,
                    "attempt": attempt,
                    "result": str((point / "result.json").resolve()),
                    **assessment,
                }
            )
            return passed, reason

        boundaries[policy] = search_integer_boundary(
            probe,
            start=args.start_capacity,
            maximum=args.max_capacity,
            resolution=args.capacity_resolution,
            confirmations=args.confirmations,
        )
    report = build_competition_scorecard(capacity=boundaries)
    report["capacity_contract"] = {
        "qualified": True,
        "schema_version": "saver.capacity-single-variable.v1",
        "invariant_id": capacity_invariant_id,
    }
    report["evidence"] = evidence
    _write_json(args.output_dir / "capacity.json", report)
    return report


def _assess_capacity(args: argparse.Namespace) -> dict[str, Any]:
    candidate_path = (
        args.candidate_result / "result.json"
        if args.candidate_result.is_dir()
        else args.candidate_result
    )
    reference_path = (
        args.reference_result / "result.json"
        if args.reference_result.is_dir()
        else args.reference_result
    )
    candidate = _read_json(candidate_path)
    reference = _read_json(reference_path)
    requests_path = args.candidate_requests or candidate_path.with_name(
        "requests.jsonl"
    )
    manifest = _read_json(args.manifest)
    return assess_capacity_candidate(
        candidate,
        _read_jsonl(requests_path),
        reference,
        score_phases=tuple(manifest.get("score_phases") or ()),
        minimum_reuse_rate=args.minimum_reuse_rate,
        minimum_throughput_ratio=args.minimum_throughput_ratio,
        minimum_cpu_blocks=args.minimum_cpu_blocks,
        minimum_ssd_blocks=args.minimum_ssd_blocks,
        maximum_logical_block_bytes=args.maximum_logical_block_bytes,
    )


def _measurement_ssd_load_events(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    saver = candidate["saver"]
    run_id = str(saver["metrics_run_id"])
    expected = int(
        saver.get("event_successes", {}).get("ssd_load_complete", 0) or 0
    )
    events = [
        event
        for path in sorted(Path(candidate["artifacts"]["events"]).glob(
            f"{run_id}.*.jsonl"
        ))
        for event in _read_jsonl(path)
        if event.get("run_id") == run_id
        and event.get("event") == "ssd_load_complete"
        and event.get("success") is True
    ]
    return sorted(events, key=lambda event: int(event["timestamp_ns"]))[:expected]


def _assess_exclusive_staging(args: argparse.Namespace) -> dict[str, Any]:
    candidate_path = (
        args.candidate_result / "result.json"
        if args.candidate_result.is_dir()
        else args.candidate_result
    )
    reference_path = (
        args.reference_result / "result.json"
        if args.reference_result.is_dir()
        else args.reference_result
    )
    candidate = _read_json(candidate_path)
    reference = _read_json(reference_path)
    requests_path = args.candidate_requests or candidate_path.with_name(
        "requests.jsonl"
    )
    manifest = _read_json(args.manifest)
    return assess_exclusive_staging_candidate(
        candidate,
        _read_jsonl(requests_path),
        reference,
        _measurement_ssd_load_events(candidate),
        score_phases=tuple(manifest.get("score_phases") or ()),
    )


def _boundary(payload: dict[str, Any]) -> BoundaryResult:
    return BoundaryResult(
        payload.get("max_passing"),
        payload.get("first_failing"),
        bool(payload.get("confirmed")),
        tuple(ProbeRecord(**record) for record in payload.get("records", [])),
    )


def _build_scorecard(args: argparse.Namespace) -> dict[str, Any]:
    fixed_payload = _read_json(args.fixed_result) if args.fixed_result else {}
    fixed = (
        fixed_payload.get("fixed_point")
        if fixed_payload.get("audit_contract") == "saver.native-ab-audited.v2"
        else None
    )
    capacity_payload = _read_json(args.capacity_result) if args.capacity_result else {}
    throughput_payload = (
        _read_json(args.throughput_result) if args.throughput_result else {}
    )
    report = build_competition_scorecard(
        fixed_point=fixed,
        capacity={
            mode: _boundary(value)
            for mode, value in (
                capacity_payload.get("capacity", {})
                if capacity_payload.get("capacity_contract", {}).get("qualified") is True
                else {}
            ).items()
        },
        throughput={
            mode: _boundary(value)
            for mode, value in (
                throughput_payload.get("throughput", {})
                if throughput_payload.get("same_rate_reference_contract") is True
                else {}
            ).items()
        },
    )
    report["legacy_evidence_rejected"] = {
        "fixed_point": bool(fixed_payload) and fixed is None,
        "capacity": bool(capacity_payload)
        and capacity_payload.get("capacity_contract", {}).get("qualified") is not True,
        "throughput": bool(throughput_payload)
        and throughput_payload.get("same_rate_reference_contract") is not True,
    }
    _write_json(args.output_dir / "scorecard.json", report)
    return report


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-blocks", type=int)
    parser.add_argument("--cpu-gb", type=float, default=1.0)
    parser.add_argument("--ssd-gb", type=float, default=2.0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--native-arg", action="append", default=[])
    parser.add_argument("--model-route", action="append", default=[])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ab = commands.add_parser("ab", help="run one fixed-point LRU/chain comparison")
    _common(ab)
    ab.add_argument("--request-rate", type=float)
    ab.add_argument(
        "--lru-dir",
        type=Path,
        help="reuse an already closed LRU run directory and run chain only",
    )

    throughput = commands.add_parser("throughput", help="find sustainable RPS")
    _common(throughput)
    throughput.add_argument("--start-rps", type=float, required=True)
    throughput.add_argument("--max-rps", type=float, required=True)
    throughput.add_argument("--ttft-p95-s", type=float, required=True)
    throughput.add_argument("--e2e-p95-s", type=float, required=True)
    throughput.add_argument("--minimum-goodput-ratio", type=float, default=0.95)
    throughput.add_argument("--relative-precision", type=float, default=0.10)
    throughput.add_argument("--confirmations", type=int, default=2)

    capacity = commands.add_parser(
        "capacity", help="find reusable working-set boundary; --trace may contain {value}"
    )
    _common(capacity)
    capacity.add_argument("--request-rate", type=float)
    capacity.add_argument("--start-capacity", type=int, required=True)
    capacity.add_argument("--max-capacity", type=int, required=True)
    capacity.add_argument("--capacity-resolution", type=int, default=240)
    capacity.add_argument(
        "--minimum-reuse-rate",
        type=float,
        default=CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    )
    capacity.add_argument("--confirmations", type=int, default=2)

    assessment = commands.add_parser(
        "assess-capacity",
        help="assess an existing capacity candidate against a reference",
    )
    assessment.add_argument("--candidate-result", type=Path, required=True)
    assessment.add_argument("--candidate-requests", type=Path)
    assessment.add_argument("--reference-result", type=Path, required=True)
    assessment.add_argument("--manifest", type=Path, required=True)
    assessment.add_argument(
        "--minimum-reuse-rate",
        type=float,
        default=CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    )
    assessment.add_argument("--minimum-throughput-ratio", type=float, default=0.95)
    assessment.add_argument("--minimum-cpu-blocks", type=int)
    assessment.add_argument("--minimum-ssd-blocks", type=int)
    assessment.add_argument("--maximum-logical-block-bytes", type=int)

    exclusive = commands.add_parser(
        "assess-exclusive-staging",
        help="assess the completed phase-M exclusive-staging candidate",
    )
    exclusive.add_argument("--candidate-result", type=Path, required=True)
    exclusive.add_argument("--candidate-requests", type=Path)
    exclusive.add_argument("--reference-result", type=Path, required=True)
    exclusive.add_argument("--manifest", type=Path, required=True)

    scorecard = commands.add_parser("scorecard", help="combine completed measurements")
    scorecard.add_argument("--fixed-result", type=Path)
    scorecard.add_argument("--capacity-result", type=Path)
    scorecard.add_argument("--throughput-result", type=Path)
    scorecard.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "ab":
        report = _run_ab(args)
    elif args.command == "throughput":
        report = _run_throughput(args)
    elif args.command == "capacity":
        report = _run_capacity(args)
    elif args.command == "assess-capacity":
        report = _assess_capacity(args)
    elif args.command == "assess-exclusive-staging":
        report = _assess_exclusive_staging(args)
    else:
        report = _build_scorecard(args)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if args.command in {"assess-capacity", "assess-exclusive-staging"}:
        return 0 if report["passed"] else 1
    if args.command == "ab":
        return 0 if report["fixed_point"]["passed"] else 1
    if args.command in {"throughput", "capacity"}:
        boundaries = report[args.command]
        return 0 if all(value["confirmed"] for value in boundaries.values()) else 1
    rejected = report.get("legacy_evidence_rejected", {})
    fixed = report.get("fixed_point")
    if any(rejected.values()) or (isinstance(fixed, dict) and not fixed.get("passed")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
