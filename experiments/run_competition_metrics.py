#!/usr/bin/env python3
"""Run and summarize native competition measurements."""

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
    build_competition_scorecard,
    evaluate_capacity_point,
    evaluate_slo,
    fixed_point_summary,
    search_integer_boundary,
    search_sustainable_rate,
)
from src.runtime.adaptive_trace import (
    build_event_stream,
    build_scored_windows,
    load_event_stream,
    load_trace,
)
from src.runtime.prefix_reuse_metrics import (
    OfflineReplayConfig,
    replay_policies,
)
from src.runtime.competition_metrics import (
    assess_regret2_replay,
    compare_offline_replays,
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


def _validated_capacity_contract(
    trace: Path, value: int
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    manifest = _read_json(trace.with_name("manifest.json"))
    rows = _read_jsonl(trace)
    contract = manifest.get("capacity_experiment")
    output_probe = manifest.get("output_probe")
    score_phases = tuple(manifest.get("score_phases") or ())
    score_request_ids = tuple(
        contract.get("score_request_ids") or ()
    ) if isinstance(contract, dict) else ()
    score_rows_by_id = {
        str(row.get("request_id") or ""): row for row in rows
    }
    score_ids_by_phase = (
        contract.get("score_request_ids_by_phase")
        if isinstance(contract, dict)
        else None
    )
    phase_score_ids = {
        phase: tuple(score_ids_by_phase.get(phase) or ())
        for phase in score_phases
    } if isinstance(score_ids_by_phase, dict) else {}
    per_barrier_root_count = (
        int(contract.get("score_root_count_per_barrier", 0) or 0)
        if isinstance(contract, dict)
        else 0
    )
    capacity_phases = ("learn", "shift", "recall", "reshift", "rerecall")
    phase_order = tuple(dict.fromkeys(str(row.get("phase") or "") for row in rows))
    rows_by_phase = {
        phase: tuple(row for row in rows if row.get("phase") == phase)
        for phase in capacity_phases
    }
    roots_by_phase = {
        phase: tuple(
            str(row["content_path"][0])
            for row in phase_rows
            if row.get("content_path")
        )
        for phase, phase_rows in rows_by_phase.items()
    }
    first_by_root_by_phase: dict[str, dict[str, dict[str, Any]]] = {}
    for phase in ("recall", "rerecall"):
        first_by_root: dict[str, dict[str, Any]] = {}
        for row in rows:
            content_path = row.get("content_path") or ()
            if row.get("phase") == phase and content_path:
                first_by_root.setdefault(str(content_path[0]), row)
        first_by_root_by_phase[phase] = first_by_root
    scored_roots_by_phase = {
        phase: tuple(first_by_root_by_phase[phase])
        for phase in ("recall", "rerecall")
    }
    trace_score_ids_by_phase = {
        phase: tuple(
            str(row.get("request_id") or "")
            for row in first_by_root_by_phase[phase].values()
        )
        for phase in ("recall", "rerecall")
    }

    def roots_for_phase(phase: str) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                str(row["content_path"][0])
                for row in rows
                if row.get("phase") == phase and row.get("content_path")
            )
        )

    learn_roots = roots_for_phase("learn")
    pressure_roots = roots_for_phase("shift")
    reshift_roots = roots_for_phase("reshift")

    def total_blocks(first_by_root: dict[str, dict[str, Any]]) -> int:
        return sum(
            int(row.get("prefix_tokens", -1)) // int(row.get("block_tokens", 0))
            for row in first_by_root.values()
            if int(row.get("block_tokens", 0)) > 0
            and int(row.get("prefix_tokens", -1))
            % int(row.get("block_tokens", 0))
            == 0
        )

    pressure_first = {
        root: next(
            row
            for row in rows
            if row.get("phase") == "shift"
            and row.get("content_path")
            and str(row["content_path"][0]) == root
        )
        for root in pressure_roots
    }
    expected_blocks_per_root = value // 6 if value >= 6 and value % 6 == 0 else -1
    manifest_block_tokens = int(manifest.get("block_tokens", 0) or 0)

    def row_blocks(row: dict[str, Any]) -> int | None:
        block_tokens = int(row.get("block_tokens", 0))
        prefix_tokens = int(row.get("prefix_tokens", -1))
        if block_tokens <= 0 or prefix_tokens % block_tokens:
            return None
        return prefix_tokens // block_tokens

    if (
        not isinstance(contract, dict)
        or not isinstance(output_probe, dict)
        or output_probe.get("required") is not True
        or output_probe.get("comparison_mode")
        != "measured_target_vs_same_boundary_gpu_reference"
        or output_probe.get("expected_source") != "any_reused"
        or value < 6
        or value % 6
        or manifest_block_tokens != 16
        or any(
            int(row.get("block_tokens", 0) or 0) != manifest_block_tokens
            for row in rows
        )
        or contract.get("schema_version") != "saver.capacity-single-variable.v1"
        or contract.get("variable")
        not in {
            "working_set_prefixes",
            "working_set_blocks",
            "reusable_working_set_blocks",
            "scored_working_set_blocks",
            "blocks_per_root",
        }
        or int(contract.get("value", -1)) != value
        or int(contract.get("scored_working_set_blocks", -1)) != value
        or int(contract.get("pressure_blocks", -1)) != value
        or int(contract.get("pressure_root_count", 0)) != 6
        or contract.get("pressure_relationship")
        != "equal_independent_shift_roots"
        or contract.get("invariant_id")
        != "fixed-6-score-roots-equal-pressure-5-phases-v5"
        or contract.get("score_grain")
        != "first_request_per_root_per_phase"
        or score_phases != ("recall", "rerecall")
        or phase_order != capacity_phases
        or any(len(rows_by_phase[phase]) != 12 for phase in capacity_phases)
        or any(
            len(roots_by_phase[phase]) != 12
            or len(set(roots_by_phase[phase])) != 6
            or any(
                roots_by_phase[phase].count(root) != 2
                for root in set(roots_by_phase[phase])
            )
            for phase in capacity_phases
        )
        or roots_by_phase["learn"] != roots_by_phase["recall"]
        or roots_by_phase["learn"] != roots_by_phase["rerecall"]
        or roots_by_phase["shift"] != roots_by_phase["reshift"]
        or tuple(
            learn_roots.index(root) for root in roots_by_phase["learn"]
        ) != tuple(
            pressure_roots.index(root) for root in roots_by_phase["shift"]
        )
        or any(
            int(row.get("suffix_tokens", -1)) != 1
            or int(row.get("prompt_tokens", -1))
            != int(row.get("prefix_tokens", -2)) + 1
            for row in rows
        )
        or not score_request_ids
        or len(set(score_request_ids)) != len(score_request_ids)
        or tuple(phase_score_ids) != score_phases
        or per_barrier_root_count != 6
        or any(
            len(phase_score_ids[phase]) != 6 for phase in score_phases
        )
        or tuple(
            request_id
            for phase in score_phases
            for request_id in phase_score_ids[phase]
        )
        != score_request_ids
        or any(
            int(score_rows_by_id.get(request_id, {}).get(
                "eligible_reuse_tokens", -1
            ))
            != int(score_rows_by_id.get(request_id, {}).get("prefix_tokens", -2))
            for request_id in score_request_ids
        )
        or any(
            phase_score_ids[phase] != trace_score_ids_by_phase[phase]
            for phase in score_phases
        )
        or any(len(scored_roots_by_phase[phase]) != 6 for phase in score_phases)
        or set(scored_roots_by_phase["recall"])
        != set(scored_roots_by_phase["rerecall"])
        or set(learn_roots) != set(scored_roots_by_phase["recall"])
        or len(pressure_roots) != 6
        or set(pressure_roots) != set(reshift_roots)
        or set(pressure_roots) & set(scored_roots_by_phase["recall"])
        or total_blocks(first_by_root_by_phase["recall"]) != value
        or total_blocks(first_by_root_by_phase["rerecall"]) != value
        or total_blocks(pressure_first) != value
        or any(
            row_blocks(row) != expected_blocks_per_root
            for row in rows
            if row.get("phase")
            in ("learn", "shift", "recall", "reshift", "rerecall")
        )
    ):
        raise RuntimeError("capacity trace lacks a single-variable capacity contract")
    signature = (
        contract["score_grain"],
        tuple((phase, phase_score_ids[phase]) for phase in score_phases),
        tuple((phase, scored_roots_by_phase[phase]) for phase in score_phases),
        pressure_roots,
        tuple(
            (
                row.get("request_id"),
                row.get("phase"),
                tuple(row.get("content_path") or ()),
                row.get("arrival_offset_ms"),
                row.get("suffix_tokens"),
                row.get("output_tokens"),
                row.get("namespace"),
                row.get("model_route"),
            )
            for row in rows
        ),
    )
    return manifest, signature


def _write_capacity_native_manifest(
    manifest: dict[str, Any], path: Path
) -> Path:
    native_manifest = dict(manifest)
    output_probe = dict(native_manifest.get("output_probe") or {})
    output_probe["qualification_mode"] = "fixed_precision_relative"
    native_manifest["output_probe"] = output_probe
    _write_json(path, native_manifest)
    return path


def validate_capacity_contract(trace: Path, value: int) -> str:
    manifest, _signature = _validated_capacity_contract(trace, value)
    return str(manifest["capacity_experiment"]["invariant_id"])


def build_native_command(
    args: argparse.Namespace,
    *,
    policy: str,
    trace: Path,
    output_dir: Path,
    request_rate: float | None,
    reference_result: Path | None,
    extra_native_args: tuple[str, ...] = (),
    manifest_path: Path | None = None,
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
    selected_manifest = manifest_path or args.manifest
    if selected_manifest is not None:
        command.extend(["--manifest", str(selected_manifest)])
    if args.gpu_blocks is not None:
        command.extend(["--gpu-blocks", str(args.gpu_blocks)])
    if request_rate is not None:
        command.extend(["--request-rate", str(request_rate)])
    if reference_result is not None:
        command.extend(["--reference-result", str(reference_result)])
    for route in getattr(args, "model_route", ()):
        command.extend(["--model-route", route])
    command.extend(getattr(args, "native_arg", ()))
    command.extend(extra_native_args)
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
    extra_native_args: tuple[str, ...] = (),
    manifest_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    command = build_native_command(
        args,
        policy=policy,
        trace=trace,
        output_dir=output_dir,
        request_rate=request_rate,
        reference_result=reference_result,
        extra_native_args=extra_native_args,
        manifest_path=manifest_path,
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
    comparison = getattr(args, "capacity_comparison", "legacy_pairwise")
    if comparison == "regret2_experts":
        gpu_blocks = getattr(args, "gpu_blocks", None)
        if gpu_blocks is not None and args.start_capacity <= gpu_blocks:
            raise ValueError(
                "regret2 expert capacity search must start above GPU capacity "
                "so the same-boundary output probe enters the cross-tier path"
            )
        arms = {
            "lru": ("lru", ("--ssd-last-copy-admission",)),
            "two_expert": (
                "regret2",
                ("--ssd-last-copy-admission",),
            ),
            "three_expert": (
                "regret2",
                (
                    "--ssd-last-copy-admission",
                    "--regret2-loss-semantics=physical_hit_cost_v3",
                    "--expected-recovery-mode=online",
                    "--expected-recovery-online-risk-budget=0.05",
                    "--expected-recovery-online-planner=greedy",
                    "--regret2-third-expert-prior=4.5",
                ),
            ),
        }
    else:
        arms = {
            "lru": ("lru", ()),
            "pairwise": ("lru", ("--ssd-last-copy-admission",)),
        }
    evidence: dict[str, list[dict[str, Any]]] = {
        role: [] for role in arms
    }
    inherited: dict[tuple[str, int, int], Path] = {}
    for item in getattr(args, "inherit_capacity", ()):
        role_value, directory = item.split("=", 1)
        fields = role_value.split(":")
        role, value = fields[:2]
        attempt = int(fields[2]) if len(fields) == 3 else 1
        inherited[(role, int(value), attempt)] = Path(directory)
    capacity_invariant_id: str | None = None
    capacity_score_grain: str | None = None
    capacity_score_request_count = 0
    capacity_score_root_count = 0
    capacity_pressure_relationship: str | None = None
    capacity_family_signature: tuple[Any, ...] | None = None
    ranges = {
        "lru": (
            getattr(args, "lru_start_capacity", None) or args.start_capacity,
            getattr(args, "lru_max_capacity", None) or args.max_capacity,
        ),
        "pairwise": (
            getattr(args, "pairwise_start_capacity", None) or args.start_capacity,
            getattr(args, "pairwise_max_capacity", None) or args.max_capacity,
        ),
    }
    if comparison == "regret2_experts":
        ranges = {
            role: (args.start_capacity, args.max_capacity) for role in arms
        }
    for role, (native_policy, native_extra_args) in arms.items():

        def probe(value: int, attempt: int) -> tuple[bool, str]:
            nonlocal capacity_invariant_id
            nonlocal capacity_score_grain, capacity_score_request_count
            nonlocal capacity_score_root_count, capacity_pressure_relationship
            nonlocal capacity_family_signature
            trace = Path(str(args.trace).format(value=value))
            manifest, family_signature = _validated_capacity_contract(trace, value)
            native_manifest_path = _write_capacity_native_manifest(
                manifest,
                root / "manifests" / f"{value}.json",
            )
            score_phases = tuple(manifest.get("score_phases") or ())
            capacity_contract = manifest.get("capacity_experiment") or {}
            invariant_id = str(capacity_contract["invariant_id"])
            score_request_ids = tuple(
                capacity_contract.get("score_request_ids") or ()
            )
            score_grain = str(capacity_contract.get("score_grain") or "phase")
            score_ids_by_phase = capacity_contract["score_request_ids_by_phase"]
            capacity_score_grain = score_grain
            capacity_score_request_count = len(score_request_ids)
            capacity_score_root_count = int(
                capacity_contract["score_root_count_per_barrier"]
            )
            capacity_pressure_relationship = str(
                capacity_contract["pressure_relationship"]
            )
            if capacity_invariant_id is None:
                capacity_invariant_id = invariant_id
            elif capacity_invariant_id != invariant_id:
                raise RuntimeError("capacity traces do not share one invariant contract")
            if capacity_family_signature is None:
                capacity_family_signature = family_signature
            elif capacity_family_signature != family_signature:
                raise RuntimeError("capacity traces do not share one scoring family")
            point = inherited.get((role, value, attempt))
            point_inherited = point is not None
            if point is None:
                point = root / role / str(value) / f"attempt-{attempt}"
            if role != "lru" and value not in reference_by_value:
                inherited_reference = inherited.get(("lru", value, 1))
                if inherited_reference is not None:
                    reference_by_value[value] = (
                        inherited_reference,
                        _read_json(inherited_reference / "result.json"),
                        _read_jsonl(inherited_reference / "requests.jsonl"),
                    )
            if role != "lru" and value not in reference_by_value:
                reference_point = root / "lru-reference" / str(value)
                reference_result, reference_rows = run_native(
                    args,
                    policy=arms["lru"][0],
                    trace=trace,
                    output_dir=reference_point,
                    request_rate=args.request_rate,
                    accept_failed_point=True,
                    extra_native_args=arms["lru"][1],
                    manifest_path=native_manifest_path,
                )
                reference_by_value[value] = (
                    reference_point,
                    reference_result,
                    reference_rows,
                )
            reference = reference_by_value.get(value)
            if point_inherited:
                result = _read_json(point / "result.json")
                rows = _read_jsonl(point / "requests.jsonl")
            else:
                result, rows = run_native(
                    args,
                    policy=native_policy,
                    trace=trace,
                    output_dir=point,
                    request_rate=args.request_rate,
                    reference_result=(
                        reference[0]
                        if role != "lru" and reference is not None
                        else None
                    ),
                    accept_failed_point=True,
                    extra_native_args=native_extra_args,
                    manifest_path=native_manifest_path,
                )
            if role == "lru" and value not in reference_by_value:
                reference_by_value[value] = (point, result, rows)
                reference = reference_by_value[value]
            offered_rps = float(
                args.request_rate or result["requests"]["request_rate"]
            )
            assessment = evaluate_capacity_point(
                result,
                rows,
                policy="chain" if role != "lru" else "lru",
                offered_rps=offered_rps,
                lru_reference=reference[1] if reference is not None else None,
                minimum_reuse_rate=args.minimum_reuse_rate,
                score_phases=score_phases,
                score_request_ids=score_request_ids,
                score_request_ids_by_phase=score_ids_by_phase,
                score_grain=score_grain,
            )
            throughput_check = assessment.get("checks", {}).pop(
                "chain_token_throughput", None
            )
            if role != "lru" and throughput_check is not None:
                assessment["checks"][f"{role}_token_throughput"] = throughput_check
            assessment["failures"] = [
                f"{role}_token_throughput"
                if failure == "chain_token_throughput"
                else failure
                for failure in assessment["failures"]
            ]
            passed = bool(assessment["passed"])
            reason = ",".join(assessment["failures"])
            evidence[role].append(
                {
                    "role": role,
                    "native_policy": native_policy,
                    "placement": (
                        "common_last_copy"
                        if comparison == "regret2_experts"
                        else (
                            "pairwise_last_copy"
                            if role == "pairwise"
                            else "vanilla_lru"
                        )
                    ),
                    "working_set": value,
                    "attempt": attempt,
                    "result": str((point / "result.json").resolve()),
                    "inherited": point_inherited,
                    **assessment,
                }
            )
            return passed, reason

        start, maximum = ranges[role]
        boundaries[role] = search_integer_boundary(
            probe,
            start=start,
            maximum=maximum,
            resolution=args.capacity_resolution,
            confirmations=args.confirmations,
        )
    if comparison == "regret2_experts":
        report = build_competition_scorecard(capacity=boundaries)
        report["capacity_comparison"] = (
            "regret2-two-and-three-expert-vs-lru-common-last-copy-dataplane"
        )
    else:
        report = build_competition_scorecard(
            capacity={"lru": boundaries["lru"], "chain": boundaries["pairwise"]}
        )
        report["capacity"]["pairwise"] = report["capacity"].pop("chain")
        report["effective_context_extension_factors"]["pairwise"] = (
            report["effective_context_extension_factors"].pop("chain")
        )
        report["capacity_comparison"] = "pairwise-last-copy-vs-vanilla-lru"
    report["capacity_contract"] = {
        "qualified": True,
        "schema_version": "saver.capacity-single-variable.v1",
        "invariant_id": capacity_invariant_id,
        "score_grain": capacity_score_grain,
        "score_request_count": capacity_score_request_count,
        "score_root_count_per_barrier": capacity_score_root_count,
        "pressure_relationship": capacity_pressure_relationship,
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
    manifest_payload = _read_json(args.manifest)
    contract_payload = manifest_payload.get("capacity_experiment") or {}
    manifest, _signature = _validated_capacity_contract(
        args.manifest.with_name("requests.jsonl"),
        int(contract_payload.get("value", -1)),
    )
    capacity_contract = manifest.get("capacity_experiment") or {}
    return assess_capacity_candidate(
        candidate,
        _read_jsonl(requests_path),
        reference,
        score_phases=tuple(manifest.get("score_phases") or ()),
        score_request_ids=tuple(capacity_contract.get("score_request_ids") or ()),
        score_request_ids_by_phase=capacity_contract.get(
            "score_request_ids_by_phase"
        ),
        score_grain=capacity_contract.get("score_grain"),
        minimum_reuse_rate=args.minimum_reuse_rate,
        minimum_throughput_ratio=args.minimum_throughput_ratio,
        minimum_cpu_blocks=args.minimum_cpu_blocks,
        minimum_ssd_blocks=args.minimum_ssd_blocks,
        maximum_logical_block_bytes=args.maximum_logical_block_bytes,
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
    capacity_boundaries = {
        mode: _boundary(value)
        for mode, value in (
            capacity_payload.get("capacity", {})
            if capacity_payload.get("capacity_contract", {}).get("qualified") is True
            else {}
        ).items()
    }
    if "pairwise" in capacity_boundaries:
        capacity_boundaries["chain"] = capacity_boundaries.pop("pairwise")
    report = build_competition_scorecard(
        fixed_point=fixed,
        capacity=capacity_boundaries,
        throughput={
            mode: _boundary(value)
            for mode, value in (
                throughput_payload.get("throughput", {})
                if throughput_payload.get("same_rate_reference_contract") is True
                else {}
            ).items()
        },
    )
    if "chain" in report["capacity"] and "pairwise" in capacity_payload.get(
        "capacity", {}
    ):
        report["capacity"]["pairwise"] = report["capacity"].pop("chain")
    report["legacy_evidence_rejected"] = {
        "fixed_point": bool(fixed_payload) and fixed is None,
        "capacity": bool(capacity_payload)
        and capacity_payload.get("capacity_contract", {}).get("qualified") is not True,
        "throughput": bool(throughput_payload)
        and throughput_payload.get("same_rate_reference_contract") is not True,
    }
    _write_json(args.output_dir / "scorecard.json", report)
    return report


def _run_regret2(args: argparse.Namespace) -> dict[str, Any]:
    """Run the same local event stream through the offline policy engines."""
    manifest_path = args.manifest or args.trace.with_name("manifest.json")
    requests, manifest = load_trace(args.trace, manifest_path)
    events = load_event_stream(
        args.event_stream,
        trace_path=args.trace,
        manifest=manifest,
    )
    if not events:
        events = build_event_stream(
            requests,
            block_tokens=int(manifest.get("block_tokens", 16)),
        )
    windows = manifest.get("scored_windows")
    if not isinstance(windows, list):
        windows = build_scored_windows(
            events,
            scored_phases=tuple(manifest.get("score_phases") or ()),
        )
    policies = tuple(args.policies)
    replay_results = replay_policies(
        events,
        policies=policies,
        config=OfflineReplayConfig(
            gpu_blocks=args.gpu_blocks,
            cpu_blocks=args.cpu_blocks,
            ssd_blocks=args.ssd_blocks,
        ),
        scored_windows=windows,
    )
    report = {
        "schema_version": "saver.regret2-offline-cli.v1",
        "trace": str(args.trace.resolve()),
        "manifest": str(manifest_path.resolve()),
        "request_count": len(requests),
        "event_count": len(events),
        "trace_profile": {
            "trace_kind": manifest.get("trace_kind"),
            "session_count": manifest.get("session_count"),
            "epoch_count": manifest.get("epoch_count"),
            "formal_performance_point": (
                int(manifest.get("request_count", 0) or 0) == 480
                and int(manifest.get("session_count", 0) or 0) == 64
            ),
            "severe_degradation_smoke": int(manifest.get("request_count", 0) or 0) == 64,
        },
        "scored_windows": windows,
        "policies": replay_results,
        "comparison": compare_offline_replays(replay_results),
    }
    report["regret2_assessment"] = assess_regret2_replay(replay_results)
    _write_json(args.output_dir / "regret2.json", report)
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
    capacity.add_argument("--lru-start-capacity", type=int)
    capacity.add_argument("--lru-max-capacity", type=int)
    capacity.add_argument("--pairwise-start-capacity", type=int)
    capacity.add_argument("--pairwise-max-capacity", type=int)
    capacity.add_argument("--capacity-resolution", type=int, default=240)
    capacity.add_argument(
        "--minimum-reuse-rate",
        type=float,
        default=CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    )
    capacity.add_argument("--confirmations", type=int, default=2)
    capacity.add_argument(
        "--capacity-comparison",
        choices=("legacy_pairwise", "regret2_experts"),
        default="legacy_pairwise",
        help=(
            "legacy whole-dataplane comparison, or LRU/two/three experts "
            "under one last-copy dataplane"
        ),
    )
    capacity.add_argument(
        "--inherit-capacity",
        action="append",
        default=[],
        metavar="ROLE:VALUE[:ATTEMPT]=DIR",
        help="reuse a closed lru or pairwise point instead of running native",
    )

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

    scorecard = commands.add_parser("scorecard", help="combine completed measurements")
    scorecard.add_argument("--fixed-result", type=Path)
    scorecard.add_argument("--capacity-result", type=Path)
    scorecard.add_argument("--throughput-result", type=Path)
    scorecard.add_argument("--output-dir", type=Path, required=True)

    regret2 = commands.add_parser(
        "regret2",
        help="replay one emitted event stream through offline regret2 policies",
    )
    regret2.add_argument("--trace", type=Path, required=True)
    regret2.add_argument("--manifest", type=Path)
    regret2.add_argument("--event-stream", type=Path)
    regret2.add_argument("--output-dir", type=Path, required=True)
    regret2.add_argument(
        "--policies",
        nargs="+",
        default=["lru", "last-copy", "current-chain", "regret2", "oracle"],
        choices=("lru", "last-copy", "current-chain", "regret2", "oracle"),
    )
    regret2.add_argument("--gpu-blocks", type=int, default=160)
    regret2.add_argument("--cpu-blocks", type=int, default=192)
    regret2.add_argument("--ssd-blocks", type=int, default=224)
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
    elif args.command == "regret2":
        report = _run_regret2(args)
    else:
        report = _build_scorecard(args)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if args.command == "assess-capacity":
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
