#!/usr/bin/env python3
"""Execute one resumable registered 8+2 native benchmark matrix."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.workload_generation import (
    BUSINESS_WORKLOAD_CATALOG,
    TIER_PROFILE_REGISTRY,
    build_business_workload,
    write_canonical_bundle,
)
from src.runtime.business_matrix import (
    MATRIX_ARMS,
    MATRIX_SCENARIOS,
    build_business_matrix_plan,
    validate_matrix_run,
    write_or_validate_matrix_plan,
)
from src.runtime.benchmark_arms import BENCHMARK_ARMS
from src.runtime.native_profile import (
    FORMAL_MAX_CONCURRENCY,
    FORMAL_STORE_ADMISSION_MODE,
    RUN_PROFILE_SCHEMA_VERSION,
)
from src.runtime.native_runner import git_identity, native_result_succeeded
from src.runtime.scenario_scorecard import build_business_scorecard

_SCRATCH_MARKER = ".saver-business-matrix-scratch-v1"
_MIN_FREE_RESERVE_BYTES = 8 * 1024**3


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _gib(value: int | float) -> str:
    return f"{float(value) / 1024**3:.2f} GiB"


def _print_live_result(result_path: Path) -> None:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    requests = result["requests"]
    scored = result["scored_requests"]
    physical = result["scored_physical_prefix_reuse"]
    latency = result["request_performance"]["ttft_s"]
    resources = result["resources"]
    process = resources["process_tree"]
    gpu = resources["gpu_process_memory"]
    storage = resources["storage_footprint"]

    print("\n┌──────────────── SAVER 演示结果 ────────────────┐")
    print(
        f"  请求完成          {requests['successful']}/{requests['total']} 成功"
    )
    print(
        "  连续物理命中率    "
        f"{physical['continuous_reuse_rate'] * 100:.2f}% "
        f"（{physical['continuous_reused_tokens']}/{physical['eligible_tokens']} 词元）"
    )
    print(f"  计分区间吞吐量    {scored['total_token_throughput']:.1f} 词元/秒")
    print(f"  平均首词元延迟    {latency['mean'] * 1000:.2f} 毫秒")
    print(f"  请求回放耗时      {requests['duration_s']:.2f} 秒")
    print(f"  平均处理器占用    {process['cpu_cores_mean']:.2f} 核")
    print(f"  峰值常驻内存      {_gib(process['rss_peak_bytes'])}")
    print(f"  峰值显存          {_gib(gpu['memory_peak_bytes'])}")
    print(f"  峰值固态硬盘占用  {_gib(storage['allocated_peak_bytes'])}")
    print(f"  完整结果文件      {result_path}")
    print("└───────────────────────────────────────────────┘")


def _require_external_output_root(root: Path) -> None:
    resolved = root.resolve()
    try:
        resolved.relative_to(REPO.resolve())
    except ValueError:
        return
    raise ValueError("benchmark output root must be outside the source repository")


def _require_clean_source_tree() -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    if status.strip():
        raise RuntimeError("native benchmark execution requires a clean source tree")


def _safe_remove_scratch(path: Path, root: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise RuntimeError("refusing to remove an unowned matrix scratch directory")
    marker = path / _SCRATCH_MARKER
    if not marker.is_file() or marker.is_symlink():
        raise RuntimeError("matrix scratch directory has no ownership marker")
    shutil.rmtree(path)


def _prepare_scratch(root: Path) -> Path:
    scratch = root / ".scratch"
    _safe_remove_scratch(scratch, root)
    scratch.mkdir(parents=True)
    (scratch / _SCRATCH_MARKER).write_text("owned ephemeral state\n", encoding="utf-8")
    return scratch


def _remove_run_ssd(result_dir: Path) -> None:
    ssd = result_dir / "ssd"
    if not ssd.exists():
        return
    if ssd.is_symlink() or ssd.resolve().parent != result_dir.resolve():
        raise RuntimeError("refusing to remove an unowned native SSD directory")
    shutil.rmtree(ssd)


def _disk_preflight(root: Path, *, logical_block_bytes: int, ssd_blocks: int) -> None:
    free = shutil.disk_usage(root).free
    runtime_ssd_bytes = logical_block_bytes * ssd_blocks
    required = _MIN_FREE_RESERVE_BYTES + 2 * runtime_ssd_bytes
    if free < required:
        raise RuntimeError(
            "insufficient benchmark disk space: "
            f"free={free} bytes, required={required} bytes; expand the cloud disk "
            "or remove audited artifacts before continuing"
        )


def _existing_run(
    root: Path,
    run: dict[str, Any],
    runtime_contract: dict[str, Any],
) -> tuple[bool, Any | None]:
    result_path = root / run["result_relative_path"]
    if not result_path.exists():
        return False, None
    return True, validate_matrix_run(
        root=root,
        run=run,
        runtime_contract=runtime_contract,
    )


def _matrix_runtime_contract(args: argparse.Namespace) -> dict[str, Any]:
    tier = TIER_PROFILE_REGISTRY[args.tier_profile]
    gpu_blocks, cpu_blocks, ssd_blocks = tier.tier_blocks
    identity = git_identity()
    return {
        "schema_version": RUN_PROFILE_SCHEMA_VERSION,
        "model_path": str(args.model_path.resolve()),
        "repo_path": str(REPO.resolve()),
        "git_commit": identity["commit"],
        "git_dirty": identity["dirty"],
        "vllm_version": importlib.metadata.version("vllm"),
        "gpu_blocks": gpu_blocks,
        "cpu_bytes": cpu_blocks * args.logical_block_bytes,
        "ssd_bytes": ssd_blocks * args.logical_block_bytes,
        "logical_block_bytes": args.logical_block_bytes,
        "block_tokens": tier.block_tokens,
        "max_concurrency": FORMAL_MAX_CONCURRENCY,
        "worker_world_size": 1,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "served_model_name": args.served_model_name,
        "store_admission_mode": FORMAL_STORE_ADMISSION_MODE,
    }


def _native_command(
    args: argparse.Namespace,
    *,
    trace_path: Path,
    manifest_path: Path,
    event_path: Path,
    output_dir: Path,
    arm_id: str,
    reference_result: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "src.runtime.native_runner",
        "--model-path",
        str(args.model_path.resolve()),
        "--trace",
        str(trace_path.resolve()),
        "--manifest",
        str(manifest_path.resolve()),
        "--events",
        str(event_path.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
        "--arm",
        arm_id,
        "--logical-block-bytes",
        str(args.logical_block_bytes),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--served-model-name",
        args.served_model_name,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--startup-timeout",
        str(args.startup_timeout),
    ]
    if reference_result is not None:
        command.extend(("--reference-result", str(reference_result.resolve())))
    if args.live_progress:
        command.append("--live-progress")
    return command


def _execute_run(
    args: argparse.Namespace,
    *,
    root: Path,
    scratch: Path,
    run: dict[str, Any],
    trace_path: Path,
    manifest_path: Path,
    event_path: Path,
    runtime_contract: dict[str, Any],
) -> None:
    final_result = root / run["result_relative_path"]
    final_dir = final_result.parent
    if final_dir.exists():
        raise RuntimeError("native result directory appeared during matrix execution")
    attempt = scratch / "attempts" / run["scenario_id"] / run["point_id"] / run["arm_id"]
    attempt.parent.mkdir(parents=True, exist_ok=True)
    attempt.mkdir()
    log_path = root / "driver-logs" / run["scenario_id"] / run["point_id"]
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = log_path / f"{run['arm_id']}.log"
    command = _native_command(
        args,
        trace_path=trace_path,
        manifest_path=manifest_path,
        event_path=event_path,
        output_dir=attempt,
        arm_id=run["arm_id"],
        reference_result=None,
    )
    with log_file.open("w", encoding="utf-8") as stream:
        if args.live_progress:
            process = subprocess.Popen(
                command,
                cwd=REPO,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                if line.startswith("[SAVER progress]"):
                    print(line, end="", flush=True)
            returncode = process.wait()
            completed = subprocess.CompletedProcess(command, returncode)
        else:
            completed = subprocess.run(
                command,
                cwd=REPO,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
    attempt_result = attempt / "result.json"
    if completed.returncode or not attempt_result.is_file():
        failure = root / "failures" / (
            f"{run['scenario_id']}--{run['point_id']}--{run['arm_id']}--{time.time_ns()}"
        )
        failure.parent.mkdir(parents=True, exist_ok=True)
        os.replace(attempt, failure)
        raise RuntimeError(
            f"native matrix run failed with exit {completed.returncode}; "
            f"diagnostics retained at {failure} and {log_file}"
        )
    result = json.loads(attempt_result.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or not native_result_succeeded(result):
        failure = root / "failures" / (
            f"{run['scenario_id']}--{run['point_id']}--{run['arm_id']}--{time.time_ns()}"
        )
        failure.parent.mkdir(parents=True, exist_ok=True)
        os.replace(attempt, failure)
        raise RuntimeError(
            "native runner exited successfully without a qualified result; "
            f"diagnostics retained at {failure} and {log_file}"
        )
    _remove_run_ssd(attempt)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(attempt, final_dir)
    result = json.loads(final_result.read_text(encoding="utf-8"))
    validate_matrix_run(
        root=root,
        run=run,
        runtime_contract=runtime_contract,
    )


def execute_matrix(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    root = args.output_root.resolve()
    _require_clean_source_tree()
    scratch = _prepare_scratch(root)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path.resolve(),
        trust_remote_code=True,
        local_files_only=True,
    )
    tier = TIER_PROFILE_REGISTRY[args.tier_profile]
    runtime_contract = plan["runtime_contract"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in plan["runs"]:
        grouped[(run["scenario_id"], run["point_id"])].append(run)
    completed_count = 0
    executed_count = 0
    try:
        for runs in grouped.values():
            pending = []
            for run in runs:
                complete, _spec = _existing_run(root, run, runtime_contract)
                if complete:
                    completed_count += 1
                else:
                    pending.append(run)
            if not pending:
                continue
            if args.max_runs is not None and executed_count >= args.max_runs:
                break
            selection = pending[0]["axis_selection"]
            point = build_business_workload(pending[0]["scenario_id"], **selection)
            bundle = (
                scratch
                / "inputs"
                / pending[0]["scenario_id"]
                / pending[0]["point_id"]
            )
            trace_path, manifest_path, _manifest = write_canonical_bundle(
                point, bundle, tokenizer
            )
            event_path = bundle / "events.jsonl"
            for run in pending:
                if args.max_runs is not None and executed_count >= args.max_runs:
                    break
                _disk_preflight(
                    root,
                    logical_block_bytes=args.logical_block_bytes,
                    ssd_blocks=tier.tier_blocks[2],
                )
                _execute_run(
                    args,
                    root=root,
                    scratch=scratch,
                    run=run,
                    trace_path=trace_path,
                    manifest_path=manifest_path,
                    event_path=event_path,
                    runtime_contract=runtime_contract,
                )
                executed_count += 1
                completed_count += 1
                _atomic_json(
                    root / "progress.json",
                    {
                        "schema_version": "saver.business-matrix-progress.v1",
                        "plan_path": str((root / "matrix-plan.json").resolve()),
                        "selection_dimensions": plan["selection_dimensions"],
                        "completed_runs": completed_count,
                        "total_runs": len(plan["runs"]),
                        "last_completed_run": run,
                    },
                )
    finally:
        _safe_remove_scratch(scratch, root)

    specs = []
    completed_count = 0
    matrix_complete = True
    for run in plan["runs"]:
        result_path = root / run["result_relative_path"]
        if not result_path.exists():
            matrix_complete = False
            continue
        specs.append(
            validate_matrix_run(
                root=root,
                run=run,
                runtime_contract=runtime_contract,
            )
        )
        completed_count += 1
    scorecard_path = None
    if matrix_complete and plan["complete_scorecard_matrix"] is True:
        scorecard = build_business_scorecard(specs)
        scorecard_path = root / "scorecard.json"
        _atomic_json(scorecard_path, scorecard)
    return {
        "plan_path": str((root / "matrix-plan.json").resolve()),
        "selection_dimensions": plan["selection_dimensions"],
        "completed_runs": completed_count,
        "executed_runs": executed_count,
        "total_runs": len(plan["runs"]),
        "matrix_complete": matrix_complete,
        "scorecard": str(scorecard_path) if scorecard_path else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--catalog",
        action="append",
        choices=("all", *BUSINESS_WORKLOAD_CATALOG),
        help="repeat for a subset; default/all selects the formal 8+2 suite",
    )
    parser.add_argument(
        "--arm", action="append", choices=tuple(BENCHMARK_ARMS),
        help=(
            "repeat for an LRU-containing formal or candidate subset; "
            "default selects the formal matrix arms"
        ),
    )
    parser.add_argument(
        "--tier-profile", choices=tuple(TIER_PROFILE_REGISTRY), required=True
    )
    parser.add_argument("--context-limit", type=int, required=True)
    parser.add_argument("--trace-request-count", type=int, required=True)
    parser.add_argument("--pressure-intensity", type=float, required=True)
    parser.add_argument("--logical-block-bytes", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="saver-model")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--live-progress", action="store_true")
    args = parser.parse_args(argv)
    if args.logical_block_bytes <= 0:
        parser.error("--logical-block-bytes must be positive")
    if args.max_runs is not None and args.max_runs <= 0:
        parser.error("--max-runs must be positive")
    if not 1 <= args.port <= 65_535:
        parser.error("--port must be in [1, 65535]")
    if not 0.0 < args.gpu_memory_utilization <= 1.0:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    catalogs = tuple(args.catalog or ("all",))
    if "all" in catalogs and len(catalogs) != 1:
        parser.error("--catalog all cannot be combined with a subset")
    args.catalogs = MATRIX_SCENARIOS if catalogs == ("all",) else catalogs
    args.arms = tuple(args.arm or MATRIX_ARMS)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.output_root.resolve()
    _require_external_output_root(root)
    root.mkdir(parents=True, exist_ok=True)
    runtime_contract = _matrix_runtime_contract(args)
    plan = build_business_matrix_plan(
        tier_profile_id=args.tier_profile,
        context_limit=args.context_limit,
        trace_request_count=args.trace_request_count,
        pressure_intensity=args.pressure_intensity,
        runtime_contract=runtime_contract,
        scenario_ids=args.catalogs,
        arm_ids=args.arms,
    )
    write_or_validate_matrix_plan(root / "matrix-plan.json", plan)
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
        return 0
    summary = execute_matrix(args, plan)
    if args.live_progress:
        action = "复用已有合格结果" if summary["executed_runs"] == 0 else "完成真实运行"
        print(
            f"[SAVER progress] {action}："
            f"{summary['completed_runs']}/{summary['total_runs']} 项运行；"
            f"输出目录 {root}",
            flush=True,
        )
        if summary["scorecard"] is None:
            print(
                "[SAVER progress] 单系统演示不生成多系统评分卡，"
                "这是正常结果。",
                flush=True,
            )
        if len(plan["runs"]) == 1:
            _print_live_result(root / plan["runs"][0]["result_relative_path"])
    else:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
