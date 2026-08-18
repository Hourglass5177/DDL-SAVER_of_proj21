"""Readable command-line front end for the DDL-SAVER live demonstration."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from experiments.workload_generation.business_catalog import BUSINESS_WORKLOAD_CATALOG
from src.runtime.benchmark_arms import BENCHMARK_ARMS

SYSTEMS = {
    "saver": "SAVER · GPU/CPU/SSD + Regret2",
    "lmcache": "LMCache · CPU/local-disk baseline",
    "vllm_apc": "vLLM APC · GPU-only prefix cache",
    "native": "Native · GPU-only without APC",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DDL-SAVER 实机演示前端")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出系统、业务场景和推荐演示顺序")
    plan = sub.add_parser("plan", help="展示一次可复核的短演示配置")
    _common(plan, require_model=True, require_output=True)
    cloud = sub.add_parser("cloud", help="使用标准云机路径和 CUDA 环境运行短演示")
    _common(cloud, require_model=False, require_output=False)
    run = sub.add_parser("run", help="运行一次短 trace 实机演示")
    _common(run, require_model=True, require_output=True)
    run.add_argument("--max-runs", type=int, default=1, help="演示最多执行多少个 system run")
    return parser


def _common(parser: argparse.ArgumentParser, *, require_model: bool, require_output: bool) -> None:
    parser.add_argument("--model-path", type=Path, required=require_model)
    parser.add_argument("--output-root", type=Path, required=require_output)
    parser.add_argument("--catalog", choices=BUSINESS_WORKLOAD_CATALOG, default="longdoc")
    parser.add_argument("--arm", choices=BENCHMARK_ARMS, default="saver")
    parser.add_argument("--tier-profile", default="tier-b16-g160-c192-s224")
    parser.add_argument("--context-limit", type=int, default=8192)
    parser.add_argument("--trace-request-count", type=int, default=160)
    parser.add_argument("--pressure-intensity", type=float, default=1.0)
    parser.add_argument("--logical-block-bytes", type=int, default=2359296)


def _show_list() -> None:
    print("DDL-SAVER 实机演示 · 8+2 workload / 四系统")
    print("\n系统")
    for name, description in SYSTEMS.items():
        print(f"  {name:<10} {description}")
    print("\n推荐录制顺序")
    print("  1. plan：展示固定模型、容量和场景参数")
    print("  2. run --arm saver：观察三级迁移、恢复和在线策略事件")
    print("  3. run --arm vllm_apc：对照 GPU-only APC")
    print("  4. run --arm native：说明纯 GPU 基线的边界")
    print("\n场景")
    print("  " + "、".join(BUSINESS_WORKLOAD_CATALOG))


def _command(args: argparse.Namespace, *, plan_only: bool) -> list[str]:
    command = [sys.executable, "-m", "experiments.run_business_benchmark",
        "--model-path", str(args.model_path), "--output-root", str(args.output_root),
        "--catalog", args.catalog, "--arm", args.arm, "--tier-profile", args.tier_profile,
        "--context-limit", str(args.context_limit), "--trace-request-count", str(args.trace_request_count),
        "--pressure-intensity", str(args.pressure_intensity), "--logical-block-bytes", str(args.logical_block_bytes)]
    command.append("--plan-only" if plan_only else "--max-runs")
    if not plan_only:
        command.append(str(args.max_runs))
        command.append("--live-progress")
    return command


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list":
        _show_list()
        return 0
    if args.command == "cloud":
        args.model_path = Path(
            args.model_path or os.environ.get(
                "SAVER_MODEL_PATH", "/root/autodl-tmp/Qwen3-4B-model"
            )
        )
        args.output_root = Path(
            args.output_root
            or os.environ.get(
                "SAVER_DEMO_ROOT", f"/root/autodl-tmp/ddl-saver-demo-{args.arm}"
            )
        )
        cuda_home = os.environ.get(
            "CUDA_HOME",
            "/root/miniconda3/envs/proj21-vllm/lib/python3.12/site-packages/nvidia/cu13",
        )
        os.environ.setdefault("CUDA_HOME", cuda_home)
        os.environ["PATH"] = f"{cuda_home}/bin:" + os.environ.get("PATH", "")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        args.max_runs = 1
        args.command = "run"
    if args.command == "plan":
        print("演示配置（160 请求 smoke；正式结论使用 800+ 请求）")
        print("  system:", SYSTEMS[args.arm])
        print("  catalog:", args.catalog)
        print("  geometry:", args.tier_profile, "block-bytes=", args.logical_block_bytes)
        print("  context:", args.context_limit, "trace:", args.trace_request_count)
        print("  command:", " ".join(_command(args, plan_only=True)))
        return 0
    print("DDL-SAVER 实机演示启动", flush=True)
    print("  system:", SYSTEMS[args.arm])
    print("  scenario:", args.catalog)
    print("  trace:", args.trace_request_count, "requests; output:", args.output_root)
    print(
        "  正在复用正式 runner，结果与正式 scorecard 使用同一物理命中语义。\n",
        flush=True,
    )
    return subprocess.call(_command(args, plan_only=False))


if __name__ == "__main__":
    raise SystemExit(main())
