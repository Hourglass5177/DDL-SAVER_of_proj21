"""Readable command-line front end for the DDL-SAVER live demonstration."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from experiments.workload_generation.business_catalog import BUSINESS_WORKLOAD_CATALOG
from src.runtime.benchmark_arms import BENCHMARK_ARMS
from src.runtime.result_display import render_result, render_summary

SYSTEMS = {
    "saver": "SAVER · 显存/内存/固态硬盘三级缓存 + Regret2 在线学习",
    "lmcache": "LMCache · 内存/本地磁盘基线",
    "vllm_apc": "vLLM APC · 仅显存前缀缓存",
    "native": "原生系统 · 仅显存且关闭前缀缓存",
}

SCENARIOS = {
    "longdoc": "长文档重复问答与摘要",
    "multi-doc-rag": "多文档检索增强生成",
    "multi-turn-rag": "多轮检索增强生成",
    "long-chat": "长对话与会话恢复",
    "tool-agent": "工具智能体",
    "coding-repository-agent": "代码仓库智能体",
    "shared-prefix-fanout": "共享前缀扇出",
    "mixed-production": "多租户混合生产负载",
    "guardrail-symmetric": "对称最近最少使用护栏",
    "guardrail-seeded-no-reuse": "无复用开销护栏",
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
    report = sub.add_parser("report", help="离线阅读已有单次结果或 8+2 汇总")
    source = report.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path, help="result.json 或其所在目录")
    source.add_argument("--summary", type=Path, help="final-matrix-summary.json")
    report.add_argument("--catalog", help="仅显示汇总中的一个注册场景")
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
    print("  5. report：离线查看已有结果，无需模型或 GPU")
    print("\n场景")
    for catalog_id in BUSINESS_WORKLOAD_CATALOG:
        print(f"  {catalog_id:<30} {SCENARIOS[catalog_id]}")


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
    if args.command == "report":
        if args.catalog and args.result:
            print("--catalog 只适用于 --summary", file=sys.stderr)
            return 2
        try:
            print(render_result(args.result) if args.result else render_summary(args.summary, args.catalog))
        except ValueError as exc:
            print(f"报告读取失败：{exc}", file=sys.stderr)
            return 2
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
        count = args.trace_request_count
        kind = "快速 smoke 演示" if count == 160 else "候选观察" if count == 400 else (
            "正式可报告规模" if count >= 800 else "探索运行"
        )
        print(f"演示配置（{count} 请求，{kind}；正式结论使用至少 800 请求）")
        print("  系统：", SYSTEMS[args.arm])
        print("  场景：", SCENARIOS[args.catalog], f"（{args.catalog}）")
        print("  三级容量配置：", args.tier_profile)
        print("  每个逻辑块字节数：", args.logical_block_bytes)
        print("  上下文上限：", args.context_limit)
        print("  轨迹请求数：", args.trace_request_count)
        print("  实际命令：", " ".join(_command(args, plan_only=True)))
        return 0
    print("DDL-SAVER 实机演示启动", flush=True)
    print("  系统：", SYSTEMS[args.arm])
    print("  场景：", SCENARIOS[args.catalog], f"（{args.catalog}）")
    print("  请求数：", args.trace_request_count)
    print("  输出目录：", args.output_root)
    print(
        "  正在调用正式运行器，结果与正式评分卡使用同一物理命中语义。\n",
        flush=True,
    )
    return subprocess.call(_command(args, plan_only=False))


if __name__ == "__main__":
    raise SystemExit(main())
