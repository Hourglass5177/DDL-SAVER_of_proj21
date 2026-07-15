#!/usr/bin/env python3
"""DDL-SAVER 优化前基线对比实验编排器。

严格比较 saver-offload / lmcache-cpu / apc / native 四种模式，及
saver-offload 的 no_ghost_ftrl / no_admission 消融。正式矩阵必须先通过
功能门禁，并复用门禁探测到的统一 workload GPU block 预算。

特性：
- 每配置至少 3 次重复（seed 41/42/43），CV>10% 自动扩展至 5 次
- 从 request_samples.jsonl 计算 TTFT/E2E p50/p95/p99
- Run-level 统计使用 median + min/max
- 支持安全恢复（不覆盖已完成配置）
- 自动生成 summary.json / summary.csv / MANIFEST.sha256

用法:
  python experiments/run_pre_strategy_baseline.py \
    --model-path /path/to/Qwen3-4B \
    --output-root tmp/pre-ljx-baseline-<ts> \
    --phase functional_gate    # 仅功能门禁
    --phase calibration         # 仅校准
    --phase matrix              # 仅正式矩阵
    --phase expansion           # 仅上下文扩展
    --phase all                 # 全部（默认）
"""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── 项目根目录 ──
_REPO = Path(__file__).resolve().parent.parent
os.chdir(_REPO)

# ── 默认实验参数；实际环境和容量由每次运行实时记录 ──
MODEL_ID = "Qwen/Qwen3-4B"
MAX_MODEL_LEN = 4608
CPU_GB = 0.25       # SAVER/LMCache 共享 CPU 池
SSD_GB = 1           # SAVER SSD 容量（有界，1GB 足够触发 demote/promote）
MLT_MODE = "auto"    # SAVER MLT 策略
KV_CACHE_DTYPE = "bfloat16"

# Context levels
C_SHORT = 1024
C_MID = 2048
C_LONG = 4096

# Pressure levels (lower gpu_util = less KV space = higher pressure)
P_HIGH = 0.38
P_MID = 0.40
P_LOW = 0.50

# Output lengths
OUT_SHORT = 16
OUT_LONG = 128

# Seeds for repetitions
SEEDS = [41, 42, 43]
MAX_SEEDS = 5        # CV>10% 时扩展到 5 次

# ── 矩阵定义 ──

# A: Context 分层（multi_round, P_mid, out=16）
MATRIX_A = [
    (C_SHORT, P_MID, OUT_SHORT, "multi_round"),
    (C_MID, P_MID, OUT_SHORT, "multi_round"),
    (C_LONG, P_MID, OUT_SHORT, "multi_round"),
]

# B: Pressure 分层（multi_round, C_mid, out=16）
MATRIX_B = [
    (C_MID, P_LOW, OUT_SHORT, "multi_round"),
    (C_MID, P_MID, OUT_SHORT, "multi_round"),   # 与 A 重合，dedup
    (C_MID, P_HIGH, OUT_SHORT, "multi_round"),
]

# C: Decode 长度（multi_round, C_mid, P_mid）
MATRIX_C = [
    (C_MID, P_MID, OUT_SHORT, "multi_round"),   # 与 A 重合，dedup
    (C_MID, P_MID, OUT_LONG, "multi_round"),
]

# D: 应用型 workload（C_mid, P_mid, out=16）
MATRIX_D = [
    (C_MID, P_MID, OUT_SHORT, "prefix_reuse"),
]

# E: 策略消融（multi_round, C_mid, P_high, out=16）
MATRIX_E_ABLATIONS = [
    None,               # 完整 saver-offload
    "no_ghost_ftrl",
    "no_admission",
]

MAIN_MODES = ["saver-offload", "lmcache-cpu", "apc", "native"]


def _config_key(mode: str, ctx: int, gpu: float, out: int, wl: str,
                seed: int, ablation: str | None = None) -> str:
    """生成唯一配置键。"""
    ab = f"+{ablation}" if ablation else ""
    return f"{mode}|{wl}|ctx{ctx}|gpu{gpu}|out{out}|seed{seed}{ab}"


def _grid_key(ctx: int, gpu: float, out: int, wl: str) -> str:
    """跨 seed 的格子键。"""
    return f"{wl}|ctx{ctx}|gpu{gpu}|out{out}"


def _collect_grids():
    """收集去重后的全部格子定义。"""
    seen = set()
    grids = []

    def _add(matrix_id, ctx, gpu, out, wl, modes, ablations=None):
        gk = _grid_key(ctx, gpu, out, wl)
        for mode in modes:
            if ablations:
                for ab in ablations:
                    gk2 = f"{gk}|{mode}|{ab or 'full'}"
                    if gk2 not in seen:
                        seen.add(gk2)
                        grids.append((matrix_id, ctx, gpu, out, wl, mode, ab))
            else:
                gk2 = f"{gk}|{mode}|full"
                if gk2 not in seen:
                    seen.add(gk2)
                    grids.append((matrix_id, ctx, gpu, out, wl, mode, None))

    # A: Context × multi_round × P_mid × out=16 × 4 modes
    for ctx, gpu, out, wl in MATRIX_A:
        _add("A", ctx, gpu, out, wl, MAIN_MODES)

    # B: Pressure × multi_round × C_mid × out=16 × 4 modes
    for ctx, gpu, out, wl in MATRIX_B:
        _add("B", ctx, gpu, out, wl, MAIN_MODES)

    # C: Decode × multi_round × C_mid × P_mid × 4 modes
    for ctx, gpu, out, wl in MATRIX_C:
        _add("C", ctx, gpu, out, wl, MAIN_MODES)

    # D: 有单一reference语义的应用workload；anchor_loop需专用多目标校验器
    for ctx, gpu, out, wl in MATRIX_D:
        _add("D", ctx, gpu, out, wl, MAIN_MODES)

    # E: 策略消融 × multi_round × C_mid × P_high × out=16 × saver-offload only
    _add("E", C_MID, P_HIGH, OUT_SHORT, "multi_round",
         ["saver-offload"], MATRIX_E_ABLATIONS)

    return grids


def _percentiles(values: list[float]) -> dict[str, float]:
    """计算 p50/p95/p99。"""
    if not values:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"),
                "mean": float("nan"), "count": 0}
    s = sorted(values)
    n = len(s)

    def _p(pct):
        k = (pct / 100.0) * (n - 1)
        f = int(k)
        c = k - f
        if f + 1 < n:
            return s[f] + c * (s[f + 1] - s[f])
        return s[f]

    return {
        "p50": _p(50), "p95": _p(95), "p99": _p(99),
        "mean": sum(s) / n, "count": n,
    }


def _parse_request_samples(samples_path: Path) -> dict[str, Any]:
    """从 request_samples.jsonl 解析延迟分位数。"""
    cold_ttfts = []
    warm_ttfts = []
    e2e_cold = []
    e2e_warm = []

    if not samples_path.exists():
        return {"cold_ttft": {}, "warm_ttft": {}, "e2e_cold": {}, "e2e_warm": {}}

    with open(samples_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue
            is_warm = s.get("is_warm", False)
            ttft_ms = s.get("ttft_ms")
            e2e_ms = s.get("e2e_ms")
            if ttft_ms is not None and ttft_ms > 0:
                if is_warm:
                    warm_ttfts.append(ttft_ms)
                else:
                    cold_ttfts.append(ttft_ms)
            if e2e_ms is not None and e2e_ms > 0:
                if is_warm:
                    e2e_warm.append(e2e_ms)
                else:
                    e2e_cold.append(e2e_ms)

    return {
        "cold_ttft": _percentiles(cold_ttfts),
        "warm_ttft": _percentiles(warm_ttfts),
        "e2e_cold": _percentiles(e2e_cold),
        "e2e_warm": _percentiles(e2e_warm),
    }


def _parse_single_result(result_path: Path) -> dict[str, Any] | None:
    """解析 single_result.json。"""
    if not result_path.exists():
        return None
    with open(result_path) as f:
        return json.load(f)


def _run_single(args: argparse.Namespace, mode: str, ctx: int, gpu: float,
                out: int, wl: str, seed: int, ablation: str | None,
                output_dir: Path, model_path: str) -> dict[str, Any]:
    """调用 saver_bench.py 运行单个配置。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    max_model_len = max(args.max_model_len, ctx + out + args.context_margin)
    cmd = [
        sys.executable, "src/runtime/saver_bench.py",
        "--connector-mode", mode,
        "--workload", wl,
        "--model", args.model,
        "--model-path", model_path,
        "--context-len", str(ctx),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu),
        "--output-len", str(out),
        "--port", str(18910 + (hash(f"{mode}{ctx}{gpu}{out}{wl}{seed}") % 40)),
        "--seed", str(seed),
        "--output-dir", str(output_dir),
        "--mlt-mode", args.mlt_mode,
        "--kv-cache-dtype", args.kv_cache_dtype,
    ]

    if args.workload_gpu_blocks is not None:
        cmd.extend(["--workload-gpu-blocks", str(args.workload_gpu_blocks)])

    if mode == "apc":
        cmd.append("--enable-prefix-caching")

    if mode in ("saver-offload", "vllm-cpu-offload", "lmcache-cpu"):
        cmd.append("--lmcache-cpu-gb")
        cmd.append(str(args.cpu_gb))

    if mode == "saver-offload":
        cmd.append("--saver-ssd-gb")
        cmd.append(str(args.ssd_gb))
        if ablation:
            cmd.append("--ablation")
            cmd.append(ablation)

    # 写入 command.json
    cmd_json = output_dir / "command.json"
    cmd_json.write_text(json.dumps({
        "argv": cmd,
        "cwd": str(_REPO),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))

    # 启动
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO) + ":" + env.get("PYTHONPATH", "")
    env["HF_ENDPOINT"] = "https://hf-mirror.com"

    start = time.time()
    stdout_path = output_dir / "stdout.txt"
    stderr_path = output_dir / "stderr.txt"
    try:
        with open(stdout_path, "w") as out_f, open(stderr_path, "w") as err_f:
            proc = subprocess.run(
                cmd, env=env, stdout=out_f, stderr=err_f, text=True,
                timeout=900,
            )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "elapsed_s": time.time() - start}

    elapsed = time.time() - start

    # 解析结果
    result = _parse_single_result(output_dir / "single_result.json")
    samples = _parse_request_samples(output_dir / "request_samples.jsonl")

    # 清理运行时目录防止磁盘累积
    try:
        import shutil
        run_id = ""
        if result:
            run_id = result.get("config", {}).get("run_id", "")
        if run_id:
            runtime_dir = _REPO / "tmp" / "saver_runtime" / run_id
            if runtime_dir.exists():
                shutil.rmtree(runtime_dir, ignore_errors=True)
    except Exception:
        pass

    if result is None:
        return {
            "status": "failed",
            "elapsed_s": elapsed,
            "exit_code": proc.returncode,
        }

    phase = result.get("phase", {})
    validation = result.get("validation", {})
    passed = (
        proc.returncode == 0
        and int(phase.get("num_errors", 0) or 0) == 0
        and validation.get("exact_match") is True
    )

    return {
        "status": "ok" if passed else "failed_gate",
        "elapsed_s": elapsed,
        "config": result.get("config", {}),
        "metrics": result.get("metrics", {}),
        "system": result.get("system", {}),
        "saver": result.get("saver", {}),
        "validation": result.get("validation", {}),
        "phase": result.get("phase", {}),
        "samples": samples,
        "exit_code": proc.returncode,
    }


def _cv(values: list[float]) -> float:
    """变异系数 (CV = std/mean)。"""
    if not values or len(values) < 2:
        return float("inf")
    mean = sum(values) / len(values)
    if mean == 0:
        return float("inf")
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return (var ** 0.5) / mean


def _aggregate_runs(runs: list[dict]) -> dict[str, Any]:
    """汇总多次重复的运行结果。"""
    if not runs:
        return {"status": "no_data"}

    ok_runs = [r for r in runs if r.get("status") == "ok"]

    # 收集关键指标
    cold_ttfts = []
    warm_ttfts = []
    throughputs = []
    cold_p95s = []
    cold_p99s = []
    warm_p95s = []
    warm_p99s = []
    for r in ok_runs:
        m = r.get("metrics", {})
        if m.get("avg_ttft_cold_ms"):
            cold_ttfts.append(m["avg_ttft_cold_ms"])
        if m.get("avg_ttft_warm_ms"):
            warm_ttfts.append(m["avg_ttft_warm_ms"])
        if m.get("throughput_tok_s"):
            throughputs.append(m["throughput_tok_s"])
        samples = r.get("samples", {})
        for key, target95, target99 in (
            ("cold_ttft", cold_p95s, cold_p99s),
            ("warm_ttft", warm_p95s, warm_p99s),
        ):
            percentiles = samples.get(key, {})
            if percentiles.get("count", 0) > 0:
                target95.append(percentiles["p95"])
                target99.append(percentiles["p99"])

    def _agg(vals):
        if not vals:
            return {"median": None, "min": None, "max": None, "cv": None, "n": 0}
        s = sorted(vals)
        n = len(s)
        med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
        return {"median": med, "min": s[0], "max": s[-1],
                "cv": _cv(vals), "n": n}

    return {
        "num_runs": len(runs),
        "num_ok": len(ok_runs),
        "num_failed": len(runs) - len(ok_runs),
        "cold_ttft_ms": _agg(cold_ttfts),
        "warm_ttft_ms": _agg(warm_ttfts),
        "throughput_tok_s": _agg(throughputs),
        "cold_ttft_p95_ms": _agg(cold_p95s),
        "cold_ttft_p99_ms": _agg(cold_p99s),
        "warm_ttft_p95_ms": _agg(warm_p95s),
        "warm_ttft_p99_ms": _agg(warm_p99s),
        "exact_match_all": all(r.get("validation", {}).get("exact_match")
                               for r in ok_runs) if ok_runs else False,
    }


async def run_matrix(args: argparse.Namespace):
    """运行完整正式矩阵。"""
    output_root = Path(args.output_root)
    model_path = args.model_path
    if args.workload_gpu_blocks is None:
        raise RuntimeError(
            "正式矩阵必须传 --workload-gpu-blocks；使用同环境 SAVER 功能门禁"
            "记录的 num_gpu_blocks，禁止各 connector 自行改变 workload"
        )
    grids = _collect_grids()

    print(f"[baseline] 共 {len(grids)} 个格子，每格 {len(SEEDS)} 次重复，"
          f"总计 {len(grids) * len(SEEDS)} 次运行")

    # 加载已有进度
    summary_path = output_root / "summary.json"
    completed = set()
    all_summaries = []
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text())
            for s in existing.get("results", []):
                completed.add(s["grid_key"])
                all_summaries.append(s)
            print(f"[baseline] 恢复: {len(completed)} 个格子已完成")
        except Exception:
            pass

    results = []
    grid_index = {}

    for matrix_id, ctx, gpu, out, wl, mode, ablation in grids:
        gk = _grid_key(ctx, gpu, out, wl)
        full_gk = f"{gk}|{mode}|{ablation or 'full'}"

        if full_gk in completed:
            print(f"[baseline] SKIP {full_gk} (已完成)")
            continue

        grid_dir = output_root / "runs" / full_gk.replace("|", "_").replace(" ", "")
        grid_dir.mkdir(parents=True, exist_ok=True)

        run_results = []
        seeds_to_run = list(SEEDS)

        for seed in seeds_to_run:
            run_dir = grid_dir / f"seed{seed}"
            ck = _config_key(mode, ctx, gpu, out, wl, seed, ablation)

            print(f"[baseline] {full_gk} seed={seed} ...", end=" ", flush=True)
            r = _run_single(args, mode, ctx, gpu, out, wl, seed, ablation,
                            run_dir, model_path)
            status = r.get("status", "unknown")
            exact = r.get("validation", {}).get("exact_match")
            print(f"{status} exact={exact}")

            run_results.append(r)

            # 保存单次结果
            run_json = {
                "config_key": ck,
                "grid_key": full_gk,
                "matrix_id": matrix_id,
                "mode": mode, "context_len": ctx, "gpu_util": gpu,
                "output_len": out, "workload": wl,
                "seed": seed, "ablation": ablation,
                "status": status,
                "elapsed_s": r.get("elapsed_s"),
                "exact_match": exact,
                "num_errors": r.get("phase", {}).get("num_errors"),
                "num_success": r.get("phase", {}).get("num_success"),
                "cold_ttft_ms": r.get("metrics", {}).get("avg_ttft_cold_ms"),
                "warm_ttft_ms": r.get("metrics", {}).get("avg_ttft_warm_ms"),
                "throughput_tok_s": r.get("metrics", {}).get("throughput_tok_s"),
                "external_hit_tokens": r.get("saver", {}).get("external_hit_tokens", 0),
                "demote_count": r.get("saver", {}).get("demote_count", 0),
                "promote_count": r.get("saver", {}).get("promote_count", 0),
            }
            (run_dir / "run_result.json").write_text(json.dumps(run_json, indent=2))

        initial_agg = _aggregate_runs(run_results)
        observed_cvs = [
            initial_agg.get(metric, {}).get("cv")
            for metric in ("cold_ttft_ms", "warm_ttft_ms", "throughput_tok_s")
        ]
        if any(cv is not None and cv > 0.10 for cv in observed_cvs):
            extra_seeds = range(
                max(SEEDS) + 1,
                max(SEEDS) + 1 + (MAX_SEEDS - len(SEEDS)),
            )
            for seed in extra_seeds:
                seeds_to_run.append(seed)
                run_dir = grid_dir / f"seed{seed}"
                print(
                    f"[baseline] {full_gk} seed={seed} (CV扩展) ...",
                    end=" ",
                    flush=True,
                )
                r = _run_single(
                    args, mode, ctx, gpu, out, wl, seed, ablation,
                    run_dir, model_path,
                )
                print(
                    f"{r.get('status')} "
                    f"exact={r.get('validation', {}).get('exact_match')}"
                )
                run_results.append(r)

        # 汇总
        agg = _aggregate_runs(run_results)
        # 构建 per-seed summary
        run_summaries = []
        for i, (seed, rr) in enumerate(zip(seeds_to_run, run_results)):
            run_summaries.append({
                "seed": seed,
                "status": rr.get("status", "unknown"),
                "exact_match": rr.get("validation", {}).get("exact_match"),
                "cold_ttft_ms": rr.get("metrics", {}).get("avg_ttft_cold_ms"),
                "warm_ttft_ms": rr.get("metrics", {}).get("avg_ttft_warm_ms"),
                "throughput_tok_s": rr.get("metrics", {}).get("throughput_tok_s"),
                "num_errors": rr.get("phase", {}).get("num_errors"),
            })

        summary_entry = {
            "grid_key": full_gk,
            "matrix_id": matrix_id,
            "mode": mode, "context_len": ctx, "gpu_util": gpu,
            "output_len": out, "workload": wl,
            "ablation": ablation,
            "aggregate": agg,
            "runs": run_summaries,
        }
        results.append(summary_entry)
        all_summaries.append(summary_entry)

        # 增量保存
        _save_summary(output_root, all_summaries, args)

    # 最终保存
    _save_summary(output_root, all_summaries, args)

    # 生成 CSV
    _write_csv(output_root, all_summaries)

    # 生成 manifest
    _write_manifest(output_root)

    print(f"\n[baseline] 完成: {len(results)} 个格子 ({len(all_summaries)} 总计)")


def _save_summary(
    output_root: Path, all_summaries: list, args: argparse.Namespace
):
    """保存 summary.json。"""
    summary = {
        "title": "DDL-SAVER Pre-Strategy Baseline",
        "commit": _get_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "calibration": {
            "C_short": C_SHORT, "C_mid": C_MID, "C_long": C_LONG,
            "P_low": P_LOW, "P_mid": P_MID, "P_high": P_HIGH,
            "out_short": OUT_SHORT, "out_long": OUT_LONG,
            "cpu_gb": args.cpu_gb, "ssd_gb": args.ssd_gb,
            "mlt_mode": args.mlt_mode,
            "kv_cache_dtype": args.kv_cache_dtype,
            "max_model_len": args.max_model_len,
            "context_margin": args.context_margin,
            "model": args.model,
            "workload_gpu_blocks": args.workload_gpu_blocks,
        },
        "num_grids": len(all_summaries),
        "results": all_summaries,
    }
    tmp = output_root / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    os.replace(tmp, output_root / "summary.json")


def _write_csv(output_root: Path, all_summaries: list):
    """从 summary 生成 CSV。"""
    csv_path = output_root / "summary.csv"
    fieldnames = [
        "matrix_id", "mode", "context_len", "gpu_util", "output_len",
        "workload", "ablation",
        "num_runs", "num_ok", "exact_match_all",
        "cold_ttft_median_ms", "cold_ttft_min_ms", "cold_ttft_max_ms", "cold_ttft_cv",
        "warm_ttft_median_ms", "warm_ttft_min_ms", "warm_ttft_max_ms", "warm_ttft_cv",
        "cold_ttft_p95_median_ms", "cold_ttft_p99_median_ms",
        "warm_ttft_p95_median_ms", "warm_ttft_p99_median_ms",
        "throughput_median_tok_s", "throughput_min_tok_s", "throughput_max_tok_s",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for s in all_summaries:
            agg = s.get("aggregate", {})
            row = {
                "matrix_id": s.get("matrix_id", ""),
                "mode": s.get("mode", ""),
                "context_len": s.get("context_len", ""),
                "gpu_util": s.get("gpu_util", ""),
                "output_len": s.get("output_len", ""),
                "workload": s.get("workload", ""),
                "ablation": s.get("ablation") or "full",
                "num_runs": agg.get("num_runs", 0),
                "num_ok": agg.get("num_ok", 0),
                "exact_match_all": agg.get("exact_match_all"),
            }
            for prefix in ["cold_ttft_ms", "warm_ttft_ms", "throughput_tok_s"]:
                a = agg.get(prefix, {})
                row[f"{prefix}_median_ms" if "ttft" in prefix or "throughput" not in prefix
                    else f"{prefix}_median_tok_s"] = a.get("median")
                row[f"{prefix}_min_ms" if "ttft" in prefix else
                    f"{prefix}_min_tok_s"] = a.get("min")
                row[f"{prefix}_max_ms" if "ttft" in prefix else
                    f"{prefix}_max_tok_s"] = a.get("max")
                row[f"{prefix}_cv"] = a.get("cv")
            for prefix in (
                "cold_ttft_p95_ms",
                "cold_ttft_p99_ms",
                "warm_ttft_p95_ms",
                "warm_ttft_p99_ms",
            ):
                row[f"{prefix.removesuffix('_ms')}_median_ms"] = agg.get(
                    prefix, {}
                ).get("median")
            w.writerow(row)


def _write_manifest(output_root: Path):
    """写入 SHA256 manifest。"""
    files = sorted(output_root.rglob("*"))
    manifest_path = output_root / "MANIFEST.sha256"
    with open(manifest_path, "w") as f:
        for fp in files:
            if fp.is_file() and fp.name != "MANIFEST.sha256":
                try:
                    h = hashlib.sha256(fp.read_bytes()).hexdigest()
                    f.write(f"{h}  {fp.relative_to(output_root)}\n")
                except Exception:
                    pass


def _get_commit() -> str:
    """获取当前 HEAD commit。"""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


async def run_calibration(args: argparse.Namespace):
    """运行校准矩阵（所有配置单次 seed=42）。"""
    output_root = Path(args.output_root) / "calibration"
    model_path = args.model_path

    calib_points = [
        # (mode, ctx, gpu, out, wl, label)
        ("native", C_SHORT, P_MID, OUT_SHORT, "multi_round", "ctx-short"),
        ("native", C_MID, P_MID, OUT_SHORT, "multi_round", "ctx-mid"),
        ("native", C_LONG, P_MID, OUT_SHORT, "multi_round", "ctx-long"),
        ("native", C_MID, P_LOW, OUT_SHORT, "multi_round", "pressure-low"),
        ("native", C_MID, P_HIGH, OUT_SHORT, "multi_round", "pressure-high"),
    ]

    for mode, ctx, gpu, out, wl, label in calib_points:
        run_dir = output_root / f"calib-{label}-{mode}"
        print(f"[calib] {label} {mode} ctx={ctx} gpu={gpu} ...", end=" ", flush=True)
        r = _run_single(args, mode, ctx, gpu, out, wl, 42, None, run_dir, model_path)
        print(f"{r.get('status')} exact={r.get('validation', {}).get('exact_match')}")


async def run_expansion_sweep(args: argparse.Namespace):
    """运行上下文扩展 sweep：四种模式，每个边界至少 3 次重复。"""
    output_root = Path(args.output_root) / "expansion"
    model_path = args.model_path
    if args.workload_gpu_blocks is None:
        raise RuntimeError(
            "上下文扩展对照必须传 --workload-gpu-blocks，保证各模式压力一致"
        )

    modes = ["saver-offload", "lmcache-cpu", "apc", "native"]
    context_lens = [1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384]
    gpu = P_MID
    out = OUT_SHORT

    results = {}
    for mode in modes:
        print(f"\n[expansion] {mode}:")
        max_ok = 0
        for clen in context_lens:
            ok_count = 0
            for seed in SEEDS:
                run_dir = output_root / f"{mode}_ctx{clen}_seed{seed}"
                print(f"  ctx={clen} seed={seed} ...", end=" ", flush=True)
                r = _run_single(args, mode, clen, gpu, out, "multi_round",
                                seed, None, run_dir, model_path)
                exact = r.get("validation", {}).get("exact_match")
                ok = r.get("status") == "ok" and exact
                print(f"{'OK' if ok else 'FAIL'}")

                if ok:
                    ok_count += 1

            results[f"{mode}|{clen}"] = {
                "mode": mode, "context_len": clen,
                "ok_count": ok_count, "total": len(SEEDS),
            }

            if ok_count == 0:
                break  # 更高 ctx 也会失败
            if ok_count > 0:
                max_ok = clen

        print(f"[expansion] {mode}: max_ok_ctx={max_ok}")

    # 保存结果
    sweep_json = output_root / "expansion_results.json"
    sweep_json.write_text(json.dumps({
        "commit": _get_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_util": gpu,
        "results": results,
    }, indent=2))


async def run_functional_gate(args: argparse.Namespace) -> bool:
    """运行功能门禁。"""
    output_root = Path(args.output_root) / "functional_gates"
    model_path = args.model_path

    print("=== 功能门禁: SAVER tier_stress with require-offload-roundtrip ===")
    # SAVER tier_stress
    cmd = [
        sys.executable, "src/runtime/saver_bench.py",
        "--connector-mode", "saver-offload",
        "--workload", "tier_stress",
        "--model", args.model,
        "--model-path", model_path,
        "--context-len", str(C_MID),
        "--max-model-len", str(
            max(args.max_model_len, C_MID + OUT_LONG + args.context_margin)
        ),
        "--gpu-memory-utilization", str(P_MID),
        "--output-len", str(OUT_LONG),
        "--lmcache-cpu-gb", str(args.cpu_gb),
        "--saver-ssd-gb", str(args.ssd_gb),
        "--mlt-mode", args.mlt_mode,
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--require-offload-roundtrip",
        "--port", "18951",
        "--seed", "42",
        "--output-dir", str(output_root / "01-saver-gate"),
    ]
    env = os.environ.copy()
    env["SAVER_LOAD_VERIFY"] = "1"
    env["PYTHONPATH"] = str(_REPO) + ":" + env.get("PYTHONPATH", "")
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    print(f"SAVER gate exit={proc.returncode}")

    # 检查 result
    result = _parse_single_result(output_root / "01-saver-gate" / "single_result.json")
    passed = False
    if result:
        gate = result.get("functional_evidence_gate", {})
        print(f"  passed={gate.get('passed')}")
        for k, v in gate.get("predicates", {}).items():
            print(f"  {k}: {v}")
        passed = proc.returncode == 0 and gate.get("passed") is True
        detected_blocks = result.get("config", {}).get("num_gpu_blocks")
        if passed and args.workload_gpu_blocks is None and detected_blocks:
            args.workload_gpu_blocks = int(detected_blocks)
            print(
                "  后续矩阵统一 workload_gpu_blocks="
                f"{args.workload_gpu_blocks}"
            )
    return passed


def main():
    parser = argparse.ArgumentParser(description="DDL-SAVER 优化前基线实验编排器")
    parser.add_argument("--model", default=MODEL_ID,
                        help="逻辑模型 ID，用于模型几何和结果标识")
    parser.add_argument("--model-path", required=True,
                        help="实际加载的本地模型路径")
    parser.add_argument("--output-root", required=True,
                        help="工件根目录")
    parser.add_argument("--phase", default="all",
                        choices=["functional_gate", "calibration", "matrix",
                                 "expansion", "all"],
                        help="执行阶段（默认 all）")
    parser.add_argument("--cpu-gb", type=float, default=CPU_GB)
    parser.add_argument("--ssd-gb", type=float, default=SSD_GB)
    parser.add_argument("--mlt-mode", choices=["off", "auto", "on"],
                        default=MLT_MODE)
    parser.add_argument("--kv-cache-dtype", default=KV_CACHE_DTYPE)
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--context-margin", type=int, default=256)
    parser.add_argument(
        "--workload-gpu-blocks",
        type=int,
        default=None,
        help="跨 connector 固定的压力 workload GPU block 预算",
    )
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"ERROR: model path not found: {args.model_path}")
        sys.exit(1)

    Path(args.output_root).mkdir(parents=True, exist_ok=True)

    async def _run():
        if args.phase in ("functional_gate", "all"):
            if not await run_functional_gate(args):
                raise RuntimeError("功能门禁失败，停止后续性能、矩阵和扩展测试")
        if args.phase in ("calibration", "all"):
            await run_calibration(args)
        if args.phase in ("matrix", "all"):
            await run_matrix(args)
        if args.phase in ("expansion", "all"):
            await run_expansion_sweep(args)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
