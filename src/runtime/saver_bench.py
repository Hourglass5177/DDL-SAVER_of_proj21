"""SAVERConnector dedicated benchmark.

Evaluates SAVERConnector performance on the scenario it is designed for:
external KV cache recovery after GPU eviction.

Borrowed techniques:
  - HotMigrate: budget-based GPU pressure, short-answer amplification,
    output correctness validation, automated multi-row matrix
  - 3384: phase-based workloads, warmup→pressure→recovery pattern

Usage::

    # Quick smoke (1 config, low context)
    python src/runtime/saver_bench.py --smoke

    # Single config test
    python src/runtime/saver_bench.py --model Qwen/Qwen3-0.6B \\
        --context-len 2048 --gpu 0.25 --output-len 16

    # Full matrix
    python src/runtime/saver_bench.py --matrix
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.integration.vllm.saver_workload import (
    SAVERWorkload,
    build_prefix_reuse_workload,
)
from src.integration.vllm.metrics import SAVERMetricsCollector


# ═══════════════════════════════════════════════════════════════════
# GPU / model parameter table (replaces hardcoded constants)
# ═══════════════════════════════════════════════════════════════════

_MODEL_BYTES_PER_TOKEN: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-0.6B": {
        "model_mib": 1229,
        "num_layers": 28,
        "num_kv_heads": 8,
        "head_dim": 128,
        "bytes_per_token": 28 * 8 * 128 * 2 * 2,  # layers × heads × dim × KV × fp16
    },
    "Qwen/Qwen3-1.7B": {
        "model_mib": 3482,
        "num_layers": 28,
        "num_kv_heads": 12,
        "head_dim": 128,
        "bytes_per_token": 28 * 12 * 128 * 2 * 2,
    },
}

def _model_params(model_id: str) -> dict:
    for key, params in _MODEL_BYTES_PER_TOKEN.items():
        if key in model_id or model_id in key:
            return params
    import sys
    print(f"[WARNING] unknown model {model_id} — using 0.6B params as fallback", file=sys.stderr)
    return _MODEL_BYTES_PER_TOKEN["Qwen/Qwen3-0.6B"]


def _gpu_mib() -> int:
    """Auto-detect GPU memory size (MiB)."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory // 1024**2
    except Exception:
        pass
    return 8188  # fallback for WSL2 / headless environments


def _fillers_for_config(gpu_util: float, context_len: int, model_id: str) -> int:
    """Compute filler count to fill GPU KV cache leaving 2-block margin.

    Depends on gpu_util, context_len, and model bytes_per_token.
    """
    mp = _model_params(model_id)
    gpu_mib = _gpu_mib()
    gpu_cache_bytes = gpu_util * gpu_mib * 1024 * 1024
    model_bytes = mp["model_mib"] * 1024 * 1024
    kv_cache_bytes = max(0, gpu_cache_bytes - model_bytes)
    available_blocks = int(kv_cache_bytes / mp["bytes_per_token"]) // 16
    filler_blocks = max(1, context_len // 16)
    n = max(1, (available_blocks - 2) // filler_blocks)
    n = min(n, (available_blocks - 2) // filler_blocks)
    return max(1, min(n, 20))


# ═══════════════════════════════════════════════════════════════════
# Server management
# ═══════════════════════════════════════════════════════════════════

def _build_server_cmd(
    model: str,
    port: int,
    max_model_len: int,
    gpu_util: float,
    max_num_seqs: int,
    connector_mode: str,
    lmcache_cpu_gb: float,
    wsl: bool,
    enable_prefix_caching: bool = False,
) -> list[str]:
    """Build vLLM server command with SAVER or baseline connector."""
    served = model.split("/")[-1].lower()

    if wsl:
        cmd = [
            sys.executable, "-m", "src.runtime._vllm_serve_wsl",
            model,
            "--port", str(port),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_util),
            "--enforce-eager",
            "--served-model-name", served,
        ]
    else:
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model,
            "--port", str(port),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_util),
            "--enforce-eager",
            "--enable-prompt-tokens-details",
            "--served-model-name", served,
        ]
    cmd.extend(["--max-num-seqs", str(max_num_seqs)])

    if connector_mode in ("saver", "saver-v2"):
        # SSD enabled by default — this is the full 3-tier system
        cpu_bytes = int(lmcache_cpu_gb * 1024 ** 3)
        connector_name = "SAVERConnectorV2" if connector_mode == "saver-v2" else "SAVERConnector"
        connector_module = (
            "src.integration.vllm.connector_v2"
            if connector_mode == "saver-v2"
            else "src.integration.vllm.connector"
        )
        kv_config = {
            "kv_connector": connector_name,
            "kv_connector_module_path": connector_module,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_capacity_bytes": cpu_bytes,
                "ssd_capacity_bytes": int(cpu_bytes * 2),
                "enable_ssd": True,
            },
        }
    elif connector_mode == "lmcache-cpu":
        kv_config = {
            "kv_connector": "LMCacheConnectorV1Dynamic",
            "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lmcache.local_cpu": True,
                "lmcache.max_local_cpu_size": lmcache_cpu_gb,
                "lmcache.save_decode_cache": True,
                "lmcache.chunk_size": 64,
            },
        }
    elif connector_mode == "apc":
        # vLLM APC only — no external connector
        if enable_prefix_caching:
            cmd.extend(["--enable-prefix-caching"])
        return cmd
    elif connector_mode == "native":
        # Pure vLLM — no external KV, no APC — true zero baseline
        return cmd
    else:
        raise ValueError(f"Unknown connector_mode: {connector_mode}")

    cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    return cmd


def _start_server(args: argparse.Namespace) -> subprocess.Popen:
    cmd = _build_server_cmd(
        model=args.model,
        port=args.port,
        max_model_len=args.max_model_len,
        gpu_util=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        connector_mode=args.connector_mode,
        lmcache_cpu_gb=args.lmcache_cpu_gb,
        wsl=args.wsl,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT)
    env.setdefault("VLLM_HOST_IP", "127.0.0.1")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("NCCL_SOCKET_IFNAME", "lo")
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # required for WSL2 UVA workaround
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, cwd=str(_REPO_ROOT),
    )
    t0 = time.perf_counter()
    startup_detected = False
    while time.perf_counter() - t0 < 180:
        line = proc.stdout.readline()
        if not line:
            rc = proc.poll()
            if rc is not None:
                remaining = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(
                    f"Server exited rc={rc} after {time.perf_counter()-t0:.0f}s. "
                    f"Last output: {remaining[-500:]}"
                )
            continue
        if "Application startup complete" in line:
            startup_detected = True
            print(f"[bench] Server startup log detected ({time.perf_counter()-t0:.0f}s), waiting for HTTP...", flush=True)
            break

    if not startup_detected:
        raise RuntimeError("Server startup timed out — no 'Application startup complete' in 180s")

    # Wait for actual HTTP readiness (health check with retry)
    import urllib.request
    http_ready = False
    retry_deadline = time.perf_counter() + 120  # 2 min max for HTTP
    while time.perf_counter() < retry_deadline:
        try:
            resp = urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
            if resp.status == 200:
                http_ready = True
                break
        except Exception:
            pass
        time.sleep(1)
    if not http_ready:
        raise RuntimeError(f"Server HTTP not ready within 120s after startup log")
    print(f"[bench] Server HTTP ready ({time.perf_counter()-t0:.0f}s)", flush=True)
    return proc


# ═══════════════════════════════════════════════════════════════════
# Request sending (streaming, with TTFT collection)
# ═══════════════════════════════════════════════════════════════════

async def _send_request(
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str,
    max_tokens: int,
    model: str,
) -> dict[str, Any]:
    payload = {
        "model": model, "prompt": prompt,
        "max_tokens": max_tokens, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    ttft = 0.0; e2el = 0.0; tokens: list[str] = []
    cached = 0; ptoks = 0
    t_start = time.perf_counter()
    try:
        async with session.post(f"{base_url}/v1/completions", json=payload) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}"}
            async for line in r.content:
                l = line.decode().strip()
                if not l.startswith("data: "): continue
                d = l[6:]
                if d == "[DONE]": continue
                try:
                    chunk = json.loads(d)
                    choices = chunk.get("choices", [])
                    if choices:
                        text = choices[0].get("text", "")
                        if text:
                            if not tokens: ttft = time.perf_counter() - t_start
                            tokens.append(text)
                    usage = chunk.get("usage")
                    if usage:
                        ptoks = max(ptoks, usage.get("prompt_tokens", 0))
                        det = usage.get("prompt_tokens_details")
                        if det: cached = max(cached, det.get("cached_tokens", 0))
                except json.JSONDecodeError: pass
        e2el = time.perf_counter() - t_start
    except Exception as e:
        return {"error": str(e)}
    return {
        "success": True,
        "ttft_s": round(ttft, 4),
        "e2el_s": round(e2el, 4),
        "output_text": "".join(tokens),
        "output_tokens": len(tokens),
        "prompt_tokens": ptoks,
        "cached_tokens": cached,
    }


# ═══════════════════════════════════════════════════════════════════
# SAVER internal metrics
# ═══════════════════════════════════════════════════════════════════

def _collect_saver_metrics(payload_root: str = "tmp/saver_payload_store") -> dict:
    """Collect SAVER-specific internal metrics from the file payload store."""
    root = Path(payload_root)
    if not root.exists():
        return {"payload_store_exists": False}
    pt_files = list(root.glob("**/*.pt"))
    total_bytes = sum(f.stat().st_size for f in pt_files)
    block_dirs = set()
    for f in pt_files:
        block_dirs.add(f.parent)
    return {
        "payload_store_exists": True,
        "num_pt_files": len(pt_files),
        "total_payload_bytes": total_bytes,
        "total_payload_mb": round(total_bytes / 1024 / 1024, 2),
        "num_block_dirs": len(block_dirs),
    }


# ═══════════════════════════════════════════════════════════════════
# Output correctness validation
# ═══════════════════════════════════════════════════════════════════

def _validate_output(
    *,
    warmup_output: str,
    recovery_output: str,
) -> dict[str, Any]:
    """Compare warmup and recovery outputs for correctness.

    Returns a dict with match status and per-character match details.
    """
    if not warmup_output or not recovery_output:
        return {"match": False, "error": "empty output", "exact_match": False}

    exact = warmup_output == recovery_output
    # Also compute prefix match length for partial-mismatch diagnostics
    prefix_len = 0
    for a, b in zip(warmup_output, recovery_output):
        if a == b: prefix_len += 1
        else: break

    return {
        "match": exact,
        "exact_match": exact,
        "prefix_match_chars": prefix_len,
        "warmup_len": len(warmup_output),
        "recovery_len": len(recovery_output),
        "prefix_match_pct": round(
            prefix_len / max(len(warmup_output), 1) * 100, 1
        ),
        "warmup_hash": hashlib.md5(warmup_output.encode()).hexdigest()[:12],
        "recovery_hash": hashlib.md5(recovery_output.encode()).hexdigest()[:12],
    }


# ═══════════════════════════════════════════════════════════════════
# Benchmark runner
# ═══════════════════════════════════════════════════════════════════

async def _run_workload_phases(
    session: aiohttp.ClientSession,
    base_url: str,
    workload: SAVERWorkload,
    model: str,
    max_tokens: int,
    metrics: SAVERMetricsCollector,
) -> dict[str, Any]:
    """Run all phases of a workload, collecting metrics and validating output."""
    warmup_output = ""
    recovery_output = ""
    all_results: list[dict] = []

    for phase_idx, phase in enumerate(workload.phases):
        if phase.min_delay_s > 0:
            await asyncio.sleep(phase.min_delay_s)

        for req_idx, prompt in enumerate(phase.prompts):
            rid = f"{phase.name}-{req_idx}"
            r = await _send_request(session, base_url, prompt, max_tokens, model)

            if r.get("success"):
                is_warm = (phase.name == "recovery" and phase.validate_output)
                metrics.record_request(
                    rid=rid,
                    prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["output_tokens"],
                    cached_tokens=r["cached_tokens"],
                    ttft_s=r["ttft_s"],
                    e2el_s=r["e2el_s"],
                    is_warm=is_warm,
                )
                if phase.name == "warmup" and phase_idx == 0:
                    warmup_output = r["output_text"]
                if phase.name == "recovery" and phase.validate_output:
                    recovery_output = r["output_text"]
            else:
                metrics.record_request(
                    rid=rid, prompt_tokens=0, completion_tokens=0,
                    cached_tokens=0, ttft_s=0, e2el_s=0, is_warm=False,
                )

            r["rid"] = rid
            r["phase"] = phase.name
            all_results.append(r)

    # Validate output correctness
    validation = {}
    if warmup_output and recovery_output:
        validation = _validate_output(
            warmup_output=warmup_output,
            recovery_output=recovery_output,
        )

    return {
        "num_requests": len(all_results),
        "num_success": sum(1 for r in all_results if r.get("success")),
        "num_errors": sum(1 for r in all_results if not r.get("success")),
        "validation": validation,
        "warmup_output": warmup_output[:200],
        "recovery_output": recovery_output[:200],
    }


async def _run_single_config(args: argparse.Namespace) -> dict[str, Any]:
    """Run a single benchmark configuration."""
    # Build workload
    fillers = _fillers_for_config(
        args.gpu_memory_utilization, args.context_len, args.model
    )
    workload = build_prefix_reuse_workload(
        filler_tokens=args.context_len,
        num_fillers=fillers,
        seed=args.seed,
    )

    # Compute max GPU tokens for context extension metric
    mp = _model_params(args.model)
    gpu_mib = _gpu_mib()
    gpu_cache_bytes = args.gpu_memory_utilization * gpu_mib * 1024 * 1024
    model_bytes = mp["model_mib"] * 1024 * 1024
    kv_cache_bytes = max(0, gpu_cache_bytes - model_bytes)
    max_gpu_tokens = int(kv_cache_bytes / mp["bytes_per_token"]) if kv_cache_bytes > 0 else 4096

    metrics = SAVERMetricsCollector(
        output_dir=f"tmp/saver_bench/{args.model.split('/')[-1]}_{args.context_len}_{args.gpu_memory_utilization}",
        max_gpu_tokens=max_gpu_tokens,
    )

    # Pre-benchmark SAVER metrics
    pre_saver = _collect_saver_metrics()

    model_name = args.model.split("/")[-1].lower()
    async with aiohttp.ClientSession() as session:
        phase_result = await _run_workload_phases(
            session, f"http://127.0.0.1:{args.port}",
            workload, model_name, args.output_len, metrics,
        )

    # Post-benchmark SAVER metrics
    post_saver = _collect_saver_metrics()
    saver_delta = {
        "pt_files_added": post_saver.get("num_pt_files", 0) - pre_saver.get("num_pt_files", 0),
        "payload_mb_added": round(
            post_saver.get("total_payload_mb", 0) - pre_saver.get("total_payload_mb", 0), 2
        ),
    }

    report = metrics.compute()
    metrics.write_report(report)
    metrics.write_samples()

    return {
        "config": {
            "model": args.model,
            "context_len": args.context_len,
            "gpu_util": args.gpu_memory_utilization,
            "output_len": args.output_len,
            "connector_mode": args.connector_mode,
            "num_fillers": fillers,
        },
        "phase": phase_result,
        "metrics": {
            "cache_hit_rate": report.cache_hit_rate,
            "cache_hit_rate_warm": report.cache_hit_rate_warm,
            "avg_ttft_cold_ms": report.avg_ttft_cold_ms,
            "avg_ttft_warm_ms": report.avg_ttft_warm_ms,
            "ttft_ratio": report.avg_ttft_ratio,
            "context_extension_factor": report.context_extension_factor,
            "throughput_tok_s": report.throughput_tok_s,
            "throughput_ratio": report.throughput_ratio,
        },
        "saver": saver_delta,
        "validation": phase_result["validation"],
    }


# ═══════════════════════════════════════════════════════════════════
# Matrix runner
# ═══════════════════════════════════════════════════════════════════

_MATRIX_MODELS = ["Qwen/Qwen3-1.7B"]
_MATRIX_CONTEXT_LENS = [2048, 4096, 8192]
_MATRIX_GPU_UTILS = [0.55, 0.65, 0.75]
_MATRIX_OUTPUT_LENS = [16, 128]
_MATRIX_MODES = ["saver-v2", "lmcache-cpu", "apc", "native"]
# native = pure vLLM, no external KV, no APC — true zero baseline


async def _run_matrix(args: argparse.Namespace) -> None:
    """Run the full benchmark matrix with incremental save and OOM handling."""
    import shutil

    output_dir = getattr(args, 'output_dir', '') or ''
    tag = getattr(args, 'tag', '') or ''
    matrix_dir = Path(output_dir) if output_dir else Path("tmp/saver_bench")
    matrix_dir.mkdir(parents=True, exist_ok=True)
    results_path = matrix_dir / "matrix_results.json"
    progress_path = matrix_dir / "matrix_progress.txt"

    # Resume from previous run if exists
    all_results: list[dict] = []
    completed: set[str] = set()
    if results_path.exists():
        try:
            all_results = json.loads(results_path.read_text())
            for r in all_results:
                key = f"{r['config']['context_len']}|{r['config']['gpu_util']}|{r['config']['output_len']}|{r['config']['connector_mode']}"
                completed.add(key)
            print(f"[matrix] Resuming: {len(all_results)} rows already completed")
        except Exception:
            all_results = []

    def _save():
        results_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))

    def _key(model, clen, gpu_util, olen, mode):
        return f"{clen}|{gpu_util}|{olen}|{mode}"

    total = 0; skipped = 0; errors = 0
    # Respect --quick: only output_len=16
    output_lens = [16] if getattr(args, 'quick', False) else _MATRIX_OUTPUT_LENS

    for model in _MATRIX_MODELS:
        for clen in _MATRIX_CONTEXT_LENS:
            for gpu_util in _MATRIX_GPU_UTILS:
                for olen in output_lens:
                    for mode in _MATRIX_MODES:
                        total += 1
                        k = _key(model, clen, gpu_util, olen, mode)
                        if k in completed:
                            skipped += 1
                            continue

                        # OOM guard: check if KV cache can hold context + fillers
                        mp = _model_params(model)
                        gpu_cache_mib = gpu_util * _gpu_mib()
                        kv_cache_mib = max(0, gpu_cache_mib - mp["model_mib"])
                        kv_cache_bytes = kv_cache_mib * 1024 * 1024
                        available_blocks = int(kv_cache_bytes / mp["bytes_per_token"]) // 16
                        context_blocks = clen // 16
                        # Need at least context + 2 filler blocks
                        if available_blocks < context_blocks + 2:
                            print(f"[matrix] SKIP ctx={clen} gpu={gpu_util} — "
                                  f"need {context_blocks+2} blocks, have {available_blocks}")
                            skipped += 1
                            continue

                        # APC and native modes: pure GPU, no external KV — higher OOM risk
                        if mode in ("apc", "native") and available_blocks < context_blocks * 2:
                            print(f"[matrix] SKIP {mode} ctx={clen} gpu={gpu_util} — "
                                  f"pure GPU needs 2x context blocks")
                            skipped += 1
                            complete_key = _key(model, clen, gpu_util, olen, mode)
                            # Mark as "skipped" in results
                            all_results.append({
                                "config": {"model": model, "context_len": clen,
                                           "gpu_util": gpu_util, "output_len": olen,
                                           "connector_mode": mode, "num_fillers": 0},
                                "phase": {"num_requests": 0, "num_success": 0, "num_errors": 0},
                                "validation": {"match": None, "exact_match": None,
                                               "prefix_match_pct": 0},
                                "metrics": {"cache_hit_rate": 0, "cache_hit_rate_warm": 0,
                                            "avg_ttft_cold_ms": 0, "avg_ttft_warm_ms": 0,
                                            "ttft_ratio": 1.0, "context_extension_factor": 0,
                                            "throughput_tok_s": 0, "throughput_ratio": 1.0},
                                "saver": {"pt_files_added": 0, "payload_mb_added": 0},
                                "skipped": "apc_oom_guard",
                            })
                            _save()
                            continue

                        row_args = argparse.Namespace(
                            model=model, context_len=clen,
                            gpu_memory_utilization=gpu_util, output_len=olen,
                            connector_mode=mode,
                            port=18910 + ((total * 3) % 40),  # spread across 40 ports to avoid TIME_WAIT
                            max_model_len=clen + 512,
                            max_num_seqs=4,
                            lmcache_cpu_gb=2.0,
                            wsl=args.wsl,
                            enable_prefix_caching=(mode == "apc"),
                            seed=42,
                        )
                        row_args.max_model_len = min(row_args.max_model_len, clen + 512)

                        print(f"\n{'='*60}")
                        et = total - skipped
                        print(f"[matrix {et}] {model.split('/')[-1]} "
                              f"ctx={clen} gpu={gpu_util} "
                              f"out={olen} mode={mode}")
                        print(f"{'='*60}")

                        try:
                            proc = _start_server(row_args)
                        except RuntimeError as e:
                            print(f"[matrix] SERVER FAILED: {e}")
                            errors += 1
                            all_results.append({
                                "config": {"model": model, "context_len": clen,
                                           "gpu_util": gpu_util, "output_len": olen,
                                           "connector_mode": mode, "num_fillers": 0},
                                "phase": {"num_requests": 0, "num_success": 0, "num_errors": 1},
                                "error": str(e)[:200], "skipped": "server_start_failed",
                            })
                            _save()
                            # Aggressive GPU cleanup after failure
                            for pid in os.popen("fuser /dev/nvidia* 2>/dev/null").read().split():
                                try: os.kill(int(pid), signal.SIGKILL)
                                except Exception: pass
                            time.sleep(5)
                            continue

                        try:
                            result = await _run_single_config(row_args)
                            # Inject tag if provided
                            if tag:
                                result["tag"] = tag
                            # Dump SAVERMetrics if available
                            try:
                                from src.saver.telemetry.metrics_collector import SAVERMetrics
                                result["saver_internal"] = SAVERMetrics.dump()
                            except Exception:
                                pass
                            all_results.append(result)
                            _save()
                            print(json.dumps({
                                "config": result["config"],
                                "ok": result["phase"]["num_errors"] == 0,
                                "exact_match": result["validation"].get("exact_match"),
                                "ttft_ratio": result["metrics"]["ttft_ratio"],
                                "cache_hit_warm": result["metrics"]["cache_hit_rate_warm"],
                            }, ensure_ascii=False))
                        except Exception as e:
                            print(f"[matrix] RUNTIME ERROR: {e}")
                            errors += 1
                            all_results.append({
                                "config": {"model": model, "context_len": clen,
                                           "gpu_util": gpu_util, "output_len": olen,
                                           "connector_mode": mode, "num_fillers": 0},
                                "error": str(e)[:200], "skipped": "runtime_error",
                            })
                            _save()
                        finally:
                            try: proc.send_signal(signal.SIGTERM)
                            except ProcessLookupError: pass
                            try: proc.wait(timeout=15)
                            except (subprocess.TimeoutExpired, ProcessLookupError): pass
                            if mode in ("saver", "saver-v2"):
                                shutil.rmtree("tmp/saver_payload_store", ignore_errors=True)
                                shutil.rmtree("tmp/saver_ssd", ignore_errors=True)
                            # Aggressive GPU cleanup
                            for pid in os.popen("fuser /dev/nvidia* 2>/dev/null").read().split():
                                try: os.kill(int(pid), signal.SIGKILL)
                                except Exception: pass
                            time.sleep(5)

    _save()
    print(f"\n[matrix] DONE: {len(all_results)} rows "
          f"({total} attempted, {skipped} skipped, {errors} errors)")
    print(f"[matrix] Results: {results_path}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def _parse_args():
    p = argparse.ArgumentParser(description="SAVERConnector dedicated benchmark")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--context-len", type=int, default=2048,
                   help="Filler context length per request (tokens)")
    p.add_argument("--gpu-memory-utilization", "--gpu", type=float, default=0.65,
                   help="GPU memory fraction (lower = more eviction pressure)")
    p.add_argument("--output-len", type=int, default=16,
                   help="Output tokens (16=short-answer amplification)")
    p.add_argument("--connector-mode", default="saver",
                   choices=["saver", "saver-v2", "lmcache-cpu", "apc"])
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-model-len", type=int, default=4608)
    p.add_argument("--lmcache-cpu-gb", type=float, default=2.0,
                   help="LMCache/SAVER CPU pool size in GB (1.7B needs more)")
    p.add_argument("--port", type=int, default=18910)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable-prefix-caching", action="store_true",
                   help="Enable vLLM APC (for baseline mode)")
    p.add_argument("--wsl", action="store_true", help="Enable WSL2 workarounds")
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke: single small config")
    p.add_argument("--matrix", action="store_true",
                   help="Run full benchmark matrix")
    p.add_argument("--quick", action="store_true",
                   help="Quick matrix: only output_len=16 (half runtime)")
    p.add_argument("--tag", type=str, default="",
                   help="Label for this run (e.g. 'baseline-v1', 'mlt-enabled')")
    p.add_argument("--output-dir", type=str, default="",
                   help="Directory for results (default: tmp/saver_bench/)")
    return p.parse_args()


def main():
    args = _parse_args()

    # Auto-detect WSL
    if not args.wsl:
        try:
            import platform
            if "microsoft" in platform.uname().release.lower():
                args.wsl = True
        except Exception:
            pass

    if args.smoke:
        # Override with minimal config for quick testing (1.7B on 8GB)
        args.context_len = 1024
        args.gpu_memory_utilization = 0.65
        args.output_len = 16
        args.max_model_len = 1536

    if args.matrix:
        asyncio.run(_run_matrix(args))
        return

    # Single config run
    proc = _start_server(args)
    try:
        result = asyncio.run(_run_single_config(args))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        try: proc.send_signal(signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=15)
        except (subprocess.TimeoutExpired, ProcessLookupError): pass


if __name__ == "__main__":
    main()
