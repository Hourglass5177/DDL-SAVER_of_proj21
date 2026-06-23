"""Batch runner for benchmark matrix.

E × L × S × A groups. All competition metrics displayed per result.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# ── Matrix definition ──────────────────────────────────────────────────

EVICTIONS = [
    ("proj21-lru",              "LRU"),
    ("proj21-hybrid",           "Hybrid"),
    ("proj21-adaptive-hybrid",  "AdaptiveHybrid"),
    ("proj21-greedy",           "Greedy"),
]

LOADS = [
    ("always-load",     "AlwaysLoad"),
    ("hybrid-load",     "HybridLoad"),
    ("adaptive-load",   "AdaptiveLoad"),
]

SCENARIOS = [
    ("long-doc-qa",       "LongDocQA"),
    ("multi-round-chat",  "MultiChat"),
    ("agent-tool-call",   "AgentTool"),
]

ARRIVALS = [
    ("burst",      "Burst"),
    ("fixed",      "Fixed"),
    ("burst-idle", "BurstIdle"),
]

# External baselines: LMCache default LRU (no Proj21Connector), vLLM APC.
# baseline_mode maps directly to benchmark's --baseline-mode flag.
# These provide a TRUE external reference for all proj21 strategy comparisons.
BASELINES = [
    ("lmcache-cpu", "LMCache-Default"),
]

# Aggressive resource-constrained config
# Batch2: doc=2500(+67%), q=6(12prompts), cpu=0.3GB(-40%), turns=4(+33%)
BASE_ARGS = [
    "--model", "Qwen/Qwen3-1.7B",
    "--max-model-len", "4096",
    "--max-tokens", "16",
    "--gpu-memory-utilization", "0.55",
    "--doc-tokens", "2500",
    "--num-queries", "6",
    "--num-users", "5",
    "--turns", "4",
    "--lmcache-cpu-gb", "0.3",
    "--concurrency", "1",
]

TOTAL = len(EVICTIONS) * len(LOADS) * len(SCENARIOS) * len(ARRIVALS)
BASELINE_TOTAL = len(BASELINES) * len(SCENARIOS) * len(ARRIVALS)

# ── GPU safety ─────────────────────────────────────────────────────────

def _run_cleanup_script(script: str) -> None:
    """Run a shell cleanup command in a SUBPROCESS to avoid killing self."""
    try:
        subprocess.run(
            ["bash", "-c", script],
            capture_output=True, timeout=10,
        )
    except Exception:
        pass


def release_gpu(wsl: bool = False) -> None:
    """Release all GPU memory from previous runs.

    Runs in a SUBPROCESS so that fuser -k doesn't kill the batch runner.
    """
    lines = [
        'pkill -9 -f "vllm.entrypoints.openai" 2>/dev/null || true',
    ]
    if wsl:
        lines.append('pkill -9 -f "_vllm_serve_wsl" 2>/dev/null || true')
    lines += [
        'pkill -9 -f "proj21_lmcache_bench" 2>/dev/null || true',
        'sleep 2',
        '# Release GPU memory from zombie processes',
        'fuser -k /dev/nvidia* 2>/dev/null || true',
        'sleep 3',
    ]
    _run_cleanup_script("\n".join(lines))


def check_gpu_memory(min_free_mb: int = 5000, wsl: bool = False) -> bool:
    """Check if enough GPU memory is free. Returns True if OK."""
    nvidia_smi = "/usr/lib/wsl/lib/nvidia-smi" if wsl else "/usr/bin/nvidia-smi"
    try:
        result = subprocess.run(
            [nvidia_smi,
             "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        free_mb = int(result.stdout.strip())
        return free_mb >= min_free_mb
    except Exception:
        # Fallback: try PyTorch
        try:
            import torch
            if torch.cuda.is_available():
                free = (torch.cuda.get_device_properties(0).total_mem
                        - torch.cuda.memory_allocated()
                        - torch.cuda.memory_reserved()) / 1024**2
                return free >= min_free_mb
        except Exception:
            pass
        return True  # can't check, assume OK


def _health_check(test_port: int = 19999, timeout: int = 120, wsl: bool = False) -> bool:
    """Pre-flight: verify vLLM starts and shuts down cleanly."""
    if wsl:
        cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl",
               "Qwen/Qwen3-1.7B", "--port", str(test_port),
               "--max-model-len", "2048",
               "--gpu-memory-utilization", "0.55",
               "--enforce-eager", "--served-model-name", "healthcheck",
               "--max-num-seqs", "4"]
    else:
        cmd = ["vllm", "serve",
               "Qwen/Qwen3-1.7B", "--port", str(test_port),
               "--max-model-len", "2048",
               "--gpu-memory-utilization", "0.55",
               "--enforce-eager", "--served-model-name", "healthcheck",
               "--max-num-seqs", "4"]
    health_env = {**os.environ, "PYTHONPATH": str(REPO)}
    if wsl:
        health_env.setdefault("VLLM_HOST_IP", "127.0.0.1")
        health_env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        health_env.setdefault("NCCL_SOCKET_IFNAME", "lo")
        health_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=str(REPO),
            env=health_env,
        )
        t0 = time.time()
        ready = False
        while time.time() - t0 < timeout:
            l = proc.stdout.readline()
            if not l:
                continue
            if "Application startup complete" in l:
                ready = True
                break
            if any(w in l.lower() for w in ['traceback', 'fatal', 'oom']):
                break
        if ready:
            # Clean shutdown with SIGTERM (so CUDA memory is properly released)
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            return True
        proc.kill()
        return False
    except Exception:
        return False


def wait_port_free(port: int, timeout: int = 20) -> None:
    """Wait until a port is no longer in use."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.5)
            s.connect(("127.0.0.1", port))
            s.close()
            time.sleep(1.0)
        except (ConnectionRefusedError, OSError):
            return
    # Timeout: try killing whatever's on the port
    _run_cleanup_script(f"fuser -k {port}/tcp 2>/dev/null || true")
    time.sleep(2)


# ── JSON parser ────────────────────────────────────────────────────────

def parse_bench_output(out: str) -> dict | None:
    """Parse benchmark JSON output (handles both compact and indent=2)."""
    if not out:
        return None
    # Try single-line JSON
    for line in out.split("\n"):
        line = line.strip()
        if line.startswith("{") and "ttft_mean_ms" in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    # Try multi-line (brace-counting)
    start = out.find('"workload"')
    if start < 0:
        return None
    block_start = out.rfind("{", 0, start)
    if block_start < 0:
        return None
    depth = 0
    for i in range(block_start, len(out)):
        if out[i] == "{":
            depth += 1
        elif out[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(out[block_start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ── Single benchmark runner ────────────────────────────────────────────

def run_one(ev_key: str, load_key: str, scenario: str,
            arrival: str, port: int, retry: bool = True,
            baseline: bool = False, wsl: bool = False) -> dict | None:
    """Run a single benchmark. Returns parsed result or None."""
    cmd = [sys.executable, str(REPO / "src/runtime/proj21_lmcache_bench.py"),
           "--workload", scenario,
           "--arrival-mode", arrival,
           "--port", str(port)]
    if wsl:
        cmd.append("--wsl")
    if baseline:
        cmd.extend(["--baseline-mode", ev_key])
    else:
        cmd.extend(["--policy", ev_key, "--load-policy", load_key])
    if arrival == "burst":
        cmd.extend(["--burst-ratio", "0.5"])
    cmd.extend(BASE_ARGS)

    for attempt in range(2 if retry else 1):
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=360, cwd=str(REPO),
            )
            result = parse_bench_output(proc.stdout)
            if result and result.get("num_success", 0) > 0:
                return result

            # Check if failure was connection-related (server didn't start)
            err_samples = result.get("error_samples", []) if result else []
            if err_samples and "Connect call failed" in str(err_samples[0]):
                if attempt == 0:
                    # Server didn't start — kill everything, wait, retry
                    release_gpu(wsl=wsl)
                    time.sleep(8)
                    continue
            return result  # non-retryable failure or retry exhausted
        except subprocess.TimeoutExpired:
            if attempt == 0:
                release_gpu(wsl=wsl)
                time.sleep(8)
                continue
            return None
        except Exception:
            return None
    return None


# ── Main ───────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsl", action="store_true",
                    help="Enable WSL2 workarounds (env vars, UVA patch, nvidia-smi path)")
    wsl_args, _ = ap.parse_known_args()
    wsl = wsl_args.wsl

    # ── Pre-flight GPU cleanup ────────────────────────────────────
    print("=== GPU cleanup ...", end=" ", flush=True)
    release_gpu(wsl=wsl)
    time.sleep(2)
    print("done")

    if not check_gpu_memory(min_free_mb=4000, wsl=wsl):
        print("WARNING: GPU free memory < 4GB, may OOM")
        print("Continue? Waiting 10s... (Ctrl+C to abort)")
        time.sleep(10)

    # ── Health check: verify vLLM can start and clean shutdown ──────
    print("=== Health check ...", end=" ", flush=True)
    health_ok = _health_check(wsl=wsl)
    if not health_ok:
        print("FAILED — vLLM server did not start. Check GPU state.")
        if wsl:
            print("Aborting. (Try: WSL restart, then re-run)")
        else:
            print("Aborting. (Check: nvidia-smi, fuser -k /dev/nvidia*, then re-run)")
        sys.exit(1)
    print("OK")

    # ── Setup ─────────────────────────────────────────────────────
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    summary_file = RESULTS / f"batch1_core_{timestamp}.jsonl"

    count = 0; passed = 0; failed = 0
    port = 19500

    print(f"=== proj21 Benchmark Matrix ===")
    print(f"E:{len(EVICTIONS)} L:{len(LOADS)} S:{len(SCENARIOS)} A:{len(ARRIVALS)} = {TOTAL} groups (+{BASELINE_TOTAL} baselines)")
    # Extract config values for display
    doc_val = next((BASE_ARGS[i+1] for i,v in enumerate(BASE_ARGS) if v=='--doc-tokens'), '?')
    q_val = next((BASE_ARGS[i+1] for i,v in enumerate(BASE_ARGS) if v=='--num-queries'), '?')
    cpu_val = next((BASE_ARGS[i+1] for i,v in enumerate(BASE_ARGS) if v=='--lmcache-cpu-gb'), '?')
    gpu_val = next((BASE_ARGS[i+1] for i,v in enumerate(BASE_ARGS) if v=='--gpu-memory-utilization'), '?')
    print(f"Config: model=1.7B gpu={gpu_val} doc={doc_val} q={q_val} cpu={cpu_val}GB")
    print(f"Results: {summary_file}")
    print()

    # ── Step 0: External baselines (no Proj21Connector) ────────────
    baseline_total = len(BASELINES) * len(SCENARIOS) * len(ARRIVALS)
    if BASELINES:
        print(f"--- Baselines ({baseline_total} groups) ---")
        for bl_key, bl_name in BASELINES:
            for scenario, scen_name in SCENARIOS:
                for arrival, arr_name in ARRIVALS:
                    count += 1
                    port += 1
                    label = f"BASELINE {bl_name} | {scen_name} | {arr_name}"
                    print(f"[{count}/{TOTAL + baseline_total}] {label} ...", end=" ", flush=True)

                    wait_port_free(port - 1)
                    time.sleep(2)

                    result = run_one(bl_key, "", scenario, arrival, port, baseline=True, wsl=wsl)

                    if result and result.get("num_success", 0) > 0:
                        passed += 1
                        print(f"OK TTFT={result['ttft_mean_ms']:.0f}ms E2EL={result['e2el_mean_ms']:.0f}ms")
                    else:
                        failed += 1
                        print("FAIL")
                        release_gpu(wsl=wsl)
                        time.sleep(4)

                    entry = {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "eviction": f"__baseline_{bl_key}",
                        "load": "n/a", "scenario": scenario, "arrival": arrival,
                        "status": "OK" if (result and result.get("num_success", 0) > 0) else "FAIL",
                    }
                    if result and result.get("num_success", 0) > 0:
                        entry.update({
                            "ttft_ms": result.get("ttft_mean_ms"),
                            "e2el_ms": result.get("e2el_mean_ms"),
                            "cache_hit_rate": result.get("cache_hit_rate"),
                            "tokens_per_sec": result.get("total_tokens_per_sec"),
                            "context_extension": result.get("context_extension_factor"),
                            "avg_access_latency_ms": result.get("avg_access_latency_ms"),
                            "cpu_pct": result.get("cpu_pct_mean"),
                            "rss_delta_mb": result.get("rss_delta_mb"),
                            "rss_peak_mb": result.get("rss_peak_mb"),
                            "num_success": result.get("num_success"),
                        })
                    with open(summary_file, "a") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print()

    # ── Main matrix ────────────────────────────────────────────────
    for ev_key, ev_name in EVICTIONS:
        for load_key, load_name in LOADS:
            for scenario, scen_name in SCENARIOS:
                for arrival, arr_name in ARRIVALS:
                    count += 1
                    port += 1
                    label = f"{ev_name} | {load_name} | {scen_name} | {arr_name}"
                    print(f"[{count}/{TOTAL}] {label} ...", end=" ", flush=True)

                    # Wait for previous port to be free
                    # (benchmark main() sends SIGTERM, server should exit)
                    wait_port_free(port - 1)
                    # Brief pause to let GPU cool down
                    time.sleep(2)

                    result = run_one(ev_key, load_key, scenario, arrival, port, wsl=wsl)

                    if result and result.get("num_success", 0) > 0:
                        passed += 1
                        ttft = result.get('ttft_mean_ms', 0)
                        e2el = result.get('e2el_mean_ms', 0)
                        cache = result.get('cache_hit_rate', 0)
                        tps = result.get('total_tokens_per_sec', 0)
                        ctx = result.get('context_extension_factor', 0)
                        cpu = result.get('cpu_pct_mean', 0)
                        rss = result.get('rss_delta_mb', 0)
                        ok = result.get('num_success', 0)
                        print(f"OK TTFT={ttft:.0f}ms E2EL={e2el:.0f}ms "
                              f"cache={cache:.1%} tok/s={tps:.0f} "
                              f"CTX={ctx:.1f} CPU={cpu:.0f}% RSS={rss:.0f}MB [{ok}ok]")
                    else:
                        failed += 1
                        err = "no output"
                        if result and isinstance(result, dict):
                            err_samples = result.get("error_samples", [])
                            err = err_samples[0][:70] if err_samples else "all failed"
                        print(f"FAIL ({err})")
                        # On failure, aggressively clean GPU for next run
                        release_gpu(wsl=wsl)
                        time.sleep(4)

                    # Append to summary
                    entry = {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "eviction": ev_key, "load": load_key,
                        "scenario": scenario, "arrival": arrival,
                        "status": "OK" if (result and result.get("num_success", 0) > 0) else "FAIL",
                    }
                    if result and result.get("num_success", 0) > 0:
                        entry.update({
                            "ttft_ms": result.get("ttft_mean_ms"),
                            "e2el_ms": result.get("e2el_mean_ms"),
                            "cache_hit_rate": result.get("cache_hit_rate"),
                            "tokens_per_sec": result.get("total_tokens_per_sec"),
                            "context_extension": result.get("context_extension_factor"),
                            "avg_access_latency_ms": result.get("avg_access_latency_ms"),
                            "cpu_pct": result.get("cpu_pct_mean"),
                            "rss_delta_mb": result.get("rss_delta_mb"),
                            "rss_peak_mb": result.get("rss_peak_mb"),
                            "num_success": result.get("num_success"),
                        })
                    with open(summary_file, "a") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ── Final cleanup ─────────────────────────────────────────────
    release_gpu(wsl=wsl)
    print()
    print(f"=== Done: {passed} OK / {failed} FAIL / {count} total ({TOTAL + BASELINE_TOTAL} expected) ===")
    print(f"Results: {summary_file}")


if __name__ == "__main__":
    main()
# (Patch will be applied on next edit)
