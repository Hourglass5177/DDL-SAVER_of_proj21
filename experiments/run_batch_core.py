"""Batch runner for core benchmark matrix (Batch 1: 72 groups).

4 eviction × 3 loading × 3 scenarios × 2 arrival = 72 groups (~2.5h)
"""

from __future__ import annotations

import json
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
    ("burst", "Burst"),
    ("fixed", "Fixed"),
]

# Fixed resource-constrained config
BASE_ARGS = [
    "--model", "Qwen/Qwen3-1.7B",
    "--max-model-len", "4096",
    "--max-tokens", "16",
    "--gpu-memory-utilization", "0.55",
    "--doc-tokens", "1500",
    "--num-queries", "3",
    "--lmcache-cpu-gb", "0.5",
    "--concurrency", "1",
]

TOTAL = len(EVICTIONS) * len(LOADS) * len(SCENARIOS) * len(ARRIVALS)

# ── Runner ─────────────────────────────────────────────────────────────

def run_one(ev_key: str, load_key: str, scenario: str,
            arrival: str, port: int) -> tuple[dict | None, str]:
    """Run a single benchmark. Returns (result, stderr_tail)."""
    cmd = [sys.executable, str(REPO / "src/runtime/proj21_lmcache_bench.py"),
           "--workload", scenario,
           "--policy", ev_key,
           "--load-policy", load_key,
           "--arrival-mode", arrival,
           "--port", str(port)]
    if arrival == "burst":
        cmd.extend(["--burst-ratio", "0.5"])
    cmd.extend(BASE_ARGS)

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=360, cwd=str(REPO),
        )
        stderr_tail = proc.stderr[-300:] if proc.stderr else ""
        out = proc.stdout

        # Try single-line JSON first (compact output)
        for line in out.split("\n"):
            line = line.strip()
            if line.startswith("{") and "ttft_mean_ms" in line:
                return json.loads(line), stderr_tail

        # Try multi-line JSON (indent=2 output)
        # Find the outermost { } block containing "workload"
        start = out.find('"workload"')
        if start >= 0:
            # Search backward for the opening {
            block_start = out.rfind("{", 0, start)
            # Find matching closing } by counting braces
            if block_start >= 0:
                depth = 0
                for i in range(block_start, len(out)):
                    if out[i] == "{":
                        depth += 1
                    elif out[i] == "}":
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(out[block_start:i+1]), stderr_tail
                            except json.JSONDecodeError:
                                break

        return None, stderr_tail
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT (360s)"
    except Exception as e:
        return None, str(e)


def wait_port_free(port: int, timeout: int = 15) -> None:
    """Wait until a port is no longer in use (server cleanup)."""
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.5)
            s.connect(("127.0.0.1", port))
            s.close()
            time.sleep(0.5)  # port still in use
        except (ConnectionRefusedError, OSError):
            return  # port free
    # Force cleanup if port still occupied
    subprocess.run(["pkill", "-9", "-f", f"port.{port}"], capture_output=True)
    time.sleep(2)


def main():
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    summary_file = RESULTS / f"batch1_core_{timestamp}.jsonl"

    count = 0
    passed = 0
    failed = 0
    port = 19500

    print(f"=== proj21 Batch 1 Core Matrix ===")
    print(f"Total: {TOTAL} groups | Results: {summary_file}")
    print(f"Start: {time.strftime('%H:%M:%S')}")
    print()

    # Initial cleanup: kill ALL GPU processes and release memory
    subprocess.run(["pkill", "-9", "-f", "vllm"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "_vllm_serve"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "proj21_lmcache_bench"], capture_output=True)
    time.sleep(3)
    # Aggressive GPU reset: kill any process holding nvidia devices
    subprocess.run("fuser -k /dev/nvidia* 2>/dev/null || true", shell=True)
    time.sleep(5)
    try:
        import torch
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
    except Exception:
        pass

    for ev_key, ev_name in EVICTIONS:
        for load_key, load_name in LOADS:
            for scenario, scen_name in SCENARIOS:
                for arrival, arr_name in ARRIVALS:
                    count += 1
                    port += 1
                    label = f"{ev_name} | {load_name} | {scen_name} | {arr_name}"
                    print(f"[{count}/{TOTAL}] {label} ...", end=" ", flush=True)

                    # Clean GPU between runs
                    subprocess.run(
                        "fuser -k /dev/nvidia* 2>/dev/null || true", shell=True,
                    )
                    time.sleep(4)
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    # Wait for previous port to free up
                    wait_port_free(port - 1)

                    result, stderr_tail = run_one(ev_key, load_key, scenario, arrival, port)

                    if result and result.get("num_success", 0) > 0:
                        passed += 1
                        ttft = result.get("ttft_mean_ms", "?")
                        e2el = result.get("e2el_mean_ms", "?")
                        cache = result.get("cache_hit_rate", 0)
                        print(f"OK TTFT={ttft}ms E2EL={e2el}ms cache={cache:.1%}")
                    else:
                        failed += 1
                        if result and isinstance(result, dict):
                            err = result.get("error", "unknown")[:80]
                        else:
                            err = stderr_tail[:80].replace("\n", " ")
                        print(f"FAIL ({err})")

                    # Append to summary
                    entry = {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "eviction": ev_key, "load": load_key,
                        "scenario": scenario, "arrival": arrival,
                    }
                    if result:
                        entry.update({
                            "ttft_ms": result.get("ttft_mean_ms"),
                            "e2el_ms": result.get("e2el_mean_ms"),
                            "cache_hit_rate": result.get("cache_hit_rate"),
                            "tokens_per_sec": result.get("total_tokens_per_sec"),
                            "context_extension": result.get("context_extension_factor"),
                            "cpu_pct": result.get("cpu_pct_mean"),
                            "rss_delta_mb": result.get("rss_delta_mb"),
                            "num_success": result.get("num_success"),
                        })
                    with open(summary_file, "a") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    subprocess.run(["pkill", "-9", "-f", "_vllm_serve_wsl"], capture_output=True)
    print()
    print(f"=== Done: {passed} OK / {failed} FAIL / {count} total ===")
    print(f"Results: {summary_file}")


if __name__ == "__main__":
    main()
