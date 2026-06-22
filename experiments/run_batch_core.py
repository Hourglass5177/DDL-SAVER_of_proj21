"""Batch runner for core benchmark matrix (Batch 1: 72 groups).

4 eviction × 3 loading × 3 scenarios × 2 arrival = 72 groups (~2.5h)
"""

from __future__ import annotations

import json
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
    "--gpu-memory-utilization", "0.60",
    "--doc-tokens", "1500",
    "--num-queries", "3",
    "--lmcache-cpu-gb", "0.5",
    "--concurrency", "1",
]

TOTAL = len(EVICTIONS) * len(LOADS) * len(SCENARIOS) * len(ARRIVALS)

# ── Runner ─────────────────────────────────────────────────────────────

def run_one(ev_key: str, load_key: str, scenario: str,
            arrival: str, port: int) -> dict | None:
    """Run a single benchmark configuration. Returns parsed result or None."""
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
        for line in proc.stdout.split("\n"):
            line = line.strip()
            if line.startswith("{") and "ttft_mean_ms" in line:
                return json.loads(line)
        # Try multi-line JSON
        start = proc.stdout.find('{"workload"')
        if start >= 0:
            end = proc.stdout.rfind("}") + 1
            return json.loads(proc.stdout[start:end])
        return None
    except Exception as e:
        return {"error": str(e)}


def kill_server():
    subprocess.run(
        ["pkill", "-9", "-f", "_vllm_serve_wsl"],
        capture_output=True,
    )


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

    for ev_key, ev_name in EVICTIONS:
        for load_key, load_name in LOADS:
            for scenario, scen_name in SCENARIOS:
                for arrival, arr_name in ARRIVALS:
                    count += 1
                    port += 1
                    label = f"{ev_name} | {load_name} | {scen_name} | {arr_name}"
                    print(f"[{count}/{TOTAL}] {label} ...", end=" ", flush=True)

                    kill_server()
                    time.sleep(4)

                    result = run_one(ev_key, load_key, scenario, arrival, port)

                    if result and result.get("num_success", 0) > 0:
                        passed += 1
                        ttft = result.get("ttft_mean_ms", "?")
                        e2el = result.get("e2el_mean_ms", "?")
                        cache = result.get("cache_hit_rate", 0)
                        print(f"OK TTFT={ttft}ms E2EL={e2el}ms cache={cache:.1%}")
                    else:
                        failed += 1
                        err = result.get("error", "no result") if result else "no output"
                        print(f"FAIL ({err[:80]})")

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

    kill_server()
    print()
    print(f"=== Done: {passed} OK / {failed} FAIL / {count} total ===")
    print(f"Results: {summary_file}")


if __name__ == "__main__":
    main()
