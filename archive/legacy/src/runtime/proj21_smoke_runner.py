"""Robust smoke test runner for proj21 eviction strategies.

Runs a curated set of 10 representative strategies with long timeouts,
proper WSL2 workarounds, and GPU memory cleanup between tests.

Usage:
    python src/runtime/proj21_smoke_runner.py
    python src/runtime/proj21_smoke_runner.py --strategies lru hybrid
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Representative subset: covers all algorithm families, avoids redundancies
DEFAULT_STRATEGIES = [
    "lru",        # baseline recency
    "lfu",        # baseline frequency
    "fifo",       # baseline insertion order
    "greedy",     # request-aware simple
    "sieve",      # lighter than CLOCK, stronger than LRU
    "cost-aware", # bandwidth-aware cost model
    "hyperbolic", # sampling-based, O(64)
    "phase-aware",# lifecycle + boundary protection
    "hybrid",     # 8-dim weighted scoring
    "adaptive-hybrid", # online EG learning
]


def gpu_memory_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
            timeout=5,
        )
        return int(out.decode().strip().split()[0])
    except Exception:
        return -1


def run_strategy(strategy: str, timeout_sec: int) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(_REPO_ROOT / "src" / "runtime" / "proj21_eviction_smoke.py"),
        "--eviction-policy", strategy,
        "--force-process-exit",
        "--enforce-eager",
        "--disable-async-scheduling",
    ]
    env = os.environ.copy()
    # WSL2 auto-detect
    if "microsoft" in " ".join(os.uname()).lower():
        env.update({
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_HOST_IP": "127.0.0.1",
            "GLOO_SOCKET_IFNAME": "lo",
            "NCCL_SOCKET_IFNAME": "lo",
            "PYTHONHASHSEED": "0",
        })

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, env=env, cwd=str(_REPO_ROOT),
            capture_output=True, text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - started

        result: dict = {"strategy": strategy, "elapsed": round(elapsed, 1),
                        "exit_code": proc.returncode}

        # Parse JSON from last line of stdout
        for line in reversed(proc.stdout.strip().split("\n")):
            line = line.strip()
            if line.startswith("{") and "speedup" in line:
                try:
                    data = json.loads(line)
                    result.update(data)
                    break
                except json.JSONDecodeError:
                    continue

        # Check stderr for known error signatures
        stderr_tail = "\n".join(proc.stderr.split("\n")[-10:])
        if "Unknown cache policy" in stderr_tail:
            result["policy_error"] = True
            result["verdict"] = "FAIL (policy not registered)"
        if "UVA is not available" in stderr_tail:
            result["uva_error"] = True
            result["verdict"] = "FAIL (UVA not available)"
        if "ConnectError" in stderr_tail or "ConnectTimeout" in stderr_tail:
            result["network_error"] = True
            result["verdict"] = "FAIL (network timeout)"
        if proc.returncode != 0:
            if "verdict" not in result:
                result["verdict"] = "FAIL (exit={})".format(proc.returncode)

        return result

    except subprocess.TimeoutExpired:
        return {"strategy": strategy, "verdict": "TIMEOUT",
                "elapsed": round(time.perf_counter() - started, 1)}


def wait_gpu_release(max_wait: int = 30) -> None:
    deadline = time.perf_counter() + max_wait
    while time.perf_counter() < deadline:
        mem = gpu_memory_mib()
        if 0 <= mem <= 1200:
            return
        time.sleep(3)


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="proj21 smoke test runner")
    p.add_argument("--strategies", nargs="*", default=DEFAULT_STRATEGIES)
    p.add_argument("--timeout", type=int, default=300,
                   help="Timeout per strategy in seconds (default 300)")
    p.add_argument("--output-dir", default=str(_REPO_ROOT / "experiments" / "results"))
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_file = out_dir / f"smoke_summary_{timestamp}.jsonl"

    print(f"proj21 Smoke Runner — {len(args.strategies)} strategies, timeout={args.timeout}s")
    print(f"Start: {datetime.now().strftime('%H:%M:%S')}, GPU: {gpu_memory_mib()} MiB")
    print(f"Results: {summary_file}")
    print()

    results = []
    passed = 0
    failed = 0

    for i, s in enumerate(args.strategies):
        prefix = f"[{i+1}/{len(args.strategies)}] {s:20s}"
        print(f"{prefix} ", end="", flush=True)

        wait_gpu_release(max_wait=30)
        result = run_strategy(s, args.timeout)
        results.append(result)

        speedup = result.get("speedup", "-")
        verdict = result.get("verdict", "?")
        elapsed = result.get("elapsed", "?")

        if verdict == "PASS":
            passed += 1
            status = "✅"
        elif "TIMEOUT" in str(verdict):
            failed += 1
            status = "⏰"
        else:
            failed += 1
            status = "❌"

        print(f"{status} speedup={speedup} {verdict} ({elapsed}s)")

        # Write incremental summary
        with open(summary_file, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        time.sleep(2)

    print()
    print("=" * 60)
    print(f"Done: {passed} PASS, {failed} FAIL, {len(results)} total")
    print(f"End: {datetime.now().strftime('%H:%M:%S')}")
    print(f"Results: {summary_file}")
    print()
    print(f"{'Strategy':20s} {'Speedup':>8s} {'Verdict':>30s} {'Time':>6s}")
    print("-" * 67)
    for r in results:
        s = r.get("strategy", "?")
        sp = str(r.get("speedup", "-"))
        v = str(r.get("verdict", "?"))
        el = r.get("elapsed", 0)
        print(f"{s:20s} {sp:>8s} {v:>30s} {str(el)+'s':>6s}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
