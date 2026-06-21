"""Robust smoke test runner: all 17 eviction strategies, with timeout and GPU cleanup.

Usage:
    python src/runtime/proj21_smoke_runner.py
    python src/runtime/proj21_smoke_runner.py --strategies lru lfu hybrid
    python src/runtime/proj21_smoke_runner.py --timeout 240
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_STRATEGIES = [
    "lru", "lfu", "fifo", "greedy", "clock",
    "shared-aware", "phase-aware", "prefix-chain", "sieve",
    "cost-aware", "hyperbolic", "hybrid", "adaptive-hybrid",
    "completion-aware", "freq-guard", "lru-2", "gdsf",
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
    """Run one strategy smoke test in a subprocess, return result dict."""
    cmd = [
        sys.executable,
        str(_REPO_ROOT / "src" / "runtime" / "proj21_eviction_smoke.py"),
        "--eviction-policy", strategy,
    ]
    env = os.environ.copy()
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # WSL2: prevent UVA error
    env["HF_HUB_OFFLINE"] = "1"  # prevent HF Hub network timeout
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLLM_HOST_IP"] = "127.0.0.1"
    env["GLOO_SOCKET_IFNAME"] = "lo"
    env["NCCL_SOCKET_IFNAME"] = "lo"
    env["PYTHONHASHSEED"] = "0"

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, env=env, cwd=str(_REPO_ROOT),
            capture_output=True, text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - started

        # Parse JSON from stdout (last non-empty line that looks like JSON)
        result = {"strategy": strategy, "elapsed": round(elapsed, 1),
                  "exit_code": proc.returncode}
        for line in reversed(proc.stdout.strip().split("\n")):
            line = line.strip()
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                    result.update(data)
                    break
                except json.JSONDecodeError:
                    continue

        # Check for policy errors in stderr
        if "Unknown cache policy" in proc.stderr:
            result["policy_error"] = True
            result["verdict"] = "FAIL (policy not registered)"
        if proc.returncode != 0:
            result["verdict"] = result.get("verdict", "FAIL (non-zero exit)")

        return result

    except subprocess.TimeoutExpired:
        return {"strategy": strategy, "verdict": "TIMEOUT",
                "elapsed": round(time.perf_counter() - started, 1)}
    except Exception as exc:
        return {"strategy": strategy, "verdict": f"ERROR: {exc}",
                "elapsed": round(time.perf_counter() - started, 1)}


def wait_gpu_clean(target_mib: int = 1000, max_wait: int = 60) -> bool:
    """Wait until GPU memory drops below target, or max_wait seconds."""
    deadline = time.perf_counter() + max_wait
    while time.perf_counter() < deadline:
        mem = gpu_memory_mib()
        if 0 <= mem <= target_mib:
            return True
        time.sleep(2)
    return False


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="proj21 robust smoke test runner")
    p.add_argument("--strategies", nargs="*", default=None,
                   help="Which strategies to test (default: all 17)")
    p.add_argument("--timeout", type=int, default=180,
                   help="Timeout per strategy in seconds")
    p.add_argument("--output-dir", default=str(_REPO_ROOT / "experiments" / "results"))
    args = p.parse_args()

    strategies = args.strategies if args.strategies else ALL_STRATEGIES
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_file = out_dir / f"smoke_summary_{timestamp}.jsonl"

    print(f"proj21 Smoke Runner — {len(strategies)} strategies, timeout={args.timeout}s")
    print(f"Results: {summary_file}")
    print(f"Start: {datetime.now().strftime('%H:%M:%S')}")
    print(f"GPU start: {gpu_memory_mib()} MiB")
    print()

    results = []
    passed = 0
    failed = 0

    for i, s in enumerate(strategies):
        print(f"[{i+1}/{len(strategies)}] {s:20s} ", end="", flush=True)

        # Ensure GPU is clean before starting
        mem_before = gpu_memory_mib()
        if mem_before > 1000:
            print(f"(GPU={mem_before}MiB, waiting cleanup...) ", end="", flush=True)
            wait_gpu_clean(target_mib=1000, max_wait=30)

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

        # Brief cooldown between tests
        time.sleep(2)

    # Final summary
    print()
    print("=" * 60)
    print(f"Done: {passed} PASS, {failed} FAIL, {len(results)} total")
    print(f"End: {datetime.now().strftime('%H:%M:%S')}")
    print(f"Results: {summary_file}")

    # Print comparison table
    print()
    print(f"{'Strategy':20s} {'Speedup':>8s} {'Verdict':>25s} {'Time':>6s}")
    print("-" * 62)
    for r in results:
        s = r.get("strategy", "?")
        sp = r.get("speedup", "-")
        v = str(r.get("verdict", "?"))
        el = r.get("elapsed", 0)
        print(f"{s:20s} {str(sp):>8s} {v:>25s} {str(el)+'s':>6s}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
