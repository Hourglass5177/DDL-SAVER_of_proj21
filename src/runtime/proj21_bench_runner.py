"""Internal batch benchmark runner — uses file output to avoid pipe deadlock."""
import json, os, platform, subprocess, sys, time, tempfile

def _is_wsl() -> bool:
    return "microsoft" in " ".join(platform.uname()).lower()

STRATEGIES = ["lru","lfu","greedy","shared-aware","hybrid","adaptive-hybrid"]
GPUS = [0.25, 0.40]
SCENARIOS = ["chat","agent","burst"]
TIMEOUT = 180

results = []
total = len(STRATEGIES) * len(GPUS) * len(SCENARIOS)
i = 0

for gpu in GPUS:
    for scenario in SCENARIOS:
        for strategy in STRATEGIES:
            i += 1
            label = f"[{i}/{total}] gpu={gpu} {strategy}/{scenario}"
            print(f"{label:50s}", end=" ", flush=True)

            tmpf = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
            tmpf.close()

            cmd = [
                sys.executable,
                "src/runtime/proj21_serve_benchmark.py",
                "--scenario", scenario,
                "--policy", strategy,
                "--gpu-memory-utilization", str(gpu),
                "--max-model-len", "2048",
                "--output", tmpf.name,
            ]
            env = os.environ.copy()
            if _is_wsl():
                env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

            try:
                subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=TIMEOUT)
                with open(tmpf.name) as f:
                    d = json.load(f)
                d["gpu_util"] = gpu
                d["status"] = "OK"
                results.append(d)
                print(f"✅ ttft={d['ttft_mean_ms']}ms e2el={d['e2el_mean_ms']}ms")
            except subprocess.TimeoutExpired:
                results.append({"strategy":strategy,"scenario":scenario,"gpu_util":gpu,"status":"TIMEOUT"})
                print("⏰ timeout")
            except Exception as e:
                results.append({"strategy":strategy,"scenario":scenario,"gpu_util":gpu,"status":"FAIL","error":str(e)[:100]})
                print(f"❌ {str(e)[:50]}")

            os.unlink(tmpf.name)

# Final summary
print("\n" + "="*70)
ok = [r for r in results if r.get("status")=="OK"]
fail = [r for r in results if r.get("status")!="OK"]
print(f"Done: {len(ok)} OK, {len(fail)} FAIL, {len(results)} total")
print(f"Results: experiments/results/bench_matrix.json")
