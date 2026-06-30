#!/usr/bin/env python3
"""Safe matrix runner — each config as subprocess, survives sandbox timeout."""
import subprocess, json, sys, time
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "configs/benchmark.yaml").read_text())
MC = CFG["matrix"]
QC = CFG.get("quick", {})
MODES = MC["modes"]
CTXS = MC["context_lens"]
GPUS = MC["gpu_utils"]
OUTS = QC.get("output_lens", MC["output_lens"])
WLS = MC.get("workloads", ["prefix_reuse"])

total = len(MODES) * len(CTXS) * len(GPUS) * len(OUTS) * len(WLS)
results = []
t0 = time.time()

for i, wl in enumerate(WLS):
    for ctx in CTXS:
        for gpu in GPUS:
            for out in OUTS:
                for mode in MODES:
                    n = len(results) + 1
                    label = f"[{n}/{total}] {mode} ctx={ctx} gpu={gpu} out={out}"
                    print(f"{label} ...", flush=True, end=" ")
                    t1 = time.time()
                    cmd = [
                        sys.executable, str(REPO / "src/runtime/saver_bench.py"),
                        "--model", CFG["model"],
                        "--context-len", str(ctx),
                        "--gpu-memory-utilization", str(gpu),
                        "--output-len", str(out),
                        "--connector-mode", mode,
                        "--workload", wl,
                        "--lmcache-cpu-gb", str(CFG.get("cpu_pool_gb", 0.032)),
                        "--port", str(18950 + (n % 40)),
                        "--config", str(REPO / "configs/benchmark.yaml"),
                    ]
                    if CFG.get("model_path"):
                        cmd.extend(["--model-path", str(CFG["model_path"])])
                    if CFG.get("served_model_name"):
                        cmd.extend(["--served-model-name", str(CFG["served_model_name"])])
                    proc = subprocess.run(
                        cmd,
                        capture_output=True, text=True, timeout=300,
                        cwd=str(REPO),
                        env={**__import__('os').environ, "PYTHONPATH": str(REPO)},
                    )
                    elapsed = time.time() - t1
                    if proc.returncode == 0:
                        try:
                            out = proc.stdout
                            # Find the last complete JSON object in stdout
                            brace_start = out.rfind('{"config"')
                            if brace_start >= 0:
                                # Find matching closing brace
                                depth = 0
                                end = brace_start
                                for j in range(brace_start, len(out)):
                                    if out[j] == '{': depth += 1
                                    elif out[j] == '}':
                                        depth -= 1
                                        if depth == 0:
                                            end = j + 1
                                            break
                                d = json.loads(out[brace_start:end])
                            d["_label"] = label
                            results.append(d)
                            ok = d["validation"]["exact_match"]
                            warm = d["metrics"].get("cache_hit_rate_warm", 0)
                            ratio = d["metrics"].get("ttft_ratio", 0)
                            print(f"exact={ok} warm={warm:.2f} ratio={ratio:.2f} ({elapsed:.0f}s)")
                        except Exception:
                            print(f"PARSE FAIL ({elapsed:.0f}s)")
                    else:
                        print(f"FAIL rc={proc.returncode} ({elapsed:.0f}s)")
                    # Flush results
                    (REPO / "experiments/results/matrix_safe_results.json").write_text(
                        json.dumps(results, ensure_ascii=False, indent=2))

total_t = time.time() - t0
ok_count = sum(1 for r in results if r["validation"]["exact_match"])
print(f"\nDONE: {len(results)}/{total} rows, {ok_count} exact_match, {total_t:.0f}s")
print(f"Results: experiments/results/matrix_safe_results.json")
