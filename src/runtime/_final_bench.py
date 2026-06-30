"""Final benchmark: 3 modes × 3 contexts with fixed cache-hit-rate formula."""
import json, subprocess, sys

PY = '/root/miniconda3/envs/proj21-vllm/bin/python3'
BENCH = '/root/autodl-tmp/proj21/src/runtime/saver_bench.py'

tests = []
for ctx in [1024, 4096, 10240]:
    for mode in ['saver-v2', 'lmcache-cpu', 'native']:
        tests.append((mode, ctx))

results = {}
for i, (mode, ctx) in enumerate(tests):
    tag = f'final_{mode}_{ctx}'
    print(f'\n[{i+1}/{len(tests)}] {mode} ctx={ctx} ...', flush=True)
    cmd = [PY, BENCH, '--connector-mode', mode, '--workload', 'multi_round',
           '--context-len', str(ctx), '--gpu-memory-utilization', '0.40',
           '--model', 'Qwen/Qwen3-4B', '--output-dir', 'experiments/final_result',
           '--tag', tag]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    # Find JSON block in stdout
    stdout = proc.stdout
    depth = 0; start = None; json_str = None
    for j, ch in enumerate(stdout):
        if ch == '{':
            if start is None: start = j
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                json_str = stdout[start:j+1]; break

    if json_str:
        data = json.loads(json_str)
        m = data['metrics']; v = data['validation']
        key = f'{mode}_{ctx}'
        results[key] = dict(
            mode=mode, ctx=ctx,
            cache_hit_rate=m['cache_hit_rate'],
            cache_hit_rate_warm=m['cache_hit_rate_warm'],
            cold_ttft_ms=m['avg_ttft_cold_ms'],
            warm_ttft_ms=m['avg_ttft_warm_ms'],
            throughput_tok_s=m['throughput_tok_s'],
            exact_match=v['exact_match'],
        )
        r = results[key]
        print(f'  hit={r["cache_hit_rate"]:.3f} warm_hit={r["cache_hit_rate_warm"]:.3f} cold={r["cold_ttft_ms"]:.0f}ms warm={r["warm_ttft_ms"]:.0f}ms tput={r["throughput_tok_s"]:.0f} em={r["exact_match"]}', flush=True)
    else:
        print(f'  FAIL', flush=True)
        results[f'{mode}_{ctx}'] = dict(mode=mode, ctx=ctx, error='no_json')

# Summary
print('\n=== 最终数据 ===')
print(f'{"mode":<15} {"ctx":>6} {"hit":>8} {"warm_hit":>8} {"cold":>8} {"warm":>8} {"tput":>8} {"em":>6}')
for key in sorted(results.keys()):
    r = results[key]
    if 'error' in r:
        print(f'{r["mode"]:<15} {r["ctx"]:>6} {"FAIL":>8}')
    else:
        print(f'{r["mode"]:<15} {r["ctx"]:>6} {r["cache_hit_rate"]:>7.3f} {r["cache_hit_rate_warm"]:>7.3f} {r["cold_ttft_ms"]:>7.0f}ms {r["warm_ttft_ms"]:>6.0f}ms {r["throughput_tok_s"]:>7.0f} {str(r["exact_match"]):>6}')

path = 'experiments/final_result/final_summary.json'
import os; os.makedirs('experiments/final_result', exist_ok=True)
with open(path, 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f'\nSaved: {path}')
