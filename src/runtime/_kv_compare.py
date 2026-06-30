"""Run 3-mode comparison: KV cache hit rate + latency + throughput."""
import json, subprocess, sys, os, time

PY = '/root/miniconda3/envs/proj21-vllm/bin/python3'
BENCH = '/root/autodl-tmp/proj21/src/runtime/saver_bench.py'
OUT = 'experiments/results'

tests = [('saver-v2', 1024), ('lmcache-cpu', 1024), ('native', 1024)]
results = {}

for mode, ctx in tests:
    tag = f'final_kv_{mode}_{ctx}'
    print(f'[{mode}] ctx={ctx} ...', flush=True)
    cmd = [PY, BENCH, '--connector-mode', mode, '--workload', 'recency_trap',
           '--context-len', str(ctx), '--gpu-memory-utilization', '0.40',
           '--model', 'Qwen/Qwen3-4B', '--output-dir', OUT, '--tag', tag]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    # Find the JSON block in output
    stdout = proc.stdout
    json_str = None
    depth = 0
    start = None
    for i, ch in enumerate(stdout):
        if ch == '{':
            if start is None:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                json_str = stdout[start:i+1]
                break

    if json_str:
        data = json.loads(json_str)
        m = data.get('metrics', {})
        v = data.get('validation', {})
        results[mode] = dict(
            cache_hit_rate=m.get('cache_hit_rate'),
            cache_hit_rate_warm=m.get('cache_hit_rate_warm'),
            cold_ttft_ms=m.get('avg_ttft_cold_ms'),
            warm_ttft_ms=m.get('avg_ttft_warm_ms'),
            throughput_tok_s=m.get('throughput_tok_s'),
            exact_match=v.get('exact_match'),
        )
        r = results[mode]
        print(f'  hit={r["cache_hit_rate"]:.4f} warm_hit={r["cache_hit_rate_warm"]:.4f} cold={r["cold_ttft_ms"]:.0f}ms warm={r["warm_ttft_ms"]:.0f}ms tput={r["throughput_tok_s"]:.0f} em={r["exact_match"]}', flush=True)
    else:
        print(f'  FAIL: no JSON. stderr tail: {proc.stderr[-300:] if proc.stderr else "none"}', flush=True)
        results[mode] = dict(error='no_json', stderr=proc.stderr[-500:] if proc.stderr else '')

# Summary
print('\n=== KV缓存命中率对比 (recency_trap ctx=1024) ===')
print(f'{"指标":<22} {"SAVER-v2":>12} {"LMCache-cpu":>12} {"Native":>12}')
keys = [
    ('cache_hit_rate', '总缓存命中率'),
    ('cache_hit_rate_warm', '温请求命中率'),
    ('cold_ttft_ms', '冷TTFT(ms)'),
    ('warm_ttft_ms', '温TTFT(ms)'),
    ('throughput_tok_s', '吞吐(tok/s)'),
    ('exact_match', 'exact_match'),
]
for key, label in keys:
    vals = []
    for m in ['saver-v2', 'lmcache-cpu', 'native']:
        v = results.get(m, {}).get(key, '?')
        if isinstance(v, float):
            if 'rate' in key:
                vals.append(f'{v*100:.1f}%')
            elif 'ttft' in key:
                vals.append(f'{v:.0f}ms')
            elif 'tput' in key:
                vals.append(f'{v:.0f}')
            else:
                vals.append(str(v))
        else:
            vals.append(str(v))
    print(f'{label:<22} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}')

path = f'{OUT}/kv_hit_rate_comparison.json'
with open(path, 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f'\nSaved: {path}')
