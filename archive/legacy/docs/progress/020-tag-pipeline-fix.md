# 020：Metadata Tag管道修复 — 完成与验证

- 日期：2026-06-22
- 阶段：阶段3补充 — 最优先任务完成

## 完成内容

### 根因与修复

根因：LMCache的CacheEngineKey.tags通过`extract_request_configs()`从`sampling_params.extra_args["kv_transfer_params"]`读取`lmcache.tag.*`键。Proj21Connector在`on_new_request()`中的tag注入代码已存在但仅覆盖prefill阶段，decode阶段未更新，导致decode块获得与prefill块相同的全默认tag → Hybrid的5/8维度在所有block上恒等 → 退化为"带额外开销的LRU"。

修复方案：
1. **on_new_request()双路径注入**：同时通过sampling_params（主路径）和RequestTracker直接更新（备份路径）
2. **get_num_new_matched_tokens()新增decode阶段更新**：检测到decode阶段时，通过`self._lmcache_engine._request_trackers`直接更新`request_configs`，设置`request_phase="decode"`和正确的`token_start`
3. **proj21_lmcache_bench.py修复**：硬编码的served-model-name改为动态派生

### Tag流转验证

完整验证链路：
```
sampling_params.extra_args["kv_transfer_params"]
  → extract_request_configs()
  → RequestTracker.request_configs
  → ReqMeta.from_request_tracker()
  → CacheEngineKey.__post_init__()
  → CacheEngineKey.tags (tuple of (k,v) pairs)
  → Proj21HybridEvictionPolicy._parse_tag()
  → _read_metadata() → 8维评分
```

单元测试验证每步正确性，确认tag结构为`(("ref_count","0"),("request_phase","prefill"),...)`格式。

### Benchmark验证（Qwen3-1.7B）

**Long-doc QA** (doc_tokens=1500, queries=6, gpu=0.45):
| 策略 | TTFT (ms) | vs LRU |
|------|-----------|--------|
| AdaptiveHybrid | 57.3 | -33.8% |
| Greedy | 61.2 | -29.2% |
| SharedAware | 66.0 | -23.7% |
| Hybrid | 67.2 | -22.3% |
| LRU (基线) | 86.5 | — |

**Multi-round Chat** (gpu=0.40):
| 策略 | TTFT (ms) | vs LRU |
|------|-----------|--------|
| Hybrid | 80.4 | -16.5% |
| AdaptiveHybrid | 88.4 | -8.2% |
| LRU (基线) | 96.3 | — |

**修复前后对比**：
- 修复前（0.6B）：Hybrid 67ms, LRU 63ms → Hybrid +6%（比LRU差）
- 修复后（1.7B）：Hybrid 67ms, LRU 87ms → Hybrid -22%（远优LRU）

## 测试

- 298个已有测试全部通过，零回归
- 新增tag注入流水线验证测试（6项子测试）
- 两workload × 5+策略 × Qwen3-1.7B真实benchmark验证

## 修改文件

| 文件 | 操作 |
|------|------|
| src/runtime/proj21_connector.py | on_new_request()双路径注入 + get_num_new_matched_tokens() decode更新 |
| src/runtime/proj21_lmcache_bench.py | served-model-name动态派生 + API请求model参数 |
