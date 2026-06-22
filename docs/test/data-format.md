# Benchmark数据格式说明

## 一、输出JSON字段

每次benchmark运行输出一个JSON对象，字段如下：

### 基础信息
```json
{
  "workload": "long-doc-qa",
  "policy": "proj21-hybrid",
  "gpu_util": 0.55,
  "model": "Qwen/Qwen3-1.7B"
}
```

### 请求统计
```json
{
  "num_prompts": 12,
  "num_success": 12,
  "num_errors": 0,
  "error_samples": []
}
```

### 性能指标（比赛核心评分项，30%）
```json
{
  "ttft_mean_ms": 63.8,
  "e2el_mean_ms": 350.2,
  "total_tokens_per_sec": 43.5,
  "cache_hit_rate": 0.644,
  "avg_cached_tokens": 373.3
}
```

### 比赛扩展指标
```json
{
  "avg_access_latency_ms": 0.92,
  "context_extension_factor": 2.15,
  "max_gpu_tokens_est": 5500
}
```
- `avg_access_latency_ms`: 总E2EL / (总prompt_tokens + 总output_tokens)
- `context_extension_factor`: 总处理token / GPU-only最大token数
- `max_gpu_tokens_est`: 当前GPU配置下纯GPU模式的KV cache容量(token)

### 系统开销（比赛评分20%）
```json
{
  "cpu_pct_mean": 12.5,
  "cpu_pct_max": 28.0,
  "rss_peak_mb": 4520.0,
  "rss_delta_mb": 380.0
}
```
- `cpu_pct_mean`: benchmark全程CPU利用率均值（psutil每0.5s采样）
- `cpu_pct_max`: 峰值CPU利用率
- `rss_peak_mb`: 进程RSS峰值(MB)
- `rss_delta_mb`: 峰值RSS - 初始RSS

### 并发/调度信息
```json
{
  "arrival_mode": "burst",
  "concurrency": 2,
  "peak_concurrent": 2
}
```

---

## 二、到达调度模式参数

| 模式 | 参数 | 默认值 | 说明 |
|------|------|--------|------|
| `fixed` | `--request-interval` | 0.1s | 请求间固定间隔 |
| `poisson` | `--arrival-rate` | 3.0 | 指数间隔到达率(请求/秒) |
| `burst` | `--burst-ratio` + `--arrival-rate` | 0.3 + 3.0 | 前N%同时，其余Poisson |
| `burst-idle` | `--burst-size` + `--num-bursts` | — | 交替突发波+空闲期 |
| `all-at-once` | — | — | 全部请求同时到达 |

### 内部实现

```python
def _build_arrival_schedule(prompts, mode, interval, burst_ratio,
                            arrival_rate, burst_size, idle_sec, num_bursts, seed):
    """返回 list[float]: 每个prompt的绝对到达时间(秒)"""
```

到达时间由`_send_concurrent`或`_send_timed`消费，通过`asyncio.sleep(arrival_time - now)`实现。

---

## 三、场景生成参数

### long-doc-qa
```json
{"doc_tokens": 1500, "num_queries": 6, "num_docs": 2}
```
生成 `num_docs × num_queries` 个prompt（默认2×6=12个）。每个文档使用CORPUS不同主题（cid=2 KV Cache, cid=3 Attention, cid=4 LLM Serving）。

### multi-round-chat
```json
{"shared_prompt_tokens": 2000, "history_tokens": 4000, "num_users": 5, "turns": 3}
```
生成 `num_users × turns` 个prompt（默认5×3=15个）。每turn历史递增，不同用户使用不同CORPUS主题。

### agent-tool-call
```json
{"system_tokens": 1024, "tool_desc_tokens": 2048, "num_sessions": 3, "turns": 4}
```
生成 `num_sessions × turns` 个prompt（默认3×4=12个）。工具结果大小递增（128→512 tokens）。

### zipf_stress
当前benchmark工具**未直接支持**此场景——使用long-doc-qa场景并通过调整`--doc-tokens`和`--num-queries`参数模拟Zipf分布的压力特征。如需精确Zipf分布，应使用`proj21_serve_benchmark.py`的chat/agent/zipf/burst场景。

---

## 四、单请求响应格式

`send_request()` 返回的per-request dict：

```json
{
  "success": true,
  "ttft_ms": 63.8,
  "e2el_ms": 350.2,
  "output_tokens": 16,
  "prompt_tokens": 1159,
  "cached_tokens": 256,
  "idx": 0
}
```

- `cached_tokens`: vLLM报告的prompt_tokens_details.cached_tokens（需要`--enable-prompt-tokens-details`）
- `error`: 仅在失败时存在，包含错误描述

---

## 五、配置文件格式

### kv_connector_extra_config（Proj21模式）
```json
{
  "proj21.eviction_policy": "proj21-hybrid",
  "proj21.load_policy": "hybrid-load",
  "proj21.prefetch_policy": "no-prefetch",
  "proj21.min_retrieve_tokens": 0,
  "lmcache.local_cpu": true,
  "lmcache.max_local_cpu_size": 0.5,
  "lmcache.save_decode_cache": true,
  "lmcache.chunk_size": 64
}
```

### kv_connector_extra_config（基线模式）
```json
{
  "lmcache.local_cpu": true,
  "lmcache.max_local_cpu_size": 2.0,
  "lmcache.save_decode_cache": true,
  "lmcache.chunk_size": 64
}
```

---

## 六、结果保存规范

- 文件命名：`bench_{strategy}_{load}_{scenario}_{arrival}_{timestamp}.json`
- 存放位置：`experiments/results/`
- 聚合格式：JSONL（每行一个JSON对象）用于批量分析
- 单次运行：`.json`（pretty-printed）
- .gitignore已忽略大型结果文件
