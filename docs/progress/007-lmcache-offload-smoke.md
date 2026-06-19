# 007：LMCache CPU/file offload最小实验

- 日期：2026-06-19
- 阶段：Linux真实基线LMCacheConnector验证

## 目标

验证vLLM0.23.0可以通过`LMCacheConnectorV1`把Qwen3-0.6B的共享前缀KVcache保存到LMCache后端，并在后续请求中从CPU或文件后端取回。

本实验不是性能结论，只验证连接路径、后端配置和最小store/retrieve行为。

## 新增入口

- `configs/lmcache_cpu.yaml`：只使用`LocalCPUBackend`。
- `configs/lmcache_file.yaml`：使用`LocalDiskBackend`作为store/retrieve位置。
- `src/runtime/qwen_lmcache_offload_smoke.py`：构造两个共享token前缀的Qwen请求，默认关闭vLLM本地APC，只观察LMCache外部KV命中。
- `scripts/run_qwen_lmcache_offload_smoke.sh`：设置WSL2网络环境变量和`PYTHONHASHSEED=0`后运行脚本。

脚本保留WSL2UVA workaround，并支持`--force-process-exit`。该开关只用于离线smoke，避免LMCache后台线程在JSON输出后继续占用进程；正式服务不应使用这种退出方式。

## CPU offload结果

运行命令：

```bash
./scripts/run_qwen_lmcache_offload_smoke.sh \
  --lmcache-config configs/lmcache_cpu.yaml \
  --shared-prefix-tokens 256 \
  --max-model-len 640 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --enable-log-stats \
  --force-process-exit
```

关键日志：

```text
Created backend: LocalCPUBackend (LocalCPUBackend)
[req_id=0-84d86795] Stored 256 out of total 256 tokens.
Reqid: 1-997c2550, Total tokens 270, Inference Engine computed tokens: 0, LMCache hit tokens: 256, need to load: 256
[req_id=1-997c2550] Retrieved 256 out of 256 required tokens.
```

JSON摘要：

```json
{
  "lmcache_config": "/home/hourglass5177/proj21/configs/lmcache_cpu.yaml",
  "prefix_caching_enabled": false,
  "first_prompt_tokens": 271,
  "second_prompt_tokens": 270,
  "shared_prefix_tokens": 258,
  "estimated_reusable_chunks": 1,
  "first_generate": {
    "num_cached_tokens": 0
  },
  "second_generate": {
    "num_cached_tokens": 256
  }
}
```

结论：CPU后端store/retrieve已跑通。第二个请求从LMCache外部缓存取回256个tokens。

## file offload结果

运行命令：

```bash
./scripts/run_qwen_lmcache_offload_smoke.sh \
  --lmcache-config configs/lmcache_file.yaml \
  --shared-prefix-tokens 256 \
  --max-model-len 640 \
  --max-tokens 1 \
  --between-requests-sleep 5 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --enable-log-stats \
  --force-process-exit
```

关键日志：

```text
Created backend: LocalDiskBackend (LocalDiskBackend)
Local disk cache path: /home/hourglass5177/proj21/tmp/lmcache-file-offload/run-20260619-202721
[req_id=0-bfda43f0] Stored 256 out of total 256 tokens.
Reqid: 1-b073b87b, Total tokens 270, Inference Engine computed tokens: 0, LMCache hit tokens: 256, need to load: 256
[req_id=1-b073b87b] Retrieved 256 out of 256 required tokens.
```

JSON摘要：

```json
{
  "lmcache_config": "/home/hourglass5177/proj21/configs/lmcache_file.yaml",
  "effective_local_disk_path": "/home/hourglass5177/proj21/tmp/lmcache-file-offload/run-20260619-202721",
  "disk_cache": {
    "pt_files": 1,
    "sample": [
      "Qwen-Qwen3-0.6B@1@0@-5461115ba3a4f58e@bfloat16.pt"
    ]
  },
  "between_requests_sleep": 5.0,
  "second_generate": {
    "num_cached_tokens": 256
  }
}
```

结论：file后端store/retrieve已跑通。`LocalDiskBackend`会异步写入文件，两个请求紧挨执行时第二个请求可能先于磁盘索引完成而miss；当前最小验证使用`--between-requests-sleep 5`给写盘留出时间。

## 已知限制

- WSL2下仍使用`--enforce-eager`和UVAworkaround；正式性能实验要在原生Ubuntu或实验室Linux复验。
- 当前验证只使用1个256-tokenLMCachechunk，目的是降低WSL2调试成本；后续正式实验应扩大prefix长度、请求数和并发。
- `--force-log-stats-now`会调用`llm.llm_engine.do_log_stats()`，在当前WSL2+LMCacheConnector组合下可能让进程卡住，默认不使用。
- vLLM内置nativeLMCache适配器当前不可用，会因引用旧模块`lmcache.config`报`ModuleNotFoundError`；本阶段使用LMCache0.4.7包内的latest connector。

## 下一步

进入KV Cache Events验证：启用LMCache/vLLM事件开关，保存一份小型`BlockStored`、`BlockRemoved`和`AllBlocksCleared`样例，并评估这些事件如何对齐模拟器trace schema。
