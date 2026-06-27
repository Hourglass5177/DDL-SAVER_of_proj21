# 030：SAVER-v2内存payload store

日期：2026-06-25

## 背景

029阶段确认`SAVERConnectorV2`可以穿过真实Qwen/vLLM smoke，但仍复用v1文件payload路径，单次smoke新增224个`.pt`文件，说明热路径仍被逐block/layer文件I/O限制。

本阶段先实现v2专用CPU内存payload store，作为数据面替换的第一步。它保持与`FilePayloadStore`相同接口，但在当前单进程vLLM benchmark路径中不写`.pt`文件。后续仍需把底层替换为LMCache-derived MemoryObj/allocator/GPU connector批量路径。

## 本次改动

新增`src/saver/dataplane/memory_payload_store.py`：

- `CpuTensorPayloadStore`使用进程级共享dict保存`storage_key -> layer -> tensor`；
- 支持`set_known_layers()`、`has_complete_block()`、`save_block_layer()`、`load_block_layer()`；
- 支持token id side channel的内存共享；
- 提供`clear_global_state()`便于单元测试隔离；
- 不创建`.pt`文件。

修改`SAVERConnectorV2`：

- v2默认将`_payload_store`替换为`CpuTensorPayloadStore`；
- v1继续使用`FilePayloadStore`，保留跨进程/持久化fallback基线。

新增测试：

```bash
python -m pytest tests/test_saver/test_memory_payload_store.py \
  tests/test_saver/test_connector_payload.py \
  tests/test_saver/test_runtime_control_plane.py -q
```

结果：

```text
11 passed, 20 warnings
```

## 真实smoke

命令：

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18921
```

结果：

```text
num_requests: 12
num_success: 12
num_errors: 0
validation.exact_match: true
avg_ttft_cold_ms: 110.53
avg_ttft_warm_ms: 87.10
ttft_ratio: 0.7880
throughput_tok_s: 1201.36
pt_files_added: 0
payload_mb_added: 0.0
```

对比029阶段同配置文件payload结果：

```text
avg_ttft_cold_ms: 185.37 -> 110.53
avg_ttft_warm_ms: 151.50 -> 87.10
pt_files_added: 224 -> 0
payload_mb_added: 14.55 -> 0.0
```

## 当前边界

这是v2数据面替换的第一步，不是最终LMCache-derived实现：

- 当前store只适用于单进程vLLM benchmark路径；
- 跨进程持久化仍依赖v1文件store；
- 还没有接入LMCache MemoryObj、CPU allocator或GPU connector；
- SSD stage/demote/load仍未进入connector关键路径。

下一步应在该接口下替换底层实现：用LMCache-derived MemoryObj和CPU backend承接tensor对象，用批量GPU connector替换逐block `copy_()`。
