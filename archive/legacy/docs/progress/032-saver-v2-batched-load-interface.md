# 032：SAVER-v2块级批量load接口

日期：2026-06-25

## 背景

031阶段把`CpuTensorPayloadStore`推进到LMCache `TensorMemoryObj`风格对象，并修复了跨实例缓存失效和容量/LRU问题。下一步目标是减少`start_load_kv()`中逐block逐layer重复查store的开销，并为后续接LMCache/vLLM GPU connector批量copy提供稳定接口。

## 本次改动

`src/saver/dataplane/memory_payload_store.py`：

- 新增`load_block_layers(storage_key, layer_names, device=None, dtype=None)`。
- 一次查表返回同一block的多个layer tensor，减少每个`(block, layer)`重复查全局store。
- 仍保持单层`load_block_layer()`接口，v1和兼容测试不受影响。

`src/integration/vllm/connector_v2.py`：

- 覆盖`SAVERConnectorV2._load_request_blocks()`。
- v2 load路径改为block-major：每个block调用一次`load_block_layers()`，再逐layer回填KV cache。
- 保留`super()._load_request_blocks()` fallback，若后续store不支持批量接口仍可运行。
- 把dtype/device转换集中到`_copy_to_kv_cache()`，为后续替换为GPU connector批量copy留接口。

`tests/test_saver/`：

- 新增store批量load测试。
- 新增`SAVERConnectorV2`内存payload回填测试，验证v2不写`.pt`文件。

## 验证

```bash
python -m pytest tests/test_saver/test_memory_payload_store.py tests/test_saver/test_connector_payload.py -q
python -m pytest -q
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18924
```

结果：

```text
focused tests: 9 passed, 33 warnings
full pytest: 440 passed, 93 warnings
saver-v2 smoke: 12/12 success, exact_match=true, pt_files_added=0
```

smoke关键指标：

```text
avg_ttft_cold_ms: 111.55
avg_ttft_warm_ms: 72.30
ttft_ratio: 0.6482
throughput_tok_s: 1269.28
pt_files_added: 0
payload_mb_added: 0.0
```

## 当前边界

这一步减少了store查表粒度，并建立了块级批量load接口，但还不是最终GPU批量copy：

- KV cache回填仍然逐layer执行`copy_()`；
- 还没有接入LMCache `TensorMemoryAllocator`/`PinMemoryAllocator`的大块分配；
- 还没有接入LMCache/vLLM GPU connector的真正批量搬运；
- SSD stage/demote/load仍未进入真实connector关键路径。

下一步应优先做二选一：

1. 将`CpuTensorPayloadStore`内部clone改为LMCache allocator分配，减少碎片并让容量控制更接近LMCache CPU backend。
2. 在`_copy_to_kv_cache()`下方引入可替换的GPU copy adapter，先批量收集同block多layercopy，再对接LMCache GPU connector。
