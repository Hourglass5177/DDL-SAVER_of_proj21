# 031：SAVER-v2内存store审查修复与MemoryObj边界

日期：2026-06-25

## 审查发现

对030阶段`CpuTensorPayloadStore`进行审查后发现两个真实风险：

1. **跨实例complete cache可能陈旧**：scheduler实例如果先调用`has_complete_block()`缓存了False，worker实例保存payload后只会清理worker自己的缓存，scheduler可能继续认为block不完整。
2. **内存store无容量上限**：长时间benchmark会持续保存CPU tensor，可能无界增长并影响系统开销评估。

此外，030阶段虽然绕过了`.pt`文件，但内部仍保存裸`torch.Tensor`，还没有形成后续接LMCache MemoryObj/allocator的稳定边界。

## 修复内容

`src/saver/dataplane/memory_payload_store.py`：

- 新增全局`_version`，`set_known_layers()`、`save_block_layer()`、`set_stored_token_ids()`、`clear_global_state()`会推进版本。
- 每个实例在`has_complete_block()`前检查版本，自动清空陈旧complete cache。
- 新增容量账本：`_capacity_bytes`、`_used_bytes`、per-block size和LRU队列。
- 超过容量时按block粒度驱逐LRU payload，避免无界CPU内存增长。
- payload内部改为优先包装成LMCache `TensorMemoryObj` + `MemoryObjMetadata`，外部接口仍返回tensor。
- LMCache导入失败时fallback到裸tensor，避免环境问题阻断基础测试。

`src/integration/vllm/connector_v2.py`：

- 从`kv_connector_extra_config.cpu_capacity_bytes`读取容量，并传给`CpuTensorPayloadStore`。

新增测试：

- 跨实例负缓存失效；
- LRU容量驱逐；
- MemoryObj包装不影响round trip。

## 验证

```bash
python -m pytest tests/test_saver/test_memory_payload_store.py -q
python -m pytest -q
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18923
```

结果：

```text
memory_payload_store: 4 passed
full pytest: 438 passed, 93 warnings
saver-v2 smoke: 12/12 success, exact_match=true, pt_files_added=0
```

smoke关键指标：

```text
avg_ttft_cold_ms: 108.04
avg_ttft_warm_ms: 85.60
ttft_ratio: 0.7923
throughput_tok_s: 1269.48
pt_files_added: 0
payload_mb_added: 0.0
```

## 当前边界

当前v2数据面已经从“裸tensor进程级dict”推进到“LMCache TensorMemoryObj风格对象 + 容量/LRU控制”。但仍不是最终版本：

- 还没有使用LMCache allocator管理大块CPU内存；
- 还没有接入LMCache/vLLM GPU connector批量copy；
- SSD stage/demote/load还未进入真实connector关键路径；
- memory store仍只覆盖单进程vLLM路径。

下一步应把`CpuTensorPayloadStore`的对象分配从`clone()`切换到LMCache `TensorMemoryAllocator`或`PinMemoryAllocator`，并设计批量load接口，减少`start_load_kv()`中的逐block逐layer`copy_()`。
