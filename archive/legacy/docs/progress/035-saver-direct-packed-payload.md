# 035：SAVER-v2 direct packed payload保存

日期：2026-06-26

## 背景

034阶段把packed payload改成安全追加模式，但`try_pack_contiguous()`仍是完整block保存后再把per-layer tensor拷贝到`KV_2LTD`大buffer。真实路径中这一步发生在`wait_for_save()`，会把28层、多block的CPU拷贝集中到请求收尾阶段，导致明显阻塞。因此本阶段目标是把packed buffer写入前移到每个layer保存时。

## 修改

- `CpuTensorPayloadStore.save_block_layer()`在allocator可用且KV block为4D MHA形状时，直接把当前layer写入同一个`KV_2LTD` packed buffer对应slice。
- packed buffer在全部known layers写齐前不对`load_packed_block()`暴露，避免不完整block被`multi_layer_kv_transfer`加载。
- `load_block_layer()`和`load_block_layers()`可从packed buffer解包，保持per-layer fallback接口不变。
- packed解包返回连续tensor，避免`BatchedCppCopyAdapter`底层`cudaMemcpyAsync`误复制带stride view。
- `CpuTensorPayloadStore.clear_global_state()`同步清理class-level allocator，避免测试或多实例之间泄漏旧allocator状态。
- `SAVERConnectorV2`新增`enable_multi_layer_transfer`实验开关；默认仍使用已验证的`BatchedCppCopyAdapter`。
- `lmcache_derived/gpu_connector.py`复用LMCache的`normalize_kv_and_discover_format()`、`get_block_size()`、`get_head_size()`和`get_num_blocks()`，减少手写格式假设。

## 重要结论

本轮实测否决了把LMCache `multi_layer_kv_transfer`直接设为默认路径：

- 默认打开multi-layer后，真实smoke 12/12请求成功但`exact_match=false`，输出出现乱码。
- 加CUDA同步后仍`exact_match=false`，说明不是异步可见性问题。
- 接入LMCache格式发现后一次smoke卡在服务启动阶段，手动终止后GPU无残留进程。

因此当前正确边界是：

- direct packed保存已完成，消除了`wait_for_save()`里的后处理pack需求。
- 默认load仍走`BatchedCppCopyAdapter`，从packed buffer解包连续CPU tensor后批量DMA回GPU。
- `multi_layer_kv_transfer`保留为显式opt-in实验路径，不能写成默认收益。

## 验证

```bash
python -m pytest tests/test_saver/test_memory_payload_store.py tests/test_saver/test_connector_payload.py -q
```

结果：`15 passed, 33 warnings`

```bash
python -m pytest tests/test_saver -q
```

结果：`33 passed, 33 warnings`

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

结果：

- `num_success=12/12`
- `exact_match=true`
- `pt_files_added=0`
- `payload_mb_added=0.0`
- `avg_ttft_cold_ms=118.95`
- `avg_ttft_warm_ms=71.20`
- `ttft_ratio=0.599`

## 后续

1. 为`multi_layer_kv_transfer`补独立CUDA形状/round-trip测试，不再直接用真实vLLM smoke盲试。
2. 若multi-layer继续不稳定，优先优化direct packed到BatchedCppCopyAdapter的连续解包开销。
3. 重新跑小矩阵，比较direct packed保存前后的默认v2性能。
