# 034：SAVER-v2正确性与数据面修复

日期：2026-06-25

## 背景

DeepSeek后续提交引入了PinMemoryAllocator、PinnedStreamCopyAdapter、C++ batch copy、LMCache-derived `multi_layer_kv_transfer`、catalog共享和SSD load path等代码。但审查发现其中一部分仍是实验路径，默认主路径存在正确性风险：

- `request_finished()`把仍可复用的KV对象标为`EVICTED`，破坏后续catalog命中。
- `try_pack_contiguous()`会把逐层payload替换为`_packed`，但默认load路径不识别packed布局。
- Catalog声明class-level锁，但读写方法没有真正加锁。
- SSD movement用逻辑base key入队，而tier ledger实际注册的是`base|layer` key。
- C++/stream copy adapter的dtype/device和wait语义不完整。
- `SAVERLoadingPolicy`测试会被随机exploration翻转，导致全量pytest不稳定。

## 修改

- `SAVERCatalog`所有读写路径加class-level `RLock`，并新增`clear_global_state()`。
- `SAVERConnector.request_finished()`只释放pin和请求级bookkeeping，不再把外部KV对象标为evicted。
- packed payload改为携带layer order和原始shape；`has_complete_block()`、`load_block_layers()`和`load_packed_block()`均能识别packed布局。
- 默认关闭自动pack，新增`enable_packed_payload`配置作为显式opt-in实验路径。
- SSD movement改为逻辑block入队、实际迁移`base|layer`列表，全部layer迁移成功后catalog才进入`SSD_READY`。
- `PinnedStreamCopyAdapter`补齐CPU fallback、dtype/device转换和CUDA guard；`BatchedCppCopyAdapter.wait()`同步底层扩展。
- `SAVERLoadingPolicy`只在成本边界附近做随机探索，强拒绝场景不再被随机翻转。
- 新增回归测试覆盖request finish后复用、packed store、SSD layer迁移、copy adapter和catalog清理。

## 验证

```bash
python -m pytest tests/test_saver/test_memory_payload_store.py \
  tests/test_saver/test_connector_payload.py \
  tests/test_saver/test_runtime_control_plane.py \
  tests/test_saver/test_gpu_copy.py \
  tests/test_policy_saver.py -q
```

结果：`87 passed, 62 warnings`

```bash
python -m pytest -q
```

结果：`448 passed, 93 warnings`

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18925
```

结果：

- `num_success=12/12`
- `exact_match=true`
- `pt_files_added=0`
- `payload_mb_added=0.0`
- `avg_ttft_cold_ms=110.45`
- `avg_ttft_warm_ms=73.40`
- `ttft_ratio=0.665`

## 当前边界

- 默认路径仍是稳定的layered CPU memory payload store + adapter copy，不宣称LMCache `multi_layer_kv_transfer`已经成为默认路径。
- packed payload现在不会破坏完整性和load接口，但默认关闭，后续需要单独CUDA形状测试后再做性能实验。
- C++ batch copy仍是实验adapter，不进入默认benchmark结论。
