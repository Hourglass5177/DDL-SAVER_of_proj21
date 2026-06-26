# 复现说明

本文只描述当前主线复现方式。早期模拟器、LMCache策略插件、旧benchmark已归档到`archive/legacy/`。

## 环境

```bash
conda activate proj21-vllm
python --version                    # Python 3.12
python -m pip show vllm lmcache torch
# vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11/CUDA 13
```

WSL2下GPU检查：
```bash
/usr/lib/wsl/lib/nvidia-smi
```

## 测试

当前有效测试集中在`tests/test_saver/`（8个文件，36用例）：

```bash
python -m pytest tests/test_saver -q     # 36 passed
python -m pytest -q                       # 36 passed, 38 warnings
```

测试文件说明：
| 文件 | 覆盖 |
|------|------|
| `test_block_planner.py` | BlockKey生成和content寻址 |
| `test_connector_payload.py` | Connector payload保存/加载/命中 |
| `test_gpu_copy.py` | GPU copy adapter（5种adapter） |
| `test_memory_payload_store.py` | CPU内存payload store |
| `test_multi_layer_roundtrip.py` | multi_layer_kv_transfer CUDA byte-exact验证 |
| `test_runtime_control_plane.py` | catalog/movement/admission/policy |
| `test_storage_payload.py` | GPU/CPU/SSD tier迁移 |

## 真实vLLM smoke

默认v2入口：
```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

最近结果：
- `num_success=12/12`
- `exact_match=true`
- `pt_files_added=0`
- warm TTFT约52ms（BatchedCppCopyAdapter）/ multi_layer_kv_transfer路径等待smoke重跑确认

## 高压benchmark

```bash
# 三级压力场景
python src/runtime/saver_pressure_bench.py --workload tier_stress --wsl

# 极限prefix复用
python src/runtime/saver_pressure_bench.py --workload prefix_bomb --wsl

# 长上下文
python src/runtime/saver_pressure_bench.py --workload long_context --context-len 16384 --wsl
```

## SSD闸门

```bash
python src/runtime/saver_ssd_gate.py
```

## 当前数据面

默认`saver-v2`：
- 保存：direct packed `KV_2LTD` CPU buffer。
- 加载：`multi_layer_kv_transfer`（默认启用）+ `BatchedCppCopyAdapter` fallback。
- 策略：Ghost+FTRL+8-dim在线学习驱逐，强制定期驱逐反馈。
- 可观测：`SAVERMetrics`单例全链路指标。

GPUCopy Adapter体系：

| Adapter | 状态 | warm |
|---------|------|------|
| BatchedCppCopyAdapter (C++ cudaMemcpyAsync) | ✅ 默认fallback | 52ms |
| multi_layer_kv_transfer (LMCache CUDA内核) | ✅ 默认首选 | pending smoke |
| BatchedMemcpyAdapter (ctypes+cudaMemcpyAsync) | ✅ 已修复 | — |
| PinnedStreamCopyAdapter | ✅ | 56ms |
| PerLayerCopyAdapter | ✅ | 72ms |

## 失败排查顺序

1. `register_kv_caches()`收到的layer names和KV cache shape。
2. `save_kv_layer()`的layer name、kv_layer.shape、block id。
3. `build_connector_meta()`生成的metadata。
4. `start_load_kv()`的metadata和实际loaded数量。
5. `CpuTensorPayloadStore.known_layers()`、`stats()`、`load_block_layers()`。
