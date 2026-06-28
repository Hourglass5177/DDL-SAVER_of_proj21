# Benchmark 踩坑记录

记录 AutoDL RTX 4090 24GB + 90GB RAM 原生Linux 环境下 DDL-SAVER benchmark 测试中遇到的所有问题和修复。

## 环境

- GPU: NVIDIA GeForce RTX 4090 24GB
- Driver: 580.82.07, CUDA 13.0
- vLLM: 0.23.0
- 用户: coder (非root)
- 模型: Qwen3-4B (8GB, 主力), Qwen3-1.7B (3.5GB, 基线)

---

## 1. HF 缓存权限问题

**症状**: vLLM 服务器启动时 `PermissionError: /root/autodl-tmp/huggingface/hub`

**根因**: HuggingFace 模型首次由 root 用户下载到 `/root/autodl-tmp/huggingface/hub/`（默认路径），当前用户 coder 无写权限。后续即使是读操作，huggingface_hub 库也会尝试创建 lock 文件。

**修复**: 
- 将 `HF_HOME` 指向 repo 内的 `.hf_cache/` 目录（coder有完全权限）
- `saver_bench.py` 的 `_start_server` 函数中自动设置 `env["HF_HOME"] = str(_REPO_ROOT / ".hf_cache")`
- **教训**: 不要依赖系统默认 HF 路径。手动启动 vLLM 时必须显式设置 `HF_HOME` 或使用 `saver_bench.py` 封装

---

## 2. HuggingFace 网络不可达

**症状**: vLLM 服务器启动时 `Error retrieving file list: [Errno 99] Cannot assign requested address`

**根因**: AutoDL 云电脑无法直连 huggingface.co。

**修复**: 设置 `HF_ENDPOINT=https://hf-mirror.com` 使用 hf-mirror.com 镜像站

---

## 3. Qwen3-8B (16GB) 在 24GB GPU 上 OOM

**症状**: `ValueError: No memory remaining for KV cache. Consider decreasing gpu_memory_utilization...`

**根因**: Qwen3-8B FP16 占用 16GB + vLLM V1 内部开销 (CUDA context, workspace) ≈ 额外 1.5-2GB，即使 gpu_memory_utilization=0.95 也只有 22.8GB 可用，KV cache 空间为 0。

**修复**: 
- 删除 Qwen3-8B（释放 16GB 磁盘空间）
- 改用 Qwen3-4B (8GB)，通过降低 gpu_memory_utilization 制造等效驱逐压力
- 4B 在 gpu=0.35 时 KV 空间仅 4,660 tokens（等同于 8B 在更大 GPU 上的压力水平）
- **教训**: 不要假设模型参数量的简单计算足够。vLLM V1 有额外 ~2GB 开销，必须在规划 GPU 利用率时考虑

---

## 4. GPU 显存僵尸进程 (VLLM::EngineCore)

**症状**: 
- `nvidia-smi` 显示 GPU 显存被占用但无进程列表
- 或 `VLLM::EngineCore` 进程存活但父进程 (API server) 已死
- benchmark 矩阵连续运行时 `Server exited rc=-9` (被 SIGKILL)

**根因**: vLLM 的 multiprocessing worker (`VLLM::EngineCore`) 在父进程被 SIGKILL 后不会自动退出。GPU 显存被 CUDA driver 保留。`pgrep -f "vllm.entrypoints"` 不会匹配 `VLLM::EngineCore` 进程名。

**修复**:
1. `_cleanup_gpu()` 函数增加 kill pattern: `"VLLM::EngineCore"` 和 `"multiprocessing.resource_tracker"`
2. 增加 `fuser -k /dev/nvidia*` 作为兜底
3. 每次 cleanup 后 sleep 3-5s 等待 CUDA driver 异步释放显存
4. **教训**: `VLLM::EngineCore` 是独立的 multiprocessing 进程，必须单独 kill。同一次 `nvidia-smi` 输出中的 "Processes" 列表才是真正占用显存的进程

---

## 5. Benchmark 矩阵中不要手动 kill 进程

**症状**: 矩阵连续多配置全部 `rc=-9` (SIGKILL)

**根因**: 在 benchmark 运行时手动执行 `pkill -f "vllm"` 或 `fuser -k /dev/nvidia*` 会杀死矩阵刚启动的 server 进程。

**修复**: 
- 让 benchmark 矩阵自己管理进程生命周期（`_cleanup_gpu()` + `finally` 清理）
- 只在 benchmark 完全停止后手动清理 GPU
- **教训**: 矩阵循环中的 `proc.send_signal(SIGTERM)` + `_cleanup_gpu()` 已经足够，不要额外干预

---

## 6. UnboundLocalError: proc 未赋值

**症状**: `UnboundLocalError: cannot access local variable 'proc' where it is not associated with a value`

**根因**: `_start_server()` 抛出非 `RuntimeError` 的异常（如 `OSError`）时，`proc` 变量从未赋值。后续 `finally` 块中引用 `proc.send_signal()` 导致崩溃。

**修复**:
1. 在外层 try 前初始化 `proc = None`
2. `except RuntimeError` 改为 `except Exception` 捕获所有异常
3. `finally` 块中加 `if proc is not None` 检查
4. **教训**: `subprocess.Popen` 可能抛出多种异常（`FileNotFoundError`, `OSError`, `PermissionError`），不能只 catch `RuntimeError`

---

## 7. multi_layer_kv_transfer CUDA kernel hang (CUDA 13.0 + r580)

**症状**: vLLM 服务器在第二个请求时永远挂起（无HTTP响应、无错误日志），`nvidia-smi` 显示 GPU 利用率 0%

**根因**: LMCache 的 `multi_layer_kv_transfer` CUDA kernel 在 CUDA 13.0 + driver 580.82.07 组合下挂死。该 kernel 在 WSL2 (WDDM driver) 上有已知问题，但在原生 Linux (CUDA 13.0) 上也触发了。怀疑是 vLLM V1 engine 的 CUDA stream 与 kernel 的 dedicated stream 之间存在隐式同步问题。

**修复**: 在 `_load_request_blocks` 中始终使用 `_load_packed_blocks_unpack` + `BatchedCppCopyAdapter` 路径，不再调用 `_load_packed_blocks_mlt`。BatchedCppCopyAdapter 使用独立 CUDA stream 的 `cudaMemcpyAsync`，性能等同但无并发风险。

**教训**: 
- CUDA kernel 兼容性测试必须在目标驱动/CUDA版本上进行
- dedicated CUDA stream 不能防止所有 hang — 如果 driver 有 bug，即使独立 stream 也会阻塞
- 始终保留 fallback 路径（如 BatchedCppCopyAdapter）

---

## 8. PinMemoryAllocator 内存损坏（clone地址注入）

**症状**: 不定时 CUDA 错误、segfault 或数据损坏

**根因**: `_free_if_allocator_backed()` 和 `_free_any()` 函数在处理 clone()-backed 的 `TensorMemoryObj` 时，fall through 到 `PinMemoryAllocator.free(payload)` 调用。clone() 创建的 tensor 地址在常规 Python 堆上（非 pinned memory pool），该地址被注入 PinMemoryAllocator 的 `AddressManager` free list 后，后续 `allocate()` 可能返回重叠地址，导致数据损坏。

**修复**:
1. `_free_if_allocator_backed`: 删除 class-level allocator fallback，只通过 `payload.parent_allocator.free()` 释放
2. `_free_any`: class-level allocator fallback 前添加所有权检查 `getattr(payload, "parent_allocator", None) is class_allocator`
3. **教训**: clone() 和 PinMemoryAllocator 分配的内存在释放路径上必须严格区分

---

## 9. `_load_packed_blocks_unpack` 死代码 Phase 2

**症状**: `NameError: name 'load_contiguous_to_gpu' is not defined` — 导致第二个请求 HTTP 500

**根因**: Phase 1 解包 packed blocks 并传输后，Phase 2 是从 `_load_packed_blocks_mlt` 复制来的代码但缺少 `load_contiguous_to_gpu` 的 import。第二个请求找到 packed blocks → Phase 1 成功 → Phase 2 `NameError`。

**修复**: 删除 Phase 2 全部代码，仅保留 Phase 1 的 `BatchedCppCopyAdapter` 传输 + GPU sync。

---

## 10. `_save_direct_packed_layer` Fallback 销毁已保存数据

**症状**: 部分 block 的 layer 在加载时缺失（不完全块）

**根因**: Fallback 路径无条件 `pop("_packed")` 并 `_free_any` 销毁 packed buffer。如果 `_save_direct_packed_layer` 成功为部分 layer 写入 packed buffer 后对新 layer 失败，fallback 会销毁整块 packed buffer，丢失已保存的 layer。

**修复**: 删除 fallback 路径中的 `pop("_packed")` 块。保留 packed buffer，新 layer 作为 per-layer entry 存到旁边。

---

## 11. `_enable_packed_payload` 默认值不一致

**症状**: `_save_direct_packed_layer` 与 `try_pack_contiguous` 行为不一致

**根因**: 前者无条件运行（只要有 PinMemoryAllocator），后者受 `config.enable_packed_payload` 管控

**修复**: 
- `CpuTensorPayloadStore` 新增类变量 `_enable_packed_payload = True`
- `save_block_layer` 中添加门控检查
- `clear_global_state()` 重置为 `True`

---

## 总结：跑 benchmark 前检查清单

1. `nvidia-smi | grep MiB` — 确认 GPU 0MiB 占用（无僵尸进程）
2. `ps aux | grep VLLM::EngineCore` — 确认无残留 multiprocessing worker
3. `HF_ENDPOINT=https://hf-mirror.com` — 设置 HF 镜像
4. `HF_HOME` 指向 coder 可写的 `.hf_cache/` 目录
5. `python -m pytest tests/test_saver -q` — 85 passed
6. 预先 `rm -f tmp/saver_bench/matrix_results.json` — 清空旧结果
7. 启动 benchmark 后，**不要再手动 kill 任何进程**
