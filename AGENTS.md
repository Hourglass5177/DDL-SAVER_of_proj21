# proj21 项目说明

## 启动检查

每次在Codex App或Codex CLI中开始新会话时，按以下顺序执行：

1. 运行`git status --short --branch`，确认分支和本地改动。
2. 阅读`docs/handoff/current.md`，了解当前进度、阻塞和下一步。
3. 阅读`docs/development-plan.md`、`docs/design.md`和`docs/reproduction.md`。
4. 涉及比赛要求时，阅读`docs/contest/`下文件名含"重要"的材料。
5. 修改前检查现有实现，不重复创建已经存在的模块。

## 项目背景

本仓库用于参加2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道，赛题为proj21：面向AI推理负载的异构存储管理系统优化。

核心方向：构建GPU-CPU-磁盘三级异构存储系统，管理KV Cache的驱逐、加载和预取。SAVER算法是核心策略引擎。

### 当前架构（2026-06-30）

```
src/saver/           — 自有三级存储系统核心 (storage/engine/scoring/runtime/dataplane)
src/integration/     — vLLM框架适配层 (connector v1/v2, payload, async, gating, metrics)
src/policy/          — LMCache策略兼容层（保留）
src/runtime/         — Benchmark和工具 (saver_bench, saver_analyse, saver_ssd_gate)
src/simulator/       — 模拟器（策略试验台）
```

### 技术栈

Python(控制面) + C++(batch_copy_cuda.cpp, JIT编译) + CUDA(cudaMemcpyAsync DMA)
**87** test_saver tests passed, **19** bugs fixed (BUG 1-19)
Ghost+FTRL 闭环已激活但被保护压制，MLT kernel 已知 CUDA error 自动 fallback unpack

### 未解决核心问题

**Ghost+FTRL 学习环路恢复**:
- 当前 protection_steps=8 + 分级保护压制了所有逐出 → ghost=0
- 需调低保护窗口或提高 force_eviction_ratio 重新激活学习
- 低 GPU（<0.45）已退化为 LRU 确定性逐出（BUG 19 Fix 2C）

### 关键文件速查

| 文件 | 行 | 作用 |
|------|-----|------|
| `src/integration/vllm/connector.py` | ~820 | SAVERConnector (v1/v2基类, BUG 19 fixes) |
| `src/integration/vllm/connector_v2.py` | ~320 | SAVERConnectorV2 (MLT+unpack双路径) |
| `src/saver/dataplane/gpu_copy.py` | 387 | 5种GPU copy adapter |
| `src/saver/dataplane/batch_copy_cuda.cpp` | 39 | C++ CUDA扩展 (独立stream) |
| `src/saver/dataplane/memory_payload_store.py` | ~671 | 内存KV store (packed+per-layer) |
| `src/saver/dataplane/lmcache_derived/gpu_connector.py` | ~223 | LMCache multi_layer_kv_transfer封装 (event-based) |
| `src/saver/engine/coordinator.py` | ~195 | 协调器 (分级保护+LRU退化) |
| `src/saver/engine/eviction.py` | ~121 | Ghost+FTRL驱逐引擎 |
| `src/saver/runtime/catalog.py` | 275 | KV catalog (class-level共享) |
| `src/saver/runtime/runtime.py` | 144 | v2控制面facade |
| `src/saver/scoring/ftrl_learner.py` | ~55 | FTRL在线学习 (prefix权重优化) |
| `src/runtime/saver_bench.py` | 1264 | Benchmark矩阵 |
| `experiments/BENCHMARK_PITFALLS.md` | — | 19 bugs完整记录 |

## 当前分工

- 高致远：三级存储系统、vLLM集成、SAVER算法、benchmark
- 李金轩：加载策略、预取策略、跨策略协调、压缩真实系统
- 沈茜琳：压缩/稀疏化、工作负载、图表

## 工作原则

- 不修改vLLM源码，优先通过Connector接口（KVConnectorBase_V1）
- commit使用`feat:`/`fix:`/`test:`/`docs:`前缀，**禁止Co-Authored-By或AI/Claude字样**
- 中文思考和回复，中西文间不加空格
- 每次重大修改后更新AI使用记录、进度文档、交接文档
- Git密码：toomanyDDLs555（gitlab.eduxiji.net, HTTPS）

## 环境原则

- 日常开发调试在WSL2(RTX 4060 Laptop 8GB)完成
- 正式基线benchmark在AutoDL云电脑(RTX 4090 24GB + 90GB RAM, 原生Linux)完成
- WSL2 GPU内存泄漏：多次vLLM启动后需重启WSL
- nvidia-smi路径：WSL2用`/usr/lib/wsl/lib/nvidia-smi`，AutoDL原生Linux用`nvidia-smi`

## 易错速查

- PinMemoryAllocator `is_pinned()`返回False是正常的（PyTorch不知道底层cudaHostAlloc），实际DMA可用
- GPUKVFormat用值2（NL_X_NB_TWO_BS_NH_HS），不是值1
- `batched_memcpy`不可用（LMCache 0.4.7 SIGSEGV bug，仅CPU指针可用）
- **MLT kernel 已启用**：load 优先用 `_load_packed_blocks_mlt`（multi_layer_kv_transfer），fallback unpack
- **packed payload 已启用**：`_enable_packed_payload=True` 默认，`_save_direct_packed_layer` 逐层写入 packed buffer
- **Packed buffer 层序**：save 端 `sorted()` 字母序，load 端必须同样 sorted 查找（BUG 14）
- **GPU stream**：专用流 + CUDA Event 非阻塞序（BUG 16），避免 `synchronize()` 阻塞 CPU
- `request_finished`只释放pin和bookkeeping，不标EVICTED
- `.pin_memory()`对PinMemoryAllocator tensor是浪费（已经是cudaHostAlloc）
- `CpuTensorPayloadStore` class-level shared state，跨实例共享
- vLLM V1 scheduler和worker是不同connector实例，GhostTracker/FTRLLearner通过class-level共享
- 测试前确保 `fuser -k /dev/nvidia*` 清GPU残留进程
- **Admission gate**：单进程模式 (VLLM_ENABLE_V1_MULTIPROCESSING=0) 下 role=WORKER，需显式 `_single_process` 检查启用
- **save_kv_layer 每次前向传播每层调用**：vLLM `@maybe_transfer_kv_layer` 装饰器对 warm recovery 请求也调用 save，务必在 `_stored_block_keys` 中检查跳过
- **`.cpu()` 隐式 GPU 同步**：`kv_layer[bid].detach().cpu().contiguous()` 触发 GPU 同步，避免在模型前向中逐 block 调用。Warm请求的block已在store中直接跳过
- **分级保护**：coordinator 按 token_start 分级（prefix<256: 3×, body<1024: 2×, decode: 1× protection_steps）
- **低 GPU 退化 LRU**：gpu_memory_utilization<0.45 时 `_use_lru_eviction=True`，确定性 LRU 替代 Ghost+FTRL
- **`_skip_save_request_ids`**：start_load_kv 检测全缓存请求，save_kv_layer 整个跳过
- **`_dirty_pack_keys`**：只 pack 新 block，避免 O(n²) 遍历全部 `_stored_block_keys`
