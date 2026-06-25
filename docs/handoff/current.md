# 当前开发交接

最后更新：2026-06-25（SAVER-v2正确性与数据面修复，全量pytest和真实smoke通过）

## 项目状态总览

gzy分支，当前本地领先origin/gzy。SAVERConnector v1已通过真实Qwen3-1.7B + vLLM 0.23.0端到端验证，48配置benchmark矩阵已完成，对比LMCache CPU和vLLM APC两种外部基线。SAVER-v2已完成正确性修复：`python -m pytest -q`为`448 passed, 93 warnings`；真实smoke `python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18925`通过，12/12成功，exact match，`pt_files_added=0`，warm TTFT约73.40ms。

2026-06-25深夜修复DeepSeek后续20个提交引入/暴露的关键风险：`request_finished()`不再把仍可复用的KV对象标成`EVICTED`；`SAVERCatalog` class-level共享状态已真正加锁并支持测试清理；`CpuTensorPayloadStore`的packed布局现在带layer order和原始shape，完整性检查和load接口均能识别，但默认不自动pack；SSD movement改为逻辑block入队、实际迁移`base|layer`列表；GPU copy adapter补齐dtype/device、CPU fallback和wait语义；`SAVERLoadingPolicy`随机探索不再翻转强拒绝场景。详情见`docs/progress/034-saver-v2-correctness-dataplane-repair.md`和`plan/034-saver-v2-correctness-dataplane-repair.md`。

重要边界：C++ batch copy和LMCache-derived `multi_layer_kv_transfer`仍是显式opt-in实验路径，不能写成默认稳定数据面。默认`saver-v2`仍走稳定layered CPU memory payload store + adapter copy路径。

2026-06-25早些时候新增SAVER-native v2控制面骨架：`src/saver/runtime/`现在拥有独立catalog、movement scheduler、admission policy和online policy engine；`SAVERConnector`已挂接runtime保存成功回调，修复了异步保存中临时list计数器无法回写`_eviction_counter`的问题；新增`SAVERConnectorV2`入口和`--connector-mode saver-v2` benchmark选项。该阶段仅是控制面和入口落地，后续已推进到内存payload store、块级load和034正确性修复；高性能LMCache-derived GPU批量路径仍未作为默认路径启用。

同日追加验证：`python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18920`通过，12/12请求成功，warmup/recovery输出exact match，新增224个`.pt`payload文件。结论：v2入口能穿过真实Qwen/vLLM路径；瓶颈仍是v1文件payload热路径。

继续推进后，`SAVERConnectorV2`接入`CpuTensorPayloadStore`，同类smoke在`--port 18921`通过，12/12请求成功，输出exact match，`pt_files_added: 224 -> 0`，`payload_mb_added: 14.55 -> 0.0`。这是v2数据面替换第一步；当前仅覆盖单进程vLLM路径，最终还需要LMCache-derived MemoryObj/allocator/GPU connector批量路径。

审查030阶段后发现并修复两个问题：跨实例complete cache陈旧、内存store无容量上限。`CpuTensorPayloadStore`现在有全局version失效、容量账本、LRU驱逐，并优先把payload包装为LMCache `TensorMemoryObj`。复测`--port 18923`真实smoke通过，12/12成功，exact match，`pt_files_added=0`。

继续推进032阶段：`CpuTensorPayloadStore`新增`load_block_layers()`块级批量接口；`SAVERConnectorV2`覆盖`_load_request_blocks()`，按block-major方式一次取回同一block的多层payload，再逐layer回填KV cache。复测`--port 18924`真实smoke通过，12/12成功，exact match，`pt_files_added=0`，warm TTFT约72.30ms。注意：这只是store查表粒度优化，不是真正GPU connector批量copy。

**SAVER三级存储系统当前处于真实运行状态，可以证明：**
- 请求门控抑制APC → SAVER优先提供外部KV
- 重启后从文件恢复KV → 输出与冷启动完全一致
- 在GPU驱逐压力下warm TTFT为cold的53%（bp=0.55, ctx=4096）

## 已完成

### SAVERConnector真实系统闭环（2026-06-24确认）

| 验证项 | 证据 |
|--------|------|
| 真实Qwen3-1.7B + vLLM 0.23.0运行 | 多次完整smoke+benchmark |
| save_kv_layer保存完整block | 224 .pt文件（8块×28层） |
| get_num_new_matched_tokens正命中 | External prefix cache hit 46% |
| build_connector_meta传递load计划 | stored_token_ids正确 |
| start_load_kv回填KV cache | APC清空后重启，输出完全一致 |
| HTTP 200，输出正确 | 多次验证 |

### 请求门控（scheduler_patch.py）

Monkey-patch vLLM scheduler，让connector在APC之前被查询。已验证有效（APC hit rate从正常值降为0%，External hit rate从0%升为46%）。

### Async保存（async_saver.py）

后台线程池将torch.save+manifest更新移出attention前向传播。预期cold TTFT降低~50%。

### 48配置benchmark矩阵

Qwen3-1.7B, ctx=1024/2048/4096, gpu=0.55/0.65/0.75, 短/长答案, 3种模式对比。

```
SAVER (CPU+SSD): ttft_ratio=0.531, warm=151ms, cold=319ms
LMCache CPU:     ttft_ratio=0.345, warm=50ms,  cold=177ms
vLLM APC:        ttft_ratio=0.544, warm=54ms,  cold=127ms
```

SAVER最佳场景：ctx=4096 bp=0.55 → ttft_ratio=0.284

### P0/P1/P2代码修复

8文件，+259/-66行（见progress/027）。

## 关键目录

| 目录 | 作用 |
|------|------|
| `src/saver/` | 自有三级存储系统核心 |
| `src/saver/runtime/` | SAVER-native v2控制面：catalog、movement、admission、policy |
| `src/saver/dataplane/` | v2数据面：当前有内存payload store和后续LMCache-derived适配边界 |
| `src/integration/vllm/` | vLLM Connector适配层（connector, payload_store, block_planner, async_saver, scheduler_patch, metrics, saver_workload） |
| `src/policy/` | LMCache策略兼容层，保留作外部基线 |
| `src/runtime/` | benchmark（saver_bench.py, saver_analyse.py），SSD闸门，旧LMCache工具 |
| `tests/test_saver/` | 三级存储核心测试（12个） |

## 待办

### 🔴 最优先
1. 将`CpuTensorPayloadStore`的分配从`clone()`切到LMCache `TensorMemoryAllocator`或`PinMemoryAllocator`
2. 在`SAVERConnectorV2._copy_to_kv_cache()`下接入可替换GPU copy adapter，再逐步替换为LMCache/vLLM GPU connector批量copy
3. 重新跑小矩阵benchmark验证v2内存数据面收益和控制面开销
4. SSD层端到端loading验证（当前仅CPU层在connector中活跃）
5. 完整对比报告（SAVER vs LMCache vs APC四项比赛指标）

### 🟡 重要
4. 系统开销分析文档
5. 消融实验（gate off, FTRL off, SSD off）
6. 比赛PPT和演示视频

### 🟢 增强
7. 安全tensor格式（weights_only/safetensors）
8. NUMA感知CPU分配
9. 多GPU支持

## 常用命令

```bash
# 测试
python -m pytest tests/test_saver -q
python -m pytest -q

# v2控制面聚焦测试
python -m pytest tests/test_saver/test_runtime_control_plane.py -q

# v2数据面聚焦测试
python -m pytest tests/test_saver/test_memory_payload_store.py tests/test_saver/test_connector_payload.py -q

# Benchmark smoke
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18924

# SAVER-native v2 connector入口
python src/runtime/proj21_lmcache_bench.py \
    --connector-mode saver-v2 \
    --workload long-doc-qa \
    --model Qwen/Qwen3-1.7B \
    --gpu 0.55

# 单配置测试
python src/runtime/saver_bench.py --model Qwen/Qwen3-1.7B \
    --context-len 2048 --gpu 0.55 --output-len 16

# 完整矩阵
python src/runtime/saver_bench.py --matrix

# 分析结果
python src/runtime/saver_analyse.py tmp/saver_bench/matrix_results.json
```
