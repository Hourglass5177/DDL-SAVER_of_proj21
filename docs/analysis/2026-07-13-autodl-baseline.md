# DDL-SAVER AutoDL 正式基线测试报告

日期：2026-07-13

测试 Agent：Claude Code（DeepSeek 内核），单 Agent 执行，无独立双模型复核

## 1. 执行摘要

本次在 AutoDL 原生 Linux 实例（RTX 5090 32GB）上对 DDL-SAVER commit `2d8d3e4` 执行了正式基线测试。核心发现：

1. **SAVER 外部恢复路径在当前硬件上从未触发**（`load_count=0`）：RTX 5090 32GB 显存充足，vLLM APC 内部前缀缓存在 GPU 内覆盖所有复用场景，SAVER 的 CPU/SSD 回填路径始终不被调用。
2. **SAVER-v2 冷 TTFT 显著偏高**：ctx=1024 时 SAVER-v2 冷 TTFT（559ms）是 lmcache-cpu（70ms）的 **8 倍**，是 native（51ms）的 **11 倍**。原因为 save 路径开销（12万+次保存）在没有外部恢复需求时成为纯负担。
3. **exact_match 在 gpu_util=0.65 smoke 测试中失败**：两次独立复现均 `exact_match=false`（prefix_match_pct=63.2%），但 gpu_util=0.40 下 exact_match=true。
4. **SSD 三级链路未打通**：所有测试中 `demote_count=0`、`promote_count=0`，SSD 降级从未触发。
5. **MLT 对冷 TTFT 有 5 倍提升**：no_mlt 消融下冷 TTFT 从 733ms 恶化到 3619ms。
6. **Ghost+FTRL 在线学习活跃**：tier_stress 中 ghost_hits=1407、ftrl_updates=469，但无法证明策略收益优于简单基线（外部恢复路径未触发）。
7. **GPU 显存采样失效**：所有运行中 `gpu_mem_delta_mb=2.0`，与审计报告 A15 一致。

**总体结论**：在 RTX 5090 32GB + Qwen3-4B 组合下，SAVER 的外部 KV 恢复路径因 GPU 空间充足而未被实际验证。SAVER 的 save 路径开销在当前条件下构成纯性能负担。SSD 三级链路、外部命中率、策略消融收益和上下文扩展能力均未能在本次环境中完成验证。

## 2. 测试环境

### 2.1 硬件

| 项目 | 实际值 |
|------|--------|
| GPU | NVIDIA GeForce RTX 5090 |
| GPU UUID | GPU-42303510-20a5-5634-e96d-14dcb16c75ca |
| GPU 显存 | 32,607 MiB (32 GB) |
| GPU 架构 | Blackwell (compute capability 12.0) |
| 驱动版本 | 580.105.08 |
| CUDA | 13.0 |
| CPU | Intel(R) Xeon(R) Platinum 8470Q |
| CPU 核心 | 208 (2 sockets × 52 cores × 2 threads) |
| 系统内存 | 754 GiB |
| SSD | 3× NVMe HWE62P447T6L00LN 7TB (RAID5, 14TB) |
| SSD 文件系统 | xfs |
| SSD 挂载 | /root/autodl-tmp |
| 系统盘 | SAMSUNG MZ7L3960 894G ext4 |
| 内核 | 5.15.0-78-generic |

### 2.2 软件

| 软件 | 版本 |
|------|------|
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| FlashInfer | 已禁用 (VLLM_USE_FLASHINFER_SAMPLER=0，Blackwell 不兼容) |
| Conda 环境 | proj21-vllm |

### 2.3 模型

| 项目 | 值 |
|------|-----|
| 模型 | Qwen/Qwen3-4B |
| Revision | 1cfa9a7208912126459214e8b04321603b3df60c |
| 模型大小 | ~8 GB (FP16) |
| HF 缓存 | /root/autodl-tmp/proj21/.hf_cache (7.6 GB blobs) |
| tokenizer 模式 | local_files_only=True |

### 2.4 源代码

| 项目 | 值 |
|------|-----|
| Tested commit | `2d8d3e46613681f2a915e5c3b0c1f12e7b60b457` |
| 分支 | origin/gzy |
| 工作区 | clean worktree from origin/gzy |
| 包含 2d8d3e4 | 是 (`git merge-base --is-ancestor 2d8d3e4 HEAD` = OK) |
| git_dirty | true (worktree 中有 .hf_cache symlink) |

## 3. 环境特殊配置

### 3.1 FlashInfer 禁用

RTX 5090 (Blackwell, compute capability 12.0) 与 vLLM 0.23.0 自带的 FlashInfer 不兼容。所有测试需要设置：

```bash
VLLM_USE_FLASHINFER_SAMPLER=0
```

FlashInfer JIT 编译时 `check_cuda_arch()` 检查预编译目标架构而非实际设备，不包含 sm_120，导致 `RuntimeError: FlashInfer requires GPUs with sm75 or higher`。

### 3.2 HF Cache symlink

worktree 通过 symlink `.hf_cache -> /root/autodl-tmp/proj21/.hf_cache` 共享主仓库的 HF 模型缓存，避免重新下载 7.6GB 模型。

## 4. 参数校准

### 4.1 GPU 内存分配

在不同 `gpu_memory_utilization` 下观测到的 GPU 空闲内存：

| gpu_util | gpu_mem_idle_mb | 说明 |
|----------|----------------|------|
| 0.65 | 21,438 | smoke 默认值 |
| 0.40 | 13,446 | 矩阵/消融压力点 |
| 0.35 | 11,862 | 极限压力点 |

注意：`gpu_mem_delta_mb` 在所有运行中均为 2.0 MiB，GPU 显存采样工具对 KV cache 动态分配不敏感（已知问题 A15）。

### 4.2 参数选择

校准结论：
- **gpu_util=0.40**：可启动且能完成 multi_round 242-302 请求，exact_match=true。选为主要测试点。
- **gpu_util=0.35**：可启动但 filler 数量降至 28（vs 44 at 0.40），极端驱逐场景。
- **gpu_util=0.65**：smoke 默认值，但 exact_match=false（两次复现一致）。
- **context_len=1024/2048/4096**：1024 和 2048 全部模式可完成，4096 saver-v2 超时未完成。

## 5. 测试结果

### 5.1 静态门禁

| 门禁 | 结果 | 详情 |
|------|------|------|
| `python -m compileall -q src` | PASS | 无语法错误 |
| `python -m pytest tests/test_saver -q` | PASS | 165 passed in 14.01s |

### 5.2 SSD 设备门禁

```bash
python src/runtime/saver_ssd_gate.py --repeat 10
```

| 指标 | 实测值 |
|------|--------|
| 随机读 (256 KiB) | 88.77 μs/block |
| 4 MiB chunk 读 | 1050.66 μs |
| 顺序读带宽 | 1302.71 MB/s |
| decision | decode_missing (无单 token decode 参考时间) |

block_read_samples_us: [204.1, 116.7, 97.5, 88.2, 89.3, 84.3, 83.2, 90.7, 76.7, 82.5]
chunk_read_samples_us: [3804.0, 3749.4, 1050.2, 1083.0, 1051.1, 951.0, 979.4, 949.0, 965.4, 1138.2]

注意：chunk 读前两次采样（3804/3749 μs）显著高于后续（~1000 μs），可能与页缓存冷热有关。

### 5.3 SAVER-first 功能门禁

两次独立运行，完全相同参数：

```bash
SAVER_LOAD_VERIFY=1 VLLM_USE_FLASHINFER_SAMPLER=0 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --model Qwen/Qwen3-4B --port <18912|18913>
```

| 指标 | 尝试 1 (port=18912) | 尝试 2 (port=18913) |
|------|---------------------|---------------------|
| 请求数 | 22 | 22 |
| 成功 | 22 | 22 |
| 错误 | 0 | 0 |
| **exact_match** | **false** | **false** |
| prefix_match_chars | 55/87 (63.2%) | 55/87 (63.2%) |
| warmup_hash | 03aa74c6e9b2 | 03aa74c6e9b2 |
| recovery_hash | da89e96bb202 | da89e96bb202 |
| load_count | 7 | 7 |
| load_hit_count | 7 | 7 |
| external_hit_tokens | 112 | 112 |
| ghost_hits | 150 | 141 |
| ftrl_updates | 50 | 47 |
| eviction_count | 459 | 459 |
| demote_count | 0 | 0 |
| pt_files_added | 0 | 0 |

**证据门禁评估**：

| SAVER-first 证据门禁 | 状态 |
|----------------------|------|
| 请求全部成功 | ✅ (22/22, 0 errors) |
| exact_match=true | ❌ (两次均为 false) |
| num_errors=0 | ✅ |
| load_count>0 | ✅ (7) |
| load_hit_count>0 | ✅ (7) |
| external_hit_tokens>0 | ✅ (112) |
| metrics run ID 匹配 | ✅ |
| .pt 文件增量=0 | ✅ |

**exact_match 失败分析**：
- warmup: " However, AI also raises ethical concerns, such as bias in algorithms, job displacement"
- recovery: " However, AI also raises ethical concerns, such as bias, privacy, and job"
- 前 55 字符匹配，之后发散。"in algorithms, job displacement" → "privacy, and job"
- 两次独立运行产生完全相同的输出（相同 warmup_hash 和 recovery_hash），表明问题为确定性而非随机
- gpu_util=0.65 下 GPU KV cache 压力较高，可能触发不完整 block 回填或跨请求 token 污染
- 同一 workload 在 gpu_util=0.40 下 exact_match=true

### 5.4 三级链路门禁

**tier_stress (gpu_util=0.40, cpu_pool=1.5GB)**：

| 指标 | 值 |
|------|-----|
| 请求数 | 46 |
| 成功 | 46 |
| exact_match | true |
| load_count | 0 |
| demote_count | 0 |
| promote_count | 0 |
| ghost_hits | 1407 |
| admission_accepts | 90972 |
| admission_rejects | 65376 (41.8%) |

**tier_stress (gpu_util=0.35, cpu_pool=256MB)**：

| 指标 | 值 |
|------|-----|
| 请求数 | 30 |
| 成功 | 30 |
| exact_match | true |
| load_count | 0 |
| demote_count | 0 |
| promote_count | 0 |
| admission_accepts | 17280 |
| admission_rejects | 82044 (82.6%) |

**三级链路证据评估**：

| 三级链路条件 | 状态 |
|-------------|------|
| GPU 生成→CPU 保存 | ✅ (save_count>0) |
| CPU→SSD 降级 (demote_count>0) | ❌ (所有运行 demote_count=0) |
| SSD→CPU 恢复 (promote_count>0) | ❌ (所有运行 promote_count=0) |
| CPU→GPU 回填 (load_count>0) | ❌ (所有运行 load_count=0，APC 覆盖) |
| 外部恢复正确输出 | ❌ (未触发) |
| 真实 SSD I/O | ❌ (ssd_read/write_bytes=0) |

**结论：三级链路未打通。** SAVER 外部恢复路径在当前硬件条件下从未被触发（vLLM APC 在 GPU 内覆盖所有复用）。SSD 降级/恢复因 CPU 池未达触发阈值也未激活。按规范记为观测缺口。

### 5.5 MLT A/B

ctx=2048, gpu_util=0.40, multi_round, seed=42：

| 配置 | Cold TTFT (ms) | Warm TTFT (ms) | Throughput (tok/s) | exact_match | 请求数 |
|------|---------------|----------------|-------------------|-------------|--------|
| MLT default | 732.9 | 43.9 | 1613 | true | 242 |
| no_mlt | 3618.9 | 46.0 | 403 | true | 242 |

MLT 默认路径相比 no_mlt：
- Cold TTFT 降低 79.7%（5 倍改善）
- Throughput 提升 300%
- Warm TTFT 基本持平（43.9 vs 46.0 ms）
- 两者均 exact_match=true

### 5.6 四基线性能矩阵

#### ctx=1024 (gpu_util=0.40, multi_round, output=16, seed=42)

| Mode | Cold TTFT (ms) | Warm TTFT (ms) | Throughput (tok/s) | exact_match | Reqs | Succ/Err | SAVER load |
|------|---------------|----------------|-------------------|-------------|------|----------|------------|
| saver-v2 | 558.7 | 43.7 | 1087 | true | 302 | 302/0 | 0 |
| lmcache-cpu | 69.5 | 47.6 | 2836 | true | 302 | 302/0 | N/A |
| apc | 51.6 | 35.3 | 3119 | true | 302 | 302/0 | N/A |
| native | 51.4 | 36.6 | 3104 | true | 302 | 302/0 | N/A |

SAVER-v2 性能分析：
- **Cold TTFT**：558.7ms，是 lmcache-cpu 的 **8.0×**，是 native 的 **10.9×**
- **Throughput**：1087 tok/s，是 lmcache-cpu 的 **38%**，是 native 的 **35%**
- **Warm TTFT**：43.7ms，与各基线持平（35-48ms 范围）
- save_count=123,984（纯开销，外部恢复从未触发）

#### ctx=2048 (gpu_util=0.40, multi_round, output=16, seed=42)

| Mode | Cold TTFT (ms) | Warm TTFT (ms) | Throughput (tok/s) | exact_match | Reqs | Succ/Err |
|------|---------------|----------------|-------------------|-------------|------|----------|
| saver-v2 | 734.9 | 48.2 | 1618 | true | 242 | 242/0 |
| lmcache-cpu | 107.5 | 44.7 | 4590 | true | 242 | 242/0 |
| apc | N/A (未完成) | N/A | N/A | N/A | N/A | N/A |
| native | N/A (未完成) | N/A | N/A | N/A | N/A | N/A |

SAVER-v2 vs lmcache-cpu at ctx=2048：
- Cold TTFT：734.9ms vs 107.5ms（**6.8×**）
- Throughput：1618 vs 4590 tok/s（**35%**）

#### ctx=4096

SAVER-v2 在 ctx=4096 处服务器启动成功但 workload 执行超时（>10 分钟），未完成。apc/native 未运行。

#### 跨上下文对比

| Mode | ctx=1024 Cold TTFT | ctx=2048 Cold TTFT | ctx=1024 Throughput | ctx=2048 Throughput |
|------|-------------------|--------------------|--------------------|--------------------|
| saver-v2 | 558.7 ms | 734.9 ms | 1087 tok/s | 1618 tok/s |
| lmcache-cpu | 69.5 ms | 107.5 ms | 2836 tok/s | 4590 tok/s |

**反常现象**：SAVER-v2 的 throughput 从 ctx=1024 的 1087 上升到 ctx=2048 的 1618 tok/s（常规预期为下降）。可能原因：ctx=1024 时有 302 个请求（更多 filler），save 开销占比更大；ctx=2048 时仅 242 个请求，总 save 开销占比减小。

### 5.7 系统开销

所有运行中 CPU/GPU/SSD 采样汇总：

| 指标 | 观测问题 |
|------|---------|
| gpu_mem_delta_mb | 所有运行均为 2.0 MiB — 采样失效（已知问题 A15） |
| gpu_metric_source | nvidia-smi-process-tree — 无法捕获 KV cache 动态分配 |
| ssd_read_bytes / ssd_write_bytes | 所有运行为 0 — SSD 降级未触发 |
| cpu_rss_delta_mb | 1140-5026 MB 范围，与 workload 大小相关 |
| server_startup_s | 56-125 秒（首次下载可能更慢） |

系统开销维度因 GPU 显存和 SSD I/O 采样不可用，无法完成五维正式 scorecard。

### 5.8 策略与消融

**Ghost+FTRL 活跃度**（所有 SAVER-v2 运行）：

| 测试 | ghost_hits | ftrl_updates | eviction_count | admission_accepts | admission_rejects |
|------|-----------|-------------|---------------|-------------------|-------------------|
| smoke (gpu=0.65) | 141-150 | 47-50 | 459 | 37,656 | 0 |
| tier_stress (gpu=0.40) | 1,407 | 469 | 1,350 | 90,972 | 65,376 |
| tier_stress (gpu=0.35) | 333 | 111 | 282 | 17,280 | 82,044 |
| multi_round (gpu=0.40) | 2,583-3,237 | 861-1,079 | 3,402-4,742 | 550,800-765,288 | 0-62,922 |

**未执行的消融对比**：

| 消融 | 状态 | 原因 |
|------|------|------|
| no_ghost_ftrl | 跳过 | load_count=0，外部恢复未触发，消融无法体现差异 |
| no_admission | 跳过 | 同上 |
| no_force_eviction | 跳过 | 同上 |
| 压缩矩阵 (none/per_tensor/kivi/aggressive/fast) | 跳过 | 同上；压缩路径在外部恢复时才有意义 |

按任务优先级，这些 P1/P2 测试在 load_count=0 的条件下无法产生有意义的对比结果。

### 5.9 上下文扩展

`--expansion-sweep` 运行在提交 workload 之前挂起，未产生结果。可能原因是 expansion sweep 默认不对子进程设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。

单配置的 context_extension_factor 在所有已完成运行中均为 null（按规范正确填写）。

### 5.10 压缩

未执行。SAVER 外部恢复路径未触发，压缩效果无法体现在实际 KV 回填中。

### 5.11 多模型

本地仅有 Qwen3-4B 和 Qwen3-1.7B/0.6B。Qwen3-1.7B 和 0.6B 未运行——按规范如实记为"未执行"。

## 6. 失败与重试

| # | 测试 | 失败类型 | 重试 | 结果 |
|---|------|---------|------|------|
| 1 | SAVER-first smoke (port=18911) | FlashInfer 不兼容 RTX 5090 | 换端口+`VLLM_USE_FLASHINFER_SAMPLER=0` | 成功启动但 exact_match=false |
| 2 | SAVER-first smoke exact_match=false | 确定性失败 | 完全同参数复跑 (port=18913) | 相同结果 |
| 3 | expansion-sweep | 挂起/无进展 | 已终止 | 未产生结果 |
| 4 | ctx=4096 baseline | 超时 (>10min) | 未重试 | saver-v2 未完成 |

## 7. 证据限制

1. **外部恢复路径未验证**：所有运行 `load_count=0`。RTX 5090 32GB 上 vLLM APC 内部前缀缓存在 GPU 内覆盖所有复用场景，SAVER CPU/SSD 回填路径从未被触发。
2. **SSD 三级链路未打通**：`demote_count=0`, `promote_count=0`。CPU 池压力未达 SSD 降级阈值。
3. **GPU 显存采样失效**：所有运行 `gpu_mem_delta_mb=2.0`（已知问题 A15），GPU/显存开销不可测量。
4. **exact_match 条件性失败**：gpu_util=0.40 时 exact_match=true，gpu_util=0.65 时 exact_match=false。失败原因未定位。
5. **单次运行**：除 SAVER-first smoke 外均为单次运行，未采集 3 次重复的方差。
6. **ctx=4096 缺失**：SAVER-v2 超时未完成，apc/native 未运行。
7. **硬件限制**：RTX 5090 32GB 对 Qwen3-4B 而言显存过于充足，无法制造足够的驱逐压力触发外部恢复。
8. **FlashInfer 不兼容**：Blackwell 架构（sm_120）需 `VLLM_USE_FLASHINFER_SAMPLER=0`，可能影响采样性能和基准可比性。

## 8. 声明

### 8.1 禁止声明的项目

- ❌ "生产级三级存储已完成" → SSD 降级从未触发
- ❌ "FTRL 优于 LRU/ARC" → 外部恢复路径未触发，无可比消融
- ❌ "外部命中率 98%" → load_count=0，物理外部命中无法测量
- ❌ "上下文扩展已提升" → expansion sweep 未完成
- ❌ "SAVER 冷 TTFT 优于 LMCache" → 实测 SAVER 冷 TTFT 是 LMCache 的 6-11 倍
- ❌ "独立 Claude/DeepSeek 双模型复核" → 仅单 Agent 自检

### 8.2 允许声明的内容

- ✅ 单元测试 165 passed
- ✅ SAVER 外部恢复功能路径在 gpu_util=0.65 下触发（load_count=7, external_hit_tokens=112）但 exact_match=false
- ✅ Ghost+FTRL 在线学习活跃（ghost_hits 141-3237）
- ✅ Admission 门控正常（accept/reject 分布合理）
- ✅ MLT 对冷 TTFT 有 5 倍改善
- ✅ gpu_util=0.40 下所有模式 exact_match=true

## 9. P0/P1/P2 问题清单

### P0（阻塞正式结论）

| # | 问题 | 状态 |
|---|------|------|
| P0-1 | exact_match=false at gpu_util=0.65（两次复现一致） | OPEN |
| P0-2 | load_count=0 on RTX 5090 — SAVER 外部恢复无法验证 | OPEN（硬件限制） |
| P0-3 | demote_count=0 — SSD 三级链路未打通 | OPEN |
| P0-4 | GPU 显存采样失效（gpu_mem_delta_mb=2.0） | OPEN（已知 A15） |

### P1（影响证据质量）

| # | 问题 | 状态 |
|---|------|------|
| P1-1 | FlashInfer 不兼容 Blackwell，需禁用采样器 | MITIGATED (VLLM_USE_FLASHINFER_SAMPLER=0) |
| P1-2 | 单次运行无重复（除 smoke 外） | OPEN |
| P1-3 | ctx=4096 未完成 | OPEN |
| P1-4 | expansion-sweep 挂起 | OPEN |
| P1-5 | 策略/压缩消融未执行 | OPEN（load_count=0 条件下无意义） |

### P2（文档/工程）

| # | 问题 | 状态 |
|---|------|------|
| P2-1 | SAVER-v2 cold TTFT 显著高于 lmcache-cpu（6-11×） | OPEN |
| P2-2 | 4B 模型 + 32GB GPU 组合无法体现 SAVER 设计收益 | OPEN（需更大模型或更小 GPU） |

## 10. 精确复现命令

### 环境设置

```bash
cd /root/autodl-tmp/proj21/.claude/worktrees/autodl-baseline
source /root/miniconda3/bin/activate proj21-vllm
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=.:$PYTHONPATH
```

### 关键命令

```bash
# 静态门禁
python -m compileall -q src
python -m pytest tests/test_saver -q

# SSD 门禁
python src/runtime/saver_ssd_gate.py --repeat 10

# SAVER-first smoke
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --model Qwen/Qwen3-4B \
  --port 18912 --output-dir tmp/saver_bench/<run_id>/results/saver-verify

# 三级链路
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --model Qwen/Qwen3-4B --context-len 2048 --gpu-memory-utilization 0.40 \
  --output-len 16 --connector-mode saver-v2 --workload tier_stress \
  --cpu-pressure --lmcache-cpu-gb 1.5 --port 18914

# MLT A/B
python src/runtime/saver_bench.py \
  --model Qwen/Qwen3-4B --context-len 2048 --gpu-memory-utilization 0.40 \
  --output-len 16 --connector-mode saver-v2 --workload multi_round \
  --port 18916 --seed 42

python src/runtime/saver_bench.py \
  --model Qwen/Qwen3-4B --context-len 2048 --gpu-memory-utilization 0.40 \
  --output-len 16 --connector-mode saver-v2 --workload multi_round \
  --ablation no_mlt --port 18917 --seed 42

# 四基线
for mode in saver-v2 lmcache-cpu apc native; do
  python src/runtime/saver_bench.py \
    --model Qwen/Qwen3-4B --context-len 1024 --gpu-memory-utilization 0.40 \
    --output-len 16 --connector-mode $mode --workload multi_round \
    --port <unique_port> --seed 42
done
```

## 11. 原始工件位置

| 内容 | 路径 |
|------|------|
| RUN_ROOT | `tmp/saver_bench/autodl-20260713-174138-2d8d3e466136/` |
| 环境信息 | `.../environment/hardware.txt`, `.../environment/versions.txt` |
| SAVER-first smoke 日志 | `.../logs/saver-verify-smoke.log` |
| SAVER-first smoke (重试) | `.../logs/saver-verify-smoke-attempt2.log` |
| tier_stress 日志 | `.../logs/tier-stress.log`, `.../logs/tier-stress-ssd.log` |
| MLT default | `.../logs/mlt-default.log`, `.../results/mlt-default/` |
| MLT no_mlt | `.../logs/mlt-no-mlt.log`, `.../results/mlt-no-mlt/` |
| SSD gate | `.../logs/ssd-gate.log`, `.../results/ssd_gate.json` |
| 基线结果 | `.../results/baseline-*/single_result.json` |

原始工件位于 worktree 的 `tmp/saver_bench/` 下，不在主仓库。大型日志和模型缓存未提交。

## 12. 下一步建议

1. **使用更小 GPU 或更大模型**复现外部恢复路径（如 24GB GPU + 8B 模型，或降低 gpu_util 至 0.25）
2. **修复 exact_match=false at gpu_util=0.65**：对比 gpu_util=0.40 和 0.65 的 KV block 回填完整性
3. **更新 FlashInfer**：等待支持 Blackwell (sm_120) 的新版本
4. **修复 GPU 显存采样**：使用 NVML per-process 或 CUDA API 替代 nvidia-smi process tree
5. **降低 CPU 池至 32MB** 并确认 SSD 降级触发阈值
6. **在可触发外部恢复的环境下**重新运行策略消融、压缩矩阵和 expansion sweep
