# DDL-SAVER AutoDL 诊断基线报告

日期：2026-07-13

测试 Agent：Claude Code（DeepSeek 内核），单 Agent 执行，无独立双模型复核

## 1. 执行摘要

本次在 AutoDL 原生 Linux 实例上对 DDL-SAVER commit `2d8d3e4` 执行了诊断性基线测试。由于正确性、基线语义、重复次数和工件完整性均未达到正式证据门槛，本报告不得作为决赛正式性能基线。核心发现：

1. **SAVER 外部恢复发生了错误正命中**：两次 `SAVER_LOAD_VERIFY=1` smoke 均为 `load_count=7`、`external_hit_tokens=112`，但 `exact_match=false`。这证明外部路径确实执行，也证明当前 native 默认路径不能作为正确恢复证据。
2. **SAVER-v2 诊断性能显著偏低**：ctx=1024 的单次运行中 SAVER-v2 冷 TTFT 为 559ms，lmcache-cpu 为 70ms；但 `native` 与 `apc` 实际启用了相同 APC 配置，且各性能点没有三次重复，因此不能形成正式倍率结论。
3. **错误输出可确定复现**：两次 smoke 的输出 hash 相同，表明问题不是随机采样；MLT/packed layout、block mapping 和 copy 完成语义均需二分定位。
4. **SSD 三级链路未打通**：所有测试中 `demote_count=0`、`promote_count=0`，SSD 降级从未触发。
5. **MLT 只有保存侧诊断差异**：单次 MLT/no-MLT 运行均 `load_count=0`，只能说明当次保存路径开销不同，不能证明恢复性能或形成“5倍收益”结论。
6. **Ghost+FTRL 计数增长**：tier_stress 中 ghost_hits=1407、ftrl_updates=469；计数不证明特征有效、学习正确或策略优于简单基线。
7. **GPU 显存采样失效**：所有运行中 `gpu_mem_delta_mb=2.0`，与审计报告 A15 一致。

**总体结论**：SAVER-first CPU→GPU 外部路径已执行但输出错误，是当前最高优先级缺陷；SSD 三级链路仍未触发。性能、策略、压缩和上下文扩展数据均只可用于定位问题，不得进入正式结论。

### 后续诊断与整改状态

本报告记录的是 commit `2d8d3e4` 的历史诊断，不随新代码自动转为通过。后续首轮整改已完成以下工作：MLT改为所有平台默认关闭且只允许显式启用；完整copy/token数不足时fail-closed；V2收敛为唯一CPU tensor owner；容量淘汰改为demote-before-drop；SSD增加完整性位和checksum；scheduler只有在SSD全层读取并成功预提升到CPU后才发布正命中。WSL修复工作树上的实际Qwen3-1.7B三级压力连续三轮输出正确并出现demote/promote，但运行时`git_dirty=true`。因此这些结果只证明整改方向有效，不能关闭本报告的原生Linux复验项；历史错误正命中的单一根因也尚未在原生Linux上完成MLT/fallback二分。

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
| 宿主 CPU 拓扑 | 208 逻辑 CPU；容器有效 `nproc=25` |
| 宿主/实例内存 | 宿主可见 754 GiB；实例分配约 90 GiB，未保存完整 cgroup 原始值 |
| 宿主/实例存储 | 宿主可见 3× NVMe RAID；`/root/autodl-tmp` 实例数据盘约 50GB |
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
| 工作区 | 从 origin/gzy 创建，但被缓存 symlink 标记为 dirty |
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

该 symlink 使 `git_dirty=true`，因此不是合格的 clean-worktree 证据。后续必须改用 worktree 外部 `HF_HOME`，不在仓库中创建缓存链接。

## 4. 参数校准

### 4.1 GPU 内存分配

在不同 `gpu_memory_utilization` 下观测到的 GPU 空闲内存：

| gpu_util | gpu_mem_idle_mb | 说明 |
|----------|----------------|------|
| 0.65 | 21,438 | smoke 默认值；通常分配更大的 vLLM KV pool |
| 0.40 | 13,446 | 诊断矩阵点 |
| 0.35 | 11,862 | 更小的 vLLM KV pool，但旧 workload 同时减少 filler |

注意：`gpu_mem_delta_mb` 在所有运行中均为 2.0 MiB，GPU 显存采样工具对 KV cache 动态分配不敏感（已知问题 A15）。

### 4.2 参数选择

校准结论：
- **gpu_util=0.40**：可启动且能完成 multi_round 242-302 请求，exact_match=true。选为主要测试点。
- **gpu_util=0.35**：可启动但 filler 数量反而降至 28（vs 44 at 0.40），说明 workload 的估算和硬上限没有按实际 `num_gpu_blocks` 制造可比压力。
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
- `gpu_memory_utilization=0.65` 通常提供更大的 KV pool，不能解释为更高压力；错误更可能与 native 默认 MLT/packed 路径、logical/physical block mapping 或 copy 完成语义有关，但尚未二分确认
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
| CPU→GPU 回填 (load_count>0) | ⚠️ SAVER-first smoke 已触发 7 次；tier_stress 未触发 |
| 外部恢复正确输出 | ❌ smoke 已回填但 exact mismatch |
| 真实 SSD I/O | ❌ (ssd_read/write_bytes=0) |

**结论：三级链路未打通。** CPU→GPU 外部恢复在 SAVER-first 中已触发但不正确；SSD 降级/恢复没有发生。当前 workload 的 filler 硬上限和 CPU store 的 drop-before-demote 行为均会阻止有效三级压力。

### 5.5 MLT 保存侧诊断（非正式消融）

ctx=2048, gpu_util=0.40, multi_round, seed=42：

| 配置 | Cold TTFT (ms) | Warm TTFT (ms) | Throughput (tok/s) | exact_match | 请求数 |
|------|---------------|----------------|-------------------|-------------|--------|
| MLT default | 732.9 | 43.9 | 1613 | true | 242 |
| no_mlt | 3618.9 | 46.0 | 403 | true | 242 |

两组均为单次运行且 `load_count=0`，因此只观测到保存侧路径和总体工作量差异。不能据此声称 MLT 恢复正确、恢复更快或有稳定的 5 倍收益。下一步只允许用 SAVER-first 默认/no-MLT 三次重复做正确性二分。

### 5.6 四基线性能矩阵

#### ctx=1024 (gpu_util=0.40, multi_round, output=16, seed=42)

注意：当前 runner 的 `native` 与 `apc` 均传入 `--enable-prefix-caching`，两行实际是同一 APC 语义；以下数据不得用于 native-no-cache 对比。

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

1. **外部恢复路径不正确**：SAVER-first 两次均 `load_count=7`、`external_hit_tokens=112`，但输出 exact mismatch；其他正常调度运行多为 `load_count=0`。
2. **SSD 三级链路未打通**：`demote_count=0`, `promote_count=0`。CPU 池压力未达 SSD 降级阈值。
3. **GPU 显存采样失效**：所有运行 `gpu_mem_delta_mb=2.0`（已知问题 A15），GPU/显存开销不可测量。
4. **exact_match 条件性失败**：gpu_util=0.40 时 exact_match=true，gpu_util=0.65 时 exact_match=false。失败原因未定位。
5. **单次运行**：除 SAVER-first smoke 外均为单次运行，未采集 3 次重复的方差。
6. **ctx=4096 缺失**：SAVER-v2 超时未完成，apc/native 未运行。
7. **压力生成无效**：旧 workload 使用估算容量和固定 filler 上限，不能证明硬件本身无法制造驱逐压力。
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
- ⚠️ Admission 接受/拒绝计数非零，但尚未证明 block 级语义和收益正确
- ⚠️ 单次 MLT/no-MLT 保存侧诊断存在显著差异，不能形成收益结论
- ⚠️ gpu_util=0.40 下已完成运行 exact_match=true，但这些运行没有外部恢复

## 9. P0/P1/P2 问题清单

### P0（阻塞正式结论）

| # | 问题 | 状态 |
|---|------|------|
| P0-1 | exact_match=false at gpu_util=0.65（两次复现一致） | OPEN |
| P0-2 | SAVER-first 外部恢复产生错误正命中 | OPEN（数据正确性） |
| P0-3 | demote_count=0 — SSD 三级链路未打通 | OPEN |
| P0-4 | GPU 显存采样失效（gpu_mem_delta_mb=2.0） | OPEN（已知 A15） |

### P1（影响证据质量）

| # | 问题 | 状态 |
|---|------|------|
| P1-1 | FlashInfer 不兼容 Blackwell，需禁用采样器 | MITIGATED (VLLM_USE_FLASHINFER_SAMPLER=0) |
| P1-2 | 单次运行无重复（除 smoke 外） | OPEN |
| P1-3 | ctx=4096 未完成 | OPEN |
| P1-4 | expansion-sweep 挂起 | OPEN |
| P1-5 | 策略/压缩消融未执行 | DEFERRED（系统稳定后执行） |

### P2（文档/工程）

| # | 问题 | 状态 |
|---|------|------|
| P2-1 | SAVER-v2 cold TTFT 显著高于 lmcache-cpu（6-11×） | OPEN |
| P2-2 | 旧 workload 未按实际 KV 容量制造有效三级压力 | OPEN（需修复容量探测和 filler） |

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

1. 用 SAVER-first 默认/no-MLT 各三次正确性对照，定位错误正命中属于 MLT 还是公共 mapping/metadata 路径。
2. 修复单一 CPU payload owner、demote-before-drop、SSD checksum 和 fail-closed copy。
3. 从 server 实际 `num_gpu_blocks` 和 KV geometry 生成三级压力，不再使用固定 filler 上限。
4. 修复 native/APC 基线语义、有效资源采集、完整 server log、GPU采样和 SHA256 manifest。
5. 正确性和三级闭环稳定后再运行性能、策略、压缩与 expansion sweep。
