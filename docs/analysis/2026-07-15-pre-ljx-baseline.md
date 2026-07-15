# DDL-SAVER 优化前基线对比实验报告

> **审计状态：已撤销，不得作为性能、正确性、消融或上下文扩展证据。**
> 2026-07-15 Codex 复核发现：不同 connector 根据各自 `num_gpu_blocks`
> 生成了不同数量的 filler（SAVER/LMCache 与 native/APC 请求数不一致）；
> expansion 在 `max_model_len=4608` 下请求 6144--16384 context；
> `no_admission` 运行没有 external recovery；`out=128` 则把冷态完整 prefill
> 与缓存恢复 prefill 的不同数值路径错误地当作 payload 损坏。更正、复现证据
> 和新门禁见 `docs/analysis/2026-07-15-recovery-benchmark-audit.md`。

> 日期：2026-07-14/15
> 环境：AutoDL 原生 Linux 动态实例
> 基线 commit：`2481d04`（实验脚本）、`6c8b1a7`（SSD 修复）
> 原始工件：`tmp/pre-ljx-baseline-20260714-222927/`

## 1. 环境

| 项目 | 值 |
|------|-----|
| GPU | NVIDIA GeForce RTX 4090, 24 GiB (24564 MiB) |
| Driver | 595.58.03 |
| CUDA | 13.0 |
| CPU | Intel Xeon Platinum 8352V, ~12 cgroup cores |
| RAM | ~90 GiB cgroup effective |
| SSD | XFS /dev/md127, 50G (/root/autodl-tmp) |
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| 模型 | Qwen3-4B，snapshot `1cfa9a7` |

## 2. 校准

| 参数 | 值 | 依据 |
|------|-----|------|
| num_gpu_blocks (gpu=0.40) | 727 | runtime_capability.json |
| C_short | 1024 | 安全基线 |
| C_mid | 2048 | 安全基线 |
| C_long | 4096 | 四模式共同零错误上限 |
| P_low | 0.50 | 高 GPU KV 空间 |
| P_mid | 0.40 | 中 GPU KV 空间 |
| P_high | 0.38 | 低 GPU KV 空间（0.35 OOM） |
| CPU pool (SAVER/LMCache) | 0.25 GiB | 相同容量公平对比 |
| SSD pool (SAVER) | 1 GiB | 有界，足够触发 demote/promote |
| MLT | auto | SAVER 默认 |

## 3. 功能门禁

| 模式 | 门禁 | exact_match | 状态 |
|------|------|-------------|------|
| saver-offload | tier_stress + require-offload-roundtrip | True | ✅ 全部 9 项 predicate |
| native | smoke | True | ✅ |
| apc | smoke | True | ✅ |
| lmcache-cpu | smoke | True | ✅ |

单元测试：239 passed。

## 4. 正式矩阵结果

### 4.1 矩阵完整性

| 矩阵 | 格子数 | 状态 | exact 全 True |
|------|--------|------|---------------|
| A (Context) | 12 | ✅ | ✅ |
| B (Pressure) | 8 | ✅ | ✅ |
| C (Decode) | 4 | ⚠️ SAVER out=128 1/3 exact | ❌ |
| D (Workload) | 8 | ✅ | N/A (anchor_loop 无 exact_match 语义) |
| E (Ablation) | 2 | ✅ | ✅ |
| **总计** | **34** | | **29 True / 1 False / 4 N/A** |

### 4.2 矩阵 A：Context 分层（multi_round, P_mid=0.40, out=16）

| Mode | ctx=1024 | ctx=2048 | ctx=4096 |
|------|----------|----------|----------|
| **SAVER** cold | **320 ms** | **205 ms** | **224 ms** |
| LMCache cold | 105 ms | 165 ms | 285 ms |
| APC cold | 68 ms | 113 ms | 209 ms |
| Native cold | 69 ms | 113 ms | 215 ms |
| | | | |
| **SAVER** warm | **228 ms** | **180 ms** | **93 ms** |
| LMCache warm | 65 ms | 66 ms | 71 ms |
| APC warm | 60 ms | 65 ms | 58 ms |
| Native warm | 66 ms | 65 ms | 62 ms |
| | | | |
| **SAVER** tp | **907 tok/s** | **1642 tok/s** | **2849 tok/s** |
| LMCache tp | 1441 tok/s | 2094 tok/s | 3306 tok/s |
| APC tp | 1841 tok/s | 2635 tok/s | 4148 tok/s |
| Native tp | 1798 tok/s | 2659 tok/s | 4117 tok/s |

**关键发现**：SAVER 冷 TTFT 随上下文增长而降（320→205→224ms），而 LMCache 随上下文增（105→165→285ms）。ctx=4096 时 **SAVER (224ms) 比 LMCache (285ms) 快 21%**。

SAVER 吞吐量从 907→1642→2849 tok/s，增速超过 LMCache（1441→2094→3306）。随上下文增长，SAVER 的绝对差距在缩小。

### 4.3 矩阵 B：Pressure 分层（multi_round, C_mid=2048, out=16）

| Mode | P_low=0.50 | P_mid=0.40 | P_high=0.38 |
|------|-----------|-----------|------------|
| **SAVER** cold | 220 ms | 205 ms | **252 ms** |
| LMCache cold | 166 ms | 165 ms | 169 ms |
| APC cold | 115 ms | 113 ms | 115 ms |
| Native cold | 116 ms | 113 ms | 116 ms |

SAVER 在 P_high 时冷 TTFT 最差（252ms vs 220/205ms），说明低 GPU 压力下 SAVER 的额外开销不成比例。

### 4.4 矩阵 C：Decode 长度（multi_round, C_mid=2048, P_mid=0.40）

| Mode | out=16 | out=128 |
|------|--------|---------|
| **SAVER** exact | 3/3 True | **1/3 True** ❌ |
| LMCache exact | 3/3 True | 3/3 True |
| APC exact | 3/3 True | 3/3 True |
| Native exact | 3/3 True | 3/3 True |

**SAVER 在 out=128 时有正确性问题**：seed 41,43 输出分叉（prefix 93/694 chars 匹配后偏离），seed 42 正确。LMCache/APC/Native 全部正确。这是 SAVER 特有的长 decode 缺陷，可能与 decode 阶段 KV block 的准入/驱逐策略有关。

### 4.5 矩阵 E：策略消融（multi_round, C_mid=2048, P_high=0.38, out=16）

| Config | Cold TTFT | Warm TTFT | Throughput |
|--------|-----------|-----------|------------|
| full SAVER | 252 ms [225-317] | 205 ms [154-227] | 1382 tok/s |
| no_ghost_ftrl (LRU) | 256 ms [252-339] | 204 ms [189-227] | 1360 tok/s |
| no_admission | **175 ms** [161-206] | 184 ms [152-196] | 1377 tok/s |

- **Ghost/FTRL vs LRU**：在当前 workload 下差异极小（cold 252 vs 256ms），未观察到稳定收益
- **no_admission**：冷 TTFT 显著更好（175 vs 252ms），说明当前准入策略可能过于保守、拒绝了对性能有益的 block

## 5. 上下文扩展

全部四种模式统一使用 multi_round/gpu=0.40/out=16：

| Context | SAVER | LMCache | APC | Native |
|---------|-------|---------|-----|--------|
| 4096 | 0 errors ✅ | 0 errors ✅ | 0 errors ✅ | 0 errors ✅ |
| 6144 | 9 errors ⚠️ | 9 errors ⚠️ | 9 errors ⚠️ | 9 errors ⚠️ |
| 8192+ | 54 errors ❌ | 54 errors ❌ | 54 errors ❌ | 54 errors ❌ |

**上下文扩展倍数 = 4096/4096 = 1.0×**。四种模式均在 ctx=6144 时出现 15% 错误率，ctx=8192+ 时 90% 错误率。vLLM GPU KV 池容量是四种模式的共同上限：外部 offload 不能绕过 vLLM 活跃请求的 GPU KV 容量检查。

## 6. 赛题指标覆盖

### 6.1 性能（30%）

全部绝对指标见上文矩阵表。按 context/pressure/output/workload/mode 五维分层。

### 6.2 缓存命中

| 指标 | SAVER | LMCache | APC |
|------|-------|---------|-----|
| 物理 external_hit_tokens | ✅ 有数据 | N/A | N/A |
| demote/promote 计数 | ✅ 有数据 | N/A | N/A |
| SSD 读写 bytes | ✅ 有数据 | N/A | N/A |
| vLLM cached_tokens | 记录 | 记录 | 记录 |

SAVER external_hit_tokens：ctx=1024 约 23k，ctx=2048 约 23k，ctx=4096 约 20k（all multi_round）。

### 6.3 系统开销（20%）

每 run 记录 CPU RSS idle/peak/delta、GPU mem idle/peak/delta、SSD 读写、进程 I/O、启动时间。详见 single_result.json。

### 6.4 创新性（15%）

SAVER 特有指标：
- Ghost hit：仅在 SAVER multi_round 中发生
- FTRL 更新：仅在 SAVER full/no_admission 中发生（no_ghost_ftrl 关闭）
- Admission accepts/rejects：仅在 SAVER full 中发生（no_admission 全部接受）
- Policy feature availability：完整记录

### 6.5 工程质量（15%）

- exact_match 率：29/29 (multi_round), 1/4 (out=128 SAVER), N/A (anchor_loop)
- 请求错误：仅 expansion sweep 高 ctx 有 HTTP 400
- dirty：全部 false
- 无 vLLM 源码修改

## 7. 成立与不成立

### 历史原结论（均待按新门禁复验，不再视为成立）

1. SAVER 冷 TTFT 随上下文增长而下降（320→205→224ms），ctx=4096 时比 LMCache 快 21%（224 vs 285ms）
2. SAVER 吞吐随上下文增长改善良好（907→1642→2849 tok/s）
3. Ghost/FTRL 在线学习和准入决策在 multi_round 下真实执行
4. SAVER no_admission 冷 TTFT 优于 full SAVER（175 vs 252ms），准入策略可能过于保守
5. 四种模式上下文扩展受限于 vLLM GPU KV 池容量（1.0×）

### 原报告已知限制

1. **Ghost/FTRL 优于 LRU**：两者在当前 workload 下差异极小（252 vs 256ms），未观察到稳定收益
2. **SAVER 长 decode 正确性**：out=128 时存在正确性缺陷（2/3 False），需修复
3. **多模型/多 GPU/多拓扑**：仅 Qwen3-4B、单 GPU、world_size=1
4. **正式性能结论**：本报告为优化前基线，不是最终性能结论
5. **上下文扩展收益**：外部 offload 受限于 vLLM GPU KV 容量

## 8. 原始工件

- 路径：`tmp/pre-ljx-baseline-20260714-222927/`
- 矩阵：`formal-matrix/`（102 runs, 34 grids）
- 扩展：`expansion/expansion/`（各模式 ctx=1024-16384）
- 校准：`calibration/`
- 功能门禁：`functional-gates/`
- Manifest：`formal-matrix/summary.json`

## 9. 下一步建议

1. **修复 SAVER out=128 正确性缺陷**（Codex 负责）
2. **诊断 no_admission 比 full 更快的原因**：准入策略是否过于保守？（ljx 负责）
3. **Ghost/FTRL 在当前 workload 下无明显收益**：需不同 workload（recency_trap 等对抗模式）验证学习效果
4. **多模型/故障注入矩阵**：策略稳定后再做
