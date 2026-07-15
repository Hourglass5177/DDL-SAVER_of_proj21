# 2026-07-15 优化前基线交接

> **已被后续审计取代。** 本文中的性能、`no_admission`、`out=128` 和
> context-extension 结论不得继续引用。原因和新验证协议见
> `docs/analysis/2026-07-15-recovery-benchmark-audit.md` 与同日最新 handoff。

## 范围

在 commit `6c8b1a7`（实验脚本 `2481d04`）上完成 DDL-SAVER 优化前正式基线对比实验。比较 saver-offload / lmcache-cpu / apc / native 四种主模式，以及 no_ghost_ftrl / no_admission 消融。

## 环境

GPU: RTX 4090 24GB, Driver 595.58.03, CUDA 13.0
CPU: ~12 cgroup cores, RAM: ~90 GiB
SSD: XFS 50G /root/autodl-tmp
模型: Qwen3-4B, snapshot 1cfa9a7
vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11.0+cu130

## 关键结果

### 矩阵完成度
- 34/34 格子，102/102 runs
- 29 exact=True, 1 exact=False (SAVER out=128), 4 N/A (anchor_loop)
- 全部 metrics_git_dirty=false

### Context 分层核心数据（绝对指标）
| ctx | SAVER cold | LMCache cold | SAVER warm | LMCache warm |
|-----|-----------|-------------|-----------|-------------|
| 1024 | 320 ms | 105 ms | 228 ms | 65 ms |
| 2048 | 205 ms | 165 ms | 180 ms | 66 ms |
| 4096 | 224 ms | 285 ms | 93 ms | 71 ms |

ctx=4096 时 SAVER cold 比 LMCache 快 21%。

### 消融
- full SAVER: cold=252ms, warm=205ms, tp=1382
- no_ghost_ftrl (LRU): cold=256ms, warm=204ms, tp=1360
- no_admission: cold=175ms, warm=184ms, tp=1377

Ghost/FTRL vs LRU 差异极小。no_admission 冷 TTFT 显著优于 full。

### SAVER out=128 正确性缺陷
3 seeds 中 2 个 exact=False（seed 42 正确）。LMCache/APC/Native 全部正确。SAVER 特有。

### 上下文扩展
四种模式零错误上限均为 ctx=4096（1.0×）。vLLM GPU KV 池容量为共同上限。

## 工件

- 根目录：`tmp/pre-ljx-baseline-20260714-222927/`
- 矩阵：`formal-matrix/`（102 runs, 34 grids, summary.json）
- 扩展：`expansion/expansion/`
- 报告：`docs/analysis/2026-07-15-pre-ljx-baseline.md`

## 修改

- `experiments/run_pre_strategy_baseline.py`：实验编排脚本（新增）
- `tests/test_saver/test_pre_strategy_baseline.py`：7 项聚焦测试（新增）

## 局限

1. 仅 Qwen3-4B、单 GPU、world_size=1
2. Ghost/FTRL 在当前 multi_round workload 下未观察到优于 LRU
3. SAVER out=128 存在正确性缺陷
4. 上下文扩展受限于 vLLM GPU KV 容量
5. 未运行对抗 workload（recency_trap 等）

## 下一步

1. Codex：修复 SAVER out=128 正确性，审计扩展 sweep 的块估计逻辑
2. ljx：诊断 no_admission vs full 的冷 TTFT 差异，校准准入阈值
3. sql：系统稳定后运行压缩矩阵和对抗 workload
