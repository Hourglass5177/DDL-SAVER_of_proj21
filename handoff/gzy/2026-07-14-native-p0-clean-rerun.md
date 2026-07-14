# 2026-07-14 Clean P0 复验交接

## 范围

在原生 Linux (RTX 4090, CUDA 13.0) 对 commit `22cd883`（clean worktree, `metrics_git_dirty=false`）执行完整 P0 门禁：单元测试 → off 三级基线 → 三运行持久化/corruption → MLT auto/on。本轮修复了 SSD 事件口径（`ssd_store_published`、`skipped_existing`、`ssd_evict_complete`）和门禁脚本（事件集合重放对账）。

## 关键结果

### 全部通过

- **单元测试**：208 passed（含新增 7 项持久化集合测试）
- **clean off 三级基线**：17/17 exact, demote=194, promote=8, external=128, dirty=false
- **三运行持久化与定点 corruption**：`persistence_gate.json` status=**passed**，三 run exact，跨服务 112 key 复用，事件/索引/文件三账一致，target key checksum rejection + quarantine
- **MLT auto (BF16)**：effective=mlt, D2H engine=mlt (3 batches, 202 blocks), exact, dirty=false
- **MLT on (BF16)**：effective=mlt, D2H+H2D engine=mlt, exact, dirty=false, 无 fallback

### 事件级持久化证据

| 项目 | 值 |
|------|-----|
| run1 keys | 202 |
| run2 reused (load before store) | 112 |
| run2 new completed | 204 |
| run2 skipped_existing | 0（无重复物理发布）|
| 最终索引/文件数 | 406 |
| corrupt key | `59309ae7...:g0` |
| quarantine | 1 .bad 文件 |
| 三次 exact | [true, true, true] |

## 环境

- GPU: RTX 4090 24GB, Driver 595.58.03, CUDA 13.0
- CPU: ~12 cgroup cores, RAM: ~90 GiB cgroup
- SSD: XFS /dev/md127
- commit: `22cd883`, **dirty=false**

## 工件

- 根目录：`tmp/native-p0-clean-20260714-200632/`
- Manifest：`tmp/native-p0-clean-20260714-200632/MANIFEST.sha256`（488 文件）
- 完整报告：`docs/analysis/2026-07-14-native-p0-clean-rerun.md`

## 修改

无源码修改。所有测试在 clean commit `22cd883` 上运行。

## 注记

- `SAVER_LOAD_VERIFY=1` 功能配置，不用于性能结论
- auto 模式 `external_hit_tokens=0` 但 `promote=10`：为指标口径问题，exact match 成立
- 单 GPU、单 KV group、BF16 非量化

## 下一步

1. Codex 复核 P0 证据，决定是否进入关闭 LOAD_VERIFY 的重复性能诊断
2. `auto` 模式 external_hit_tokens 口径复核
3. 多模型/拓扑矩阵和故障注入
