# 2026-07-14 Clean P0 复验交接

## 范围

在原生 Linux (RTX 4090, CUDA 13.0) 对 commit `22cd883`（clean worktree, `metrics_git_dirty=false`）执行完整 P0 门禁：单元测试 → off 三级基线 → 三运行持久化/corruption → MLT auto/on。本轮修复了 SSD 事件口径（`ssd_store_published`、`skipped_existing`、`ssd_evict_complete`）和门禁脚本（事件集合重放对账）。

## 关键结果

### Codex复核后的有效结论

- **单元测试**：208 passed（含新增 7 项持久化集合测试）
- **clean off 三级基线**：17/17 exact, demote=194, promote=8, external=128, dirty=false
- **三运行持久化与定点 corruption**：`persistence_gate.json` status=**passed**，三 run exact，总复用112 key、首次新store前94 key，事件/索引/文件三账一致，target key checksum rejection + quarantine + 有效重发布
- **MLT auto (BF16)**：只证明effective=mlt资格和D2H engine=mlt (3 batches, 202 blocks)；无H2D、load=0、external=0，双向门禁未通过
- **MLT on (BF16)**：effective=mlt, D2H+H2D engine=mlt, exact, dirty=false, 无 fallback

### 事件级持久化证据

| 项目 | 值 |
|------|-----|
| run1 keys | 202 |
| run2 reused total / before first store | 112 / 94 |
| run2 new completed | 204 |
| run2 skipped_existing | 0（无重复物理发布）|
| 最终索引/文件数 | 406 |
| corrupt key | `59309ae7...:g0` |
| quarantine | 1 .bad 文件 |
| corrupt key最终状态 | 重算后有效重发布，replacement checksum有效 |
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

- `SAVER_LOAD_VERIFY=1`不会强制主`saver-offload`发生恢复，也不用于性能结论
- auto模式`promote=10`只到达CPU层；没有`cpu_to_gpu_complete`，exact来自重算，不是指标汇总问题
- 单 GPU、单 KV group、BF16 非量化

## 下一步

1. 先用runner `--require-mlt-roundtrip`硬门禁复验`auto`
2. 三级功能运行统一使用`--require-offload-roundtrip`，不再靠环境变量或人工读表判定
3. 多模型/拓扑矩阵和故障注入
