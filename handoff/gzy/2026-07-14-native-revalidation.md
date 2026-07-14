# 2026-07-14 原生 Linux 持久化、MLT 复验交接

## 范围

在原生 Linux (RTX 4090, CUDA 13.0) 对 commit `32f0478` 执行强制测试顺序：单元测试 → 1.7B smoke → 4B 三级链路 → 跨服务持久化 → MLT off/auto/on 分类。这是 `0abac5b` 持久化/MLT 修复后首次原生 Linux 复验。tracked files 与提交一致，但 worktree 因未跟踪备份目录记录为 dirty。

## 关键结果

### 通过

- **单元测试**：201 passed
- **1.7B smoke (mlt-mode=off)**：4/4 exact, demote=54, SSD write>0
- **4B 三级 off 基线**：17/17 exact, demote=189, promote=6, external_hit_tokens=128, SSD 双向 I/O
- **跨服务 key 复用**：run2 在首次 store 前成功 load 了 112 个 run1 的 SSD block（load before store 时序验证通过）
- **MLT auto (BF16)**：effective=mlt, logical_dtype=torch.bfloat16, storage_dtype=torch.int8 (canonical byte page), quant_mode=0, exact match **← 首次原生 Linux MLT 成功**
- **MLT on (BF16)**：CUDA guard 通过，无 fallback，exact match
- **MLT off (BF16)**：native handler 基线，exact match

### 失败/部分通过

- **持久化文件计数断言**：run1 有 189 个持久 key；run2 先复用其中 112 个，再新持久化其他 200 个逻辑 key，文件数因此增至 389。Codex 源码复核确认 vLLM 内容 hash 不依赖物理 block ID；失败根因是“run2 文件数必须不变”的断言错误，不是 block hash 非确定性。
- **Corruption 门禁**：因 run2 断言失败未执行。

## MLT 分类

| 模式 | Requested | Effective | Guard | exact | 判定 |
|------|-----------|-----------|-------|-------|------|
| off | off | native (disabled) | N/A | ✅ | 基线确认 |
| auto | auto | **mlt** | ✅ | ✅ | **修复验证通过** |
| on | on | **mlt** | ✅ | ✅ | **严格门禁通过** |

## 环境

- GPU: RTX 4090 24GB, Driver 595.58.03
- CUDA: 驱动上限 13.2, PyTorch runtime 13.0
- CPU: 128核宿主, cgroup有效~12核
- RAM: 90 GiB cgroup有效
- SSD: XFS /dev/md127
- torch 2.11.0+cu130, vLLM 0.23.0, LMCache 0.4.7

## 工件

- 根目录：`tmp/native-revalidation-20260714-192235/`
- Manifest：`tmp/native-revalidation-20260714-192235/MANIFEST.sha256`（279 个文件）
- 完整报告：`docs/analysis/2026-07-14-native-revalidation.md`

## 已知限制

- `metrics_git_dirty=true`：已知备份目录 `docs/analysis_old/` 和 `handoff_old/` 导致；本轮不能称为正式 clean 证据
- 所有运行在 `SAVER_LOAD_VERIFY=1` 下且每模式只有单样本，不能解释性能差异
- only world_size=1, single KV group, BF16

## 修改

DeepSeek 无源码修改。所有测试使用 commit `32f0478` 的 tracked 源码运行，但 worktree 不是 clean。

## 下一步

1. Codex 为 SSD 事件补充 completed/skipped-existing/evicted key，并把门禁改为事件集合重放
2. 移出仓库内未跟踪备份，在真正 clean worktree 上重跑完整 `run_persistence_gate.py` 和 run3 corruption
3. clean 复验 MLT auto/on 功能；P0 通过后才安排关闭 `SAVER_LOAD_VERIFY` 的重复性能诊断
4. P0 稳定后扩展多模型/拓扑矩阵
