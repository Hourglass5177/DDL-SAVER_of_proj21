# 2026-07-14 原生 Linux 持久化、MLT 复验交接

## 范围

在原生 Linux (RTX 4090, CUDA 13.0) 对 commit `32f0478` 执行完整的强制测试顺序：单元测试 → 1.7B smoke → 4B 三级链路 → 跨服务持久化 → MLT off/auto/on 分类。这是 `0abac5b` 持久化/MLT 修复后首次原生 Linux 复验。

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

- **持久化文件计数断言**：run1 和 run2 的 store key 交集为 0（189 vs 200 个完全不同的 key），导致文件数从 189 增至 389。根因：vLLM block 分配非确定性，相同 workload 产生不同的 `block_hashes`。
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

- `metrics_git_dirty=true`：已知备份目录 `docs/analysis_old/` 和 `handoff_old/` 导致
- 所有运行在 `SAVER_LOAD_VERIFY=1` 下，warm > cold TTFT 为预期行为
- only world_size=1, single KV group, BF16

## 修改

无源码修改。所有测试在 clean commit `32f0478` 上运行。

## 下一步

1. Codex 评估 vLLM block 分配非确定性对持久化门禁的影响
2. 在确定性保证后重跑完整 `run_persistence_gate.py`
3. 关闭 `SAVER_LOAD_VERIFY` 做 MLT vs native handler 诊断性能对比
4. 扩展多模型/拓扑矩阵
