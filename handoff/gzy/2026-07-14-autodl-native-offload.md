# 2026-07-14 原生 Linux 数据面验证

## 范围

在 AutoDL 原生 Linux（RTX 4090, 24 GiB, 90 GiB cgroup RAM, vLLM 0.23.0）上完成 DDL-SAVER `saver-offload` 主路径的强制测试序列。

## 起止 commit

`f795227` → `48e59fd`（新增 `--kv-cache-dtype` runner 参数）

## 环境摘要

| 项目 | 值 |
|------|-----|
| GPU | RTX 4090, 24 GiB, Driver 595.58.03, CUDA 13.2 |
| RAM | cgroup 有效 90 GiB (物理 1 TiB) |
| SSD | XFS /root/autodl-tmp 50G |
| 软件 | Python 3.12.13, torch 2.11.0+cu130, vLLM 0.23.0, LMCache 0.4.7 |

## 结果

### 阶段1：单元测试 — 190 passed ✅

### 阶段2：1.7B smoke — 4/4 exact, demote=109 ✅

### 阶段3：4B tier_stress 三级链路

| 模式 | 功能 | MLT effective | 判定 |
|------|------|---------------|------|
| off | 17/17 exact, demote=202, promote=8, ext=128 tokens | native (disabled) | ✅ |
| auto | 同上 | native (fallback: int8 dtype) | ✅ |
| on | 启动失败 | N/A (crash) | ✅ 明确失败 |

**MLT 阻塞根因**：vLLM 0.23 将 KV cache tensor 创建为 torch.int8，MLT 仅支持 float16/bfloat16/float32。即使 `--kv-cache-dtype bfloat16` 也不生效。

### 阶段4：SSD 持久化与 Corruption ✅

- 跨服务复用：固定 SSD root 两次运行均通过
- Corruption：破坏 1 个 .saver → promote 8→6，exact 仍 true（checksum 正确拒绝）

### 阶段5：诊断性能（SAVER_LOAD_VERIFY=off）

cold TTFT=125ms, warm TTFT=190ms, throughput=2070 tok/s
warm > cold（ctx=2048 下 SSD 恢复成本 > 重算）

## 修改

`48e59fd`: `feat: add --kv-cache-dtype runner parameter for MLT compatibility` — `saver_bench.py` +6 行

## 工件

`/root/proj21/tmp/autodl-native-20260714-173758/` — 58 files, MANIFEST.sha256

## 结论边界

**可成立**：三级链路闭环、MLT fallback 正确、SSD 持久化/corruption 正确、单元测试无回归

**不可成立**：原生 MLT 性能（资格检查未通过）、正式性能（LOAD_VERIFY=1）、多GPU/多模型、SSD 故障注入

## 风险与下一步

1. MLT 与 int8 KV cache 兼容性 — 阻塞原生 MLT 证据
2. warm > cold TTFT — 需更长 context 重新评估
3. Ghost/FTRL=0 — 需 multi_round workload
4. 待 Codex 审核后推进正式矩阵和消融

详见：[docs/analysis/2026-07-14-autodl-native-offload.md](../../docs/analysis/2026-07-14-autodl-native-offload.md)
