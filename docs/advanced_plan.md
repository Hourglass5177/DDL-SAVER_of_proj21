# 后续结构计划

## 当前瓶颈

vLLM 的 GPU APC 能容纳主要活跃前缀时，CPU/SSD replacement 只影响少数阶段切换请求。现有
Connector 可以决定 CPU/SSD staging 和 promotion，但不能选择 GPU victim 或 admission，因此
策略层的动作空间不足以稳定扩大有效上下文。

## 下一阶段

在锁定的 vLLM 0.23.0 上增加最窄的 GPU APC admission/victim hook：vLLM 继续拥有 allocator、
ref count、free queue 和物理槽，SAVER 只接收候选完整 group 并返回 keep/demote/drop 决策；只有
真实应用的 victim 才反馈给 chain coordinator。先用 CPU-only 测试闭合调用语义，再在唯一云端
固定点比较 LRU 与 chain。

## 比赛指标映射

| 目标 | 当前实现与证据入口 | 下一缺口 |
|---|---|---|
| 有效上下文扩展 | GPU APC + CPU primary + SSD staging | 恢复正式容量边界 runner；接入 GPU victim 控制 |
| 吞吐/goodput | `native_runner` 的 request 与 total-token throughput | 恢复可持续 rate 边界搜索 |
| 物理命中 | 完成 GPU load 的 CPU/SSD 事件与 GPU-local prefix 合并 | 在 GPU hook 后保持同一物理口径 |
| 访问与迁移开销 | request TTFT/E2E 和 tier 事件 | 正式候选再汇总 CPU/RSS/GPU/SSD 开销 |

当前固定点、停止条件和下一条执行任务只以 `docs/current-status.md` 为准。
