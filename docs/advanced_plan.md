# 后续结构计划

## 当前瓶颈

GPU admission、custom victim、同步 GPU→CPU demote 和 CPU/SSD placement 已分别经过原生 Fast，
均未扩大连续物理 prefix。继续恢复这些动作只会重复已闭合的负结果。当前剩余瓶颈是三级数据面
仍会保留 inclusive 副本，以及迁移提交本身是否处于请求关键路径。

## 下一阶段

GPU APC patch 保持默认休眠，replacement 使用 vLLM 原生 LRU。下一阶段先从保留的原生工件证明
同一 placement 下存在可消除的数据移动或 inclusive-duplication 成本；只有证据闭合后，才实现一个
不重排 GPU victim、不复制 scheduler/allocator 的单变量数据路径候选。当前唯一任务、固定点和停止
条件只以`current-status`为准。

## 比赛指标映射

| 目标 | 当前实现与证据入口 | 下一缺口 |
|---|---|---|
| 有效上下文扩展 | GPU APC + CPU primary + SSD staging | 消除有证据的跨层重复；恢复正式容量边界 |
| 吞吐/goodput | `native_runner` 的 request 与 total-token throughput | 恢复可持续 rate 边界搜索 |
| 物理命中 | 完成 GPU load 的 CPU/SSD 事件与 GPU-local prefix 合并 | 保持同一物理口径审计新数据路径 |
| 访问与迁移开销 | request TTFT/E2E 和 tier 事件 | 正式候选再汇总 CPU/RSS/GPU/SSD 开销 |

当前固定点、停止条件和下一条执行任务只以 `docs/current-status.md` 为准。
