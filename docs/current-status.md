# DDL-SAVER 当前状态

> 2026-08-07。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

## 已完成且不重做

- vLLM OffloadingSpec 上的 CPU primary、SSD staging、完整块 promotion 和物理事件已闭合。
- `tiered-second-touch-exchange.v1` 在 Qwen3-4B、48×3904 input、32 output、3 RPS 固定点上，
  相对 LRU 增加 8,416 个物理连续 prefix tokens（+4.491120 pp）；request goodput +4.463120%，
  total-token throughput +0.110490%，48/48 输出一致，fallback 与 I/O error 均为 0。
- 旧 replay、PACE、ARC、TierJoint、分析 trace、same-boundary、restart/MLT 资格和历史文档已退休；
  不恢复、不重跑。
- 活跃公开策略收敛为 `lru` 与 `chain`，workload 收敛为 canonical parent-chain 输入。
- 仓库清理审计已恢复比赛披露、第三方许可证、容量/goodput 边界编排和必要数据层行为；旧历史
  过程目录、第二套数据路径和内容摘要工件仍退休。
- SSD run-slab 保留整批原子发布/提交、有界并行 stripe、读写公平、提交异常回收、损坏 backing
  失效和 promotion stall fail-open；关键物理终态事件在进程终止前落盘。

## 当前唯一任务

在锁定的 vLLM 0.23.0 源码上增加最窄 GPU APC admission/victim hook，把真实 GPU victim、
admission 和 applied closure 接入同一个 chain coordinator，使 SAVER 能统一决定 GPU keep、
CPU/SSD demote 与 drop。

## 下一步

1. 确定 vLLM GPU block pool 的 free queue、LRU victim 与 admission 调用点。
2. 增加只传不透明 block key、完整 group、ref/protected 状态和 applied victims 的 hook。
3. 先用 CPU-only 聚焦测试闭合动作语义，再在唯一云端固定点运行一次 LRU/chain A/B。

正式容量与可持续 RPS 只由 `experiments.run_competition_metrics` 编排同一个 `native_runner`；不在
GPU hook 工作中另造 runner 或 workload。

## 停止条件

- hook 需要复制 allocator、绕过 ref count 或让 SAVER 直接改物理槽：停止并缩窄接口。
- 非完整 KV group 被选择、未应用 victim 产生学习反馈、正命中没有完成 GPU load：停止修复。
- 固定点物理连续 prefix 不严格高于 LRU，或 request goodput / total-token throughput 低于 LRU：
  结束该结构，不扫参数、seed、rate 或容量。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
