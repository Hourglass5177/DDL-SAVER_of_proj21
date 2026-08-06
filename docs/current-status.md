# DDL-SAVER 当前状态

> 2026-08-07。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

## 已完成且不重做

- vLLM OffloadingSpec 上的 CPU primary、SSD staging、完整块 promotion 和物理事件已闭合。
- 当前可复核的旧原生 raw authority 中，无 GPU hook 的 chain 为 119,664 个物理连续 prefix tokens，
  LRU 为 115,200；旧文档中的 `+8,416` 没有对应 raw 工件，不再作为 authority。
- 旧 replay、PACE、ARC、TierJoint、分析 trace、same-boundary、restart/MLT 资格和历史文档已退休；
  不恢复、不重跑。
- 活跃公开策略收敛为 `lru` 与 `chain`，workload 收敛为 canonical parent-chain 输入。
- 仓库清理审计已恢复比赛披露、第三方许可证、容量/goodput 边界编排和必要数据层行为；旧历史
  过程目录、第二套数据路径和内容摘要工件仍退休。
- SSD run-slab 保留整批原子发布/提交、有界并行 stripe、读写公平、提交异常回收、损坏 backing
  失效和 promotion stall fail-open；关键物理终态事件在进程终止前落盘。
- vLLM 0.23.0 补丁、`SAVEROffloadingConnector`、单 group GPU admission/victim hook、64 项窗口和
  selected→applied closure 已实现；云端聚焦测试 44 项通过。

## 当前唯一任务

GPU APC hook 实现已结束并在唯一 Fast 点判定 No-Go；当前没有获准继续运行的性能冲刺。

## 下一步

1. 保留最窄 vLLM 0.23.0 补丁、SAVER connector、applied closure 与漏斗遥测作为结构基础。
2. 下一次书面 Go 应重新设计 GPU 专属 admission：GPU 热路径不能直接复用 CPU second-touch frontier；
   优先区分“全量 admission + chain victim”与真正的跨层 keep/demote/drop 所有权，不做阈值扫描。
3. 新结构先跑同一个 3 RPS Fast 点；只有物理 prefix 和 goodput 同时超过 LRU 才进入容量/RPS。

## 停止条件

- 已触发停止条件：chain 只有 91,504 个物理连续 prefix tokens，低于继承 LRU 的 115,200
  （−23,696）；request goodput 2.053929，低于 2.980417（−31.085856%）。
- 输出 48/48 一致、物理来源有效、total-token throughput 11,758.927552 高于 LRU 11,730.919389，
  因而失败不是输出或总吞吐错误，而是 admission 破坏连续前缀并造成尾延迟。
- 漏斗证明 selector 确实运行：6,320 admission candidates 中 4,340 admitted、1,980 bypassed；
  63 次 victim decisions 中 24 次因证据不足走 LRU，39 次应用 114 blocks（33 demote、81 drop）。
  另有 2 次 `cpu_allocation_unavailable` promotion fallback，故也未满足 fallback=0。
- 不重复 chain、不运行容量、吞吐、heldout，不扫参数、seed、rate 或 GPU blocks。
- Fast authority：`/root/autodl-tmp/gpu-apc-fast-74bc370-20260807/competition.json`；raw events、
  requests、result 与 server log 保留，2 GiB 可再生 SSD slab 已删除。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
