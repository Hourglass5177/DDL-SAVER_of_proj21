# DDL-SAVER 当前状态

> 2026-08-08。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

## 性能结论冻结

2026-08-08 workload/runner/metric 审计发现旧固定点由等长平坦 prefix、相邻重复、跨 phase
并发和错误复用分母主导。此前发布的 `tiered-second-touch-exchange.v1` 数字降级为诊断记录，
不能再支持多会话增长、有效上下文扩展、渐进适应或一般命中率结论。capacity boundary 与 reuse
rate 在新的单变量合同和原生 A/B 完成前均无正式结论资格；当前 chain 状态为 No-Go。

## 已完成且不重做

- vLLM OffloadingSpec 上的 CPU primary、SSD staging、完整块 promotion 和物理事件已闭合。
- 当前可复核的旧原生 raw authority 中，无 GPU hook 的 chain 为 119,664 个物理连续 prefix tokens，
  LRU 为 115,200；旧文档中的 `+8,416` 没有对应 raw 工件，不再作为 authority。该固定点结果只
  保留为历史物理行为诊断，不是当前 workload 的性能证据。
- 旧 replay、PACE、ARC、TierJoint、分析 trace、same-boundary、restart/MLT 资格和历史文档已退休；
  不恢复、不重跑。
- 活跃公开策略收敛为 `lru` 与 `chain`；canonical suite 删除了重复的 abrupt、uniform pressure
  和同-prefix probe，收敛为六个互补点：tier 增长压力、conversation 暂停恢复、agent branch、
  低压稳定、冷热扫描和 gradual drift。
- 仓库清理审计已恢复比赛披露、第三方许可证、容量/goodput 边界编排和必要数据层行为；旧历史
  过程目录、第二套数据路径和内容摘要工件仍退休。
- SSD run-slab 保留整批原子发布/提交、有界并行 stripe、读写公平、提交异常回收、损坏 backing
  失效和 promotion stall fail-open；关键物理终态事件在进程终止前落盘。
- vLLM 0.23.0 补丁、`SAVEROffloadingConnector`、单 group GPU admission/victim hook、64 项窗口和
  selected→applied closure 已实现；云端聚焦测试 44 项通过。
- GPU admission 已与 CPU second-touch staging 解耦。修复点 4,560/4,560 blocks 进入 APC、bypass=0；
  CPU 继续 adaptive + deferred，聚焦测试 24 项通过。

## 当前任务

GPU admission 根因修复和唯一原生 Fast 已完成；当前没有获准继续运行的性能实验。

## 下一步

1. 保留 GPU write-admit-all 修复：它恢复了旧 CPU-chain 的全部收益且没有数据面回退。
2. 下一次结构 Go 应给 GPU victim 传入真实 request ownership，并补 GPU-tier hit/recall feedback；
   CPU/GPU Ghost 状态需要分层，不能继续依赖全局 `_current_chain_generation`。
3. promotion fallback 与 GPU 修复分离处理；不因本轮结果调 admission 阈值或扩大测试矩阵。
4. 若以后获得新的性能实验授权，必须先用真实 tokenizer 物化当前六点 workload，并以完全相同
   run contract 运行 LRU/chain；只有连续 prefix 严格提高且 request/total-token throughput 均不
   回退时才恢复性能结论。

## 停止条件

- 原失败已解释：CPU frontier 用在计算完成后的 GPU APC publication，1,980 bypass blocks 没有节省
  计算或请求期显存，只制造 prefix 空洞，导致 91,504 tokens 和 goodput −31.085856%。
- 修复后连续 prefix 为 119,664，高于 LRU 115,200（+4,464）；request goodput 2.987184，高于
  2.980417；total-token throughput 11,757.557377，高于 11,730.919389；TTFT/E2E 均改善，48/48
  输出一致且物理来源有效。
- GPU victim 共 113 次决策，70 次证据不足走 LRU，43 次应用 73 blocks；结果与旧无 GPU hook chain
  的 119,664 tokens 相同，因此本轮收益是 admission 根因修复，尚不能归功于 GPU selector。
- 修复 run 有 3 次 `cpu_allocation_unavailable` fallback；旧无 GPU hook chain 同样为 3，LRU 为 2，
  不是本轮新增，但绝对 fallback=0 guardrail 未通过。因此不重复 run、不进入容量/吞吐/heldout。
- 修复 authority：`/root/autodl-tmp/gpu-apc-admit-all-ce34c39-20260807/competition.json`。

正式容量与可持续 RPS 只由 `experiments.run_competition_metrics` 编排同一个 `native_runner`；不在
GPU hook 工作中另造 runner 或 workload。

## 停止条件

- hook 需要复制 allocator、绕过 ref count 或让 SAVER 直接改物理槽：停止并缩窄接口。
- 非完整 KV group 被选择、未应用 victim 产生学习反馈、正命中没有完成 GPU load：停止修复。
- 固定点物理连续 prefix 不严格高于 LRU，或 request throughput / total-token throughput 低于 LRU：
  结束该结构，不扫参数、seed、rate 或容量。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
- phase 是执行 barrier；下一 phase 的任何请求不得早于上一 phase 全部完成。
- reuse 分母只使用 tokenizer 验证的完整 block LCP；缺少 cached detail 或 external telemetry 时 N/A。
- tier workload 的 nominal GPU/CPU/SSD 区间只用于设计校验；正式资格还必须同时观测到完成的 SSD
  store，以及 recall 请求对应的 `ssd_promotion`，否则结果标记为 tier pressure 不合格。
