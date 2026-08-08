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
- GPU admission 已与 CPU second-touch staging 解耦。修复点 4,560/4,560 blocks 进入 APC、bypass=0；
  CPU 继续 adaptive + deferred，聚焦测试 24 项通过。

## 当前唯一任务

GPU victim 反馈闭环候选已完成实现与一次固定点验证，结果 No-Go；当前没有获准继续运行的性能实验。
未提交的候选保留用于审阅，不作为性能改进结论。

## 下一步

1. 保留已证明必要的 request ownership、真实 output completion、native eviction closure 和 GPU/CPU
   学习状态隔离；云端补丁、策略和 tier exchange 聚焦测试 30 项通过。
2. 下一次结构 Go 应把 GPU victim 与 CPU/SSD ready、transfer 和 keep/demote/drop 成本一起决策；当前
   chain 只按历史 heat 排 GPU victim，无法判断“保留 GPU-only 块”与“驱逐可低成本恢复块”的价值。
   最小固定顺序为 CPU-ready → SSD-ready → unbacked，同类再按 chain heat、深度和 LRU；不得在
   allocation 热路径增加同步迁移，也不能用尚未 ready 的 CPU insert 状态冒充可恢复 backing。
3. 在继续性能实验前，先将 exact-output reference 改为同一请求、同一执行边界的 reference，区分
   不同 APC/recompute 路径的数值分歧与真实 KV 数据错误；不得放宽完整 payload 和真实 load 门禁。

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
- 第二阶段继续条件：aggregate physical prefix 不低于 LRU，且 GPU-local prefix 严格增加或 CPU
  promotion 严格减少；goodput与total-token throughput不低于LRU，输出/物理来源有效，fallback不多于
  LRU。任一失败即停止，不扫容量、rate、seed或阈值；只允许修一次明确实现错误。
- 第二阶段固定点已运行：20 请求、960-block working set、3 RPS、GPU 727 blocks、CPU 1 GiB、SSD
  2 GiB。LRU GPU-local 为 38,400 tokens；chain GPU-local 为 34,560，另有 3,440 CPU physical
  tokens，合计 38,000，较 LRU 少 400。chain 在 request 0010 获得 3,440-token recall，却在 request
  0012 损失 3,824 GPU-local tokens，证明当前 heat-only victim 迁移收益不足。
- LRU 20/20 输出通过；chain 17/20，0012--0014 与 LRU exact-output reference 不同，因此 chain 的
  continuous-prefix、goodput和throughput结论无效。0015 在同一新 prefix 的 GPU-local 命中又与 LRU
  一致，server 无 load/allocator error；更强证据指向两个独立 server 在 GPU-hit/recompute 与 batch
  shape 不同后的低精度数值路径分歧，不支持直接宣称 payload 损坏，但正确性门禁仍未闭合。
- GPU 漏斗已闭合：4,900 completed accesses、1,440 Ghost recalls；15 次 evidence LRU、28 次 custom
  victim，custom 应用 69 blocks，native closure 应用 1,709 blocks。候选不是“没有进入 selector”，而是
  选择收益不足且缺少 tier/transfer 成本信息。
- 本轮 authority：`/root/autodl-tmp/gpu-feedback-ab-20260807/competition.json`及其 LRU/chain
  `result.json`、`requests.jsonl`和 scheduler event JSONL。两份可再生 2 GiB slab 已由 runner 清理。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
