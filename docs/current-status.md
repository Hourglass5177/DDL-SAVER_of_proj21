# DDL-SAVER 当前状态（2026-08-12）

## 已完成且不重做

当前策略层冻结候选为：

`last-copy deterministic placement -> ordinary CPU chain residual learning`

- GPU APC保持vLLM原生LRU；production不注册GPU admission/victim hook。
- last-copy和source-slot事务先处理已有确定答案的三级放置动作。
- chain只在ordinary CPU最旧64项内，对完整、可安全释放的逻辑KV group学习排序；request clean finish
  提交反馈，abort丢弃。
- active-KV是独立数据面能力，只从CPU primary取得request-lifetime source lease；它的有效上下文收益不计入
  chain策略收益。
- FP8压缩保留，但所有正式LRU/chain A/B固定相同FP8表示、模型、trace、arrival和物理字节预算，压缩收益
  不计为策略收益。

已经退役并禁止通过调参复活：GPU soft-retention、GPU observation-only chain、CPU局部rank融合、cold-tail
probation、generic second-touch、direct SSD->GPU、promotion source consume/lease、reciprocal victim、active-KV
persistent tail/layer-local bank/shared-parent cohort/CPU-GPU collaborative attention及H2D overlap变体。历史设计、失败
和精确数值由Git保存，不再堆在本文件。

## 已闭合证据

### 在线学习策略

1. `tier-growing-recall`，Qwen3-4B、FP8/Triton、3 RPS、GPU/CPU/SSD=`160/192/224`：
   - LRU score `6,272`，chain两次均为`6,992`，正式增量`+720 physical prefix tokens`；
   - 全trace由`37,056`增至`38,400`，增量`+1,344 tokens`；
   - 两次chain request throughput相对LRU分别约`-0.24%/-0.40%`，满足95%相对guardrail；
   - 原始工件：
     `/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-b782e3d`与
     `/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-repeat-b782e3d`。
   - `cefe897`仅是后续source-slot数据面兼容性回归，不计作第二次独立策略复现。

2. `active-kv-tier-growing`统一公平点，commit
   `4853020b646abcb523e262585b7cf9c5fdfa29f6`：
   - LRU/chain/repeat均52/52、output/physical有效；active target均为156-block CPU source、1,152
     layer-forwards与`6,072,827,904` H2D bytes；
   - LRU score `8,192/10,192`，chain与repeat均`8,528/10,192`，即`+336 tokens / +3.2967 pp`；
   - 工件：`/root/autodl-tmp/active-kv-tier-growing-4853020b/gpu160-{lru,chain,chain-repeat}`；
   - LRU wall time有双峰，因此该点只证明物理prefix增益和吞吐不退化，不宣称稳定吞吐提升。

3. `agent-branching-recall`独立branch guardrail，工件
   `/root/autodl-tmp/agent-branching-heldout-c9a053a`：
   - LRU/chain均15/15、output/physical/tier有效；feedback与recall分别同为`1,408/1,728 tokens`，无命中增益；
   - request/token throughput `2.825190/3371.959 -> 2.833319/3381.660`（`+0.288%`）；
   - mean TTFT/E2E `85.721/397.009 -> 84.290/391.894 ms`，P95也均下降；
   - 进程写字节`160,866,304 -> 136,495,104`（`-15.15%`）。

### 确定性放置与有效上下文（独立归因）

- pairwise last-copy 192点：first-root两个barrier均`3,072/3,072`，全trace相对LRU
  `24,576 vs 16,896`（`+45.45%`），吞吐代价约`0.42%--0.63%`。这是确定性三级放置收益，
  不是chain学习收益。
- pairwise service-qualified working-set lower bound为`>=378/132=2.863636x`；C576 pure-placement lower
  bound为`>=576/132=4.363636x`，后者没有通过绝对goodput，不能写成服务能力或exact boundary。
- active-KV capacity工件
  `/root/autodl-tmp/active-kv-capacity-9fd966c/{gpu288-oracle-fixed,gpu160-active-candidate}`均3/3、输出同边界
  一致、physical有效。固定parent-chain完整请求footprint从vanilla 159页扩展到287页，证明
  `>=287/159=1.805031x` fixed-footprint lower bound；GPU288只作oracle，不作性能baseline或候选资源。

上述三类数字禁止相乘或相加。TTFT/E2E只作为服务延迟代理，不冒充平均KV访问延迟。

## 六场景冻结矩阵：完成

正式profile固定为Qwen3-4B、`fp8_per_token_head`、Triton attention、3 RPS、32 output tokens、
`max_model_len=2048`、GPU/CPU/SSD=`160/192/224` blocks；LRU和chain两侧都显式启用last-copy并使用
相同trace、phase barrier、arrival、模型和geometry。新四点均使用1-token非完整suffix。当前commit
`6c9c1b088909a6b71681b96802b1325b9d3fe586`的原生工件统一位于
`/root/autodl-tmp/strategy-matrix-6c9c1b0`。

| 场景 | chain/LRU评分phase物理prefix | request/token吞吐变化 | mean TTFT/E2E（LRU -> chain） | 结论 |
|---|---:|---:|---:|---|
| `tier-growing-recall` | `6,992/6,272` | 两次约`-0.24%/-0.40%` | 见既有工件 | 正收益、已复现 |
| `agent-branching-recall` | `1,728/1,728` recall | `+0.288%/+0.288%` | `85.721/397.009 -> 84.290/391.894 ms` | branch非退化 |
| `low-stable-long-prefix` | `21,120/21,120` | `+0.009%/+0.009%` | `51.128/350.462 -> 51.437/350.319 ms` | 无压力回退通过 |
| `rag-long-doc` | `3,072/3,072` | `+0.669%/+0.669%` | `94.351/384.305 -> 89.735/380.263 ms` | RAG扫描非退化 |
| `high-stable-hot-cold` | `5,120/5,120` | `+0.172%/+0.172%` | `63.576/365.471 -> 55.239/350.470 ms` | 热冷压力非退化 |
| `multi-tenant-abrupt-recall` | LRU `24,576/24,576` | 不比较 | 不比较 | output oracle失败，N/A |

前三个新A/B分别为12/12、18/18、32/32；代表性输出、physical以及适用的tier均有效，event failure和
parse error为空。GPU峰值均约9.37--9.40GB，RSS峰值约4.02--4.04GB；各自A/B的写字节相同或chain略低。
没有点触发`+16 tokens`，按预写规则不追加repeat。

abrupt点的LRU虽然48/48、physical/tier有效，但target的1536-token `cpu_primary`输出与同边界GPU reference
不一致；chain在发现后按登记PID安全停止。该点不得计入性能收益，也不通过改score、phase或probe掩盖。

最终是五个有正确性资格的场景全部正收益或非退化，其中tier-growing保留可复现的在线prefix正收益；六个计划点中
五个达到冻结目标，一个因输出正确性判为N/A。策略层到此冻结，不再用新权重、阈值或同一victim集合排序公式微调。

## 当前任务：无，策略层已冻结

Release检查为`263 passed`；compileall与`git diff --check`通过。云端最终矩阵工件和abrupt失败工件保留，
runner与vLLM进程已经清空。此后仅当发现新的终态安全动作空间及可辨识固定点时才重开策略研究。

## 比赛对齐与范围

- 命中率只用真实物理prefix token；策略层当前可直接支持“高压增长复访下提高命中、异构branch场景不退化”。
- 有效上下文使用active-KV固定footprint lower bound单列，当前最佳为`>=1.805031x`；不声称任意模型最大上下文。
- 吞吐、TTFT/E2E、进程I/O和GPU峰值分别报告；当前目标允许用部分TTFT换取更大的命中或有效上下文收益，
  但不能突破95%吞吐guardrail。
- 透明集成目前是对锁定vLLM 0.23.0的最小补丁，不宣称无需任何框架修改；多模型、多硬件与统一官方benchmark
  尚无证据。

完成四点后只做一次Release检查、更新本页结果表、提交推送并清理云端临时worktree/进程。除非出现真实正确性故障，
不新增schema、hash、gate、恢复状态机或无关测试。
