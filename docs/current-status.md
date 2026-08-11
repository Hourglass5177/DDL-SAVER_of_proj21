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

## 当前唯一任务：六场景冻结矩阵

目标不是继续改策略，而是在相同正式profile下补齐不同场景的原生证据，确认多数场景有收益或不退化后冻结策略层。

共同profile：Qwen3-4B、`fp8_per_token_head`、Triton attention、3 RPS、32 output tokens、
`max_model_len=2048`、GPU/CPU/SSD=`160/192/224` blocks，LRU和chain两侧都显式
`--ssd-last-copy-admission`。同一场景两侧必须使用相同trace、phase barrier、arrival、模型和geometry。

已闭合且不重跑：

- `tier-growing-recall`：在线prefix正收益；
- `agent-branching-recall`：branch非退化。

只新增四点，均使用1-token非完整suffix，消除每请求4-block瞬态噪声：

| 场景 | 内容与阶段 | 角色 |
|---|---|---|
| `low-stable-long-prefix` | 单120-block root，stable重复12次 | 无压力回退guardrail |
| `rag-long-doc` | hot `96x2`，cold `30x12`；learn/shift/recall=`2/12/4` | 长文档扫描后恢复 |
| `high-stable-hot-cold` | hot `80x2`，cold `24x16`；learn/pressure/recall=`8/16/8` | 热对象与冷扫描 |
| `multi-tenant-abrupt-recall` | A/B/C/D各96 blocks；learn/shift/recall=`16/16/16` | 高频学习、突变与恢复 |

执行顺序按成本递增：low-stable -> RAG -> hot/cold -> abrupt。每点只运行一次LRU和一次chain；只有出现
至少`+16 physical prefix tokens`的点才允许一次chain-only repeat。不得修改block、rate、phase、capacity或
策略参数挽救结果。

## 继续与停止条件

每个新点必须全部请求成功、代表性输出正确、physical有效；声明tier的点还必须tier有效。chain相对LRU：

- low-stable physical prefix不得减少一个block；相等即通过；
- 其余点增加至少16 tokens记为正收益，相等记为非退化；减少一个完整block记为该点No-Go；
- request和token throughput均须达到LRU的95%；mean/P95 TTFT与E2E、RSS、GPU与SSD I/O如实报告；
- 不把fallback设成独立新门禁，但event failure或resource skip不能制造命中/吞吐收益。

六点中至少四点满足正确性、物理prefix和吞吐guardrail，且至少一个独立在线场景保持已闭合的prefix正收益，才可宣布
“多数场景有收益或不退化”。未达到则策略层不冻结，但也不调参；下一步只能从新的终态安全动作空间重新开始结构审计。

## 比赛对齐与范围

- 命中率只用真实物理prefix token；策略层当前可直接支持“高压增长复访下提高命中、异构branch场景不退化”。
- 有效上下文使用active-KV固定footprint lower bound单列，当前最佳为`>=1.805031x`；不声称任意模型最大上下文。
- 吞吐、TTFT/E2E、进程I/O和GPU峰值分别报告；当前目标允许用部分TTFT换取更大的命中或有效上下文收益，
  但不能突破95%吞吐guardrail。
- 透明集成目前是对锁定vLLM 0.23.0的最小补丁，不宣称无需任何框架修改；多模型、多硬件与统一官方benchmark
  尚无证据。

完成四点后只做一次Release检查、更新本页结果表、提交推送并清理云端临时worktree/进程。除非出现真实正确性故障，
不新增schema、hash、gate、恢复状态机或无关测试。
