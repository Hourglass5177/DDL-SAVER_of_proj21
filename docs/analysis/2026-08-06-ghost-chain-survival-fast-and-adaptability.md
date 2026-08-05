# Ghost chain-survival Fast与适应性套件审计

> 历史失败检查点。本文末尾登记的Ghost证据门控下一步已由独立候选完成；最新结果见
> [Ghost证据门控接管Candidate Fast](2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

## 技术摘要

`ghost-chain-survival.v1`证明了本轮结构方向有明显价值，但尚不能进入heldout或原生A/B。唯一校准点
相对LRU增加`40,320`连续prefix tokens（`+21.516393 pp`）；使用冻结外部action-cost代理并扣除
同步selector增量后，逻辑净值仍提高`2.298200 s`，完整decision P95仅为同窗口LRU control的
`1.061434x`。成本双门通过。

随后一次性运行的7点适应性套件合计增加`127,360`连续prefix tokens（按总eligible tokens计算
`+9.297328 pp`），6/7点不退化。高压稳定、渐变漂移、RAG、Agent工具分支和同对话模型切换均为
正；低压稳定点与LRU严格持平。唯一硬失败是增长型对话`-2,512 tokens / -2.303404 pp`，超过
预登记`-1 pp`单点guardrail，因此整个套件为No-Go。

失败不是在线学习整体失效，而是接管条件不完整：增长对话的bounded prefix future control相对LRU
headroom为0，策略却在424次决策中421次偏离LRU，而全程只有3次成功Ghost召回。下一版结构应让
在线策略的接管强度由已完成的有效Ghost证据驱动；缺少证据时保持LRU。禁止回到EWMA常数、seed、
rate、容量或v13式渐进调参。

## 八个固定点给出的证据

连续prefix增量均以各点同一quality/headroom中的LRU为baseline；LRU没有作为候选重新运行。表格比
图更适合这里的8个固定类别和精确门禁核对，因此不另画趋势图。

| 固定点 | 角色 | bounded prefix-control headroom | 候选连续prefix增量 | 结论 |
|---|---|---:|---:|---|
| `multi-tenant-abrupt-recall` | calibration | `+17.930328 pp` | `+40,320 / +21.516393 pp` | 成本双门通过 |
| `low-stable-long-prefix` | 低压guardrail | `0.000000 pp` | `0 / 0.000000 pp` | LRU旁路正确 |
| `high-stable-hot-cold` | 高压稳定 | `+9.206372 pp` | `+40,496 / +18.161596 pp` | 显著为正 |
| `gradual-drift` | 渐变漂移 | `+10.493511 pp` | `+56,448 / +15.061475 pp` | learn/shift/recall均为正 |
| `rag-long-doc` | 长文档RAG | `+15.542763 pp` | `+27,216 / +15.542763 pp` | 达到当前控制结果 |
| `conversation-growing-prefix` | 增长对话 | `0.000000 pp` | `-2,512 / -2.303404 pp` | 单点guardrail失败 |
| `agent-tool-branch` | Agent分支 | `+1.724138 pp` | `+2,688 / +1.293103 pp` | 小幅为正 |
| `agent-model-switch` | 同对话模型切换 | `+4.451567 pp` | `+3,024 / +1.682692 pp` | recall `+4.963235 pp` |

7点套件的LRU与候选连续prefix tokens分别为`609,984`和`737,344`，分母为`1,369,856`
eligible prefix tokens。聚合收益和6/7覆盖说明chain heat、快慢EWMA、Ghost召回及高压在线接管的
组合具有跨场景适应性，不再是旧canonical trace上只影响multi-tenant的局部现象。

## 成本Fast同时提高命中价值和逻辑净值

成本固定点绑定clean `45440d0d3a2f0077a313910fdd7b47bad14af996`、CPU0、
`PYTHONHASHSEED=0`及trace SHA `5f8ee3e...85be`。LRU指标从quality工件carry-forward，
`lru_replay_run_count=0`。冻结cost profile SHA为`84ea511e...a83c`，其原始身份仍是旧
`abf2d7c`、Qwen3-4B、context4096、16-token block；recompute和CPU-load P50分别为
`1202.045125`和`215.898007 us/block`。

- 连续prefix增量的毛价值代理：`2.485091 s`；
- candidate/LRU同步selector总墙钟：`0.191748 / 0.004857 s`；
- selector增量：`0.186891 s`；
- 扣除selector增量后的相对逻辑净值：`+2.298200 s`；
- candidate/同窗口LRU可比完整decision P95：`1.065060 / 1.003416 ms`，比值`1.061434x`。

该计算只回答“增加的连续prefix价值是否足以覆盖新增selector开销”。共享context、apply和回放开销
不单方扣给候选；完整decision只作3x guardrail。它不是GPU完成、有效上下文扩展倍数、吞吐、goodput
或延迟A/B。

## 增长对话失败来自无证据接管

增长对话由三个逐轮扩展的session组成。LRU在这个顺序复用结构上已经达到当前64窗口future control，
不存在可观察的淘汰headroom。候选普通命中只少48 tokens，但连续prefix少2,512 tokens，且损失全部
集中在shift阶段（`-5.164474 pp`）；这说明少量错误淘汰发生在首缺口前，放大成较大的可用prefix损失。

候选在该点有424次容量决策、421次非LRU选择，却只有3次成功Ghost召回。相比之下，高压稳定、渐变、
RAG和模型切换分别有`5,356 / 13,902 / 1,383 / 893`次成功Ghost召回。当前策略只用resident pressure
决定是否越过LRU旁路；它没有区分“缓存很满但Ghost反馈证明可学习”和“缓存很满但LRU已接近最优”。

因此下一结构方向是证据驱动接管，而不是调整热度公式：

1. 用已完成Ghost recall的有界快慢统计估计当前学习证据密度；
2. 证据不足时硬LRU，证据形成后才让chain heat逐步获得决策权；
3. 概念漂移时快统计负责迅速接管，慢统计保留recall能力；
4. 只读Signal先验证它能在增长对话恢复LRU，同时不抹掉校准、高压、漂移和RAG收益；
5. 未同时满足该双侧条件前，不接生产、不跑heldout或原生。

这保留在线学习“高压和可学习竞争越强、收益越明显”的核心特点，同时为低headroom高压力场景增加
数据驱动的LRU退路。

## 模型切换暴露并闭合了测量链缺陷

`agent-model-switch`首次候选执行在进入策略前为N/A：analysis workload混合1-byte与2-byte逻辑块，
共享replay helper错误地把“同一KV-group数”收紧为“所有逻辑块bytes完全相同”。放宽仅接入
analysis-only chain runner；canonical production replay仍保持单一geometry合同。

修复后又发现高压策略固定返回一个victim，当所选旧块小于待释放bytes时会触发LRU fallback。当前
实现保持`O(window)`：单扫可独立释放足够bytes的候选并应用学习排序；确需多victim时硬LRU补足。
聚焦验证`23 passed`，只重跑先前N/A的模型切换点一次，得到`+3,024 / +1.682692 pp`、fallback 0；
没有重跑其余6点或LRU。

这个结果仍只代表“显式共享byte pool、KV-group数相同”的逻辑筛选。若原生部署是一进程一模型且缓存
隔离，不能把该点冒充跨模型物理竞争或吞吐收益。

## 方法、限制和停止结论

- 所有输入来自同一`policy-workload.v1` parent-chain IR；phase/scenario/tenant只用于事后切片，策略
  只读取`PolicyAccessEvent`、`EvictionContext`和已完成`ReplayFeedback`。
- 候选保持64物理块窗口、`O(window)`选择、有界metadata/Ghost/cohort状态、事务化chain finish及无
  未来信息。RAG发生57次Ghost容量淘汰，但最终count等于capacity而未溢出；正常有界替换不是失败。
- 7点suite summary SHA为`8f410ed6...cd794`；calibration Signal/net SHA为
  `4d7ef0b0...18f80`和`1ae9a699...bf295`。
- 这些trace是analysis-only合成固定点，没有真实tokenizer、GPU load completion、并发调度或原生
  吞吐测量；外部成本profile也不与当前commit/context重新绑定。
- 适应性suite因增长对话超过`-1 pp`guardrail正式No-Go。停止当前v1 Candidate路线，不repeat、不扫
  参数、不运行heldout、原生A/B、goodput或容量搜索。

下一步只允许先做“Ghost证据驱动接管”的静态/Signal设计：必须在不降低五个正收益高压点和校准点
核心收益的前提下，把增长对话恢复到LRU附近。若廉价Signal不能同时做到，停止该候选家族并转向新的
策略结构。
