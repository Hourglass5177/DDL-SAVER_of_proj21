# Ghost证据门控接管：8点LRU重测与Candidate Fast

日期：2026-08-06

代码：`gzy@c1238231fa4832b6388f227f3b6cd56024911d16`，clean

候选：`ghost-chain-survival-evidence-gated-takeover.v1`

## 结论先行

workload/trace结构改造是成功的，先前的No-Go只针对无门控的
`ghost-chain-survival.v1`，不是对8点suite或Ghost在线学习路线的整体否定。v1在7个非校准点中
6点非负、汇总显著为正，但增长对话退化`-2,512 tokens / -2.303404 pp`，违反预登记的单点
guardrail，所以当时必须No-Go。

本轮没有调热度常数，也没有为增长对话写scenario特判，而是加入独立的“历史Ghost证据取得接管权”
结构：只有事务提交的已完成请求中，Ghost成功召回相对已淘汰物理块达到`1/64`证据阈值后，chain
heat才可接管64块LRU候选窗口；证据不足时硬退回LRU。该修复在8点固定suite中把增长对话恢复到
与LRU逐字一致，同时保留原v1总连续prefix增益的`96.47%`。

本轮8点LRU/headroom先按固定顺序各重跑一次，随后候选用相同输入各跑一次，无自动重试。最终：

- 8点LRU连续prefix：`609,984 / 1,557,248 = 39.170639%`；
- 候选连续prefix：`771,744 / 1,557,248 = 49.558195%`；
- 相对LRU：`+161,760 tokens / +10.387555 pp`；
- 八点全部非负，增长对话为`0`，两个Agent点均为正；
- calibration外部逻辑成本代理相对LRU净增`+2.119182 s`，decision P95比为`1.076046x`；
- fallback总数为0，所有状态表有界，RAG中的57次Ghost容量替换是达到1,024上限后的正常有界淘汰。

因此本候选通过预登记Fast门，结论是**Candidate Go**。这仍只是synthetic identity上的逻辑回放与
外部成本代理，不是原生有效上下文扩展、吞吐、goodput或平均访问延迟结论；heldout和原生A/B尚未
获本轮授权。

## 1. 为什么旧结果是No-Go

旧v1并不是“只有1/7退化，所以整体失败得不合理”。预登记guardrail的作用是防止平均值掩盖明显的
场景回归。增长对话本身LRU已经很强，bounded prefix future control的额外headroom为0；但v1在
424次压力决策中421次偏离LRU，仅得到3次Ghost召回，最终把连续prefix打低`2.303404 pp`。这说明：

1. workload确实识别出了一个真实的策略盲区；
2. 问题不是整个suite无效，而是策略在没有有效反馈时仍强行接管；
3. 直接忽略这个点会把“全方位适应性”降格为只看汇总平均数；
4. 针对根因做一次结构修复具有明确价值。

旧v1总增益为`+167,680 tokens`，修复后为`+161,760`，只让渡`5,920 tokens`，却消除了唯一负点。
这正是有价值的定向修复，而不是v13式不断调参数。

## 2. 修复语义

候选保留v1的chain heat、cohort快慢EWMA、bounded Ghost、64物理块LRU候选窗口和`O(window)`选择。
新增状态只记录已完成链的两类物理块计数EWMA：

- 已淘汰物理块；
- 后续被Ghost成功召回的物理块。

接管证据为`(fast_recalled + slow_recalled/4) / (fast_evicted + slow_evicted/4)`，阈值固定为
`1/64`，对应“一个候选窗口规模内至少观察到一次有价值召回”。只有成功feedback并在
`finish_chain`提交时才发布；abort丢弃整条待定证据。低pressure或证据不足都硬走LRU。

这不是scenario、phase、tenant或模型标签特判，也不读取未来信息。它保留在线学习的核心特点：
低资源、高竞争、Ghost反馈密集时迅速取得接管权；低压或反馈稀疏时不为“展示智能”而破坏LRU。

## 3. 新LRU基线与候选结果

执行环境为WSL2、CPython 3.12.13、Intel Core Ultra 9 185H、CPU 0、`PYTHONHASHSEED=0`。固定顺序
为低压稳定、高压稳定、突变校准、渐变、RAG、增长对话、Agent分支、模型切换。

| 固定点 | LRU连续prefix | 候选相对LRU | 修复前v1相对LRU | 结论 |
|---|---:|---:|---:|---|
| low-stable-long-prefix | 95,232 / 94.897959% | 0 / 0 pp | 0 | 低压硬LRU |
| high-stable-hot-cold | 42,240 / 18.943743% | +39,312 / +17.630597 pp | +40,496 | 保留97.08% |
| multi-tenant-abrupt-recall | 0 / 0% | +38,304 / +20.440574 pp | +40,320 | 保留95.00% |
| gradual-drift | 0 / 0% | +54,432 / +14.523566 pp | +56,448 | 保留96.43% |
| rag-long-doc | 43,008 / 24.561404% | +25,200 / +14.391447 pp | +27,216 | 保留92.59% |
| conversation-growing-prefix | 95,040 / 87.147887% | 0 / 0 pp | -2,512 | 负点完全修复 |
| agent-tool-branch | 194,304 / 93.472906% | +2,496 / +1.200739 pp | +2,688 | 正增益 |
| agent-model-switch | 140,160 / 77.991453% | +2,016 / +1.121795 pp | +3,024 | 正增益 |
| **合计** | **609,984 / 39.170639%** | **+161,760 / +10.387555 pp** | **+167,680** | **Candidate Go** |

7个可与旧adaptability工件直接对账的点，trace SHA、LRU完整状态和指标全部逐字段一致；calibration
也复现为LRU连续prefix 0。说明本轮基线不是因生成器漂移而“变好”。

增长对话的421次decision全部被证据门退回LRU，non-LRU decision为0；高压稳定、calibration、
渐变和RAG分别有`6,109 / 5,344 / 14,678 / 2,440`次取得接管权，证明修复没有把策略整体退化成
LRU。两个Agent点也分别有208和635次接管。

## 4. 成本与门禁

calibration使用冻结成本画像SHA
`84ea511e4f661c73c77319826ddfc11ab1b9c56220c0a54da1f8f69d8bc3a83c`。该画像来自旧
`abf2d7c`、context 4096，只能作为外部逻辑代理：

- 连续prefix增益：`+38,304 tokens`；
- 毛prefix价值：`+2.360836 s`；
- 增量selector墙钟：`0.241654 s`；
- 相对LRU逻辑净增：`+2.119182 s`；
- 候选/同窗口LRU comparable decision P95：`1.030199 / 0.957393 ms = 1.076046x`。

这里所有decision时间都是`time.perf_counter_ns`测得的墙钟elapsed，不是进程CPU时间。LRU没有在
cost adjudication中再次回放，`lru_replay_run_count=0`；它引用的就是本轮已闭合基线。

预登记门全部通过：每点不低于`-0.25 pp`，四个主要高收益点至少保留80%，两个Agent点为正，汇总
为正，fallback为0，状态有界，calibration净值高于LRU，decision P95不超过3倍。

## 5. 证据、工件与下一步

最小工件目录为
`experiments/results/ghost-chain-survival-evidence-gated-c123823/`，总计约6.9 MiB，没有生成大
decision trace。Material Passport SHA为
`59bcfd3a6bf9f9070db63abb07d34c70a1b772f8e07cfec7f3114b4358e7d863`；其中列出每点trace、quality、
signal SHA、运行次数、固定环境、精确指标和裁决。calibration net结果SHA为
`3cc6351ea4f3a08a1aaeb250159b070fd7998617e448bde283b2ecdad3ef832a`。

本轮到Candidate Go停止。合理的下一授权是二选一的最短路径：先做一次独立heldout suite验证泛化，
或直接在原生固定高压点测有效上下文扩展倍数和吞吐；后者更贴近项目最高指标，但需要先确保原生
workload与本逻辑suite的资源池、arrival和模型身份能够公平映射。没有新Go前不运行heldout、原生
A/B、goodput、容量搜索或参数矩阵。
