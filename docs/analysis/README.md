# 分析与证据索引

本目录保存仍需逐项审阅的详细分析和原生证据。动态结论先看
[当前状态](../current-status.md)，稳定阶段概括看[progress](../progress/README.md)。

当前策略事实以8月5日结构改革审计为准。v8–v11均已各自一次Fast或source No-Go；
最终链锚候选v12在clean `b9ed45b`上的唯一canonical Fast中，普通与连续prefix都与冻结LRU逐字
相同：`1,168,704 / 59.443359375%`。其total-wall多`19.565298 s`，冻结外部成本代理净节省变为
`-2.791262 s`；P95仅`1.493768x`且fallback为0，说明失败来自零质量收益叠加额外策略成本。
v12和整条Ghost-PACE渐进路线已终止，不做v13、repeat、heldout或原生A/B。结构级candidate-local
生存排序器也已完成唯一Signal：相对LRU连续prefix仅`+16 / +0.000814 pp`、高压力增益0、逻辑净
节省`-45.434451 s`，Signal/Fast均No-Go。随后唯一window-local SIEVE控制49,215/49,381次仍选择
LRU头，连续prefix、普通命中、高压力和六场景增益全为0，也已冻结。最后的双Ghost自适应CPU
incoming admission在clean `1d124e4`完成唯一流式固定点：决策P95仅LRU的`0.203751x`、逻辑净节省
代理为`3.464536x LRU`，但连续prefix反而`-26,272 / -1.336263 pp`，高压力和五类场景退化。
因此整个本轮queue/admission路线也已冻结，不做v2、repeat、heldout或原生A/B；纯LRU、bounded
Belady和cost继续由authority继承。随后`causal-prefix-leaf-signal.v1`在49,367次容量决策中实际
执行48,340次窗口内后代叶动作，但连续prefix只增加`112 / +0.005697 pp`，高压力只
`+0.009494 pp`，收益全部来自`shift/multi_tenant`。局部叶优先/cohort微改革也已Signal No-Go，
不做v2或学习器补丁。随后请求链transition在实现前被乐观上界否决：即使直接使用policy不可见的
`prefix_group`，在线Markov top-1/top-4也只有`43.42%/45.30%`，低于cohort recency的`56.78%`；
scenario转移却达`93.87%`，显示trace编排混淆。下一改革若继续，必须先决定是否新增生产可得、因果
且非未来的cache-class/workflow hint合同。该入口随后也已证伪：理想scenario类别在严格64窗口的
49,381次决策中`non_lru_count=0`，命中严格不变；既有multi-tier证据又显示online/LRU物理结果相同且
没有SSD有价值块竞争。最后full-resident Belady未来oracle扫描全部455块也只比LRU高
`54,832 tokens / +2.788900 pp`、减少6.88% LRU miss tokens，证明当前trace不存在较大策略收益空间。
紧凑`headroom-audit`复现了冻结结果，并自动报告实际容量压力及首缺口反馈密度：49,381次LRU淘汰
虽全部发生在occupancy pressure 1.0，13,219次回访却只有104次影响连续prefix。随后本分支已独立完成
`policy-workload.v1`的8点适应性suite，并在高压力、高headroom负载上证明Ghost chain在线结构可行动。
无证据门控v1因增长对话单点`-2.303404 pp`而No-Go；独立修复候选
`ghost-chain-survival-evidence-gated-takeover.v1`在clean `c1238231`上通过8点Fast：相对LRU连续prefix
`+161,760 tokens / +10.387555 pp`，八点全部非负，calibration逻辑净代理`+2.119182 s`。当前为
Candidate Go，但尚未授权heldout或原生有效上下文/吞吐A/B。

## 当前详细报告

| 报告 | 作用 | 边界 |
|---|---|---|
| [原生收尾资格](2026-07-24-native-closeout-qualification.md) | `f5c3ea7`的故障、三级恢复和MLT分类 | 不覆盖后续promotion变更；不是性能收益 |
| [promotion复验与策略配对](2026-07-24-promotion-native-and-policy-pair.md) | 30秒缺陷闭环及`c0c57ce`配对事实 | online/LRU物理结果相同，未证明策略收益 |
| [赛题对齐与测试精简审计](2026-07-26-contest-alignment-and-test-audit.md) | 赛题权重、数据层缺口、开发反思和测试价值 | 不解冻正式性能；下一步仍需书面Go |
| [结构性数据路径修复报告](2026-07-27-structural-data-path-fix-report.md) | geometric store frontier、run-slab向量读取及原生固定点 | 已证明命中供给；尚未证明有效上下文倍数或饱和吞吐提升 |
| [ljx策略新路线审计](2026-07-29-ljx-policy-route-audit.md) | SIEVE、TinyLFU、LHD、专家混合与离线回放的代码和论文审计 | 方向有条件采纳；生产与原生实验仍为No-Go |
| [策略回放Stage 0实现](2026-07-29-policy-replay-stage0.md) | 策略无关访问流、oracle隔离、CPU回放、diagnostic decision及source对账 | 本地骨架已实现；current snapshot和原生资格未完成 |
| [策略Stage 1本地实现](2026-07-31-policy-stage1-implementation.md) | 首轮结果诊断、连续prefix/net评估、heldout、adapter与native snapshot | 合同已实现；后续已有calibration成本工件，heldout/current snapshot/native A/B仍未完成 |
| [ARC-LRU有界窗口v2](2026-08-02-arc-lru-window-v2.md) | 修复旧bounded ARC隐藏状态越界、反馈事务与窗口分析器 | 本地合同已闭合；旧窗口收益不能继承，云端v2证据见后条 |
| [ARC-LRU v2云端确定性复验](2026-08-03-arc-lru-window-v2-cloud-repeat.md) | 两遍canonical bounded回放、source重算、旧v1逐decision和选择计时对账 | 语义稳定且fallback为0；命中无提升，无cost/native资格 |
| [LRU、ARC-LRU v2与Belady校准对比](2026-08-03-policy-calibration-lru-arc-v2-belady.md) | 原生成本画像、四组两遍回放、full/bounded source-first消融及空间收口 | v2 bounded命中微升但净节省低于LRU；calibration No-Go |
| [Ghost-PACE策略改革实现与Fast审计](2026-08-04-ghost-pace-implementation-and-contract-audit.md) | v1 No-Go证据、v2反馈编译Prefix-Frontier实现、事务/证据缺陷、WSL/云端/模型身份分层和分级计划 | v2聚焦`16 passed`且同机source较v1显著降本；仍只作诊断，下一步为新commit canonical Fast |
| [Ghost-PACE v2 Fast与Frontier修复审计](2026-08-05-ghost-pace-v2-fast-and-frontier-repair.md) | v2 canonical No-Go、action cost与环境身份、请求级根因、D75–D86和v3单点Go | v2连续prefix`-992`且净节省低LRU `5.039932s`；只授权长上下文frontier尺度修复 |
| [Ghost-PACE v3/v4/v5 Fast与链价值审计](2026-08-05-ghost-pace-v3-fast-and-chain-value-audit.md) | v3/v4/v5 canonical No-Go、D87–D136、冻结LRU继承、Prefix-Break、feedback ledger、PCCL实现/裁决及v6责任混合设计入口 | v5连续prefix低于LRU且净节省双败；v6仅设计审计，未运行heldout/native A/B |
| [Ghost-PACE v6–v12改革、实现与审计](2026-08-05-ghost-pace-v6-policy-reform-audit.md) | 调用链/状态所有权、历史方案、前沿研究、v6–v12实现/Fast、D137–D188及路线终止 | v12连续prefix与LRU相同且净代理为负；整条渐进路线终止，转入结构改革审计 |
| [第一次策略层优化尝试复盘：Ghost-PACE v1–v12](2026-08-05-ghost-pace-v1-v12-retrospective.md) | 十二版演进、指标重心、失败根因、工程收获、数据/测试缺陷和下一阶段结构改革合同 | 阶段终结报告；不授权v13、repeat、heldout或原生实验 |
| [Ghost-PACE之后的策略结构改革](2026-08-05-policy-structural-reform-audit-and-plan.md) | KPI链、结构固定点、transition/cache-class、multi-tier及全局oracle上界 | 当前trace连full oracle也缺大收益空间；等待新workload/trace headroom，未接生产、heldout或原生A/B |
| [Ghost chain Fast与适应性套件审计](2026-08-06-ghost-chain-survival-fast-and-adaptability.md) | 新8点workload、calibration净值、7点适应性结果和增长对话失败归因 | v1汇总显著为正但增长对话`-2.303404 pp`，按guardrail No-Go |
| [Ghost证据门控接管Candidate Fast](2026-08-06-ghost-chain-survival-evidence-gated-takeover.md) | 8点顺序LRU重测、事务Ghost证据门控、修复候选结果与成本门 | 八点全部非负且汇总`+10.387555 pp`，Candidate Go；尚非原生上下文或吞吐证据 |
| [历史证据索引](historical-evidence-index.md) | 被删除旧analysis的主题、状态和保留教训 | 逐字原文从Git历史读取 |

## 证据规则

- `analysis`不是自动有效的比赛结论。必须核对commit、dirty、环境、命令、trace、原始工件、
  manifest、正确性和资源归属。
- 后续代码触及相同状态机时，旧原生证据只保留历史有效性。
- 诊断数字不能冒充正式性能；单次运行不能证明稳定收益。
- 已撤销、被取代或只在旧数据面成立的报告不继续留在活跃目录，避免被新agent误用。
