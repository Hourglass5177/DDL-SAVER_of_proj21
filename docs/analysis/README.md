# 分析与证据索引

本目录保存仍需逐项审阅的详细分析和原生证据。动态结论先看
[当前状态](../current-status.md)，稳定阶段概括看[progress](../progress/README.md)。

当前策略事实以8月5日Ghost-PACE v6–v8改革审计为准：v8 clean checkpoint `45e7eec`
已通过source成本拒绝门，但唯一canonical Fast的49,381次victim与LRU逐次相同，连续prefix
同为`1,168,704 / 59.443359375%`，净节省低LRU `3.455186 s`，已Fast No-Go。路由审计定位到
prefix-role utility按逻辑块event衰减，在长请求中进入eviction窗口前即归零；D159/D160分别记录
算法时标缺陷与测试证据缺口。v9改为finish-only request-chain generation时钟后信号实际生效，
但唯一canonical连续prefix低LRU`2,624 / -0.133464 pp`，净节省低`5.677971 s`，已Fast No-Go。
v10只读审计已判定shadow-only不能修复失败proposal；下一步只实现“双侧resident-shadow + 连续
prefix衰减频度proposal”的联合候选。纯LRU、bounded Belady和action cost继续由只读authority
继承，Candidate、heldout与vLLM原生策略A/B均未运行。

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
| [Ghost-PACE v6–v10改革、实现与审计](2026-08-05-ghost-pace-v6-policy-reform-audit.md) | 调用链/状态所有权、历史方案、前沿研究、v6 Fast、v7 source No-Go、v8/v9 Fast、v10双侧反事实与prefix频度计划、D137–D167 | v9 Fast No-Go；v10只解锁聚焦实现，不解锁任何性能运行 |
| [历史证据索引](historical-evidence-index.md) | 被删除旧analysis的主题、状态和保留教训 | 逐字原文从Git历史读取 |

## 证据规则

- `analysis`不是自动有效的比赛结论。必须核对commit、dirty、环境、命令、trace、原始工件、
  manifest、正确性和资源归属。
- 后续代码触及相同状态机时，旧原生证据只保留历史有效性。
- 诊断数字不能冒充正式性能；单次运行不能证明稳定收益。
- 已撤销、被取代或只在旧数据面成立的报告不继续留在活跃目录，避免被新agent误用。
