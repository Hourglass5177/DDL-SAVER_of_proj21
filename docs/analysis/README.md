# 分析与证据索引

本目录保存仍需逐项审阅的详细分析和原生证据。动态结论先看
[当前状态](../current-status.md)，稳定阶段概括看[progress](../progress/README.md)。

当前策略事实以8月5日Ghost-PACE v4 Fast为准：target event `51424`已修复历史错误victim，但
full calibration相对冻结LRU连续prefix只增加`3,920 / +0.199382 pp`，外部冻结成本净节省低
`5.544790s`，双门失败并停止。纯LRU、同输入bounded Belady和action cost由只读authority继承，
没有机械重跑。随后唯一一次默认关闭feedback-ledger诊断保持v4 decision semantic逐字相同，
PCCL-v5通过预注册信号入口门但尚未实现。v1/v2/v3与ARC-LRU v2的历史No-Go继续冻结；heldout与
vLLM原生策略A/B均未运行。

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
| [Ghost-PACE v3/v4 Fast与链价值审计](2026-08-05-ghost-pace-v3-fast-and-chain-value-audit.md) | v3/v4 canonical No-Go、D87–D123、冻结LRU继承、Prefix-Break、feedback ledger与PCCL入口审计 | v4双门失败；PCCL只获信号入口Go、尚未实现，未运行heldout/native A/B |
| [历史证据索引](historical-evidence-index.md) | 被删除旧analysis的主题、状态和保留教训 | 逐字原文从Git历史读取 |

## 证据规则

- `analysis`不是自动有效的比赛结论。必须核对commit、dirty、环境、命令、trace、原始工件、
  manifest、正确性和资源归属。
- 后续代码触及相同状态机时，旧原生证据只保留历史有效性。
- 诊断数字不能冒充正式性能；单次运行不能证明稳定收益。
- 已撤销、被取代或只在旧数据面成立的报告不继续留在活跃目录，避免被新agent误用。
