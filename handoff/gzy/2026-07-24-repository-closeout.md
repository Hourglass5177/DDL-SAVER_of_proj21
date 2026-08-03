# DDL-SAVER gzy当前执行交接

> 文件名保留首次建立日期；正文于2026-08-03更新为工作流v2检查点。详细实验事实由当前
> analysis保存，稳定阶段由progress保存，逐轮执行过程由Git历史保存。

## 1. Scope与Git基线

- 目标分支：`gzy`；工作流v2起点
  `gzy=develop=origin/gzy=origin/develop=394fcdff171cae5cf182476964def540ace60c24`且clean；
- 最新实验代码状态：`02831a5c4eb45b0588a2a0d785e651bfc40ad353`；之后只有文档/证据提交；
- 本轮范围：只调整AI Agent工作流及相关文档，不改系统源码、不运行测试或实验；
- 本地`AGENTS.md`与`CLAUDE.md`保持逐字一致、忽略且不提交。

实际HEAD和dirty状态始终以Git命令为准，不把计划提交提前写成事实。

## 2. 已完成且禁止重复

1. 唯一主数据面、SSD次层、promotion、MLT、策略适配和物理遥测已经收敛；旧数据面退休。
2. Qwen3-4B单GPU三级、persistence、shared-flight、partial-prefix、MLT和same-boundary正确性
   已有提交/工件。
3. 策略回放Stage 0/1和`arc-lru-window.v2`合同完成；核心严格200项、相关103项及静态检查
   已有证据。
4. LRU、v2 bounded/full和bounded Belady两遍成本校准完成；v2 bounded因净节省低LRU
   `6.682%`在calibration停止。
5. 五份可再生decision JSONL和临时成本trace在报告/SHA闭合后已清理，释放约`13.97 GB`；
   保留canonical access/oracle、原生成本、profile、manifest、evaluation和窗口报告。

完整校准见
[四策略成本校准](../../docs/analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

## 3. 工作流v2决策

优先级改为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

- 日常只读本地协作规范、`current-status`和受影响模块直接合同；其他文档按需进入。
- **Fast**默认执行受影响测试/最小检查及单次固定点，明显无收益即停止。
- **Candidate**只在超过预设收益阈值后执行重复A/B、guardrail和受影响状态机门禁。
- **Release**用于最终候选、合并检查点或对外结论，执行全套本地检查、相关原生资格和一次
  独立审计。
- 多Agent默认不使用Spark；只读/日志/测试/数值复核优先`Luna-max`，实现型Coder优先
  `Sol-high`或更高强度；模型未暴露时由主Agent处理或明确记录回退。
- restart、fault、concurrency、partial、MLT三模式和拓扑矩阵不再是每个修改的普遍前置条件，
  只按修改面或Release执行。
- 五项硬门禁继续保留：代表性输出正确、真实GPU完成才算命中、公平A/B身份一致、最小
  provenance、Git/凭证/进程/破坏性操作安全。

## 4. 文档与工件收缩

- 动态事实只写`docs/current-status.md`；实验指南不再维护动态“当前阶段”。
- analysis只写影响决策的详细证据，progress只写稳定里程碑，普通Fast迭代不写handoff。
- handoff只在长时间中断、云端连续run、重大实现、Release或提交/推送检查点更新。
- Fast保留command、核心环境、summary和trace身份；Candidate增加关键raw/SHA、资源和正确性；
  Release保留完整raw、失败/N/A、资源、cleanup和审计索引。
- 每个性能方向长期保留baseline、best candidate和last useful failure。其他可再生raw只有在
  summary、SHA、可重建来源和精确删除清单闭合后才清理。

## 5. 当前策略结论

| 策略 | 连续命中率 | 选择elapsed | 估算净节省 |
|---|---:|---:|---:|
| LRU bounded | 59.4434% | 0.5256 s | 71.7281 s |
| v2 bounded | 59.4759% | 5.3581 s | 66.9352 s |
| v2 full诊断 | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU连续命中只多`640 tokens`，选择elapsed多`4.8325 s`，净节省低`6.682%`。
`decision_cpu_ns`是历史字段名，实际为选择区间墙钟elapsed。逻辑回放和成本代理不是原生性能。

## 6. 检查点收口

截至本检查点，工作流v2文档已收口。此后唯一任务、性能冲刺定义、专项Go和停止条件只看
`docs/current-status.md`；本handoff不授予或延续任何活动性能授权。

本轮未运行单元测试或实验。已通过：`AGENTS.md/CLAUDE.md`逐字一致、9份修改Markdown中的
46条相对链接、module boundaries、repository hygiene及`git diff --check`；独立只读auditor
复核工作流、动态Go、工件保留、Git/实验基线和安全边界为`NO-BLOCK`。
