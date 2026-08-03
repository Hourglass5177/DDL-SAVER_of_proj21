# 历史证据索引

本索引取代大量按日期堆叠、彼此口径冲突的旧analysis文件。逐字原文仍在Git历史中；删除
活跃副本不表示旧实验从未发生，而是防止历史结论被误当成当前事实。

## 状态定义

| 状态 | 含义 |
|---|---|
| `撤销` | 方法或证据边界不成立，禁止用于比赛结论 |
| `被取代` | 工程教训仍有价值，但实现或入口已退休 |
| `历史功能证据` | 当时提交有效，不能自动外推到当前提交 |
| `设计依据` | 已被长期文档吸收，原报告不再是执行入口 |

## 2026-07-13至2026-07-14

| 原文件主题 | 状态 | 保留结论 |
|---|---|---|
| AutoDL baseline、system audit | 被取代 | 暴露模型身份、假命中、逻辑/物理位置和指标问题；促成数据优先路线 |
| native offload、auto strict gate | 历史功能证据 | 证明早期三级链路和MLT门禁可行；不能覆盖当前SSD/codec提交 |
| native revalidation、P0 clean rerun | 历史功能证据 | 纠正canonical int8误判和持久化断言；数值不作当前性能依据 |
| policy/fault gates、persistence修复 | 设计依据 | 三账一致、checksum、corruption和策略合同进入当前设计 |

## 2026-07-15至2026-07-17

| 原文件主题 | 状态 | 保留结论 |
|---|---|---|
| pre-LJX baseline | 撤销为正式性能 | 固定trace、公平性和out=128诊断推动benchmark整改 |
| competition metrics、native calibration | 设计依据 | 四项指标、SLO goodput、资源采集和容量边界合同 |
| recovery benchmark audit | 设计依据 | 恢复正确性必须与同缓存边界GPU reference比较 |
| SSD hotpath、data path performance | 设计依据 | run/restart分离、写预算、promotion引用和分段成本 |
| native CPU fast path | 被取代 | 只保留窄C++页操作，不替换状态机或CUDA生命周期 |
| prefix reservation、recompute cost | 设计依据 | prefix预留、有界owner和实测重算成本 |
| data production budget | 设计依据 | 最小高信息量测试、停止规则、暂缓最终矩阵 |
| adaptive workload benchmark audit | 设计依据 | phase、trace身份、资源归属和适应性公平合同 |

## 2026-07-22

| 原文件主题 | 状态 | 保留结论 |
|---|---|---|
| repository consolidation and native gates | 被取代 | 主路径收敛、旧数据面退休和P0-P7框架已由7月24日阶段报告吸收 |
| finals readiness | 被取代 | 风险清单过时；当前Go/No-Go以`current-status.md`为准 |

## 当前保留的详细证据

- [原生收尾资格](2026-07-24-native-closeout-qualification.md)
- [promotion复验与策略配对](2026-07-24-promotion-native-and-policy-pair.md)

## 被删除报告的精确检索表

使用`git show <提交>:<原路径>`读取逐字原文。表中提交是该文件删除前最后一次修改提交，
用于快速定位，不表示该提交的全部代码或结论都继续有效。

| 原路径 | 最后修改提交 | 状态/当前替代 |
|---|---|---|
| `docs/analysis/2026-07-13-autodl-baseline.md` | `47c5da3` | 被取代；progress 001 |
| `docs/analysis/2026-07-13-system-audit.md` | `a2572fb` | 被取代；progress 001/历史教训 |
| `docs/analysis/2026-07-14-autodl-native-offload.md` | `a5ed5fa` | 历史功能；current-status证据分层 |
| `docs/analysis/2026-07-14-native-auto-strict-gate.md` | `e963aa2` | 历史MLT功能；当前MLT看7月24日报告 |
| `docs/analysis/2026-07-14-native-p0-clean-rerun.md` | `c4316ec` | **最近旧三运行通过证据**；运行代码`22cd883`，当前候选仍需复验 |
| `docs/analysis/2026-07-14-native-policy-and-fault-gates.md` | `a2572fb` | 历史故障/策略；当前fault合同看代码与复现说明 |
| `docs/analysis/2026-07-14-native-revalidation.md` | `22cd883` | 失败复验：run2旧断言失败、corruption未执行，不是通过证据 |
| `docs/analysis/2026-07-15-competition-metrics-remediation.md` | `8ba0b51` | 设计依据；progress 002 |
| `docs/analysis/2026-07-15-native-metrics-calibration.md` | `6eadf08` | 设计依据；progress 002 |
| `docs/analysis/2026-07-15-pre-ljx-baseline.md` | `c1ba67a` | 正式性能撤销；progress 002 |
| `docs/analysis/2026-07-15-recovery-benchmark-audit.md` | `111dbf5` | 设计依据；reproduction |
| `docs/analysis/2026-07-16-data-path-performance-remediation.md` | `6b52dac` | 设计依据；progress 003 |
| `docs/analysis/2026-07-16-ssd-hotpath-and-goodput.md` | `563aa60` | 设计依据；progress 003 |
| `docs/analysis/2026-07-17-adaptive-workload-benchmark-audit.md` | `656c50e` | 设计依据；trace/实验指南 |
| `docs/analysis/2026-07-17-data-production-budget.md` | `23124f0` | 设计依据；实验指南 |
| `docs/analysis/2026-07-17-native-cpu-fast-path.md` | `5a1727a` | 被取代；窄C++边界见design |
| `docs/analysis/2026-07-17-prefix-reservation-and-recompute-cost.md` | `f79c5c1` | 设计依据；progress 003/policy contract |
| `docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md` | `f5c3ea7` | 被7月24日执行记录和progress 004取代 |
| `docs/analysis/finals-readiness.md` | `a5ed5fa` | 过时风险摘要；current-status取代 |
| `docs/analysis/2026-07-24-repository-closeout-execution-plan.md` | `2898224` | P0-P8执行记录已归档，最终性能准入仍为No-Go；progress 004、current-status和Git历史取代 |

任何历史数字进入答辩或报告前，必须回到对应Git提交、原始工件、环境和命令重新审核。
