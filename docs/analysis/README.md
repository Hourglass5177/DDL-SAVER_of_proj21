# 分析与审计索引

本目录保存跨阶段、可长期引用的技术分析。实时命令与执行状态放在`handoff/`，稳定阶段成果放在`docs/progress/`。历史报告只能说明对应commit和环境，不能覆盖当前源码或后续纠偏。

## 当前执行与合同

| 文件 | 用途 | 证据状态 |
|---|---|---|
| `2026-07-24-promotion-native-and-policy-pair.md` | 30秒promotion缺陷同trace原生复验、在线策略/LRU受控配对 | 缺陷闭合；配对合同通过；低压力下未证明策略收益 |
| `2026-07-24-native-closeout-qualification.md` | 最终候选的本地/原生回归、新增SSD故障与MLT分类 | native-copy与强制MLT三级门禁通过；C7关闭；promotion阻塞已闭合 |
| `2026-07-24-repository-closeout-execution-plan.md` | 模块边界、职责拆分、codec、legacy、剩余故障和最终测试准入 | promotion原生复验通过；正式性能仍待有效策略压力场景 |
| `2026-07-22-repository-consolidation-and-native-gates.md` | 仓库收敛、测试分类、服务级门禁和原生最小验证 | P0/P1/P4/P5/P6范围内完成；P2/P3深度治理转入2026-07-24计划 |
| `2026-07-17-adaptive-workload-benchmark-audit.md` | 正式在线trace、公平性、适应阶段和系统开销 | 当前benchmark/trace合同 |
| `2026-07-17-data-production-budget.md` | 数据生产预算、最小高信息量测试和停止规则 | 当前云端资源纪律 |
| `2026-07-17-prefix-reservation-and-recompute-cost.md` | prefix容量预留、有界多owner和真实重算成本 | 当前并发/准入设计依据 |
| `2026-07-17-native-cpu-fast-path.md` | C++主机页快路径和MLT/native边界 | 当前实现与限制 |
| `2026-07-16-data-path-performance-remediation.md` | promotion引用、run校验成本、竞争与mmap修复 | 当前结构性性能诊断入口 |
| `2026-07-16-ssd-hotpath-and-goodput.md` | SSD事务分段、固定负载短板和写放大 | 当前SSD成本诊断依据 |
| `2026-07-15-competition-metrics-remediation.md` | 四项比赛指标定义、采集和统计方法 | 当前指标合同 |
| `2026-07-15-recovery-benchmark-audit.md` | 缓存边界正确性和跨模式公平性 | 当前恢复benchmark合同 |
| `finals-readiness.md` | 高层风险和优先级摘要 | 背景摘要；具体执行以上述计划为准 |

## 历史功能证据

| 文件 | 证明范围 | 不证明 |
|---|---|---|
| `2026-07-14-native-auto-strict-gate.md` | 当时提交的单卡BF16 auto MLT双向功能门禁 | 当前默认MLT更快、多模型/多拓扑 |
| `2026-07-14-native-p0-clean-rerun.md` | 当时提交的三级、restart复用和corruption复核 | 当前提交服务级并发/故障矩阵 |
| `2026-07-14-native-policy-and-fault-gates.md` | 当时策略事件和三个安全hook定点 | 策略收益、真实crash/short-write/饱和 |
| `2026-07-14-autodl-native-offload.md` | 原生offload早期环境与功能记录 | 后续架构或性能结论 |
| `2026-07-14-native-revalidation.md` | 原生复验过程与MLT资格纠偏 | 后续clean P0复验已覆盖的最终结论 |
| `2026-07-13-system-audit.md` | 初次系统性问题清单与整改起点 | 已关闭问题的当前状态 |

## 已撤销或被覆盖的性能材料

| 文件 | 状态 | 使用规则 |
|---|---|---|
| `2026-07-15-pre-ljx-baseline.md` | 请求集合、filler和缓存边界不公平 | 只保留问题历史；禁止引用性能百分比 |
| `2026-07-15-native-metrics-calibration.md` | 旧固定SLO和容量边界，后续工作集审计已覆盖 | 只参考当时资格与失败现象 |
| `2026-07-13-autodl-baseline.md` | APC-first、模型/物理命中和结果口径存在后续纠偏 | 不进入决赛图表或当前性能结论 |

审计项只有在当前代码、聚焦测试和要求的原生运行证据均满足后才能标记完成。需要原生Linux的任务不得用WSL或历史工件关闭；报告之间冲突时，优先采用更晚且明确引用相同commit、trace和资源合同的审计。
