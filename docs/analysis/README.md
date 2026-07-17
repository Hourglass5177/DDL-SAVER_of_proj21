# 分析与审计索引

本目录保存跨阶段、可长期引用的技术分析。实时执行状态和临时命令放在 `handoff/`，已完成阶段成果放在 `docs/progress/`。

| 文件 | 用途 | 状态 |
|---|---|---|
| `2026-07-17-adaptive-workload-benchmark-audit.md` | 在线自适应真实负载、正式benchmark、公平性和系统开销整改 | 当前benchmark与测试集改造合同 |
| `2026-07-16-ssd-hotpath-and-goodput.md` | SSD事务阶段耗时、工作集reference修正和固定负载短板 | 当前性能诊断与下一优化入口 |
| `2026-07-15-native-metrics-calibration.md` | 四模式资格、固定SLO校准和并发promotion活锁修复 | 当前原生校准证据；正式边界待续 |
| `2026-07-15-competition-metrics-remediation.md` | 四项比赛指标定义、采集和边界搜索方法 | 当前指标合同 |
| `2026-07-15-recovery-benchmark-audit.md` | 恢复正确性基准、跨模式公平性和旧pre-LJX结论复核 | 当前benchmark方法审计，原生定向门禁已通过 |
| `2026-07-13-system-audit.md` | 当前完整系统审计、问题编号、整改方案和验收矩阵 | 主审计报告 |
| `2026-07-14-native-p0-clean-rerun.md` | clean原生Linux三级链路、持久化/corruption与MLT事件复核 | 历史run及Codex纠偏 |
| `2026-07-14-native-auto-strict-gate.md` | 修复后`auto` MLT双向物理硬门禁 | 当前单卡BF16功能证据 |
| `2026-07-14-native-policy-and-fault-gates.md` | 原生策略反馈闭环、特征可用性和三种SSD定点故障 | 当前策略/故障功能证据 |
| `finals-readiness.md` | 决赛准备的高层优先级摘要 | 背景摘要，以主审计报告为准 |

审计项只有在代码、测试和要求的运行环境证据均满足后才能标记为完成。需要 AutoDL 的任务不得以 WSL 结果关闭。
