# gzy 交接索引

本索引只指向当前仍有参考价值的分支级交接信息，不能替代源码、测试或稳定文档。

| 条目 | 范围 |
|---|---|
| [2026-07-24-repository-closeout.md](2026-07-24-repository-closeout.md) | 当前仓库收尾、promotion原生闭环、策略/LRU配对结果和下一阶段停止条件 |
| [2026-07-23-native-p6-minimal-gates.md](2026-07-23-native-p6-minimal-gates.md) | P6原生故障/并发/partial/trace最小资格、工件限制与P7/P8停止点 |
| [2026-07-23-service-gate-evidence-producers.md](2026-07-23-service-gate-evidence-producers.md) | 同边界shared-flight、partial-prefix逻辑位置、正常请求终态和原生下一步 |
| [2026-07-23-repository-consolidation-and-native-gates.md](2026-07-23-repository-consolidation-and-native-gates.md) | 仓库/入口收敛、证据因果加固、测试分类与原生最小门禁停止条件 |
| [2026-07-22-data-layer-structural-optimization.md](2026-07-22-data-layer-structural-optimization.md) | run slab、共享promotion flight/取消、部分prefix、公平LRU、trace v2和scorecard交接 |
| [2026-07-19-4096-hotpath-remediation.md](2026-07-19-4096-hotpath-remediation.md) | 4096定点P1-P7、tail批处理、MLT异步mapping与auto相对性能门禁 |
| [2026-07-18-data-path-telemetry-v4.md](2026-07-18-data-path-telemetry-v4.md) | schema v4请求级准入/promotion与异步SSD来源遥测，供4096定点诊断使用 |
| [2026-07-18-digest-boundary-correction.md](2026-07-18-digest-boundary-correction.md) | 跨缓存边界摘要误判更正、正式goodput合同修复与同边界APC复验任务 |
| [2026-07-18-apc-trace-pair-diagnostic.md](2026-07-18-apc-trace-pair-diagnostic.md) | APC/native cross-boundary摘要诊断历史证据；不是payload或性能结论 |
| [2026-07-18-native-adaptive-diagnostic-remediation.md](2026-07-18-native-adaptive-diagnostic-remediation.md) | 原生adaptive诊断runner修复、2048/4096定点限制与后续门禁 |
| [2026-07-18-formal-mixed-trace-contract.md](2026-07-18-formal-mixed-trace-contract.md) | 正式mixed-80锁定trace合同、请求身份与场景覆盖 |
| [2026-07-17-adaptive-benchmark-remediation.md](2026-07-17-adaptive-benchmark-remediation.md) | 版本化在线trace、逐请求正确性、同窗口资源开销和原生P0留项 |
| [2026-07-17-data-production-budget.md](2026-07-17-data-production-budget.md) | 请求级store/backing准入、sticky有界升级、后台I/O预算和原生定点证据 |
| [2026-07-17-prefix-reservation-and-recompute-cost.md](2026-07-17-prefix-reservation-and-recompute-cost.md) | Prefix原子CPU预留、有界多owner、同context重算成本和4096原生诊断 |
| [2026-07-17-native-cpu-fast-path.md](2026-07-17-native-cpu-fast-path.md) | MLT主机页C++快路径、原生严格门禁及2048/4096聚焦诊断 |
| [2026-07-16-data-path-performance-remediation.md](2026-07-16-data-path-performance-remediation.md) | promotion组装、SSD恢复过载保护、shared mmap治理和原生定点性能整改 |
| [2026-07-16-ssd-hotpath-and-goodput.md](2026-07-16-ssd-hotpath-and-goodput.md) | SSD热路径整改、工作集边界修正和四模式固定负载短板 |
| [2026-07-15-native-metrics-calibration.md](2026-07-15-native-metrics-calibration.md) | 原生四模式资格、负载校准、promotion活锁修复和断线续测点 |
| [2026-07-15-competition-metrics-remediation.md](2026-07-15-competition-metrics-remediation.md) | 四项比赛核心指标合同、goodput与有效工作集搜索入口 |
| [2026-07-15-recovery-benchmark-audit.md](2026-07-15-recovery-benchmark-audit.md) | 长输出恢复正确性、统一workload预算和旧性能/消融/扩展结论撤销 |
| [../../docs/analysis/2026-07-14-native-policy-and-fault-gates.md](../../docs/analysis/2026-07-14-native-policy-and-fault-gates.md) | clean原生策略闭环、MLT strict与三种SSD定点故障门禁 |
| [2026-07-14-policy-data-contract.md](2026-07-14-policy-data-contract.md) | 数据层/策略层统一合同、真实动作、Ghost反馈和下一轮原生门禁 |
| [../../docs/analysis/2026-07-14-native-auto-strict-gate.md](../../docs/analysis/2026-07-14-native-auto-strict-gate.md) | clean原生Linux `auto` MLT双向物理硬门禁报告 |
| [2026-07-14-physical-evidence-gates.md](2026-07-14-physical-evidence-gates.md) | Codex事件复核纠偏、三级/MLT物理硬门禁和持久化终态验证 |
| [2026-07-14-native-p0-clean-rerun.md](2026-07-14-native-p0-clean-rerun.md) | clean原生P0结果及Codex复核后的有效证据边界 |
| [2026-07-14-persistence-gate-repair.md](2026-07-14-persistence-gate-repair.md) | SSD精确key遥测、集合重放门禁和原生报告纠偏 |
| [2026-07-14-persistence-mlt-remediation.md](2026-07-14-persistence-mlt-remediation.md) | 稳定hash、canonical MLT、SSD失败遥测整改及WSL验证 |
| [2026-07-14-autodl-native-offload.md](2026-07-14-autodl-native-offload.md) | 原生Linux旧证据复核；保留单服务三级闭环，撤回持久化/corruption/int8根因结论 |
| [2026-07-14-native-offload-mlt.md](2026-07-14-native-offload-mlt.md) | 原生OffloadingSpec主路径、完整块SSD、MLT门禁和干净WSL三级证据 |
| [2026-07-13-data-first-remediation.md](2026-07-13-data-first-remediation.md) | 数据所有权、三级链路、benchmark证据和WSL连续门禁整改 |
| [2026-07-13-autodl-baseline.md](2026-07-13-autodl-baseline.md) | AutoDL历史诊断；原摘要已更正，不得作为正式性能结论 |
| [2026-07-13-dynamic-test-environment.md](2026-07-13-dynamic-test-environment.md) | 正式云环境能力下限、逐run环境采集和压力矩阵校准规范 |
| [2026-07-13-audit-remediation.md](2026-07-13-audit-remediation.md) | 系统审计、本地整改、WSL功能门禁和AutoDL留项 |
| [2026-07-12-repository-and-validation.md](2026-07-12-repository-and-validation.md) | 仓库治理、此前WSL证据和决赛准备风险 |

开始任务前先读最新条目，再用 `git status --short --branch` 确认工作树和分支。旧条目在内容已稳定归纳进 `docs/progress/` 且满足 `handoff/README.md` 的清理条件后可以删除。
