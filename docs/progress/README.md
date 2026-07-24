# 阶段性进展索引

本目录保留压缩后的项目阶段记录。早期逐日记录、旧模拟器和旧策略实现已归档到`archive/legacy/`；当前目录只保留少量稳定入口，便于评审快速理解项目演进。

## 阶段记录

| 文件 | 阶段 | 摘要 |
|------|------|------|
| `001-baseline-and-simulator.md` | 基线与模拟器 | 建立KVblock、tier和策略实验台 |
| `002-vllm-lmcache-validation.md` | vLLM/LMCache验证 | 跑通Qwen、vLLMAPC和LMCache基础环境 |
| `003-connector-v1-and-policy.md` | ConnectorV1 | 实现文件payload、BlockKey和初版策略 |
| `004-real-system-repair.md` | 真实系统修复 | 修复真实vLLM链路中的保存、命中和metadata问题 |
| `005-payload-and-hit-path.md` | payload与命中路径 | 建立正命中语义和真实回填检查 |
| `006-benchmark-matrix.md` | Benchmark矩阵 | 构建多模式、多workload和AutoDL测试流程 |
| `007-native-v2-control-plane.md` | v2控制面 | 引入catalog、movement和policy engine |
| `008-v2-dataplane-and-packed.md` | v2数据面 | 引入memory store、packed payload和GPUcopy adapter |
| `009-saver-on-lmcache.md` | SAVER-on-LMCache | 收敛为LMCache数据面思想+SAVER控制面的主线架构 |
| `010-repository-governance-and-final-prep.md` | 决赛准备 | 整理协作规范、证据边界和决赛优先级 |
| `011-system-audit-remediation.md` | 系统审计整改 | 修复事务/完整性/SSD/metrics并通过WSL真实回填门禁 |
| `012-data-first-three-tier.md` | 数据优先三级链路 | 收敛CPU所有权、demote-before-drop、SSD完整性和可信runner |
| `013-native-offload-and-mlt.md` | 原生offload主路径 | 通过OffloadingSpec go/no-go，完成完整块SSD、MLT门禁和干净WSL三级证据 |
| `014-policy-data-contract.md` | 策略数据合同 | 统一真实信号、动作、Ghost反馈和策略遥测边界 |
| `015-competition-metrics-contract.md` | 四项核心指标 | 物理命中、分层延迟、有效工作集与SLO goodput合同 |
| `016-native-metrics-calibration.md` | 原生指标校准 | 四模式资格、三级资源校准和并发promotion活锁修复 |
| `017-ssd-hotpath-and-benchmark-correction.md` | SSD热路径与benchmark修正 | 两种持久化语义、阶段遥测、工作集reference和固定负载诊断 |
| `018-data-path-performance-remediation.md` | 数据路径性能整改 | promotion生命周期、恢复过载保护、runner资源治理和原生痛点定点复验 |
| `019-native-cpu-fast-path.md` | MLT主机页快路径 | 窄C++ pack/unpack、有界staging池、严格三级门禁及2048/4096性能边界 |
| `020-prefix-reservation-and-recompute-cost.md` | Prefix恢复与成本接入 | 完整prefix原子预留、有界多owner、同context真实重算成本及4096剩余瓶颈 |
| `021-data-production-budget.md` | 数据生产预算 | 请求级store/backing准入、sticky有界升级、后台I/O预算和原生定点整改 |
| `022-adaptive-benchmark-and-system-overhead.md` | 自适应Benchmark | 版本化真实场景trace、逐请求正确性、同窗口资源和Pareto合同 |
| `023-4096-hotpath-and-mlt-auto-gate.md` | 4096热路径与MLT门禁 | tail遥测批处理、异步mapping、MLT/native相对性能门禁与排队归因 |
| `024-data-layer-structural-optimization.md` | 数据层结构优化 | run slab/条带I/O、共享promotion flight、公平LRU、正式trace v2与直接scorecard |
| `025-repository-consolidation-and-native-gates.md` | 仓库与门禁收敛 | 清理失效入口/工件、加固证据因果与工件身份、建立原生最小门禁 |
| `026-service-gate-evidence-producers.md` | 服务级证据生产器与P6验收 | 同边界shared-flight、部分prefix、锁定v2 trace连通性及原生证据边界 |
| `027-main-dataplane-closeout.md` | 主数据面收尾 | 退休旧数据面、固化codec/模块边界、闭合promotion 30秒stall并建立策略/LRU配对合同 |

## 使用约定

- 本目录记录已完成且可长期引用的阶段成果，不充当实时任务看板。
- 当前分支、命令、验证结果、风险和下一步工作记录在已提交的`handoff/`，索引见`handoff/README.md`。
- 主线代码入口为`SAVEROffloadingSpec`（`src/integration/vllm/offloading/`）和`src/runtime/saver_bench.py --connector-mode saver-offload`；旧Connector/runtime/storage/payload数据面已从活跃树退休。测试、运行方式和证据边界以`docs/reproduction.md`、`experiments/EXPERIMENT_GUIDE.md`和README为准。
- 当前收尾结果、原生证据边界和后续停止条件见
  `docs/analysis/2026-07-24-repository-closeout-execution-plan.md`与
  `docs/analysis/2026-07-24-native-closeout-qualification.md`；更早的系统审计和简版准备
  清单只作背景参考。
