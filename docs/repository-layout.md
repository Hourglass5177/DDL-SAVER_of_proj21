# 仓库目录与维护边界

本文说明当前提交仓库的活跃结构。每个活跃文件应归入下列一种类别；整理遵循保守原则，只删除确认无活跃引用、已有统一替代、无未迁移能力且无披露义务的内容。

| 类别 | 含义 |
|---|---|
| `main` | `saver-offload`主数据面、正式指标和正式trace入口 |
| `shared-policy` | 仅通过`PolicySignals`/`SAVERDecision`服务主路径的策略组件 |
| `legacy` | 已从活跃树退休、只在Git或历史报告中保存的旧数据面 |
| `diagnostic` | 单问题、高信息量的诊断，不能形成正式性能结论 |
| `generated` | run-scoped工件、图表和临时报告，只能留在忽略目录 |
| `historical` | 已撤销证据或已取代实现，只在归档或Git历史中保留 |

## 根目录与治理

| 路径 | 用途 |
|---|---|
| `README.md` | 面向提交的项目概览、证据边界和复现入口 |
| `handoff/` | 已提交的高频运行交接，规范见`handoff/README.md` |
| `requirements*.txt`、`pytest.ini` | 开发与推理依赖、测试配置 |
| `third_party/` | 第三方版本/文件/用途/增量清单和许可证副本；不放未经审查的上游源码镜像 |

## 活跃实现

| 路径 | 用途 |
|---|---|
| `src/saver/` | shared-policy组件、离线压缩算法和通用工具；压缩算法当前没有在线服务入口，`dataplane/cpu_page_ops.cpp`是可选的窄C++主机页快路径 |
| `src/integration/vllm/offloading/` | 当前主路径：SAVER OffloadingSpec、CPU/SSD tier、MLT handler、策略适配和指标 |
| `src/integration/vllm/`其余文件 | workload构造、block规划和共享指标工具；旧Connector已退休 |
| `src/runtime/` | 维护中的benchmark和运行入口；`saver_bench.py`是主要功能runner，`adaptive_trace.py`定义v1/v2正式在线trace，`adaptive_metrics.py`维护逐请求完整性/reuse ledger/phase分析，`competition_metrics.py`生成四模式直接scorecard |
| `tests/test_saver/` | 主线单元和聚焦集成回归测试 |
| `configs/` | 小型benchmark默认配置；主路径实验合同以`experiments/EXPERIMENT_GUIDE.md`为准 |
| `experiments/` | 实验指南、已知坑位、正式指标/trace生成脚本和被忽略的run-scoped生成输出；`generate_adaptive_trace.py`物化trace，`replay_adaptive_trace.py`精确回放到达计划，`run_competition_metrics.py`编排资格/容量/goodput与scorecard；`experiments/traces/README.md`说明trace工件合同。依赖已归档`src/simulator/`的旧脚本不得留在活跃目录 |

## 文档与历史

| 路径 | 用途 |
|---|---|
| `docs/design.md` | 架构和设计决策 |
| `docs/lmcache-integration-boundary.md` | LMCache能力复用、自主实现和第三方准入边界 |
| `docs/policy-contract.md` | 数据层向策略层提供的信号、动作、反馈和失败合同 |
| `docs/reproduction.md` | 环境与执行说明 |
| `docs/contest/` | 本地比赛要求和原始资料 |
| `docs/progress/` | 稳定阶段报告，供评审和比赛历史引用 |
| `docs/analysis/` | 当前结构化审计、技术风险和决赛优先级 |
| `docs/ai-usage/`、`docs/references/` | AI使用和第三方归属披露 |
| `archive/legacy/` | 已被取代的模拟器、策略、脚本和详细历史；只作历史背景，不是当前执行契约 |

## 生成物与私有材料

不得提交模型权重、数据集、凭据、个人编辑器配置、大型原始日志、缓存或未整理结果。`experiments/results/`是兼容默认输出根，只保留`.gitkeep`和忽略规则；正式trace及benchmark工件使用run-scoped `tmp/`目录。已撤销的`experiments/final_result/`不再作为结果入口，撤销原因见`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`。只有比赛记录确需的小型表格、图片和摘要才提交，并注明来源命令、commit和证据局限。

`AGENTS.md`和`CLAUDE.md`是各执行环境本地维护且内容一致的代理规范，根目录`.gitignore`明确排除这两项。仓库、handoff和提交不得携带其副本；云端需要更新时由负责人通过SSH直接修改，而不是通过Git分发。

认为文件冗余时，先搜索引用，判断它是活跃入口还是历史证据，并在handoff或progress中记录删除原因。不要仅为目录观感重新组织路径。

2026-07-22审计已移除零引用的`src/events/`预留schema。正式trace身份由`src/runtime/adaptive_trace.py`负责，物理数据面事件由`src/integration/vllm/offloading/metrics.py`负责；重新引入第三套事件模型前必须先定义唯一消费者和与这两套合同的转换边界。
