# 仓库目录与维护边界

本文说明当前提交仓库的活跃结构。整理原则保持保守：保留稳定运行入口和必要历史，只删除确认无引用、无交付价值的内容，不为视觉整齐进行高风险搬迁。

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
| `src/saver/` | SAVER数据面、runtime/control plane、engine、scoring、compression、storage、telemetry和实验性plugin边界；`dataplane/cpu_page_ops.cpp`是可选的窄C++主机页快路径 |
| `src/integration/vllm/offloading/` | 当前主路径：SAVER OffloadingSpec、CPU/SSD tier、MLT handler、策略适配和指标 |
| `src/integration/vllm/`其余文件 | legacy Connector、workload构造和兼容工具；新增数据面功能不得继续分叉到legacy路径 |
| `src/runtime/` | 维护中的benchmark和运行入口；`saver_bench.py`是主要功能runner，`adaptive_trace.py`定义v1/v2正式在线trace，`adaptive_metrics.py`维护逐请求完整性/reuse ledger/phase分析，`competition_metrics.py`生成四模式直接scorecard |
| `src/events/` | trace/observability预留事件schema；除非正式废弃该边界，否则保留 |
| `tests/test_saver/` | 主线单元和聚焦集成回归测试 |
| `configs/` | benchmark和消融配置 |
| `experiments/` | 实验指南、已知坑位、正式指标/trace生成脚本和被忽略的run-scoped生成输出；`generate_adaptive_trace.py`物化trace，`replay_adaptive_trace.py`精确回放到达计划，`run_competition_metrics.py`编排资格/容量/goodput与scorecard；`experiments/traces/README.md`说明trace工件合同 |

## 文档与历史

| 路径 | 用途 |
|---|---|
| `docs/design.md` | 架构和设计决策 |
| `docs/policy-contract.md` | 数据层向策略层提供的信号、动作、反馈和失败合同 |
| `docs/reproduction.md` | 环境与执行说明 |
| `docs/contest/` | 本地比赛要求和原始资料 |
| `docs/progress/` | 稳定阶段报告，供评审和比赛历史引用 |
| `docs/analysis/` | 当前结构化审计、技术风险和决赛优先级 |
| `docs/ai-usage/`、`docs/references/` | AI使用和第三方归属披露 |
| `archive/legacy/` | 已被取代的模拟器、策略、脚本和详细历史；只作历史背景，不是当前执行契约 |

## 生成物与私有材料

不得提交模型权重、数据集、凭据、个人编辑器配置、大型原始日志、缓存或未整理结果。生成的benchmark输出放在`.gitignore`规定的忽略位置；只有比赛记录确需的小型表格、图片和摘要才提交，并注明来源命令、commit和证据局限。

`AGENTS.md`和`CLAUDE.md`是各执行环境本地维护且内容一致的代理规范，根目录`.gitignore`明确排除这两项。仓库、handoff和提交不得携带其副本；云端需要更新时由负责人通过SSH直接修改，而不是通过Git分发。

认为文件冗余时，先搜索引用，判断它是活跃入口还是历史证据，并在handoff或progress中记录删除原因。不要仅为目录观感重新组织路径。
