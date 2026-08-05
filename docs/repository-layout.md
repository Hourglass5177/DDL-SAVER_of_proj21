# 仓库目录与维护边界

本文描述当前活跃结构。动态状态见[current-status.md](current-status.md)。

## 分类

| 类别 | 含义 |
|---|---|
| `main` | `saver-offload`主数据面、benchmark和trace |
| `shared-policy` | 只通过策略合同服务主路径 |
| `diagnostic` | 单问题诊断，不能形成正式性能结论 |
| `generated` | run-scoped工件和临时输出，必须忽略 |
| `historical` | 已退休或撤销内容，只在Git/归档/索引保留 |

## 根目录

| 路径 | 用途 |
|---|---|
| `README.md` | 项目概览、证据边界和导航 |
| `docs/current-status.md` | 唯一动态状态入口 |
| `handoff/` | 长时间中断、云端连续run或里程碑检查点交接 |
| `requirements*.txt`、`pytest.ini` | 依赖与测试配置 |
| `third_party/` | 第三方边界、许可证和归属 |

`AGENTS.md`和`CLAUDE.md`是各环境本地伴随规范，由`.gitignore`排除，不提交或上传。

## 活跃实现

| 路径 | 类别 | 用途 |
|---|---|---|
| `src/integration/vllm/offloading/` | `main` | OffloadingSpec、manager、SSD、MLT、codec、策略适配、I/O和指标 |
| `src/integration/vllm/block_planner.py` | `main` | canonical block规划 |
| `src/integration/vllm/metrics.py` | `main` | 共享指标工具 |
| `src/integration/vllm/saver_workload.py` | `main` | 定点workload构造 |
| `src/saver/runtime/` | `shared-policy` | admission和policy engine |
| `src/saver/engine/`、`src/saver/scoring/` | `shared-policy` | eviction、Ghost和在线权重 |
| `src/saver/dataplane/` | `main`可选 | 窄C++主机页快路径，不拥有状态机 |
| `src/saver/storage/base.py` | 共享抽象 | `Tier`基础类型，不是第二套storage数据面 |
| `src/saver/compression/` | 离线候选 | 尚未在线接入的量化与质量工具 |
| `src/saver/telemetry/` | `main` | JSONL与通用采集工具 |
| `src/runtime/saver_bench.py` | `main` | 主要功能runner |
| `src/runtime/saver_ssd_gate.py` | `main` | SSD资格编排 |
| `src/runtime/adaptive_trace.py` | `main` | v1/v2兼容及场景特有v3 trace、lineage与arrival合同 |
| `src/runtime/adaptive_metrics.py` | `main` | 逐请求、phase、物理reuse和资源分析 |
| `src/runtime/competition_metrics.py` | `main` | 四项指标scorecard |

`src/runtime/_vllm_serve_wsl.py`和`qwen_vllm_smoke.py`为运行适配/诊断，不是正式结果入口。

## 实验、测试和文档

| 路径 | 用途 |
|---|---|
| `experiments/run_competition_metrics.py` | 四模式统一编排 |
| `experiments/generate_adaptive_trace.py` | 物化trace |
| `experiments/workload_generation/` | 独立policy-workload IR、8点固定套件及lookup/canonical物化 |
| `experiments/replay_adaptive_trace.py` | 精确arrival回放 |
| `experiments/policy_replay/` | 策略访问流、离线adapter、连续prefix/net评估、full/bounded流式窗口诊断、native snapshot/reference replay及物理source对账 |
| `experiments/native_gates/` | 原生门禁公共解析与合同 |
| `experiments/EXPERIMENT_GUIDE.md` | 实验顺序和命令 |
| `experiments/BENCHMARK_PITFALLS.md` | 当前排障手册 |
| `tests/test_saver/` | 不超过200项的核心单元合同；真实GPU、跨进程和正式指标走实验/原生资格 |
| `docs/progress/` | 稳定阶段报告索引（当前001至007） |
| `docs/analysis/` | 当前详细证据和历史证据索引 |
| `archive/legacy/` | 早期归档，不参与活跃导入或默认测试 |

## 按修改面验证

| 修改范围 | Fast | Candidate/Release升级 |
|---|---|---|
| 文档 | 目标链接/路径、`git diff --check` | 改CLI/路径时补help或hygiene；发布时全局链接检查 |
| `experiments/policy_replay/`、policy/scoring | 对应策略测试、validator/help | 同一calibration重复A/B；不自动跑SSD/MLT |
| SSD格式、codec、持久化 | 对应SSD聚焦测试 | restart/corruption及相关fault |
| promotion、owner、flight、reservation、cancel | 对应manager聚焦测试 | shared-flight、partial、cancel及最小原生资格 |
| MLT/GPU transfer/geometry | 对应handler/geometry测试 | 三级与MLT相关模式，不自动跑策略矩阵 |
| runner、trace、metrics | 对应CLI、trace/metrics validator | 固定点原始工件和公平性合同 |
| 跨多个受保护模块或影响面无法界定 | 相关测试集合 | 直接升级Release完整检查及一次独立审计 |

Fast是默认；只有固定点达到预设收益或影响面无法可靠界定才升级。完整检查命令是Release入口，
不是每次修改的固定成本。

## 禁止事项

- 不恢复旧`SAVERConnector`/`SAVERConnectorV2`或第二套catalog/payload/storage。
- 不让正式runner导入离线压缩、archive或legacy模块。
- 不提交`tmp/`、模型、原始大日志、缓存、凭证或本地agent规范。
- 不因测试多而批量删除覆盖；只删除与已退休实现绑定且无活跃合同的测试。
- 新能力先确定所有权和失败语义，再选择模块。

## Release检查

```bash
python scripts/check_module_boundaries.py
python scripts/check_repository_hygiene.py
python -m compileall -q src experiments scripts tests/test_saver
git diff --check
```
