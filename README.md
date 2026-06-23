# DDL-SAVER：面向AI推理负载的异构存储管理系统优化

> **D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading and **R**eduction  
> 数据驱动的异构层级化情境自适应KVCache驱逐、加载与压缩策略

2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道，赛题`proj21`。

## 项目目标

在GPU显存、CPU内存和外存组成的异构存储层次上，研究KV Cache的**驱逐**、**加载**和**稀疏化/压缩**三类策略。

## 当前进度

- ✅ **模拟器**：驱逐21种/加载12种/预取12种/放置6种/迁移6种，6种trace生成器
- ✅ **真实系统策略层**：驱逐17种/加载7种/预取4种（`proj21_policy.py`, ~1600行），全部通过LMCache BaseCachePolicy注入
- ✅ **Proj21Connector**：继承LMCacheConnectorV1Dynamic（~720行），Tag双路径注入+成本模型校准
- ✅ **Benchmark**：180组数据（Batch1 72+Batch2 108），8项比赛指标，资源受限配置
- ✅ **审计**：5轨并行审计完成（7 FATAL+10 HIGH，评分卡57/100）
- ✅ **测试**：**324个**，全部通过
- 🔧 实验室4060Ti 16GB正式测试（环境已部署，待跑baseline+矩阵）
- 🔧 阶段6：组合实验与最终主线收敛

## 关键文档导航

| 文档 | 说明 |
|------|------|
| [CLAUDE.md](CLAUDE.md) | 项目说明与工作原则 |
| [docs/design.md](docs/design.md) | 架构设计 |
| [docs/development-plan.md](docs/development-plan.md) | 开发总规划 |
| [docs/handoff/current.md](docs/handoff/current.md) | 当前交接文档 |
| [docs/audit/comprehensive-review-2026-06-23.md](docs/audit/comprehensive-review-2026-06-23.md) | 全面审计报告 |
| [docs/test/benchmark-matrix.md](docs/test/benchmark-matrix.md) | 测试矩阵 |
| [docs/test/batch2-scenario-comparison.md](docs/test/batch2-scenario-comparison.md) | 108组分场景对比 |

## 快速开始

```bash
# 模拟器
python -m src.simulator.cli --list-traces
python -m src.simulator.cli --trace-type zipf_stress --eviction hybrid

# 消融实验
python experiments/run_ablation.py --group eviction-only

# 测试
python -m pytest tests/ -v
```

## 真实系统

```bash
# Proj21Connector + vLLM + LMCache
# 配置 kv_connector_extra_config:
#   proj21.eviction_policy: "PROJ21-HYBRID"
#   proj21.load_policy: "cost-aware-load"
#   proj21.prefetch_policy: "adaptive"
```

## 文档

- [设计文档](docs/design.md) | [开发计划](docs/development-plan.md) | [复现说明](docs/reproduction.md)
- [驱逐策略设计计划书](docs/eviction-strategy-plan.md)
- 进度记录：[docs/progress/](docs/progress/) | AI使用：[docs/ai-usage/](docs/ai-usage/)
