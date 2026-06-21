# proj21：面向AI推理负载的异构存储管理系统优化

2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道，赛题`proj21`。

## 项目目标

在GPU显存、CPU内存和外存组成的异构存储层次上，研究KV Cache的**驱逐**、**加载**和**稀疏化/压缩**三类策略。

## 当前进度

- ✅ 三层KV Cache模块化模拟器（block粒度、prefix hash、统一KV事件schema）
- ✅ **驱逐策略体系（21种，236测试）**：含HybridEviction(8维)和AdaptiveHybridEviction(EG在线学习)
- ✅ **加载策略（12种）** + **预取策略（12种）**（李金轩）
- ✅ **真实系统策略层（22种）**：驱逐13/加载5/预取4，通过BaseCachePolicy注入LMCache
- ✅ **跨策略协调**：驱逐↔加载↔预取双向压力信号
- ✅ **Trace生成器（6种）**：含stall机制、burst_and_idle场景
- ✅ **放置策略（6种）** + **迁移策略（6种）**
- ✅ 消融实验框架（480组驱逐×加载×trace）
- 🔧 真实系统验证（Proj21Connector + vLLM + LMCache，WSL2冒烟待跑）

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
