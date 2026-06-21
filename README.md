
# proj21：面向AI推理负载的异构存储管理系统优化

## 赛事

2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道，赛题`proj21`。

## 项目目标

大模型推理中的KV Cache随上下文长度线性增长，成为GPU显存的主要消耗项。本项目在GPU显存、CPU内存和外存组成的异构存储层次上，研究KV Cache的**驱逐**（谁留下）、**加载**（何时搬、搬多少）和**稀疏化/压缩**（搬得更小）三类策略，在有限显存下扩展有效上下文长度并改善推理吞吐与延迟。

## 当前进度

- ✅ 三层KV Cache模块化模拟器（block粒度、prefix hash、统一KV事件schema）
- ✅ 真实推理框架基线验证（vLLM/LMCache冒烟测试 + out-of-tree动态Connector）
- ✅ **驱逐策略体系（21种，158个测试）**：8基线 + 5经典 + 4生产 + 4领域增强（含AdaptiveHybridEviction在线自适应）
- ✅ 加载策略接口 + 3种实现（FixedChunk / AdaptiveChunk / LoadOrRecompute）
- ✅ 消融实验框架（--group baseline / eviction-only / loading-only / combined）
- 🔧 加载与预取策略深度扩展（李金轩进行中）
- ⬜ 稀疏化/压缩调研与实现（沈茜琳）
- ⬜ 全面消融实验 + 真实系统(vLLM)验证

## 快速开始

```bash
# 查看可用模型和trace场景
python -m src.simulator.cli --list-models
python -m src.simulator.cli --list-traces

# 快速运行（默认参数）
python -m src.simulator.cli

# 指定驱逐策略 + trace场景
python -m src.simulator.cli --trace-type zipf_stress --eviction hybrid

# 自适应驱逐（在线学习权重，无需手动调参）
python -m src.simulator.cli --trace-type zipf_stress --eviction adaptive-hybrid

# 消融实验
python experiments/run_ablation.py --group eviction-only
python experiments/run_ablation.py --group combined

# 运行全部测试（158个）
python -m pytest tests/ -v
```

## 驱逐策略（21种CLI选项）

| CLI key | 策略 | 来源 |
|---------|------|------|
| `lru` `lfu` `fifo` `greedy` | 基线 | 经典 |
| `shared-aware` `completion-aware` `prefix-chain` | 前缀感知 | 本队 |
| `hybrid` | 8维加权打分 | 本队 |
| `clock` `sieve` `hyperbolic` `gdsf` `lru-2` | 经典算法 | OS/存储 |
| `slru` `cachelib-2q` `arc` `mq` | 生产设计 | CacheLib/vLLM |
| `phase-aware` `cost-aware` `freq-guard` | 领域增强 | 本队 |
| `pinned-lru` `pinned-arc` `pinned-hybrid` | 固定保护 | 本队 |
| `adaptive-hybrid` | 在线自适应权重 | **本队核心创新** |

## 仓库结构

```
├── docs/                    # 设计文档、开发计划、进度记录
├── configs/                 # LMCache/Proj21 YAML配置
├── experiments/             # 消融实验框架与结果
├── scripts/                 # Shell运行入口
├── src/
│   ├── events/              # 统一KV事件schema
│   ├── runtime/             # Proj21Connector + vLLM/LMCache冒烟测试
│   ├── simulator/           # 三层KV Cache模拟器
│   │   ├── cli.py             # CLI入口（--eviction等5类策略参数）
│   │   ├── core/              # KVBlock, Request, SimulationEngine
│   │   ├── memory/            # MemoryTier, MemoryHierarchy
│   │   ├── model/             # 模型配置预设（7个LLM + 重算成本）
│   │   ├── policy/            # 可插拔策略（21驱逐 + 3加载 + 3迁移 + 3预取）
│   │   ├── workload/          # 5种Trace场景 + 合成负载生成
│   │   └── metrics/           # 指标采集 + JSON/CSV报告
│   └── policy/              # （待未来扩展）
└── tests/                   # 158个测试（pytest）
```

## 文档

- [设计文档](docs/design.md) | [开发计划](docs/development-plan.md) | [复现说明](docs/reproduction.md)
- [驱逐策略设计计划书](docs/eviction-strategy-plan.md)
- 阶段进度：[001-013](docs/progress/) | AI使用记录：[docs/ai-usage/](docs/ai-usage/)

## 许可与诚信

源代码：BSD 3-Clause。文档：CC-BY-SA 4.0。第三方内容声明见[docs/references/README.md](docs/references/README.md)。AI工具使用记录见[docs/ai-usage/](docs/ai-usage/)。
