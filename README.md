
# proj21：面向AI推理负载的异构存储管理系统优化

## 赛事名称

2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道。

## 赛题ID和题目

- 赛题ID：`proj21`
- 题目：面向AI推理负载的异构存储管理系统优化

## 赛题理解

大模型推理中的KV Cache会随上下文长度增长，并逐步成为GPU显存的主要消耗项。本项目面向GPU显存、CPU内存和外存组成的异构存储层次，研究KV Cache的分层放置、迁移、预取和驱逐策略，在有限显存下扩展有效上下文长度并改善推理吞吐与延迟。

项目重点关注：

- KV Cache访问模式感知；
- 面向模型结构、序列长度和任务类型的自适应策略；
- 尽量不修改vLLM、HuggingFace Transformers、TensorRT-LLM等推理框架源码的透明集成方式；
- KV Cache命中率、平均访问延迟、有效上下文长度扩展倍数、吞吐率和系统开销。

## 初步技术路线

1. 建立GPU显存、CPU内存和外存三级KV Cache模拟器，形成可重复的策略评估基线。
2. 基于访问热度、时序局部性和传输代价实现驱逐、迁移和预取策略。
3. 调研前缀缓存与KV Cache卸载方案，选择合适的推理框架集成点，保持上层调用接口稳定。
4. 在轻量开发环境完成代码和脚本迭代，在实验室设备执行模型运行与正式性能测试。
5. 持续记录第三方参考资料、AI工具使用情况、实验配置和阶段性结果。

## 当前进度

- ✅ 仓库初始化，文档和目录骨架搭建
- ✅ 模块化三层KV Cache模拟器实现（17模块，5类可插拔策略接口）
- ✅ 5 种 LMCache 兼容 Trace 场景 + 前缀缓存命中检测 + 统一 KV 事件 schema
- ✅ 真实推理框架集成验证 — vLLM/LMCache 冒烟测试 + out-of-tree 动态 Connector 加载通过
- ✅ 驱逐策略 21 种（LRU/LFU → ARC/MQ → AdaptiveHybrid 8维 EG 在线学习）
- ✅ 加载策略 9 种（FixedChunk → EvictionAware → AdaptiveLoadOrRecompute EG 在线学习）
- ✅ 预取策略 9 种（NoPrefetch → Predictive → AdaptivePrefetch PI 在线控制）
- ✅ 跨策略联动引擎（Loading ↔ Prefetch ↔ Eviction 三方双向协调 + 共享压力信号）
- ✅ 消融实验框架（baseline / eviction-only / loading-only / prefetch-only / combined）
- ⬜ 真实系统 Connector 策略注入 + 实验室设备正式性能测试

详细进度见 [docs/progress/](docs/progress/)。

## 开发环境与协作

- 本地环境：用于便捷轻量级的脚本开发。
    - WSL Ubuntu，NVIDIA GeForce RTX 4060 Laptop GPU，8GB显存。
- 实验室环境：Ubuntu，NVIDIA GeForce RTX 4060 Ti，16GB显存。用于模型运行和正式测试。
- 团队协作：队员通过SSH连接实验室Ubuntu，并使用独立Linux用户协作开发。
- 代码托管：比赛GitLab仅使用HTTPS协议推拉代码。

## 仓库结构

```text
.
├── docs/                    # 设计、复现、进度、AI使用和参考资料记录
│   ├── design.md              # 架构设计文档
│   ├── development-plan.md    # 完整开发计划（8模块6阶段）
│   ├── reproduction.md        # 复现说明
│   ├── trace-scenarios.md     # Trace 场景设计文档
│   ├── progress/              # 阶段进度记录（001-015）
│   └── ai-usage/              # AI 工具使用记录
├── configs/                 # LMCache YAML 配置文件
├── experiments/             # 实验配置与结果
│   ├── configs/               # 实验配置文件
│   ├── traces/                # 实验 trace 文件
│   ├── results/               # 实验输出
│   └── run_ablation.py        # 消融实验批量运行框架
├── scripts/                 # 统一运行入口（Shell）
├── src/
│   ├── events/              # 统一 KV 事件 schema（8 种事件类型，vLLM 兼容）
│   ├── runtime/             # 推理框架集成
│   │   ├── proj21_connector.py          # Out-of-tree KVConnectorBase_V1
│   │   └── *_smoke.py                   # vLLM/LMCache 冒烟测试
│   └── simulator/           # 三层 KV Cache 模拟器
│       ├── cli.py             # 统一 CLI 入口
│       ├── core/              # KVBlock, Request, SimulationEngine（含跨策略联动）
│       ├── memory/            # MemoryTier, MemoryHierarchy (GPU/CPU/NVMe)
│       ├── model/             # 模型配置预设（7 个 LLM + 重算成本模型）
│       ├── policy/            # 可插拔策略（5 类 ABC + 39 种实现）
│       │   ├── base.py          # Placement / Eviction / Migration / Prefetch / Loading
│       │   ├── eviction.py      # 21 种（LRU→ARC→MQ→AdaptiveHybrid 8维EG）
│       │   ├── placement.py     # AlwaysGPU, GreedyCPU, Adaptive
│       │   ├── migration.py     # NoMigration, PromoteOnAccess, LazyDemotion
│       │   ├── prefetch.py      # 9 种（NoPrefetch→Predictive→AdaptivePrefetch PI）
│       │   └── loading.py       # 9 种（FixedChunk→EvictionAware→AdaptiveLoadOrRecompute EG）
│       ├── workload/          # 合成负载生成 + 5 种 Trace 场景 + Trace I/O
│       └── metrics/           # 指标采集 + 控制台/JSON/CSV 报告
├── tests/                   # 测试（164 个，pytest）
│   ├── test_cli.py
│   ├── test_eviction.py
│   ├── test_eviction_phase1.py
│   ├── test_loading.py
│   ├── test_memory.py
│   ├── test_prefetch.py
│   └── test_traces.py
├── third_party/             # 经审查后引入的第三方内容
└── tools/                   # 开发辅助工具
```

## 快速开始

```bash
# ── 信息查询 ──

python -m src.simulator.cli --list-models    # 列出所有可用模型预设
python -m src.simulator.cli --list-traces    # 列出所有可用 Trace 场景（5 种）
# 策略列表（通过 --help 查看）:
#   驱逐(eviction):   lru, lfu, fifo, greedy, shared-aware, completion-aware,
#                     prefix-chain, hybrid, clock, sieve, hyperbolic, gdsf,
#                     lru-2, slru, cachelib-2q, arc, mq, phase-aware,
#                     cost-aware, freq-guard, adaptive-hybrid
#   放置(placement):  always-gpu, adaptive
#   迁移(migration):  none, promote-on-access, lazy-demotion
#   预取(prefetch):   none, sequential, next-token, priority-aware,
#                     predictive, history-pattern, budget-aware,
#                     eviction-coordinated, adaptive
#   加载(loading):    fixed-chunk, adaptive-chunk, load-or-recompute,
#                     eviction-aware, priority-chunk, prefetch-coordinated,
#                     bandwidth-adaptive, tier-aware,
#                     adaptive-load-or-recompute

# ── 快速运行（默认参数）──

# 注：默认使用合成工作负载生成器（32 请求，zipf 分布，poisson 到达）。
#     如需标准 Trace 场景请加 --trace-type <场景名>。
python -m src.simulator.cli

# ── 常用参数说明 ──

# 模型与层次结构
  --model <name>             # 模型预设（默认 qwen2.5-1.5b）
  --gpu-blocks N             # GPU 容量（block 数）
  --cpu-blocks N
  --nvme-blocks N

# 策略（5 类可独立组合）
  --eviction <policy>        # 驱逐策略
  --placement <policy>       # 放置策略
  --migration <policy>       # 迁移策略
  --prefetch <policy>        # 预取策略
  --loading <policy>         # 加载策略（默认：始终加载）

# 合成负载参数（无 --trace-type 时生效）
  --num-requests N           # 请求数
  --prompt-len-min/--prompt-len-max N
  --output-len-min/--output-len-max N
  --prefix-share-ratio F     # 共享前缀比例

# Trace 场景参数（有 --trace-type 时生效）
  --trace-type <scene>       # 场景名：multi_turn_dialogue | rag_long_doc |
                             #          agent_tool_call | zipf_stress |
                             #          beam_search
  --turns N                  # 会话轮次（多轮对话 / Agent）
  --doc-tokens N             # 文档长度（RAG）
  --alpha F                  # Zipf 参数（压力测试）
  --num-beams N              # Beam 数量（beam search）
  --beam-steps N             # 幸存 beam 解码步数（beam search）
  --prune-ratio F            # 剪枝比例（beam search）
  --branch-beams N           # 分支 beam 数（beam search）

# 输出控制
  -o/--output <file.json>    # JSON 结果导出
  --csv <file.csv>           # 每步时间线 CSV
  -v/--verbose               # 详细信息
  --trace-output <file>      # 导出 Trace 文件（JSONL）
  --trace-generate-only      # 仅生成 Trace，不做模拟

# ── 示例组合 ──

# 策略对比实验
python -m src.simulator.cli --eviction lru  --prefetch sequential -o lru.json
python -m src.simulator.cli --eviction lfu  --prefetch sequential -o lfu.json

# 加载策略对比（load-vs-recompute）
python -m src.simulator.cli --trace-type rag_long_doc --loading fixed-chunk -v
python -m src.simulator.cli --trace-type rag_long_doc --loading adaptive-chunk -v
python -m src.simulator.cli --trace-type rag_long_doc --loading load-or-recompute -v

# 预取策略对比
python -m src.simulator.cli --trace-type multi_turn_dialogue --prefetch sequential -v
python -m src.simulator.cli --trace-type multi_turn_dialogue --prefetch predictive -v
python -m src.simulator.cli --trace-type multi_turn_dialogue --prefetch adaptive -v

# 跨策略联动（加载+预取+驱逐三方协调）
python -m src.simulator.cli --trace-type rag_long_doc \
  --eviction adaptive-hybrid --loading eviction-aware \
  --prefetch eviction-coordinated -v

# Trace 场景模拟
python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12
python -m src.simulator.cli --trace-type rag_long_doc --doc-tokens 4096 --eviction lfu
python -m src.simulator.cli --trace-type zipf_stress --alpha 1.5 --migration lazy-demotion
python -m src.simulator.cli --trace-type beam_search --num-beams 4 --gpu-blocks 32

# 仅导出 Trace 文件（不做模拟）
python -m src.simulator.cli \
  --trace-type agent_tool_call --turns 8 \
  --trace-output my_agent_trace.jsonl --trace-generate-only -v

# ── 消融实验（批量策略对比）──

# 5 组消融实验，对应阶段3计划
python experiments/run_ablation.py --group baseline       # LRU + FixedChunk + NoPrefetch
python experiments/run_ablation.py --group loading-only    # 变 loading, 固定 LRU
python experiments/run_ablation.py --group eviction-only   # 变 eviction, 固定 FixedChunk
python experiments/run_ablation.py --group prefetch-only   # 变 prefetch, 固定 LRU+FixedChunk
python experiments/run_ablation.py --group combined        # 全交叉组合

# 全量矩阵（5 trace × 21 eviction × 9 loading）
python experiments/run_ablation.py --all --output results.json --csv-dir timelines/

# 单场景单策略验证
python experiments/run_ablation.py --trace multi_turn_dialogue --loading load-or-recompute

# ── 完整自定义 ──
python -m src.simulator.cli \
  --model qwen2.5-1.5b --gpu-blocks 128 --cpu-blocks 512 --nvme-blocks 2048 \
  --num-requests 32 --prompt-len-max 2048 --output-len-max 1024 \
  --eviction adaptive-hybrid --migration promote-on-access \
  --prefetch adaptive --loading eviction-aware \
  -o results.json --csv timeline.csv -v

# ── 运行测试 ──
python -m pytest tests/ -v                               # 全部 164 个测试

# 通过脚本运行基线
bash scripts/run_baseline.sh
```

设计文档见[docs/design.md](docs/design.md)，复现说明见[docs/reproduction.md](docs/reproduction.md)，开发计划见[docs/development-plan.md](docs/development-plan.md)。

## 开源与学术诚信声明

本项目源代码采用BSD 3-Clause License，见[LICENSE](LICENSE)。技术文档和后续答辩材料采用[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)许可。

本仓库遵守比赛学术诚信要求。引用、复制或改编第三方代码与文档时，将记录来源、许可证、使用目的和本队增量贡献。当前初始化版本未复制或引入第三方代码。

## AI工具使用声明

本项目在仓库初始化、文档整理和开发过程中使用AI工具辅助。每次使用范围、成果和人工复核情况记录在[docs/ai-usage/](docs/ai-usage/)中。AI生成或大幅修改的内容均需经过队员审查后提交。
