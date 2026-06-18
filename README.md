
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
- ✅ 模块化三层KV Cache模拟器实现（17模块，4类可插拔策略）
- ✅ 6 种 LMCache 兼容 Trace 场景（含 Beam Search）+ 前缀缓存命中检测
- ⬜ 真实推理框架集成（vLLM/SGLang）
- ⬜ 实验室设备正式性能测试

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
├── docs/                 # 设计、复现、进度、AI使用和参考资料记录
│   ├── trace-scenarios.md  # Trace 场景设计文档
│   ├── trace-figures.md   # 场景图（用于报告/PPT）
│   ├── progress/          # 阶段进度记录
│   └── ai-usage/          # AI 工具使用记录
├── examples/
│   └── traces/           # 示例 trace JSONL 文件（LMCache 兼容格式）
│       ├── multi_turn_dialogue.jsonl
│       ├── rag_long_doc.jsonl
│       ├── agent_tool_call.jsonl
│       ├── sliding_window.jsonl
│       ├── zipf_stress.jsonl
│       └── beam_search.jsonl
├── experiments/          # 实验配置、轨迹和结果
│   └── configs/          # 实验配置文件
├── scripts/              # 统一运行入口
├── src/
│   ├── policy/           # KV Cache策略实现（待填）
│   ├── runtime/          # 推理框架集成与运行时（待填）s
│   └── simulator/
│       └── workload/
│           ├── traces.py   # 6 种标准 Trace 场景生成器（LMCache 兼容格式）
│           ├── trace.py    # Trace I/O (TraceWriter / TraceReader)
│           └── generator.py# 合成工作负载生成器 ✅
│       ├── core/         #   KVBlock, Request, SimulationEngine
│       ├── memory/       #   MemoryTier, MemoryHierarchy
│       ├── model/        #   模型配置预设（7个LLM）
│       ├── policy/       #   可插拔策略（4×驱逐 + 3×放置 + 3×迁移 + 3×预取）
│       ├── workload/     #   合成负载生成 + Trace读写
│       └── metrics/      #   指标采集 + 控制台/JSON/CSV报告
├── third_party/          # 经审查后引入的第三方内容
└── tools/                # 开发辅助工具
```

## 快速开始

```bash
# ── 信息查询 ──

python -m src.simulator.cli --list-models    # 列出所有可用模型预设
python -m src.simulator.cli --list-traces    # 列出所有可用 Trace 场景（6 种）
# 策略列表（通过 --help 查看）:
#   驱逐(eviction):   lru, lfu, fifo, greedy
#   放置(placement):  always-gpu, adaptive
#   迁移(migration):  none, promote-on-access, lazy-demotion
#   预取(prefetch):   none, sequential, next-token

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

# 策略（4 类可独立组合）
  --eviction <policy>        # 驱逐策略
  --placement <policy>       # 放置策略
  --migration <policy>       # 迁移策略
  --prefetch <policy>        # 预取策略

# 合成负载参数（无 --trace-type 时生效）
  --num-requests N           # 请求数
  --prompt-len-min/--prompt-len-max N
  --output-len-min/--output-len-max N
  --prefix-share-ratio F     # 共享前缀比例

# Trace 场景参数（有 --trace-type 时生效）
  --trace-type <scene>       # 场景名：multi_turn_dialogue | rag_long_doc |
                             #          agent_tool_call | sliding_window |
                             #          zipf_stress | beam_search
  --turns N                  # 会话轮次（多轮对话 / Agent）
  --doc-tokens N             # 文档长度（RAG）
  --alpha F                  # Zipf 参数（压力测试）
  --window-blocks N          # 窗口大小（滑动窗口）
  --recall-probability F     # 回溯概率（滑动窗口）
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

# Trace 场景模拟
python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12
python -m src.simulator.cli --trace-type rag_long_doc --doc-tokens 4096 --eviction lfu
python -m src.simulator.cli --trace-type zipf_stress --alpha 1.5 --migration lazy-demotion
python -m src.simulator.cli --trace-type beam_search --num-beams 4 --gpu-blocks 32

# 仅导出 Trace 文件（不做模拟）
python -m src.simulator.cli \
  --trace-type agent_tool_call --turns 8 \
  --trace-output my_agent_trace.jsonl --trace-generate-only -v

# 完整自定义
python -m src.simulator.cli \
  --model qwen2.5-1.5b --gpu-blocks 128 --cpu-blocks 512 --nvme-blocks 2048 \
  --num-requests 32 --prompt-len-max 2048 --output-len-max 1024 \
  --eviction lru --migration promote-on-access --prefetch sequential \
  -o results.json --csv timeline.csv -v

# 通过脚本运行基线
bash scripts/run_baseline.sh

# 通过脚本运行基线
bash scripts/run_baseline.sh
```

设计文档见[docs/design.md](docs/design.md)，复现说明见[docs/reproduction.md](docs/reproduction.md)，开发计划见[docs/development-plan.md](docs/development-plan.md)。

## 开源与学术诚信声明

本项目源代码采用BSD 3-Clause License，见[LICENSE](LICENSE)。技术文档和后续答辩材料采用[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)许可。

本仓库遵守比赛学术诚信要求。引用、复制或改编第三方代码与文档时，将记录来源、许可证、使用目的和本队增量贡献。当前初始化版本未复制或引入第三方代码。

## AI工具使用声明

本项目在仓库初始化、文档整理和开发过程中使用AI工具辅助。每次使用范围、成果和人工复核情况记录在[docs/ai-usage/](docs/ai-usage/)中。AI生成或大幅修改的内容均需经过队员审查后提交。
