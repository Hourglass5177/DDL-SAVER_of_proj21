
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
│   └── trace-figures.md   # 场景图（用于报告/PPT）
├── examples/
│   └── traces/           # 示例 trace JSONL 文件
│       ├── multi_turn_dialogue.jsonl
│       ├── rag_long_doc.jsonl
│       ├── agent_tool_call.jsonl
│       ├── sliding_window.jsonl
│       └── zipf_stress.jsonl
├── experiments/          # 实验配置、轨迹和结果
│   └── configs/          # 实验配置文件
├── scripts/              # 统一运行入口
├── src/
│   ├── policy/           # KV Cache策略实现（待填）
│   ├── runtime/          # 推理框架集成与运行时（待填）s
│   └── simulator/
│       └── workload/
│           ├── traces.py   # 5 种标准 Trace 场景生成器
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
# 运行模拟器（默认参数）
python -m src.simulator.cli

# 指定模型和策略
python -m src.simulator.cli --model llama-7b --eviction lru --prefetch sequential

# 策略对比
python -m src.simulator.cli --eviction lru  --prefetch sequential --output lru.json
python -m src.simulator.cli --eviction lfu  --prefetch sequential --output lfu.json

# 自定义负载
python -m src.simulator.cli \
  --model qwen2.5-1.5b \
  --gpu-blocks 128 --cpu-blocks 512 --nvme-blocks 2048 \
  --num-requests 32 --prompt-len-max 2048 --output-len-max 1024 \
  --eviction lru --migration promote-on-access --prefetch sequential \
  --output results.json --csv timeline.csv --verbose

# 导出所有可用模型
python -m src.simulator.cli --list-models

# 通过脚本运行基线
bash scripts/run_baseline.sh
```

设计文档见[docs/design.md](docs/design.md)，复现说明见[docs/reproduction.md](docs/reproduction.md)，开发计划见[docs/development-plan.md](docs/development-plan.md)。

## 开源与学术诚信声明

本项目源代码采用BSD 3-Clause License，见[LICENSE](LICENSE)。技术文档和后续答辩材料采用[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)许可。

本仓库遵守比赛学术诚信要求。引用、复制或改编第三方代码与文档时，将记录来源、许可证、使用目的和本队增量贡献。当前初始化版本未复制或引入第三方代码。

## AI工具使用声明

本项目在仓库初始化、文档整理和开发过程中使用AI工具辅助。每次使用范围、成果和人工复核情况记录在[docs/ai-usage/](docs/ai-usage/)中。AI生成或大幅修改的内容均需经过队员审查后提交。
