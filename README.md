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

## 开发环境与协作

- 本地环境：WSL Ubuntu，NVIDIA GeForce RTX 4060 Laptop GPU，8GB显存。用于轻量级代码、脚本和模拟器开发。
- 实验室环境：Ubuntu，NVIDIA GeForce RTX 4060 Ti，16GB显存。用于模型运行和正式测试。
- 团队协作：共3名参赛队员。后续通过SSH连接实验室Ubuntu，并使用独立Linux用户协作开发。
- 代码托管：比赛GitLab仅使用HTTPS协议推拉代码。

## 仓库结构

```text
.
├── docs/                 # 设计、复现、进度、AI使用和参考资料记录
├── experiments/          # 示例配置、轨迹占位和实验结果占位
├── scripts/              # 统一运行入口
├── src/
│   ├── policy/           # KV Cache策略实现
│   ├── runtime/          # 推理框架集成与运行时实现
│   └── simulator/        # 轻量级分层存储模拟器
├── third_party/          # 经审查后引入的第三方内容
└── tools/                # 开发辅助工具
```

设计文档见[docs/design.md](docs/design.md)，复现说明见[docs/reproduction.md](docs/reproduction.md)。

## 开源与学术诚信声明

本项目源代码采用BSD 3-Clause License，见[LICENSE](LICENSE)。技术文档和后续答辩材料采用[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)许可。

本仓库遵守比赛学术诚信要求。引用、复制或改编第三方代码与文档时，将记录来源、许可证、使用目的和本队增量贡献。当前初始化版本未复制或引入第三方代码。

## AI工具使用声明

本项目在仓库初始化、文档整理和后续开发过程中使用AI工具辅助。每次使用范围、成果和人工复核情况记录在[docs/ai-usage/](docs/ai-usage/)中。AI生成或大幅修改的内容均需经过队员审查后提交。
