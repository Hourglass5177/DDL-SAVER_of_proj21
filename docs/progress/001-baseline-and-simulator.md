# 001 Baseline and Simulator

## 覆盖原始记录

- `001-repository-initialization.md`
- `002-simulator-implementation.md`
- `003-trace-scenarios-implementation.md`
- `003-wsl2-environment-check.md`
- `004-trace-refactor.md`
- `004-version-freeze.md`
- `005-trace-cleanup.md`

## 阶段成果

项目早期完成了仓库骨架、模拟器、trace生成和基础策略试验台。该阶段验证了KVCache块、请求、存储层级、策略接口和指标采集的基本抽象，帮助明确比赛方向应围绕GPU/CPU/SSD三级异构存储和KVCache生命周期管理展开。

WSL2环境检查确认CUDA、PyTorch、vLLM和LMCache相关开发可以在当前环境中推进，同时固化了版本组合和基础运行命令，降低后续真实系统调试的不确定性。

trace路线经过重构和清理后形成了可复现实验输入，但后续主线转向真实Qwen+vLLM端到端验证，模拟器和trace代码现已归档为策略参考材料。

## 当前状态

- 模拟器、trace和早期策略实验代码已移入`archive/legacy/`。
- 当前比赛主线不再依赖模拟器结果证明真实收益。
- 相关历史材料仅用于回看算法假设和设计演化。
