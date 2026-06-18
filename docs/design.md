# 设计方案

## 1. 项目目标

本项目面向大模型推理中的KV Cache显存压力，设计GPU显存、CPU内存和外存之间的分层管理机制。目标是在控制迁移成本和额外系统开销的前提下，提高缓存命中率，扩展有效上下文长度，并改善推理吞吐与延迟。

## 2. 初步架构

```text
vLLM：Scheduler + Model Runner + PagedAttention
      |
KVConnectorBase_V1 / KV Cache Events
      |
本队Connector适配与策略层
      |-- 驱逐：谁保留、谁降级
      |-- 加载：何时加载、加载多少、是否预取
      |-- 压缩：是否压缩以及压缩级别
      |
LMCache或本队后端：数据移动、索引、异构存储
      |
GPU显存、CPU内存、NVMe/文件系统
```

- `src/runtime/`：后续放置vLLM动态Connector适配、KV事件采集和失败回退逻辑。
- `src/policy/`：后续放置可替换的策略实现。
- `src/simulator/`：作为策略试验台，重放与vLLM/LMCache对齐的事件，不替代真实推理框架。

当前不修改vLLM PagedAttention和CUDA attention kernel。第一版真实原型优先复用LMCache的数据移动与存储后端，只在Connector和策略层增加本队实现；确认现有接口无法承载某项改进后，再评估是否维护LMCache fork。

## 3. 基线策略

初始化版本提供三级LRU模拟器。访问块优先放置到GPU层；GPU层驱逐出的块依次降级到CPU层和外存层；访问低层块时将其提升到GPU层。

该模拟器当前为每个请求创建独立block，尚未实现基于prefix hash的跨请求共享，也未对齐vLLM KV Cache Events和LMCache chunk。近期先修正这一接口层级，再补充真实DMA带宽、并行传输、压缩和稀疏化因素。模拟结果不得直接等同于真实模型性能。

## 4. 评估指标

- GPU、CPU、外存和未缓存访问次数；
- 各层命中率；
- 平均访问延迟；
- 数据迁移次数；
- 有效上下文长度扩展倍数；
- 推理吞吐率、端到端延迟和额外系统开销。

## 5. 开发与测试环境

- WSL Ubuntu和NVIDIA GeForce RTX 4060 Laptop GPU 8GB：轻量开发、脚本调试和模拟实验。
- 实验室Ubuntu和NVIDIA GeForce RTX 4060 Ti 16GB：模型运行与正式测试。
- 后续实验室协作采用SSH和独立Linux用户，代码通过比赛GitLab HTTPS仓库同步。

## 6. 第三方内容声明

当前版本未复制或引入第三方代码。调研资料和未来可能使用的开源项目记录在[references/README.md](references/README.md)中。后续引入任何第三方内容前，必须核实许可证，并记录来源、用途和本队增量贡献。

## 7. AI工具使用声明

当前仓库初始化使用AI工具辅助生成文档和轻量代码骨架，详细记录见[ai-usage/2026-06-01-init-repo.md](ai-usage/2026-06-01-init-repo.md)。
