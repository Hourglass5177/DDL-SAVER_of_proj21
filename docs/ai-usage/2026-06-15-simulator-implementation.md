# 2026-06-15：三层KV Cache模拟器实现

## 基本信息

- 日期：2026-06-15
- 使用者：李金轩
- AI工具：Claude Code (Anthropic Claude)
- 模型：deepseek-v4-pro

## 使用场景

根据赛题需求和前期设计文档，将原有仅依赖LRU的简版 `cache_simulator.py` 扩展为完整的模块化三层KV Cache模拟器。需要建模真实LLM推理负载的prefill/decode访问模式、可插拔策略体系、带宽约束的三级存储层次、合成负载生成器和结构化指标输出。

## 关键交互摘要

队员要求"实现这个模拟器"，此前已在对话中讨论过模拟器的详细设计方案（约两轮对话的架构讨论）。AI工具根据设计案一次性生成了全部模块代码，包括14个新Python文件，随后在两次调试中修正了属性命名冲突和Windows GBK编码兼容性问题。策略对比测试显示，在极端GPU压力下不同驱逐策略差异不大（均受限于promote-on-access的抖动效应），模拟器能正确暴露这一现象。

## AI辅助成果

新增和修改文件清单：

### 新增文件

- `src/simulator/__init__.py` — 包入口与公共API导出
- `src/simulator/cli.py` — 统一命令行入口，支持模型选择、策略组合、负载配置、JSON/CSV导出
- `src/simulator/core/block.py` — `KVBlock` 数据结构，含访问计数、时间戳、字节计算
- `src/simulator/core/request.py` — `Request` 状态机，建模 PREFILL→DECODE→FINISHED 生命周期
- `src/simulator/core/engine.py` — 主仿真引擎，step-based 循环：到达→prefill→decode→prefetch→evict
- `src/simulator/memory/tier.py` — `MemoryTier`，基于OrderedDict的固定容量LRU缓存层
- `src/simulator/memory/hierarchy.py` — `MemoryHierarchy`，三级存储管理器，支持级联驱逐和迁移成本计算
- `src/simulator/model/config.py` — 7个模型预设（Llama-7B/13B/70B, Qwen2.5-0.5B/1.5B/7B, ChatGLM3-6B）
- `src/simulator/policy/base.py` — 四个策略抽象接口（Placement/Eviction/Migration/Prefetch）
- `src/simulator/policy/eviction.py` — LRU、LFU、FIFO、Greedy 驱逐策略
- `src/simulator/policy/placement.py` — AlwaysGPU、Adaptive 放置策略
- `src/simulator/policy/migration.py` — NoMigration、PromoteOnAccess、LazyDemotion 迁移策略
- `src/simulator/policy/prefetch.py` — NoPrefetch、SequentialPrefetch、NextTokenPrefetch 预取策略
- `src/simulator/workload/generator.py` — `WorkloadGenerator`，支持 Poisson/Burst/Uniform 到达，Zipf/Normal/Uniform 长度分布
- `src/simulator/workload/trace.py` — JSONL格式的Trace读写器，用于将来对接vLLM导出
- `src/simulator/metrics/collector.py` — 事件驱动指标采集，per-step时间线和per-request统计
- `src/simulator/metrics/reporter.py` — 控制台表格、JSON、CSV三种输出格式

### 修改文件

- `scripts/run_simulator.sh` — 改为调用新CLI入口，增加Python解释器自动检测
- `scripts/run_baseline.sh` — 更新基线参数，使用新CLI策略组合
- `experiments/configs/baseline.example.yaml` — 更新为新模拟器的完整参数文档

### 保留文件

- `src/simulator/cache_simulator.py` — 原简版LRU模拟器保持可用，向后兼容

## 人工复核要求

- 验证各模型预设（layers、heads、head_dim）与实际模型卡是否一致。
- 带宽参数（GPU 1500 GB/s、CPU 16 GB/s、NVMe 4 GB/s）需根据实验室硬件实测修正。
- 当前block默认跨全部层（与vLLM行为一致），若后续需要per-layer block需修改 `KVBlock`。
- 合成负载的Zipf分布参数（alpha=1.5）需与实际线上推理trace对比校准。
- GreedyEviction 驱逐策略当前仅基于 `access_count <= 1` 的简单启发式，需要接入真实的请求状态查询。
- LazyDemotion 的 `step_threshold` 默认值（20步）需在真实trace上调试。
- `context_extension_factor` 指标的计算逻辑目前过于简化，需在后续阶段完善。

## 第三方内容检查

本次实现全部为原创代码，仅依赖Python标准库（`collections.OrderedDict`、`dataclasses`、`argparse`、`json`、`random`）。未复制、改编或引入任何第三方代码。模型配置中的参数（层数、头数、维度）来源于各模型的公开技术报告/README，属于公开事实数据。
