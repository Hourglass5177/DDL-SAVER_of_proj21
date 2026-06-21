# 2026-06-21：LoadingPolicy接口设计与加载策略实现

- 使用者：李金轩
- AI工具：Claude Code

## 人工工作
根据阶段3计划确定LoadingPolicy接口的两个核心决策维度（load-vs-recompute + chunk size），设计三种加载策略（FixedChunk基线、AdaptiveChunk自适应、LoadOrRecompute成本决策），定义重算成本模型（完整transformer前向传播FLOPs估算），设计4组消融实验矩阵（baseline/eviction-only/loading-only/combined）。

## AI辅助
按队员确定的接口设计和策略规格，在现有模拟器架构（5种策略接口、17个模块）中完成代码实现：LoadingPolicy ABC接口、3种策略实现、引擎`_recompute_block()`路径、重算指标追踪（MetricsCollector + Reporter）、CLI集成、消融实验框架。全部遵循项目现有的ABC模式、TYPE_CHECKING导入约定和测试风格。

## 复核
全部修改由队员审查确认。35个测试全部通过（19新增 + 16已有，零回归）。消融实验框架5种trace × 多组策略端到端验证通过。无第三方代码引入。ModelConfig预设模型的hidden_dim值已核实与官方规格一致。
