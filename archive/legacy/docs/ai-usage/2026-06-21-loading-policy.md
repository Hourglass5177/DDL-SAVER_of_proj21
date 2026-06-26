# 2026-06-21：LoadingPolicy接口设计、加载策略实现与深度升级

- 使用者：李金轩
- AI工具：Claude Code

## 人工工作

**第一轮（基础实现）**：根据阶段3计划确定LoadingPolicy接口的两个核心决策维度（load-vs-recompute + chunk size），设计三种加载策略（FixedChunk基线、AdaptiveChunk自适应、LoadOrRecompute成本决策），定义重算成本模型（完整transformer前向传播FLOPs估算），设计4组消融实验矩阵。

**第二轮（深度升级）**：审查代码发现4个问题（AdaptiveChunkLoading硬编码带宽基准、缺少生命周期钩子、should_load无请求上下文、safety_margin静态无学习能力）。决定对标驱逐策略21种/8维在线自适应的设计深度，设计LoadingPolicy接口扩展方案（4个生命周期钩子 + 扩展上下文 + 分析接口），设计5种新策略（EvictionAwareLoading感知驱逐压力、PriorityChunkLoading优先级加载、PrefetchCoordinatedLoading预取联动、BandwidthAdaptiveLoading带宽自适应、TierAwareLoading层级差异化），设计AdaptiveLoadOrRecompute的在线学习算法（Exponentiated Gradient + 反事实遗憾 + ε-Greedy探索）。要求全部策略支持get_stats()消融分析接口。

## AI辅助

**第一轮**：按队员确定的接口设计和策略规格，完成LoadingPolicy ABC接口、3种策略实现、引擎_recompute_block()路径、重算指标追踪（MetricsCollector + Reporter）、CLI集成、消融实验框架。遵循项目ABC模式、TYPE_CHECKING导入约定和测试风格。

**第二轮**：按队员的深度升级方案，完成接口扩展（base.py生命周期钩子）、引擎4处钩子调度、loading.py完整重写（3→9种策略含在线学习算法）、CLI/init/run_ablation三个注册表同步更新、38个测试覆盖全部策略和钩子。

## 复核

全部修改由队员审查确认。137个测试全部通过（加载38 + 驱逐76 + 其他23，零回归）。消融实验框架5种trace × 21 eviction × 9 loading组合批量运行通过。无第三方代码引入。AdaptiveChunkLoading带宽bug已修复，AdaptiveLoadOrRecompute的EG算法参数（η=0.1, ε=0.05, initial_margin=1.2）经初步验证合理。
