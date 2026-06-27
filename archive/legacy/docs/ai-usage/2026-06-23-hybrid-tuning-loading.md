# Hybrid参数可配置化 + 加载策略移植

- 日期：2026-06-23
- 负责：高致远（人工决策和复核）
- AI工具：Claude Code

## 人工工作

分析Hybrid 8维在真实系统中的信号可用性（chain维度因parent_chunk_hash=""无信号、cost与size冗余），决定权重重调方向。审查模拟器12种加载策略与真实系统5种的差距，确定优先移植EvictionAwareLoading和HybridLoading。

## AI辅助

实现全局配置传递机制（set_proj21_config→proj21_policy._proj21_config），使LMCache无参构造的策略能从kv_connector_extra_config读取参数。Hybrid/AdaptiveHybrid支持可配置权重、sample_size、recency_window、bytes_per_token。移植两种加载策略到proj21_policy.py，在connector中集成eviction pressure反馈链路。

## 验证结果

- 298测试通过
- Hybrid权重调优后TTFT -5%（63.8ms vs 67.2ms）
- 加载策略：EvictionAwareLoading/ HybridLoading已集成可用，成本模型需根据1.7B模型校准

## 人工复核

权重默认值选择经benchmark验证（chain/cost降噪、phase/size增强、shared保持原权重）。全局配置传递方案经LMCache POLICY_MAPPING无参构造验证正确。
