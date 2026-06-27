# 013：高级驱逐策略实现

- 日期：2026-06-21
- 阶段：阶段3 Phase 2 — 驱逐策略实现（高致远）

## 完成内容

### EvictionPolicy接口扩展

`EvictionPolicy.select_victim()` 新增两个可选参数：
- `active_request_ids: frozenset[str] | None` — 活跃请求ID集合
- `finished_request_ids: frozenset[str] | None` — 已完成请求ID集合

允许请求感知策略使用引擎提供的请求阶段信息，无需"上帝视角"。现有4个基线策略（LRU/LFU/FIFO/Greedy）保持兼容，仅GreedyEviction内部逻辑增强了finished_request_ids的使用。

### 4种高级驱逐策略

在 `src/simulator/policy/eviction.py` 新增：

| 策略 | 类名 | 核心逻辑 |
|------|------|---------|
| **SharedAwareEviction** | 基于ref_count | 优先驱逐共享度低的block（ref_count最小），高共享prefix block保留在GPU。LRU打破平局。 |
| **CompletionAwareEviction** | 基于请求阶段 | 三级优先级：(1)已完成请求的block → (2)低访问次数block → (3)LRU回退。使用finished_request_ids获取权威phase信息。 |
| **PrefixChainEviction** | 基于parent_chunk_hash链 | 统计每个block在tier中有多少个依赖block（子节点），优先驱逐叶子节点（0或最少依赖数）。保护链完整性。 |
| **HybridEviction** | 综合加权打分 | 线性组合4个信号：shared(0.4) + completion(0.3) + chain(0.2) + recency(0.1)。权重可配置且自动归一化。高分→优先驱逐。 |

所有策略只使用真实系统可获取的元数据（ref_count、request_id、chunk_hash/parent_chunk_hash、access_step），不使用上帝视角。

### 集成更新

- `src/simulator/policy/__init__.py`：导出4个新策略
- `src/simulator/cli.py`：EVICTION_POLICIES注册表新增 `shared-aware`、`completion-aware`、`prefix-chain`、`hybrid`
- `src/simulator/core/engine.py`：`_evict_if_needed()` 将活跃/已完成请求ID传递给驱逐策略
- `experiments/run_ablation.py`：EVICTION_POLICIES和ABLATION_GROUPS均已更新，8种驱逐策略可用于消融实验

### 测试

- 45个新测试（`tests/test_eviction.py`）：接口合规性、每种策略的单元测试、引擎集成smoke
- 35个已有测试无回归
- 消融框架端到端验证：eviction-only组8种策略全部正常运行

### 设计决策

1. **接口扩展选择**：在`select_victim`签名中直接添加可选参数，而非创建Context对象。原因：4个已有策略只需接受新参数即可兼容；新策略按需使用。未来若参数增多可重构为Context。

2. **PrefixChainEviction的O(N²)复杂度**：每个eviction调用扫描tier中所有block以建立反向依赖索引。tier容量通常<256 blocks，模拟器场景可接受。生产实现应维护增量更新的反向依赖索引。

3. **HybridEviction权重归一化**：用户提供的权重自动归一化至和为1.0，方便实验中直接比较不同配置。

## 验证结果

- `python -m pytest tests/ -v`：80 passed
- `python experiments/run_ablation.py --group eviction-only --trace multi_turn_dialogue`：8种策略正常运行，结果合理
- `python -m src.simulator.cli --eviction hybrid --trace-type multi_turn_dialogue`：端到端通过

## 下一步（高致远）

- 在不同trace场景（rag_long_doc、agent_tool_call、zipf_stress）和更大GPU配置下对比驱逐策略收益
- 与LoadingPolicy组合实验（combined消融组）
- 选出最优驱逐候选后，将驱逐逻辑映射到Proj21Connector的LMCache决策点
- GPU smoke测试（真实系统验证）
