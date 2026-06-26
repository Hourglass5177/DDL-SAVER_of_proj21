# 015：PrefetchPolicy接口扩展与预取策略深度实现

- 日期：2026-06-21（两轮迭代完成）
- 阶段：阶段3 — 策略试验台与双主线筛选（李金轩部分）

## 完成内容

### 第一轮（基础实现 + 深度升级）

**PrefetchPolicy接口扩展**：对标 EvictionPolicy/LoadingPolicy，新增5个生命周期钩子（`on_prefetch_issued`/`on_prefetch_hit`/`on_prefetch_waste`/`on_access`/`on_evict`）+ 扩展上下文（`finished_request_ids`/`eviction_pressure`/`loading_pressure`）+ `get_stats()`/`get_prefetch_pressure()` 分析接口。

**9种预取策略**（从3种扩展到9种，分三个Phase）：
- Phase 1：NoPrefetch / SequentialPrefetch / NextTokenPrefetch（增强）
- Phase 2a：PriorityAwarePrefetch / PredictivePrefetch / HistoryPatternPrefetch / BudgetAwarePrefetch / EvictionCoordinatedPrefetch
- Phase 3：AdaptivePrefetch（本队原创：PI控制回路在线学习α）

### 第二轮（策略扩展至12种）

**新增3种预取策略**（9→12，Phase 2b）：

| 策略 | CLI key | 核心思路 | 对标设计 |
|------|---------|---------|---------|
| **CompletionAwarePrefetch** | `completion-aware` | 跳过近完成请求的block预取，带宽集中给长运行请求 | CompletionAwareEviction |
| **LookaheadPrefetch** | `lookahead` | 利用chunk_hash链式关系预测子block：维护parent→children索引，访问父block时预取子block | PrefixChainEviction 的预取版 |
| **HybridPrefetch** | `hybrid` | 5维加权打分（priority/recency/sharing/phase/cost），可配置权重 | HybridEviction 的预取版 |

## 12种预取策略总览

| # | Phase | 策略 | CLI key | 预测方式 | 学习能力 |
|---|-------|------|---------|---------|---------|
| 1 | P1 | NoPrefetch | `none` | 无 | 无 |
| 2 | P1 | SequentialPrefetch | `sequential` | Round-robin | 无 |
| 3 | P1 | NextTokenPrefetch | `next-token` | 近期优先 | 无 |
| 4 | P2a | PriorityAwarePrefetch | `priority-aware` | 多因子优先级 | 无 |
| 5 | P2a | PredictivePrefetch | `predictive` | 滑动窗口频率 | 访问模式学习 |
| 6 | P2a | HistoryPatternPrefetch | `history-pattern` | 转移概率表 | Markov链学习 |
| 7 | P2a | BudgetAwarePrefetch | `budget-aware` | inner+wrapper | inner组合 |
| 8 | P2a | EvictionCoordinatedPrefetch | `eviction-coordinated` | inner+wrapper | 驱逐感知 |
| 9 | P2b | CompletionAwarePrefetch | `completion-aware` | inner+wrapper | inner组合 |
| 10 | P2b | LookaheadPrefetch | `lookahead` | 链式hash前瞻 | 索引学习 |
| 11 | P2b | HybridPrefetch | `hybrid` | 5维加权打分 | 可配置权重 |
| 12 | P3 | AdaptivePrefetch | `adaptive` | PI控制α | α在线学习 + ε-Greedy |

## 跨策略联动

- 引擎 `_run_prefetch()` 每步将 `eviction_pressure` + `loading_pressure` 传入 `schedule()`
- `EvictionCoordinatedPrefetch` 感知驱逐压力缩减预取，感知加载压力避免带宽争抢
- `AdaptivePrefetch` 感知加载压力缩减有效α
- `LookaheadPrefetch.on_access()` 从 `tier.blocks[block_id]` 提取 `parent_chunk_hash` 构建父→子索引
- `HistoryPatternPrefetch.on_access()` 从 `tier.blocks[block_id].request_id` 查询请求，构建转移表

## 引擎集成

引擎4处钩子调度：
- `_run_prefetch`：计算共享压力信号 → 传入 `schedule()` → 调用 `set_prefetch_state()` + `set_eviction_pressure()` 通知加载策略
- `_access_block`：检测 prefetch hit → `on_prefetch_hit`；每次访问 → `on_access`（模式学习）
- `_evict_from_gpu`：检测 prefetch waste → `on_prefetch_waste`；每次驱逐 → `on_evict`

## 验证结果

- **181个测试全部通过**（预取37 + 加载46 + 驱逐76 + 其他22，零回归）
- 覆盖：12种预取策略单元测试、生命周期钩子、扩展签名向后兼容、引擎集成、ABC契约

## 设计模式

- **Decorator模式**：BudgetAwarePrefetch / EvictionCoordinatedPrefetch / CompletionAwarePrefetch / AdaptivePrefetch 通过 `inner` 参数包装任意基础预取策略，形成 `AdaptivePrefetch(BudgetAwarePrefetch(PriorityAwarePrefetch()))` 式的策略组合
- **Observer模式**：生命周期钩子作为事件通知机制，引擎在确定性位置调用所有策略的对应钩子
- **Strategy模式**：`schedule()` 作为核心决策点，各策略实现不同算法
- **Index模式**：LookaheadPrefetch 维护 parent_chunk_hash → children 反向索引，O(1)查找子block
