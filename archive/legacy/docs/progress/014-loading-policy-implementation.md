# 014：LoadingPolicy接口设计、加载策略深度实现与跨策略联动

- 日期：2026-06-21（四轮迭代完成）
- 阶段：阶段3 — 策略试验台与双主线筛选（李金轩部分）

## 完成内容

### 第一轮（基础实现）

**LoadingPolicy抽象接口**：在 `src/simulator/policy/base.py` 新增第5个策略接口，含 `should_load` 和 `chunk_size` 两个核心方法。

**三种基础加载策略**：FixedChunkLoading / AdaptiveChunkLoading / LoadOrRecompute。
**引擎集成**、**重算成本模型**、**消融实验框架**。

### 第二轮（深度升级 — 对标驱逐策略21种/8维自适应）

**LoadingPolicy接口扩展**：新增4个生命周期钩子（`on_access`/`on_load`/`on_recompute`/`on_evict`）、扩展上下文参数（`active_request_ids`/`finished_request_ids`/`current_step`）、`get_stats()`分析接口。

**9种加载策略**（从3种扩展到9种，分三个Phase）：
- Phase 1：FixedChunkLoading / AdaptiveChunkLoading / LoadOrRecompute（增强）
- Phase 2a：EvictionAwareLoading / PriorityChunkLoading / PrefetchCoordinatedLoading / BandwidthAdaptiveLoading / TierAwareLoading
- Phase 3：AdaptiveLoadOrRecompute（本队原创：EG在线学习 + ε-Greedy探索 + 反事实遗憾）

### 第三轮（跨策略联动 + Bug修复）

**策略联动架构**：通过引擎 `_run_prefetch` / `_access_block` / `_evict_from_gpu` 三个枢纽，实现 Loading ↔ Prefetch ↔ Eviction 三方双向协调。新增正式协调API（`get_load_rate`/`set_eviction_pressure`/`get_eviction_pressure`/`get_prefetch_pressure`）替代私有属性读取。

**修复的Bug**（7处）：s_shared公式反了、硬编码带宽、TierAware chunk_size固定、漏传 loading_pressure、私有属性读取、HistoryPattern空实现。

### 第四轮（策略扩展至12种 — 对标驱逐策略21种）

**新增3种加载策略**（9→12，Phase 2b）：

| 策略 | CLI key | 核心思路 | 对标设计 |
|------|---------|---------|---------|
| **CompletionAwareLoading** | `completion-aware` | 跳过已完成/近完成请求的block加载。支持`inner`参数组合 | CompletionAwareEviction |
| **CostBenefitLoading** | `cost-benefit` | 正式ROI分析：expected_future_hits × latency_saving vs load_cost + eviction_risk_premium | 经济学成本收益模型 |
| **HybridLoading** | `hybrid` | 5维加权打分（cost/pressure/sharing/phase/tier），可配置权重 | HybridEviction 的加载版 |

## 验证结果

- **181个测试全部通过**（加载46 + 预取37 + 驱逐76 + 其他22，零回归）
- 覆盖：12种加载策略、生命周期钩子、扩展签名向后兼容、跨策略联动、引擎集成

## 12种加载策略总览

| # | Phase | 策略 | CLI key | 决策类型 | 学习能力 |
|---|-------|------|---------|---------|---------|
| 1 | P1 | FixedChunkLoading | `fixed-chunk` | 始终加载 | 无 |
| 2 | P1 | AdaptiveChunkLoading | `adaptive-chunk` | 始终加载 | 自适应chunk |
| 3 | P1 | LoadOrRecompute | `load-or-recompute` | 静态margin | 无 |
| 4 | P2a | EvictionAwareLoading | `eviction-aware` | 动态margin | 驱逐率EMA |
| 5 | P2a | PriorityChunkLoading | `priority-chunk` | 优先级加载 | 无 |
| 6 | P2a | PrefetchCoordinatedLoading | `prefetch-coordinated` | 始终加载 | 双向协调 |
| 7 | P2a | BandwidthAdaptiveLoading | `bandwidth-adaptive` | 始终加载 | 带宽EMA |
| 8 | P2a | TierAwareLoading | `tier-aware` | 按tier决策 | 无 |
| 9 | P2b | CompletionAwareLoading | `completion-aware` | 跳过近完成 | inner组合 |
| 10 | P2b | CostBenefitLoading | `cost-benefit` | ROI决策 | 驱逐率EMA |
| 11 | P2b | HybridLoading | `hybrid` | 5维打分 | 可配置权重 |
| 12 | P3 | AdaptiveLoadOrRecompute | `adaptive-load-or-recompute` | EG在线margin | EG + ε-Greedy |

## 与驱逐策略的架构对标（最终）

| 维度 | 驱逐策略 | 加载策略 | 预取策略 |
|------|---------|---------|---------|
| 策略数量 | 21 | **12** | **12** |
| 生命周期钩子 | 3 | 4 | 5 |
| 请求上下文 | ✅ | ✅ | ✅ |
| 在线学习 | EG (AdaptiveHybrid) | EG (AdaptiveLoadOrRecompute) | PI-control (AdaptivePrefetch) |
| 多维度打分 | HybridEviction (8维) | HybridLoading (5维) | HybridPrefetch (5维) |
| 分析接口 | get_stats | get_stats | get_stats |
| Decorator组合 | PinnedAwareWrapper | CompletionAwareLoading | BudgetAware/EvictionCoordinated/Adaptive |
| 跨策略协调 | get_eviction_pressure | get_load_rate/set_eviction_pressure/get_prefetch_pressure | get_prefetch_pressure |

## 关键设计决策

1. **引擎自算共享压力信号**：`_eviction_pressure_ema` 和 `_load_pressure_ema` 由引擎更新，优先调用策略正式API，fallback到引擎计算值。

2. **双向协调**：`PrefetchCoordinatedLoading` 既接收预取状态也暴露加载状态。预取策略通过 `loading_pressure` 感知加载活动。

3. **Decorator组合模式**：`CompletionAwareLoading`、`CostBenefitLoading`、`HybridLoading` 可通过 `inner` 参数包装任意基础加载策略。

4. **多因子打分解耦**：HybridLoading/HybridPrefetch/HybridEviction 三者采用一致的权重归一化 + 阈值决策模式。
