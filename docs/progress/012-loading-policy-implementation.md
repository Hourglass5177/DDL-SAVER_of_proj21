# 012：LoadingPolicy接口设计与加载策略实现

- 日期：2026-06-21
- 阶段：阶段3 — 策略试验台与双主线筛选（李金轩部分）

## 完成内容

### LoadingPolicy抽象接口

在 `src/simulator/policy/base.py` 新增第5个策略接口 `LoadingPolicy`，与现有 PlacementPolicy / EvictionPolicy / MigrationPolicy / PrefetchPolicy 保持一致的ABC设计模式：

- **`should_load(block_id, current_tier, hierarchy, model_cfg) → bool`**：决定load vs recompute。当block在GPU外被访问时，返回True走I/O加载路径，False走GPU重算路径。
- **`chunk_size(hierarchy, model_cfg) → int`**：返回加载粒度（tokens），控制一次I/O操作加载多少数据。

接口设计原则：不依赖"上帝视角"元数据，只使用真实推理框架可获取的信息（block所在tier、带宽、模型参数）。

### 三种加载策略实现

新增 `src/simulator/policy/loading.py`，提供三种策略：

| 策略 | 类名 | 核心逻辑 |
|------|------|---------|
| **FixedChunkLoading** | 基线 | 始终加载，固定chunk=256 tokens（对标LMCache默认） |
| **AdaptiveChunkLoading** | 自适应 | 始终加载，chunk根据CPU带宽和GPU空闲率动态缩放 [64, 1024] |
| **LoadOrRecompute** | 成本决策 | `compare(migration_cost_us, recompute_cost_us * safety_margin)` → 选更便宜的 |

**LoadOrRecompute的成本模型**：

- **加载成本** = `migration_cost_us(from_tier, GPU)`：读源tier + 写GPU的带宽时间
- **重算成本** = `tokens × recompute_flops_per_token / gpu_flops_per_us`：估算完整transformer前向传播FLOPs
- **safety_margin**（默认1.2）：偏向加载的保守系数，避免高估GPU计算可用性

### 引擎集成

`SimulationEngine` 的改动：

1. **新增 `loading` 参数**（可选，默认None → 始终加载，向后兼容）
2. **`_access_block()` 重构**：将 `migration.should_promote()` 替换为 `loading_policy.should_load()`，实现 load-vs-recompute 分流
3. **新增 `_recompute_block()` 方法**：从当前tier移除block，在GPU上重建（支付计算成本），发射 BlockRemoved(reason="recompute") + BlockStored 事件

### 重算指标追踪

`MetricsCollector` 新增重算追踪：
- 重算次数、总延迟（μs）、总字节数
- 按源tier分布（cpu→GPU重算 vs nvme→GPU重算）
- 逐步时间线记录（`StepRecord.recomputes`）
- 控制台报告和CSV导出均包含重算列

### ModelConfig扩展

为支持重算成本估算，`ModelConfig` 新增：
- `hidden_dim`：隐藏层维度（默认=`num_kv_heads * head_dim`），用于精确参数估算
- `gpu_tflops`：GPU计算吞吐量（默认150 TFLOPS，A100级别）
- `recompute_flops_per_token`：基于参数量的单token前向FLOPs估算（`2 × params`）
- `recompute_cost_us(num_tokens)`：重算时间预估方法

现有7个预设模型均补充了准确的`hidden_dim`值。

### CLI集成

- 新增 `--loading` 参数：`fixed-chunk` / `adaptive-chunk` / `load-or-recompute`
- `LOADING_POLICIES` 注册表与 Eviction/Placement/Migration/Prefetch 保持一致模式

## 验证结果

- **19个新增测试**全部通过（`tests/test_loading.py`）：策略单元测试、引擎集成测试、成本模型验证、ABC契约测试
- **16个已有测试**无回归（`tests/test_cli.py` + `tests/test_memory.py` + `tests/test_traces.py`）
- CLI端到端验证通过：`--loading load-or-recompute --trace-type zipf_stress`
- 消融实验框架验证通过：5种trace × 多种策略组合的批量运行

## 消融实验设计

新增 `experiments/run_ablation.py` — 完整的消融实验框架，对标阶段3计划中的4组消融：

| 消融组 | 配置 | 目的 |
|--------|------|------|
| **baseline** | LRU + FixedChunk | LMCache默认行为基线 |
| **eviction-only** | 变驱逐（LRU/LFU/FIFO/Greedy）+ FixedChunk | 孤立驱逐策略收益 |
| **loading-only** | LRU + 变加载（Fixed/Adaptive/LoadOrRecompute） | 孤立加载策略收益 |
| **combined** | 驱逐 × 加载交叉组合 | 策略交互效应 |

支持5种trace场景、JSON汇总输出、CSV逐步时间线导出。框架预留了高致远的SharedAware/CompletionAware/Hybrid驱逐策略接口，待实现后可直接加入。

## 关键设计决策

1. **LoadingPolicy独立于MigrationPolicy**：MigrationPolicy负责后台tier管理（降级冷block），LoadingPolicy负责按需加载决策（load vs recompute）。两者各司其职，互不干扰。

2. **重算成本使用完整前向传播FLOPs而非仅K/V投影**：因为重算K/V需要隐藏状态，而隐藏状态需要完整前向传播。使用 `2 × params` 估算更接近真实prefill成本。

3. **chunk_size作为LoadingPolicy的方法而非引擎参数**：不同加载策略天然需要不同粒度（AdaptiveChunkLoading需要动态调整，FixedChunkLoading固定），放在策略内部更合理。

## 待对接

- 高致远的Proj21Connector升级完成后，LoadingPolicy的 `should_load` 决策逻辑可映射到Connector的 `get_num_new_matched_tokens` 方法
- 高致远的驱逐策略（SharedAware/CompletionAware/Hybrid）实现后，消融实验框架的 `EVICTION_POLICIES` 注册表直接添加即可
