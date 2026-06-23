# 设计方案

## 1. 项目目标

本项目面向大模型推理中的KV Cache显存压力，设计GPU显存、CPU内存和外存之间的分层管理机制。目标是在控制迁移成本和额外系统开销的前提下，提高缓存命中率，扩展有效上下文长度，并改善推理吞吐与延迟。

## 2. 系统架构（当前实现）

```text
vLLM 0.23.0：Scheduler + Model Runner + PagedAttention
      |
KVConnectorBase_V1（动态Connector接口）
      |
Proj21Connector（继承LMCacheConnectorV1Dynamic，~720行）
      |-- Tag管道：双路径元数据注入（sampling_params + RequestTracker）
      |-- 成本模型：HF config auto-detect，经验校准(~130µs/token)
      |-- 加载决策：load-vs-recompute + eviction pressure反馈
      |-- 预取：LMCache内部lookup预热
      |
proj21_policy.py（策略层，~1600行，独立于vLLM，仅依赖LMCache）
      |-- 驱逐策略（17种）：通过LMCache BaseCachePolicy接口注入
      |-- 加载策略（7种）：should_load决策 + EG在线学习
      |-- 预取策略（4种）：prefetch_candidates决策
      |
LMCache 0.4.7：数据移动、chunk聚合、CPU/file后端
      |
GPU显存、CPU内存、外存
```

### 核心设计原则

1. **不修改vLLM源码**（除cached_tokens monkey-patch 2文件4处）。通过KVConnectorBase_V1动态加载out-of-tree Connector。
2. **策略与框架解耦**：`proj21_policy.py`仅依赖LMCache的`BaseCachePolicy`和`CacheEngineKey`，可独立测试。
3. **模拟器-真实系统语义对齐**：策略在模拟器（`src/simulator/`）中开发和验证，然后移植到真实系统（`proj21_policy.py`）。
4. **Metadata side-channel**：`MetadataRegistry`单例提供CacheEngineKey.tags之外的fallback元数据。

### 关键接口

| 接口 | 位置 | 说明 |
|------|------|------|
| `KVConnectorBase_V1` | vLLM 0.23.0 | 动态Connector加载的抽象基类 |
| `BaseCachePolicy` | LMCache 0.4.7 | 驱逐策略抽象基类（update_on_hit/put/force_evict + get_evict_candidates） |
| `Proj21LoadingPolicy` | `proj21_policy.py` | 加载策略抽象基类（should_load + 生命周期钩子） |
| `Proj21PrefetchPolicy` | `proj21_policy.py` | 预取策略抽象基类（prefetch_candidates） |
| `MetadataRegistry` | `proj21_policy.py` | 单例side-channel：per-block + per-request元数据 |
| `_ResourceMonitor` | `proj21_lmcache_bench.py` | Benchmark资源监控（vLLM进程CPU/RSS采样） |

## 3. 策略体系

### 驱逐策略（17种，全部注册到LMCache POLICY_MAPPING）

| 分类 | 策略 | 核心机制 |
|------|------|---------|
| 基线 | LRU, LFU, FIFO | 经典缓存替换 |
| 前缀感知 | SharedAware, CompletionAware, PrefixChain, **Hybrid**(8维加权), **AdaptiveHybrid**(EXP3 Bandit) | 共享度/完成感知/链拓扑 |
| 经典算法 | CLOCK, SIEVE, Hyperbolic, GDSF, LRU-2 | OS/存储系统经典 |
| 领域增强 | PhaseAware, CostAware, FreqGuard, Greedy | 生命周期/成本/污染防护 |

### 加载策略（7种）

| 策略 | 决策机制 | 学习能力 |
|------|---------|---------|
| AlwaysLoad | 始终接受命中 | 无 |
| ThresholdLoad | 命中token > 阈值 | 无 |
| CompletionAwareLoad | 跳过已完成请求块 | 无 |
| CostAwareLoad | load_cost vs recompute_cost | 无 |
| **AdaptiveLoad** | EG在线学习margin | EG regret-based |
| EvictionAwareLoading | 驱逐压力自适应margin | EMA |
| HybridLoad | 5维加权(hit_ratio/cost/sharing/phase/pressure) | 无 |

### 预取策略（4种）

NoPrefetch, Sequential, PriorityAware, Adaptive

## 4. 评估指标

### 比赛核心指标（proj21赛题性能评估维度）

| 指标 | 测量方式 | 100%权重中占比 |
|------|---------|-------------|
| KV缓存命中率 | `cached_tokens / prompt_tokens` | 性能提升(30%) |
| 平均访问延迟 | `total_e2el / total_tokens` | 性能提升(30%) |
| 有效上下文长度扩展倍数 | `total_tokens / max_gpu_tokens` | 性能提升(30%) |
| 吞吐率提升幅度 | `tokens_per_sec / baseline_tokens_per_sec` | 性能提升(30%) |
| CPU占用 | `psutil.cpu_percent()`时间序列均值 | 系统开销(20%) |
| 额外内存消耗 | vLLM进程RSS增量 | 系统开销(20%) |
| 迁移延迟 | LMCache load/store耗时 | 系统开销(20%) |

### Benchmark输出字段（全部8项）

TTFT, E2EL, Cache%, tok/s, CTX(context_extension), AccLat(avg_access_latency), CPU%, RSS delta

## 5. 开发与测试环境

| 环境 | GPU | 用途 | 状态 |
|------|-----|------|------|
| WSL2 Ubuntu 22.04 | RTX 4060 Laptop 8GB | 开发调试、策略验证 | ✅ 324测试通过 |
| 实验室 Ubuntu 原生 | RTX 4060 Ti 16GB | 正式测试 | ⏳ 环境已部署，待跑batch |

版本矩阵：vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11.0+cu130, Python 3.12, Qwen3-0.6B/1.7B

## 6. 第三方内容声明

- **vLLM**：Apache 2.0，通过KVConnectorBase_V1接口集成（out-of-tree Connector），未修改PagedAttention/CUDA kernel。cached_tokens monkey-patch（2文件4处）仅修复Python层的falsy值判断bug。
- **LMCache**：Apache 2.0，通过BaseCachePolicy + LMCacheConnectorV1Dynamic子类化集成，复用数据搬运后端。
- **策略算法**：CLOCK/SIEVE/Hyperbolic/GDSF/LRU-2/ARC/SLRU/CacheLib2Q/MQ来自公开学术论文，独立Python实现，未复制第三方源码。
- **本队原创**：HybridEviction(8维加权框架)、AdaptiveHybrid(EXP3 Bandit)、PhaseAware/CostAware/PinnedAware、AdaptiveLoad(EG在线学习)、EvictionAwareLoading、HybridLoading/HybridPrefetch。

## 7. AI工具使用声明

架构设计、模块实现和重大重构中使用了Claude Code辅助开发。人工决策包括：策略设计、接口选择、维度权重设定、审计方向。全部AI辅助记录见[ai-usage/](ai-usage/)。
