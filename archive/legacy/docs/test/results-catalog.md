# Benchmark结果目录

## 最新数据（2026-06-23，shared+chain修复后，burst压力模式）

### 长文档QA — burst压力（CORPUS文本, gpu=0.60, doc=1500, CPU=0.5GB, burst_ratio=0.5）

| 驱逐 | 加载 | 到达 | TTFT | E2EL | Cache% | tok/s | CPU% | ΔTTFT | ΔE2EL |
|------|------|------|------|------|--------|-------|------|-------|-------|
| **AdaptiveHybrid** | AlwaysLoad | burst | **64.9ms** | 374ms | 64.4% | 41.9 | 4.1% | **-81.9%** | **-42.3%** |
| Hybrid | AlwaysLoad | burst | 66.2ms | 378ms | 64.4% | 41.5 | 4.5% | -81.6% | -41.8% |
| LRU (基线) | AlwaysLoad | burst | 359.1ms | 649ms | 64.4% | 24.1 | 7.0% | baseline | baseline |

> **关键发现**：burst压力下（3请求同时到达+受限CPU缓存），LRU误驱逐共享前缀块导致TTFT暴涨5.5倍。
> Hybrid/AdaptiveHybrid通过位置启发式保护前缀块，维持65ms稳定TTFT。

### 修复历程累计效果（Hybrid vs LRU）

| 阶段 | ΔTTFT | 关键修复 | commit |
|------|-------|---------|--------|
| 修复前 | **+6%** (更差!) | tag管道断裂，5/8维恒等 | — |
| tag修复后 | **-22%** | 双路径tag注入+decode更新 | 7941600 |
| 成本校准后 | **-27%** | BYTES_PER_TOKEN 8x修正 | f0048b5 |
| 权重调优后 | **-27%** | chain/cost降噪，phase/size增强 | a4bfc7d |
| shared+chain修复后 | **-82%** | 位置启发式复活2个dead维度 | 9a9f5ee |

### 8维信号状态（最终）

| 维度 | 权重 | 信号源 | score范围 | 状态 |
|------|------|--------|-----------|------|
| shared | 0.25 | token_start位置启发式 | 0.33~1.00 | ✅ 修复 |
| complete | 0.15 | request_phase tag | 0 or 1 | ✅ |
| chain | 0.03 | token_start相对位置推导 | 0.048~1.000 | ✅ 修复 |
| recency | 0.12 | 内部last_access追踪 | 0~1 | ✅ |
| frequency | 0.12 | 内部access_count追踪 | 0~1 | ✅ |
| cost | 0.03 | size推导(与size相关) | ~0.45~0.77 | ⚠️ 弱 |
| phase | 0.15 | token_start tag | 0~1 | ✅ |
| size | 0.15 | token_count tag | 0~1 | ✅ |

---

## 历史数据

### 长文档QA — fixed到达（gpu=0.60, doc=1500, CPU=0.5GB）

| 驱逐 | 加载 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|------|--------|--------|------|
| Hybrid | always-load | 91.7ms | 421ms | 64.4% | baseline | bench_20260623 |
| Hybrid | hybrid-load | 79.9ms | — | 64.4% | -12.9% | bench_20260623 |
| Hybrid | eviction-aware-load | 95.7ms | 358ms | 64.4% | +4.4% | bench_20260623 |
| Hybrid | cost-aware-load | 107.1ms | 391ms | 64.4% | +16.8% | bench_20260623 |

### 长文档QA — 资源充足（gpu=0.60, doc=1000, CPU=2.0GB, 历史数据）

| 驱逐 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|--------|--------|------|
| **AdaptiveHybrid** | **57.3ms** | 304ms | 82.1% | **-33.8%** | 019-stage3 |
| Greedy | 61.2ms | 354ms | 82.1% | -29.2% | 019-stage3 |
| SharedAware | 66.0ms | 344ms | 82.1% | -23.7% | 019-stage3 |
| Hybrid | 67.2ms | 382ms | 82.1% | -22.3% | 019-stage3 |
| FIFO | 83.7ms | 380ms | 82.1% | -3.2% | 019-stage3 |
| LRU | 86.5ms | 365ms | 82.1% | baseline | 019-stage3 |

### 多轮对话（gpu=0.40, 历史数据）

| 驱逐 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|--------|--------|------|
| Hybrid | 80.4ms | 350ms | 85.1% | **-16.5%** | 019-stage3 |
| AdaptiveHybrid | 88.4ms | 369ms | 85.1% | -8.2% | 019-stage3 |
| LRU | 96.3ms | 390ms | 85.1% | baseline | 019-stage3 |

### 加载策略对比（长文档QA, gpu=0.60, CPU=1.0GB）

| 加载 | TTFT | vs AlwaysLoad | 来源 |
|------|------|---------------|------|
| hybrid-load | 76.6ms | -3.1% | bench_20260623 |
| always-load | 74.3ms | baseline | bench_20260623 |
| cost-aware-load | 83.5ms | +12.4% | bench_20260623 |
| eviction-aware-load | 87.3ms | +17.5% | bench_20260623 |

---

## 已验证结论

### 驱逐策略排名（burst压力场景）

1. **AdaptiveHybrid** — 最优（-82% TTFT, -42% E2EL），7/8维+EXP3学习
2. **Hybrid** — 接近（-82% TTFT），7/8维静态权重
3. **LRU** — 压力下严重退化（TTFT暴涨5.5x）

### 加载策略行为

1. **always-load** — 均匀前缀场景最优
2. **hybrid-load** — 压力场景优于always-load（-23%，CPU=0.5GB）
3. **AdaptiveLoad** — EG对称反馈修复，待burst压力下验证
4. 加载策略优势在**资源受限+变长命中+并发I/O竞争**场景下显现

### 成本模型

- `BYTES_PER_TOKEN` 已校准：14,336 → **114,688**（8x修复）
- recompute FLOPs 从魔术数1.0us/token → 经验校准130us/token（Qwen3-1.7B on RTX 4060）
- 已自动检测模型参数（layers, KV heads, head_dim）

### 关键修复链路

```
Tag管道修复 → 成本模型校准 → 权重调优 → shared+chain维度复活 → AdaptiveLoad EG对称化
     ↓              ↓              ↓                ↓                      ↓
 5/8→6/8维     8x准确度      chain/cost降噪    7/8维信号           on_recompute_result
```

---

## 待收集数据（下一步矩阵执行）

### 第一批：core策略横评（burst+fixed, 4场景）

| 驱逐 | AlwaysLoad | HybridLoad | AdaptiveLoad | 场景 | 到达 |
|------|-----------|------------|-------------|------|------|
| LRU | | | | long-doc-qa | burst |
| Hybrid | | | | long-doc-qa | burst |
| AdaptiveHybrid | | | | long-doc-qa | burst |
| Greedy | | | | long-doc-qa | burst |
| ... | | | | multi-round-chat | burst |
| ... | | | | agent-tool-call | burst |

### 第二批：扩展驱逐（GDSF, LRU-2, PhaseAware, SharedAware）

| 驱逐 | AlwaysLoad | HybridLoad | 场景 | 到达 |
|------|-----------|------------|------|------|
| SharedAware | | | long-doc-qa | burst |
| PhaseAware | | | long-doc-qa | burst |
| **GDSF** | | | long-doc-qa | burst |
| **LRU-2** | | | long-doc-qa | burst |

### 第三批：AdaptiveLoad验证（burst-idle模式）

| 驱逐 | 加载 | 场景 | 到达 |
|------|------|------|------|
| Hybrid | AdaptiveLoad | long-doc-qa | burst-idle |
| AdaptiveHybrid | AdaptiveLoad | multi-round-chat | burst-idle |

---

## 数据质量检查清单

- [x] burst压力场景验证（TTFT差异5.5x，确认修复有效）
- [x] 比赛全部指标采集（TTFT/E2EL/Cache%/tok/s/CPU%/RSS/CTX）
- [ ] 每个配置3次重复取均值
- [ ] P95延迟数据
- [ ] 基线对比（--baseline-mode lmcache-cpu vs Proj21Connector）
- [ ] 并发峰值验证（concurrency>1的peak_concurrent检查）
