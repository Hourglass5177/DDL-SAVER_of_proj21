# Benchmark结果目录

## 已确认数据（Qwen3-1.7B, RTX 4060 8GB, 资源受限配置）

### 长文档QA（CORPUS文本, gpu=0.60, doc=1500, CPU=0.5GB）

| 驱逐 | 加载 | 到达 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|------|------|--------|--------|------|
| Hybrid | always-load | fixed | 91.7ms | 421ms | 64.4% | baseline | bench_20260623 |
| Hybrid | hybrid-load | fixed | 79.9ms | — | 64.4% | -12.9% | bench_20260623 |
| Hybrid | eviction-aware-load | fixed | 95.7ms | 358ms | 64.4% | +4.4% | bench_20260623 |
| Hybrid | cost-aware-load | fixed | 107.1ms | 391ms | 64.4% | +16.8% | bench_20260623 |

### 长文档QA（CORPUS文本, gpu=0.60, doc=1000, CPU=2.0GB, 历史数据）

| 驱逐 | 加载 | 到达 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|------|------|--------|--------|------|
| **AdaptiveHybrid** | AlwaysLoad | sequential | **57.3ms** | 304ms | 82.1% | **-33.8%** | 019-stage3 |
| Greedy | AlwaysLoad | sequential | 61.2ms | 354ms | 82.1% | -29.2% | 019-stage3 |
| SharedAware | AlwaysLoad | sequential | 66.0ms | 344ms | 82.1% | -23.7% | 019-stage3 |
| Hybrid | AlwaysLoad | sequential | 67.2ms | 382ms | 82.1% | -22.3% | 019-stage3 |
| FIFO | AlwaysLoad | sequential | 83.7ms | 380ms | 82.1% | -3.2% | 019-stage3 |
| LRU (基线) | AlwaysLoad | sequential | 86.5ms | 365ms | 82.1% | baseline | 019-stage3 |

### 多轮对话（CORPUS文本, gpu=0.40, 历史数据）

| 驱逐 | 加载 | 到达 | TTFT | E2EL | Cache% | vs LRU | 来源 |
|------|------|------|------|------|--------|--------|------|
| Hybrid | AlwaysLoad | sequential | 80.4ms | 350ms | 85.1% | **-16.5%** | 019-stage3 |
| AdaptiveHybrid | AlwaysLoad | sequential | 88.4ms | 369ms | 85.1% | -8.2% | 019-stage3 |
| LRU (基线) | AlwaysLoad | sequential | 96.3ms | 390ms | 85.1% | baseline | 019-stage3 |

### 加载策略对比（长文档QA, gpu=0.60, CPU=1.0GB, 并发=2）

| 加载 | TTFT | vs AlwaysLoad | 来源 |
|------|------|---------------|------|
| hybrid-load | 76.6ms | -3.1% | bench_20260623 |
| always-load | 74.3ms | baseline | bench_20260623 |
| cost-aware-load | 83.5ms | +12.4% | bench_20260623 |
| eviction-aware-load | 87.3ms | +17.5% | bench_20260623 |

### 加载策略对比（多轮对话, gpu=0.40）

| 加载 | TTFT | E2EL | tok/s | 来源 |
|------|------|------|-------|------|
| always-load | 70.7ms | 358.6ms | 44.0 | bench_20260623 |
| hybrid-load | 88.2ms | **338.0ms** | **46.0** | bench_20260623 |

> hybrid-load以TTFT换E2EL和吞吐（变长命中场景的优势）

---

## 已验证的已知结论

### 驱逐策略排名（长文档QA，资源充足场景）

1. **AdaptiveHybrid** — 最优（-34% TTFT），EXP3学习恢复
2. **Greedy** — 强基线（-30%），request_phase信号极强
3. **SharedAware/Hybrid** — 稳定优势（-22~-24%）
4. **LRU** — 必要基线

### 加载策略行为

1. **always-load** — 默认最优（均匀大前缀场景）
2. **hybrid-load** — 压力场景下优于always-load（-23%，CPU=0.5GB）
3. **cost-aware-load / eviction-aware-load** — 成本模型需进一步校准
4. 加载策略优势在**资源受限+变长命中+并发I/O竞争**场景下显现

### 成本模型

- `BYTES_PER_TOKEN` 已校准：14,336 → **114,688**（8x修复）
- recompute FLOPs 从魔术数1.0us/token → 经验校准130us/token
- 已自动检测模型参数（layers, KV heads, head_dim）

### Tag管道

- `on_new_request()` 双路径注入（sampling_params + RequestTracker）
- `get_num_new_matched_tokens()` decode阶段更新
- 修复前Hybrid +6% vs LRU → 修复后 -22% vs LRU

---

## 待收集数据（本次矩阵执行后填入）

### 第一批：核心策略横评

| 驱逐 | AlwaysLoad-TTFT | CostAwareLoad-TTFT | HybridLoad-TTFT | 场景 | 到达 |
|------|----------------|-------------------|-----------------|------|------|
| LRU | | | | long-doc-qa | fixed |
| Greedy | | | | long-doc-qa | fixed |
| Hybrid | | | | long-doc-qa | fixed |
| AdaptiveHybrid | | | | long-doc-qa | fixed |
| ... | | | | ... | ... |

### 第二批：扩展驱逐

| 驱逐 | AlwaysLoad-TTFT | HybridLoad-TTFT | 场景 | 到达 |
|------|----------------|-----------------|------|------|
| SharedAware | | | | fixed |
| PhaseAware | | | | fixed |
| GDSF | | | | fixed |
| LRU-2 | | | | fixed |

### 第三批：burst-idle + AdaptiveLoad

| 驱逐 | 加载 | TTFT | 场景 | 到达 |
|------|------|------|------|------|
| Hybrid | AdaptiveLoad | | long-doc-qa | burst-idle |
| AdaptiveHybrid | AdaptiveLoad | | multi-round-chat | burst-idle |

---

## 数据质量检查清单

- [ ] 每个配置至少运行3次取均值（当前仅1次）
- [ ] P95延迟数据（当前仅均值）
- [ ] 基线对比数据（--baseline-mode lmcache-cpu，未执行）
- [ ] 系统开销完整采集（CPU/Memory时间序列，已支持但未验证）
- [ ] 并发峰值验证（peak_concurrent，已支持但未验证）
- [ ] 错误率分析（error_samples，已支持但未验证）
