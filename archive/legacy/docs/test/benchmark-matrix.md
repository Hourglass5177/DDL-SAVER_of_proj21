# proj21 Benchmark测试矩阵

日期：2026-06-23（Batch1完成后更新） | 已跑：72/72 OK

## 压力配置（增强后）

| 参数 | Batch1(旧) | **当前** | 变化 |
|------|-----------|---------|------|
| doc_tokens | 1500 | **2500** | +67% |
| num_queries | 3 | **6** | +100%，等待20+驱逐事件 |
| prompts | 6 | **12** | EXP3/EG有更多样本 |
| gpu_util | 0.55 | 0.55 | 保持 |
| lmcache_cpu | 0.5GB | 0.5GB | 保持 |
| turns (chat) | 3 | **4** | +33% |

## 矩阵规则

- **驱逐+加载**：每次可选择性测试（2-4种）
- **场景+到达**：**每次必须全量**（保证全面覆盖）
- **所有指标**：TTFT + E2EL + CPU% + Cache% + tok/s + CTX + RSS 同时计算、对比、展示

## 当前矩阵（Batch2）

```
4 驱逐 × 3 加载 × 3 场景 × 3 到达 = 108 组 (~3.5h)
```

| 维度 | 策略 |
|------|------|
| 驱逐 | LRU, Hybrid, AdaptiveHybrid, Greedy |
| 加载 | AlwaysLoad, HybridLoad, AdaptiveLoad |
| 场景 | LongDocQA, MultiChat, AgentTool |
| 到达 | Burst, Fixed, BurstIdle |

| 参数 | 值 | 说明 |
|------|-----|------|
| doc_tokens | 2500 | +67% vs Batch1 |
| num_queries | 6 | 12 prompts, 更多驱逐事件 |
| lmcache_cpu_gb | 0.3 | -40% vs Batch1 (0.5), 驱逐更频繁 |
| turns | 4 | +33% vs Batch1 (3) |
| gpu_util | 0.55 | 保持 |

### 每行输出格式
```
OK TTFT=86ms E2EL=395ms cache=64.4% tok/s=40 CTX=1.7 CPU=4% RSS=0MB [12ok]
```

## 待跑矩阵

### Batch3: 驱逐横评
```
5 驱逐 × 1 加载 × 3 场景 × 3 到达 = 45 组
驱逐: LRU, Greedy, SharedAware, PhaseAware, GDSF, LRU-2
加载: AlwaysLoad
```

### Batch4: 加载对比
```
2 驱逐 × 2 加载 × 3 场景 × 3 到达 = 36 组
驱逐: Hybrid, AdaptiveHybrid
加载: AdaptiveLoad, CostAwareLoad
```

## Batch1结果摘要

| 发现 | 详情 |
|------|------|
| 最佳TTFT | LRU+HybridLoad 77.2ms (Burst LongDocQA) |
| 最佳E2EL | Greedy+HybridLoad 326.6ms |
| 系统开销 | CPU 4.1%均值, RSS 0.2MB增量 |
| 限制 | 6请求过短，EXP3未收敛；LRU+HybridLoad最优说明加载>驱逐 |

→ 解决：num_queries 3→6 延长，压力指标全部展示
