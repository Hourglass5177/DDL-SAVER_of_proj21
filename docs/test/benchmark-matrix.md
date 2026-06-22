# proj21 全量Benchmark测试矩阵

日期：2026-06-23（shared+chain修复后更新） | 状态：待执行

## 策略修复状态（执行前确认）

| 策略 | 类型 | 修复日期 | 状态 |
|------|------|---------|------|
| **AdaptiveHybrid** | 驱逐 | 2026-06-23 | ✅ 7/8维信号 + EXP3完整学习 |
| **Hybrid** | 驱逐 | 2026-06-23 | ✅ 7/8维信号（shared+chain位置启发式） |
| **AdaptiveLoad** | 加载 | 2026-06-23 | ✅ EG对称反馈 + 成本比较代理 |
| Greedy | 驱逐 | — | ✅ 无已知问题 |
| SharedAware | 驱逐 | — | ✅ 无已知问题 |
| PhaseAware | 驱逐 | — | ✅ 无已知问题 |
| **GDSF** | 驱逐 | — | 🆕 首测（堆+inflation机制） |
| **LRU-2** | 驱逐 | — | 🆕 首测（多时间戳追踪） |
| LRU | 驱逐 | — | ✅ 基线 |
| CostAwareLoad | 加载 | 2026-06-23 | ✅ 成本已校准 |
| HybridLoad | 加载 | — | ✅ 已验证(-23% TTFT) |

## 矩阵规模

```
第一批(core):  4驱逐 × 3加载 × 3场景 × 2到达 = 72组  (~2.5h)
第二批(extend): 4驱逐 × 2加载 × 3场景 × 1到达 = 24组  (~1h)
第三批(aload):  2驱逐 × 2加载 × 2场景 × 1到达 = 8组   (~0.5h)
────────────────────────────────────────────────────────────
总计: 104组 (~4h)
```

相比原计划384组大幅精简——修复已验证的核心差距（burst下5.5x），不需要穷举来证明价值。

---

## 第一批：核心策略横评（72组，~2.5h）

### 驱逐策略（4种）
| # | 策略 | CLI Key | 选择理由 |
|---|------|---------|---------|
| 1 | LRU | `proj21-lru` | 必要基线 |
| 2 | Hybrid | `proj21-hybrid` | 7/8维静态权重，已修复 |
| 3 | AdaptiveHybrid | `proj21-adaptive-hybrid` | 7/8维+EXP3，已修复 |
| 4 | Greedy | `proj21-greedy` | 已验证强基线(-30%) |

### 加载策略（3种）
| # | 策略 | CLI Key | 选择理由 |
|---|------|---------|---------|
| 1 | AlwaysLoad | `always-load` | 必要基线 |
| 2 | HybridLoad | `hybrid-load` | 已验证压力下优势(-23%) |
| 3 | AdaptiveLoad | `adaptive-load` | EG修复后首测 |

### 场景（3种）
| # | 场景 | 理由 |
|---|------|------|
| 1 | `long-doc-qa` | 大共享前缀，最核心场景 |
| 2 | `multi-round-chat` | 增长历史，变长命中 |
| 3 | `agent-tool-call` | 变长工具结果，加载决策取舍 |

### 到达模式（2种）
| # | 模式 | 理由 |
|---|------|------|
| 1 | `burst` (burst_ratio=0.5) | 已验证5.5x差距，主力压力模式 |
| 2 | `fixed` (interval=0.1) | 稳定基线对照 |

### 资源配置
- gpu=0.60, lmcache_cpu=0.5GB, max-model-len=4096
- doc_tokens=1500, num_queries=3, max_tokens=16
- concurrency=1, CORPUS文本

---

## 第二批：扩展驱逐（24组，~1h）

### 新增驱逐策略（4种）
| # | 策略 | CLI Key | 核心机制 | 预期差异化 |
|---|------|---------|---------|-----------|
| 1 | SharedAware | `proj21-shared-aware` | ref_count感知 | 与Hybrid的shared维度对比 |
| 2 | PhaseAware | `proj21-phase-aware` | 边界保护+三级优先级 | 与Greedy对比（同为request_phase系） |
| 3 | **GDSF** | `proj21-gdsf` | 最小堆+inflation+size | 🆕 唯一堆结构驱逐 |
| 4 | **LRU-2** | `proj21-lru-2` | 倒数第2次访问时间戳 | 🆕 抗突发污染 |

### 加载策略（2种）：AlwaysLoad, HybridLoad
### 场景（3种）：long-doc-qa, multi-round-chat, agent-tool-call
### 到达模式（1种）：burst

---

## 第三批：AdaptiveLoad验证（8组，~0.5h）

验证EG修复后的在线学习效果——需要burst-idle模式给EG足够时间收敛。

| 驱逐 | 加载 | 场景 | 到达 |
|------|------|------|------|
| Hybrid | AdaptiveLoad | long-doc-qa | burst-idle |
| AdaptiveHybrid | AdaptiveLoad | agent-tool-call | burst-idle |
| Hybrid | AlwaysLoad | long-doc-qa | burst-idle |
| AdaptiveHybrid | AlwaysLoad | agent-tool-call | burst-idle |

"双自适应"组合（AdaptiveHybrid驱逐 + AdaptiveLoad加载）是比赛答辩亮点。

---

## 预期产出

### 核心对比表

| 驱逐\加载 | AlwaysLoad | HybridLoad | AdaptiveLoad |
|-----------|-----------|------------|-------------|
| LRU | TTFT/E2EL/CTX | ... | ... |
| Hybrid | ... | ... | ... |
| AdaptiveHybrid | ... | ... | ... |
| Greedy | ... | ... | ... |

### 按场景排名

每个场景下的最优驱逐+加载组合（按ΔTTFT排序）

### 比赛全部指标

- KV缓存命中率
- 平均访问延迟（avg_access_latency_ms）
- 有效上下文长度扩展倍数（context_extension_factor）
- 吞吐率提升幅度（total_tokens_per_sec vs LRU）
- CPU占用（cpu_pct_mean/max）
- 额外内存消耗（rss_delta_mb）

---

## 执行脚本

```bash
# 单组示例
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa --policy proj21-hybrid \
  --load-policy hybrid-load --arrival-mode burst --burst-ratio 0.5 \
  --gpu-memory-utilization 0.60 --doc-tokens 1500 --num-queries 3 \
  --lmcache-cpu-gb 0.5 --concurrency 1 --model Qwen/Qwen3-1.7B

# 批量执行（第一批core）：使用 run_full_benchmark.sh
./scripts/run_full_benchmark.sh \
  --strategies lru hybrid adaptive-hybrid greedy \
  --load-policies always-load hybrid-load adaptive-load \
  --scenarios long-doc-qa multi-round-chat agent-tool-call
```
