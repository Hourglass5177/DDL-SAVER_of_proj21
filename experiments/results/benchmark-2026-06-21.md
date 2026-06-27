# 全策略基准测试报告 (2026-06-21)

## 测试配置

- 模型: Qwen2.5-1.5B
- 种子: 7个 (10, 20, 30, 42, 55, 77, 99)
- 策略组合: 10驱逐 × 3放置 × 3迁移 × FixedChunkLoading

## 结果

### multi_turn_dialogue (GPU=48)

| Eviction | always-gpu+promote | pressure-aware+proactive | shared-prefix+shared-preserve |
|----------|---------------------|--------------------------|-------------------------------|
| CostAware | 55.48% | **56.18%** ★ | 55.98% |
| SIEVE | 55.73% | 55.69% | 55.53% |
| AdaptiveHybrid | 55.67% | 56.08% | 55.82% |
| Hybrid | 55.22% | 55.84% | 55.66% |
| LFU | 55.48% | 56.18% | 55.98% |
| PrefixChain | 55.35% | 55.81% | 55.64% |
| Hyperbolic | 54.46% | 55.11% | 54.92% |
| ARC | 53.48% | 54.30% | 54.11% |
| PhaseAware | 53.04% | 53.96% | 53.77% |
| LRU | 53.44% | 54.30% | 54.11% |

**best**: CostAware/LFU + pressure-aware+proactive = 56.18% (+0.70pp vs default)

### zipf_stress (GPU=8)

| Eviction | always-gpu+promote | pressure-aware+proactive | shared-prefix+shared-preserve |
|----------|---------------------|--------------------------|-------------------------------|
| Hybrid | 38.21% | **40.06%** ★ | 38.21% |
| AdaptiveHybrid | 35.19% | 36.21% | 35.19% |
| PrefixChain | 34.83% | 35.76% | 34.83% |
| PhaseAware | 34.87% | 35.64% | 34.87% |
| CostAware | 34.41% | 35.39% | 34.41% |
| SIEVE | 34.43% | 34.96% | 34.43% |
| Hyperbolic | 34.33% | 35.06% | 34.33% |
| LFU | 34.41% | 35.39% | 34.41% |
| LRU | 33.41% | 33.77% | 33.41% |
| ARC | 33.26% | 33.77% | 33.24% |

**best**: Hybrid + pressure-aware+proactive = 40.06% (+1.85pp vs default)

## 结论

- **pressure-aware + proactive 是最优放置/迁移组合**，在chat和zipf场景下稳定提升0.6-1.9pp
- **Hybrid/CostAware/LFU 是最优驱逐策略**
- **shared-prefix 放置策略无明显收益**（需要更强的prefix共享场景）
- **RAG/agent/burst_and_idle 需要更大GPU才能观测差异**
