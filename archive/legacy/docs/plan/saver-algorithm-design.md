# SAVER算法设计文档

> SAVER = SuperAdaptiveVersatileEviction,Reloading and Reduction  
> 融合IndexMem/RLT/PolyKV/CacheTune/KVFlow/RDKV思想，保持训练无关+在线学习独特定位

## 架构

SAVERCoordinator（统一协调器）下管辖四个子策略：
- **SAVEREviction**：逐层差异化FTRL权重 + Per-head重要性 + RLT随机化 + Cold-start
- **SAVERLoading**：频率域分析 + 动态EG边界 + 逐层margin + Predictive prefetch协调
- **SAVERPrefetch**：KVFlow链式前瞻 + 逐层优先级 + Loading-bandwidth共享
- **SAVERCompressionPolicy**：热分级 + 逐层分级（预留接口）

## 6大创新点

1. 训练无关在线学习（vs IndexMem需离线训练数小时）
2. 逐层异构策略（vs PolyKV静态分配，SAVER每层独立权重+动态预算调整）
3. 三策略联合优化（现有工作均独立，SAVER共享regret信号跨驱逐/加载/预取）
4. 频率域加载决策（CacheTune仅用于驱逐，SAVER应用到加载决策）
5. Phase-adaptive动态边界（vs AdaptiveLoad固定0.5/5.0 clamp）
6. KVFlow链式前瞻+Loading带宽共享（vs KVFlow无加载感知）

## 文件清单

| 文件 | 状态 |
|------|------|
| `src/simulator/policy/saver_coordinator.py` | ✅ 已实现 |
| `src/simulator/policy/saver_eviction.py` | ⏳ 待实现 |
| `src/simulator/policy/saver_loading.py` | ⏳ 待实现 |
| `src/simulator/policy/saver_prefetch.py` | ⏳ 待实现 |
| `src/simulator/policy/saver_compression.py` | ⏳ 预留接口 |
| `src/simulator/core/engine.py` | ⏳ 待修改（pre_step/post_step集成） |
| `src/simulator/policy/__init__.py` | ⏳ 待修改（导出） |
| `src/simulator/cli.py` | ⏳ 待修改（--saver flag） |

## 预期性能提升（Phase 3完成后）

| 指标 | 当前最优 | SAVER预期 | 提升 |
|------|---------|----------|------|
| GPU命中率 | 65-70% | 80-88% | +15-20% |
| TTFT | 45ms | 30ms | -33% |
| E2EL | 850ms | 600ms | -29% |
| Tokens/s | 1850 | 2400 | +30% |
| 预取精度 | 35-40% | 50-55% | +15pp |
