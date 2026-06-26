# 021：Hybrid参数调优 + 加载策略真实系统移植

- 日期：2026-06-23
- 阶段：阶段3补充 — 驱逐/加载策略深化

## 完成内容

### Hybrid参数可配置化

通过全局配置单例（`_proj21_config`）解决LMCache POLICY_MAPPING无参构造的限制，使策略能从`kv_connector_extra_config`读取参数：

- `proj21.hybrid_weights`: JSON dict，自定义8维权重
- `proj21.hybrid_sample_size`: K采样大小（默认64）
- `proj21.hybrid_recency_window`: recency时间窗口秒数（默认300s）
- `proj21.hybrid_bytes_per_token`: 模型KV字节/ token（默认14336 for 0.6B）

### 默认权重重调

基于真实系统信号分析：
- chain: 0.15→0.03（parent_chunk_hash="" → 无法建立依赖图 → 噪声维度）
- cost: 0.10→0.03（与size冗余：cost=f(size, bandwidth)）
- phase: 0.05→0.15（token_start有真实信号 → 区分prefill/decode块）
- size: 0.10→0.15（token_count有真实信号）
- shared/complete: 保持（ref_count和request_phase是最可靠信号）

Benchmark验证：Hybrid TTFT从67.2ms降至63.8ms（-5%）

### 加载策略移植

从模拟器移植两种核心策略到真实系统：
1. **EvictionAwareLoadingPolicy**: 驱逐压力EMA自适应margin
2. **HybridLoadingPolicy**: 5维加权（hit_ratio/cost_ratio/sharing/phase/pressure）

真实系统现在有7种加载策略（原5+2新）

### Eviction Pressure反馈链路

- MetadataRegistry新增eviction追踪（record_eviction/get_eviction_pressure/decay_eviction_pressure）
- Hybrid驱逐钩子调用record_eviction
- Connector读取pressure传递给加载策略

## Benchmark结果

Long-doc QA (Qwen3-1.7B):
| 配置 | TTFT | vs LRU(87ms) |
|------|------|-------------|
| AdaptiveHybrid(旧权重)+AlwaysLoad | 57.3ms | -34% |
| Hybrid(调优)+AlwaysLoad | 63.8ms | -27% |
| Hybrid(旧权重)+AlwaysLoad | 67.2ms | -23% |
| AdaptiveHybrid(调优)+AlwaysLoad | 66.3ms | -24% |
| Hybrid+EvictionAwareLoading | 80.8ms | -7% |
| AdaptiveHybrid+HybridLoading | 73.6ms | -15% |

加载策略benchmark受成本模型未校准影响（当前使用0.6B常数估算1.7B模型）

## 修改文件

| 文件 | 行变化 | 内容 |
|------|--------|------|
| proj21_policy.py | +241/-16 | set_proj21_config, 权重可配置化, EvictionAwareLoadingPolicy, HybridLoadingPolicy, eviction pressure追踪 |
| proj21_connector.py | +21 | set_proj21_config调用, eviction pressure传递链路 |
| test_runtime_policy.py | +4/-2 | 加载策略注册测试更新 |
