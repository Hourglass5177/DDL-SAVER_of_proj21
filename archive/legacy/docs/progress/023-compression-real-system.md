# 023：压缩策略真实系统移植 — P0接口 + P2 LMCache Serde集成

- 日期：2026-06-23
- 阶段：阶段5 — 压缩策略从模拟器迁移到真实系统
- 前置：`docs/progress/016-compression-strategies.md`（模拟器实现）
- AI使用：`docs/ai-usage/2026-06-23-compression-real-system.md`

## 背景

016中在模拟器层面完成了4种量化方法 + 6种压缩策略 + byte-capacity淘汰模型，但真实系统（proj21_policy.py）完全没有压缩接口。本次按照 `docs/analysis/compression-readiness-assessment.md` 的 P0+P2 路径，将压缩决策层移植到真实系统，并通过 LMCache 的 serde 层接入实际量化执行。

## 完成内容

### P0：压缩决策层（`proj21_policy.py` +420行）

| # | 策略类 | Key | 决策逻辑 |
|---|--------|-----|---------|
| 1 | `Proj21NoCompression` | `none` | 基线：从不压缩 |
| 2 | `Proj21UniformCompression` | `uniform-int8/int4/kivi-*` | GPU不压，CPU/NVMe统一压 |
| 3 | `Proj21LRUGradedCompression` | `lru-graded` | 热追踪基线（不实际压缩） |
| 4 | `Proj21HeatThresholdFixed` | `heat-fixed/heat-fixed-kivi` | hot不压/cold统一int8 |
| 5 | `Proj21HeatThresholdDynamic` | `heat-dynamic/heat-dynamic-*` | hot不压/warm→int8/cold→int4 |
| 6 | `Proj21TierBoundCompression` | `tier-bound/tier-bound-*` | GPU不压/CPU→int8/NVMe→int4 |

- 共享组件：`_CompressionHeatTracker`（访问频率+新近度指数衰减，半衰期50s）
- 注册表：`COMPRESSION_POLICIES`（14条） + `get_compression_policy()` 工厂函数
- 接口：`Proj21CompressionPolicy` ABC（`should_compress`/`compression_config`/`on_access`/`on_evict`/`get_stats`）

### P2：LMCache Serde集成（`proj21_serde.py` 新文件 350行）

- **Serializer**：`Proj21Serializer` — `TensorMemoryObj` → 量化 → pickle → `BytesBufferMemoryObj`
- **Deserializer**：`Proj21Deserializer` — `BytesBufferMemoryObj` → unpickle → 反量化 → `TensorMemoryObj`
- 4种量化方法纯PyTorch GPU实现：`_quantize_per_tensor` / `_quantize_per_channel` / `_quantize_per_token` + KIVI-asymmetric组合
- 位宽支持 int8/int4/int2（当前int4/int2存储在uint8中，真bit-packing待后续优化）
- 注册到 LMCache `CreateSerde` 工厂：`remote_serde: "proj21"` 即可启用
- 配置双路径：全局 `_proj21_config`（主）+ MemoryObj metadata tags（per-block覆盖，预留）

### Connector集成（`proj21_connector.py` +60行）

| 集成点 | 功能 |
|--------|------|
| `__init__` | 读取 `proj21.compression_policy`，实例化策略，注册serde，设置全局skip_compress |
| `_estimate_costs` | 压缩感知成本模型：effective bytes_per_token = 原始 / 压缩比 |
| `get_num_new_matched_tokens` | 缓存命中 → `compression_policy.on_access()` 热追踪 |

### 实际GPU验证（RTX 4060, CUDA, Qwen3-1.7B规模）

| 指标 | 结果 |
|------|------|
| per_tensor int8 精度 | MSE=0.000078, cos_sim=**0.999964** ✅ |
| 极端outlier (2%通道×20) | cos_sim=**0.999086** — 所有方法仍安全 |
| 压缩比(fp16→int8) | **1.99x**（含scale/zp overhead） |
| 量化吞吐 | 694 MB/s |
| 反量化吞吐 | 5269 MB/s |
| LMCache CreateSerde 注册 | `"proj21"` → Proj21Serializer/Deserializer ✅ |
| 原始serde类型保护 | `"cachegen"` / `"naive"` 不受影响 ✅ |

**成本模型结论**：
- 本地 PCIe Gen3 x8 (6 GB/s)：压缩不值得（量化开销 > PCIe 传输节省）
- 1GbE 网络 (125 MB/s)：压缩值得（净赚 ~70ms for 29MB tensor）
- LOAD路径（反量化 5.6ms）对 TTFT 影响极小
- STORE路径（量化 42ms）可异步，不在关键路径

## 测试

342 passed（+22 压缩策略测试），零回归。

压缩测试覆盖：
- `_CompressionHeatTracker`：6个（初始状态/记录检索/idle时间/热分数/分级/容量限制）
- `Proj21NoCompression`：2个
- `Proj21UniformCompression`：3个
- `Proj21LRUGradedCompression`：1个
- `Proj21HeatThresholdFixed`：3个
- `Proj21HeatThresholdDynamic`：3个
- `Proj21TierBoundCompression`：4个
- `get_compression_policy`：3个
- 端到端：3个

## 架构总结

```
kv_connector_extra_config = {
    "proj21.compression_policy": "heat-dynamic",   ← 新增
}
    ↓
Proj21Connector.__init__
    ├── get_compression_policy("heat-dynamic")
    ├── register_proj21_serde()  ← 注入 LMCache CreateSerde
    ├── extra["proj21.skip_compress"] = "false"
    └── set_proj21_config(extra)  ← 全局配置 → serde可读

运行时:
    get_num_new_matched_tokens()
        ├── compression_policy.on_access(chunk_hash)  ← 热追踪
        └── _estimate_costs()  ← 压缩感知带宽估算

    LMCache RemoteBackend.put(key, tensor)
        └── Proj21Serializer.serialize(tensor)  ← 自动压缩

    LMCache RemoteBackend.get(key)
        └── Proj21Deserializer.deserialize(bytes)  ← 自动解压
```

## 限制与后续

1. **bit-packing**：int4/int2 当前存储在 uint8 中，未实现真 bit-packing（理论压缩比未达到）。per_tensor int8 是唯一推荐的生产方法，不受影响。
2. **per-block决策**：当前使用全局配置（uniform策略），HeatThreshold/TierBound的per-block动态决策需要 LMCache 内部 metadata 传播验证后才能启用。
3. **LocalCPUBackend**：serde 自动路径仅在 RemoteBackend 中生效。本地 CPU offload 场景的压缩需要修改 `LocalCPUBackend.put()` 或通过 connector 显式调用。
