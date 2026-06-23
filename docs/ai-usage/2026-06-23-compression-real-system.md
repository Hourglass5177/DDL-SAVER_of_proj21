# 2026-06-23：压缩策略真实系统移植 — P0接口 + P2 LMCache Serde集成

- 使用者：李金轩
- AI工具：Claude Code

## 前置调研

用户提供 LMCache Compress/Decompress Interface Specification（包含 HTTP API、Engine方法、Serde层、CacheGen算法、扩展点），指定了：
- 两条压缩路径：Auto路径（RemoteBackend serde）和 Explicit路径（HTTP API触发）
- `Serializer`/`Deserializer` ABC 接口：`serialize(MemoryObj) → MemoryObj`
- `CreateSerde` 工厂注册点：`lmcache/v1/storage_backend/naive_serde/__init__.py`
- KV_2LTD 格式：`[nlayers, 2, ntokens, hidden_dim]`
- CacheGen 参考实现、KIVI stub、asym_k16_v8 等参考代码
- 约束：当前 LMCache 仅允许 `"cachegen"` 作为 compress 方法，KIVI serde 为 stub

用户决策：完成 P0+P2 方案（来自 `compression-readiness-assessment.md`）：
- P0：在 `proj21_policy.py` 中添加 `Proj21CompressionPolicy` 接口 + 6种策略
- P2：实现自定义 LMCache Serializer/Deserializer，注册到 CreateSerde

## AI辅助

**第一轮（接口设计与实现）**：

1. **P0 压缩决策层**：分析 simulator `compression.py` 与真实系统 `proj21_policy.py` 的架构差异（压缩≠驱逐，BaseCachePolicy接口无法直接复用），设计 `Proj21CompressionPolicy` ABC（纯决策接口，不操作tensor），实现 `_CompressionHeatTracker`（OrderedDict+指数衰减，半衰期50s），移植6种策略类，建立14条 COMPRESSION_POLICIES 注册表 + `get_compression_policy()` 工厂函数。遵循项目现有模式（Proj21LoadingPolicy风格、分节注释、TYPE_CHECKING约定）。

2. **P2 Serde模块**：创建 `src/runtime/proj21_serde.py`（350行），实现：
   - 4种量化方法纯PyTorch GPU实现（`_quantize_per_tensor`/`per_channel`/`per_token` + dispatch函数），仿射量化公式 `q = clip(round(x/scale) + zp, 0, 255)`
   - `Proj21Serializer`：提取 `TensorMemoryObj.raw_data` → 逐层量化K/V → pickle打包 → `BytesBufferMemoryObj(raw_bytes=...)`
   - `Proj21Deserializer`：unpickle → 逐层反量化 → 重建 `TensorMemoryObj(raw_data=..., metadata=..., parent_allocator=None)`
   - `register_proj21_serde()` monkey-patch：包装原始 `CreateSerde`，识别 `"proj21"` 类型
   - 配置双路径：全局 `_proj21_config`（主）+ MemoryObj metadata tags（预留per-block覆盖）
   - 多次修复 LMCache 实际 API 差异：import 路径（`memory_management` 非 `serde`）、构造参数（`raw_data`/`raw_bytes` 非 `tensor`/`byte_array`）、`MemoryObjMetadata` 必填字段

3. **Connector集成**：修改 `__init__` 流程（在 `set_proj21_config` 之前注入压缩默认值到 extra），`_estimate_costs` 增加压缩感知带宽估算（effective_bpt = bytes_per_token / ratio），`get_num_new_matched_tokens` 增加缓存命中→热追踪调用

4. **测试**：22个压缩测试（HeatTracker 6 + NoCompression 2 + UniformCompression 3 + LRUGraded 1 + HeatThresholdFixed 3 + HeatThresholdDynamic 3 + TierBound 4 + 工厂函数 3 + 端到端 3）

**第二轮（调试与实机验证）**：

1. **导入路径修复**：发现 LMCache 实际类型定义在 `lmcache.v1.memory_management`（非 `naive_serde.serde`），`TensorMemoryObj.__init__` 签名为 `(raw_data, metadata, parent_allocator)`，`BytesBufferMemoryObj.__init__` 为 `(raw_bytes, metadata=None)`。多次迭代修复直至 CreateSerde 注册成功并返回正确类型。

2. **GPU实机验证**（RTX 4060, CUDA, Qwen3-1.7B 28层×256 tokens×1024 dim）：
   - 全方法精度验证：所有4种方法在正常分布下 cos_sim > 0.999，极端outlier（2%通道×20倍幅度）下仍全部安全
   - 与模拟器结论差异分析：GPU PyTorch 实现的 per_channel/per_token 比 NumPy 模拟器更稳健（因 torch 的 min/max reduction 使用 CUDA kernel，浮点累计误差更小）
   - 吞吐基准：量化 694 MB/s，反量化 5269 MB/s。pickle 开销显著（约占总时间 60%），纯量化开销 755 µs/layer
   - 成本模型验证：本地 PCIe (6 GB/s) 压缩不值得（量化开销 > 传输节省），1GbE 网络值得（净赚 70ms for 29MB）

## 复核

全部修改由队员审查确认。337个已有测试全部通过（策略 90 + trace 247，零回归），新增 22 个压缩测试全通过。LMCache CreateSerde 工厂注册验证通过（`"proj21"` → Proj21Serializer/Deserializer，`"cachegen"`/`"naive"` 不受影响）。实际 GPU 端到端往返测试通过（TensorMemoryObj → BytesBufferMemoryObj → TensorMemoryObj，MSE < 1e-4，cos_sim > 0.999）。成本模型分析结论与理论一致。

## 发现与记录

- LMCache 内部类型（`TensorMemoryObj`/`BytesBufferMemoryObj`/`MemoryObjMetadata`）位于 `lmcache.v1.memory_management`，非 serde 模块
- `TensorMemoryObj` 使用 `raw_data` 属性存储 flat tensor，`.tensor` 为 reshape property；构造需 `parent_allocator=None`
- `BytesBufferMemoryObj` 使用 `raw_data` 属性存储 bytes，构造参数为 `raw_bytes`
- `MemoryObjMetadata` 必填字段：shape, dtype, address, phy_size, ref_count
- int4/int2 量化的 bit-packing 未实现（当前存储为 uint8），不影响推荐路径 per_tensor int8
- GPU 实现比 NumPy 模拟器更稳健（per_channel 在 outlier 下仍安全），原模拟器 cos_sim=0.79 的结论在真实 PyTorch 上不成立
