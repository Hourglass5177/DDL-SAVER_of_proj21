# 016：KV Cache 压缩/量化模拟 — 策略实现与 Byte-Capacity 淘汰模型

- 日期：2026-06-21
- 阶段：阶段3 — 策略试验台 — 压缩/量化策略（李金轩部分）
- AI使用：`docs/ai-usage/2026-06-21-compression-strategies.md`

## 完成内容

### Direction A：5种量化方法（纯NumPy数学实现）

文件：`src/simulator/policy/compression.py`（~1267行）

| # | 方法 | 枚举值 | 分组策略 | 位宽支持 |
|---|------|--------|---------|---------|
| 1 | Per-tensor | `per_tensor` | 整个张量共享 scale/zero_point (baseline) | int8/4/2 |
| 2 | Per-channel | `per_channel` | K 按 channel (head_dim 轴) 分组 | int8/4/2 |
| 3 | Per-token | `per_token` | V 按 token 位置分组 | int8/4/2 |
| 4 | KIVI-asymmetric | `kivi_asymmetric` | K per-channel + V per-token | int8/4/2 |
| 5 | — | — | 多精度支持 | fp16/int8/int4/int2 |

核心API：
- `quantize(tensor, method, bits) → QuantizedTensor` — 统一量化入口
- `dequantize(q_tensor) → np.ndarray` — 统一反量化入口
- `compute_theoretical_compression_ratio(dtype, bits) → float` — 理论压缩比
- `compute_precision_loss(original, reconstructed) → PrecisionLoss` — 精度损失评估

### Direction B：4种热分级压缩策略

热跟踪器 `HeatTracker`：频率+新近度，指数衰减半衰期50步。热度分数 0~1。

| # | 策略 | CLI key | 核心思路 |
|---|------|---------|---------|
| 1 | **NoCompression** | `none` | 基线：不压缩 |
| 2 | **UniformCompression** | `uniform-{method}-{bits}` | 所有块统一量化（如 uniform-per_tensor-int8） |
| 3 | **LRUGradedCompression** | `lru-graded` | LRU 端激进压缩，MRU 端不压缩 |
| 4 | **HeatThresholdFixed** | `heat-threshold-fixed` | hot(>0.6)→不压, warm(>0.3)→mild, cold→激进 |
| 5 | **HeatThresholdDynamic** | `heat-threshold-dynamic` | 同上但阈值按 tier 利用率动态调整 |
| 6 | **TierBoundCompression** | `tier-bound` | GPU→不压缩, CPU→int8, NVMe→int4 |

### Byte-Capacity 淘汰模型（架构关键改进）

**问题**：原模拟器按 block 数量淘汰，压缩后块数不变 → 命中率不变 → 无法评估压缩效果。

**解决**：`MemoryTier` 支持双模容量：
- **Block-count 模式**（默认，向后兼容）：`capacity_blocks` 决定容量
- **Byte-capacity 模式**（`capacity_bytes` 设置时启用）：压缩块占更少字节，同一 tier 容纳更多块

关键改动：

| 文件 | 改动 |
|------|------|
| `src/simulator/memory/tier.py` | 增加 `_current_bytes` / `set_model()` / `use_byte_capacity` / 双模 `is_full` / `insert` |
| `src/simulator/memory/hierarchy.py` | `set_model()` 传播到所有 tier / `snapshot()` 含字节级信息 |
| `src/simulator/core/engine.py` | `_promote_block` 解压 / `_evict_from_gpu` + `_place_block` 压缩 / `_access_block` 热跟踪 |
| `src/simulator/core/block.py` | `KVBlock` 新增 5 个压缩状态字段 / `size_bytes()` 返回压缩后大小 |
| `src/simulator/metrics/collector.py` | `record_compression/decompression` / summary 含压缩统计 |
| `src/simulator/policy/base.py` | `CompressionPolicy` ABC：`should_compress()` / `compression_config()` / `compress_latency_us()` / `decompress_latency_us()` |
| `src/simulator/cli.py` | `--compression` 参数（18种策略）/ `--byte-capacity` + `--gpu/cpu/nvme-bytes` |

### Registry：18条策略条目

`COMPRESSION_POLICIES` 字典：
- `none` (1)
- `uniform-{per_tensor,per_channel,per_token,kivi_asymmetric}-{int8,int4,int2}` (4×3=12)
- `lru-graded` (1)
- `heat-threshold-fixed` (1)
- `heat-threshold-dynamic` (1)
- `tier-bound` (1)
- 全部含 `HeatTracker` 可配置性变体 (1)

### 跨策略联动

- `engine._evict_from_gpu()`：压缩块后插入 CPU tier，byte-capacity 下压缩块占更少字节 → CPU 能容纳更多块 → 提升后续命中率
- `engine._promote_block()`：从 CPU/NVMe 提升到 GPU 时解压块
- `engine._access_block()`：通知 `compression_policy.on_access()` 进行热跟踪
- `hierarchy.place()` 级联：压缩块的字节大小传递到迁移成本计算 `migration_cost_us()`
- `HeatTracker` 同时被 eviction 和 compression 策略共享，实现跨策略协调

## 实验重设计（2026-06-21 第二轮）

### 设计原则

针对初版实验的三个问题做了重构：
1. **Byte-capacity 默认启用** — 原实验未启用 byte-capacity，压缩无法改变命中率
2. **精简实验矩阵** — 从 18 策略削减到 7-8 个代表性策略，聚焦策略维度比较
3. **语义保留作为首要指标** — cosine similarity 直接测量注意力输出保留度，比 MSE 更有意义
4. **新增实机推理验证** — 合成数据无法模拟真实 KV cache 的 channel-wise bias / outlier tokens

### Phase 1: 精度基准（cosine similarity 为核心）

```
Config                    Dist      CosSim(K)   CosSim(V)    Safety
per_tensor_8bit           normal      1.0000      0.9999      SAFE
per_tensor_4bit           normal      0.9875      0.9848    MARGINAL
per_tensor_2bit           normal      0.7547      0.6967      UNSAFE
per_token_8bit            normal      1.0000      1.0000      SAFE
kivi_asymmetric_8bit      normal      0.9596      1.0000    MARGINAL
kivi_asymmetric_4bit      normal      0.9412      0.9910    MARGINAL
per_tensor_8bit           outlier     0.9997      0.9997      SAFE
per_tensor_4bit           outlier     0.9258      0.9300      UNSAFE
kivi_asymmetric_8bit      outlier     0.7875      0.9998      UNSAFE  ← K per-channel 对 outlier 敏感
```

**关键发现**：
- **per_tensor int8 是唯一跨分布 SAFE 的方法** — K/V cosine sim > 0.999
- **KIVI-asymmetric 在 outlier 下 K cosine sim 降至 0.79** — per-channel 量化对 channel-wise outlier 脆弱
- **int4 在 normal 下 MARGINAL (0.98-0.99)，outlier 下 UNSAFE (0.93)** — 分布敏感
- **int2 始终 UNSAFE** — cosine sim < 0.82，语义损失显著
- **合成数据 vs 真实数据的差距待确认** — 需实机验证（见 Phase 3）

### Phase 2: Byte-Capacity A/B 对比

使用压力场景（100请求，60%前缀共享，burst arrival，小 tier）：

```
Config                      GPU_HR   Miss    Lat(us)
Block-count + NoComp        0.001    0.000   191.1   ← GPU 瞬间填满
Block-count + Int8          0.451    0.100   187.6   ← ⚠ 异常高（待查）
Byte-capacity + NoComp      0.581    0.129   185.1
Byte-capacity + Int8        0.643    0.143   185.1   ← 压缩提升 ~10% GPU HR
Byte-capacity + Int4        0.679    0.151   185.2   ← 更激进 → 更高 HR
```

**关键发现**：
- Byte-capacity 下压缩越激进 → GPU 命中率越高（符合预期）
- Block-count 下 Int8 也出现了提升（疑与 migration 路径中的压缩/解压副作用有关，待深入排查）
- 延迟基本不变（压缩/解压开销被命中率提升抵消）

### Phase 3: 增强合成验证（实机推理替代）

因当前环境无 torch/transformers，使用增强合成验证：
- 3 种分布 (normal, outlier, laplace) × 3 种 token 数 (16, 64, 128)
- 测试 per_tensor int8/4 和 kivi_asymmetric int8/4

```
Config                    K_cos(mean)  K_cos(min)  V_cos(mean)  V_cos(min)  Safety
per_tensor_8bit             0.9998       0.9995       0.9998       0.9996    SAFE
per_tensor_4bit             0.9483       0.8902       0.9499       0.9010    UNSAFE
kivi_asymmetric_8bit        0.8507       0.7711       0.9999       0.9998    UNSAFE
kivi_asymmetric_4bit        0.8153       0.6827       0.9762       0.9536    UNSAFE
```

**与 Phase 1 一致**：per_tensor int8 是唯一安全的选择。

### 推荐策略

| 场景 | 推荐策略 | 压缩比 | 语义安全 | 说明 |
|------|---------|--------|---------|------|
| **生产部署** | `uniform-per_tensor-int8` | 2× | ✓ SAFE | 唯一跨分布安全的方法 |
| **高负载节省** | `uniform-per_tensor-int4` | 4× | △ 需实机验证 | normal 下 marginal，outlier 下 unsafe |
| **上界参考** | `uniform-per_tensor-int2` | 8× | ✗ UNSAFE | 仅用于校准 byte-capacity 上限 |
| **热分级（实验）** | `heat-dynamic` | 2-4× | △ 依赖热跟踪准确性 | hot block 不压缩保证精度 |

### 后续方向

- **实机推理验证优先** — `experiments/validate_inference_quality.py` 已就绪，安装 torch+transformers 后运行
  ```bash
  pip install torch transformers
  python experiments/validate_inference_quality.py
  ```
- Block-count 模式 Int8 异常高 GPU_HR 需排查（可能与 compression/decompression 副作用有关）
- 可扩展到 token-level sparsification（SnapKV/H2O）需新增稀疏化模块
- KIVI per-channel K 量化对 outlier 敏感的缓解方案（group-wise quantization, outlier channel separation）
