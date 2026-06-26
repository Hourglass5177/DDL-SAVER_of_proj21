# 2026-06-21：KV Cache 压缩/量化模拟 — 策略实现、Byte-Capacity 淘汰与实验重设计

- 使用者：李金轩
- AI工具：Claude Code

## 人工工作

**第一轮（基础实现）**：根据阶段3计划确定压缩模拟的两条方向（Direction A 量化方法 + Direction B 热分级策略），设计4种量化方法（per-tensor/per-channel/per-token/KIVI-asymmetric）+ 3种位宽（int8/4/2），设计4种热分级压缩策略（NoCompression/UniformCompression/LRUGraded/HeatThresholdFixed/HeatThresholdDynamic/TierBound），设计Byte-Capacity淘汰模型（双模容量：block-count向后兼容 + byte-capacity按字节计），确定HeatTracker设计（频率+新近度指数衰减，半衰期50步），设计CompressionPolicy ABC接口（should_compress/compression_config/compress_latency_us/decompress_latency_us + 生命周期钩子on_access/on_evict/on_compress/on_decompress）。

**第二轮（实验重设计）**：审查初版实验发现三个问题：① 实验脚本未启用byte-capacity，压缩无法在模拟中体现命中率改善；② 18策略×6场景=108次运行过度冗余，量化方法相对排序在精度基准中已可预测；③ 精度基准仅用合成正态分布，未验证语义保留指标与真实模型行为的一致性。确定重设计方向：byte-capacity默认启用、实验矩阵精简至7-8个代表性策略、cosine similarity作为首要精度指标（直接测量注意力输出方向保留度）、新增实机推理验证脚本。要求聚焦"语义保留"而非仅压缩比——对于压缩来说，语义保留程度是核心，实机推理验证比合成基准更重要。

## AI辅助

**第一轮**：按队员确定的接口设计和策略规格，完成compression.py全模块（QuantMethod枚举/CompressionConfig/QuantizedTensor/PrecisionLoss数据结构、4种量化方法的quantize/dequantize实现、合成KV张量生成make_synthetic_kv、精度损失评估compute_precision_loss、统一入口compress_kv/decompress_kv、6种压缩策略实现含HeatTracker、18条策略注册表COMPRESSION_POLICIES、实验辅助函数），完成引擎压缩钩子（_promote_block解压/_evict_from_gpu压缩/_place_block压缩/_access_block热跟踪），完成双模容量tier改造（_current_bytes/set_model/use_byte_capacity/双模is_full/insert），完成block压缩状态字段、MetricsCollector压缩追踪、CLI --compression参数集成。遵循项目ABC模式、TYPE_CHECKING导入约定和测试风格。

**第二轮**：按队员的实验重设计方案，完成实验脚本三处关键修改（build_hierarchy按model config自动计算capacity_bytes、实验矩阵从18精简至7策略、Phase 1精度表以cosine_sim为主列+语义安全等级标注），新建实机推理验证脚本validate_inference_quality.py（支持torch/transformers实机验证 + 增强合成验证双模式，增强合成使用3分布×3token数评估），新建聚焦Byte-Capacity A/B对比demo脚本。更新progress 016文档补充完整实验结论和推荐策略表。

## 复核

全部修改由队员审查确认。236个已有测试全部通过（压缩50 + 驱逐76 + 加载46 + 预取37 + 其他27，零回归）。精度基准实验复现结论一致：per_tensor int8是唯一跨分布SAFE的方法（cosine sim > 0.999），KIVI-asymmetric的per-channel K量化在outlier分布下cosine sim降至0.79需实机校准，int4分布敏感。Byte-capacity A/B对比验证压缩越激进→GPU命中率越高的预期行为。实机推理验证脚本已就绪，待安装torch+transformers后运行。无第三方代码引入。
