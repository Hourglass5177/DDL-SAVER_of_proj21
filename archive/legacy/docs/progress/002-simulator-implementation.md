# 002：三层KV Cache模拟器实现

- 日期：2026-06-15
- 阶段：模拟器与策略框架搭建

## 完成内容

- 将原有的单文件LRU模拟器重构为模块化架构，包含 `core`、`memory`、`model`、`policy`、`workload`、`metrics` 六个子包共17个Python模块。
- 实现模拟引擎核心循环：请求到达→prefill分配→逐步decode（全量历史块读取+新块写入）→预取→驱逐→请求完成。
- 建立策略体系：4个驱逐策略（LRU/LFU/FIFO/Greedy）、3个放置策略（AlwaysGPU/Adaptive）、3个迁移策略（NoMigration/PromoteOnAccess/LazyDemotion）、3个预取策略（NoPrefetch/Sequential/NextTokenPrefetch），策略间独立可自由组合。
- 建模三级存储：GPU HBM (1500 GB/s, 1 us) → CPU DRAM (16 GB/s, 20 us) → NVMe SSD (4 GB/s, 200 us)，支持级联驱逐和带宽约束的迁移成本计算。
- 内置7个常见LLM模型预设（Llama-2-7B/13B/70B, Qwen2.5-0.5B/1.5B/7B, ChatGLM3-6B），按 `num_layers × num_kv_heads × head_dim × 2(K+V) × dtype_bytes` 计算 block 字节大小。
- 实现合成负载生成器，支持 Poisson/Burst/Uniform 请求到达模式和 Zipf/Normal/Uniform/Fixed 序列长度分布。
- 实现结构化指标采集（GPU/CPU/NVMe/uncached 命中率、平均访问延迟、迁移次数和数据量、预取准确率、per-step 时间线）。
- 支持多格式结果输出：控制台表格、JSON 摘要、CSV 时间线。
- 保留原 `cache_simulator.py` 向后兼容。

## 关键设计选择

- **Step 粒度**：每步 = 一轮 decode（各个活跃请求访问其全部历史 KV blocks），这是 KV Cache 的核心压力模式。
- **级联驱逐**：GPU满时驱逐block到CPU，CPU满时驱逐到NVMe，NVMe满时丢弃（记录final_eviction），与vLLM swap行为对齐。
- **Promote-on-access**：默认迁移策略为按需提升——访问低层block时自动将其拉回GPU，这导致GPU不足时产生大量抖动迁移。
- **跨层 block**：当前一个逻辑block覆盖全部层（与vLLM行为一致），后续可扩展为per-layer管理以支持更细粒度策略。

## 初步实验结果

用 Qwen2.5-1.5B 模型（28L, 12KVH, 128D, ~2.6 MB/block），32个请求（prompt 128-2048, output 64-1024 tokens，Zipf分布），128 GPU blocks：

| 指标 | LRU + Prefetch | LFU | FIFO |
|------|:-:|:-:|:-:|
| GPU hit rate | 17.77% | 17.76% | 17.77% |
| CPU hit rate | 82.23% | 82.24% | 82.23% |
| Avg latency | 16.62 us | 16.62 us | 16.62 us |
| Total migrations | 17,168 | 17,172 | 17,168 |

在极受限GPU场景（48 blocks）下，各策略差异更小（均约3.3% GPU命中率），因为 `promote-on-access` 造成的抖动主导了行为。这验证了：需要更智能的迁移策略（如只提升高价值block）才能在受限条件下体现驱逐策略的差异。

## 已知限制

- 合成负载尚未用真实线上推理trace校准。
- 未建模 multi-head attention 中各head的访问差异和GQA/MQA下的KV共享。
- `context_extension_factor` 指标计算逻辑过于简化。
- 未接入真实推理框架，策略结论需在真实环境中验证。

## 后续方向

- 从vLLM或SGLang导出真实访问trace，使用 `TraceReader` 回放对比合成负载的差异。
- 实现更多KV感知策略（LayerAwareEviction、AttentionScoreRetention等）。
- 优化迁移策略以减轻promote-on-access抖动（如惰性提升、批量迁移、写回优化）。
- 接入vLLM的真实运行时，使用 `TraceWriter` 记录实际访问模式。
- 将模拟结果与实验室设备真实测试对比，校准模拟器参数。
