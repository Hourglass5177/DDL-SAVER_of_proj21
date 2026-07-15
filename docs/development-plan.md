# 开发计划与当前状态

日期：2026-07-12　　|　　当前验证与可变状态见`handoff/gzy/`

## 总体路线

项目采用“真实系统优先”的开发路线：先通过vLLMConnector跑通真实Qwen推理，再逐步加入三级存储、策略学习、压缩和benchmark矩阵。早期模拟器、旧策略插件和旧测试脚本已归档到`archive/legacy/`，当前主线集中在`src/integration/vllm/`、`src/saver/`、`src/runtime/saver_bench.py`和`tests/test_saver/`。

## 已完成工作

### P0：真实vLLM集成

- 基于`KVConnectorBase_V1`实现SAVERConnector和SAVERConnectorV2。
- 不修改vLLM源码，通过Connector接口完成save/load、metadata传递和scheduler侧命中判断。
- 建立BlockKey、payload store、catalog和request lifecycle的完整链路。

### P1：三级存储控制面

- `SAVERCatalog`作为KV对象状态机，记录GPU_READY、CPU_READY、SSD_READY、迁移中和已逐出状态。
- `SAVERCoordinator`根据catalog和payload store执行CPU压力驱逐、强制驱逐和CPU到SSD降级。
- `MovementScheduler`提供异步迁移队列，`TieredStorageManager`保留GPU/CPU/SSD底层读写能力。

### P2：数据面优化

- `CpuTensorPayloadStore`替代热路径`.pt`文件，支持packed payload、PinMemoryAllocator、LRU和pin。
- packed`KV_2LTD`布局支持多层KV一次传输。
- H2D load路径具备MLT、packed unpack和BatchedCppCopyAdapter三级fallback。
- D2H save路径支持MLTbulk save，避免前向过程中大量逐层`.cpu()`同步。

### P3：策略和压缩

- GhostTracker和FTRLLearner改为进程级共享，解决vLLMscheduler/worker实例隔离。
- 8维可解释评分覆盖shared、complete、chain、recency、frequency、cost、phase和size。
- 准入门控基于CPU/GPU压力和复用概率决定是否保存。
- 低GPU压力下退化为确定性LRU，保证正确性和可复现性。
- 压缩模块支持per_tensor、per_channel、per_token和KIVI风格量化，默认使用per_tensor8-bit对称量化。

### P4：Benchmark和复现

- `saver_bench.py`支持smoke、matrix、final-matrix和compression-matrix，模型ID、实际加载路径和served model name可分别配置。旧`expansion-sweep`已退役。
- 单配置和smoke支持通过`--output-dir`落盘`single_result.json`、指标报告和请求样本，避免只依赖终端输出。
- Workload覆盖prefix_reuse、tier_stress、multi_round、prefix_fork、recency_trap、hot_prefix_then_noise等场景。
- 四项核心指标由`experiments/run_competition_metrics.py`统一编排；吞吐使用Poisson到达和TTFT/E2E SLO约束的最大goodput，有效上下文使用固定请求长度的物理可复用工作集边界。
- 正式对比模式覆盖主`saver-offload`、LMCache CPU、vLLM APC和无APC native；APC同时是GPU-only工作集基线。
- `experiments/BENCHMARK_PITFALLS.md`记录AutoDL、vLLM、MLT、catalog、Ghost+FTRL和benchmark矩阵中的关键问题。

## 当前材料任务

- README已经按比赛报告结构重写，最终数据部分等待队友统一分析后补充。
- `docs/ai-usage/README.md`用于披露AI辅助开发过程。
- `docs/reproduction.md`和`experiments/EXPERIMENT_GUIDE.md`作为测试复现入口。
- `docs/progress/README.md`保留压缩后的阶段性进展索引，详细历史记录放在`archive/legacy/`。
- `docs/analysis/finals-readiness.md`维护决赛前的正确性、测量、通用性和交付优先级。

## 后续待补

1. 队友完成最终矩阵数据清洗、图表和结论。
2. 将最终冷TTFT、温TTFT、吞吐、命中率、上下文扩展倍数和系统开销填入README。
3. 根据最终数据同步PPT、视频脚本和答辩材料。
4. 决赛提交前在AutoDL原生Linux重新执行一次`tests/test_saver`和关键smoke，记录commit、命令和输出目录。
5. 以SAVER-first（`SAVER_LOAD_VERIFY=1`）验证模式重跑CPU/SSD回填、MLT H2D和压缩矩阵；该模式在外部payload缺失时仍回退APC。历史APC-first矩阵不可作为这些路径的直接证据。

## 不做事项

- 不修改vLLM源码。
- 不把LMCache策略路径收益写成SAVER收益。
- 不把vLLM内部`cached_tokens`直接当作SAVER命中率。
- 不引用未经清洗的旧矩阵结果作为最终结论。
