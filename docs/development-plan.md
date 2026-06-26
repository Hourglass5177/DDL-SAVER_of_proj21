# 开发计划

## 当前原则

主线已收敛到SAVER-on-LMCache：LMCache做存储管线（数据面），SAVER做策略引擎（控制面）。不再重复造LMCache已有的存储基础设施。

## P0：保持当前主线可复现 ✅

- `python -m pytest -q`：36 passed，稳定通过。
- `saver-v2` smoke：12/12 exact_match，pt_files_added=0。
- 不再新增handoff/agent文件到Git。

## P1：multi-layer批量回填 ✅ (已完成)

- ✅ 独立CUDA round-trip测试：3/3 passed，byte-exact匹配。
- ✅ `multi_layer_kv_transfer` 已默认启用（`enable_multi_layer_transfer=True`）。
- ✅ `BatchedCppCopyAdapter` 保留为fallback。

## P1：SAVER-on-LMCache插件系统 ✅ (已完成)

- ✅ `SAVERFTRLCachePolicy` — 注册到LMCache POLICY_MAPPING。
- ✅ `SAVERStorageBackend` — 实现StoragePluginInterface，拦截admission/eviction决策。
- ✅ `SAVERMetrics` — 单例可观测系统，接入save/load/eviction/ghost热路径。

## P2：策略引擎强化 ✅ (已完成)

- ✅ Ghost命中→FTRL在线学习闭环（修复on_access丢弃bug）。
- ✅ 强制定期驱逐（每50步5%）确保持续ghost反馈。
- ✅ FTRL参数调优（cold_start=100, eta=0.10, exploration=0.15）。

## P2：高压Benchmark框架 ✅ (已完成)

- ✅ `src/runtime/saver_pressure_bench.py`：tier_stress / prefix_bomb / long_context 三种场景。
- ✅ 多级压力：GPU填充→CPU填充→SSD demote→恢复。
- ✅ 完整指标采集：TTFT、吞吐、系统开销、ghost/FTLR统计。

## P3：重跑性能矩阵

以当前默认数据面为准：
- direct packed CPU保存 + `multi_layer_kv_transfer`默认加载。
- `BatchedCppCopyAdapter` fallback。

重跑顺序：
1. `saver-v2`单配置smoke。
2. `saver-v2`小矩阵（5×6×4 = 120配置采样）。
3. 外部基线：vLLM APC、LMCache CPU。
4. 消融：Ghost off、FTRL off、SSD off、Gate off。
5. 高压tier_stress完整运行。

## P3：SSD长压测

- 跑`src/runtime/saver_ssd_gate.py`。
- 用tier_stress workload触发CPU→SSD demote→SSD→CPU→GPU reload。
- 记录SSD读写延迟、迁移字节数、CPU RSS、GPU显存。

## P4：比赛材料

- 系统架构图：SAVER-on-LMCache控制面+数据面双引擎。
- 关键实验表：smoke、矩阵、消融、系统开销。
- 第三方边界说明：vLLM、LMCache、归档旧路线、本队新增代码。
- AI使用披露：使用`docs/ai-usage/README.md`。

## 不做

- 不修改vLLM源码。
- 不把旧LMCache策略插件收益写成SAVER收益。
- 不把vLLM APC的`cached_tokens`写成SAVER命中率。
- 不自建LMCache已有的存储基础设施（磁盘后端、分布式传输等）。
