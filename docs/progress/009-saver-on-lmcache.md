# 009 SAVER-on-LMCache 改造

> 2026-07-22状态更正：本报告记录的是早期实验。`src/saver/lmcache_plugin/`与`configs/saver_lmcache.yaml`从未接入当前`SAVEROffloadingSpec`主路径，且形成独立catalog/FTRL/fallback状态，现已在仓库收敛中删除。当前LMCache复用边界见`third_party/README.md`，不得把本报告写成活跃能力。

## 覆盖范围

2026-06-27：SAVER-on-LMCache全面改造（Phase 0-5）。

## 阶段成果

### Phase 0: 环境搭建
- 克隆LMCache v0.5.0-dev源码到`~/lmcache-dev/`。
- 完整审计LMCache API：StoragePluginInterface、BaseCachePolicy、StorageBackendInterface、AllocatorBackendInterface。
- 创建`src/saver/lmcache_plugin/`目录。

### Phase 1: 插件系统
- `SAVERFTRLCachePolicy`：实现LMCache BaseCachePolicy，Ghost+FTRL+8-dim评分替代LRU。注册到POLICY_MAPPING为"SAVER_FTRL"。
- `SAVERStorageBackend`：实现StoragePluginInterface，拦截admission/eviction/load决策，委托存储到LMCache LocalCPUBackend管线。
- `configs/saver_lmcache.yaml`：LMCache配置文件，cache_policy="saver_ftrl"。

### Phase 2: GPU传输升级
- 独立CUDA round-trip测试（`test_multi_layer_roundtrip.py`）：3/3 passed，byte-exact匹配。
- 确认`multi_layer_kv_transfer`内核正确，之前exact_match=false为pack时序问题。
- 默认启用`enable_multi_layer_transfer=True`，fallback为BatchedCppCopyAdapter。

### Phase 4: 策略引擎强化
- **Ghost fix**：修复`SAVEREvictionEngine.on_access()`中ghost命中被检测但丢弃的bug。现在ghost命中立即触发FTRL权重更新。
- **FTRL调优**：cold_start_steps 50→100，exploration_rate 0.05→0.15，eta 0.05→0.10。
- **强制定期驱逐**：`SAVERCoordinator`新增每50步强制驱逐5%的块，确保持续ghost反馈。

### Phase 3: 高压Benchmark
- `src/runtime/saver_pressure_bench.py`：三种压力场景。
  - `tier_stress`：预热→GPU填充→CPU填充→SSD demote→恢复。
  - `prefix_bomb`：90%共享prefix极限复用。
  - `long_context`：4096-32768 token长文档。

### Phase 5: 可观测系统
- `src/saver/telemetry/metrics_collector.py`：SAVERMetrics单例。
  - 计数器：save/load/eviction/demote/promote/ghost/ftrl/admission。
  - 仪表：CPU/GPU/SSD使用量、pinned块数。
  - 请求：TTFT冷/热、命中率。
  - `dump()`输出JSON可用于benchmark分析和消融对比。

## 当前状态
- 测试：36 passed，38 warnings（新增3个multi-layer round-trip测试）。
- 代码：11个新文件，~1473行新增。
- 分支：develop/main已同步。
