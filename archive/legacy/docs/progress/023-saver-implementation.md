# 023：SAVER算法完整实现 — 模拟器+真实系统双轨

日期：2026-06-23 ~ 2026-06-24

## 完成内容

### 模拟器端（5文件）
- `src/simulator/policy/saver_coordinator.py`：SAVERCoordinator统一协调器
- `src/simulator/policy/saver_eviction.py`：SAVEREviction逐层FTRL驱逐
- `src/simulator/policy/saver_loading.py`：SAVERLoading频率域加载
- `src/simulator/policy/saver_prefetch.py`：SAVERPrefetch链式前瞻预取
- `src/simulator/policy/saver_compression.py`：SAVERCompressionPolicy预留接口
- CLI `--saver` flag + engine coordinator生命周期集成

### 真实系统端（5文件）
- `src/policy/saver_coordinator.py`：SAVERCoordinator（适配LMCache）
- `src/policy/saver_eviction.py`：SAVEREvictionPolicy（BaseCachePolicy接口）
- `src/policy/saver_loading.py`：SAVERLoadingPolicy（Proj21LoadingPolicy接口）
- `src/policy/saver_prefetch.py`：SAVERPrefetchPolicy（Proj21PrefetchPolicy接口）
- 注册：`PROJ21_POLICIES["proj21-saver"]`, `LOAD_POLICIES["saver-load"]`, `PREFETCH_POLICIES["saver"]`
- `_ensure_saver_imports()`懒加载解决循环导入

### 6大创新点
1. 训练无关在线学习（vs IndexMem需离线训练）
2. 逐层异构策略（vs PolyKV静态分配）
3. 三策略联合优化（统一regret信号）
4. 频率域加载决策（CacheTune应用到loading）
5. Phase-adaptive动态边界（vs AdaptiveLoad固定clamp）
6. KVFlow链式前瞻+Loading带宽共享

### 关键修复
- Pseudo-layer推理（token_start→layer_idx on KVBlock.__post_init__）
- Counterfactual regret（ghost-based FTRL fixed）
- 循环导入（`_ensure_saver_imports`懒加载）
- Connector coordinator实例化+lifecycle
- WSL2 benchmark恢复（auto-detect is_wsl()）

### 测试
- 324 passed，零回归
- 真实系统验证：SAVER TTFT=120ms vs LRU=121ms（long-doc-qa, gpu=0.60）
