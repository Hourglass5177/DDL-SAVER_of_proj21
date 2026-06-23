# 当前开发交接

最后更新：2026-06-24（GPU OffloadingConnector集成+评测系统修复+SAVER 15bug修复）

## 项目状态总览

gzy分支，领先origin/gzy 13 commits，416测试通过。

**SAVER算法完整实现**：模拟器5文件+真实系统5文件，已注册到LMCache POLICY_MAPPING。

**WSL2 benchmark恢复**：Lab原生Linux改动（`--wsl` flag default False）破坏WSL2兼容性，已修复（auto-detect `is_wsl()`）。

## 已完成

### SAVER算法（模拟器 + 真实系统双轨实现）

**模拟器**（`src/simulator/policy/`）：
- `saver_coordinator.py`：统一协调器，PolyKV逐层预算，3路regret聚合，相位检测
- `saver_eviction.py`：逐层FTRL权重+ghost regret+RLT随机化+cold-start
- `saver_loading.py`：频率域分析+动态EG边界+prefetch协调
- `saver_prefetch.py`：KVFlow链式前瞻+loading-bandwidth共享+PI控制
- `saver_compression.py`：热分级+逐层压缩预留接口
- CLI `--saver` flag一键启用三策略联动

**真实系统**（`src/policy/`）：
- 同上5个文件，接口适配`BaseCachePolicy`/`Proj21LoadingPolicy`/`Proj21PrefetchPolicy`
- 通过`PROJ21_POLICIES["proj21-saver"]`、`LOAD_POLICIES["saver-load"]`、`PREFETCH_POLICIES["saver"]`注册
- `_ensure_saver_imports()`懒加载解决循环导入

**6大创新点**：训练无关在线学习、逐层异构策略、三策略联合优化、频率域加载决策、Phase-adaptive动态边界、KVFlow链式前瞻+Loading带宽共享

### Benchmark数据

- **Batch1**：72组（4E×3L×3S×2A），gpu=0.60/doc=1500/cpu=0.5GB，全部OK
- **Batch2**：108组（4E×3L×3S×3A），gpu=0.55→0.60/doc=2500/cpu=0.3GB/turns=4，重跑7组→108/108OK
- **真实系统单组验证**：SAVER TTFT=120ms vs LRU 121ms（long-doc-qa, fixed）

### 关键修复历程

| 日期 | 修复 | commit |
|------|------|--------|
| 06-23 | Tag管道双路径注入+decode更新 | 7941600 |
| 06-23 | 成本模型8x修正+HF auto-detect | f0048b5 |
| 06-23 | Hybrid shared+chain维度位置启发式 | 9a9f5ee |
| 06-23 | AdaptiveLoad EG对称反馈 | 7106ed1 |
| 06-23 | Batch2完成（108组全指标） | df68ae9 |
| 06-23 | 5轨审计+12个bug修复 | 6ae22de |
| 06-23 | SAVER Phase 1-3实现 | 2b5bf44~93b87a3 |
| 06-24 | SAVER真实系统移植 | ce00233 |
| 06-24 | 审计：EG regret+coordinator+循环导入修复 | 5c29e34 |
| 06-24 | WSL2 benchmark恢复（wsl auto-detect） | 78bb74e |
| 06-24 | SAVER 15bug修复+评测系统+GPU OffloadingConnector集成 | add0b1d |
| 06-24 | SAVER GPU驱逐控制（request_finished+BlockPool） | (即将提交) |

### 审计报告

`docs/audit/comprehensive-review-2026-06-23.md`：5轨并行审计，7 FATAL（5已修复）+ 10 HIGH（6已修复）。比赛加权总分57/100，目标75+。

### 模拟器真实化

- `KVBlock.__post_init__`：token_start→pseudo-layer推理
- 新增属性：`content_type`, `attention_importance`, `predicted_reuse`

### GPU OffloadingConnector集成（2026-06-24新增）

**SAVER策略首次触及vLLM GPU→CPU驱逐路径**：

- `src/runtime/proj21_cache_policy.py`：实现`CachePolicy` ABC（6方法），8维评分+FTRL+幽灵追踪
- `src/runtime/proj21_offload_spec.py`：自定义`CPUOffloadingSpec`，通过`sitecustomize.py`跨进程注入
- `sitecustomize.py`：Python自动导入机制，确保vLLM引擎核子进程也加载自定义Spec
- Benchmark：`--connector-mode offload`切换到vLLM原生OffloadingConnector（舍弃LMCache）

**验证结果**：SAVER reload_penalty=13.0ms vs LRU 19.0ms（**-31.6%**），证明8维评分提升了CPU缓存驱逐质量

**架构**：`vLLM GPU → OffloadingConnector → Proj21OffloadingSpec → Proj21SAVERCachePolicy`

### 评测系统修复

- `cache_hit_rate`钝化指标 → 新增5个细粒度指标（`cold_ttft_ms`/`warm_ttft_ms`/`warm_ttft_ratio`/`reload_penalty_ms`/`per_request_hit_ratio`）
- `context_extension_factor`公式修正 → 新增`peak_extension_factor`

## 待办（优先级排序）

### 🔴 最优先
1. **跑外部基线**（LMCache原生LRU 9组）→ 批跑`BASELINES`已就绪，`python experiments/run_batch_core.py`
2. **实验室4060Ti 16GB正式测试** → 详见`CLAUDE-UBUNTU.md`（手动维护）
3. **SAVER真实系统全场景对比** → `proj21-saver + saver-load` vs LRU在3场景3到达下

### 🟡 重要
4. 系统开销分析文档（CPU%/迁移延迟/内存）
5. P95延迟统计
6. 消融实验（逐组件disable验证贡献）

### 🟢 增强
7. SGLang烟测（通用性评分）
8. 最终比赛材料（PPT+视频）
9. 压缩算法真实系统集成

## 环境信息

| 环境 | GPU | 状态 |
|------|-----|------|
| WSL2笔记本 | RTX 4060 Laptop 8GB | 416测试通过，benchmark可用但需GPU重启 |
| 实验室Ubuntu | RTX 4060 Ti 16GB | 环境已部署，待跑全量矩阵 |

## 关键文件索引

| 文件 | 内容 | 行数 |
|------|------|------|
| `src/policy/saver_coordinator.py` | SAVER真实系统协调器 | 130 |
| `src/policy/saver_eviction.py` | SAVER真实系统驱逐策略 | 195 |
| `src/policy/saver_loading.py` | SAVER真实系统加载策略 | 105 |
| `src/policy/saver_prefetch.py` | SAVER真实系统预取策略 | 100 |
| `src/runtime/proj21_policy.py` | 17驱逐+7加载+4预取+SAVER注册 | ~1900 |
| `src/runtime/proj21_connector.py` | Proj21Connector+SAVER协调器 | ~740 |
| `src/runtime/proj21_cache_policy.py` | **NEW** vLLM-native GPU CachePolicy实现 | 270 |
| `src/runtime/proj21_offload_spec.py` | **NEW** 自定义CPUOffloadingSpec | 50 |
| `sitecustomize.py` | **NEW** 跨进程Spec注册（Python自动导入） | 12 |
| `src/runtime/gpu_cleanup.py` | GPU自动清理工具 | 85 |
| `experiments/run_batch_core.py` | 批跑编排器（含BASELINES基线模式） | ~400 |
| `docs/audit/comprehensive-review-2026-06-23.md` | 全面审计报告 | 158 |
| `docs/test/batch2-full-results.md` | 108组完整数据表 | 118 |
| `docs/test/batch2-scenario-comparison.md` | 分场景对比 | 165 |
