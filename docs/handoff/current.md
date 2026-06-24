# 当前开发交接

最后更新：2026-06-24（SAVER文件载荷正命中 + worker KV回填）

## 项目状态总览

gzy分支，428测试通过。**正在进行三级存储系统重构**——将SAVER从LMCache策略插件升级为自有的GPU/CPU/SSD三层异构存储系统。

最新增量：`src/saver/storage`已补齐HotMigrate式状态机、reserved容量账本和同步bytes payload迁移闭环；`SAVERConnector`已接入可序列化block planner和文件载荷仓库，能将sealed full block的KV layer tensor保存为进程共享文件，并在worker侧按metadata回填到注册的vLLM KV cache槽位。全量回归：`python -m pytest -q`，428 passed。

**关键认知转变**：这是系统能力大赛，不是算法大赛。之前的SAVER是LMCache上的策略插件，不符合"构建系统"的要求。现在正在参照HotMigrate、Dogeheads/KVHC等6支其他队伍的重构方向，建设自有三级存储。

给后续模型的详细接手手册：`docs/handoff/model-handoff.md`。如果后续模型只能读一个文件，先读它，再读本文。

## 已完成

### 三级存储系统重构（2026-06-24新增）

**`src/saver/`** — SAVER核心（框架无关）：21个文件，~1320行
- `storage/`：GPU/CPU/SSD三层存储（base.py、cpu_tier.py、ssd_tier.py、gpu_tier.py、tiered_manager.py）
- `scoring/`：8维特征提取+幽灵追踪+FTRL在线学习
- `engine/`：协调器+驱逐引擎
- `config.py`：YAML驱动配置

**`src/integration/`** — 框架集成层
- `vllm/connector.py`：SAVERConnector（KVConnectorBase_V1），已实现文件载荷正命中和worker侧KV回填
- `vllm/block_planner.py`：请求token/block id到稳定BlockKey映射；store cursor只保存sealed full block，跳过open tail

### SAVER bytes payload闭环（2026-06-24新增）

- `BlockLedger`新增`RESIDENT/IN_TRANSIT_UP/IN_TRANSIT_DOWN/EVICTED`状态、`sealed/writable_tail/generation/pending_transfer_id`
- StorageTier新增`reserved_bytes`，迁移采用“目标reserve → 分配/写payload → 释放源 → 更新账本”，失败自动rollback
- CPU/GPU测试层支持bytes payload读写；SSD段日志支持payload overwrite/readback
- `TieredStorageManager.register_block(..., preferred_tier=Tier.CPU)`支持Connector外部payload不申请vLLM GPU block
- `SAVERConnector.save_kv_layer()`可将sealed block的序列化KV layer payload落CPU层，并同步保存文件tensor payload；正命中由文件manifest完整性守门
- `src/runtime/saver_ssd_gate.py`新增SSD I/O闸门，输出`ssd_chunk_read_us/single_token_decode_us`比例和`performance_path/cold_layer_only/backing_store_only`决策
- 修复`SAVERLoadingPolicy`零成本路径被EG随机探索翻转的问题，成本不可用时确定性默认load

### SAVER文件载荷正命中（2026-06-24新增）

- `src/integration/vllm/payload_store.py`新增进程共享文件载荷仓库：按content block key和layer name保存tensor文件，并维护`layers.json`和block manifest
- `SAVERConnector.register_kv_caches()`发布完整layer集合，scheduler只有在某个block的所有layer文件都存在时才声明正命中
- `get_num_new_matched_tokens()`已从保守返回0升级为安全正命中：只返回连续完整prefix对应的external token数
- `build_connector_meta()`把load/store计划序列化为`SAVERConnectorMetadata`，避免跨进程传Tensor
- `start_load_kv()`在worker侧读取文件载荷并`copy_()`回填到注册的KV cache block槽位
- `save_kv_layer()`按layer独立维护sealed block游标，避免第一层保存后阻断后续层保存

### 8队竞品调研

调研了全部8支同题队伍（HotMigrate、Dogeheads/KVHC、KVCacheManager C++、3384、彳亍、proj21-kv-cache、LSD），学习其系统架构。关键发现：成功队伍都在构建自有三级存储系统，而非在LMCache上写策略插件。

### LMCache路径（保留，可工作）

- 驱逐18种(+SAVER)/加载8种(+SAVER)/预取5种(+SAVER)
- 180组benchmark数据（Batch1 72+Batch2 108）
- GPU保护（touch()）、CPU选择性保存（skip_save）、磁盘后端配置
- Benchmark新增5个细粒度指标（warm_ttft_ratio、reload_penalty_ms、eviction_quality等）

### SAVER 15个bug修复 + 评测指标修复

- P0：4个（on_access重复、Coordinator未连接、幽灵追踪门控）
- P1：5个（recency度量、RLT探索、预算自适应、Regret缓冲、驱逐速率窗口）
- 评测：cache_hit_rate重命名为prefix_sharing_ratio，新增eviction_quality

## 当前瓶颈（数据流）

账本级迁移、bytes payload闭环、文件载荷正命中和worker侧KV tensor回填已在单元测试中打通。当前边界是：还没有用真实Qwen/vLLM请求验证connector metadata在完整引擎路径中的形状、layer name和block id布局是否完全匹配，也还没有benchmark证明收益。下一步不能直接宣传性能，只能说“正命中安全门和回填机制已实现，待真实Qwen smoke确认”。

## 当前验证命令

```bash
python -m pytest tests/test_saver/test_connector_payload.py -q
# 3 passed，2 warnings

python -m pytest tests/test_saver -q
# 12 passed，2 warnings

python -m pytest -q
# 428 passed，75 warnings
```

如果接手后这些命令失败，先修回归，不要继续做benchmark或写性能结论。

## 待办（优先级排序）

### 🔴 最优先
1. **真实Qwen/vLLM smoke**：用SAVERConnector跑两轮相同prefix请求，确认`get_num_new_matched_tokens()`、metadata、`save_kv_layer()`和`start_load_kv()`在完整引擎路径中一致
2. **全链路benchmark验证**：SAVERConnector + 真实KV save/load → 完整三级存储benchmark
3. **外部基线**：跑LMCache原生LRU + SAVER全链路对比（审计FATAL-1）
4. **真实GPU/CPU迁移性能**：测GPU→CPU保存、CPU→GPU回填、SSD闸门在4060/4060Ti上的延迟和容量边界

### 🟡 重要
5. 系统开销分析文档（CPU%/迁移延迟/内存）
6. 消融实验（SAVER组件逐项disable）
7. 最终比赛材料（PPT+视频+设计文档整合）

### 🟢 增强
8. 实验室4060Ti 16GB正式测试
9. 磁盘层驱逐策略注入

## 环境信息

| 环境 | GPU | 状态 |
|------|-----|------|
| WSL2笔记本 | RTX 4060 Laptop 8GB | 428测试通过，benchmark可用 |
| 实验室Ubuntu | RTX 4060 Ti 16GB | 环境已部署，待跑全量矩阵 |

## 关键文件索引

| 文件 | 内容 | 行数 |
|------|------|------|
| `src/saver/storage/base.py` | 三级存储基类+BlockLedger | 126 |
| `src/saver/storage/cpu_tier.py` | CPU pinned内存池 | 84 |
| `src/saver/storage/ssd_tier.py` | SSD段日志+优雅降级 | 175 |
| `src/saver/storage/gpu_tier.py` | GPU层（包装vLLM BlockPool） | 100 |
| `src/saver/storage/tiered_manager.py` | 三层协调+迁移账本 | 183 |
| `src/saver/engine/coordinator.py` | 协调器+双水位线 | 151 |
| `src/saver/engine/eviction.py` | SAVER驱逐引擎 | 115 |
| `src/saver/scoring/features.py` | 8维特征提取 | 81 |
| `src/saver/scoring/ghost_tracker.py` | 幽灵队列 | 61 |
| `src/saver/scoring/ftrl_learner.py` | FTRL权重学习 | 60 |
| `src/integration/vllm/connector.py` | vLLM SAVERConnector | 411 |
| `src/integration/vllm/payload_store.py` | 文件KV tensor载荷仓库 | 150 |
| `src/runtime/proj21_connector.py` | LMCache Proj21Connector | ~760 |
| `src/runtime/proj21_policy.py` | LMCache策略层 | ~1900 |
| `src/policy/saver_eviction.py` | SAVER驱逐(LCache) | 195 |
