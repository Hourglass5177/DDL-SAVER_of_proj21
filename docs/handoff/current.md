# 当前开发交接

最后更新：2026-06-24（三级存储系统重构 + 8队调研 + SAVER数据流攻坚）

## 项目状态总览

gzy分支，416测试通过。**正在进行三级存储系统重构**——将SAVER从LMCache策略插件升级为自有的GPU/CPU/SSD三层异构存储系统。

**关键认知转变**：这是系统能力大赛，不是算法大赛。之前的SAVER是LMCache上的策略插件，不符合"构建系统"的要求。现在正在参照HotMigrate、Dogeheads/KVHC等6支其他队伍的重构方向，建设自有三级存储。

## 已完成

### 三级存储系统重构（2026-06-24新增）

**`src/saver/`** — SAVER核心（框架无关）：21个文件，~1320行
- `storage/`：GPU/CPU/SSD三层存储（base.py、cpu_tier.py、ssd_tier.py、gpu_tier.py、tiered_manager.py）
- `scoring/`：8维特征提取+幽灵追踪+FTRL在线学习
- `engine/`：协调器+驱逐引擎
- `config.py`：YAML驱动配置

**`src/integration/`** — 框架集成层
- `vllm/connector.py`：SAVERConnector（KVConnectorBase_V1），pass-through模式稳定运行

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

`save_kv_layer`→`start_load_kv`的GPU↔CPU数据流无法工作。根因：vLLM的跨进程metadata协议对自定义dataclass序列化不兼容（调度器和worker是独立进程）。HotMigrate通过vendored vLLM fork + 9个源码patch解决，ExampleConnector使用safetensors绕过。我们尚未找到零修改vLLM源码的解决方案。

## 待办（优先级排序）

### 🔴 最优先
1. **突破GPU↔CPU数据流**：研究vLLM metadata跨进程序列化机制，或采用safetensors/文件路径绕过
2. **全链路benchmark验证**：SAVERConnector + 真实KV save/load → 完整三级存储benchmark
3. **外部基线**：跑LMCache原生LRU + SAVER全链路对比（审计FATAL-1）

### 🟡 重要
4. 系统开销分析文档（CPU%/迁移延迟/内存）
5. 消融实验（SAVER组件逐项disable）
6. 最终比赛材料（PPT+视频+设计文档整合）

### 🟢 增强
7. 实验室4060Ti 16GB正式测试
8. 磁盘层驱逐策略注入

## 环境信息

| 环境 | GPU | 状态 |
|------|-----|------|
| WSL2笔记本 | RTX 4060 Laptop 8GB | 416测试通过，benchmark可用 |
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
| `src/integration/vllm/connector.py` | vLLM SAVERConnector | 133 |
| `src/runtime/proj21_connector.py` | LMCache Proj21Connector | ~760 |
| `src/runtime/proj21_policy.py` | LMCache策略层 | ~1900 |
| `src/policy/saver_eviction.py` | SAVER驱逐(LCache) | 195 |
