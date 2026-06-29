# 设计方案

## 目标

DDL-SAVER面向AI推理负载优化KVCache存储管理。系统在GPU显存、CPU内存和SSD外存之间保存、迁移和回填KV block，目标是在有限显存下提升长上下文和共享prefix场景的可复用能力。

## 当前架构

```
vLLM 0.23.0
  Scheduler / Worker / PagedAttention
        | KVConnectorBase_V1
        v
src/integration/vllm/
  SAVERConnectorV2 (默认) / SAVERConnector (v1基线)
  save → AsyncSaver → CpuTensorPayloadStore (direct packed KV_2LTD)
  load  → multi_layer_kv_transfer(原生Linux默认同步) / packed unpack / BatchedCppCopyAdapter fallback
        |
        v
src/saver/
  engine/coordinator    ── 驱逐协调器（读SAVERCatalog + 写SAVERMetrics）
  engine/eviction       ── SAVEREvictionEngine (Ghost+FTRL+8-dim评分)
  scoring/features      ── 8维特征提取 (shared/complete/chain/recency/frequency/cost/phase/size)
  scoring/ghost_tracker ── Ghost追踪（记录驱逐+检测重访问→FTRL反馈）
  scoring/ftrl_learner  ── FTRL在线学习（per-position-group权重更新）
  runtime/catalog       ── 统一块状态目录（GPU_READY/CPU_READY/SSD_READY）
  dataplane/            ── CpuTensorPayloadStore + GPU copy adapters
  telemetry/            ── SAVERMetrics单例（dump到文件跨进程共享）
```

## 关键路径

### 保存
1. vLLM worker 调用 `save_kv_layer()` → AsyncSaver 后台线程
2. `CpuTensorPayloadStore` 直接写入 `KV_2LTD` packed buffer (PinMemoryAllocator)
3. `_record_async_persist_success` → catalog.mark_layer_ready + coordinator.on_block_created
4. Coordinator 记录 block metadata (token_start, created_at_step)

### 命中
1. Scheduler 通过 `SAVERCatalog.count_complete_prefix` 查找可用block
2. 只有完整loadable block才返回正命中

### 加载
1. Worker 侧 `start_load_kv()` 优先读取 packed `KV_2LTD` payload。
2. 原生Linux默认走 LMCache-derived `multi_layer_kv_transfer`，默认同步等待kernel完成，避免未完成回填被当成正命中；WSL2默认关闭MLT。
3. MLT失败或未命中packed时，fallback到packed unpack，再fallback到per-layer `BatchedCppCopyAdapter`。
4. 加载后记录 block access → coordinator.on_block_accessed → ghost检测。
5. Ghost命中 → FTRL权重更新。

### 驱逐 (Ghost+FTRL在线学习闭环)
1. SAVERCatalog 作为唯一block状态源（消除双账本）
2. Coordinator 混合触发：catalog压力（≥10 CPU blocks）+ 强制定期（每2步）
3. 8维评分选择受害者 → GhostTracker记录驱逐
4. Recovery phase 重访问 → ghost命中 → FTRL权重更新
5. 后续驱逐更智能（FTRL学会保护重要block）

## 模块依赖

```
connector_v2.py ──► CpuTensorPayloadStore ──► PinMemoryAllocator
     │                      │
     ├──► BatchedCppCopyAdapter (GPU copy)
     │
     └──► coordinator ──► SAVERCatalog (唯一真相源)
               │
               ├──► SAVEREvictionEngine
               │       ├──► extract_features (8-dim)
               │       ├──► GhostTracker (驱逐记录+ghost检测)
               │       └──► FTRLLearner (权重更新)
               │
               └──► SAVERMetrics (dump到文件)
```

## 当前配置参数

| 参数 | 值 | 说明 |
|------|-----|------|
| CPU pool | 32MB | 精简式微型池→强制溢出 |
| 强制驱逐间隔 | 2 coordinator步 | 高频驱逐→充沛ghost反馈 |
| 驱逐比例 | 25%/次 | 每次驱逐1/4候选块 |
| packed payload | 默认开启 | save端直接写`KV_2LTD`，不依赖`wait_for_save`二次pack |
| MLT | Linux默认开启，WSL2默认关闭 | 默认同步；`async_multi_layer_transfer=true`仅用于消融 |
| FTRL eta | 0.10 | 学习率 |
| 冷启动探索 | ε=0.15, 前100步 | epsilon-greedy |
| PROTECTION_STEPS | 1 | 新建块保护窗口 |

## 已验证

```bash
python -m pytest -q     # 85 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2
# 12/12 success, exact_match=true, pt_files_added=0

python src/runtime/saver_bench.py --workload tier_stress --connector-mode saver-v2
# eviction=4, demote=4, ghost=8, ftrl=8, 精确匹配
```

## 第三方边界

- vLLM: Apache-2.0, KVConnectorBase_V1, 零源码修改
- LMCache: Apache-2.0, lmcache_derived/ 保留最小适配边界（PinMemoryAllocator + multi_layer_kv_transfer实验路径）
- 旧LMCache策略插件已归档
