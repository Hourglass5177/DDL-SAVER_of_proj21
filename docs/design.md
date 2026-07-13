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
  save → AsyncSaver / MLT D2H bulk save → CpuTensorPayloadStore (packed KV_2LTD)
  load  → multi_layer_kv_transfer / packed unpack / BatchedCppCopyAdapter fallback
        |
        v
src/saver/
  engine/coordinator    ── 驱逐协调器（读SAVERCatalog + 写SAVERMetrics）
  engine/eviction       ── SAVEREvictionEngine (Ghost+FTRL+8-dim评分)
  scoring/features      ── 8维特征提取 (shared/complete/chain/recency/frequency/cost/phase/size)
  scoring/ghost_tracker ── Ghost追踪（记录驱逐+检测重访问→FTRL反馈）
  scoring/ftrl_learner  ── 负熵正则FTRL（per-position-group乘法权重闭式更新）
  runtime/catalog       ── 统一块状态目录（GPU_READY/CPU_READY/SSD_READY）
  dataplane/            ── CpuTensorPayloadStore + GPU copy adapters
  telemetry/            ── SAVERMetrics单例（run-scoped原子dump）
```

## 关键路径

### 保存
1. vLLM worker 调用 `save_kv_layer()`，对已存储block直接跳过，避免warm请求重复保存。
2. 常规路径由`AsyncSaver`后台保存；原生Linux可启用MLTD2Hbulk save，在`wait_for_save()`中一次性搬运多层KV。
3. `CpuTensorPayloadStore`优先保存packed`KV_2LTD`buffer，fallback为per-layer entry。
4. store plan 同时携带物理 block ID 和逻辑 block index；GPU访问使用前者，token position、catalog和策略元数据使用后者。
5. `_record_async_persist_success`或bulk save完成后更新catalog和coordinator metadata。

### 命中
1. Scheduler 使用规范 BlockKey 查找：显式 key 优先，其次 token 内容哈希，只有缺少 token 时才使用 raw hash。
2. Scheduler 通过 `SAVERCatalog.count_complete_prefix` 查找可用block，并与当前进程可读的 CPU/SSD payload 交叉检查。
3. `SharedPayloadManifest`只辅助同 token 请求的 key 兼容，不作为 payload 命中证据。
4. 只有完整 loadable block 才返回正命中；策略明确拒绝时禁止 fallback 绕过。

### 加载
1. Worker 侧 `start_load_kv()`优先读取packed`KV_2LTD`payload。
2. 原生Linux可走LMCache-derived`multi_layer_kv_transfer`，默认同步等待kernel完成，避免未完成回填被当成正命中；WSL2默认关闭H2D MLT。`no_mlt`消融同时关闭H2D和D2H MLT。
3. MLT失败或未命中packed时，fallback到packed unpack，再fallback到per-layer`BatchedCppCopyAdapter`；worker 在 copy 前再次检查全部 layer、shape 和 block 边界。
4. 加载后记录 block access → coordinator.on_block_accessed → ghost检测。
5. Ghost命中 → FTRL权重更新。

### 驱逐 (Ghost+FTRL在线学习闭环)
1. SAVERCatalog 作为唯一block状态源（消除双账本）
2. Coordinator 混合触发：catalog压力（≥10 CPU blocks）+ 强制定期（每2步）
3. 8维评分只选择候选；真实 demote/force-evict 成功后才向 GhostTracker 和 metrics 提交驱逐。
4. Recovery phase 重访问 → ghost命中 → 新增 blame 事件按 prefix/body/decode 位置组消费一次。
5. FTRLLearner 使用负熵正则 FTRL 的 simplex 乘法权重闭式更新；旧累计 ghost 不会重复惩罚。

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
| 模型 | 默认`Qwen/Qwen3-4B` | `--model`记录逻辑ID，`--model-path`指定vLLM实际加载位置 |
| CPU pool | 由benchmark配置控制 | 小池制造CPU压力，正式结果需标注配置 |
| 强制驱逐间隔 | 由benchmark配置控制 | 用于维持Ghost+FTRL反馈 |
| 驱逐比例 | 由benchmark配置控制 | 控制每轮候选逐出比例 |
| packed payload | 默认开启 | save端直接写`KV_2LTD`，不依赖`wait_for_save`二次pack |
| MLT | Linux可启用，WSL2默认关闭 | 默认同步；`async_multi_layer_transfer=true`仅用于消融 |
| FTRL eta | 0.10 | 学习率 |
| 冷启动探索 | ε=0.15, 前100步 | epsilon-greedy |
| PROTECTION_STEPS | 由benchmark配置控制 | 新建块保护窗口 |

## 已验证

```bash
python -m pytest tests/test_saver -q
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --wsl --model Qwen/Qwen3-1.7B
# 2026-07-13 WSL：18/18、exact_match=true、7 blocks/112 external tokens
# WSL只作为功能门禁，正式性能仍以AutoDL当前commit工件为准

python src/runtime/saver_bench.py --workload tier_stress --connector-mode saver-v2
# 用于验证GPU→CPU→SSD链路和策略指标
```

## 第三方边界

- vLLM: Apache-2.0, KVConnectorBase_V1, 零源码修改
- LMCache: Apache-2.0, `lmcache_derived/`保留最小适配边界（PinMemoryAllocator + `multi_layer_kv_transfer`实验路径）
- `src/saver/lmcache_plugin/`是独立的实验性LMCache插件边界；当前`SAVERConnectorV2` benchmark主线路径不依赖该插件
- 完整版本、文件映射、本队增量和许可证副本见`third_party/README.md`
