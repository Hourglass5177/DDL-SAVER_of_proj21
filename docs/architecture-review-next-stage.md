# 三级存储系统架构审查与当前状态

日期：2026-06-28　　|　　85 passed

## 当前架构

```
vLLM 0.23.0
  Scheduler / Worker / PagedAttention
        | KVConnectorBase_V1
        v
src/integration/vllm/
  SAVERConnectorV2（默认）/ SAVERConnector（v1基线）
  save → AsyncSaver → CpuTensorPayloadStore → PinMemoryAllocator
  load → BatchedCppCopyAdapter / multi_layer_kv_transfer（Linux自动）
  compression → KIVI 8-bit / 4-bit quantize
        |
        v
src/saver/
  engine/coordinator ── 读SAVERCatalog（唯一真相源）→ 驱逐+降级
  engine/eviction     ── Ghost+FTRL+8-dim评分在线学习
  scoring/            ── features + ghost_tracker + ftrl_learner
  runtime/catalog     ── 统一块状态：GPU_READY / CPU_READY / SSD_READY / EVICTED
  dataplane/          ── CpuTensorPayloadStore + GPU copy adapters(5种)
  compression/        ── quantize.py(654行) + quality.py(172行)
  telemetry/          ── SAVERMetrics → dump_to_file()跨进程共享
```

## 已解决的关键架构问题

### 1. 双账本消除 ✅

**旧问题**：coordinator读TieredStorageManager._ledger，但v2数据在CpuTensorPayloadStore + SAVERCatalog中。两套系统互不相通，驱逐从不触发。

**修复**：重写coordinator直接读SAVERCatalog.list_blocks_by_tier()和CpuTensorPayloadStore.stats()。catalog是唯一真相源。

### 2. Ghost+FTRL在线学习闭环 ✅

**旧问题**：on_block_created从未被调用 → _block_meta永远为空 → 找不到驱逐候选。ghost命中在on_access中被检测但结果被丢弃。

**修复**：
- _record_async_persist_success → coordinator.on_block_created 接入
- 强制驱逐混合触发：catalog压力(≥10 CPU block) + 定期间隔(每2步)
- ghost命中→立即FTRL权重更新
- 驱逐按block基key聚合（非per-layer）
- SAVERMetrics跨进程dump_to_file

### 3. 压缩接入 ✅

save_block_layer() → _compress_kv() → 存储tuple(qt_k, qt_v)
load_block_layers() → _decompress_kv() → 返回[2,BT,NH,HS] tensor
_payload_nbytes()识别压缩payload → storage_bytes替代原始大小
4种preset → CLI --compression flag

### 4. GPU Copy Adapter体系

| Adapter | 状态 |
|---------|------|
| BatchedCppCopyAdapter | ✅ 稳定默认, 52ms warm |
| multi_layer_kv_transfer | ✅ 代码就绪, Linux自动启用 |
| BatchedMemcpyAdapter | ✅ ctypes修复 |
| PinnedStreamCopyAdapter | ✅ 可选 |
| PerLayerCopyAdapter | ✅ 最稳定fallback |

### 5. Workload生成器升级

- 15段手写技术filler（HotMigrate式）→ 替换机械重复
- Qwen3 tokenizer精确计量 → 替换字符÷4估算
- 8种workload含3种3384式对抗模式
- multi_round 5轮学习 → ghost累积

### 6. Benchmark基础设施

- GPU清理进程树保护（防自kill）
- 矩阵prefix_reuse全4模式基线兼容
- 全部5个比赛维度指标采集
- CLI 26个参数完整覆盖

## 剩余风险

1. **SSD长压测未做**：SSD降级已触发(demote>0)，但未做长时间持续压测
2. **正式矩阵待跑**：WSL2开发验证通过，AutoDL RTX 4090 24GB原生Linux已就绪，全量矩阵待执行
3. **消融实验未跑**：队友策略层调优中，等完成后一次性跑全消融矩阵
4. **multi_layer_kv_transfer**：WSL2上WDDM驱动CUDA hang（不可修复），AutoDL原生Linux上自动启用，预期正常
5. **Ghost产量偏低**：ghost tracker pop机制限制，8/106请求。通过更多轮次和多workload可提升

## 下一步

1. AutoDL RTX 4090 原生Linux全量矩阵（优先级最高）
2. 消融实验（队友策略稳定后）
3. 比赛PPT + 演示视频
