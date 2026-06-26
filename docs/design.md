# 设计方案

## 目标

DDL-SAVER面向AI推理负载优化KVCache存储管理。系统在GPU显存、CPU内存和SSD外存之间保存、迁移和回填KV block，目标是在有限显存下提升长上下文和共享prefix场景的可复用能力。

当前主线是SAVER-on-LMCache：LMCache做存储管线（数据面），SAVER做决策引擎（控制面）。

## 当前架构

```text
vLLM 0.23.0
  Scheduler / Worker / PagedAttention
        |
        | KVConnectorBase_V1
        v
src/integration/vllm/
  SAVERConnector / SAVERConnectorV2
  block_planner.py
  scheduler_patch.py
        |
        v
┌───────────────────────────────────────┐
│  SAVER 策略引擎 (控制面 — 大脑)         │
│  catalog + Ghost + FTRL + 8-dim       │
│  + admission policy + movement        │
└───────────┬───────────────────────────┘
            │ 控制决策
    ┌───────┼───────┐
    ▼       ▼       ▼
  GPU    CPU      SSD
 (vLLM  (LMCache (LMCache
  Block  PinMem  LocalDisk
  Pool)  Alloc)  Backend)
    │       │       │
    └───────┼───────┘
            │
    ┌───────▼───────┐
    │ LMCache 数据面 │
    │ multi_layer_  │
    │ kv_transfer   │
    │ + observability│
    └───────────────┘
```

## 关键路径

### 保存

1. vLLM worker调用`save_kv_layer()`。
2. Connector只保存sealed full block，跳过open tail。
3. `CpuTensorPayloadStore`直接写入`KV_2LTD`packed CPU buffer。
4. SAVER admission policy决定是否存储（成本感知门控）。
5. Runtime catalog记录每个logical block的layer完整性和tier状态。

### 命中

1. Scheduler侧根据请求token生成稳定content key。
2. 只有prefix连续block全部layer完整时，`get_num_new_matched_tokens()`才返回正命中。
3. metadata只传可序列化信息，不传Tensor。

### 加载

1. Worker侧`start_load_kv()`读取metadata。
2. 默认路径：`multi_layer_kv_transfer`（LMCache C++/CUDA内核，byte-exact round-trip验证通过）批量回填GPU。
3. Fallback：`BatchedCppCopyAdapter`（自建C++ cudaMemcpyAsync）。
4. 加载指标由`SAVERMetrics`采集。

### 驱逐（Ghost+FTRL在线学习）

1. 每个block提取8维特征（shared、complete、chain、recency、frequency、cost、phase、size）。
2. GhostTracker记录被驱逐的block，检测"应保留但未保留"的反事实信号。
3. FTRLLearner根据ghost命中在线更新per-position-group权重。
4. 强制定期驱逐（每50步5%）确保ghost反馈信号持续流动。

## 当前代码边界

| 路径 | 状态 |
| --- | --- |
| `src/saver/` | 自有三级存储主线 |
| `src/saver/lmcache_plugin/` | SAVER-on-LMCache插件（新增） |
| `src/saver/telemetry/` | 可观测系统（新增） |
| `src/integration/vllm/` | vLLM集成主线 |
| `src/runtime/saver_bench.py` | 真实smoke/benchmark入口 |
| `src/runtime/saver_pressure_bench.py` | 高压benchmark（新增） |
| `tests/test_saver/` | 36用例，8个测试文件 |
| `archive/legacy/` | 旧模拟器、旧策略插件、旧测试 |

## 第三方边界

- vLLM：Apache-2.0，通过`KVConnectorBase_V1`集成，不修改vLLM源码。
- LMCache：Apache-2.0，`src/saver/dataplane/lmcache_derived/`为衍生适配边界；`src/saver/lmcache_plugin/`通过StoragePluginInterface/CachePolicy接口注入SAVER策略。
- 旧LMCache策略插件已归档，不作为当前主线收益来源。

## 已验证

```bash
python -m pytest -q
# 36 passed, 38 warnings

python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
# 12/12 success, exact_match=true, pt_files_added=0
```

## 风险

- SSD长压测和完整矩阵benchmark仍待完成。
- `multi_layer_kv_transfer`已通过CUDA round-trip测试并默认启用，但真实Qwen smoke需确认exact_match保持true。
- FTRL在短benchmark中可能仍不收敛——使用预训练权重作为fallback。
