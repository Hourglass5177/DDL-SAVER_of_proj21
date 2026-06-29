# proj21 统一 KV 事件 Schema

## 总览

proj21 定义了一套统一的 KV Cache 事件 schema，兼容 vLLM 的 `KVCacheEvent` 类型（BlockStored / BlockRemoved / AllBlocksCleared），并扩展了 Connector 决策事件和请求生命周期事件。

**设计原则：**

- **type 字段作为区分器**：每条 JSONL 行通过 `type` 字段标识事件类型
- **vLLM字段完整保留**：真实 vLLM/LMCache 事件可无损导入
- **合成trace与真实trace共用同一 schema**：来源通过 `origin` 字段标记（`"vllm"` / `"lmcache"` / `"synthetic"`）
- **扩展字段不污染基础字段**：proj21自定义扩展放入 `extensions` 子对象

**Python 模块**：`src/events/__init__.py`，提供各事件类型的 dataclass 和 JSONL 读写工具。

## 事件类型一览

| 事件类型 | origin | 说明 |
|---------|--------|------|
| **vLLM兼容** |||
| `BlockStored` | vllm/lmcache/synthetic | KV块被存储到某个缓存层级 |
| `BlockRemoved` | vllm/synthetic | KV块从某个缓存层级被驱逐/移除 |
| `AllBlocksCleared` | vllm/synthetic | 所有KV缓存被清空 |
| **proj21请求生命周期** |||
| `RequestEnqueued` | synthetic | 推理请求提交（含chunk_hashes） |
| `RequestFinished` | synthetic | 推理请求完成 |
| **proj21 Connector决策** |||
| `ConnectorLookup` | vllm/synthetic | scheduler侧前缀查找 |
| `ConnectorLoad` | vllm/synthetic | worker侧KV加载 |
| `ConnectorStore` | vllm/synthetic | worker侧KV存储 |

## 事件定义

### 公共字段

所有事件均包含：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `type` | string | 是 | 事件类型区分器 |
| `timestamp` | float | 是 | 时间戳（模拟step或epoch秒） |
| `request_id` | string\|null | 否 | 关联请求ID（全局事件可为null） |
| `origin` | string | 是 | 来源：`"vllm"` / `"lmcache"` / `"synthetic"` |
| `extensions` | object | 否 | proj21扩展字段（不污染基础字段） |

### BlockStored

vLLM `BlockStored` 的全部11个字段 + 2个proj21扩展字段。

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `block_hashes` | [string] | vLLM | 块hash列表，hex格式（如`"0x5461115ba3a4f58e"`） |
| `parent_block_hash` | string\|null | vLLM | 链式前缀hash中的前驱 |
| `token_ids` | [int] | vLLM | 该块覆盖的token ID列表 |
| `block_size` | int | vLLM | 块大小（token数） |
| `medium` | string\|null | vLLM | 存储介质：`"gpu"`/`"cpu"`/`"nvme"` |
| `lora_name` | string\|null | vLLM | LoRA适配器名 |
| `extra_keys` | [tuple]\|null | vLLM | 扩展hash键（多模态等） |
| `group_idx` | int\|null | vLLM | KV cache组索引 |
| `kv_cache_spec_kind` | string\|null | vLLM | cache类型（如`"FullAttention"`） |
| `kv_cache_spec_sliding_window` | int\|null | vLLM | 滑动窗口大小 |
| `chunk_granularity` | int | proj21 | 实际chunk大小（vLLM page=16, LMCache=256） |
| `token_ids_sample_len` | int | proj21 | 仅存储前/后N个token ID用于展示（0=全部） |

**LMCache兼容性**：LMCache的 `CacheStoreEvent` 缺少 `extra_keys`、`group_idx` 和 `kv_cache_spec_*` 字段，导入时这些字段为 `null`。

**真实事件示例**（来自 kv_events_cpu_sample.json）：
```json
{
  "type": "BlockStored",
  "timestamp": 1718848630.939,
  "origin": "lmcache",
  "block_hashes": ["-0x5461115ba3a4f58e"],
  "parent_block_hash": null,
  "token_ids": [1986, 6094, 2266, 16555, 84648, ...],
  "block_size": 256,
  "medium": "cpu",
  "lora_name": null,
  "extra_keys": null,
  "group_idx": null,
  "kv_cache_spec_kind": null,
  "kv_cache_spec_sliding_window": null,
  "chunk_granularity": 256
}
```

### BlockRemoved

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `block_hashes` | [string] | vLLM | 被移除的块hash列表 |
| `medium` | string\|null | vLLM | 来源介质 |
| `group_idx` | int\|null | vLLM | KV cache组索引 |
| `reason` | string | proj21 | 移除原因：`"eviction"` / `"request_finished"` / `"preemption"` / `"cache_clear"` |
| `destination_medium` | string\|null | proj21 | 级联驱逐的目标介质（GPU→CPU→NVMe→lost） |

### AllBlocksCleared

无额外字段（仅公共字段）。表示所有缓存被一次性清空。

### RequestEnqueued

继承自原 LMCache trace 记录格式。用于模拟器输入和合成trace生成。

| 字段 | 类型 | 说明 |
|------|------|------|
| `model_name` | string | 模型名 |
| `chunk_size` | int | chunk大小（tokens） |
| `seq_len` | int | 总prompt长度 |
| `prompt_tokens` | int | prompt token数 |
| `output_len` | int | 期望输出token数 |
| `dtypes` | [string] | KV tensor数据类型 |
| `shapes` | [[int]] | KV tensor形状 |
| `chunk_hashes` | [string] | 链式前缀chunk hash列表 |
| `group_idx` | int\|null | cache组索引 |

**向后兼容**：`to_legacy_record()` 方法可转换为旧版LMCache格式（不含`type`字段）。

### RequestFinished

| 字段 | 类型 | 说明 |
|------|------|------|
| `finished_step` | int | 完成的模拟step |
| `block_ids` | [int] | 该请求分配的block ID列表 |

### ConnectorLookup

对应 scheduler 侧 `get_num_new_matched_tokens()` 调用。

| 字段 | 类型 | 说明 |
|------|------|------|
| `num_computed_tokens` | int | 本地已计算的token数 |
| `num_external_tokens` | int\|null | 外部命中的token数（null=需重试） |
| `matched_hashes` | [string] | 命中的chunk hash列表 |

### ConnectorLoad

对应 worker 侧 `start_load_kv()` + `wait_for_layer_load()` 调用。

| 字段 | 类型 | 说明 |
|------|------|------|
| `loaded_tokens` | int | 加载的token总数 |
| `loaded_hashes` | [string] | 加载的chunk hash列表 |
| `source_medium` | string\|null | 来源介质 |
| `load_latency_us` | float | 加载延迟（微秒） |
| `has_errors` | bool | 是否有加载失败的块 |

### ConnectorStore

对应 worker 侧 `save_kv_layer()` + `wait_for_save()` 调用。

| 字段 | 类型 | 说明 |
|------|------|------|
| `stored_tokens` | int | 存储的token总数 |
| `stored_hashes` | [string] | 存储的chunk hash列表 |
| `target_medium` | string\|null | 目标介质 |
| `store_latency_us` | float | 存储延迟（微秒） |

## 与 vLLM/LMCache 的对齐关系

```
vLLM Scheduler                    proj21 Event                  vLLM Worker
──────────────────────────────────────────────────────────────────────────
get_num_new_matched_tokens()  →  ConnectorLookup              —
update_state_after_alloc()     →  (隐含在RequestEnqueued中)     —
build_connector_meta()         →  (元数据，不单独产生事件)      bind_connector_metadata()
—                               ← ConnectorLoad                start_load_kv()
—                               ← ConnectorLoad                wait_for_layer_load()
—                               → ConnectorStore               save_kv_layer()
—                               → ConnectorStore               wait_for_save()
—                               → BlockStored                  (store完成)
—                               → BlockRemoved                 (驱逐完成)
take_events()                  ←  (汇总BlockStored/Removed)    get_kv_connector_kv_cache_events()
```

## 使用方式

### 读取和写入 JSONL

```python
from src.events import read_events, write_events

# 读取真实事件或合成trace
events = read_events("trace.jsonl")

for ev in events:
    if ev.type == "BlockStored":
        print(f"  stored {ev.block_size} tokens to {ev.medium}")
    elif ev.type == "ConnectorLookup":
        print(f"  lookup: {ev.num_external_tokens} external tokens found")

# 导出
write_events(events, "output.jsonl")
```

### 从 LMCache CacheStoreEvent 转换

```python
from src.events import from_lmcache_cache_store_event

# ev 是 LMCache 的 CacheStoreEvent 对象
our_event = from_lmcache_cache_store_event(ev, request_id="req-01")
# → BlockStored(origin="lmcache", ...)
```

### 向后兼容旧版 trace 格式

```python
from src.events import RequestEnqueued

req = RequestEnqueued(request_id="r0", seq_len=512, output_len=64, chunk_hashes=["0xa"])
old_format = req.to_legacy_record()
# → {"request_id": "r0", "chunk_size": 16, "chunk_hashes": ["0xa"], ...}
```

## 与后续 Step 的关系

| Step | 涉及的变更 | 依赖本Schema |
|------|-----------|------------|
| Step 3（trace兼容层） | `traces.py` 改用 `RequestEnqueued` 输出 | 使用 `RequestEnqueued` 替代旧dict |
| Step 5（模拟器升级） | engine 增加 `BlockRemoved` 发射点 | 使用 `BlockStored`/`BlockRemoved` 类型 |
| Step 6（动态Connector） | 真实Connector输出事件 | 从 `KVConnectorOutput` 转换为本Schema事件 |
