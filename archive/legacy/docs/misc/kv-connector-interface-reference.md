# KVConnectorBase_V1 接口参考

vLLM v1 的 KV Connector 是连接 scheduler（调度器）和 worker（执行器）的桥梁，负责外部KV Cache的查找、加载、存储和事件发布。本文档梳理其完整接口和生命周期，为阶段2后续工作（事件schema、trace兼容、模拟器升级、动态Connector）提供统一参考。

**源码位置**：`vllm/distributed/kv_transfer/kv_connector/v1/base.py`（接口），`vllm/distributed/kv_events.py`（事件），`vllm/v1/core/sched/scheduler.py`（scheduler侧调用），`vllm/v1/worker/gpu/kv_connector.py`（worker侧集成）。

## 1. 总览

KVConnectorBase_V1 在 vLLM 架构中的位置：

```
Scheduler  ──build_connector_meta()──→  KVConnectorMetadata  ──RPC──→  Worker
                                          ↑ bind_connector_metadata()
Worker     ──KVConnectorOutput───────→  ModelRunnerOutput  ──→  Scheduler
              (finished, stats, events, worker_meta)           ↑ update_connector_output()
```

角色枚举 `KVConnectorRole`：`SCHEDULER = 0`，`WORKER = 1`。同一 Connector 类在 scheduler 进程和 worker 进程中分别实例化，通过 `role` 区分行为。

关键元数据类型（均为ABC，由Connector实现者定义子类）：
- **KVConnectorMetadata**：scheduler→worker 的每步元数据
- **KVConnectorWorkerMetadata**：worker→scheduler 的反馈元数据（含 `aggregate()` 方法）
- **KVConnectorHandshakeMetadata**：P/D分离部署的握手元数据

## 2. Scheduler侧接口

Scheduler侧运行在调度器进程中，每次 `schedule()` 调用按以下顺序调用Connector方法。

### 2.1 方法清单

| 方法 | Abstract | 调用时机 | 说明 |
|------|----------|---------|------|
| `on_new_request(request)` | 否 | 新请求加入调度器 | 簿记，默认空操作 |
| `get_num_new_matched_tokens(request, num_computed_tokens)` | **是** | schedule() 对每个等待请求 | 前缀查找，返回 `(外部命中token数\|None, 是否异步加载)`。返回`None`表示需稍后重试 |
| `update_state_after_alloc(request, blocks, num_external_tokens)` | **是** | vLLM为外部token分配GPU块后 | 异步模式下可能被调用两次（分配缓冲+加载完成） |
| `build_connector_meta(scheduler_output)` | **是** | 每调度步结束时 | 构建scheduler→worker元数据，**重置内部状态** |
| `update_connector_output(connector_output)` | 否 | 收到worker输出时 | 处理worker的feedback |
| `request_finished(request, block_ids)` | 否 | 请求完成、释放块之前 | 返回`(是否异步清理, kv_transfer_params)`。若返回`True`，块不会立即释放 |
| `take_events()` | 否 | 每步收集事件 | 返回`Iterable[KVCacheEvent]`，scheduler合并后通过EventPublisher发布 |
| `bind_gpu_block_pool(gpu_block_pool)` | 否 | 初始化 | 绑定GPU块池，用于遍历prefix cache块 |

### 2.2 LMCache实现参考

LMCache 在 scheduler 侧：

1. **`get_num_new_matched_tokens`**：通过 `LookupClient`（ZMQ/Redis RPC到worker rank 0的 `LookupServer`）做前缀查找。流程：(a) token IDs → `TokenDatabase.process_tokens()` → chunk hashes；(b) hashes 发送到 worker 的 `LMCacheEngine.lookup()` → `batched_contains()` 跨后端查找；(c) 返回连续命中token数。LMCache始终返回 `(tokens, False)`（同步模式，无异步scheduler加载）。

2. **`update_state_after_alloc`**：记录 `LoadSpec.can_load = True`，清除lookup状态。

3. **`build_connector_meta`**：从 `SchedulerOutput` 提取新请求和缓存请求，构建 `LMCacheConnectorMetadata`（含 `ReqMeta` 列表，每请求携带 `LoadSpec`/`SaveSpec`/block IDs/token范围）。

4. **`request_finished`**：默认返回 `(False, None)`；对disagg producer返回 `(False, return_params)`。

### 2.3 对本队的启示

- `get_num_new_matched_tokens` 是前缀查找的**唯一入口**，自研策略的命中判定必须在此处体现。
- `build_connector_meta` 是 scheduler→worker 的**唯一数据通道**，元数据需可序列化。
- 异步加载模式（返回 `is_async=True`）是高级功能，LMCache未使用；本队第一版也应使用同步模式。

## 3. Worker侧接口

Worker侧运行在每个GPU worker进程中。核心是6个abstract方法组成的per-forward-pass循环。

### 3.1 初始化阶段

| 方法 | Abstract | 说明 |
|------|----------|------|
| `register_kv_caches(kv_caches: dict[str, Tensor])` | 否 | 注册逐层KV cache tensor |
| `register_cross_layers_kv_cache(kv_cache: Tensor, attn_backend)` | 否 | 注册跨层KV cache tensor（二选一，取决于`prefer_cross_layer_blocks`） |
| `set_host_xfer_buffer_ops(copy_operation)` | 否 | 设置host-device拷贝操作 |

### 3.2 每Forward Pass核心循环

```
┌─ Forward Context 进入 ──────────────────────────────────┐
│ 1. bind_connector_metadata(meta)        ← 绑定scheduler传来的元数据
│ 2. handle_preemptions(meta)             [可选] 处理抢占/驱逐
│ 3. start_load_kv(forward_context)       [abstract] 启动异步KV加载
│                                                          │
│ ┌─ Attention Layer i ─────────────────────────────────┐ │
│ │ 4. wait_for_layer_load(layer_name)    [abstract] 等待第i层加载完成  │ │
│ │    ... attention compute ...                          │ │
│ │ 5. save_kv_layer(layer_name, kv, attn) [abstract] 启动第i层KV保存  │ │
│ └──────────────────────────────────────────────────────┘ │
│                                                          │
│ 6. wait_for_save()                      [abstract] 等待全部保存完成
│ 7. get_finished(finished_req_ids)       → (sending_ids, recving_ids)
│ 8. get_block_ids_with_load_errors()     → set[block_id]
│ 9. get_kv_connector_kv_cache_events()   → KVConnectorKVEvents
│ 10. build_connector_worker_meta()       → KVConnectorWorkerMetadata
│ 11. clear_connector_metadata()           ← 清除元数据
└──────────────────────────────────────────────────────────┘
```

### 3.3 方法详解

| 方法 | Abstract | 说明 |
|------|----------|------|
| `bind_connector_metadata(meta)` | 否 | 存储scheduler传来的元数据，forward pass前调用 |
| `clear_connector_metadata()` | 否 | 清除元数据，forward pass后调用 |
| `has_connector_metadata()` | 否 | 检查是否已绑定元数据 |
| `handle_preemptions(meta)` | 否 | 在块被覆盖前保存被抢占的KV数据 |
| `start_load_kv(forward_context, **kwargs)` | **是** | 启动KV加载（可异步），在forward开始前调用 |
| `wait_for_layer_load(layer_name)` | **是** | 阻塞等待指定层加载完成，在attention层内调用 |
| `save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)` | **是** | 启动单层KV保存（可异步），在attention层内调用 |
| `wait_for_save()` | **是** | 阻塞等待全部保存完成，forward context退出时调用 |
| `get_finished(finished_req_ids)` | 否 | 返回已完成异步传输的请求ID |
| `get_block_ids_with_load_errors()` | 否 | 返回加载失败的块ID集合 |
| `get_kv_connector_kv_cache_events()` | 否 | 收集本次forward的KV事件 |
| `build_connector_worker_meta()` | 否 | 构建worker→scheduler反馈元数据 |
| `shutdown()` | 否 | 关闭清理 |

### 3.4 LMCache实现参考

LMCache在worker侧的核心行为：

- **`register_kv_caches`**：存储 `layer_name → kv_cache_tensor` 映射，触发 `StorageManager.post_init()`。
- **`start_load_kv`**：解析 `LMCacheConnectorMetadata`，为每个需加载的请求调用 `LMCacheEngine.retrieve()`：生成chunk hashes → `batched_contains()` 查找 → `batched_get()` 取数据 → `batched_to_gpu()` 拷贝到vLLM paged buffer。
- **`save_kv_layer`** / **`wait_for_save`**：调用 `LMCacheEngine.store()`：token → chunk hash → 分配CPU内存 → `batched_from_gpu()` 拷贝 → `batched_put()` 异步offload。
- LMCache使用**同步**load/store（在forward pass内阻塞完成），不依赖 `get_finished()` 跟踪。
- `batched_to_gpu()` / `batched_from_gpu()` 使用 CUDA stream 实现异步GPU拷贝。

### 3.5 对本队的启示

- 6个abstract方法中，`wait_for_layer_load` 和 `save_kv_layer` 支持逐层流水线（layerwise）；第一版可用非逐层模式简化。
- `start_load_kv` 必须处理部分加载失败（`get_block_ids_with_load_errors`），失败时 vLLM 对这些块重新prefill。
- 所有GPU显存操作必须在正确的CUDA stream上执行。

## 4. KV Cache Events 体系

### 4.1 事件类型

源码：`vllm/distributed/kv_events.py`。所有事件继承 `KVCacheEvent`（msgspec Struct，`tag=True`）。

#### BlockStored（11个字段）

```python
class BlockStored(KVCacheEvent):
    block_hashes: list[ExternalBlockHash]  # 块hash列表（通常每chunk一个）
    parent_block_hash: ExternalBlockHash | None  # 链式前缀hash中的前驱
    token_ids: list[int]                   # 该块覆盖的token ID列表
    block_size: int                        # 块大小（token数）
    medium: str | None                     # 存储介质（"GPU"/"cpu"/"nvme"等）
    lora_name: str | None                  # LoRA适配器名
    extra_keys: list[tuple | None] | None  # 扩展hash键（多模态等）
    group_idx: int | None                  # KV cache组索引
    kv_cache_spec_kind: str | None         # cache类型（如"FullAttention"）
    kv_cache_spec_sliding_window: int | None  # 滑动窗口大小
    lora_id: int | None                    # [已废弃] 使用lora_name替代
```

#### BlockRemoved（3个字段）

```python
class BlockRemoved(KVCacheEvent):
    block_hashes: list[ExternalBlockHash]
    medium: str | None
    group_idx: int | None = None
```

#### AllBlocksCleared（无额外字段）

```python
class AllBlocksCleared(KVCacheEvent):
    pass
```

### 4.2 事件发布机制

- `EventPublisher`（ABC）：`NullEventPublisher`（默认空操作）和 `ZmqEventPublisher`（PUB/ROUTER模式，独立线程）。
- `KVEventAggregator`：多worker事件聚合，使用 `Counter` 只保留所有worker共同产生的事件。
- 配置在 `KVEventsConfig`：`enable_kv_cache_events`、`publisher`（null/zmq）、`endpoint`、`buffer_steps`等。
- scheduler侧通过 `take_events()` → `KVEventBatch` → `EventPublisher.publish()` 发布。

### 4.3 LMCache事件映射

LMCache内部使用 `CacheStoreEvent`（dataclass），字段为 vLLM `BlockStored` 的子集：

| CacheStoreEvent | BlockStored |
|---|---|
| `block_hashes: list[int]` | `block_hashes: list[ExternalBlockHash]` |
| `parent_block_hash: int \| None` | `parent_block_hash` |
| `token_ids: list[int]` | `token_ids` |
| `block_size: int` | `block_size` |
| `medium: str \| None` | `medium` |
| `lora_name: str \| None` | `lora_name` |
| `lora_id: int \| None` | `lora_id` |
| — | `extra_keys`（LMCache不产生） |
| — | `group_idx`（LMCache不产生） |
| — | `kv_cache_spec_*`（LMCache不产生） |

LMCache **仅产生 BlockStored**（在 `store()` 中），不产生 BlockRemoved 和 AllBlocksCleared。

### 4.4 真实采集示例

来自本队 `kv_events_cpu_sample.json`（CPU后端，Qwen3-0.6B，chunk_size=256）：

```json
{
  "type": "BlockStored",
  "block_size": 256,
  "medium": "cpu",
  "lora_name": null,
  "token_count": 256,
  "block_hashes": ["-0x5461115ba3a4f58e"],
  "parent_block_hash": null,
  "token_ids_first_10": [1986, 6094, 2266, 16555, 84648, 6500, ...],
  "token_ids_last_10": [...]
}
```

注意：LMCache的 `CacheStoreEvent` 不包含 `group_idx`、`extra_keys` 和 `kv_cache_spec_*` 字段。

## 5. 元数据流

### Scheduler → Worker
```
Scheduler.build_connector_meta(scheduler_output)
  → KVConnectorMetadata (opaque, serializable)
  → 存入 scheduler_output.kv_connector_metadata
  → Executor RPC 发送到各 worker
  → Worker.bind_connector_metadata(meta)
```

### Worker → Scheduler
```
Worker.get_finished()              → finished_sending/recving
Worker.get_block_ids_with_load_errors()  → invalid_block_ids
Worker.get_kv_connector_stats()    → KVConnectorStats
Worker.get_kv_connector_kv_cache_events() → KVConnectorKVEvents
Worker.build_connector_worker_meta() → KVConnectorWorkerMetadata
  → 全部包装在 KVConnectorOutput
  → 存入 ModelRunnerOutput.kv_connector_output
  → Scheduler.update_connector_output(output)
  → Scheduler.take_events()
```

### Handshake（P/D分离部署）
```
Producer Worker.get_handshake_metadata() → KVConnectorHandshakeMetadata
  → 带外传输
  → Consumer Scheduler.set_xfer_handshake_metadata(meta)
```

## 6. 与模拟器概念的映射

| 模拟器概念 | vLLM/Connector 对应 | 差距 |
|-----------|-------------------|------|
| `KVBlock.chunk_hash` | `BlockStored.block_hashes[0]` | 模拟器用SHA-256 hex字符串；vLLM用signed int |
| `KVBlock` 缺失 | `BlockStored.parent_block_hash` | 需要在KVBlock中加入 |
| `KVBlock` 缺失 | `BlockStored.medium` | 当前从MemoryHierarchy推断，未存储到block |
| `KVBlock` 缺失 | `BlockStored.group_idx`, `extra_keys`, `kv_cache_spec_*` | 需要加入 |
| `Request.chunk_hashes` | token IDs → chain-prefix hash链 | 模拟器hash的是content_id而非token_id |
| `_hash_to_block` 映射 | `get_num_new_matched_tokens()` 的lookup缓存 | 语义相同 |
| `_do_prefill` 前缀命中 | scheduler侧的prefix lookup | 流程相同 |
| `_evict_from_gpu` | 应产生 `BlockRemoved` | **未实现** |
| `block_size=16` | vLLM page大小(16) | 缺失 LMCache chunk_size(256) 的独立建模 |
| 请求完成释放块 | `request_finished()` | 当前不显式释放，依赖自然驱逐 |

## 7. 实现自有Connector的最小接口

如果编写一个最小的 out-of-tree Connector（Step 6），必须实现：

**Scheduler侧（3个abstract）：**
- `get_num_new_matched_tokens`
- `update_state_after_alloc`
- `build_connector_meta`

**Worker侧（5个abstract）：**
- `start_load_kv`
- `wait_for_layer_load`
- `save_kv_layer`
- `wait_for_save`
- （`build_connector_worker_meta` 是worker metadata的abstract方法，但Connector本身不需要override除非要发worker→scheduler数据）

**关键注意事项：**

1. **Metadata必须可序列化**：`KVConnectorMetadata` 子类需支持序列化（scheduler→worker跨进程传输）。
2. **CUDA Graph兼容**：若使用逐层操作，需override `requires_piecewise_for_cudagraph()` 返回 `True`。
3. **加载失败回退**：`start_load_kv` 中失败的块必须通过 `get_block_ids_with_load_errors()` 报告，vLLM会对其重新prefill。
4. **线程安全**：scheduler侧 `get_num_new_matched_tokens` 可能被多次调用（side-effect free）。
5. **Shutdown清理**：`shutdown()` 中释放所有后台线程、CUDA资源和网络连接。

## 8. 与后续Step的对接

| 后续Step | 本文对应章节 | 直接输入 |
|----------|------------|---------|
| Step 2: 事件schema | §4 KV Cache Events | BlockStored的11字段是扩展事件的基础 |
| Step 3: trace兼容层 | §6 模拟器映射 | 需增加`type`字段区分BlockStored/BlockRemoved/AllBlocksCleared |
| Step 5: 模拟器升级 | §6 模拟器映射 | 按映射表加入缺失字段和BlockRemoved发射点 |
| Step 6: 动态Connector | §7 最小接口 | 9个abstract方法+5条注意事项 |
