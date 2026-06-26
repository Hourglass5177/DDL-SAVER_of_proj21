# 008：KV Cache Events采集最小实验

- 日期：2026-06-19
- 阶段：Linux真实基线KV Cache Events采集

## 目标

启用LMCache的`enable_kv_events`配置，采集并保存一份小型`BlockStored`事件样例，验证事件schema并评估后续对接模拟器trace的可行性。

## 背景

KV Cache Events是vLLM和LMCache提供的KV缓存生命周期事件系统。事件类型包括：

| 事件类型 | 触发条件 | 发布方 |
|---------|---------|--------|
| `BlockStored` | KV block存入缓存（GPU/CPU/disk） | LMCache引擎store操作 |
| `BlockRemoved` | KV block被逐出缓存 | vLLM block_pool |
| `AllBlocksCleared` | 缓存全部清空 | vLLM block_pool |

LMCache引擎在`store()`中创建`CacheStoreEvent`（等价于`BlockStored`），事件被vLLM的`get_kv_connector_kv_cache_events()`消费并转换为vLLM的`BlockStored`对象。`BlockRemoved`和`AllBlocksCleared`由vLLM的block_pool生成，需要通过`vllm serve`模式+ZMQ发布订阅机制获取。

## 实现方式

### 配置

在LMCache YAML配置中添加：

```yaml
enable_kv_events: true
```

已更新`configs/lmcache_cpu.yaml`和`configs/lmcache_file.yaml`。

### 事件采集策略

离线API（`LLM()`）中，vLLM的worker端connector在每个store操作后会调用`get_kv_connector_kv_cache_events()`→`engine.get_kv_events()`，这会将引擎内部事件列表**清除**。因此直接调用`engine.get_kv_events()`始终返回空。

解决方案：通过**monkey-patch拦截**`LMCacheEngine.get_kv_events`类方法，在LLM创建之前安装拦截器，将每批事件在返回给vLLM前复制到全局收集器。

### 新增文件

- `src/runtime/qwen_kv_events_smoke.py`：基于现有offload smoke test，加入事件拦截和采集逻辑。
- `scripts/run_qwen_kv_events_smoke.sh`：Shell入口，设置WSL2网络变量和`PYTHONHASHSEED`。

## 运行命令

CPU后端：

```bash
./scripts/run_qwen_kv_events_smoke.sh \
  --lmcache-config configs/lmcache_cpu.yaml \
  --shared-prefix-tokens 256 \
  --max-model-len 640 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --force-process-exit \
  --events-output experiments/results/kv_events_cpu_sample.json
```

file后端：

```bash
./scripts/run_qwen_kv_events_smoke.sh \
  --lmcache-config configs/lmcache_file.yaml \
  --shared-prefix-tokens 256 \
  --max-model-len 640 \
  --max-tokens 1 \
  --between-requests-sleep 5 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --force-process-exit \
  --events-output experiments/results/kv_events_file_sample.json
```

## 验证结果

### 事件数量

- CPU后端：采集到**1个**`BlockStored`事件
- file后端：采集到**1个**`BlockStored`事件
- 第二个请求不产生store事件（全部256 tokens从缓存命中取回）

### 事件样例（CPU后端）

```json
{
  "type": "BlockStored",
  "block_size": 256,
  "medium": "cpu",
  "lora_name": null,
  "token_count": 256,
  "block_hashes": ["-0x5461115ba3a4f58e"],
  "parent_block_hash": null,
  "token_ids_first_10": [1986, 6094, 2266, 16555, 84648, 6500, 25978, 369, 3460, 4128],
  "token_ids_last_10": [6094, 2266, 16555, 84648, 6500, 25978, 369, 3460, 4128, 1614]
}
```

### 事件字段说明

| 字段 | 含义 | 备注 |
|------|------|------|
| `block_hashes` | chunk哈希列表 | LMCache使用带符号64位整数编码，chain-prefix哈希 |
| `parent_block_hash` | 父chunk哈希 | 首chunk为null，后续chunk指向上一chunk的hash |
| `token_ids` | chunk内token ID列表 | 长度等于block_size（256） |
| `block_size` | chunk大小（tokens） | 当前配置256 |
| `medium` | 存储介质 | "cpu"表示CPU内存；file后端也是先用CPU作为中间缓存 |
| `lora_name` | LoRA适配器名称 | 当前为null |

## 事件schema对齐分析

### 已对齐的部分

| LMCache CacheStoreEvent | vLLM BlockStored | 模拟器 KVBlock |
|------------------------|------------------|---------------|
| `block_hashes` | `block_hashes` | `chunk_hash` |
| `parent_block_hash` | `parent_block_hash` | 待添加 |
| `token_ids` | `token_ids` | 通过token_start/token_count推导 |
| `block_size` | `block_size` | `block_size` |
| `medium` | `medium` | 通过MemoryTier定位 |
| — | — | `group_idx`（vLLM有，LMCache无） |

### 待补充的部分

1. **BlockRemoved事件**：需要`vllm serve`模式+ZMQ subscriber。离线API不产生该事件。
2. **AllBlocksCleared事件**：同上。
3. **group_idx**：LMCache的CacheStoreEvent不携带`group_idx`；vLLM BlockStored有该字段。
4. **extra_keys**：vLLM BlockStored携带multimodal/prompt embedding等额外信息，LMCache不提供。
5. **kv_cache_spec_kind / kv_cache_spec_sliding_window**：vLLM的cache group元数据，LMCache不提供。

### 建议的模拟器扩展

为对齐vLLM KV Events schema，模拟器KVBlock应添加：
- `parent_chunk_hash: str | None` — 支持chain-prefix hash
- `group_idx: int | None` — 支持cache group分类
- 在驱逐时生成模拟`BlockRemoved`事件，字段包含`block_hashes`、`medium`、`group_idx`

## 已知限制

- Monkey-patch拦截方案是临时方案，只适用于离线smoke测试。正式实验应使用`vllm serve`+ ZMQ subscriber获取完整事件流。
- `BlockRemoved`和`AllBlocksCleared`当前无法通过离线API获取。
- LMCache的`CacheStoreEvent.medium`对file后端也报告"cpu"（因为中间经过CPU内存），不反映最终持久化介质。
- 当前只使用256-token前缀（1个chunk），仅产生1个事件。扩大前缀可产生更多事件。
- Token IDs在当前测试中由重复句模板生成，呈现规律性重复，不符合真实场景。

## 下一步

进入下一里程碑步骤7：记录TTFT、ITL、端到端延迟、tokens/s、GPU显存和CPU内存。
