# 全链路GPU→CPU→Disk KV Cache控制调研报告

日期：2026-06-24

## 调研结论：vLLM提供了完整的out-of-tree GPU驱逐控制API

经过深入联网搜索和源码分析，确认vLLM KVConnectorBase_V1提供了两个关键钩子，可以实现GPU层KV Cache驱逐决策控制——**零修改vLLM源码**。

## 关键API

### 1. `request_finished(request, block_ids) -> (bool, ...)`

[vLLM 0.20.1+ 官方文档](https://docs.vllm.ai/en/v0.20.1/api/vllm/distributed/kv_transfer/kv_connector/v1/base/)

- 返回`(False, None)` → vLLM调度器立即调用`_free_blocks()`释放GPU块
- 返回`(True, ...)` → Connector接管GPU块生命周期，vLLM不会释放
- 需要通过`get_finished()`返回已完成的request_id来触发最终释放

当前LMCacheConnectorV1Impl始终返回`(False, ...)`（vllm_v1_adapter.py 第1884行）。

### 2. `bind_gpu_block_pool(block_pool: BlockPool)`

[vLLM 0.9+ 官方API](https://docs.vllm.ai/en/v0.10.2/api/vllm/v1/core/block_pool.html)

调度器启动时调用，将`BlockPool`引用传给Connector。BlockPool提供：
- `free_block_queue` — LRU双向链表，控制GPU块重用顺序
- `touch(blocks)` — 提升ref_cnt保护块不被驱逐
- `free_blocks(blocks, prepend=True/False)` — 控制块释放到队列头/尾
- `get_new_blocks(n)` — 分配新块
- `_maybe_evict_cached_block(block)` — 从前缀缓存哈希表驱逐

### 3. kvcached验证模式

[ovg-project/kvcached](https://deepwiki.com/ovg-project/kvcached/4.1-autopatch-system)通过`.pth`+`wrapt.when_imported`替换`BlockPool`为`ElasticBlockPool`，实现：
- GPU块延迟驱逐（Lazy Eviction）
- 驱逐候选优先级控制
- 三阶段驱逐流水线

已在实际生产环境中验证，GitHub 792 stars，支持vLLM 0.14.0+。

## 调度器流程

```
update_from_output()
  └─ 请求完成 → _handle_stopped_request()
       └─ _free_request()
            ├─ _connector_finished()  ← connector.request_finished()在这里调用
            │    ├─ 返回False → delay_free_blocks=False → 立即free_blocks()
            │    └─ 返回True  → delay_free_blocks=True  → 跳过free_blocks()
            └─ 如果delay_free_blocks: 等待get_finished()返回request_id
```

源码位置：
- 调度器 `_free_request()`: `vllm/v1/core/sched/scheduler.py` 第1888行
- 调度器 `_connector_finished()`: 同上 第2099行
- BlockPool `free_blocks()`: `vllm/v1/core/block_pool.py` 第419行
- `FreeKVCacheBlockQueue`: `vllm/v1/core/kv_cache_utils.py` 第165行

## 参考资料

- [vLLM KVConnectorBase_V1 API](https://docs.vllm.ai/en/v0.20.1/api/vllm/distributed/kv_transfer/kv_connector/v1/base/)
- [kvcached DeepWiki](https://deepwiki.com/ovg-project/kvcached/4.1-autopatch-system)
- [vLLM RFC #19854 KV cache offloading](https://github.com/vllm-project/vllm/issues/19854)
- [PR #43946 eviction-triggered store](https://github.com/vllm-project/vllm/pull/43946)
- [tierKV GPU eviction intercept](https://dev.to/prasanna_kanagasabai_4ae7/tierkv-a-distributed-kv-cache-that-makes-evicted-blocks-faster-to-restore-than-gpu-cache-hits-1ghd)
- [LMCache V1 connector源码分析](https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/)
