# 006：vLLM Automatic Prefix Caching最小实验

- 日期：2026-06-19
- 阶段：Linux真实基线vLLMAPC验证

## 目标

验证同一个vLLM进程内，两个请求共享长前缀时，vLLMAutomaticPrefixCaching(APC)会命中本地GPUKVcache前缀块。

## APC说明

APC即AutomaticPrefixCaching，自动前缀缓存。LLM推理时，prompt的每个token都会产生KVcache。多个请求如果拥有完全相同的前缀，例如同一篇RAG文档、同一段systemprompt或同一段agent工具说明，那么后续请求不需要重新计算这段前缀的KVcache，而是复用之前请求已经存下来的KVblock。

APC优化的是prefill阶段，主要收益应体现在共享前缀较长、模型较大或并发请求较多时的TTFT和prefill吞吐。它不等同于LMCacheoffload：APC复用的是vLLM本地KVcache中的前缀块，LMCache后续要验证的是跨CPU/文件后端的KV保存、加载和迁移。

## 运行入口

新增脚本：

```bash
./scripts/run_qwen_vllm_apc_smoke.sh \
  --shared-prefix-tokens 1536 \
  --max-model-len 2048 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling \
  --enable-log-stats
```

脚本使用`prompt_token_ids`构造两个请求，确保两者前缀token级完全一致。当前验证参数下：

- 第一个请求：1551个prompttokens。
- 第二个请求：1550个prompttokens。
- 共享前缀：1538个tokens。
- 估计可复用：96个16-tokenKVblocks。

## 验证结果

开启APC：

```text
enable_prefix_caching=True
Prefix cache hit rate: 49.5%
```

脚本JSON摘要：

```json
{
  "prefix_caching_enabled": true,
  "shared_prefix_tokens": 1538,
  "estimated_reusable_blocks_16tok": 96,
  "first_generate": {
    "seconds": 0.098,
    "generated_tokens": 1
  },
  "second_generate": {
    "seconds": 0.081,
    "generated_tokens": 1
  },
  "second_vs_first_speedup": 1.21
}
```

关闭APC对照：

```bash
./scripts/run_qwen_vllm_apc_smoke.sh \
  --shared-prefix-tokens 1536 \
  --max-model-len 2048 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling \
  --enable-log-stats \
  --disable-prefix-caching
```

关键日志：

```text
enable_prefix_caching=False
Prefix cache hit rate: 0.0%
```

脚本JSON摘要：

```json
{
  "prefix_caching_enabled": false,
  "shared_prefix_tokens": 1538,
  "estimated_reusable_blocks_16tok": 96,
  "first_generate": {
    "seconds": 0.097,
    "generated_tokens": 1
  },
  "second_generate": {
    "seconds": 0.088,
    "generated_tokens": 1
  },
  "second_vs_first_speedup": 1.102
}
```

## 当前结论

APC功能已经跑通，可靠判据是vLLM内部prefixcache统计：开启APC时命中率为49.5%，关闭APC时为0.0%。当前WSL2、eager模式和Qwen3-0.6B小模型组合下，单次端到端时延波动较大，只能作为辅助观察，不应作为性能结论。

下一步进入`LMCacheConnectorV1`最小验证：先CPUoffload，再fileoffload，同时继续记录vLLM日志和可复现命令。

