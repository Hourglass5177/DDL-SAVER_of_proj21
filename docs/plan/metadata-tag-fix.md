# Metadata Tag Pipeline 修复计划（未执行）

## 问题
LMCache的CacheEngineKey.tags从未填充 → Hybrid/AdaptiveHybrid 5/8维恒等 → 策略退化

## 修复方案
Proj21Connector.on_new_request()中向request.sampling_params.extra_args["kv_transfer_params"]注入lmcache.tag.*键

## tag内容
- lmcache.tag.ref_count, request_phase, token_start, token_count, parent_chunk_hash

## 状态
tag注入代码已写入proj21_connector.py（on_new_request），待验证。
decode阶段的tag更新（get_num_new_matched_tokens中）待实现。

## 验证
用Qwen3-1.7B跑Hybrid vs LRU对比，预期Hybrid恢复模拟器中的优势。
