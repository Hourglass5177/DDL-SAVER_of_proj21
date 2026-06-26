# Metadata Tag管道修复 — 解码阶段tag注入

- 日期：2026-06-22
- 负责：高致远（人工决策和复核）
- AI工具：Claude Code

## 问题

CacheEngineKey.tags从未填充 → Hybrid/AdaptiveHybrid 5/8维恒等 → 策略退化。tag注入代码已在on_new_request()中写好但仅覆盖prefill阶段。

## AI辅助

分析LMCache源码（extract_request_configs, CacheEngineKey.__post_init__, RequestTracker）确认tag流转路径。在get_num_new_matched_tokens()中补充decode阶段tag更新逻辑，通过self._lmcache_engine._request_trackers直接更新request_configs。修复proj21_lmcache_bench.py中硬编码的模型名。

## 修复内容

1. on_new_request()增加直接RequestTracker更新（双路径注入）
2. get_num_new_matched_tokens()新增decode阶段tag更新块
3. proj21_lmcache_bench.py修正served-model-name为动态派生

## 验证结果

- 298测试全部通过，零回归
- long_doc_qa: AdaptiveHybrid TTFT 57ms vs LRU 87ms (-34%), Hybrid 67ms (-22%)
- multi-round-chat: Hybrid TTFT 80ms vs LRU 96ms (-17%)
- 修复前Hybrid比LRU差(+6%)，修复后显著优于LRU(-22%~-17%)

## 人工复核

LMCache tag流转路径经逐层验证（sampling_params→extract_request_configs→RequestTracker→ReqMeta→CacheEngineKey.tags→_parse_tag）。双路径注入（sampling_params+RequestTracker直接）确保prefill和decode阶段的tag覆盖率。
