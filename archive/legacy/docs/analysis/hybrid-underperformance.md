# Hybrid/AdaptiveHybrid 真实系统表现不佳根因分析

## 调查日期：2026-06-22

## 核心发现

**根因：LMCache CacheEngineKey的tags字段从未被填充。** HybridEviction的8维打分中，
shared、complete、chain、frequency、phase这5个维度在所有block上得到完全相同的分数，
策略退化为"带额外开销的LRU"。

### 证据链

1. LMCache通过`extract_request_configs(sampling_params)`读取`lmcache.tag.*`前缀的配置
2. 我们的Proj21Connector从未在`sampling_params`中设置任何`lmcache.tag.*`键
3. 因此所有CacheEngineKey的tags字段为None/空
4. `_read_metadata()`返回全默认值：ref_count=0, phase="decode", token_count=16
5. 5/8维度所有block同分→驱逐决策等价于recency排序→即LRU
6. Hybrid的O(K)评分+8维计算 → 比LRU的O(1)慢，且决策相同

### 验证数据

| 测试场景 | Shared-Aware | LRU | Hybrid |
|---------|-------------|-----|--------|
| Long-doc QA (GPU=0.40) | 56ms | 63ms | 67ms |
| Multi-round chat (GPU=0.25) | 56ms | 63ms | 59ms |

Shared-Aware比LRU快11-12%：因为它使用了ref_count（LMCache内部追踪的引用计数），
这是一个真实的、有差异性的信号。Hybrid最慢：因为它计算了8个维度但只有recency有信号。

## 修复方案

在Proj21Connector的`get_num_new_matched_tokens()`中，
通过`request.sampling_params`或直接修改LMCache的`request_configs`来注入metadata：

```python
# 需要注入的metadata（通过sampling_params的lmcache.tag.*前缀）
- lmcache.tag.ref_count → request级别的共享计数
- lmcache.tag.token_start → prompt中的token位置
- lmcache.tag.request_phase → "prefill"/"decode"/"finished"  
- lmcache.tag.token_count → 估计的block大小
- lmcache.tag.parent_chunk_hash → chunk链的父hash
```

## 次要因素

1. **0.6B模型块太小(2.7MB)**：GPU=0.40时有~1200块，workload只用200-300块→驱逐压力不足
2. **GPU eviction由vLLM BlockPool控制**：Connector只能影响LMCache CPU/disk驱逐
3. **AdaptiveHybrid的EXP3采样**：在无tag条件下，每个维度给相同信号→权重学习无意义

## 结论

**不是算法设计问题，是metadata管道未接通。** Hybrid/AdaptiveHybrid的算法设计是正确的（模拟器已验证），
但在真实系统中因为缺少输入信号而无法发挥作用。修复tag注入后，预期Hybrid将恢复模拟器中的优势地位。
