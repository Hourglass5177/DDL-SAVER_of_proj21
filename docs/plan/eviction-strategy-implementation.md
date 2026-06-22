# 真实系统全面审计与修复计划

## Track 1: 修复测试系统 — 让Cache命中率真正可测量

### 根因
当前benchmark用text prompts拼出场景，tokenizer不保证相同prefix产生相同token IDs→vLLM的16-token block hash不匹配→cache_hit_rate恒为0%。

### 解决方案
新增`src/traces/prompt_builder.py`：将模拟器trace的(content_id, num_tokens)段映射为确定性token ID数组。同content_id→始终生成同token序列→vLLM block hash命中。修改benchmark支持`--trace-mode prefix`，使用completions API发送token IDs而非text。

### 涉及文件
- `src/traces/prompt_builder.py` — 新建
- `src/runtime/proj21_serve_benchmark.py` — 修改

---

## Track 2: 修复Hybrid/AdaptiveHybrid — 驱逐评分开销从O(N)降至O(K)

### 根因
每次驱逐对所有N个block做8维评分+min-max归一化，O(24N+N log N)。生产系统LRU只需O(1)。对500 blocks开销~500-1000μs，超预算100倍。

### Phase A: 消除O(N)扫描 (1天)
- 移除min-max归一化→用自然[0,1]分数
- 增量维护max_ts/max_tc/max_cost
- 预计算依赖图(chain维度)
预期：5x加速

### Phase B: K尾采样 (3天)  
仅对K=64个LRU尾部block评分，不对全部N个block
预期：8x加速(N=500时)

### Phase C: 分层评估 (2天)
先算快维度(complete/shared/recency)，仅在有tie时算昂贵维度(chain/cost)
预期：典型场景2-4x额外加速

### Phase D: EXP3 Bandit替代全8维 (3天)
AdaptiveHybrid每次只选1-2个维度评分，而非全部8个
预期：评分维度减少8x

### Phase E: 小型MLP (可选)
~5K参数神经网络替代线性打分，ONNX推理~1-2μs/block
