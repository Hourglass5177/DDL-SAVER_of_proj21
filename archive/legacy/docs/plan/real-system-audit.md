# 真实系统全面审计与修复计划

**日期**: 2026-06-22 | **负责**: 高致远

---

## Track 1: 修复测试系统 — 让Cache命中率真正可测量

### 根因分析

当前`proj21_serve_benchmark.py`使用`generate_trace(format="prompts")`生成文本prompts。这些prompts虽然语义上共享前缀（如RAG场景所有请求以相同文档开头），但tokenizer不保证相同text在不同上下文中产生相同的token IDs。vLLM的prefix caching基于**16-token block的content hash**——只有block-aligned的token ID序列完全一致才会命中。

**验证**: 已有benchmark的cache_hit_rate恒为0%，验证了这一推断。

### 解决方案

**新增`src/traces/prompt_builder.py`**:
- 将模拟器trace的`(content_id, num_tokens)`段映射为确定性token ID数组
- 每个content_id对应corpus文本，独立tokenize后缓存
- 同content_id → 始终生成同token序列 → vLLM block hash一定匹配
- 截断/补齐到block_size(16)对齐

**修改`proj21_serve_benchmark.py`**:
- 添加`--trace-mode {text,prefix}`参数
- `text`模式：当前行为（向后兼容）
- `prefix`模式：使用PromptBuilder从trace events构建token IDs，通过completions API发送
- 两阶段流程：首请求填充cache → 后续请求验证命中

### 涉及文件
| 文件 | 操作 |
|------|------|
| `src/traces/prompt_builder.py` | 新建 |
| `src/runtime/proj21_serve_benchmark.py` | 修改（+80行） |
| `src/traces/corpus.py` | 参考（已有） |

### 验证标准
- `prefix`模式下cache_hit_rate > 0（至少rag场景应>50%）
- 模拟器trace结构（content_id段）与真实token IDs的一致性可验证

---

## Track 2: 修复Hybrid/AdaptiveHybrid驱逐性能

### 根因分析

当前`Proj21HybridEvictionPolicy.get_evict_candidates()`每次驱逐执行：
1. 对所有N个block建依赖图（O(N)）
2. 找max_ts/max_tc/max_cost（O(N)）
3. 每个block算8维raw score（O(8N)）
4. min-max归一化每维度（O(8N)）
5. 加权求和（O(8N)）
6. 排序选最高分（O(N log N)）

**总计O(24N + N log N)**。N=500时约500-1000μs。生产系统LRU仅需O(1)。延迟预算<10μs，超出100倍。

### Phase A: 消除O(N)扫描（预计1天）

**A1. 移除min-max归一化**
所有8维分数已经是[0,1]范围的自然值，不需要分组归一化：
- `shared` = 1/(1+ref_count) ✅
- `complete` = 1 if finished else 0 ✅
- `frequency` = 1/(1+access_count) ✅
- `recency` = rank_position / total_size（从OrderedDict迭代位置推导）
- `chain` = 1/(1+dep_count) ✅
- `cost` = 1/(1+cost_us) ✅
- `phase` = token_start / max_token_start
- `size` = 1 - token_count / max_token_count

**A2. 增量维护max值**
在`update_on_put`时更新`_max_ts/_max_tc/_max_cost`。在`update_on_force_evict`时如被驱逐block持有max值才重新扫描（摊销O(1)）。

**A3. 预计算依赖图**
在`update_on_put/update_on_force_evict`时维护`_dependents`计数器，替代每次驱逐时的O(N)图构建。

**预期效果**: 每次驱逐从5次O(N)扫描→1次。约5x加速。

### Phase B: K尾采样（预计3天）

修改`get_evict_candidates`仅对K=64个LRU尾部的block评分：
- `keys = list(cache_dict.keys())[-K:]` — O(K)
- 仅对这K个候选计算8维分数 — O(8K)
- 返回最高分 — O(K)

**预期效果**: N=500时评分从O(8N)→O(8K)，约8x加速。K=64的采样损失<1%命中率（Hyperbolic Caching论文验证）。

### Phase C: 分层评估（预计2天）

按效率排序维度：complete → shared → recency → frequency → phase → size → chain → cost。
- 先用complete筛选：如有已完成请求block→立即返回
- 无则用shared+recency初筛出top-K候选
- 仅对候选计算chain/cost昂贵维度

**预期效果**: 典型场景额外2-4x加速。

### Phase D: EXP3 Bandit替代全8维评分

AdaptiveHybrid：每次驱逐只选1-2个维度（根据bandit权重采样），而非计算全部8个。EG更新权重用在后台。

**预期效果**: 评分维度数减少8x。EXP3保证遗憾收敛。

### Phase E: 小型MLP（可选）

~5K参数2层神经网络（8→16→8→1），ONNX运行时推理~1-2μs/block。离线从模拟器轨迹训练，在线仅做前向推理。

---

## 实施顺序

```
Phase A（致命修复，立即做）:
  Track 1: PromptBuilder + --trace-mode prefix → 让cache命中率可测
  Track 2-A: 消除O(N)扫描 → 基础性能修复

Phase B（核心优化）:
  Track 2-B: K尾采样 → 显著加速
  
Phase C（精细优化）:
  Track 2-C: 分层评估 → 典型场景加速

Phase D（创新点）:
  Track 2-D: EXP3 Bandit → AdaptiveHybrid真正在线自适应

Phase E（可选亮点）:
  Track 2-E: MLP → 比赛加分项
```

## 参考文档

- `docs/eviction-strategy-plan.md` — 驱逐策略设计计划书
- `docs/development-plan.md` — 总体开发计划
- `docs/design.md` — 架构设计
- `docs/references/References.md` — 参考文献清单
- `docs/contest/重要：proj21赛题.txt` — 赛题要求
- `docs/contest/重要：评分标准.txt` — 评分标准
