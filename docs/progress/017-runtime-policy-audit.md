# 017：真实系统策略层全面审计与补强

- 日期：2026-06-22
- 阶段：阶段3 Phase 2补充 — 真实系统策略层质量保障

## 完成内容

### 两轮逐策略审计

完整对照模拟器策略层（驱逐21种/加载12种/预取12种）审计真实系统层（`proj21_policy.py` + `proj21_connector.py`），发现并修复15个问题。

### P0严重修复（3项）

- **is_decode_phase恒True**：`request.prompt_len`缺失时fallback为0，导致`num_computed_tokens >= 0`恒True。修复为`prompt_token_ids` → `prompt_len` → `num_computed_tokens+external`三级回退链
- **Tag元数据流断裂**：所有驱逐策略依赖`CacheEngineKey.tags`，但LMCache不会自动填充我们的metadata。新建`MetadataRegistry`单例作为side-channel，`_parse_tag`增加registry回退
- **Connector事件缺失**：`get_num_new_matched_tokens`现在发出`ConnectorLookup`事件

### P1高优修复（4项）

- **新增4种驱逐策略**：CompletionAwareEviction / FreqGuardEviction / LRU2Eviction / GDSFEviction从模拟器移植（17种总计）
- **save_policy死配置复活**：`always-save`/`skip-decode`/`skip-all`映射到LMCache已有机制
- **AdaptiveLoadPolicy反馈闭环**：connector在`get_num_new_matched_tokens`中调用`on_load_result()`
- **真实系统测试**：新增52个测试（`tests/test_runtime_policy.py`），覆盖所有策略

### P2中优修复（4项）

- `base.py` on_evict双定义合并
- 预取类型检查（仅str chunk_hash传递给lookup_fn）
- 预取异常增加`logger.warning(exc_info=True)`
- `_populate_registry_from_output`修复：仅遍历list/tuple属性

### 额外发现的关键Bug

- **HybridEviction排序方向**：score语义"越高=越易驱逐"，但代码用升序排列（返回最低分）。修复为`reverse=True`
- **Hybrid cost维度反转**：原始代码将大块（高迁移代价）设为高分→优先驱逐，与"保留高代价块"的设计意图相反。修复为`1/(1+size)`
- **duck-typing重构**：所有`isinstance(k, CacheEngineKey)`替换为`getattr`，提升可移植性和可测试性

### 搜索验证

通过联网搜索确认LMCache内部的`CacheEngineKey`、`tags`、`request_configs`机制，验证了MetadataRegistry方案的正确性。

## 验证结果

- `python -m pytest tests/ -q`：**288 passed**（236原有 + 52新增），0失败，零回归
- 所有修改文件通过AST语法检查
- `proj21_policy.py`：1341行（+479），`proj21_connector.py`：435行（+256）

## 策略统计

| 维度 | 修复前 | 修复后 |
|------|--------|--------|
| 驱逐策略 | 13 | **17** |
| 测试(真实系统) | 0 | **52** |
| 总测试 | 236 | **288** |

## 与模拟器的差距

| 模拟器策略 | 真实系统状态 |
|-----------|------------|
| LRU/LFU/FIFO/Greedy/CLOCK | ✅ 已移植 |
| SharedAware/CompletionAware/PrefixChain | ✅ 已移植 |
| SIEVE/Hyperbolic/GDSF/LRU-2 | ✅ 已移植 |
| PhaseAware/CostAware/FreqGuard | ✅ 已移植 |
| Hybrid/AdaptiveHybrid | ✅ 已移植 |
| SLRU/CacheLib2Q/ARC/MQ/PinnedWrapper | ❌ 未移植（复杂度高，收益待验证） |

## 下一步

- WSL2冒烟测试验证Proj21Connector + vLLM + LMCache + Qwen3-0.6B
- 验证MetadataRegistry tag回退是否在真实LMCache中生效
- 每种驱逐策略各跑一次smoke，确认行为差异可观测
