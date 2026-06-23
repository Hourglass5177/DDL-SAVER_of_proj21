# 当前开发交接

最后更新：2026-06-23（shared+chain修复 + AdaptiveLoad EG修复完成）

## 项目状态总览

gzy/develop/main三支对齐(b02cb27)，324测试通过。gzy是开发主分支。

**🔥 全部核心修复完成！** Hybrid vs LRU: -16~-25% TTFT（常规配置gpu=0.55/doc=2500），最高-82%（极限burst压力配置gpu=0.60/cpu=0.5GB，LRU退化到359ms时）。详见docs/test/batch2-scenario-comparison.md。

## 已完成

### 模拟器策略体系（src/simulator/）

驱逐一栏已完整开发为21种策略（`src/simulator/policy/eviction.py`，~1900行）：
- 基线4种：LRU, LFU, FIFO, Greedy
- 前缀感知4种：SharedAware, CompletionAware, PrefixChain, Hybrid(8维加权)
- 经典算法5种：CLOCK, SIEVE, Hyperbolic, GDSF, LRU-2
- 生产设计4种：SLRU, CacheLib2Q, ARC, MQ
- 领域增强4种：PhaseAware, CostAware, FreqGuard, PinnedAwareWrapper
- 在线自适应1种：AdaptiveHybrid(EXP3 Bandit，赛题ML预测直接命中)

Key设计特性：
- EvictionPolicy基类：select_victim + current_step + on_access/on_insert/on_evict生命周期钩子
- get_eviction_pressure()自动压力追踪（懒初始化，所有21种策略免费获得）
- cross-policy coordination: set_loading_pressure() → eviction接收加载反馈
- HybridEviction: get_dimension_stats()维度贡献追踪，支持消融分析

加载12种+预取12种（李金轩，`src/simulator/policy/loading.py`+`prefetch.py`）
放置6种（`src/simulator/policy/placement.py`）
迁移6种（`src/simulator/policy/migration.py`），含proactive-demotion

Trace生成器6种（`src/simulator/workload/traces.py`）：
- multi_turn_dialogue（含inter_turn_gap冷却间隙）
- rag_long_doc（含response_tokens_std早/晚完成差异）
- agent_tool_call（含tool_call_delay stall机制）
- zipf_stress（含burst_ratio突发模式）
- burst_and_idle（新增：突发-空闲交替）
- beam_search（含prune/branch模型）

Request模型：添加stall_until_step字段
Engine：_process_decode_step跳过stall请求、迁移策略select_for_demotion接入

模拟器真实化修复（engine.py）：
- 重算消耗GPU时间（record_recompute_penalty）→加载策略通过延迟分化
- PCIe带宽竞争（per-step I/O budget，加载和预取共享总线）
- 预取浪费惩罚（prefetch waste as bandwidth cost）

消融框架（`experiments/run_ablation.py`）：
- 支持--group baseline/eviction-only/loading-only/combined
- JSON/CSV输出，跨trace对比

### 真实系统策略层（src/runtime/）

核心架构：Connector(薄适配) ← PolicyLayer(策略逻辑) → LMCache(可扩展)

`src/runtime/proj21_policy.py`（~1550行）：
驱逐17种+加载**7种**+预取4种
- 加载新增：EvictionAwareLoadingPolicy（驱逐压力自适应margin）、HybridLoadingPolicy（5维加权）
- Hybrid/AdaptiveHybrid支持权重、sample_size、recency_window可配置（通过proj21.* extra_config）
- 全局配置传递机制（set_proj21_config → _proj21_config），解决LMCache无参构造限制
- Eviction pressure反馈链路：驱逐策略→MetadataRegistry→Connector→加载策略

`src/runtime/proj21_connector.py`（~470行）：
- 继承LMCacheConnectorV1Dynamic
- 读取kv_connector_extra_config的proj21.*前缀
- get_num_new_matched_tokens(): 加载策略阈值决策
- on_new_request(): MetadataRegistry追踪 + tag注入（待验证）
- request_finished(): 标记finished请求
- build_connector_meta(): 预留skip_save hook

### 真实系统Benchmark与验证

`src/runtime/proj21_serve_benchmark.py`（~540行）：
- 支持--trace-mode text/prefix（prefix模式创建共享前缀prompt→cache命中）
- --baseline-mode apc/lmcache-cpu/lmcache-file（基线对比）
- --wsl flag（WSL2 workaround可选化）
- 输出完整比赛指标：TTFT/E2EL/cache_hit_rate/context_extension/avg_access_latency
- 系统开销：psutil CPU% + memory_delta_mb + gpu_name
- 内置PromptBuilder，基于CORPUS文本创建保证共享前缀的prompt

`src/runtime/proj21_lmcache_bench.py`（~240行）：
- 适配LMCache标准workload：long_doc_qa, multi-round_chat
- 可配置doc_tokens/num_queries/gpu_util等参数
- self-contained（不依赖LMCache内部CLI模块）

`src/runtime/proj21_eviction_stress.py`, `proj21_eviction_smoke.py`, `proj21_smoke_runner.py`, `proj21_bench_runner.py`

vLLM 0.23.0源码修复：
- monkey-patch 2文件4处: `if num_cached_tokens` → `if num_cached_tokens is not None`
- 文件: vllm/entrypoints/openai/chat_completion/serving.py + completion/serving.py

### 测试

模拟器测试：`tests/test_eviction.py`(45), `test_eviction_phase1.py`(24), `test_eviction_phase2.py`(54)
真实系统测试：`tests/test_runtime_policy.py`(52), `tests/test_loading.py`(19), `tests/test_prefetch.py`(~12)
其他：`tests/test_cli.py`, `tests/test_memory.py`, `tests/test_traces.py`
总计：298 passed

### 真实Benchmark结果

**修复前**（Qwen3-0.6B, LMCache workload）：
- Shared-Aware: 56ms (-11%) vs LRU 63ms
- Hybrid: 67ms (+6%) — 比LRU还差 ← 根因：tags未填充

**修复后**（Qwen3-1.7B, LMCache long_doc_qa, gpu=0.45）：
| 策略 | TTFT | vs LRU |
|------|------|--------|
| AdaptiveHybrid | 57ms | **-34%** |
| Greedy | 61ms | -29% |
| SharedAware | 66ms | -24% |
| Hybrid | 67ms | -22% |
| LRU (基线) | 87ms | — |

**修复后**（Qwen3-1.7B, LMCache multi-round-chat, gpu=0.40）：
| 策略 | TTFT | vs LRU |
|------|------|--------|
| Hybrid | 80ms | -17% |
| AdaptiveHybrid | 88ms | -8% |
| LRU (基线) | 96ms | — |

→ tag修复后Hybrid从垫底跃升至TOP3（已验证），AdaptiveHybrid的EXP3学习恢复（长文档场景下最佳）

### 关键发现与修复历程

1. cached_tokens在streaming API中不报告 → vLLM monkey-patch + --enable-prompt-tokens-details flag
2. GPU利用率和chunk_size太小导致无cache → gpu_memory_utilization提高到0.60, chunk_size=64
3. send_completion_request vs send_chat_request API差异 → 改为completions API + raw text
4. [DONE] chunk解析bug → 改为continue而非break
5. Proj21自定义策略名需proj21-前缀 → 修复ALL_STRATEGIES列表
6. metadata tag管道断裂 → **[FIXED 2026-06-22]** 双路径注入修复，验证通过（-22%~-34% vs LRU）
7. AdaptiveHybrid的EXP3学习 → **[FIXED]** tag修复后EXP3恢复，长文档场景最优

### 已下载模型
- Qwen3-0.6B: ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B
- Qwen3-1.7B: ~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B（后续测试用这个）

## 待办（优先级排序）

1. ~~**最高优先：完成metadata tag修复与验证**~~ ✅ **已完成**
   - tag注入双路径（sampling_params + RequestTracker直接更新）
   - decode阶段tag更新（get_num_new_matched_tokens中）
   - Qwen3-1.7B验证：Hybrid -22%, AdaptiveHybrid -34% vs LRU
   - 详细见 `docs/progress/020-tag-pipeline-fix.md`

2. **用Qwen3-1.7B重跑全量benchmark**（部分完成）
   - long_doc_qa: 6种策略已验证 ✅
   - multi-round-chat: 3种策略已验证 ✅
   - 待做：更多策略 + 更高压力GPU配置 + prefetch/loading组合

3. **补充cached_tokens解析**
   - 当前benchmark输出cache_hit_rate=0但TTFT显示cache生效（174→54ms）
   - cached_tokens从streaming response解析需要进一步调试

4. **Phase D EXP3 Bandit完整验证**
   - AdaptiveHybrid的EXP3学习已恢复（长文档场景最优）
   - 可选：验证权重确实收敛到最优维度

5. **稀疏化/压缩方向**（沈茜琳）

## 关键文件索引

| 文件 | 内容 | 行数 |
|------|------|------|
| src/simulator/policy/eviction.py | 模拟器驱逐21种 | ~1900 |
| src/runtime/proj21_policy.py | 真实系统策略17+5+4 | ~1350 |
| src/runtime/proj21_connector.py | Proj21Connector | ~470 |
| src/runtime/proj21_serve_benchmark.py | 服务benchmark | ~540 |
| src/runtime/proj21_lmcache_bench.py | LMCache workload | ~240 |
| docs/eviction-strategy-plan.md | 驱逐策略设计计划书 | - |
| docs/analysis/hybrid-underperformance.md | 根因分析 | - |
| docs/plan/metadata-tag-fix.md | tag修复计划 | - |
| docs/handoff/common-mistakes.md | 易错点整理 | - |
