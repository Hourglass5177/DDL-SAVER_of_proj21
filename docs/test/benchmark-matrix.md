# proj21 全量Benchmark测试矩阵

日期：2026-06-23 | 状态：待执行

## 矩阵规模

```
8 驱逐策略 × 4 加载策略 × 4 场景 × 3 到达模式 = 384 组
```

单组预估耗时：模型加载(~50s) + benchmark(~60s) + 清理(~10s) ≈ 2分钟  
总预估耗时：384 × 2分钟 ≈ **12.8小时**（单GPU串行）

> 建议分批执行：先跑核心子集（加粗标记），再根据时间补充。

---

## 一、驱逐策略（8种）

| # | 策略 | CLI Key | 分类 | 核心机制 | 选择理由 |
|---|------|---------|------|---------|---------|
| 1 | **LRU** | `proj21-lru` | 基线 | 淘汰最久未访问块 | vLLM/LMCache默认策略，必要基线 |
| 2 | **Greedy** | `proj21-greedy` | 请求感知 | 三级优先级(finished→stale→LRU) | 已验证强基线(TTFT -30%) |
| 3 | **SharedAware** | `proj21-shared-aware` | 前缀感知 | 优先驱逐低ref_count块 | 共享前缀保护，已验证 -24% |
| 4 | **Hybrid** | `proj21-hybrid` | 多维度融合 | 8维加权打分(K=64采样) | 本队核心策略，-27% vs LRU |
| 5 | **AdaptiveHybrid** | `proj21-adaptive-hybrid` | 在线自适应 | EXP3 Bandit维度选择 | 赛题"自适应+ML"直接命中，-34% |
| 6 | **PhaseAware** | `proj21-phase-aware` | 生命周期 | 边界保护+三级(prefill/decode/finished) | prefill块保护，decode块优先淘汰 |
| 7 | **GDSF** | `proj21-gdsf` | 经典算法 | 最小堆+inflation+size感知 | **新增**：唯一堆结构+通胀机制，O(log N) |
| 8 | **LRU-2** | `proj21-lru-2` | 经典算法 | 倒数第2次访问时间戳 | **新增**：唯一多时间戳追踪，抗突发污染 |

### 未纳入矩阵的策略及原因

| 策略 | 原因 |
|------|------|
| LFU, FIFO | 已在扩展benchmark中测试，基线行为已知 |
| CLOCK, SIEVE | 已在扩展benchmark测试，与LRU差距不大 |
| PrefixChain | parent_chunk_hash元数据不可靠，已测表现差 |
| CompletionAware | 与Greedy过度相似（均使用request_phase） |
| FreqGuard | 与SharedAware+Greedy部分重叠 |
| CostAware | 与Hybrid的cost+size维度简化版重复 |
| Hyperbolic | 随机采样机制在Hybrid的K=64中已体现 |

---

## 二、加载策略（4种）

| # | 策略 | CLI Key | 分类 | 核心机制 | 选择理由 |
|---|------|---------|------|---------|---------|
| 1 | **AlwaysLoad** | `always-load` | 基线 | 始终接受所有缓存命中 | 必要基线 |
| 2 | **CostAwareLoad** | `cost-aware-load` | 成本决策 | load_cost vs recompute_cost比较 | 校准后成本模型应有差异化 |
| 3 | **HybridLoad** | `hybrid-load` | 多维度融合 | 5维加权(hit_ratio/cost/sharing/phase/pressure) | 已验证 -23% TTFT（压力场景） |
| 4 | **AdaptiveLoad** | `adaptive-load` | 在线自适应 | EG在线学习安全margin | **新增**：唯一学习型加载策略，与AdaptiveHybrid形成"双自适应" |

### 未纳入矩阵的加载策略及原因

| 策略 | 原因 |
|------|------|
| ThresholdLoad | 固定阈值过于简单 |
| CompletionAwareLoad | 应由驱逐策略处理已完成请求块 |
| EvictionAwareLoad | 在压力场景已验证(-8%)，但需更多驱逐事件收敛 |

---

## 三、测试场景（4种）

| # | 场景 | CLI Key | 核心压力机制 | Token规模 | 预期缓存行为 |
|---|------|---------|-------------|-----------|------------|
| 1 | **长文档QA** | `long-doc-qa` | 大共享前缀 + 多查询 | doc 1500-3000 | GPU缓存紧张，前缀跨请求复用 |
| 2 | **多轮对话** | `multi-round-chat` | 增长历史 + 多用户 | 系统prompt + 历史 2000-4000 | 早期历史被驱逐风险，变长命中 |
| 3 | **Agent工具调用** | `agent-tool-call` | 固定前缀 + 变长工具结果 | sys 1024 + tools 2048 + 结果128-512 | 小结果不加载、大结果加载的选择 |
| 4 | **Zipf压力** | `zipf_stress` | 极倾斜分布 + 冷访问冲刷热块 | hot 100块 + cold 4900块 | 缓存污染，LRU系统性缺陷暴露 |

> 注：Zipf压力场景的提示词生成使用CORPUS文本（cid=2,3,4交替），工作集大小通过 `--doc-tokens` 和 `--num-queries` 控制。

---

## 四、到达模式（3种）

| # | 模式 | CLI Key | 请求时序 | 模拟场景 | 选择理由 |
|---|------|---------|---------|---------|---------|
| 1 | **固定间隔** | `fixed` | 均匀0.1s间隔 | 稳定负载基线 | 必要基线 |
| 2 | **突发** | `burst` | 前30%同时+其余Poisson | 突发高峰 | 最大瞬时并发压力 |
| 3 | **突发-空闲** | `burst-idle` | 3轮突发(各4请求)+5s空闲 | 生产环境峰谷交替 | **新增**：最接近真实，测试空闲期策略行为 |

### 未纳入矩阵的到达模式

| 模式 | 原因 |
|------|------|
| Poisson | 与burst尾部行为相似 |
| all-at-once | burst的超集，过于极端 |

---

## 五、资源配置（固定参数）

| 参数 | 值 | 说明 |
|------|-----|------|
| GPU Memory Utilization | 0.55-0.60 | 资源受限配置，Qwen3-1.7B on 8GB |
| LMCache CPU Cache | 0.5-1.0 GB | 限制CPU缓存，创造驱逐压力 |
| max-model-len | 4096-6144 | 根据场景token规模调整 |
| max-tokens (output) | 16 | 最小输出以减少benchmark时间 |
| Concurrency | 2 | 适度并发，PCIe带宽竞争 |
| 文本源 | CORPUS | 真实文本，确定性格token IDs |
| 模型 | Qwen3-1.7B | 比赛默认模型 |
| serve模式 | vLLM 0.23.0 + enforce-eager | WSL2兼容 |

---

## 六、分批执行计划

### 第一批（核心，~5小时，144组）

- **驱逐**: LRU, Greedy, Hybrid, AdaptiveHybrid（4种）
- **加载**: AlwaysLoad, CostAwareLoad, HybridLoad（3种）
- **场景**: 全部4种
- **到达**: fixed, burst（2种）

产出：核心策略横评 + 加载策略价值验证

### 第二批（扩展驱逐，~5小时，144组）

- **驱逐**: SharedAware, PhaseAware, GDSF, LRU-2（4种）
- **加载**: AlwaysLoad, HybridLoad（2种）
- **场景**: 全部4种
- **到达**: fixed, burst（2种）

产出：完整8驱逐排名 + 新增策略差异化验证

### 第三批（扩展到达+加载，~3小时，96组）

- **驱逐**: Hybrid, AdaptiveHybrid（2种）
- **加载**: 全部4种
- **场景**: long-doc-qa, multi-round-chat（2种）
- **到达**: burst-idle（1种）

产出：突发-空闲模式验证 + AdaptiveLoad学习效果

---

## 七、预期产出

### 核心对比表

| 驱逐\加载 | AlwaysLoad | CostAwareLoad | HybridLoad | AdaptiveLoad |
|-----------|-----------|---------------|------------|-------------|
| LRU | TTFT/E2EL/HR | ... | ... | ... |
| Hybrid | ... | ... | ... | ... |
| ... | ... | ... | ... | ... |

### 按场景排名

每个场景下的最优驱逐+加载组合（按TTFT排序）

### 消融分析

- 仅驱逐 vs 仅加载 vs 驱逐+加载组合对比
- 每种到达模式的基线vs压力差异
- 成本模型校准前后的行为变化

### 比赛指标

- KV缓存命中率（含分层）
- 平均访问延迟
- 有效上下文长度扩展倍数
- 吞吐率提升幅度（vs LRU基线）
- CPU占用 + 内存消耗
