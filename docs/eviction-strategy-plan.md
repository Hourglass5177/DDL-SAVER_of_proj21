# KV Cache 驱逐策略设计与实现计划书

> **编写日期**：2026-06-21
> **负责队员**：高致远（驱逐策略设计与实现）
> **复核**：李金轩（架构把关）
> **文档定位**：阶段3 Phase 2设计文档，同时作为比赛设计方案文档的驱逐策略章节初稿。

---

## 一、我们要解决什么问题

### 1.1 从一个直观的例子说起

假设你在做一道很长的阅读理解题，手里拿着一根荧光笔。文章太长了，你不能把所有划过的句子都摆在桌上——桌面上只能放那么几张纸。你只能把最重要的几张留在手边，剩下的扔到抽屉里，再剩下的塞进书柜。

问题来了：你该扔掉哪张纸？

最简单的做法是"谁最久没看就扔谁"——这就是LRU，也是今天vLLM、SGLang、LMCache几乎所有推理框架的默认策略。LRU的优点是什么都不用想，缺点也很致命：它不认识"这张纸虽然很久没看但等会儿第二道题还要用"，也不理解"这张纸虽然刚看过但以后再也用不着了"。

我们的工作就是设计一套比LRU更聪明的"纸片管理策略"——在KV Cache的语境下，就是**比LRU更好的驱逐算法**。

### 1.2 赛题约束

根据proj21赛题要求，我们的驱逐策略必须满足：

1. **KV缓存感知**：理解KV Cache的特有访问模式——prefill块的共享特性、decode块的私有特性、prefix链的拓扑结构。
2. **自适应策略**：能根据模型结构（层数、头数）、序列长度和任务类型（对话/RAG/Agent）调整行为。
3. **透明集成**：不修改vLLM等推理框架的源码，只通过Connector接口获取元数据。
4. **性能可评估**：以KV缓存命中率、平均访问延迟、有效上下文长度扩展倍数和吞吐率提升幅度为核心指标。

### 1.3 评分维度对应

| 评分项 | 权重 | 我们的驱逐策略如何应对 |
|--------|------|----------------------|
| 性能提升 | 30% | 在RAG/Agent等高共享负载上，目标GPU命中率提升5-15个百分点 |
| 系统开销 | 20% | 每种策略追踪扫描开销、内存占用、决策延迟 |
| 通用性 | 20% | 18种策略覆盖经典/生产/领域专用三大类，支持5种trace场景 |
| 创新性 | 15% | HybridEviction多维度加权、PhaseAwareEviction、PinnedAware装饰器 |
| 工程质量 | 15% | 统一接口、单元测试覆盖、消融框架、可复现脚本 |

---

## 二、我们调研了什么

在动手写代码之前，我们用了一整天时间做了一次比较彻底的调研。范围覆盖三个层次：

### 2.1 论文层：40+篇学术文献

从2023年的H2O（NeurIPS）到2026年6月刚发布的Leyline（arXiv），我们跟踪了KV Cache驱逐方向的完整演进路径。几个关键发现：

- **LRU不是最差的，但也不是最好的**。RLT论文（2026）从理论上证明了LRU的竞争比为O(n)，而随机化驱逐可以做到O(log n)。
- **结构保护比打分公式更重要**。2026年一篇系统性的消融研究发现，如果不保护prompt边界，所有7种被测试的驱逐策略都会崩溃（F1 ≤ 0.064）。只要在每个边界保留10%的token，就能恢复69-90%的参考质量。
- **量化是驱逐的互补手段，不是替代方案**。RDKV（2026）把驱逐视为"0比特量化"，在统一率失真框架下联合优化两者。极端压缩（8x+）时混合策略（ARKV）占优。
- **自适应多队列设计是生产系统的共识方向**。UniCache（SIGMETRICS 2026）的type-specific队列、SAECache的在线学习权重、vLLM的ARC offloading，都在往"分区+自适应"的方向走。

### 2.2 系统层：5个生产级推理框架

| 框架 | 默认驱逐 | 进阶方案 | 值得借鉴的设计 |
|------|---------|---------|-------------|
| **vLLM** | LRU | ARC offloading、prefix hash chain | 两段查找（hash+free queue）、O(1)双向链表驱逐 |
| **SGLang** | Radix树LRU | 优先级驱逐（按请求优先级堆排序） | 叶子驱逐+ref_count保护、cache-aware调度、TTL pinning |
| **LMCache** | LRU（可配LFU/FIFO/MRU） | LRU-K + LFU混合 | 可配置策略切换、chunk粒度聚合 |
| **LightLLM** | 三级LRU | TokenAttention粒度 | L1/L2/L3分层LRU，L1/L2维护精确备份 |
| **NVIDIA Dynamo** | HiCache LRU | 优先级调度+tier感知路由 | TTL pinning带refresh-on-hit、层级感知路由 |

### 2.3 理论层：OS和存储系统的经典算法

操作系统和数据库系统在过去50年里积累了大量的缓存替换算法，其中很多思想可以直接迁移到KV Cache场景：

- **ARC**（IBM，2003）：自调节recency vs frequency平衡。已经在vLLM中使用。
- **LIRS**（2002）：区分低重用距离块（热）和高重用距离块（冷）。MySQL 8.0的生产选择。
- **2Q**（1994）：两个队列区分"一次性访问"和"重复访问"。在多样化负载上表现最稳定。
- **Hyperbolic Caching**（2017）：用极简的优先级公式+随机采样实现近最优驱逐。只需两行代码扩展成本感知。
- **GDSF**（1997—2000s）：唯一考虑"驱逐代价"的经典算法。代价=块大小=重算成本，正好对应KV Cache场景。
- **SIEVE**（2023）：比LRU更简单，但在一组大规模trace上击败了11种SOTA算法。

---

## 三、我们的策略体系

调研不是目的，只是手段。最终我们要交付的是一套**层次分明、相互可比较、有理论支撑**的驱逐策略集合。从目前的8种扩展到18种以上。

### 3.1 策略分类

我们把所有策略分为四个层次，从基础对照到领域创新：

```
第四层：组合与自适应
┌─────────────────────────────────────────────┐
│  HybridEviction(增强版)   PinnedAwareWrapper │
│  多维度融合决策           装饰器模式组合       │
└─────────────────────────────────────────────┘
第三层：领域专用增强
┌─────────────────────────────────────────────┐
│  PhaseAware    CostAware    FreqGuard        │
│  生命周期感知   迁移代价感知   缓存污染防护     │
└─────────────────────────────────────────────┘
第二层：生产级混合设计
┌─────────────────────────────────────────────┐
│  ARC      SLRU     CacheLib2Q    MQ          │
│  自适应    三段式    三段+提升     多优先级队列  │
└─────────────────────────────────────────────┘
第一层：经典算法基线
┌─────────────────────────────────────────────┐
│  LRU  LFU  FIFO  Greedy  CLOCK  Hyperbolic   │
│  SIEVE  GDSF  LRU-2                          │
└─────────────────────────────────────────────┘
第零层：前缀感知基线（已实现）
┌─────────────────────────────────────────────┐
│  SharedAware  CompletionAware  PrefixChain   │
│  共享度感知    请求完成感知       链拓扑感知    │
└─────────────────────────────────────────────┘
```

### 3.2 策略全览

| # | 策略名 | CLI Key | 来源 | 一句话核心思路 | 时间复杂度 |
|---|--------|---------|------|---------------|-----------|
| 0 | *LRU* | `lru` | 经典 | 淘汰最久未访问的块 | O(1) |
| 0 | *LFU* | `lfu` | 经典 | 淘汰访问次数最少的块 | O(n) |
| 0 | *FIFO* | `fifo` | 经典 | 淘汰最早进入的块 | O(1) |
| 0 | *Greedy* | `greedy` | 本队 | 优先淘汰已完成请求的块 | O(n) |
| 0 | *SharedAware* | `shared-aware` | 本队 | 保留高共享度的prefix块 | O(n) |
| 0 | *CompletionAware* | `completion-aware` | 本队 | 三级优先级：已完成→低频→LRU | O(n) |
| 0 | *PrefixChain* | `prefix-chain` | 本队 | 优先淘汰叶子节点，保护链完整性 | O(n²) |
| 0 | *Hybrid* | `hybrid` | 本队 | shared+completion+chain+recency加权 | O(n²) |
| 1 | **CLOCK** | `clock` | OS经典 | 环形链表+引用位，LRU的轻量近似 | O(1)均摊 |
| 2 | **SIEVE** | `sieve` | Yang 2023 | 单FIFO+visited标志，比LRU简单比LRU强 | O(1)均摊 |
| 3 | **Hyperbolic** | `hyperbolic` | Blankstein 2017 | 随机采样64块，淘汰priority最低的 | O(64) |
| 4 | **GDSF** | `gdsf` | Cao & Irani 1997 | 成本感知驱逐：小块+低频优先淘汰 | O(log n) |
| 5 | **LRU-2** | `lru-2` | O'Neil 1993 | 跟踪倒数第2次访问，过滤一次性块 | O(log n) |
| 6 | **ARC** | `arc` | IBM 2003 | 4链表自调节recency/frequency平衡 | O(1) |
| 7 | **SLRU** | `slru` | CacheLib | Hot/Warm/Cold三段提升式LRU | O(1) |
| 8 | **CacheLib2Q** | `cachelib-2q` | Meta CacheLib | Protected/Probation/Cold三段+精细提升规则 | O(1) |
| 9 | **MQ** | `mq` | Zhou 2001 | 多优先级LRU队列+过期降级 | O(1)均摊 |
| 10 | **PhaseAware** | `phase-aware` | 本队创新 | prefill块优先保留，decode块优先淘汰 | O(n) |
| 11 | **CostAware** | `cost-aware` | 本队（GDSF启发） | 用migration_cost_us()评估驱逐代价 | O(n) |
| 12 | **FreqGuard** | `freq-guard` | 本队（2Q启发） | access_count<阈值的一击即离块直接淘汰 | O(n) |
| 13 | **PinnedWrapper** | `pinned-*` | 本队创新 | 装饰器：跳过固定块，保护system prompt | O(n) |

*注：前8个（#0标记）为已实现策略，后13个为本次待实现策略。*

---

## 四、关键策略详解

### 4.1 CLOCK：LRU的平替，但我们为什么需要它？

LRU的问题不是效果不好，是它需要维护精确的访问顺序——这在真实推理框架里意味着每次block被读都要更新数据结构。在vLLM里这已经有O(1)实现了（双向链表），但在某些场景下（比如高并发、跨进程共享cache），维护精确LRU的成本会上升。

CLOCK用一个巧妙的绕路解决了这个问题：不追精确顺序，只用一个"引用位"（ref_bit）标记"最近被访问过"。驱逐时，一根手指针沿着环形队列往前走，遇到ref_bit=1的就改成0然后跳过，遇到ref_bit=0的就淘汰。这样做的均摊成本是O(1)，而且实际表现很接近LRU。

**在我们的场景里**：CLOCK的价值不是替代LRU（我们已经有O(1)的LRU实现了），而是作为一个"有状态策略"的参考实现——它是我们引入`on_access`钩子的最简单用例，为ARC、SIEVE等更复杂的策略铺路。

### 4.2 SIEVE：2023年最令人意外的发现

SIEVE是2023年发表的一篇论文，核心思想简单到让人怀疑："就一个FIFO队列加一个visited标志，真的能比LRU好？"答案是：在一组来自真实CDN和存储系统的追踪数据上，SIEVE击败了包括LRU、ARC、LIRS在内的11种SOTA算法。

它的工作方式像是一个极简版的CLOCK：一个FIFO队列，一个手指针。队列里的每个block有一个visited标志（被访问过就设为true）。手指针往前走：
- 遇到visited=false → 直接淘汰（这就是victim）
- 遇到visited=true → 改成false，继续走

SIEVE的绝妙之处在于它利用了一个经验事实：**大多数缓存污染来自"被访问过一次就再也没用过的块"**。这些块进入FIFO队列时visited=false，手指针很快会扫到它们并淘汰；而热块被反复访问，visited一直保持true，自然被保留。

**在我们的场景里**：SIEVE特别适合多轮对话场景——用户的第一轮query产生的decode块是典型的"一击即离"块，而共享的prompt prefix块会持续被后续轮次访问。

### 4.3 Hyperbolic Caching：用随机采样省掉全局扫描

大多数驱逐策略需要遍历整个tier来找出"最差"的候选。当tier有256个block时这还好，但如果扩展到1024个呢？或者如果有多个tier需要同时驱逐呢？

Hyperbolic Caching的思路很大胆：**不扫全部，只随机抽64个**。对抽到的64个block计算优先级 `priority = access_count / time_in_cache`，淘汰优先级最低的那个。这个看似偷懒的做法有一个数学保证：从n个样本中随机抽k个，k=64时选中"真最差"的置信度已经足够高（根据极值理论）。

而且这个框架的扩展性极好——想加入"驱逐代价"维度？只需要把公式改成 `priority = access_count / (time_in_cache * block_size)`。两行代码。

**在我们的场景里**：Hyperbolic特别适合做"轻量级baseline"——当GPU压力大、驱逐频率高时，O(64)的采样比O(n)的全局扫描更有实际意义。而且它天然适合模型并行场景（多个worker各自随机采样，不需要全局协调）。

### 4.4 ARC：会"自我调节"的缓存

ARC（Adaptive Replacement Cache）的设计哲学是：**缓存策略不应该预设recency重要还是frequency重要，而应该让数据自己说话**。

ARC维护了四个链表：

- **T1**：最近被访问过一次的块（recency阵营）
- **T2**：最近被访问过多次的块（frequency阵营）
- **B1**：T1的幽灵列表（记录"刚被淘汰出T1的块"）
- **B2**：T2的幽灵列表（记录"刚被淘汰出T2的块"）

关键机制是自适应参数`p`：当B1中命中（说明"我们淘汰recency块淘汰错了"），增加T1的容量；当B2中命中（说明"我们淘汰frequency块淘汰错了"），减少T1的容量。这个调节完全自动，不需要任何参数调优。

ARC已经在vLLM的offloading manager中使用，是生产验证最充分的自适应缓存算法。

**在我们的场景里**：ARC对RAG工作负载特别有价值——RAG的文档prefix块偏向frequency（多个query共享），而对话历史偏向recency（最近的对话最重要）。ARC不需要我们手动判断"这个trace偏recency还是偏frequency"，它会自适应。

### 4.5 本队创新：PhaseAware + CostAware + PinnedWrapper

#### PhaseAwareEviction

prefill阶段产生的块（prompt prefix）和decode阶段产生的块（output tokens）有不同的重用模式。Prefill块是"共享的"——不同的请求如果共享prefix就可以复用；decode块是"私有的"——只有一个请求需要它。

PhaseAware利用这个差异：使用`token_start`作为代理信号（低token_start更可能是prefill块），结合`finished_request_ids`（已完成请求的块可以安全淘汰），构建一个生命周期感知的驱逐优先级：
1. 第一优先淘汰：已完成请求的私有decode块
2. 第二优先淘汰：活跃请求的高token_start块
3. 保留：低token_start的prefix块（可能被其他请求共享）

创新点：不需要框架提供"这个块是prefill还是decode"的显式标签，通过已有的元数据推断。

#### CostAwareEviction

驱逐不是免费的。把一个block从GPU驱逐到CPU有显式的I/O代价（通过hierarchy.migration_cost_us()获取），将来如果需要重新加载这个block还要再付一遍代价。一个128 token的大块比一个16 token的小块迁移代价更高。

CostAware增加一个"驱逐代价"维度：大块、跨介质远距离迁移的块被设为更高的保留优先级。它天然偏向"驱逐小块"和"驱逐同介质迁移的块"。

创新点：把OS存储栈的"迁移代价感知"引入KV Cache驱逐。

#### PinnedAwareWrapper

这是一个**装饰器**（wrapper），不是一个新的驱逐策略。它包装任意基础策略（比如LRU、ARC、Hybrid），在基础策略返回的候选victim上增加一个检查：如果候选victim的`is_pinned`标志为True，就跳过它，找下一个候选。

为什么需要这个？System prompt是明确的"永久热数据"——每个请求都需要它，永远不应该被驱逐。但目前没有策略会保护它，因为`is_pinned`字段虽然存在但从未被设置过。

我们会同时给引擎增加设置pin的能力：在block创建时，如果该block覆盖了system prompt区域，就设置`is_pinned = True`。

创新点：装饰器模式使"固定保护"成为一个正交维度，可以和任意驱逐策略组合（pinned-lru、pinned-arc、pinned-hybrid等），避免了在每个策略内部重复实现pin逻辑。

---

## 五、自适应能力矩阵

赛题明确要求"迁移策略能根据模型结构、序列长度和任务类型自适应调整"。下表展示每种策略的适应能力：

| 策略 | 适应recency/frequency | 适应任务类型 | 适应模型结构 | 适应序列长度 | 无需参数调优 |
|------|---------------------|------------|------------|------------|------------|
| LRU | ✗ | ✗ | ✗ | ✗ | ✓ |
| LFU | ✗ | ✗ | ✗ | ✗ | ✓ |
| **CLOCK** | ✗ | ✗ | ✗ | ✗ | ✓ |
| **SIEVE** | △（visited=1提供轻量频率信号） | ✗ | ✗ | ✗ | ✓ |
| **Hyperbolic** | ✓（access_count/time双维度） | ✗ | ✗ | △（time_in_cache对长度敏感） | ✓ |
| **GDSF** | ✓（frequency/cost） | ✗ | △（cost依赖模型） | ✓（大小感知） | △ |
| **LRU-2** | ✓（过滤一次性块） | ✗ | ✗ | ✗ | ✓ |
| **ARC** | ✓✓（自调节p参数） | △（p自适应变化） | ✗ | ✗ | ✓ |
| **SLRU** | ✓（三段提升） | ✗ | ✗ | ✗ | ✗ |
| **CacheLib2Q** | ✓✓（精细提升规则） | ✗ | ✗ | ✗ | ✗ |
| **MQ** | ✓（优先级降级） | ✗ | ✗ | ✗ | ✗ |
| **PhaseAware** | ✗ | ✓✓（生命周期感知） | ✗ | ✓（长序列区分更明显） | ✓ |
| **CostAware** | ✗ | ✗ | ✓✓（cost依赖模型参数） | ✓（大小感知） | ✓ |
| **FreqGuard** | ✓（阈值过滤） | ✗ | ✗ | ✗ | ✓ |
| **Hybrid(增强)** | ✓✓（多维度权重） | ✓✓（可调节权重） | ✓（cost维度） | ✓（多维度交叉） | ✗ |

**最关键的三行**：
- **ARC**实现了最强的单策略自适应（内部自动调节），但只在recency/frequency维度。
- **HybridEviction(增强)**实现了最强的多维度覆盖，但需要手动调权重。
- **PhaseAware** + **CostAware** + **PinnedWrapper**是本队的创新增量，填补了"生命周期感知"和"硬件代价感知"两个空白。

---

## 六、HybridEviction增强

现有HybridEviction使用4个维度加权打分：shared(0.4) + completion(0.3) + chain(0.2) + recency(0.1)。本次增强新增4个维度：

| 新维度 | 评分函数 | 默认权重 | 设计理由 |
|--------|---------|---------|---------|
| `w_frequency` | `1.0 / (1.0 + access_count)` | 0.10 | 补充recency维度：高频块值得保留即使不最近 |
| `w_cost` | 归一化migration_cost_us | 0.05 | 引入硬件代价：大块和远距离迁移更贵 |
| `w_phase` | `1.0 if token_start > 阈值 else 0.0` | 0.05 | 生命周期感知：decode块优先淘汰 |
| `w_size` | `token_count / max_token_count_in_tier` | 0.10 | 碎片整理：小块优先淘汰释放连续空间 |

最终8维打分公式：`score = Σ(wi × Si)`，分数越高越该淘汰。所有权重自动归一化至和为1.0。

这个增强的HybridEviction本质上是把一个"策略选择问题"变成了"权重搜索问题"——通过消融实验找到最优权重组合，而不是手工选择一个策略。这让我们的实验结果可以讲一个更完整的故事。

---

## 七、实现路线图

### Phase 0：接口扩展（前置依赖，预计1小时）

改动4个文件，非破坏性变更：

1. `src/simulator/policy/base.py` — EvictionPolicy新增3个钩子方法（on_access/on_insert/on_evict，默认no-op）和select_victim新增current_step可选参数
2. `src/simulator/core/block.py` — KVBlock新增insert_step字段
3. `src/simulator/core/engine.py` — 在_access_block、_evict_from_gpu、_place_block中调用钩子，在_evict_if_needed中传递current_step

**验收**：现有8个策略的所有测试通过，无回归。

### Phase 1：经典算法（预计3-4小时）

实现5个策略：CLOCK → SIEVE → Hyperbolic → GDSF → LRU-2

从易到难：Hyperbolic（无状态）最简单，GDSF（优先队列+lazy删除）最复杂。

**验收**：每个策略5+个单元测试，通过CLI smoke测试。

### Phase 2：生产级设计（预计4-5小时）

实现4个策略：SLRU → CacheLib2Q → ARC → MQ

ARC是这组里最复杂的——4个链表的状态管理、p参数的自适应更新、幽灵列表的修剪。但也是调研中最受推崇的生产方案。

**验收**：ARC的幽灵命中率可观测，SLRU的三段比例正确。

### Phase 3：领域增强（预计2-3小时）

实现3个策略+1个装饰器：PhaseAware → CostAware → FreqGuard → PinnedAwareWrapper

**验收**：PinnedWrapper包装LRU后，固定块永不被淘汰。

### Phase 4：集成和测试（预计2-3小时）

- HybridEviction增强（新增4维度）
- 新指标（抖动检测、缓存污染、扫描开销）
- CLI注册表更新
- 消融框架更新
- 全部测试通过（预计100+个测试用例）

### 总预计时间：12-16小时

---

## 八、第三方内容声明

根据比赛要求，以下是本队实现的策略中引用或借鉴了已知算法的声明：

| 策略 | 来源算法 | 原始论文 | 许可证 | 本队增量贡献 |
|------|---------|---------|--------|------------|
| CLOCK | Second-Chance CLOCK | Corbato 1968 | 公共领域 | 适配KV Cache的三级存储驱逐场景，与vLLM Connector元数据对接 |
| SIEVE | SIEVE Cache | Yang et al., NSDI 2023 | 论文方法 | 首次应用于LLM KV Cache场景 |
| Hyperbolic | Hyperbolic Caching | Blankstein et al., NSDI 2017 | 论文方法 | 扩展了token-count成本维度 |
| GDSF | GreedyDual-Size-Frequency | Cao & Irani, SIGMETRICS 1997 | 论文方法 | cost函数适配为KV block重算代价 |
| LRU-2 | LRU-2 | O'Neil, SIGMOD 1993 | 论文方法 | K=2适配KV Cache的"二次访问即保留"语义 |
| ARC | Adaptive Replacement Cache | Megiddo & Modha, FAST 2003 | IBM专利（已授权开源实现） | 适配GPU三层存储场景，增加与MigrationPolicy的交互 |
| SLRU | Segmented LRU | Karedla 1994 | 公共领域 | Hot/Warm/Cold比例参考CacheLib，适配KV block粒度 |
| CacheLib2Q | CacheLib LRU-2Q | Meta CacheLib, Apache 2.0 | Apache 2.0 | 参考设计思路，独立实现，不使用CacheLib源码 |
| MQ | Multi-Queue | Zhou et al., ATC 2001 | 论文方法 | 队列数动态适配tier容量 |
| HybridEviction(增强) | 多维度组合 | — | — | **本队原创**：8维加权框架设计、权重归一化机制 |
| PhaseAwareEviction | — | — | — | **本队原创**：基于token_start的生命周期代理推断 |
| CostAwareEviction | — | — | — | **本队原创**：将hierarchy迁移代价引入驱逐决策 |
| PinnedAwareWrapper | — | — | — | **本队原创**：装饰器模式的正交维度组合 |

**重要说明**：本队在实现上述策略时，参考了原始论文的算法描述和公开的伪代码，但没有复制任何第三方源代码。所有实现均为本队在理解算法思想后的独立Python代码编写。策略使用的元数据（block_id、ref_count、access_count、chunk_hash、parent_chunk_hash、last_access_step、insert_step、token_count、request_id等）全部通过vLLM Connector接口可在真实系统中获取，不使用模拟器独有的"上帝视角"信息。

---

## 九、评估方案

### 9.1 实验矩阵

消融实验覆盖：
- **5种trace场景**：multi_turn_dialogue、rag_long_doc、agent_tool_call、zipf_stress、beam_search
- **18+种驱逐策略**：包括8种已有策略和全部新策略
- **3种加载策略**：fixed-chunk、adaptive-chunk、load-or-recompute
- **3种GPU配置**：tight (32块)、moderate (128块)、spacious (512块)

最大实验组合：5 × 18 × 3 × 3 = 810组（可选择性运行）

### 9.2 核心指标

| 指标 | 比赛对应 | 说明 |
|------|---------|------|
| GPU命中率 | 性能提升 | 最重要的指标，越高越好 |
| 平均访问延迟(μs) | 性能提升 | GPU=1μs, CPU=20μs, NVMe=200μs |
| 迁移次数(上/下) | 系统开销 | 迁移越少开销越低 |
| 抖动事件数 | 系统开销 | 刚淘汰又重载的次数 |
| 缓存污染率 | 系统开销 | access_count=1就被淘汰的比例 |
| 策略扫描开销 | 系统开销 | 每次驱逐扫描的block数 |
| 有效上下文扩展 | 性能提升 | GPU驻留利用率 |
| 幽灵命中率 | 创新性 | ARC/LIRS特有指标 |

### 9.3 对比基线

- **纵向对比**：每种新策略 vs LRU基线（vLLM/LMCache的默认策略）
- **横向对比**：新策略之间的相互比较（ARC vs Hyperbolic vs Hybrid）
- **消融对比**：仅驱逐 vs 仅加载 vs 驱逐+加载组合

---

## 十、接口设计原则

在实施之前，我们明确几条设计原则，确保所有策略能统一接入现有的模拟器和未来的真实Connector：

1. **单一职责**：EvictionPolicy只回答"该淘汰谁"这一个问题。加载决策由LoadingPolicy回答，放置决策由PlacementPolicy回答。三个正交维度不交叉。

2. **最小元数据依赖**：所有策略使用的信息必须能通过vLLM的Connector接口获取。具体来说就是：block的ref_count（来自vLLM的block引用计数）、access_count（来自访问追踪）、chunk_hash/parent_chunk_hash（来自vLLM的prefix hash chain）、request状态（来自引擎的active/finished集合）。

3. **默认no-op钩子**：on_access、on_insert、on_evict三个生命周期钩子在基类中默认是no-op。只有需要状态追踪的策略（ARC、CLOCK、SIEVE、SLRU等）才覆盖它们。无状态策略（LRU、Hyperbolic、PhaseAware等）不受影响。

4. **单victim接口**：select_victim返回一个block_id，不返回列表。引擎的while循环负责多次调用直到GPU有空位。这样的设计让引擎保持对驱逐过程的控制权（可以在每次淘汰之间检查状态），也简化了策略实现。

5. **状态自包含**：每个策略实例独立维护自己的状态（OrderedDict、heap、ref_bits等），不修改tier或block的内部结构。唯一的例外是KVBlock.insert_step（新增的通用字段，所有策略都可以读取）。

---

## 十一、风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| ARC的p参数在负载突变时震荡 | 命中率波动 | 实现阻尼更新：`p += delta × (1 − |delta| / capacity)` |
| LIRS的栈修剪实现bug | 策略行为异常 | 先实现简化版（热/冷二分），验证后再做完整LIRS |
| GDSF的优先队列stale entry积累 | 内存和CPU浪费 | stale超过50%时触发懒惰重建（rebuild_heap） |
| PinnedWrapper全固定导致无限循环 | 引擎卡死 | 检测所有block都是pinned时返回None，引擎跳过驱逐 |
| 有状态策略在多worker场景不一致 | 真实系统不匹配 | 在文档中标注"单worker假设"，未来增加状态同步机制 |

---

## 十二、附录：策略速查表

```
                     ┌─────────────┬──────────────┬──────────────┬──────────────┐
                     │  无状态      │  轻量状态     │  中度状态     │  重度状态     │
┌────────────────────┼─────────────┼──────────────┼──────────────┼──────────────┤
│  经典基线          │ LRU         │ CLOCK        │ LRU-2        │ GDSF         │
│                    │ LFU         │ SIEVE        │              │              │
│                    │ FIFO        │ Hyperbolic   │              │              │
├────────────────────┼─────────────┼──────────────┼──────────────┼──────────────┤
│  生产级设计        │             │ SLRU         │ CacheLib2Q   │ ARC          │
│                    │             │              │              │ MQ           │
├────────────────────┼─────────────┼──────────────┼──────────────┼──────────────┤
│  本队创新          │ PhaseAware  │ FreqGuard    │ CostAware    │ Hybrid(增强)  │
│                    │             │ PinnedWrapper│              │              │
├────────────────────┼─────────────┼──────────────┼──────────────┼──────────────┤
│  前缀感知(已完成)   │ SharedAware │ CompletionAware│           │ PrefixChain  │
│                    │ Greedy      │              │              │              │
└────────────────────┴─────────────┴──────────────┴──────────────┴──────────────┘
```

---

> **下一节**：计划审批后进入Phase 0接口扩展实现。
> **相关文档**：`docs/development-plan.md`（总体路线）、`docs/design.md`（架构设计）、`docs/progress/013-eviction-strategies.md`（已完成的驱逐策略记录）、`docs/references/References.md`（参考文献清单）。
