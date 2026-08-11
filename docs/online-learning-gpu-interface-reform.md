# DDL-SAVER 在线学习策略现状、历史经验与 GPU 接口结构改革备忘录

> 更新时间：2026-08-12  
> 用途：供主对话回顾历史、审计现状并规划下一轮策略层结构改革。  
> 范围：在线学习 victim/admission、GPU–CPU–SSD 三级迁移控制边界、last-copy 与 chain 的组合方式，以及下一步可验证方向。

## 一、执行摘要

当前系统并不是由一个在线学习器统一控制 GPU、CPU 和 SSD，而是由三层机制共同完成：

1. **vLLM 负责物理所有权和基础 GPU APC/LRU**：allocator、ref count、GPU slot、free queue 和普通 GPU victim 仍由 vLLM 掌管。
2. **last-copy、backing-aware placement 和 source-slot exchange 负责确定性放置**：凡是涉及唯一副本、完整 KV group、promotion 事务和 CPU/SSD 槽交换的动作，优先用可证明正确的结构规则处理。
3. **chain 在线学习器只处理剩余的模糊动作空间**：目前主要是 CPU primary 高压力下，最老 64 个候选窗口中的 backing-safe 完整 KV group victim 排序，以及很窄的 first-overflow residual admission。

这一架构已经证明两点：

- 确定性 last-copy 规则能带来很大的联合存活容量收益。在固定六 root、双 barrier 的工作集场景中，候选达到至少 `378/132 = 2.8636×` 的可复用 working-set 下界。
- 在公平恢复 vLLM GPU APC 后，chain 仍能在 last-copy 处理完确定动作后稳定增加 `336` 个连续 prefix tokens，即 `+3.2967 pp`，同时吞吐不退化。

但它也暴露了当前最重要的结构限制：

> **在线学习器没有获得足够早、足够完整的 GPU 决策接口。现有 GPU admission 通常发生在 GPU slot 已分配、native victim 已删除之后；此时学习器即使判断 incoming 不值得缓存，也无法挽回已经被逐出的热点。现有 victim hook 又缺少完整的 incoming、resident、lower-tier 副本和合法 keep/demote/drop 动作集合。**

因此，下一轮若要继续扩大在线学习的掌控范围，重点不应是增加更多公式或调权重，而应是结构性前移 GPU 接口：

```text
allocation/native eviction 之前
        ↓
同时提供 incoming、resident candidates、CPU/SSD 副本状态和迁移成本
        ↓
last-copy / ref / protected / transaction 先裁剪合法动作
        ↓
chain 或新的 fast/slow learner 只评价剩余 keep / demote / drop / bypass
        ↓
vLLM allocator 执行，terminal closure 再反馈在线学习器
```

这能扩大在线学习真正可行动的信息与时序边界，同时继续保留 vLLM 的 allocator/ref count 所有权和 DDL-SAVER 的 last-copy、三级迁移及在线适应性特色。

---

## 二、当前在线学习策略的真实结构

### 2.1 策略身份与目标

当前公开在线策略是：

```text
ghost-chain-survival-evidence-gated-takeover.v1
```

它不是完整 FTRL-Proximal，也不是语义分类器。它学习的是：

- 一个请求链中的逻辑 KV content 位于什么位置；
- 该链或 cohort 的内容过去是否被真实复用；
- 某个 content 被真实驱逐后，是否很快以 Ghost recall 的方式重新出现；
- 在当前压力下，已经积累的 regret 证据是否足以让学习器替代 LRU。

### 2.2 请求级事务反馈

当前学习闭环按请求 generation 工作：

```text
request begin
    ↓
冻结本请求可用的 takeover evidence
    ↓
观察完整 KV content、逻辑位置和物理 group 数
    ↓
真实 selected → applied eviction 后登记 Ghost
    ↓
后续完整 CPU/SSD load ready 后确认 reuse / Ghost recall
    ↓
clean request finish 才提交学习
    ↓
abort / rollback 丢弃本次未提交反馈
```

这条事务语义非常重要。历史上曾出现过请求中途读取 live gate 的实现，使后一请求在前一请求 clean finish 前使用了变化中的证据。修正为 request-begin snapshot 后，旧的部分“优势”消失，证明中途改变同一请求的 placement 语义是不可靠的。

### 2.3 fast/slow 两时间尺度

当前 chain 使用两条 EWMA：

- fast：`α = 0.5`，快速适应热点突变；
- slow：`α = 0.125`，保留稳定复用趋势；
- 综合 heat：`fast + slow/4`。

Ghost takeover evidence 同样使用 fast/slow 组合：

```text
(fast recalled + slow recalled/4)
---------------------------------
(fast evicted + slow evicted/4)
```

只有 evidence 至少达到 `1/64`，且 CPU pressure 高于 `0.2`，学习器才接管；否则硬退回 LRU。

### 2.4 候选范围与排序语义

当前选择只检查物理 LRU 最老的 64 个候选：

- 按逻辑 content 合并完整 KV group；
- 排除 ref、protected、inflight 和不完整 group；
- deferred backing 模式下先排除不能安全驱逐的内容；
- last-copy/source-slot 已给出确定答案的动作先完成；
- chain 只排序剩余候选。

排序倾向驱逐：

1. cohort heat 更低的内容；
2. 同 heat 下请求链位置更深的内容。

其动机是尽量保留浅层、可形成更长连续 prefix 的请求链前部。

### 2.5 状态上限

当前核心状态是有界的：

- content metadata：4096；
- Ghost：1024；
- cohort：256；
- candidate window：64。

这使在线热路径不扫描 resident 全集，也不会把策略变成重型全局控制器。

---

## 三、当前三级迁移控制矩阵

| 链路或动作 | 当前控制者 | 在线 chain 的实际权力 |
|---|---|---|
| GPU APC admission | vLLM native 为主 | production 当前没有 custom GPU hook；chain基本不控制 |
| GPU APC victim | vLLM native LRU/free queue | chain当前不选择普通GPU victim |
| GPU → CPU store | DDL-SAVER admission/frontier + vLLM transfer | chain只有很窄的 residual admission影响，普通store主要不是chain评分 |
| CPU victim | last-copy/source-slot/安全过滤后由chain或LRU排序 | **当前chain的主战场** |
| CPU → SSD backing | eager/deferred backing、reuse升级、urgent backing | chain可间接影响哪些CPU内容需要backing，但不是统一SSD placement learner |
| SSD victim | last-copy、physical-completion recency、SSD LRU | chain目前不普遍排序SSD victim |
| SSD → CPU promotion | promotion/shared flight/source-slot exchange | chain不能推翻exact事务；仅ordinary safe retry存在极窄residual |
| CPU → GPU external load | DDL-SAVER manager + vLLM worker | chain可间接决定源是否存活，但不控制DMA分块和GPU slot |
| SSD → GPU | 没有直接生产路径 | 必须先经过CPU primary/staging |
| GPU → SSD | 没有直接路径 | 经CPU和deferred backing完成 |
| 活跃上下文超过GPU容量 | active-KV数据面 | 由CPU source + GPU scratch逐层执行，不是chain学习动作 |

因此，当前更准确的描述是：

> 数据层已经能执行三级迁移和超 GPU 容量 active-KV；last-copy 负责确定性所有权；chain 主要通过 CPU victim 影响内容未来是在 CPU 命中、SSD promotion，还是彻底miss。它还不是完整的三级自适应 placement controller。

---

## 四、GPU admission 与 victim 的区别，以及现有接口为何不足

### 4.1 Admission

Admission 回答：**新产生的 KV 是否应进入长期可复用的 GPU APC？**

```text
incoming KV
   ├─ admit：发布进GPU APC，未来可复用
   └─ bypass：不作为长期GPU缓存保留
```

它适合阻止一次性扫描或低价值内容污染缓存。

### 4.2 Victim

Victim 回答：**GPU 空间不足时，应该驱逐哪个旧 resident KV？**

```text
GPU cache full
    ↓
resident A / B / C 中选择一个或一组victim
```

Victim 直接决定当前物理 resident，因此通常比 post-allocation admission 更能影响命中率。

### 4.3 当前时序缺陷

当前 vLLM 接口常见时序是：

```text
allocate GPU slots
    ↓
native victim eviction
    ↓
计算/写入incoming KV
    ↓
admission决定是否发布APC
```

这意味着 admission 即使判断 incoming 没价值，也只能不发布其 APC hash，不能：

- 回收已为incoming分配的本次slot；
- 恢复已经被删除的旧热点；
- 把incoming与某个resident做真正的价值比较；
- 选择demote到CPU/SSD而不是drop；
- 保护连续prefix浅层块。

所以当前 post-allocation admission 对本轮物理替换的收益上限接近零。

### 4.4 Victim候选可达性不足

历史审查表明，GPU victim hook理论上曾有最多约67 blocks、1072 prefix tokens的缺口可追回，但真实hook中：

- 学习器通常只看到最老的有限窗口；
- 需要保护的热A/B和真正适合替换的冷E/F不一定同时可见；
- incoming尚未进入free queue，无法形成完整二选一；
- lower-tier是否有副本没有以完整动作状态提供；
- Ghost反馈常在本轮pressure结束后才提交。

因此学习器可能知道“A/B值得留”，但拿不到正确的冷victim，也无法执行GPU→CPU demote。

### 4.5 必须进行的GPU接口结构改革

下一代接口应位于**allocation/native eviction之前**，并一次提供：

```text
Incoming:
  logical content / chain position / complete group

Resident candidates:
  candidate-local recency / frequency / chain heat

Tier ownership:
  GPU / CPU / SSD 是否有完整副本
  是否唯一副本
  是否正在load/store/promotion

Action cost:
  CPU/SSD load EWMA
  demote写入成本
  queue pressure
  可延长的连续prefix tokens

Legal actions:
  keep / bypass / GPU→CPU / CPU→SSD / safe drop
```

接口输出应是**动作计划**，而不只是victim ID：

```text
PlacementDecision {
    incoming_action: admit | bypass,
    resident_actions: [keep | demote_cpu | demote_ssd | drop],
    selected_groups: complete logical KV groups,
}
```

vLLM仍负责：

- 验证ref/protected；
- 执行allocator和slot生命周期；
- 维护ref count；
- actual selected→applied terminal closure。

DDL-SAVER负责：

- lower-tier副本与last-copy语义；
- 合法动作集合；
- residual在线排序；
- demote/promotion事务；
- terminal feedback。

这样既扩大了在线学习掌控的信息和时序边界，又不复制整套scheduler/allocator。

---

## 五、历史上做过哪些接近“多维特征在线权重”的尝试

### 5.1 Ghost + FTRL 多信号学习

早期版本实现过接近目标的Ghost/FTRL系统，曾包含：

- 真实block属性；
- 访问与复用频率；
- 请求位置和浅层保护；
- finished状态；
- eviction后的Ghost regret；
- 多轮step-driven更新；
- 动态eviction评分。

但历史实现暴露过多项基础闭环问题：

- scheduler和worker持有不同Ghost状态；
- content key解析不一致，Ghost无法匹配；
- soft eviction与actual eviction混淆；
- 反馈没有等到完整load和clean finish；
- 压力不足时学习器虽更新但没有真实动作；
- benchmark把即时重复或错误grain当成跨barrier survival；
- GPU hook发生在物理决策之后。

修复后确实曾观察到Ghost更新和命中，但没有在正确、公平的原生A/B上证明复杂多权重系统优于更简单的结构规则。当前chain是对这段历史的收敛：保留Ghost regret、请求链、fast/slow适应和证据接管，删除难以归因的专家轮换和大规模热路径状态。

### 5.2 Clean-request frequency placement

历史上曾按clean distinct-request frequency同时排序CPU和SSD victim：

- 旧phase聚合口径下prefix增加5632 tokens；
- 吞吐几乎不变；
- 修正first-root跨barrier口径后只增加3136 tokens；
- 比预设目标少960 tokens，严格No-Go。

失败点很有启发性：同频率的两个family由LRU解平局，导致更老但评分仍需要的family被逐出。说明frequency有价值，却不足以独立处理：

- family切换；
- recency；
- Ghost regret；
- chain position；
- future recurrent revisit。

这正是“需要多特征”的证据，但不是简单加权一定成功的证明。

### 5.3 Evidence-ranked tier exchange

也试过让chain heat参与CPU/SSD exchange和promotion victim。修正request-begin snapshot后，旧优势消失：候选短期保住最近family，却破坏了之后的rerecall。说明：

- 在线学习必须使用请求级冻结证据；
- 不能让同一请求执行过程中live权重改变placement语义；
- 短期heat与跨phase survival不是同一目标。

### 5.4 GPU hook系列

历史上实现过：

- GPU APC admission/victim hook；
- admission/victim解耦；
- selected→applied反馈；
- 完整KV group保护；
- native GPU victim预先demote；
- chain evidence引导GPU选择；
- request-finish restore shadow。

最终均从活跃production退役。主要原因不是“在线学习无潜力”，而是接口时序、候选可达性和lower-tier动作信息不足。

### 5.5 SSD victim与三级动态动作

SSD侧试过：

- chain position/recency victim；
- promotion完成后提交SSD recency；
- promotion lease驱动SSD victim；
- promotion后消费SSD副本；
- duplicate-first；
- reciprocal CPU/SSD victim；
- direct SSD→GPU staging；
- last-copy-aware SSD admission和source-slot exchange。

结果表明，确定性结构规则远胜泛化学习接管：

- physical-completion recency曾带来`+352 tokens / +6.67%`，吞吐近似不变；
- backing-aware victim曾相对前一候选增加1088 tokens，fallback降为0；
- last-copy/source-slot形成当前最大的联合容量收益；
- promotion后消费SSD副本曾导致prefix下降14.31%；
- promotion lease驱动SSD victim曾下降5.74%并产生fallback；
- reciprocal victim实际可行动pair不足，prefix也明显下降；
- direct SSD→GPU只带来小prefix增量，却增加重复SSD读、fallback和约1 GiB RSS。

结论是：SSD victim首先是副本所有权和事务问题，其次才是热度排序问题。

---

## 六、七个评价维度应如何分类

用户提出的七个维度都重要，但不能平等进入一个线性加权公式。

| 维度 | 推荐角色 |
|---|---|
| 最近是否访问 | 可学习价值特征 |
| 历史复用频率 | 可学习价值特征 |
| 请求链位置 | 可学习价值特征 |
| 是否属于连续前缀浅层 | 可学习的非线性链段价值 |
| CPU/SSD是否已有副本 | 合法动作条件 + 恢复成本特征 |
| 驱逐后能否快速恢复 | 动态action cost，而非静态热度 |
| 是否唯一副本 | last-copy硬约束，不参与权重投票 |

### 6.1 为什么唯一副本不能只是一个高权重feature

简单线性评分可能出现：

```text
很久没访问       -3
频率低           -2
位置深           -2
SSD唯一副本      +4
--------------------
总分             -3  → 仍被驱逐
```

这会破坏联合有效容量。唯一副本应直接删除非法drop动作，而不是给一个“较高但可被抵消”的分数。

### 6.2 连续prefix不是逐block可加价值

若一个请求缓存了block 0、2、3、4，却缺block 1，那么2、3、4对连续prefix可能没有用户可见价值。浅层块价值取决于：

- 前面是否完整；
- 后面有多少连续存活块；
- 同一parent链未来是否复访。

因此学习目标应是**驱逐某个完整group会损失多少边际连续prefix tokens**，而不是每个block独立加权。

### 6.3 应学习动作效用，而不是单一victim分数

同一content可能有不同合法动作：

```text
GPU keep
GPU → CPU demote
GPU safe drop
CPU keep
CPU → SSD demote
SSD safe drop
```

更合理的形式是：

```text
Q(content, action, tier_state)
```

而不是：

```text
victim_score(content)
```

---

## 七、推荐的下一代在线策略架构

### 7.1 总体原则

继续保留：

```text
last-copy deterministic base
        ↓
residual online learning
```

不要恢复旧的庞大FTRL专家系统，而应构建一个**受约束、动作感知、两时间尺度的在线学习器**。

### 7.2 第一层：确定性合法动作生成

先处理：

- ref/protected；
- 完整KV group；
- last-copy；
- CPU/SSD完整副本；
- in-flight load/store；
- promotion/source-slot事务；
- GPU scratch和active request所有权。

输出每个content的合法动作集合，而不是立刻选victim。

### 7.3 第二层：residual action utility

价值特征建议包括：

- LRU recency；
- clean distinct-request frequency；
- Ghost recall regret；
- chain position；
- cohort fast/slow heat；
- 驱逐后预计损失的连续prefix tokens；
- 当前压力阶段或working-set变化速度。

成本特征建议包括：

- CPU load EWMA；
- SSD load/store EWMA；
- demote bytes；
- queue pressure；
- 目标tier机会成本；
- 已有副本带来的恢复成本差。

概念形式可以是：

```text
content_value
  = fast_weights · value_features
  + slow_weights · value_features / 4

action_utility
  = expected_saved_contiguous_prefix
  - measured_migration_cost
  - target_tier_opportunity_cost
```

不应马上固定具体公式；先让动作接口和terminal反馈闭合，再在一个固定点上比较简单的两时间尺度权重与当前chain。

### 7.4 第三层：terminal反馈

只在以下真实终态更新：

- selected→applied eviction；
- 完整CPU/SSD→GPU load完成；
- Ghost recall；
- promotion/source-slot transaction提交；
- clean request finish。

建议优化目标不只是reuse二值，而是：

```text
实际保住或恢复的连续prefix tokens
− GPU/CPU/SSD迁移时间
− 额外SSD读写成本
```

### 7.5 保留低压和低证据退路

- 低压力继续使用LRU；
- Ghost证据不足继续使用LRU；
- deterministic规则已给出唯一答案时不调用学习器；
- residual候选密度不足时不进行复杂评分；
- 不通过随机探索制造线上缓存退化。

---

## 八、预期收益与现实上限

### 8.1 可能获得收益的场景

最有希望的是：

- 活跃working set严格超过GPU；
- CPU/SSD容量也紧张；
- 多个conversation/agent branch反复切换；
- clean feedback发生在下一轮pressure之前；
- 有稳定的parent-chain浅层前缀；
- lower tier存在可安全demote/drop的多个模糊候选。

收益可能体现为：

- 更长连续prefix；
- 更高GPU-local hit；
- 更少CPU/SSD recovery；
- 更大的可复用working set；
- 在允许TTFT略有代价时，提高高压力长上下文的完成能力和总吞吐。

### 8.2 不应预期的结果

- 不应预期所有workload全面胜过vLLM；
- GPU可容纳全部活跃前缀时，学习器几乎没有动作空间；
- last-copy已经拿走最确定、最大的结构收益，学习器更可能带来增量改善；
- SSD victim优化可能提高命中却增加I/O，不能只看hit rate；
- 在线反馈太晚的单次切换场景不适合证明适应性。

### 8.3 当前证据给出的合理预期

- 仅CPU residual chain已稳定提供`+3.2967 pp`连续prefix；
- clean-frequency单信号曾提供明显但未达到目标的first-root增益；
- 说明多信号学习有潜力修复同频率tie和family切换；
- 但如果GPU接口仍在native eviction之后，增加特征不会增加物理收益。

所以优先级应是：

```text
先扩展GPU动作时序和信息边界
    > 再增加在线学习特征
    > 最后才讨论复杂权重算法
```

---

## 九、建议的最小实施路线

### 阶段A：只读结构审计与接口原型

1. 找到vLLM allocation/native victim发生前的最小接点。
2. 不复制scheduler或allocator，只暴露一次candidate-local callback。
3. 输入仅限最老有限窗口、incoming group和lower-tier副本摘要。
4. 输出keep/demote/drop/bypass action plan。
5. vLLM执行并回传actual applied。

阶段A只验证：

- hook时序确实早于native eviction；
- incoming和resident可同时比较；
- CPU/SSD副本状态在决策时可用；
- 不改ref count和allocator所有权；
- current native LRU可作为默认返回。

### 阶段B：确定性base接入

先只接：

- unique-copy veto；
- GPU victim已有CPU/SSD副本时的safe demote/drop；
- 完整group；
- last-copy/source-slot事务优先级。

这一阶段不接新学习器，先证明动作空间和数据面正确。

### 阶段C：chain residual扩展

把现有chain的fast/slow heat、position和Ghost evidence接到新GPU residual候选，但不新增权重系统。先验证：

- 高压力时存在非零selected→applied差异；
- feedback发生在后续scored revisit之前；
- GPU-local/连续prefix严格提高；
- CPU/SSD I/O没有抵消收益。

### 阶段D：多特征动作学习

只有阶段C证明GPU residual有真实收益，才增加：

- clean frequency；
- measured restore cost；
- prefix marginal value；
- fast/slow在线权重。

避免一开始恢复复杂FTRL和大规模专家系统。

---

## 十、原生验证建议

下一轮验证必须使用能制造真实GPU replacement压力且具有在线因果窗口的固定点：

```text
learn / recurrent access
        ↓ clean feedback
cold pressure，working set > GPU
        ↓ GPU victim动作
再次访问learn family
        ↓ scored first-root recall
再次pressure/revisit
        ↓ 验证在线适应而非一次性预知
```

必须避免历史坑：

- GPU容量大于两个活跃prefix，导致CPU/策略没有动作；
- 同phase即时重复掩盖跨barrier miss；
- 不平衡warmup让部分root天然更容易进入SSD；
- 用总hit rate掩盖first-root连续prefix；
- active-streamed tokens冒充ordinary GPU hit；
- 失败请求制造虚假吞吐；
- chain反馈发生在全部评分请求之后；
- 只看策略事件而不核对完整payload真实GPU load。

建议单点指标顺序：

1. 代表性请求与同边界GPU reference逐字一致；
2. 有效上下文/可复用working set；
3. first-root连续prefix和GPU-local hit；
4. total-token/request throughput；
5. TTFT/E2E mean和P95；
6. CPU/SSD读写、RSS和GPU峰值。

固定A/B必须保持：

- 同模型与dtype；
- 同trace与arrival；
- 同GPU/CPU/SSD字节预算；
- 同geometry；
- 同last-copy规则；
- 唯一变量为native LRU residual与online residual learner。

---

## 十一、给主对话的关键结论

1. **不是没有试过多维在线学习。** Ghost/FTRL、frequency、chain position、GPU hook、SSD victim和tier exchange均有历史尝试。
2. **旧复杂策略失败不能简单归因于算法。** 很多失败来自错误的GPU时序、候选不可达、反馈未闭合、请求中途读取live状态和benchmark grain错误。
3. **当前chain是历史收敛结果。** 它保留Ghost regret、fast/slow适应、链位置和证据接管，删除了难以归因的复杂专家系统。
4. **last-copy不能被学习器覆盖。** 唯一副本、ref、完整group和promotion事务是合法动作边界，不是普通feature。
5. **下一步首先要改GPU接口，而不是先加权重。** 决策必须前移到allocation/native victim之前，同时提供incoming、resident和lower-tier副本信息。
6. **学习对象应从block victim分数升级为action utility。** 评价keep、demote、drop和bypass，而不是只给block排热度。
7. **先用现有chain验证新GPU residual动作，再增加多特征权重。** 这样可以区分收益来自接口改革还是公式复杂化。
8. **项目特色应继续保持。** 最有竞争力的叙事是：last-copy提供确定性三级所有权，chain提供在线适应，active-KV提供低GPU资源下的有效上下文扩展；三者组合而非彼此替代。

最终推荐的架构口号可以凝练为：

> **Deterministic ownership first, online residual learning second：在vLLM物理生命周期内，把GPU决策前移为tier-aware keep/demote/drop，再用Ghost驱动的fast/slow在线学习只解决没有确定答案的剩余动作。**
