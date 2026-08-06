# Workload / Policy 协作接口

本文是workload/trace生成与策略、回放、headroom分析之间的稳定交接协议。当前主线由
`experiments.workload_generation`直接生产策略可辨识workload；sql仍可按相同合同贡献真实场景，
但不再是策略改革继续推进的前置依赖。

详细字段定义仍以[策略回放合同](policy-replay-contract.md)为准；动态Go/No-Go只看
[当前状态](current-status.md)。本文不替代这两份文档。

## 1. 所有权边界

### workload侧负责

- workload场景、请求编排、arrival、trace生成器及其测试；
- 生成后的trace和manifest，不能只提交生成器；
- model、revision、tokenizer、block geometry、资源配置和完整benchmark argv；
- RAG、对话、Agent、多租户、冷热竞争、概念漂移、Agent模型路由等场景语义；
- 多模型场景中每次请求的模型namespace、路由顺序、是否共享物理缓存预算及切回语义；
- 正式原生A/B使用的同输入、同资源和同到达率条件。

### policy侧负责

- `PolicyAccessEvent`、`EvictionContext`、`ReplayFeedback`及策略状态事务；
- LRU、bounded/full oracle headroom分析和LRU carry-forward；
- 候选选择、在线学习、成本代理及策略Fast门；
- 保证策略不读取phase、scenario、tenant、未来标签或generator内部对象。

### 共同冻结

- trace身份、请求顺序、arrival、容量、block tokens和KV-group geometry；
- model/revision/tokenizer与`--workload-gpu-blocks`；
- 连续prefix、普通物理命中、上下文扩展、goodput和吞吐的口径；
- calibration、heldout和native performance的角色。

候选commit变化本身不会使LRU失效。LRU实现、可见语义、输入、容量和环境资格未变时，策略侧直接
继承已闭合baseline，不要求sql重复生成或重复运行。

## 2. 两级输入接口

### 2.1 快速headroom筛选：policy-workload lookup-hash JSONL

这是低成本、analysis-only接口，用来判断一个workload是否值得开发新策略。当前固定套件可一次生成：

```bash
python -m experiments.workload_generation --output-dir OUTPUT
```

每个固定点只写`requests.lookup-hash.jsonl`、`manifest.json`和`quality.json`；根目录另写
`suite.json`。单点可使用`--point POINT_ID`，`--list`列出固定点。每行表示一个请求，最少
字段如下：

| 字段 | 含义 | 要求 |
|---|---|---|
| `timestamp` | 稳定请求顺序 | 可排序；相同输入必须稳定 |
| `request_id` | 请求关联 | 非空且请求行唯一 |
| `chunk_size` | 每个prompt chunk的token数 | 正整数 |
| `prompt_tokens` | prompt token总数 | 非负；兼容入口也接受`seq_len` |
| `chunk_hashes` | 顺序chunk身份 | 至少覆盖`prompt_tokens // chunk_size`项 |

可选字段`phase`、`scenario`、`tenant_id`只作结果分组。适配器只读取prompt对应的hash，忽略尾部
decode hash。该hash身份只证明同一合成trace内的复用，不能冒充正式tokenizer、真实KV内容或native
命中。

运行命令：

```bash
python -m experiments.policy_replay headroom-audit-lmcache \
  --trace TRACE.jsonl \
  --capacity-blocks CAPACITY \
  --output HEADROOM.json
```

该命令一次生成LRU、严格64物理候选窗口bounded Belady、prefix定向future control和
full-resident Belady摘要，不生成大型decision trace。相同trace和容量上的后续策略Signal必须读取
`HEADROOM.json`中的LRU，不得重跑。prefix control先淘汰无未来需求项，再优先淘汰更深prefix位置，
只作future-aware贪心结构控制，不是连续prefix数学上界。

正式workload bundle优先使用自带manifest的质量入口：

```bash
python -m experiments.policy_replay workload-quality \
  --trace TRACE.jsonl --manifest MANIFEST.json --output QUALITY.json
```

当前chain-survival Signal入口为：

```bash
python -m experiments.policy_replay chain-survival-signal-lmcache \
  --trace TRACE.jsonl \
  --capacity-blocks CAPACITY \
  --baseline-headroom HEADROOM.json \
  --output SIGNAL.json \
  --policy-id ghost-chain-survival-evidence-gated-takeover.v1
```

这个入口仍是逻辑Signal，不提供原生、goodput或吞吐资格。净值只能另用
`chain-survival-net-fast`和冻结外部成本画像形成明确标记的逻辑代理。

### 2.2 正式策略与原生资格：canonical工件

候选进入原生固定点时，直接从同一parent-chain IR物化既有canonical合同，不维护第二套场景逻辑：

```bash
python -m experiments.workload_generation \
  --format canonical \
  --point multi-tenant-abrupt-recall \
  --model-path MODEL_PATH \
  --request-rate 3 \
  --output-dir OUTPUT
```

canonical bundle使用真实runtime tokenizer生成prompt并记录逐请求token长度和此前同parent-chain请求的
最长公共prefix。IR中的`timestamp`只表示稳定顺序；`--request-rate`按请求序号生成毫秒offset，因此
`0,1,2...`不会被误解释为1 ms arrival。生成的`requests.jsonl`和`manifest.json`可直接交给
`run_competition_metrics.py --trace-path`；runner会用实际模型tokenizer重新核对长度与LCP。

正式结果继续闭合：

- `saver.policy-workload-canonical.v1`请求与manifest；
- model/revision/tokenizer、arrival、request order、block/KV geometry、容量和运行环境；
- 原生A/B所需的`--workload-gpu-blocks`和相同资源配置。

canonical SAVER结果中的`physical_prefix_reuse`只接受完整payload且实际GPU load完成的
`cpu_primary`/`ssd_promotion`请求级事件，并与同请求的GPU-local APC连续prefix合并。catalog、文件数、
策略事件或scatter不能代替物理连续命中。vLLM请求级`cached_tokens`包含GPU-local和external总prefix；
桥接器只减去已闭合的external完整逻辑位置得到GPU-local部分，并用该偏移把load-batch位置还原到完整
请求prefix。任一计数、位置或KV group无法闭合时该指标为`N/A`。

Fast阶段不要另造一套hash或schema。正式authority需要的身份字段沿用现有manifest和bundle lock；
策略侧不得要求sql把未来reuse、oracle next-use或策略结果预写进access stream。

`native-tier-pressure-recall`是按名称选择的native-only两层压力点，不属于冻结8点suite，且
`--point all`不会生成它。它保持原3904-token请求几何，但每阶段轮转5个240-block prefix，使共享
工作集1,200 blocks同时超过GPU 727和GPU+CPU 1,182；只用于一次预登记原生Fast，不产生新的suite
authority或heldout角色。

`native-tier-weighted-recall`继承相同几何和容量，只把每阶段顺序固定为
`A A B B A A C C A A D D E E B B`。它同样只能按名称生成且不进入冻结suite，用来保留两层
replacement/Ghost压力的同时增加GPU-local请求；旧round-robin失败工件不因新点而重跑或改写。

## 3. 两阶段workload交付：校准点与适应性套件

sql侧不应只交付一条多租户漂移trace。多租户`A/B → C/D → A/B`只是当前最便宜、最容易证伪策略
结构的**校准点**，不是SAVER“全方位适应性”的全部证据。为避免恢复大矩阵工作流，交付分两阶段：

### 3.1 第一阶段：一个策略可辨识的校准点

先交付一个同时具有高压力、高复用、冷热竞争、多租户、突变和recall的混合trace。它只用于回答：

- 严格64物理候选窗口内是否有明显headroom；
- 在线策略在最可能获益的场景中能否显著超过LRU；
- shift后需要多少请求完成适应，旧热点返回时能否召回。

校准点通过后才运行一个预登记策略固定点；未通过时优先修正workload可辨识性，不扫策略参数。

### 3.2 第二阶段：紧凑的全场景适应性套件

候选在校准点同时通过连续prefix和成本门后，再交付5–8个代表性固定点。每类只保留一个主配置，
不做scenario × capacity × arrival × seed笛卡尔积：

| 场景 | 主要证明目标 | 期望行为 |
|---|---|---|
| 低压力、稳定长prefix | LRU旁路和低资源开销 | 与LRU基本持平，不为学习强行分叉 |
| 高压力、稳定热点/Zipf冷热竞争 | 资源越紧张收益越明显 | 连续prefix和有效上下文显著提高 |
| 多租户突变`A/B → C/D → A/B` | 快速适应与旧热点recall | shift可追踪、recall不从零开始 |
| 渐进热点迁移 | 非人工切段式概念漂移 | 平滑跟踪，不长期滞后 |
| RAG长文档复用 | 长连续prefix和上下文扩展 | 保护可复用文档prefix而非scatter |
| 多轮对话/增长prefix | prefix持续增长和局部复用 | 保留有效祖先，避免尾部污染 |
| Agent工具调用与prefix分支 | system/tool共享prefix及分叉 | 兼顾共享祖先和活跃分支 |
| Agent同对话模型切换 | 模型路由、切回恢复和跨namespace竞争 | 不产生跨模型伪命中，切回后快速恢复 |

“全方位适应性”不要求候选在每条trace都超过LRU：低压应基本持平，中压不得明显退化；高压且oracle
证明有决策空间时应显著获益；突变、渐变和recall阶段应表现出可测量的适应速度。

当前`saver.policy-workload-suite.v1`已经冻结8个固定点：

- `low-stable-long-prefix`；
- `high-stable-hot-cold`；
- 唯一校准点`multi-tenant-abrupt-recall`；
- `gradual-drift`；
- `rag-long-doc`；
- `conversation-growing-prefix`；
- `agent-tool-branch`；
- `agent-model-switch`。

全部场景来自同一content parent-chain IR。廉价lookup hash和候选后真实tokenizer canonical文本不得
分别维护场景逻辑；不同parent chain或namespace不会生成相同prefix identity。

### 3.3 Agent同对话模型切换合同

建议至少覆盖`模型A → 模型B → 模型A`、`A ↔ B`频繁路由，以及“小模型高频、大模型低频但重建
昂贵”三种模式。它们测试的是共享资源下的保留和召回，不是让不同模型直接复用KV。

- 模型权重、revision、tokenizer、LoRA/adapter或KV geometry不同，默认属于不同namespace；相同
  prompt也不得记为跨模型物理命中。
- `model_id`、路由phase和“下一模型”只能用于事后分析；policy只接收正确namespace下的opaque
  content identity、当前候选、压力和已完成反馈。
- 必须明确A/B是否真实竞争同一CPU/SSD预算。若当前部署是一进程一模型且缓存完全隔离，单实例
  replacement replay不能冒充跨模型竞争；该场景应留到多实例共享预算的原生编排。
- 当前canonical production replay仍冻结单一KV geometry。analysis-only chain-survival runner允许在
  KV-group数相同且workload显式声明共享byte pool时比较不同模型block bytes，窗口仍按物理块数有界、
  释放量按bytes核对；这不自动放宽生产或原生合同。不同KV-group或没有真实共享池时仍按geometry
  分开筛选。
- 重点报告分模型连续prefix、切回首请求恢复量、switch后的适应请求数、namespace间有价值驱逐、
  有效上下文扩展和总体/分模型吞吐。

## 4. Workload进入策略Fast前的质量门

“缓存塞满”不等于“策略有优化空间”。新负载至少同时满足：

1. **资源紧张**：活动工作集略大于可用缓存，replacement持续发生；不要把工作集放大到任何策略都
   无法保留复用内容的程度。
2. **可复用长prefix**：存在真实重复prefix，连续命中能转化为有效上下文扩展。
3. **冷热竞争**：热点与一次性/冷内容争夺同一有限容量，LRU存在可能犯错的选择。
4. **多租户竞争**：至少两个独立请求族共享容量，避免单一顺序扫描代表全部高压场景。
5. **概念漂移与recall**：包含`A/B → C/D → A/B`或等价的热点迁移、适应和旧热点召回。
6. **高到达压力**：原生阶段保持高arrival和GPU计算饱和，通过收紧可用KV容量增加缓存需求；不要
   主动降低GPU计算利用率来制造“高压”。
7. **64窗口可行动空间**：bounded oracle相对LRU必须有明确连续prefix增益；只有full oracle很高而
   bounded接近LRU时，不值得开发受限replacement策略。
8. **有效反馈密度**：同时报告eviction、victim回访、首个prefix缺口和scatter。大量scatter不能
   冒充有效上下文扩展反馈，但可作为未来chain demand的因果学习信号。

便宜筛选顺序固定为：

```text
生成一次trace
  -> 一次headroom summary（LRU + bounded + full）
  -> 检查容量压力、64窗口空间和反馈密度
  -> 不合格：丢弃或重构workload
  -> 合格：只跑一个预登记策略固定点
  -> 策略有明显收益后再补低压LRU guardrail和成本Fast
  -> 最后才申请heldout与原生上下文扩展/吞吐A/B
```

当前反例是默认RAG点：full连续prefix为82.4855%，但bounded只有3.125%，且7,801次replacement仅有
15次首缺口反馈；它只证明全局空间存在，不能验证在线策略适应性。

当前通过的结构参考点为48请求、两租户、每请求240个共享prefix blocks加4个唯一query blocks，
三段`learn(A/B) → shift(C/D) → recall(A/B)`，每段活动prefix工作集480 blocks、容量455。它的
bounded连续prefix headroom为10.271516%，并产生10,560次victim回访。sql正式场景可以改变内容和
规模，但应保留“高压力、高复用、冷热竞争、突变、recall和64窗口可行动”这些性质。

## 5. 策略不可见字段与未来信息

以下内容可保存在trace/manifest中用于事后分析，但不得进入policy对象、特征或状态：

- `request_id`原值、tenant、scenario、phase、model路由标签和预设pressure标签；
- expected reuse、reuse source、未来请求长度和next-use；
- oracle victim、未来命中、heldout标签或generator内部类别；
- 物理allocator block ID。

策略只接收已经到达的逻辑content、稳定请求内位置、容量压力、当前有界候选和成功反馈。匿名
`chain_generation`只能用于事务闭合，不能解析为场景类别。

## 6. 已解决的旧协作问题与继续保留的提醒

- 旧`origin/sql@b7001a4`只有五类生成器且没有生成工件；当前主线没有合并其无共同祖先的改动，而是
  在`experiments/workload_generation/`独立实现并冻结8点suite。
- 多租户冷热竞争、A→B→A突变/recall、渐变漂移和Agent同对话模型切换现均有独立固定点，不再等待
  sql交付。单一trace不需要同时塞入所有机制；suite负责覆盖面，每点保持可解释。
- 模型切换点明确A/B namespace隔离、共享容量按bytes裁决和A→B→A切回；不能只改`model_id`标签就
  声称发生跨模型缓存竞争。
- 旧`zipf_stress`的chain hash身份歧义不得复活。当前IR用稳定content与parent chain分离表达复用。
- analysis合成hash仍不等于真实tokenizer身份；正式性能trace必须补齐model、revision、tokenizer、
  arrival和geometry manifest。

## 7. 每次交付给policy侧的最小清单

### 早期workload筛选

- [ ] 生成器代码及场景说明；
- [ ] 实际生成的LMCache JSONL或明确、可复现的生成命令；
- [ ] 请求数、prompt blocks、unique blocks、复用率和活动工作集；
- [ ] 建议容量及其理由；
- [ ] 多租户、冷热竞争、漂移和recall是否实际存在；
- [ ] 明确该trace是校准、低压guardrail、适应性验证还是heldout；
- [ ] policy侧可直接运行一次`headroom-audit-lmcache`所需的完整输入。

### 适应性小套件

- [ ] 低压稳定、高压稳定、突变、渐变、RAG、对话和Agent分支中至少覆盖5类；
- [ ] 每类一个固定主配置，不提交无必要的seed/rate/capacity矩阵；
- [ ] 模型切换场景明确namespace、模型路由、共享资源边界和切回行为；
- [ ] 各场景给出预期复用结构和主要指标，但不把未来标签写入policy输入；
- [ ] heldout在候选通过校准质量门和成本门前保持未运行。

### 正式calibration/native候选

- [ ] canonical trace及manifest；
- [ ] access stream、access manifest和analysis-only oracle sidecar；
- [ ] benchmark bundle lock；
- [ ] 完整argv、model/revision/tokenizer、arrival和资源配置；
- [ ] 多模型时逐请求namespace以及各模型revision/tokenizer/KV geometry；
- [ ] 是否共享CPU/SSD容量、按blocks还是bytes裁决，以及跨进程编排方式；
- [ ] `--workload-gpu-blocks`、CPU/SSD容量和KV geometry；
- [ ] 零错误、输出正确及物理命中counter来源；
- [ ] calibration/heldout/native角色明确，未提前混用。

## 8. 合并与结果表述

双方合并时先核对接口和工件，不比较generator内部类或策略内部状态：

1. trace、arrival、geometry、容量和指标口径是否一致；
2. 旧LRU是否仍可carry forward；
3. phase/scenario/tenant是否只在分析侧；
4. candidate是否严格保持64物理候选窗口和无未来泄漏；
5. 多模型namespace是否隔离、是否杜绝跨模型伪命中、共享容量是否与生产一致；
6. 逻辑Signal、成本代理、native上下文扩展和goodput是否分开表述。

逻辑回放可以证明策略选择有潜力，但不得写成原生有效上下文倍数、吞吐、TTFT/E2E或真实GPU-ready
命中。只有候选同时严格提高连续prefix和净节省，才可申请heldout；最终优先级仍是有效上下文扩展
倍数、吞吐、缓存命中率，最后才是平均访问延迟和策略开销。
