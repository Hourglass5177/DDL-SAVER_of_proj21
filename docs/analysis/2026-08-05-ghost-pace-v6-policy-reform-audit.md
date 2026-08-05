# Ghost-PACE v6–v12策略改革、实现与Fast审计

> 日期：2026-08-05。v6实现起点为`gzy@525b9542aa5da4862f1458ae3c13bb6b70703fdc`、clean
> checkpoint为`0b12bd6e2a14b6b2ee117f9a87fffa34206a11fa`；最终v12 clean checkpoint为
> `b9ed45b3e85df87fc10fc140acb9a01cbe999a58`。本文按时间保留v6–v12审计、实现和唯一固定点裁决。
> 纯LRU、Belady和cost全部继承冻结authority，没有重跑；没有Candidate repeat、heldout、
> 原生A/B、goodput、容量搜索或完整矩阵。

## 1. 结论先行

最终裁决是：v12普通与连续prefix均与LRU逐字相同，冻结净代理为`-2.791262 s`，因此v12及
整条Ghost-PACE渐进路线 **Fast No-Go**；禁止v13式修补，转入结构级candidate-local排序审计。
详细最终证据见第24节。

本报告最初预登记的v6双专家真实责任混合也已完成实现和最便宜全量证伪，结论为 **Fast No-Go**。
两段式target成功修复了`trace-00202`的局部错杀，但全局连续prefix相对冻结LRU只增加
`1,312 tokens / +0.066732 pp`，低于`+0.25 pp`门；净节省仅`+1.854228 s`，低LRU
`14.919809 s`。total-wall P95为LRU的`1.180624x`、fallback为0，所以不是3x速度
guardrail击败，而是信号泛化与热路径净收益同时不足。

算法上，v6的`+3,888`普通命中中有`2,576`是首断点之后的散点；全部`+1,312`连续
增益只来自`multi_tenant`，分布于shift/adapt各`+656`，cold/learn/recall及其余五场景均为0。
这说明精确责任解决了“如何学”的正确性，但静态frontier/reuse组成的`chain_value`仍没有直接
表达“哪个块会导致未来连续prefix首断点”。v6不repeat、不调权重、不扩Ghost，不进入
Candidate/heldout/native。

以下是实现前预登记的方向，作为历史设计依据保留。它不是“给LRU再加一个分数”，而是让
两个可独立复核的策略各自产生完整victim proposal：

1. `recency`专家只按当前窗口LRU顺序给出方案，负责短期生存保险；
2. `chain_value`专家只按已观测prefix-frontier、确认reuse及稳定tie-break给出方案，负责资源
   受限时的连续链价值。

高压时由两专家权重和常数状态的确定性加权轮转选择其中一个真实方案；低压仍允许直接走
`recency`。只有两专家方案不同、实际选中方案成功删除、且被另一方案保留的逻辑块，才进入精确
Ghost责任表。该块后来成为请求首断点时，只惩罚实际选择它的专家；两专家共识victim没有可辨识
反事实，不更新专家权重。公开名称仍是**“Ghost引导的负熵正则乘法权重更新”**，不能称为已经
证明的完整FTRL-Proximal、LeCaR或CACHEUS。

本轮同时纠正两项原计划：

- v5已经在每次有效反馈更新后执行`fast_share=0.04`、`slow_share=0.005`的先验混合；v6不能
  宣传为“新增fixed-share”。真正新增的是可归责的专家proposal，以及在已观测pressure episode
  切换经干净chain finish确认后，只重置目标regime的fast memory、保留slow memory。
- 第一版不做三个专家。CACHEUS报告早期多于两个专家时显著变差，原因是proposal重叠会污染
  学习；当前`reuse_density`与`prefix_frontier`也明显重叠，应合并为一个`chain_value`专家。

责任sketch也暂不采纳。Count-Min/TinyLFU式结构适合近似近期频率，但碰撞和陈旧记录可能把一次
首断点错误归给从未主张该victim的专家，无法满足当前事务/fail-closed责任合同。第一版先把512项
精确Ghost从“记录全部eviction”缩成“只记录可行动的专家分歧”，再测覆盖；没有证据前不扩大到
4096/8192，也不把近似频率结构冒充责任账本。

## 2. 当前调用链与状态所有权

### 2.1 原生生产路径

```text
vLLM CachePolicy / primary manager
  -> SAVERAdvisoryCachePolicy.evict
     -> ref==0、非protected、LRU顺序的max(64, 4*n)物理窗口
     -> SAVERPolicyCoordinator.rank_eviction_candidates
        -> PACEEvictionEngine.select_victims
           -> 只形成pending proposal
     -> CachePolicy实际删除selected物理key
     -> SAVERPolicyCoordinator.record_eviction
        -> PACEEvictionEngine.record_eviction
           -> 成功删除后才提交逻辑Ghost
  -> 后续真实ready access
     -> PrefixBreakOutcomeTracker以完整KV groups判断true/false/unknown
     -> PACEEvictionEngine.on_access暂存chain credit
  -> finish_request
     -> finish_feedback_chain事务提交
     -> PressureAdaptiveExpertWeights更新并重编译17个pressure bins
```

任何fallback、未实际删除的proposal、resource skip、失败insert、unknown或“很久没回来”都不是
正反馈。`decision_cpu_ns`仍是`perf_counter_ns`测得的选择墙钟elapsed，不是进程CPU时间。

### 2.2 逻辑回放路径

```text
access event -> GhostPACEPolicy.on_access
  -> replay按access重建resident和固定候选窗口
  -> GhostPACEPolicy.select_victims形成pending projection
  -> runner应用logical decision
  -> on_feedback(evict)成功后才写Ghost
  -> on_feedback(hit/miss_insert)成功后才写history并消费Ghost
  -> finish_chain在请求边界事务提交learner update
```

回放与生产共享`pace_learner.py`的评分、权重、Ghost和chain primitive，但adapter各自负责把合法
可观测输入规范化。逻辑回放没有生产active request的`shared_prefix_degree/dependent_count/
is_complete`，这些字段必须保持未观测，不能伪造为0或用场景标签补齐。

### 2.3 状态所有权

| 状态 | 唯一所有者 | 当前用途与边界 |
|---|---|---|
| resident LRU顺序、ref、protected、实际删除 | vLLM CachePolicy/primary manager | 决定安全候选；策略不可改ref或物理slot |
| access/reuse、token位置、已完成dependent、resident/pressure摘要 | scheduler单owner的`SAVERPolicyCoordinator` | 只给当前窗口候选；缺失为`None` |
| prefix首断点descriptor/outcome | `PrefixBreakOutcomeTracker` | 可内部使用请求key，但只向策略交opaque generation和三态结果 |
| fast/slow低高压权重、17档compiled bank | `PACEEvictionEngine/PressureAdaptiveExpertWeights` | 常数规模，v6为`recency/chain_value`双专家 |
| pending victim proposal | `PACEEvictionEngine` | 下一decision前未应用即丢弃；成功删除才commit |
| 精确Ghost | `PACEGhostTracker` | 最多512项；v6只在成功删除后记录可行动专家分歧 |
| chain credit | `PACEChainCreditLedger` | 最多4096个opaque generation；unknown/rollback/cap异常整链abort |
| replay access history | `GhostPACEPolicy` | 最多65,536个过去访问摘要；不能扩展候选窗口 |
| store/load/backing learner | `SAVERPolicyEngine/SAVERAdmissionPolicy` | 不参与当前victim排序，本轮不修改 |
| payload、allocator、SSD、promotion、async flight | vLLM/SAVER数据面 | 明确不在本轮策略权限内 |

## 3. 历史尝试、证据与禁止复活边界

| 方案 | 已有证据 | 失败/暂缓原因 | 可继承经验 | 禁止复活部分 |
|---|---|---|---|---|
| LRU | 冻结canonical continuous `59.443359%`、净代理`+16.774036 s` | 只表达短期性，压力/迁移下无价值学习 | 安全窗口、确定性tie-break、保险专家 | 不把LRU微调包装成创新；未改LRU不重复跑 |
| 历史`saver` | 初赛Ghost闭环和跨情境适应性 | 八维Python热路径重；victim与action learner分裂；历史FTRL命名过度 | 真实eviction→recall、scheduler clock、事务反馈 | 不称完整FTRL-Proximal；不恢复随机无界探索 |
| 精确SIEVE | Stage 1已有full和window-local实现 | 初轮收益弱；FIFO hand/visited语义与固定LRU窗口不一致 | 极轻状态、scan/churn思路 | 禁止恢复命中`move_to_end`的伪SIEVE；不读窗口外hand状态 |
| TinyLFU/W-TinyLFU | 论文与Caffeine证明近期频率准入对skew/scan有价值 | 本质是admission，会改变缓存人口；不是责任账本 | 未来可借鉴有界、衰减的近期频率估计 | 不把纯victim频率或责任sketch称为标准W-TinyLFU |
| LHD/value/prefix density | Stage 1已修复score解释、orphan和连续span | reuse horizon/驻留时间代理不稳；浮点和Python常数高 | 单位空间的连续prefix价值、动作成本分账 | 不把沉没store成本当保留价值；不把散点hit当连续收益 |
| 旧ARC full/bounded | 暴露full-resident和窗口隐藏状态问题 | full扫描重；旧bounded读取窗口外T1/T2状态 | Ghost历史只能改变未来参数；反馈须事务化 | 禁止full-resident扫描和窗口外对象直接决定victim |
| ARC-LRU v2 | bounded continuous仅`+0.0326 pp`，净节省低LRU `6.682%` | 双门No-Go | 64窗口、事件级proposal/commit、source重建 | 不追加seed/rate/8192，不绕过No-Go |
| Ghost-PACE v1 | continuous `+0.251465 pp`，P95 `2.041x` | 净节省低LRU `48.378986 s` | Ghost、压力bank、在线适应方向 | 不复活浮点多字典热路径 |
| v2 | 普通`+13,072`，continuous `-992` | frontier在长上下文中过早归零；散点收益污染主目标 | feedback编译、整数tier、单扫窗口 | 不恢复旧frontier尺度 |
| v3 | continuous `+3,440 / +0.174967 pp` | 低于门槛，净节省低`7.196160 s` | 长上下文frontier修复有效但不足 | 不继续调同一位置tier |
| v4 | target 51424通过；full continuous `+3,920 / +0.199382 pp` | 70%普通增量仍是散点，净节省低`5.544790 s` | true/false/unknown与censor合同 | 不用局部target替代全局双门 |
| v5 | 普通`+10,640`，continuous `-608`，P95仅`1.186639x` | chain合并仍用模糊贡献blame；true过稀，shift/multi-tenant集中退化 | 匿名chain事务、fast/slow路由、速度已可接受 | 不复活v1–v5固定点或用false散点补主目标 |
| v6 | 普通`+3,888`，continuous `+1,312 / +0.066732 pp`，P95 `1.180624x` | 连续增益低于门且只来自multi-tenant；净节省低LRU `14.919809 s` | 双真实proposal、精确责任、事务漂移都已正确闭合 | 不调权重、扩Ghost、repeat或用局部target冒充全局收益 |
| Belady | bounded ordinary `60.607096%` | 使用未来，只是oracle | headroom与regret定位 | next-use/future fanout绝不进在线输入 |

Stage 0/1、ARC-LRU v2及LRU/v2 bounded/full/Belady校准全部冻结，不重做。

## 4. v5失败的最小可复核靶点

本轮在云端只流式读取已有SHA闭合access与LRU/v4/v5 decision trace，重建三个resident集合和
请求级连续prefix；没有调用policy、没有生成decision。480个请求中，v5相对LRU最差的只有三个
同型请求，各损失`1,312` tokens：

| 请求 | phase/scenario（仅事后切片） | LRU/v4 continuous | v5 continuous | 差值 |
|---|---|---:|---:|---:|
| `trace-00202` | shift/RAG | `2,720` | `1,408` | `-1,312` |
| `trace-00266` | shift/multi_tenant | `2,704` | `1,392` | `-1,312` |
| `trace-00268` | shift/multi_tenant | `2,704` | `1,392` | `-1,312` |

后二者逐字解释multi-tenant总退化`-2,624`。最早、也最便宜的固定靶点是`trace-00202`：

- v5在event `51439`、decision `19620`从64窗口index `48`淘汰逻辑块
  `chain-sha256-v1:72a50d...c5090`；该块`access_count=8`，上次访问event `51032`；
- 它仅361个events后在event `51800`、token `1408`成为首断点，后续连续prefix损失`1,312`；
- 同一v5窗口LRU头块上次访问为event `48902`，下一次访问直到event `71686`。这说明当前混合分数
  会让累计reuse/prefix tier压过真正的短期生存价值；
- LRU和v4在event `51800`均命中，v5 miss。v4曾在51424修掉同一个块的早期错杀，v5只是在
  15个events后重新淘汰它，说明chain事务本身没有解决责任与选择问题。

该派生诊断尚未形成独立manifest，只绑定已有access/decision SHA并用于设计规划；未来target
driver必须输出紧凑JSON、命令、输入SHA和自身manifest后，才可升级为候选资格工件。

## 5. 按影响排序的瓶颈

### P0：从责任不闭合收窄为目标信号不闭合

`pace_expert_blame`只是被选victim的三项加权贡献占比，不是“哪个专家独立提出了这个victim”。
因此一次true recall会同时惩罚多个没有做过独立选择的feature；两项高度相关feature还会重复
分摊责任。v5修好了反馈事务，却没有可辨识的反事实，这是一号瓶颈。

v6已用两个真实proposal和一热loss修复该责任缺陷，但Fast表明更深一层的瓶颈是**责任正确
不等于信号可预测**。`chain_value`的静态frontier与累计reuse能避免一个局部错杀，却没有在
六类场景中广泛提高未来连续prefix。当前P0因此改为：下一信号必须直接近似已观测链的
边际连续覆盖损失，不能再把“位置深/历史热”当成未来连续复用的代用。

### P1：信号质量与适应速度

- `recency`能直接区分event 51439的361-event短期复用与20,247-event远期复用；
- `prefix_frontier`最贴近一次首断点可解锁的后缀长度，但静态位置先验不能预测何时复用；
- 累计`access/reuse_count`没有近期衰减，shift后会保留旧热度；
- miss EWMA只适合判断“何时切换/更激进”，不能判断“哪个块会复用”；occupancy在满缓存替换时
  基本恒为1；
- production的dependent/shared/completion可能有价值，但逻辑回放未观测，不能用来解释Fast；
- v4 ledger的48,564次eviction只有932次recall、13次true、919次false；47,120次Ghost overflow，
  最终实际update 436次。v5又把false从fast切断，稀疏true不足以快速修正shift。

五阶段与六场景只能在policy运行结束后作外部分层，不能作为在线输入。v5相对LRU的连续prefix
增量与可支持的解释如下；这些是定位证据，不是隔离因果：

| 切片 | continuous Δ | 对信号的含义 |
|---|---:|---|
| cold | `+128` | 几乎没有有效反馈时主要靠prior和recency；不能声称learner已有优势 |
| learn | `+992` | 已确认近期reuse与chain位置开始有信息，但正反馈仍稀疏 |
| shift | `-2,944` | 累计reuse和旧fast状态陈旧；pressure变化适合触发记忆边界，不适合直接预测victim |
| adapt | `+480` | 在线状态能恢复但速度不足；支持保留slow、重置目标fast而非全量清空 |
| recall | `+736` | 跨episode慢记忆有价值；不应在每次漂移时丢弃全部学习 |
| agent | `0` | 分支复用下当前三feature没有已证连续收益；未来step graph属于不可用未来信息 |
| code-scan | `0` | scan/churn可能适合SIEVE或衰减频率，但当前无正收益证据 |
| cold-hot-migration | `+1,536` | pressure分层与近期复用有帮助，是在线适应性的主要现有正证据 |
| conversation | `+384` | 链位置有弱正证据，仍需recency约束复用时机 |
| multi-tenant | `-2,624` | 旧热度/跨租户干扰最严重；tenant标签不可进入policy，应靠近期性和责任反馈自行适应 |
| RAG | `+96` | 总体近零且含`trace-00202 -1,312`反例；静态frontier不能单独预测文档prefix回访 |

因此当前真正有直接预测证据的是**短期recency**；`prefix_frontier`只预测一次错误的损失幅度，
近期已确认reuse可作`chain_value`的次级排序。pressure/miss EWMA只决定何时切换或重置学习记忆，
occupancy只作安全压力摘要。累计全历史reuse、场景/阶段标签、未来请求长度、next-use/fanout均不能
作为v6预测信号；production-only sharing/dependent/completion信号仍因Fast未观测而保持待证。

v6分段结果进一步收窄了结论：cold/learn/recall的continuous增量全为0，shift/adapt各仅
`+656`；六场景中只有multi-tenant为`+1,312`，其余全为0。因此pressure episode reset并没有在
本固定点显示出广泛的cold-to-learn/recall适应优势；不能因为保留了在线学习形式，就宣称已实现
“各情境均优”。

### P2：主目标与普通散点混账

v5每个phase/scenario的普通命中增量均非负，总计`+10,640`，但continuous低LRU`608`。当前false
仍以quarter scale更新slow recency/reuse，优化的是首断点后的散点。下一版连续prefix主learner
只能消费true责任；false可以作为已发生访问更新reuse摘要，但不能再变成专家regret。

v6已把false从主learner update切断，但运行结果仍是普通`+3,888`、continuous只`+1,312`；
新增中`2,576`仍是首断点后散点。这不再是feedback账本把false当reward的实现错误，而是victim
proposal本身仍保留了散点块。下一候选应在选择前识别边际continuous价值，不能指望稀疏的延迟
true反馈在事后纠正每个错误proposal。

### P3：最高目标仍缺原生证据

现有证据只是逻辑resident重建和冻结action-cost代理。它不能证明有效上下文扩展倍数、GPU
吞吐/goodput、物理payload命中或平均访问延迟。continuous-prefix是当前最接近上下文复用的Fast
筛选指标，但只有heldout通过后的原生同边界A/B，才能回答比赛最高目标。

### P4：Python热路径已成为“净节省门”的数学上限

v6 select总和`14.053698 s`对LRU `0.536348 s`，decision total-wall为`70.132493 s`对
`55.131961 s`；P95只是`1.180624x`，所以3x guardrail仍通过。但冻结成本公式充分收取这
`15.000531 s`额外wall，而`+1,312`连续tokens只值约`0.080718 s`净动作收益。

更重要的是，冻结bounded Belady ordinary为`1,191,584 tokens`，是continuous可用的数学ceiling；
它相对LRU continuous只多`22,880 tokens`。按当前每token净动作价值`61.526270 us`，即使新
候选达到该保守ceiling，也只有`1.407721 s`的decision-wall余量；总wall必须不高于约
`56.539682 s`，即接近LRU的`1.025534x`。Belady实际continuous只能作描述性参考，不写成硬上界。
因此“1–3x可接受”仍是最高目标的guardrail，但不等于能通过当前净节省门；下一Fast在不改变已
登记双门的前提下，必须同时提高continuous质量并把候选增量热路径压到`1.4 s`以内。
这不是将微秒优先级放到上下文之上，而是当前双门的可行性约束。

## 6. 前沿方案与DDL-SAVER适配

| 技术 | 可继承点 | 复杂度/风险与不可照搬处 | 本轮结论 |
|---|---|---|---|
| [LeCaR](https://www.usenix.org/conference/hotstorage18/presentation/vietri) | 两个正交专家、按实际evictor标记history、延迟regret；论文报告cache相对working set越小优势越明显 | 原版维护全cache LRU/LFU并按权重随机选；history约等于cache；目标是普通page hit | 继承“两真实proposal+因果Ghost”，不用其名称/全局状态/随机数 |
| [CACHEUS](https://www.usenix.org/conference/fast21/presentation/rodriguez) | 专家相同victim时不记责任；动态负载需调学习速度；scan/churn需要互补专家 | 论文明确多于两个且不正交的专家显著变差；学习率hill-climb按cache-size窗口并含随机reset | 第一版严格两个专家；不照搬随机学习率搜索 |
| [Fixed Share](https://doi.org/10.1023/A:1007424614876) | 通过保留非零专家质量跟踪变化环境 | v5已经有反馈后share；当前delayed partial feedback不满足直接套用理论保证 | 保留现有share，新增pressure-confirmed fast-memory episode reset并如实命名 |
| [TinyLFU](https://arxiv.org/abs/1512.00727) / [Caffeine](https://github.com/ben-manes/caffeine/wiki/Efficiency) | 有界近期频率、周期老化；Caffeine用4-bit Count-Min并以window LRU吸收recency burst | TinyLFU是admission；sketch有碰撞，不能保存精确evictor责任；W-TinyLFU还需主/窗口cache人口 | 仅把衰减频率列为后续信号候选；v6责任表不用sketch |
| [SIEVE](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo) | lazy promotion/quick demotion、命中低开销、scan/churn鲁棒 | 需要FIFO/hand和visited状态；Web对象miss/吞吐不能外推KV连续prefix | 保留独立基线或未来专家，不改变当前LRU窗口合同 |
| [LHD](https://www.usenix.org/conference/nsdi18/presentation/beckmann) | 预期hits/space、条件概率在线适应 | 需要可靠reuse horizon/驻留分布；本trace块大多等长，主目标是连续链而非孤立hit | `chain_value`只继承价值密度直觉，不复制模型 |
| [Learning-augmented caching](https://arxiv.org/abs/1802.05399) | 学习预测必须有经典在线算法保险，预测差时仍可退回稳健路径 | 论文输入next-use预测；项目没有合法在线oracle | recency专家作保险，不引入next-use/future fanout |
| [vLLM APC RFC](https://github.com/vllm-project/vllm/issues/2614) | hash/ref/last access/access count/prefix length是合法在线块信号 | vLLM拥有ref和物理生命周期；本项目禁止改其源码 | 只在公开adapter候选上学习，不碰ref/data plane |
| [SAECache](https://arxiv.org/abs/2605.18825)（2026预印本） | 针对prefix cache在线学token/队列价值，强调固定参数在异构负载下会失配 | 依赖system/user/tool/CoT语义类别和多队列；当前adapter没有这些可靠信号，场景标签会泄漏 | 支持“在线适应+prefix目标”方向，但不能复制语义分类 |
| [PrefixShield](https://arxiv.org/abs/2608.01657)（2026-08-03 v1） | 区分“对象价值”和“谁制造淘汰压力”，multi-tenant one-touch污染下责任重要 | 需要tenant/group debt、admission/promotion接线并修改vLLM；论文刚发布且非本项目证据 | 作为后续独立admission责任方向，本轮不扩scope |
| [KVFlow](https://papers.nips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html) / [PBKV](https://arxiv.org/abs/2605.06472) | 工作流未来距离确实可提高agent KV保留/预取 | 使用Agent Step Graph或预测未来agent，并改prefetch/异步路径 | 违反无未来和本轮数据面边界，禁止直接采用 |

## 7. 已实现的v6设计合同（现已冻结No-Go）

### 7.1 两个真实专家

- `recency`：对同一合法窗口按输入LRU顺序形成恰好`n`个物理victim的完整逻辑组方案。
- `chain_value`：在同一窗口中按“最低`prefix_frontier`保护tier、再最低确认reuse tier、再LRU
  顺序”形成方案。它不读取recency score，以保持与recency专家的可辨识性；reuse只是chain
  value内部tie-break，不再作为第三个learner expert。
- 两方案均必须遵守完整KV group、exact physical `n`、ref/protected过滤和稳定tie-break；任一
  方案不完整即fail closed到现有LRU fallback，不产生Ghost。

当前三项先验折叠为两项，不新增调参网格：low prior从`0.72/0.16/0.12`变为
`recency/chain_value=0.72/0.28`，high prior从`0.12/0.24/0.64`变为`0.12/0.88`。这只是第一版
预登记值；target或Fast失败即停，不搜索新常数。

### 7.2 确定性专家选择

- `effective_pressure<=0.20`直接选择recency方案；
- 高压且方案相同，直接选择共识方案，不更新专家轮转credit；
- 高压且方案不同，用一个`[0,1)`常数credit按当前两专家权重做确定性加权轮转，长期选择比例
  接近权重；避免原版LeCaR的RNG，又避免argmax把低权重专家永久饿死；
- selection只单扫窗口构造两个方案，时间`O(window)`、临时空间`O(window)`，常见单group/n=1
  可保持常数临时状态。

### 7.3 精确责任Ghost

只对“实际选择方案包含、另一方案不包含”的逻辑victim，在真实删除后登记：完整逻辑key、
eviction step、pressure episode和selected expert。两方案共同包含的victim没有可辨识反事实，不进
learner Ghost。最多512项，仍用exact key；overflow只作censored，绝不近似误罚。

首断点true recall只给selected expert loss 1、另一专家0；post-break false和unknown均不更新主
权重。absence仍是censored而不是奖励。普通ready access可更新既有reuse摘要，但与专家regret
分账。

### 7.4 漂移与记忆

保留低/高pressure bank、fast/slow memory、negative-entropy multiplicative update及现有反馈后
share。新增的不是另一套算法：当只由历史miss EWMA/安全pressure观察到regime切换时，先记
pending episode；只有下一次干净chain finish仍处于该regime，才把目标regime的fast memory重置
为其prior，slow memory保持不变，轮转credit重置。rollback、unknown链、切换后又回摆都不提交。
该动作每episode至多一次，状态`O(1)`，不读取phase/scenario/request未来长度。

### 7.5 状态与复杂度预算

| 项目 | 上限 | 复杂度 |
|---|---:|---:|
| 候选窗口 | `max(64,4*n)`物理key，常见64 | select `O(window)` |
| 两方案与分组临时状态 | 最多窗口规模 | `O(window)`，不得full-resident扫描 |
| 两专家×低高压×fast/slow权重 | 常数 | update/lookup `O(1)` |
| 确定性轮转与pending episode | 2个标量/常数结构 | `O(1)` |
| actionable exact Ghost | 512逻辑key | insert/recall摊销`O(1)` |
| prefix-break/chain tracker | 现有4096 generation上限 | 每结果/finish摊销`O(1)` |
| replay/production key history | 沿用现有65,536/max_entries硬上限 | 不用于扩窗；每access摊销`O(1)` |

## 8. 三个最小反例与固定靶向点

实现前必须先把以下三个反例写成生产primitive和replay adapter同义测试：

1. **分歧责任**：recency提议A、chain提议B，选择B；B未实际删除时无Ghost，成功删除后B才入
   Ghost；B后来成为首断点时只惩罚chain，recency loss严格为0。
2. **共识无反事实**：两专家都提议A；无论A后来是否true recall，专家相对权重不变，不能把
   共识错误伪装成某一专家责任。
3. **漂移事务**：fast权重偏旧regime，pressure切换；未finish、rollback或回摆不重置，干净
   finish且regime仍稳定时只重置目标fast、保留slow且每episode恰好一次。

同时用现有表驱动测试覆盖：false不更新主权重、unknown整链abort、multi-group exact `n`、
snapshot/source reproducer闭合、fallback/未应用proposal不学习和512 overflow censor。

唯一真实trace靶点采用两段式最便宜证伪。第一段固定access `0..51800`，不把51800以后任何行
传给policy，必须证明`trace-00202`在event 51800仍为连续命中，并生成输入SHA、future rows
passed=0、event 51439双proposal/selected/responsibility和event 51800 outcome。只有第一段通过，
第二段才按真实在线到达顺序继续到该请求结束event `51967`，确认完整continuous prefix从v5的
`1,408`恢复到至少冻结LRU/v4的`2,720`；两段event 51439语义projection必须一致，证明后来arrival
没有反向影响过去decision。target通过只允许进入一次canonical Fast，不代表全局收益。

## 9. Fast -> Candidate -> Release计划

### Fast：实现和最便宜证伪（已完成，No-Go）

允许的修改面：

- `src/saver/scoring/pace_learner.py`
- `src/saver/engine/pace_eviction.py`
- `src/integration/vllm/offloading/policy.py`
- `experiments/policy_replay/policies.py`
- `experiments/policy_replay/native_snapshot.py`及直接contracts/evaluation身份
- 现有两个策略测试文件、直接合同和当前状态/分析文档

不得修改SSD、payload、allocator、ref、promotion、async或vLLM源码。先完成三个反例、生产/replay
同义、snapshot/fail-closed和target `0..51800`；任一失败即停，不跑canonical。

target通过后只在clean云端同环境运行一次新候选canonical bounded Fast。继续继承冻结LRU、
bounded Belady和cost authority，不重跑纯LRU。固定点仍为Qwen3-4B、同122,880-event access、
1,073,479,680 bytes/455块、`logical_production_bounded`、CPU0/cgroup与既有geometry。

主要资格指标和guardrail：

- continuous-prefix hit rate至少比LRU高`+0.25 pp`；
- 外部冻结公式的`net_prefix_saved`严格高于LRU；
- fallback 0、source semantic/identity/capacity/mode闭合；
- eviction decision total-wall P95 `<=3x` LRU；1–3x内不能仅因变慢否决显著主收益；
- 任何双收益门失败立即Fast No-Go，不repeat、不追加seed/rate/8192/矩阵。

实际执行严格按上述顺序停止：target通过后只运行一次clean canonical Fast；continuous
只`+0.066732 pp`且净节省低LRU `14.919809 s`，所以没有进行语义repeat、Candidate或更高
资格。

### Candidate：只有Fast双门通过（未解锁）

1. 只重复新候选固定点确认绝对值、差值和guardrail；LRU未改，继续引用同环境冻结authority；
2. 运行受影响状态机的聚焦正确性/失败路径，不跑无关SSD/restart/MLT；
3. 只有重复仍通过，才运行一次预登记heldout。若该heldout尚无同trace LRU authority，届时只建
   一次必要baseline；已有同身份LRU则直接继承。heldout不调参；
4. heldout也必须同时strict提高continuous prefix和净节省，否则停止，不进入原生A/B。

### Release：最高目标的原生资格（未解锁）

heldout通过后才单独申请原生A/B和goodput/容量Go。使用同trace、arrival、资源、模型、geometry、
`--workload-gpu-blocks`和same-boundary GPU-resident reference，确认正命中有完整payload并真实GPU
load。指标优先级固定为：

1. 有效上下文扩展倍数；
2. sustainable request/token goodput与吞吐；
3. 物理连续prefix/token hit；
4. 平均访问延迟/TTFT/E2E。

前两项必须相对同身份LRU严格提高，物理连续prefix不得回退；若前3项显著提高，1–3x以内的平均
访问/决策延迟退化可接受。逻辑回放、成本代理和diagnostic不得冒充这些原生指标。最终候选再按
实际修改面运行Release检查；未改状态机引用同commit链有效证据。

## 10. 本轮发现的数据/测试/规划缺陷

| ID | 缺陷 | 影响与处置 |
|---|---|---|
| D137 | v6旧计划写成“三专家+新增fixed-share”，但v5源码已经有share，且三项中reuse/frontier不是独立policy proposal | 高；会夸大创新并继续模糊责任。改为两个正交真实proposal；share表述与实现对齐 |
| D138 | 第一次只读靶点过滤把artifact的`multi_tenant`写成`multi-tenant`，目标子集为空 | 低；同次全请求聚合不受影响，随后按三个精确request ID重建并得到闭合事件；空子集不作证据 |
| D139 | 本轮请求级派生诊断没有独立紧凑artifact/manifest | 中；只作为设计规划，不作为候选资格。未来target driver必须保存命令、输入SHA、结果和manifest |
| D140 | 512 Ghost的47,120 overflow被旧计划直接推导成“需要责任sketch”，没有先区分共识/分歧或检查碰撞误罚 | 高；可能扩大错误反馈。第一版改为disagreement-only exact Ghost，先量化覆盖再决定容量 |
| D141 | 本地登录base Python没有安装pytest，第一次聚焦命令在collection前退出 | 低；不是源码或测试失败。后续命令显式使用`/home/hourglass5177/miniconda3/envs/proj21-vllm/bin/python`，无效precheck不计入证据 |
| D142 | v6第一版diagnostic仍被v5“三feature contribution/blame”validator拒绝，且无法验证两个真实proposal的责任 | 高；测试合同落后于实现。已改为核对两套rank permutation、proposal rank-prefix、全表selected expert、reason、selection和精确责任，并加入伪造反例 |
| D143 | 生产`record_eviction`保留已有未消费Ghost，replay `_record_ghost`却覆盖同content的旧责任 | 高；会让逻辑回放和生产学习不同。replay已改为与生产一致地保留首次责任，fingerprint和overwrite计数反例闭合 |
| D144 | 第一版逐selected victim用tuple membership重复计算责任，最坏为`O(n*window)` | 高；违反明确的`O(window)`预算。共享primitive新增一次性责任集合，生产与replay均只做线性闭合 |
| D145 | engine中仍残留不可达v5 scalar/分组选择方法，且内部引用已删除的旧字段；正常路由不触发所以早期测试未暴露 | 中；存在误复活和运行时NameError风险。已删除整段旧路径，v6只有双proposal入口 |
| D146 | pressure episode/selector第一版snapshot允许伪造“初始episode待reset”和disagreement计数不闭合 | 中；native reference可能接受不可能的在线状态。已要求reset generation至少为2、reset计数闭合且每次disagreement恰有一次选择，并加入fail-closed反例 |
| D147 | 原计划要求只传`0..51800`又要求测得请求完整continuous `2,720`，但`trace-00202`实际到event `51967`，51800只覆盖到token 1408（最多观测1,424 tokens） | 高；两个验收条件逻辑上不可同时满足。改为先跑严格`0..51800`因果证伪，通过后才顺序继续到51967，并要求两段51439语义证据一致；不得把后段arrival解释为早期可见未来信息 |
| D148 | chain ledger的调用方已传一热责任，但底层接口仍接受并归一化任意双专家比例 | 高；可让旧模糊contribution blame绕过v6精确责任。已收紧为字段严格等于双专家、值严格一热，并加入拒绝`0.1/0.9`反例 |
| D149 | 第一条analyze命令把实际`access-stream.manifest.json`写成不存在的`manifest.json` | 低；程序在读取access前即退出且未生成output，不计分析run。只更正路径一次后成功，记入command evidence |
| D150 | 首次canonical run manifest未绑`expected_semantic_sha256`，所以无成本分析的`semantic_stable=false` | 中；这是source semantic repeat资格未完成，不是已观测decision不稳定。双主门已失败，按停止条件不再repeat，资格保持false |
| D151 | v6计划只写P95 `<=3x` guardrail，未把“净节省严格高LRU”换算成可执行的wall成本预算 | 高；冻结Belady ordinary数学ceiling显示上限仅允许约`1.407721 s`额外wall/总wall `1.025534x` LRU。未来Fast必须同时写明3x guardrail和净收益可行预算；Belady continuous只作描述性参考，不写成硬上界 |

## 11. 当前裁决

后续明确Go已用于完成上述策略/scoring/replay/直接测试与合同实现。三个核心反例、生产/replay
同义、snapshot和validator聚焦检查现为项目环境`70 passed in 12.30s`，目标`compileall`及
`git diff --check`通过。两段式target也已通过：第一段event 51800连续命中、future rows passed=0；
第二段完整continuous prefix恰为`2,720`，event 51439 semantic SHA在两段均为
`2e62782dd824814781691f4b6d6d2318521bb3c2be9108cbd5bb5ae80ba9794c`。event 51439实际选择
`chain_value`方案中的另一逻辑块，目标块在两方案中都不是本次proposal，故无责任且继续resident。
紧凑result/manifest位于云端
`/root/autodl-tmp/ghost-pace-v6-target-525b954-dirty-a2`，SHA分别为
`76a3344412fcba722413bfd95352361e65e09196afbc1ef147e4af71fe855028`和
`ca4b655c3c2a9729126836b9150ee145ddce713ac3012d13e6ce0df111b65015`。a1只绑定收紧
one-hot责任门禁前的中间diff，不作为最终target authority。另有source-closure SHA
`41fd5e582480a87735cdb83cfeb0b85178fa29aada2f7f1cfc70e01b2af9b571`，逐文件绑定九个实际执行
模块；implementation aggregate SHA为
`60640a0e96c406feae31d4cedaead8e06d64726fb3375d17b7ee2e240aa8841c`，后续clean checkpoint以此
核对实现同一性，不因只更新结果文档而重跑靶点。

上述实现已形成并推送clean checkpoint
`0b12bd6e2a14b6b2ee117f9a87fffa34206a11fa`，云端clean checkout的九个执行文件aggregate SHA与
target source closure同为`60640a0e96c406feae31d4cedaead8e06d64726fb3375d17b7ee2e240aa8841c`。

唯一canonical Fast使用冻结access SHA `422ace7f...a688b`、455块容量和
`logical_production_bounded`，生成`49,138` decisions，fallback 0。关键结果为：

- ordinary `1,172,592 / 59.641113%`，相对LRU `+3,888`；
- continuous `1,170,016 / 59.510091%`，相对LRU `+1,312 / +0.066732 pp`；
- select elapsed `14.053698 s`，decision total-wall `70.132493 s`，P95 `1.529774 ms / 1.180624x LRU`；
- 外部冻结成本代理净节省`+1.854228 s`，相对LRU `-14.919809 s`。

全部continuous增益只来自multi-tenant `+1,312`；phase上shift/adapt各`+656`，其余为0。
命中门和净节省门均失败，v6因此已冻结为Fast No-Go。source semantic repeat按停止条件
未执行，所以`semantic_stable=false`与候选资格false保留，不写成语义已失稳。

工件位于`/root/autodl-tmp/ghost-pace-v6-fast-0b12bd6`：decision/evaluation SHA分别为
`a907eda8...1fa`/`2ac2029d...1e7`，Fast adjudication、LRU carry-forward authority与目录manifest SHA分别为
`f274bcc2...8312`、`f0c18b7d...6696`和`6733b150...f454`。LRU选择/命中重建/分析AST全部与上次
authority相同，因此未重跑纯LRU。

当前只授权下一候选的信号可行性与成本上界审计；不修改代码、不生成新decision。有效上下文
扩展倍数、吞吐与goodput仍为`N/A`，必须等新候选先后通过Fast/Candidate/heldout后再单独取得
Release原生资格。

## 12. v7信号可行性裁决与Fast Go

### 12.1 不直接复活旧PrefixDensity orphan/span

仓库中的`PrefixDensityPolicy`已证明，逻辑回放可在不向policy暴露request ID的前提下，从同arrival、
连续token位置与完整KV group学习前驱；生产`SAVERPolicyCoordinator`也在scheduler单owner内部
维护request order。因此“已观测prefix边”本身是可因果重建的。

但旧orphan/span策略会查询当前候选之外的parent resident状态，并在feedback时沿ancestor链
更新span；这会重新引入“64块窗口外对象状态影响victim”和最坏`O(prefix)`反馈。其浮点
`frequency/(age+1)^alpha * cost * span/bytes`、median-of-medians和反向child map也无法满足当前近LRU
热路径预算。因此不复活`lhd-inspired-prefix-density.v3`、不新增parent-resident候选字段，只继承
“首断点之后的hit不贡献continuous prefix”这一目标对齐经验。

### 12.2 采纳信号：已完成访问的prefix-role utility

现有`PrefixBreakOutcomeTracker`在每个逻辑块的全部KV groups闭合时，已经持有该request在此结果
前是否`chain_intact`及当前是hit/miss。当前它只handle miss记为`true/false/unknown`供Ghost使用；
v7只需在同一物理闭合点额外返回一个不含descriptor的已发生角色：

- `prefix_hit`：本块完整命中，且在它之前chain仍intact；
- `scatter_hit`：本块完整命中，但早先已发生miss；
- `unknown`：组不全、乱序、rollback或descriptor/cap失配，不学习。

该角色只在结果完成且真实ready后按opaque generation暂存，待请求clean finish才用content key
事务提交到有界utility tracker；rollback、乱序、残缺、unknown或cap淘汰整链丢弃。它不向策略暴露request ID、当前或未来
请求长度、phase/scenario/tenant，也不查询窗口外resident。tracker每key仅保留两个4-bit饱和计数与
最后epoch，最多65,536项；以现有Ghost half-life `64 steps`作惰性epoch，访问/读取时才右移
过期计数，不扫描map。默认utility中性；`prefix_hit`提高、`scatter_hit`降低，以加一平滑的纯
整数0–15 tier输出。所有更新/查询摊销`O(1)`，snapshot绑定entry count与增量fingerprint。

它仍是在线学习：每条完整请求结束即用其中已发生的prefix/scatter结果修正候选价值，惰性衰减使
shift后旧热度自动退场；另一条更慢的线仍保留精确Ghost、事务首断点责任和双压力bank的负熵正则乘法权重
更新。公开名称仍为**“Ghost引导的负熵正则乘法权重更新”**，不写成FTRL-Proximal、
PrefixDensity/LHD或完整LeCaR。

### 12.3 候选策略与热路径预算

v7仍只有两个真实proposal：`recency`为同一窗口LRU；`prefix_utility`按最低utility tier、再按窗口
LRU顺序选择。低压直接recency；高压从中性`0.5/0.5`先验开始确定性加权轮转，之后只由
已提交的首断点Ghost责任修改专家权重。两方同victim不学习；实际删除后才记精确责任；
false/unknown不更新专家regret。不再读`reuse/frontier`作为victim排序，不调v6权重。

v6常见路径每decision构造64个候选tier tuple、`PACEProposalCandidate`、256个bucket lists、多个
set/dict及完整JSON state digest。v7对canonical的`n=1`、单KV group必须使用独立快路径：一次
64项min-scan同时得到LRU头与最低utility，不创建256 buckets、candidate wrapper或proposal set；责任只比较
两个key。持久状态digest改用更新时维护的有界增量fingerprint，详细projection只在diagnostic构造。
多KV group或`n>1`仍走严格`O(window)`通用路径，不读full resident。

冻结Belady ordinary ceiling表明，候选相对LRU的decision total-wall增量在理论最优命中下也不得
超过`1.407721 s`，总wall不得超过`56.539682 s / 1.025534x LRU`。这是净节省可行性ceiling，
不取代3x P95 guardrail；真实Fast仍用实际continuous tokens重算更严格的允许wall。

### 12.4 Fast实施与停止计划

允许修改：

- `src/saver/scoring/pace_learner.py`的已完成access role、utility tracker、双专家权重/快路径primitive；
- `src/saver/engine/pace_eviction.py`与`src/integration/vllm/offloading/policy.py`的精确生产接线；
- `experiments/policy_replay/replay.py`、`policies.py`、`native_snapshot.py`及直接身份/合同；
- 现有两个策略聚焦测试、直接合同和当前状态/本报告。

不修改SSD、payload、allocator、ref、promotion、async、vLLM源码，不增加admission或window-outside查询。
实现顺序固定为：

1. 表驱动闭合`prefix_hit/scatter_hit/unknown`的多KV group、乱序、rollback与不暴露descriptor；
2. 闭合utility饱和、lazy decay、cap eviction、snapshot/fingerprint和生产/replay同义；
3. 闭合低压LRU、高压两proposal、共识无责任、实际删除后Ghost、false/unknown不更新和n/multi-group精确性；
4. 用一个完全因果的最小microtrace证明：同样当前LRU年龄下，历史为`scatter_hit`的块只在高压成为
   `prefix_utility` victim，低压仍为LRU；未传入后续event。

聚焦合同任一失败即停。通过后只允许一次同云端、同核的小型source hot-path粗筛；它只用于拒绝
明显不可能靠近LRU的实现，不作性能claim，不重跑LRU回放。若常见快路径仍创建256 buckets/全表诊断
或粗筛远高于冻结可行成本，立即本地No-Go，不跑canonical。

只有上述都通过，才在新clean checkpoint上运行一次原canonical calibration Fast：冻结LRU、Belady、cost、
access、Qwen3-4B revision、455块容量、CPU0和`logical_production_bounded`全部继承。主门仍是
continuous prefix相对LRU至少`+0.25 pp`且外部冻结成本净节省严格高LRU；guardrail为fallback 0、
P95 `<=3x`、无未来、状态有界和`O(window)`。任一主门失败立即No-Go，不repeat、不调utility常数、
不追加seed/rate/8192/容量/矩阵；双门通过也只解锁Candidate repeat，heldout/native仍需后续门禁。

## 13. v7实现裁决：正确性闭合，source成本No-Go

v7已实现并闭合以下语义：完整KV-group result产生`prefix_hit/scatter_hit/unknown`；utility使用
两个4-bit计数、64-step惰性衰减、65,536项上限和增量fingerprint；生产与replay只在真实ready/
成功逻辑反馈后按opaque generation暂存，clean finish才提交，rollback与tracker abort同时丢弃
Ghost credit和utility。当前候选只读取`pace_prefix_utility_tier`；v6 reuse/frontier compiler、
生产逐ready/frontier刷新、replay七字段history与scalar ranking已从当前engine/adapter删除，历史
`PACEProtection`只保留为只读证据。两个pressure bank冷启动均为`0.5/0.5`，低压LRU由
`effective_pressure<=0.20`硬旁路保证。准确身份为`ghost-pace.v7`、scoring contract
`pace.causal-prefix-role-utility-two-proposal.v8`、compiled contract
`pace.compiled-prefix-utility-candidate-tier.v4`。

本地最终聚焦证据为：

- `/home/hourglass5177/miniconda3/envs/proj21-vllm/bin/python -m pytest -q tests/test_saver/test_core_executor_and_policy.py`：`26 passed in 8.77s`；
- 同解释器运行`tests/test_saver/test_core_learning_and_runner.py`：`46 passed in 8.90s`；
- 目标`py_compile`与`git diff --check`通过。没有运行SSD、restart、MLT、heldout、原生A/B或LRU。

唯一授权的云端source粗筛在独立detached worktree
`/root/autodl-tmp/proj21-v7-source-rough-0b12bd6`完成。远端clone尚无`b4fe503`对象，因此从其祖先
`0b12bd6`建立clean worktree并应用完整本地diff；没有fetch，也没有触碰已有脏目录
`/root/autodl-tmp/proj21-v6-target`。输入patch SHA为
`c673797e43fc055b0b6df52c55ce9521a0d5114804a35c5e2b721920e70950fa`，脚本SHA为
`5cd11e0663280d4f521232fac48332a298cccd50efd0bcbc3f914fad10a3c6d3`。有效run固定CPU 0、
`PYTHONHASHSEED=0`、64候选、单group、`n=1`、pressure 1.0、测量期关闭GC，并明确
`lru_rerun=false`。artifact为`/root/autodl-tmp/pace-v7-source-rough-20260805.json`，SHA为
`250c92fb32a3b039097d41475ee30ad50c774b984a9e1c8180e30f26c031aa84`：

| 路径 | samples | mean / P50 / P95 |
|---|---:|---:|
| core select | 20,000 | `189.166 / 175.209 / 245.083 us` |
| production coordinator | 10,000 | `353.650 / 334.005 / 432.005 us` |
| logical replay | 10,000 | `99.614 / 92.567 / 128.281 us` |

冻结calibration有49,138次decision。LRU select总和`0.536348 s`，ordinary Belady数学ceiling最多
允许候选增加`1.407721 s`，故候选select mean绝对可行上界约为
`(0.536348+1.407721)/49138 = 39.564 us`。v7同层logical replay mean为该上界的约`2.52x`；即使
假定命中达到ordinary Belady上限也无法净胜LRU。因此v7按预注册source停止条件冻结为
**source No-Go**，不运行canonical Fast。该粗筛不证明命中、上下文扩展、吞吐或原生延迟收益；
这些仍为`N/A`。

新增缺陷记录：

| ID | 缺陷 | 处置 |
|---|---|---|
| D152 | v7第一版utility在ready时立即写入，后续rollback仍污染学习 | 改为有界generation事务；clean finish提交，rollback/abort整链丢弃并新增反例 |
| D153 | v6 reuse/frontier保护曾错误复用current v7 compiled contract名称 | 拆出legacy identity，随后从当前engine/adapter删除compiler入口 |
| D154 | v7选择已不读frontier，但生产和replay仍持续编译/保存死状态 | 删除生产刷新、replay history、raw compiled诊断嵌套与旧scalar ranking |
| D155 | 仅把high prior设为中性、保留v6 low prior会经pressure插值暗中偏向recency | 两个bank均改为`0.5/0.5`；低压行为只由显式LRU旁路决定 |
| D156 | v7所谓“单扫快路径”仍在每候选重复Mapping/contract校验，并为selector与digest构造多份snapshot dict | source粗筛量化为主要剩余瓶颈；v7停止，不用质量实验掩盖成本失败 |
| D157 | source脚本直接文件执行不含仓库根模块路径，首次本地预检在测量前退出 | 规范命令固定为`python -m experiments.pace_v7_source_rough_20260805`；无效precheck不计证据 |

## 14. v8性能专用改革Go

用户已要求继续整体策略改革；下一唯一任务收窄为**不改变v7 eviction语义、utility数据、压力、
Ghost责任或候选窗口的Python热路径改革**。候选身份升级为`ghost-pace.v8`，避免把source No-Go的
v7实现静默改写后继续使用同一身份。

实现顺序固定为：

1. `PACEExpertSelector`增加已验证compiled weights的allocation-light选择入口，移除每decision
   `snapshot→Mapping→from_snapshot`往返；外部/native输入仍在adapter边界严格验证；
2. production单group、`n=1`使用可信内部tuple/generator接口，一次扫描直接读取engine自有utility，
   不为64候选构造metadata dict；generic/multi-group和diagnostic仍走严格路径；
3. replay常见路径直接扫描现有`ResidentCandidate`，不创建generator row、candidate score dict或
   rank map；candidate table仍仅diagnostic生成；
4. pressure episode、selector、chain credit与utility提供identifier-free compact digest tuple，
   ordinary decision不再构造四份snapshot dict或完整projection；详细snapshot合同保持diagnostic/
   native使用；
5. 用现有`26+46`聚焦范围验证选择、责任、rollback、native重建与decision semantic；不改变
   continuous-prefix结果的任何输入或规则。

v8的source继续只作拒绝门：同一云端、CPU 0、同脚本shape、不重跑LRU。主要硬门为logical replay
mean `<=39.564 us`；core与production必须相对v7明显下降且不得出现fallback/语义差异。任一失败即
冻结v8并重新审计架构，不运行canonical。只有source硬门通过，才允许建立clean checkpoint并运行
一次继承全部LRU/Belady/cost/access authority的canonical Fast；Fast仍须连续prefix至少
`+0.25 pp`且净节省严格高LRU，heldout/native/goodput仍未授权。

## 15. v8实现与source裁决：通过成本拒绝门

v8严格保留v7的prefix-role utility、低压LRU、高压双proposal、pressure episode、精确Ghost责任、
事务反馈及候选窗口，只更换内部transport与状态摘要。`PACEExpertSelector.choose_compiled`消费
policy-owned compiled weights，不再逐decision做`snapshot→Mapping→from_snapshot`；生产普通
单group、`n=1`由coordinator传入`(physical key, logical key)`流，engine一次扫描自有utility，
不构造64份metadata dict；replay普通路径直接扫描`ResidentCandidate`，不构造row generator、
candidate wrapper、rank map或candidate score dict；四个状态机以compact tuple/fingerprint进入
ordinary digest。diagnostic、multi-group、`n>1`及native仍走原严格Mapping/schema路径。

身份升级为`ghost-pace.v8`，engine selection contract为
`fixed_window_prefix_utility_two_proposals_trusted_single_victim.v6`；scoring和compiled语义合同仍为
`pace.causal-prefix-role-utility-two-proposal.v8`与
`pace.compiled-prefix-utility-candidate-tier.v4`。本地唯一聚焦验证为：

- `tests/test_saver/test_core_executor_and_policy.py`：`27 passed in 11.37s`；
- `tests/test_saver/test_core_learning_and_runner.py`：`46 passed in 11.48s`；
- 目标`py_compile`与`git diff --check`通过；新增反例会在ordinary生产重新调用
  `_pace_candidate_meta`时直接失败，diagnostic完整表与native重建仍由原测试覆盖。

云端在独立detached worktree`/root/autodl-tmp/proj21-v8-source-rough-0b12bd6`执行，未修改v7目录。
source tracked patch SHA为`431d8b883fbe4a56bad43d21e86b0e4acbb9113372f494e72160506a01ec8f55`，
最终脚本SHA为`af0a9d897059d41df0a723acff6d0c4468135a70a8a7298fa757244794a44478`。
唯一有效run仍固定CPU 0、`PYTHONHASHSEED=0`、64候选、单group、`n=1`、pressure 1.0、测量期
关闭GC且`lru_rerun=false`。artifact
`/root/autodl-tmp/pace-v8-source-rough-20260805.json` SHA为
`fd7f666c473e655029c693d64422c5a24adf237853ad97815c693bf80c647beb`：

| 路径 | samples | mean / P50 / P95 | 相对v7 mean |
|---|---:|---:|---:|
| core trusted select | 20,000 | `18.615 / 17.341 / 24.135 us` | `-90.159%` |
| production coordinator | 10,000 | `43.359 / 41.425 / 50.064 us` | `-87.740%` |
| logical replay | 10,000 | `31.647 / 30.950 / 37.307 us` | `-68.230%` |

三条路径的前两次选择都逐字等于预期`prefix_utility→recency`，engine fallback均为0。logical replay
mean低于`39.564 us`绝对可行上界`7.917 us`，因此v8通过source拒绝门。该结果只说明Python实现
值得进入一次质量回放；不证明命中、上下文扩展、吞吐、TTFT/E2E或原生性能。

第一次云端调用在计时前被脚本semantic precheck拒绝，没有产生任何timing sample；其空输出已
改名保留为`pace-v8-source-rough-20260805.invalid-precheck-empty.json`。由此新增：

| ID | 缺陷 | 处置 |
|---|---|---|
| D158 | source粗筛把core/replay utility写在step 0，却在step 128查询；64-step惰性衰减把两个单次计数都移为0，使预期专家分歧静默退化成LRU共识 | semantic precheck在计时前拦截；将已发生utility观测绑定到step 128后再运行唯一有效测量，错误调用不并入结果 |

下一步只允许形成clean v8 checkpoint并运行一次canonical Fast。LRU、Belady、cost、access SHA、
Qwen3-4B revision、455块容量、CPU 0与`logical_production_bounded`全部继承。主门仍为连续prefix
至少`+0.25 pp`且外部冻结成本净节省严格高LRU；guardrail为fallback 0、P95 `<=3x`、无未来、
有界状态和`O(window)`。任一主门失败立即No-Go，不repeat；双门通过也只解锁Candidate，
heldout/native/goodput仍需单独Go。

## 16. v8 canonical Fast裁决与v9结构改革Go

v8已形成并推送clean checkpoint
`45e7eecb44aa8b11a6cbbe0c869a39cf708298b5`。云端通过本地bundle建立精确detached worktree
`/root/autodl-tmp/proj21-v8-fast-45e7eec`，运行前后均为该HEAD且clean；没有fetch或修改旧脏树。
唯一candidate decision使用CPU 0、`PYTHONHASHSEED=0`、容量`1073479680`、
`logical_production_bounded`及冻结access stream SHA `422ace7f...a688b`。LRU未重跑；evaluation与
replay中LRU关键函数的AST SHA逐项等于冻结authority，carry-forward authority SHA为
`4b1596b7abeccaf6a5ee18e02aaca0a21418d897e9a53f6320044554649cd03a`。

唯一Fast结果如下：

| 指标 | 冻结LRU | Ghost-PACE v8 | 差值/裁决 |
|---|---:|---:|---:|
| continuous-prefix tokens / rate | `1,168,704 / 59.443359375%` | `1,168,704 / 59.443359375%` | `0 / 0 pp`，未达`+0.25 pp` |
| decision select sum | `0.536348026 s` | `3.705078508 s` | `+3.168730482 s` |
| decision total-wall sum | `55.131961296 s` | `58.587147433 s` | `+3.455186137 s` |
| decision total-wall P95 | `1.295734 ms` | `1.357265 ms` | `1.047487x`，guardrail通过 |
| 外部冻结成本净节省 | `16.774036394 s` | `13.318850257 s` | `-3.455186137 s`，主门失败 |
| fallback | `0` | `0` | 通过 |

v8共49,381次decision。逐事件路由对账显示candidate window和最终victim均与LRU完全相同，
`prefix_utility`被选中0次；49,069次记录为高压两专家recency共识，312次为低压LRU旁路。
中性`0.5/0.5`先验下，任何首次高压proposal分歧本应确定性选出`prefix_utility`，故该结果不是
selector偏好造成，而是两proposal从未分歧。按phase/scenario拆分也全部等于LRU。

根因是utility的epoch使用全局逻辑块`event_seq`，半衰期为64 events，且计数为4-bit整数。一次
已提交观测跨过下一个64-event epoch便右移为0；canonical请求本身可包含数百逻辑块，因此已完成
请求的学习证据往往在内容进入或再次进入64块eviction窗口前就归零，所有tier重新中性并按LRU
tie-break。v8因此冻结为**Fast No-Go**；没有repeat、heldout、原生A/B、goodput、容量搜索或
LRU/Belady/cost重跑。

工件目录为`/root/autodl-tmp/ghost-pace-v8-fast-45e7eec`。decision、summary、run manifest、
evaluation-no-cost SHA分别为`3bff090c...f3dc`、`f42b0f8b...d46d`、`0d8466a1...b7a`、
`f07696ff...d6`；Fast adjudication、route audit、command evidence和目录manifest SHA分别为
`e07bee3c...5fc0`、`3b9e54a1...eeee`、`1cc544d2...fc0`、`7700a413...e6fa`。

新增缺陷记录：

| ID | 缺陷 | 处置 |
|---|---|---|
| D159 | prefix-role utility把逻辑块event当作学习时间；长请求在一次真实复用机会出现前就可跨越多个epoch，使稀疏4-bit证据归零并令v8全程退化为LRU | v8 Fast No-Go；v9只把惰性衰减改为opaque request-chain generation，不调常数、权重或Ghost容量 |
| D160 | 聚焦测试只验证立即可见和人为event-step衰减，source语义检查修正后又在同step写/读；均未覆盖“数百block后才进入eviction窗口”的真实信号寿命，因此成本门通过却未证明proposal可分歧 | v9 source前新增跨数千event、少于64个generation的存活反例，以及高压分歧/低压LRU因果microtrace |

v9保留v8全部候选、压力、Ghost、反馈事务和allocation-light transport。唯一算法变化是utility
tracker只在请求终结边界维护单调`max(generation)`请求链时钟，以请求链epoch记录和惰性衰减；
stage不推进时钟或暴露当前请求证据，重复或乱序finish不能回退/多推进，失败请求仍在finish边界
推进已发生generation，首次miss选择只能读取此前已提交请求证据。snapshot、scoring/compiled/
engine contract和policy ID必须升级，历史v8保持只读。

Fast顺序固定为：先闭合事务/乱序/重复/snapshot及跨长event间距测试；再用因果microtrace证明
高压proposal实际分歧、低压仍为LRU；然后只运行一次同云端source粗筛，logical replay mean仍须
`<=39.564 us`。全部通过才允许clean v9 checkpoint上的一次canonical Fast，继承冻结LRU。主门仍
为continuous prefix至少`+0.25 pp`且净节省严格高LRU；任一失败立即停止，heldout/native不解锁。

## 17. v9请求链时钟实现与source裁决

v9保留v8的64块LRU候选窗口、allocation-light production/replay路径、低压LRU、高压双proposal、
Ghost精确责任、pressure bank与反馈事务。唯一算法变化是prefix utility的epoch从逻辑块event改成
request-chain generation：`finish(generation)`在任何事务早退前执行
`generation_clock=max(generation_clock,generation)`；stage与提前descriptor abort不推进时钟，
失败或无事务的正常finish仍推进。utility查询只读已完成高水位，当前active chain即使已有stage
结果也不可见。scheduler step仍严格非倒退并供Ghost年龄/recency使用，但不参与utility epoch。

身份升级为`ghost-pace.v9`，scoring/compiled contract为
`pace.causal-prefix-role-utility-two-proposal.v9`与
`pace.compiled-prefix-utility-chain-clock-tier.v5`；engine selection/snapshot升级为v7，utility
snapshot为`pace.transactional-prefix-role-utility.v3`，显式绑定clock mode、generation clock、
`half_life_generations=64`及单位。v8/v4/v2 snapshot均fail closed，历史v8 factory只读。

聚焦验证只运行受影响两文件：

- `tests/test_saver/test_core_executor_and_policy.py`：`27 passed in 11.20s`；
- `tests/test_saver/test_core_learning_and_runner.py`首次为`1 failed, 45 passed`，失败仅因新增测试在
  generation 1与12均有真实已暂存rollback时仍断言`aborted_chains==1`；改为2后按原命令只重跑
  一次，`46 passed in 9.63s`；
- 目标`py_compile`与`git diff --check`通过。没有运行SSD、restart、MLT、LRU、heldout或原生A/B。

因果反例现在覆盖：event step从1跨到300,000而generation未跨epoch时单次utility仍存活；finished
generation 63仍存活、64才右移；stage和提前abort不推进；失败、重复和`12→10`乱序finish只取
高水位；active chain在finish前不可见；生产与replay在4096级event间距下tier/proposal/victim同义；
高压选择`prefix_utility`而低压仍为LRU。

唯一云端source粗筛基于clean `94be5176beafa37fee80de7d27237578930a7ca1`加完整dirty patch，
worktree为`/root/autodl-tmp/proj21-v9-source-rough-94be517`。patch、base bundle、脚本SHA分别为
`26e751e0...8ff1`、`e12fd6f7...0b33`、`40992934...a838`；CPU 0、`PYTHONHASHSEED=0`、64候选、
单group、`n=1`、pressure 1.0、测量期关闭GC且`lru_rerun=false`。语义前检三路径均在train step
1、query step 4096、finished generation 1下闭合`prefix_utility→recency`，fallback为0。

artifact `/root/autodl-tmp/pace-v9-source-rough-20260805.json` SHA为
`ca61ffb552a97c47bb2bc2a77691958ededafe81fe63578b795dc68eb1594a6f`：

| 路径 | samples | mean / P50 / P95 | 相对v8 mean |
|---|---:|---:|---:|
| core trusted select | 20,000 | `18.438 / 18.178 / 20.882 us` | `-0.951%` |
| production coordinator | 10,000 | `43.927 / 42.010 / 50.602 us` | `+1.310%` |
| logical replay | 10,000 | `33.436 / 31.490 / 37.803 us` | `+5.652%` |

logical replay mean仍低于`39.564 us`绝对上界`6.128 us`，故通过source拒绝门。该单次source只证明
实现成本与proposal可见性值得进入质量回放，不证明命中、上下文扩展、吞吐、TTFT/E2E或原生收益。
证据目录`/root/autodl-tmp/ghost-pace-v9-source-94be517`的command evidence与manifest SHA为
`9bf8aabf...3574`和`74d63cb6...7a45`。

新增缺陷记录：

| ID | 缺陷 | 处置 |
|---|---|---|
| D161 | 新增finish矩阵同时回滚generation 1与12，却沿用旧单回滚断言`aborted_chains==1`，造成首次聚焦文件1项假失败 | 核对事务后改为2，仅重跑原失败文件一次；实现未因测试期望错误改动 |

v9现只解锁形成clean checkpoint及一次canonical Fast。LRU、Belady、cost、access、模型、容量、CPU
与replay mode全部继承；主门仍为continuous prefix至少`+0.25 pp`且净节省严格高LRU。任一失败
立即No-Go，不repeat、不运行heldout/native/goodput/容量或完整消融。

## 18. v9 canonical Fast裁决与下一信号瓶颈

v9已形成并推送clean checkpoint
`2a600cd2cc7622fd5bdbc19059b25f2cb72c6fa3`。云端由bundle SHA
`7d3e1527...82ed`建立精确clean detached worktree`/root/autodl-tmp/proj21-v9-fast-2a600cd`；
唯一candidate replay固定CPU 0、`PYTHONHASHSEED=0`、容量`1073479680`、
`logical_production_bounded`及access SHA `422ace7f...a688b`。LRU、Belady和cost均未重跑；九个
LRU/reconstruction/hit-analysis关键AST与v8 authority逐项相同，新carry-forward authority SHA为
`97d063b691e848cf909ff9f573d354d937d3bbd35b8c4946df6738b8ba2f33f8`。

唯一Fast结果：

| 指标 | 冻结LRU | Ghost-PACE v9 | 差值/裁决 |
|---|---:|---:|---:|
| ordinary hit tokens | `1,168,704` | `1,168,192` | `-512` |
| continuous-prefix tokens / rate | `1,168,704 / 59.443359375%` | `1,166,080 / 59.309895833%` | `-2,624 / -0.133464 pp` |
| decision select sum | `0.536348026 s` | `3.900107429 s` | `+3.363759403 s` |
| decision total-wall sum | `55.131961296 s` | `60.648487272 s` | `+5.516525976 s` |
| decision total-wall P95 | `1.295734 ms` | `1.364853 ms` | `1.053344x`，guardrail通过 |
| 外部冻结成本净节省 | `16.774036394 s` | `11.096065486 s` | `-5.677970908 s`，主门失败 |
| fallback | `0` | `0` | 通过 |

candidate净值使用冻结LRU反推的同一gross saved value `61.526270 us/continuous token`，其中少
`2,624`连续tokens损失`0.161445 s`，额外decision wall损失`5.516526 s`。尝试把冻结cost profile
事后传给v9 analyzer被合同正确拒绝，因为run manifest未绑定该profile；未伪造commit或重跑cost，
只使用明确标注的外部冻结逻辑代理。

分段结果比总量更关键：cold_start、learn、adapt三个phase以及agent、code_scan、
cold_hot_migration、conversation、rag五类场景的普通/连续命中都逐字等于LRU；recall和shift各
连续`-1,312`、普通`-256`，合计全部落在`multi_tenant`场景的连续`-2,624`、普通`-512`。这正是
用户要求算法应在高压力/资源受限场景变好的位置，因此不能用其他场景持平掩盖失败。

route audit进一步证明D159已修复但信号质量失败：v9有49,413次decision，reason中
`prefix_utility=8,546`、高压recency`40,556`、低压LRU`311`；prefix选择覆盖全部五个phase和六类
场景，其中8,524次在共有LRU event上选择不同victim。v9与LRU共有49,374个decision event，
18,476个victim不同，只有31,045个candidate window仍相同；另有v9-only 39和LRU-only 7，说明
早期分歧已改变后续resident轨迹。算法不再退化为LRU，却产生广泛churn且没有任何正收益分段。

v9因此冻结为**Fast No-Go**，不repeat、不进入Candidate/heldout/native/goodput/容量或矩阵。工件
目录`/root/autodl-tmp/ghost-pace-v9-fast-2a600cd`中decision、summary、run manifest、evaluation、
route audit、Fast adjudication、command evidence和目录manifest SHA分别为
`26a06899...ff6e`、`e2c64a28...cba4`、`a5e2a3ea...1257`、`7abcaa2a...e43`、
`1c33f930...90a7`、`57e735c9...d06`、`00ba0f26...4974`、`fcc737a3...07f5`。

新增缺陷记录：

| ID | 缺陷 | 处置 |
|---|---|---|
| D162 | 当前PACE run manifest按合同不绑定外部cost profile，故事后`analyze --cost-profile`退出2，不能直接生成同commit cost字段 | 不重跑cost、不伪造manifest；command evidence记录失败/N/A，用冻结LRU gross value作明确外部代理 |
| D163 | request-chain时钟使prefix utility广泛生效，但历史`prefix_hit/scatter_hit`角色在全部phase/场景大量改victim后无任何正收益分段，只在multi-tenant造成负差 | v9 Fast No-Go；停止调时钟/权重/utility常数，下一步审计双侧counterfactual反馈和proposal本身 |
| D164 | 追加的oracle proposal诊断两次因远端嵌套引号/base64参数错误在读取trace前退出，均无输出工件 | 达到同类命令失败上限后放弃；不引用任何oracle诊断结论，现有route与Fast证据已足够裁决 |

下一唯一任务是v10只读设计审计：真实evicted key继续由Ghost recall为selected expert提供loss；高压
proposal分歧时，未选专家提出但仍resident的alternative key若随后真实ready access，则在同一
opaque request generation事务中为未选专家提供counterfactual loss；alternative先被真实evict或
有界过期则censor。该shadow状态只能反馈，不能作为窗口外victim输入。审计必须先回答这是否只会
更快压低失败expert、把结果收敛回LRU而没有上行；若是，v10必须同时改革proposal，不能先实现。

## 19. v10双侧反事实与连续prefix频度改革审计

本节只记录代码/合同/论文审计与实施计划；没有修改源码，没有运行source、replay、heldout、原生
A/B、goodput、容量搜索或矩阵。Git在审计开始时为clean
`gzy=origin/gzy=af1780adf11fec05978245de1a6cb082ca64ac18`。上一只读reader长时间无返回后被
终止，没有形成可采信结论；以下结论由主Agent针对性核查生产、replay和learner挂接点得到。

### 19.1 调用链、状态所有权与可插入边界

生产路径当前为：

```text
SAVERAdvisoryCachePolicy.evict
  -> coordinator.rank_eviction_candidates（只给max(64, 4*n) LRU窗口）
  -> PACEEvictionEngine.select_*（形成两个proposal和pending projection）
  -> manager真实删除每个physical key
  -> coordinator.record_eviction -> engine.record_eviction（当前逐key提交Ghost）
  -> coordinator.record_eviction_decision_closed（当前仅diagnostic记录闭合）

observe_lookup（删除/恢复前观测CPU resident与连续prefix结果）
  -> record_ready/touch（完整logical KV groups真正ready）
  -> stage_access_role + on_access
  -> finish_request -> finish_feedback_chain（干净opaque generation才更新）
```

replay路径为：

```text
policy.on_access
  -> select_victims -> replay删除resident
  -> on_feedback(evict, logical_applied)
  -> on_feedback(hit|miss_insert, access_role, prefix_break_recall)
  -> finish_chain(commit_allowed)
```

因此状态所有权应保持如下：

| 状态 | owner | v10允许的用途 |
|---|---|---|
| resident/LRU顺序、ref/protected、真实删除 | vLLM/回放数据层 | 唯一事实来源；策略不能修改或全表扫描 |
| 两个proposal、selected、applied集合 | PACE pending decision | 只活到terminal close；未完整应用、fallback或新decision均丢弃 |
| evicted Ghost | PACE，最多512项 | selected-exclusive真实删除后的延迟实际损失 |
| resident shadow | PACE，新有界反馈表 | alternative-exclusive仍resident后的延迟反事实损失；绝不参与victim选择 |
| prefix复用频度 | PACE有界key摘要 | 只由完整ready、干净finish的`prefix_hit`增加；候选只读取自己的编译tier |
| 双专家fast/slow pressure权重 | PACE常数状态 | 干净chain finish后以相对损失更新 |
| prefix-break/request generation | coordinator/replay tracker | 事务边界和衰减时钟；不是request ID、phase或未来长度 |

生产已经能在lookup边界判断CPU miss，并在ready边界给出`prefix_hit/scatter_hit/unknown`。所以
resident shadow只有在后续真实ready且`access_role=prefix_hit`时才构成“若按alternative淘汰，本
请求会在此处丢失连续prefix”的证据；`scatter_hit`表示实际连续prefix已经在更早处断开，不能再
冒充连续收益。恢复后重新插入也不会产生`prefix_hit`，前提是任何真实淘汰都先censor旧shadow。

### 19.2 shadow不是单向压回LRU，但shadow-only仍为No-Go

双侧责任是对称的：

- 实际选recency淘汰A、prefix专家原本想淘汰B；B仍resident后若成为真实`prefix_hit`，说明
  prefix方案会造成反事实首断点，惩罚prefix专家；
- 实际选prefix淘汰B、recency原本想淘汰A；A仍resident后若成为真实`prefix_hit`，说明LRU方案
  会造成反事实首断点，惩罚recency专家，权重可继续向prefix方案移动；
- 实际exclusive victim后来成为`prefix_break=true` Ghost recall，仍惩罚selected expert；
- 两个分支在同一请求中都被证明会断prefix时，损失向量相同，不应借归一化/share把权重偷推回
  prior；两边都无证据时继续censor，不把absence当reward。

所以resident shadow在机制上能够支持上行，不只是让失败的prefix专家更快退回LRU。但**只给v9
加shadow仍判定No-Go**：v9已有8,524次prefix proposal相对LRU改变victim，却在任何phase/场景都
没有正收益分段，说明旧`prefix_hits/(prefix_hits+scatter_hits)`纯度proposal本身没有已知上行。
反馈更快只能更快辨认这个失败专家，不能把失败proposal变成好proposal。

这里的证据属于“删失的一步反事实”，不是完整shadow cache、无偏IPS bandit反馈或未来oracle。
它只证明某个alternative-exclusive key在仍resident期间发生了真实prefix hit；alternative先被
任何路径真实淘汰、记录被覆盖/容量淘汰、超龄、几何不完整、chain rollback或unknown时一律
censor。

### 19.3 推荐的联合改革：连续prefix衰减频度专家

v10只值得以一个联合候选进入实现：保留`recency`专家，把v9的`prefix_utility`替换为
`prefix_frequency`专家，并同时加入双侧反事实损失。公开总名称仍是**“Ghost引导的负熵正则
乘法权重更新”**；它不是完整FTRL-Proximal，也不声称复制LeCaR、TinyLFU或LHD。

`prefix_frequency`只使用过去已提交的完整ready结果：每个logical key保存0–15饱和的
`prefix_hit`次数和finish-generation epoch；沿用64个完成请求链半衰期和最多4次bit-shift惰性
衰减。proposal在同一LRU窗口内优先淘汰衰减prefix频度最低的完整逻辑块，同频按LRU稳定顺序；
常见单group、`n=1`仍单扫64项。它与v9的关键区别是：

- v9学习“prefix命中占全部命中的纯度”，一次prefix hit且无scatter就可能获得很高保护；
- v10学习“实际创造连续prefix命中的重复强度”，十次prefix hit即使伴随scatter也不会被归一化
  抹平；一次性纯prefix不会长期等价于高频共享prefix；
- request-generation衰减、pressure fast reset和Ghost/shadow regret共同清理过期高频项，避免
  无衰减LFU式永久hoarding；
- 低压`pressure<=0.20`仍硬选recency；高压且proposal分歧时才由已有确定性加权轮转选择，因此
  资源宽松时贴近LRU，压力越高越能使用学到的共享prefix复用结构。

不在v10加入第三专家、request类别、tenant、phase、未来长度、parent resident、next-use模型、
Count-Min Sketch、动态窗口或异步训练。若这个最小联合候选仍失败，停止继续做v11常数微调，转向
单独的group-level因果特征路线审计。

### 19.4 反馈事务与状态预算

v10需要把当前“逐physical key立即登记Ghost”改为terminal decision close后统一提交：每次
`record_eviction`只登记实际applied key并censor它命中的旧shadow；只有
`selected==applied`、无fallback且完整logical geometry闭合时，才同时发布selected-exclusive
Ghost和alternative-exclusive resident shadow。summary模式也必须执行同一terminal hook，不能
依赖当前只在diagnostic生效的日志分支。

每个shadow记录只含logical key、被反事实惩罚的expert、decision pressure、observation step和
episode generation。相同key新记录覆盖旧记录并显式计censor；真实淘汰、一次有效ready access、
容量overflow或超龄都会消费/删除。snapshot只暴露count、cap、censor原因计数和identifier-free
fingerprint；native重建若无法携带完整有状态表，继续fail closed，不能伪造空表。

chain ledger改为两专家的有界loss向量，而不是把shadow硬塞进v9的“最多一个true recall”结构：

- slow loss保留所有仍有效证据；fast loss只保留当前高压episode的证据；
- 同一expert同一chain只保留首个/最强有界证据，不因多个后续块重复惩罚；
- finish时分别减去该向量的共同最小loss，只更新相对regret；`[1,1]`和`[0,0]`均不改变权重；
- rollback、unknown、partial geometry或capacity abort整链不提交；
- 不把shadow hit记作物理cache miss、Ghost recall或命中收益，它只是learner反馈。

复杂度硬预算：

| 项目 | 上限/复杂度 |
|---|---|
| candidate window | `max(64, 4*n)` physical keys；select `O(window)` |
| common `n=1` proposal | 单扫，无逐候选dict/wrapper/rank map |
| prefix frequency | 沿用最多65,536 exact key摘要；每ready/lookup摊销`O(1)` |
| evicted Ghost | 最多512项，摊销`O(1)` |
| resident shadow | 新增最多512项，摊销`O(1)`；不得用于selection |
| chain loss | 最多4096 generation、每generation两个expert常数统计 |
| learner/pressure/selector | `O(1)`；17个编译pressure bins只在feedback后重建 |

### 19.5 前沿方案适配判断

| 技术 | 可继承点 | 不可直接照搬/风险 |
|---|---|---|
| [LeCaR](https://www.usenix.org/system/files/conference/protected-files/hotstorage18/hotstorage18-paper-vietri.pdf) | LRU与频度专家、延迟regret、低缓存比例下优势扩大的目标行为 | 原版LRU/LFU与随机选择不直接优化连续prefix；v10保持确定性pressure mixer并加入事务/双侧删失反馈 |
| [CACHEUS](https://www.usenix.org/conference/fast21/presentation/rodriguez) | workload drift下互补专家和scan/churn意识 | 当前没有第三专家互补证据；多专家会放大Python与状态成本 |
| [GL-Cache](https://www.usenix.org/conference/fast23/presentation/yang-juncheng) | 明确指出simple-expert受专家质量和delayed reward限制；group信号可缓解稀疏 | 全量group clustering/训练超出本轮合同；若v10失败才作为下一独立方向 |
| [LHD](https://www.usenix.org/conference/nsdi18/presentation/beckmann) | 在线条件概率与hit-density提醒目标应是收益而非单一recency | 当前固定块和连续prefix不是通用Web object hit；不把prefix频度冒称LHD density |
| [TinyLFU](https://arxiv.org/abs/1512.00727) | 近期频度与衰减有助于抗一次性对象 | TinyLFU是admission；本轮只改victim proposal，不能偷改CPU/SSD准入 |
| [SIEVE](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo) | 简单、scan-resistant、命中热路径低成本 | hand/visited语义需要自己的resident队列；硬塞进64块LRU窗口不再是原算法 |
| [Learning-augmented LRU/LCR](https://arxiv.org/abs/2509.20979)与[Guard](https://arxiv.org/abs/2507.16242) | 用LRU作错误预测的安全底座、在线误差决定信任度、低额外开销 | DDL-SAVER没有next-use predictor，不能继承其1-consistency/robustness定理或论文性能数字 |
| [LAH](https://www.usenix.org/conference/osdi26/presentation/xia) | 学习低维heuristic参数、把重学习移出热数据面 | 本轮禁止新增异步数据面/外部模型；只继承“学习小控制量”而非实现 |
| [KVCache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) | KV复用高度倾斜、策略在受限容量更重要，支持压力下高频prefix保护假设 | 其request category/UID等信号在本合同中不可见，不能用tenant/场景标签复制 |
| [LRB](https://www.usenix.org/conference/nsdi20/presentation/song) | lightweight inference、受限内存、Belady边界适合作oracle分析 | 需要未来标签/训练；当前next-use只允许oracle侧，不进入在线policy |
| [CAKE](https://proceedings.iclr.cc/paper_files/paper/2025/file/dfae940651f3e690a12e19c874edad7c-Paper-Conference.pdf) | KV收益应按真实模型结构和目标评估 | 它做层内/序列内KV eviction，DDL-SAVER做跨请求完整逻辑prefix块替换，动作边界不同 |

### 19.6 Fast -> Candidate -> Release实施计划

**Fast实现面**严格限于：

- `src/saver/scoring/pace_learner.py`
- `src/saver/engine/pace_eviction.py`
- `src/integration/vllm/offloading/policy.py`
- `experiments/policy_replay/policies.py`
- 必要的factory/CLI/native snapshot身份与直接contracts/evaluation身份
- `tests/test_saver/test_core_executor_and_policy.py`
- `tests/test_saver/test_core_learning_and_runner.py`
- 直接策略合同、analysis与current status

不修改SSD、payload、allocator、ref、promotion、async、manager生命周期语义或vLLM源码。先写聚焦
测试再实现，测试矩阵只覆盖：双向shadow责任、actual Ghost责任、同链两边都错不漂移、scatter/
unknown/rollback censor、alternative后续真实淘汰、覆盖/512 overflow、fallback/partial apply、
multi-group完整闭合、prefix频度重复/衰减、低压LRU/高压分歧、生产/replay同义、snapshot
fail-closed。另补`n`不能由完整logical groups精确组成时fail closed的反例。

为提效，不先增加第二个source microbenchmark，也不重跑LRU/Belady/cost。聚焦测试通过后，只在
clean云端checkpoint上执行**一次**既有canonical calibration candidate：同Qwen3-4B、access SHA、
`1,073,479,680 bytes/455 blocks`、`logical_production_bounded`、CPU0、geometry和冻结外部cost；
LRU直接继承`97d063b6...33f8` authority。

Fast主要资格仍同时为：连续prefix相对LRU至少`+0.25 pp`，且冻结成本公式的
`net_prefix_saved`严格高于LRU。guardrail为fallback 0、decision total-wall P95不超过LRU `3x`、
状态有界、无未来信息、选择`O(window)`和生产/replay同义。任一双门失败立即No-Go，不repeat、
不追加seed/rate/8192、不换容量，也不因1–3x内速度退化单独否决显著主收益。

**Candidate**仅在Fast双门通过后：只重复candidate固定点，LRU仍不重跑；聚焦失败路径仍通过后
才运行一次预登记heldout。heldout也必须同时严格提高连续prefix和净节省，才允许申请原生A/B。

**Release**仅在heldout通过并另获Go后：同trace/arrival/resource/model/geometry/
`--workload-gpu-blocks`做原生LRU A/B，指标依次为有效上下文扩展倍数、sustainable request/token
goodput与吞吐、物理连续prefix/token hit、TTFT/E2E/平均访问延迟。前两项必须严格提高且物理
连续prefix不得回退；逻辑replay与cost proxy不得冒充原生结论。

### 19.7 新发现的代码/测试缺口与裁决

| ID | 缺陷 | 影响与处置 |
|---|---|---|
| D165 | 通用`_select_two_proposals`在最后一个logical group大于剩余`n`时用`min(remaining, group_size)`截取physical keys，而`record_eviction`在首个physical删除后即可登记logical Ghost | 当前canonical单group不受影响；v10实现前必须让无法由完整logical groups精确组成的proposal fail closed，并补非整除反例，禁止partial logical Ghost/shadow |
| D166 | 生产terminal `record_eviction_decision_closed`当前在summary模式直接返回，learner只有逐key`record_eviction`，没有可供双方案原子提交的非diagnostic闭合hook | v10不能在逐key路径提前创建shadow；应先执行engine finalize，再把diagnostic日志作为可选旁路 |
| D167 | v9 chain ledger将第二个`true`标为整链invalid，且只提交actual true mass；直接把resident shadow送入现结构会丢弃合法双侧证据，`[1,1]`还可能通过share产生无信息漂移 | v10改为两expert相对loss事务；相同loss不更新，unknown/rollback仍整链abort |

审计裁决：**shadow-only No-Go；“双侧resident-shadow + 连续prefix衰减频度proposal”获得实现
Go，但尚未实现，也未获得任何性能、heldout或原生执行授权。**

## 20. v10联合候选实现与Fast正确性闭合

v10已在`gzy@239261ae7aa9237920a041cf16850dabb36df3ac`之上按19.6节范围完成实现。当前准确
identity为`ghost-pace.v10`，scoring contract为
`pace.causal-prefix-frequency-bilateral-loss-two-proposal.v10`，compiled contract为
`pace.compiled-prefix-frequency-chain-clock-tier.v6`。公开算法名称是**Ghost引导的负熵正则乘法
权重更新**；源码、replay config和snapshot均未把它称作完整FTRL-Proximal。

实现闭合点如下：

- `PACEPrefixFrequencyTracker`只让干净request-chain finish提交的`prefix_hit`增加0–15绝对频度；
  unseen、scatter和unknown均为0证据，同频保持LRU顺序。时钟仍是opaque request generation，
  64 generation半衰期、最多4次bit shift、65,536 exact-key硬上限，候选读取摊销`O(1)`。
- `PACEResidentShadowTracker`最多512项，只记录alternative-exclusive且仍resident的逻辑key，
  从不参与selection。后续真实`prefix_hit`惩罚当时提出淘汰它的alternative expert；scatter、
  unknown、真实淘汰、覆盖、overflow和过期全部censor。
- `PACEChainCreditLedger`改为两expert相对loss：同expert同chain只保留最强scale，finish减去共同
  baseline；`[1,1]`与`[0,0]`不更新。当前同一高压episode才更新fast bank，跨episode证据只更新
  slow bank；unknown和rollback仍整链abort。
- `record_eviction`现在只暂存真实physical apply并censor旧shadow；`finalize_eviction_decision`
  只有在原始proposal、selected/applied顺序、全部physical apply和完整logical group size逐项闭合
  时，才同时发布selected-exclusive Ghost与alternative-exclusive shadow。generic multi-group不能
  精确组成`n`时直接fail closed，不再截断最后一组。
- production summary与diagnostic均先执行terminal finalize；逐physical telemetry准确标为
  `learner_staged`且不再冒充commit，terminal事件按实际logical Ghost发布数统计commit。replay在
  `logical_applied`终态执行同义发布，state digest与native snapshot同时绑定resident shadow。
- 常见单group、`n=1`仍只单扫最多64个LRU候选；通用路径上限仍为`max(64, 4*n)`，选择
  `O(window)`。低压硬走recency，高压才由既有fast/slow压力乘法权重和确定性轮转选择。SSD、
  payload、allocator、ref、promotion、异步数据面、manager生命周期和vLLM源码均未修改。

当前`src+experiments` diff SHA为
`5b6c9a60e2fa0482b1ce2614c6d2c229542320d20ce59520af90be566e300f6a`；含三份直接聚焦测试的
实现diff SHA为`aeecf7e17ecbc74b4767711ac59783f3c296d1498bfe191fc92c1211609f4134`。

### 20.1 聚焦验证与提效裁决

本地Python缺少pytest，因此执行型验证只在云端项目环境
`/root/miniconda3/envs/proj21-vllm/bin/python`进行。云端原有主仓库有用户未提交修改且落后远端，
全程原样保留；测试使用从精确`239261a`创建的隔离worktree，仅同步本候选文件。

最初两策略文件`-k pace`范围为31个唯一测试，首轮`22 passed, 9 failed`；失败均来自v9→v10
合同迁移的旧断言/fixture。按“同一前提失败不盲重跑”规则逐项修正后，先`7 passed`、再
`2 passed`，因此31项均有最终passing evidence，但没有为制造一个整齐总数再机械批量重跑。
随后两个非PACE命名的生产/回放边界为`2 passed in 8.57s`；新增replay双侧事务测试为
`1 passed in 7.59s`；终态metrics计数为`1 passed in 7.87s`。总计35个唯一聚焦测试具备最终
通过证据。后续只读diff审计修复历史trace兼容与错误术语后，分别重跑直接受影响测试，结果为
`1 passed in 8.52s`和`1 passed in 8.03s`。

本地目标compileall和`git diff --check`均exit 0；云端目标compileall通过，worktree自动Git发现
异常后使用精确`--git-dir/--work-tree`只读检查，`git diff --check`无输出。没有运行source
benchmark、canonical replay、heldout、原生A/B、goodput、容量搜索或矩阵，也没有重跑冻结
LRU、Belady或cost。

### 20.2 新发现的实现/测试缺陷

| ID | 缺陷 | 影响与处置 |
|---|---|---|
| D168 | 两处旧测试仍假定`scatter_hit`会提高v9纯度utility并据此保护对象 | v10的目标是未来连续prefix，scatter必须为0证据；fixture改为对真正应保护的head提交`prefix_hit`，没有放宽算法断言 |
| D169 | 手工native PACE fixture遗漏新增`resident_shadow`快照 | strict reconstruction正确fail closed；fixture补齐真实snapshot字段，未给生产代码增加空状态fallback |
| D170 | 逐physical `record_eviction`已改为terminal staging，但旧遥测仍写`learner_committed=True` | 会夸大logical学习提交；新增`learner_staged`，逐physical commit为false，terminal事务按真实Ghost数聚合 |
| D171 | v10字段机械重命名使decision validator对历史v7–v9也错误要求`prefix_frequency` | 会破坏只读旧工件；validator改为按reason版本选择历史`prefix_utility`或当前`prefix_frequency`，新增v9兼容断言 |
| D172 | 云端隔离worktree的普通Git自动发现本轮末尾返回“Not a git repository”，但worktree metadata和主仓库均仍存在 | 不修、不覆盖脏主仓库；使用明确git-dir/work-tree完成只读diff check。pytest与compileall不依赖该发现路径，不能把此环境问题写成代码失败 |

实现裁决：**v10 Fast正确性门通过，可以形成clean源码checkpoint并执行一次冻结canonical
candidate；尚无任何性能收益结论，也不授权Candidate repeat、heldout或原生A/B。**

### 20.3 唯一canonical Fast结果与停止裁决

v10形成并推送clean checkpoint
`92e8d179787b68d9c7f5e9ba60a488d928a7ebaf`。云端从该精确commit创建clean detached worktree
`/root/autodl-tmp/proj21-v10-canonical-92e8d17`，唯一candidate固定CPU 0、
`PYTHONHASHSEED=0`、容量`1073479680`、`logical_production_bounded`及access SHA
`422ace7f...a688b`。LRU、Belady和cost均直接继承`97d063b6...33f8` authority，没有重跑。

唯一Fast结果：

| 指标 | 冻结LRU | Ghost-PACE v10 | 差值/裁决 |
|---|---:|---:|---:|
| ordinary hit tokens | `1,168,704` | `1,168,192` | `-512` |
| continuous-prefix tokens / rate | `1,168,704 / 59.443359375%` | `1,166,080 / 59.309895833%` | `-2,624 / -0.133464 pp` |
| decision select sum | `0.536348026 s` | `4.722655088 s` | `+4.186307062 s` |
| decision total-wall sum | `55.131961296 s` | `70.065292745 s` | `+14.933331449 s` |
| decision total-wall P95 | `1.295734 ms` | `1.603223 ms` | `1.237308x`，guardrail通过 |
| 外部冻结成本净节省 | `16.774036394 s` | `1.679260013 s` | `-15.094776381 s`，主门失败 |
| fallback | `0` | `0` | 通过 |

净值沿用冻结LRU反推的`61.526269859 us/continuous token`，少`2,624`连续tokens损失
`0.161444932 s`，额外decision total-wall损失`14.933331449 s`。这仍只是逻辑成本代理，不是原生
上下文扩展、吞吐、TTFT/E2E或GPU性能。

分段结果与v9逐字相同：cold_start、learn、adapt及agent、code_scan、cold_hot_migration、
conversation、rag全部与LRU持平；recall与shift各连续`-1,312`、普通`-256`，合计全部落在
multi_tenant的连续`-2,624`、普通`-512`。因此候选再次在用户最关心的高压/资源受限场景失败。

route audit排除了“策略其实退化为LRU”的解释：49,413次decision中prefix-frequency选择8,837次，
覆盖五个phase和六类场景；与LRU共有的49,374个event中19,016个selected不同，prefix-frequency
路径有8,816次相对LRU改变victim。v10相对v9也有1,881次selected变化、1,858次candidate window
变化，但overall、全部phase和全部scenario命中仍逐字相同。说明联合改革确实改变了路由，却没有
提取到能预测**未来连续prefix复用**的信号；当前瓶颈仍是proposal信号质量，不是Python速度、
fallback或在线学习适应能力是否生效。

工件目录`/root/autodl-tmp/ghost-pace-v10-fast-92e8d17`已通过`sha256sum -c`。decision、summary、
run manifest、evaluation、route audit、Fast adjudication、command evidence和目录manifest SHA
分别为`88acc96f...80d`、`a6e13ea5...0d6`、`4e1ad041...781`、`0b00e023...6af`、
`847bf5ba...f05`、`a4c4aa66...e0a`、`eda394ff...cbf`和`a9b101c2...1bd`。

新增缺陷/瓶颈记录：

| ID | 缺陷 | 影响与处置 |
|---|---|---|
| D173 | absolute prefix frequency与双侧shadow使v10相对v9改变1,881次选择，但所有命中分段完全相同，且相对LRU仍只在multi-tenant产生负差 | v10 Fast No-Go；禁止repeat和常数微调。下一任务只读审计group-level/chain-level因果特征，形成明确上行机制前不实现v11 |

最终裁决：**Ghost-PACE v10为Fast No-Go。立即停止，不repeat、不进入heldout、原生A/B、goodput、
容量搜索、完整消融或矩阵；LRU/Belady/cost继续不重跑。**

## 21. v10后group-level因果特征审计与v11改革规划

### 21.1 只读证据与边界

本轮没有调用任何policy、没有生成新decision，也没有重跑LRU、Belady或cost。云端只读脚本用
冻结LRU decision trace重建其事实resident轨迹，在每个决策的原64块窗口内比较过去已观测特征，
oracle sidecar只在离线端提供“候选下一次出现时仍可支持的后续连续块数 / 下一请求代际间隔”标签。
它是一跳frozen-trajectory诊断，不是反事实policy replay，更不证明原生上下文扩展或吞吐。

- repository authority：`gzy@39a5446362f25a369af938d4736164a67451f1a9`；
- access SHA：`422ace7f...a688b`；冻结LRU decision SHA：`b8574af3...326c`；oracle SHA：
  `68b68bac...3fb`；
- 输出：`/root/autodl-tmp/ghost-pace-v10-feature-audit-39a5446/prefix-feature-audit.json`，
  SHA `6f375ef04336f7c9cc730a7a5191fb9776687fbed6a6d84be5ff9636170529b1`；
- 重建闭合：122,880 accesses中73,044 hit、49,836 miss；49,381个decision、3,160,384条
  candidate row逐项核对，全部窗口恰为64项，且49,381个冻结LRU victim均按原轨迹删除；
- 因果状态只在已经结束的请求边界提交；phase/scenario只作事后切片，策略不可见。

### 21.2 结果与正确解释

下表的cost越低越适合淘汰；`oracle tie`表示该特征在当前窗口选到oracle最小cost的比例。所有
proposal都只在冻结LRU窗口做一步选择，`changed`不是滚动命中收益。

| proposal | mean cost | mean regret | oracle tie | changed vs LRU | cost sum Δ vs LRU |
|---|---:|---:|---:|---:|---:|
| position-head保护 | 1.516348 | 0 | 100% | 48,933 | -136,893.177 |
| past suffix mean | 1.516348 | 0 | 100% | 48,933 | -136,893.177 |
| chain value组合 | 1.516348 | 0 | 100% | 48,954 | -136,893.177 |
| prefix support max/total | 1.529508 | 0.013160 | 97.610% | 21,390 | -136,243.326 |
| last prefix support | 1.537449 | 0.021101 | 96.450% | 21,375 | -135,851.211 |
| v10 absolute prefix frequency | 2.718186 | 1.201838 | 82.663% | 13,555 | -77,545.228 |
| access count | 3.452254 | 1.935906 | 79.763% | 8,696 | -41,296.198 |
| LRU | 4.288531 | 2.772183 | 73.231% | 0 | 0 |

`prefix_support_total`相对LRU在12,535个窗口更好、36,846个相等、0个更差；cold/learn/shift/
adapt/recall和六类scenario的cost切片也全部下降。它比v10 frequency多覆盖7,835个有辨识力的
改选窗口、增加4,336个严格优于LRU的窗口，且regret从1.201838降到0.013160。这是“每次prefix hit值多少连续后缀”比“发生过多少次
prefix hit”更直接的正证据。

但前三项的100%不能解释成可泛化神谕：canonical合成trace的大量64块窗口由同一长请求的连续
尾段组成，而离线label本身随token位置单调；例如第一个replacement窗口的早期候选来自同一
`trace-00001`的token 3952、3968、…连续尾块。于是“保护头部”在该label上几乎是定义性答案，
`past_suffix_mean`和旧静态frontier也随之塌缩为同一排序。它们只证明连续目标必须计入边际后缀
损失，不能单独证明一个新策略；纯position方案会复活v6静态frontier，创新性和跨trace证据都
不足，禁止作为v11 release候选。

### 21.3 前沿方案的适配裁决

| 原始工作 | 可继承点 | 与本合同冲突/风险 | 本轮裁决 |
|---|---|---|---|
| [KVCache Cache in the Wild（USENIX ATC'25）](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) | 生产trace显示reuse按请求类别更可预测，策略同时使用reuse probability、短寿命和更高head优先级；论文报告相对LRU/LFU命中约+3.9%、平均响应时间最高改善41.4% | DDL-SAVER Fast没有请求类别；离线profile不能伪装在线信号，纯head又受本trace结构混淆 | 继承“预测概率×连续位置价值”，概率必须来自已完成链在线统计 |
| [GL-Cache（FAST'23）](https://www.usenix.org/conference/fast23/presentation/yang-juncheng) | group聚合能增加稀疏信号并均摊学习成本；组效用本质为成员未来价值之和 | 原实现按写入时间分组、XGBoost周期训练并merge淘汰数百/数千对象，会改候选集合且超出64窗 | 只继承“链事务聚合价值”，不复制聚类、训练或group eviction |
| [SAECache](https://arxiv.org/abs/2605.18825) | 面向LLM prefix，用在线反馈学习token/queue价值；异构负载下固定参数可能严重退化 | 需要语义token类型和多队列，当前生产/回放均没有同义语义标签；2026预印本尚非本项目证据 | 保留在线适应思想；本轮只用结构性、已完成prefix结果，不接语义分类器 |
| [CacheWise](https://arxiv.org/abs/2606.16824) | 同session多块共享一次预测，直接优化agent session完成时间；论文报告eviction降2–2.6x、session完成最高3.5x | 需要session/tool name/arguments、周期性重建全部unreferenced heap并改scheduler，违反无request ID、无full-resident扫描和本轮scope | 证明group-level相对reuse顺序值得研究，但不能直接照搬 |
| [PBKV](https://arxiv.org/abs/2605.06472) | 对动态agent调用做保守多步预测，目标直接是吞吐/复用 | 需要workflow上下文预测、prefetch与未来agent候选，当前PolicySignals无此边界 | 留作有独立信号合同后的更高层路线，不进入v11 |
| [PrefixShield](https://arxiv.org/abs/2608.01657) | 明确区分对象价值和制造淘汰压力的group责任，正中当前multi-tenant唯一负差 | 需要tenant/group debt、admission/promotion接线并修改vLLM，触碰本轮禁止边界；论文刚发布 | 作为后续独立admission责任方向，不用它绕过当前replacement合同 |

LeCaR/CACHEUS/LHD/SIEVE/TinyLFU的既有裁决不变：保留双专家、因果Ghost和价值密度直觉；不复制
全cache结构、随机采样、随机专家选择或普通对象hit目标。

### 21.4 推荐v11：事务化已观测边际prefix覆盖

v11唯一值得实现的proposal命名为`marginal_prefix_coverage`（MPC，已观测边际prefix覆盖）：

1. 完整logical KV-group在真实ready后，按opaque generation暂存`logical_content_id`、已知
   `token_start`和`prefix_hit/scatter_hit/unknown`；当前请求结束前不可见。
2. clean finish按已观测位置形成连续prefix长度`L`。对第`i`个真实prefix hit，只提交
   `L-i`个“若该块丢失将同时失去的连续块”作为bounded support；scatter、miss、unknown、
   rollback和不完整group贡献0或整链abort。这里的`L`已经发生，不是未来请求长度。
3. 每content只保存有界、按request-generation惰性衰减的support mass，再编译为小整数tier；
   未见support为0并与LRU稳定tie。不能把`token_start`本身、phase/scenario、tenant/request ID、
   next-use或未来fanout送入排序。
4. `recency`仍给出LRU方案，`marginal_prefix_coverage`在同一64块窗口中淘汰最低support tier并以
   LRU tie-break；低压仍硬LRU，高压仍由现有双专家weighted-fair selector和Ghost引导的负熵
   正则乘法权重更新选择方案。
5. v10 terminal selected/applied、selected Ghost、alternative resident shadow、相对loss、
   fast/slow pressure memory和删失语义全部保留，只替换错误的单块绝对频度proposal。

这不是纯LRU：LRU只是一个可退回专家；MPC直接按过去已实现的连续上下文边际价值重排窗口。它也
不是旧v6静态frontier：冷对象没有位置先验保护，只有已完成请求中真实prefix support才能增加
价值。预期行为是低压/低竞争时接近LRU，高压replacement频繁时由更密集的chain support和因果
Ghost更快把权重移向有效专家；这仍是假设，必须由Fast双门证伪。

复杂度预算：选择保持一次`O(window<=64)` min-scan、常见single-group/`n=1`不构造逐候选dict；
每result stage摊销`O(1)`，clean finish `O(该请求结果数)`；content状态仍hard cap 65,536，pending
chain/result各4096，Ghost/shadow各512，专家/pressure状态`O(1)`；禁止full-resident扫描。

### 21.5 Fast → Candidate → Release

**Fast实现面**：只改`src/saver/scoring/pace_learner.py`、`src/saver/engine/pace_eviction.py`、
`src/integration/vllm/offloading/policy.py`、`experiments/policy_replay/policies.py`及其直接contract/
native adapter；聚焦测试只在`tests/test_saver/test_core_learning_and_runner.py`和
`test_core_executor_and_policy.py`增加事务、位置、multi-group、rollback、production/replay同义、
快路径与历史snapshot反例。不得改SSD、payload、allocator、ref、promotion、异步数据面或vLLM。

正确性闭合后只允许一次冻结canonical candidate：同access SHA、Qwen3-4B模型身份、480×4096、
suffix128/output32、capacity 1,073,479,680 bytes/455块、`logical_production_bounded`、CPU0、
`PYTHONHASHSEED=0`和现有cost profile。纯LRU不重跑，carry-forward
`1,168,704` continuous tokens、`59.443359375%`、P95 `1.295734 ms`、净节省
`16.774036394 s`及authority SHA `97d063b6...33f8`。

Fast主门同时为：continuous-prefix至少比LRU `+0.25 pp`，且冻结外部成本下净节省严格高于LRU。
guardrail为fallback 0、decision total-wall P95不超过LRU `3x`、状态/临时空间有界、无未来泄漏、
窗口不超过64且生产/replay语义一致。任一失败立即No-Go，不repeat、不调tier/半衰期/先验，不加
seed/rate/8192或换容量。

只有Fast双门通过，Candidate才重复candidate固定点一次（LRU仍不重跑）并跑受影响失败路径；重复
仍同时严格提高连续prefix和净节省后，才可另行Go进入heldout。heldout通过后才允许原生Linux A/B，
其主要指标依次为有效上下文扩展倍数、goodput/吞吐、物理连续prefix命中，TTFT/E2E和decision
wall只作次级指标/`3x` guardrail。Release才补完整门禁与必要原生资格；逻辑回放始终不得冒充上述
原生结论。

新增缺陷/证据限制：

| ID | 缺陷/限制 | 处置 |
|---|---|---|
| D174 | 两份稳定policy合同仍公开写v9 identity、prefix utility和单侧Ghost事务，已与v10源码/current-status不一致 | 本轮仅文档修正为v10 frequency、terminal bilateral loss；不改源码 |
| D175 | feature-audit JSON的`oracle_label`文字误写成“generation gap times suffix”，而`primary_cost`及字段实际声明为`suffix / gap`；且本次一次性只读脚本未形成可复跑仓库命令 | 工件降级为路线筛选证据，不作Candidate/Release资格；不为修文字重复扫描1 GB trace，后续正式driver必须版本化公式与命令 |
| D176 | canonical合成trace令position/past-suffix/旧chain-value在一跳oracle上100%并列，无法区分结构先验和真实预测 | 禁止把纯position结果写成算法收益；v11只采用真实已完成prefix support，Fast通过前不得看heldout |
| D177 | v11定向policy replay合同测试仍断言旧的`compiled utility`错误文本 | 实现已按current contract fail closed为`compiled coverage`；只修测试期望并重跑原失败命令一次，不放宽字段或异常条件 |
| D178 | v11初版生产接线把content首次见到的`state.token_start`送入当前请求事务，而replay使用当前event位置 | 同content跨请求换位会误判乱序并整链abort；改为coordinator当前请求position×block tokens，新增换位聚焦测试，未把位置本身用于评分 |
| D179 | LRU窗口一跳审计中的`prefix_support_total`高oracle tie没有转化为滚动回放continuous-prefix收益 | 将D176之外再明确一层证据缺口：局部victim label排序不能替代闭环resident演化；后续信号必须证明与LRU互补，不能继续据一跳分数直接实现 |

## 22. v11实现与唯一Fast裁决

v11已在`a81879cc2d7ee3d1ef929a589b6544e45a57e2a4`实现，合同/测试修正后的clean运行提交为
`e6901b2915ae7217685cea02cee80406870ba71e`。当前实现只替换策略层：leading continuous prefix
在clean request finish后给第`i`个真实prefix hit提交`L-i` support，按64个request generation
惰性衰减为4-bit tier；选择仍限当前64块LRU窗、`O(window)`、低压硬LRU，terminal Ghost/shadow
和fast/slow负熵正则乘法权重更新保持不变。SSD、payload、allocator、ref、promotion、异步数据面
和vLLM源码均未改。

正确性证据来自云端原生Ubuntu隔离worktree：两份PACE聚焦范围`32 passed, 45 deselected`；
定向policy replay总合同最初仅因D177旧错误文本失败，修复后按原命令只重跑一次并`1 passed`。
本地缺`pytest/torch`，没有为补齐表面门禁临时安装依赖；云端使用既有
`/root/miniconda3/envs/proj21-vllm`环境。生产/回放位置换位问题D178由同一聚焦范围闭合。

唯一canonical candidate固定CPU0、`PYTHONHASHSEED=0`、480×4096、suffix128/output32、455块、
`logical_production_bounded`、access SHA `422ace7f...a688b`；LRU/Belady/cost运行数均为0，LRU仍
引用authority SHA `97d063b6...33f8`。结果如下：

| 指标 | 冻结LRU | v11 MPC | 差值/倍率 |
|---|---:|---:|---:|
| continuous-prefix tokens | 1,168,704 | 1,168,704 | 0 / `+0.000000 pp` |
| ordinary hit tokens | 1,168,704 | 1,168,816 | +112 |
| decision select elapsed sum | 0.536348 s | 4.271200 s | `7.963486x` |
| decision total-wall sum | 55.131961 s | 62.026025 s | `1.125047x` |
| decision total-wall P95 | 1.295734 ms | 1.465856 ms | `1.131294x` |
| fallback | 0 | 0 | 通过 |
| 冻结外部成本净节省代理 | 16.774036 s | 9.879973 s | -6.894063 s / -41.099609% |

全部phase和六类场景的continuous-prefix tokens均与LRU逐字相同；112个普通hit只出现在
`shift/multi_tenant`，属于首缺口后的scatter，不提升有效连续上下文。MPC方案实际选择12,479次，
另有36,583次高压recency和312次低压硬LRU，因此结果不是“新专家没有被选中”。它说明MPC与
LRU在真正影响连续prefix的滚动窗口中仍高度共线，频繁改路由只交换了后缀散点命中；D179成立。

工件位于`/root/autodl-tmp/ghost-pace-v11-fast-e6901b2/`：decision、summary、run manifest、
evaluation SHA依次为`d838c074...1abf`、`462658cb...6e4`、`87d83bc8...f26`、
`7f8819f6...8b4f`。`decision_cpu_ns`仍是`perf_counter_ns`选择区间墙钟elapsed；净节省继续是
冻结外部逻辑成本代理，不是GPU、上下文扩展、goodput或原生性能。

Fast主门要求continuous-prefix至少`+0.25 pp`且净节省严格高于LRU；v11两门均失败，故裁决为
**No-Go**。停止在一次candidate：不repeat、不调tier/半衰期/先验/selector credit/Ghost容量，
不进heldout、原生A/B、goodput、容量或矩阵。下一步只允许从既有工件审计与LRU互补的高压
scan-resistant时序信号；若仍只能得到位置先验或与LRU共线的累计量，应停止策略层微调。

## 23. v11后时序信号审计与v12 Fast Go

### 23.1 exact-key hazard为什么不值得实现

本轮只读重建冻结LRU resident路径，没有调用policy、没有生成新decision，也没有重跑LRU、Belady、
cost或v11。49,381次事实淘汰中，36,162个victim在trace内没有再次出现；13,219个被召回的victim
里，只有104个召回直接形成请求第一个缺口，13,115个出现在首缺口之后。也就是说，被召回本身几乎
总是scatter事件；只优化普通reuse很容易重复v11“路由活跃但连续prefix不变”的失败。

首缺口后的实际suffix中，17,852块来自先前真实淘汰，31,984块是此前未淘汰的cold内容；按历史
access count分为`1次=4,820、2次=3,124、3次以上=9,908`，按phase为
`cold/learn/shift/adapt/recall=607/4,142/3,882/4,622/4,599`，六场景为
`agent/code_scan/cold_hot/conversation/multi_tenant/rag=1,774/3,153/2,957/3,584/3,700/2,684`。
这些是未来离线结果，只用于判断信号是否值得实现，绝不进入policy。

在13,219个后来召回的事实LRU victim上，以“是否造成首缺口”为label：exact-key访问次数AUC
`0.555898`、LRU inverse age `0.593051`、最后/平均reuse interval deadline分别为
`0.506105/0.529063`，只对稳定interval使用deadline反而为`0.465239`。正例过少且周期信号接近
随机，故reuse-rate、deadline、稳定度和MPC margin微调全部No-Go。

### 23.2 已完成链锚时钟的互补证据

第二组审计只使用**先前已经clean finish的请求**建立content链关系和finish generation。`h=0`
仅把每个content的最近使用时刻统一到请求完成边界；`h>0`再让content查询自身和最近`h`个已观测
上游content的finish时钟，取最新值。当前pending请求不可见，request ID、phase、scenario、未来
长度和未来label均没有进入特征。

纠正D180后，以同一104个首缺口正例和13,219个召回victim计算：

| 信号 | AUC |
|---|---:|
| event级LRU inverse age | `0.593051` |
| 请求finish recency，`h=0` | `0.652911` |
| 链锚finish recency，`h=4` | `0.806414` |
| 链锚finish recency，`h=8` | `0.799316` |
| 链锚finish recency，`h=16` | `0.787478` |
| 链锚finish recency，`h=32` | `0.763999` |
| 链锚finish recency，`h=64` | `0.715943` |

预先用于鲁棒性切片的`h=16`在五阶段均优于LRU：
`cold/learn/shift/adapt/recall=0.957/0.716/0.838/0.751/0.842`，对应LRU为
`0.474/0.548/0.685/0.557/0.616`；六场景的链锚AUC为
`agent/code_scan/cold_hot/conversation/multi_tenant/rag=0.850/0.816/0.775/1.000/0.743/0.682`，
对应LRU为`0.688/0.617/0.666/0.743/0.520/0.543`。cold只有3个、各场景也只有9–26个正例，
这些绝对值不能作泛化结论；它们只说明“已完成链的局部前缀近期被用过”比单块LRU更可能预告后续
连续扩展，且没有明显单一phase/scenario反例。

证据仍有三层硬限制：只比较事实LRU淘汰者，存在survivor/counterfactual缺口；AUC区分首缺口和
post-break召回，不等价于滚动resident演化或continuous tokens；全部结果来自calibration，horizon
不能在heldout上调参。因此它只授权一个最小Fast候选，不能写成命中、上下文扩展或吞吐收益。

### 23.3 数据/审计缺陷记录

| ID | 缺陷/限制 | 影响与处置 |
|---|---|---|
| D180 | 第一版local-anchor计数按每个candidate映射重复增加同一anchor request count，而不是每个distinct anchor/request只加一次 | 计数型`count/age` AUC被高估；立即降级该结果并完成纠正审计。finish timestamp只取最近clean finish，不受重复计数影响；v12不使用count |
| D181 | first-break正例只有104个，且审计只覆盖事实LRU victim | 分阶段/场景绝对AUC方差很大，也看不到策略改选后的反事实resident路径；只作方向筛选，唯一canonical Fast承担闭环证伪 |
| D182 | 本轮是一次性只读云端脚本，未形成版本化driver和可复跑artifact | 不把结果升级为Candidate/Release证据，也不为补工件重复扫描；若v12通过Fast，Candidate前再把必要审计公式固化 |
| D183 | v12第一版把链锚年龄压成4-bit inverse-log2 tier | 聚焦microtrace中age 18–20被压成同一tier，链锚proposal退化为LRU；首次云端范围为`28 passed, 4 failed`。没有改测试绕过，而是改为精确`[0,2^63-1]`完成时钟；常见单victim单扫，通用路径用8趟固定radix保持`O(window)` |
| D184 | 一次机械测试名替换把14个`def test_...`前缀暂时破坏为`def 1v12_...` | 本地`compileall`在任何pytest/性能运行前捕获并修复；没有形成false pass、工件或性能结论。后续版本迁移只用目标patch并先做语法检查 |
| D185 | v11测试fixture残留旧字段、旧事件序号和旧role-driven专家分歧 | 首轮失败还包括生产fixture多提交一代、`tiers`硬编码、旧victim/meta断言；长回放合同又曾依赖v11 role信号制造分歧。fixture已改为v12 `clocks`、精确generation闭合、提交后探针及“历史锚被新请求刷新”的因果分歧；最终聚焦`32 passed, 45 deselected`，总回放合同`1 passed` |
| D186 | 使用`rsync -aR`向root创建的隔离云端worktree传3个文件时保留了本地owner，导致worktree顶层变为`coder`而`.git`仍属root | Git按dubious ownership拒绝，暂停前的最终复测未启动。源码/测试SHA与本地逐字核对后，仅用单命令`git -c safe.directory=<隔离路径>`审计；未写全局配置、未改云端脏主仓库。后续传输禁止保留owner，项目Python也始终用绝对Conda路径 |
| D187 | 云端重启后`/root/autodl-tmp`旧calibration工件出现“元数据可见、内容/目录块读取不返回” | v11 manifest可`stat`为3814 bytes，但`head`/SCP一度停在首字节；旧calibration目录读取和`lsblk`也不返回。XFS仍rw且约25 GiB可用，RAID1为`[UU]`，容器无权读取kernel buffer，故不能诊断根因或声称文件损坏。读取恢复后，access/manifest/LRU authority三个完整SHA先闭合，唯一candidate和source-first analyzer均exit 0；没有重生成authority。之后optional route-count读取又间歇停滞，降级为N/A，不影响主门裁决 |
| D188 | preflight用`grep -F "[e]xperiments.policy_replay replay"`检查活动进程 | `-F`令常用的`[e]`自排除技巧失效，命令匹配自身并错误输出`ACTIVE_REPLAY`；它在任何output dir创建或candidate启动前exit 3。改为按`comm`限定Python并用正则`[.]`排除探针文本，随后只启动一次candidate。运行数没有增加 |

### 23.4 推荐v12：事务化链锚时钟

v12唯一proposal命名为`transactional_chain_anchor_recency`：clean request finish后，每个content只
记录自身最近finish generation及该请求中最近4个上游content ID；选择时在同一64块LRU窗口查询
自身和这4个anchor的最近finish，取精确63-bit最大时钟，保护最新、淘汰最旧，完全相同则按LRU
稳定tie。常见单victim路径每candidate一次有界查询；多victim/多group路径用8趟固定8-bit稳定
radix对精确时钟排序，仍为`O(window)`；content最多65,536项，每项最多4个anchor，pending chain/result
各4096，Ghost/shadow各512，不建无界反向图、不扫full resident。

选择`h=4`是因为它是最小非零局部范围且在本审计aggregate最高；本轮把它固定为单一Fast点，明确
禁止在失败后扫`0/8/16/32/64`。它不保护静态token位置，也不在当前请求中提前暴露head：只有过去
完整链学到的邻接和后来完成的短链重访，才能把新鲜度传播给潜在延伸内容。因此它不是纯LRU或旧
frontier，而是一个有界在线链图上的因果group recency专家。

recency仍给出LRU proposal；低压硬LRU，高压由既有Ghost双侧terminal反馈、selected/applied闭合、
resident shadow、fast/slow pressure memory和“Ghost引导的负熵正则乘法权重更新”在两proposal间
在线适应。禁止把它公开为已证明的完整FTRL-Proximal。预计低压与LRU持平，高压/资源受限时才因
链锚预测逐步占优；这仍是假设。

### 23.5 Fast → Candidate停止门

Fast只修改PACE learner/engine、production/replay adapter、直接policy合同和两份PACE聚焦测试。
先验证clean-finish可见性、失败/rollback/乱序整链abort、同content换位、4-anchor/state上限、历史
v11只读、production/replay digest同义及64窗稳定tie；不跑SSD、restart、MLT或无关数据面测试。

正确性闭合后只运行一次冻结canonical v12 candidate；LRU/Belady/cost全部carry-forward。主门仍为
continuous-prefix相对LRU至少`+0.25 pp`，并且冻结外部成本下净节省严格高于LRU；guardrail为
fallback 0、decision total-wall P95不超过LRU `3x`、有界状态、无未来泄漏和生产/replay同义。
任一失败立即No-Go，不repeat、不扫horizon、不调MWU/Ghost/pressure常数。只有Fast双门通过才允许
Candidate重复candidate一次；Candidate再次同时提高两项主指标后，才能另行Go进入heldout，之后才
允许原生有效上下文扩展、goodput/吞吐和物理连续prefix A/B。

本路线新增总停止条件：v12是链锚/Ghost-PACE渐进改革的最后一次廉价证伪。唯一Fast任一主门失败
即终止该路线，不做v13式信号、horizon、权重或成本微修补；后续只允许另行审计并书面Go的策略
结构级改革。

## 24. v12唯一Fast裁决与结构改革入口

### 24.1 固定身份与工件

v12在clean `b9ed45b3e85df87fc10fc140acb9a01cbe999a58`、CPU 0、`PYTHONHASHSEED=0`上只运行
一次candidate。输入继续是480×4096、suffix128/output32、455块、
`logical_production_bounded`：access/manifest SHA分别为`422ace7f...a688b`与
`330274b4...fba8`。LRU只读authority SHA为`97d063b6...33f8`；LRU/Belady/cost运行数均为0。

工件位于`/root/autodl-tmp/ghost-pace-v12-fast-b9ed45b/`。decision、summary、run manifest、
no-cost evaluation、Fast adjudication SHA依次为`773fa32d...8475`、`00cbb1b4...887b`、
`b1ed23d8...6b9a`、`a48a12ec...eb88`、`7b06d2de...5614`；五文件manifest自身SHA为
`983e7e0e...51b1`。replay与source-first analyzer均exit 0，fallback为0，repository clean。
首次candidate没有expected semantic SHA，故`semantic_stable=false`；双主门已经失败，不能为补
该资格repeat。`decision_cpu_ns`仍是`perf_counter_ns`墙钟elapsed，不是进程CPU time。

### 24.2 结果与停止裁决

| 指标 | 冻结LRU | v12 chain anchor | 差值/倍率 |
|---|---:|---:|---:|
| ordinary hit tokens | `1,168,704` | `1,168,704` | `0` |
| continuous-prefix tokens | `1,168,704` | `1,168,704` | `0 / +0.000000 pp` |
| decision select elapsed sum | `0.536348 s` | `6.562159 s` | `12.234889x` |
| decision total-wall sum | `55.131961 s` | `74.697260 s` | `+19.565298 s / 1.354881x` |
| decision total-wall P95 | `1.295734 ms` | `1.935526 ms` | `1.493768x`，guardrail通过 |
| fallback | `0` | `0` | 通过 |
| 冻结外部成本净节省代理 | `16.774036 s` | `-2.791262 s` | `-19.565298 s` |

continuous主门要求至少`+0.25 pp`，实际为0；净节省又严格低于LRU，两门均失败。v12据此为
**Fast No-Go**。没有Candidate repeat、heldout、native A/B、goodput、容量或矩阵。逻辑结果不能
冒充有效上下文扩展或吞吐，但已足以证伪本次replacement微改革。

最终解释不再是“信号没路由”或“速度超过3x”：P95 guardrail通过，普通与连续命中却都没有增加，
同时多出`19.565298 s`总墙钟。只读AUC `0.806`没有穿越factual-victim、survivor和滚动resident
反事实缺口；它再次证明一跳标签不能代替闭环缓存演化。按预登记停止条件，v1–v12全部冻结，禁止
`ghost-pace.v13`、horizon/权重/Ghost常数微调或旧信号复活。

### 24.3 下一条结构路线的审计合同

下一路线不再在LRU与单一手工proposal之间整计划轮转。只读入口审计先评估一个固定维度
candidate-local rank aggregation/pairwise ranker：LRU只作低压保险；高压在当前64块窗口内用
`d<=8`个已完成、因果可见的时序/生存/scan-churn/pressure特征逐候选评分，并由terminal
first-break Ghost与retained-prefix-hit成对反馈事务更新负熵正则乘法权重。选择预算固定为
`O(window*d)`单扫；状态、pending反馈和临时空间全部有硬上限。

这只是结构审计入口，不是实现Go。必须先用冻结calibration工件证明：组合信号在滚动resident闭环
中相对LRU有跨phase/scenario的连续prefix headroom，不依赖静态token position、request/tenant ID、
phase/scenario、窗口外resident或未来标签，并且首缺口正例足够支持更新。若仍只有一跳AUC、稀疏
104正例或与LRU共线的排序，路线在实现前No-Go。通过后才另立非`ghost-pace.v13`身份、合同、聚焦
测试和唯一Fast；SSD、payload、allocator、ref、promotion、异步数据面和vLLM源码继续不动。
