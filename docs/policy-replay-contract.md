# 策略回放Stage 0与评估合同

本文冻结DDL-SAVER阶段0的离线策略实验边界。目标是给策略实现者提供确定、可复核且不泄漏
未来信息的CPU replacement输入；它不模拟完整vLLM并发服务，也不把离线命中冒充物理恢复、
吞吐或有效上下文扩展。

当前版本只覆盖CPU replacement。SSD backing/load/prefetch和W-TinyLFU admission不在v1
实现范围；当前producer为`ghost-pace.v12`，只在同一当前窗口混合两个完整victim proposal，
不等于通用expert-policy mixer。`ghost-pace.v1`至`ghost-pace.v11`仅作为既有只读工件身份，当前factory必须拒绝
重建。

## 1. 工件与身份

阶段0基础层和评估层使用以下版本化工件：

| schema | 作用 | 是否可由策略读取 |
|---|---|---|
| `saver.policy-access-stream.v1` | 固定trace产生的逻辑访问需求 | 是 |
| `saver.policy-oracle-labels.v1` | next-use、Belady和连续prefix收益 | 否 |
| `saver.policy-decision-trace.v1` | 决策输入快照、victim和策略开销 | 只读自身历史反馈 |
| `saver.pace-feedback-ledger.v1` | Ghost-PACE v4冻结direct replay反馈诊断 | 否；只作事后审计 |
| `saver.policy-cost-profile.v1` | 旧recompute/SSD成本；兼容读取但无净收益资格 | 仅decision前已观测字段 |
| `saver.policy-cost-profile.v2` | 增加CPU→GPU load并绑定raw samples SHA | 仅decision前已观测字段 |
| `saver.policy-physical-reconciliation.v1` | 原生source与GPU completion对账 | 否；只作事后验收 |
| `saver.policy-eval-run.v1` | 一次回放的代码、trace、geometry、策略和成本身份 | 否；只作 provenance |
| `saver.policy-evaluation.v1` | 普通命中、连续前缀、决策开销和净收益 | 否；只作事后分析 |
| `saver.policy-comparison.v1` | candidate相对LRU与bounded Belady的门禁 | 否 |
| `saver.policy-window-analysis.v1` | 同策略full/bounded决策逐事件流式对齐 | 否；只作跨mode诊断 |
| `saver.policy-window-comparison.v1` | full/bounded命中、阶段和场景差值 | 否；不能产生正式资格 |
| `saver.analysis-policy-headroom.v1` | 历史LRU、bounded/full ordinary Belady紧凑筛选 | 否；只读兼容 |
| `saver.analysis-policy-headroom.v2` | 增加严格64窗口prefix future control和分phase反馈 | 否；analysis-only且使用未来信息 |
| `saver.policy-workload-manifest.v1` | 独立场景IR物化后的请求、容量、namespace与资源池身份 | 否；只作authority |
| `saver.policy-workload-quality.v1` | workload headroom、反馈密度、namespace与Fast准入 | 否；只作事后裁决 |
| `saver.policy-alpha-selection.v1` | calibration上固定alpha网格的单次选择 | 否 |
| `saver.native-reference-snapshot.v1` | 每个原生decision的独立完整快照 | 只供reference replay |
| `saver.benchmark-bundle-lock.v1` | trace/access/oracle/workload/指标的跨队友只读锁 | 否；只作authority |
| `saver.baseline-carry-forward.v1` | 未变LRU的semantic/performance继承资格 | 否；只作authority |

access/oracle工件manifest必须记录：

- schema版本、上游trace JSONL SHA、arrival身份SHA、request数和固定顺序SHA；
- model/revision、tokenizer、native namespace/hash及逻辑父链算法；
- block tokens、KV group数、row bytes、完整逻辑块bytes和geometry来源；
- access/oracle文件SHA。

所有JSON使用UTF-8、排序key和紧凑分隔符生成；JSONL每行以单个LF结尾。access、oracle和
decision语义投影在相同输入和配置下必须一致。`decision_cpu_ns`是历史字段名，实际记录
`perf_counter_ns`包围策略选择区间所得的墙钟elapsed，并非进程CPU time，因此完整
decision文件SHA不承诺跨run相同；`decision_semantic_sha256`明确排除该时钟字段。未知数值
为`null`，实际观测为零才写`0`。

新decision可选地同时记录`context_build/select/apply/eviction_feedback/decision_total`五段
wall timing；`decision_cpu_ns`必须与`select_wall_ns`相等。正式逻辑成本代理和3x guardrail
优先使用`decision_total_wall_ns`，旧工件缺失时才明确回退到selection elapsed。所有timing
字段都从semantic SHA排除。这里的`decision_total`只覆盖一次eviction decision，不含普通hit
或无eviction access上的全部策略维护开销；因此它不是端到端策略CPU成本，后者只能由原生
goodput/吞吐与profiling资格化。

`policy-eval-run.v1`另外绑定run ID、`calibration/heldout/diagnostic`角色、完整argv、
Python/platform、commit/dirty、access/decision/oracle/cost SHA、model/revision/tokenizer、
geometry、policy源码SHA与配置、capacity/mode和`perf_counter_ns`区间。heldout角色必须绑定
`policy-heldout-v1`及其layout-contract SHA；calibration必须绑定canonical layout。

`benchmark-bundle-lock.v1`只接受clean producer的40位小写Git commit、canonical trace/access/oracle
schema和已登记metric contract。workload同时保存完整argv及其SHA，并明确区分
`policy_replay`和`native_performance` lane：前者要求唯一`--capacity-bytes`、
`logical_production_bounded`且不得伪造GPU blocks，后者才要求唯一`--workload-gpu-blocks`。
resource SHA由这些lane字段规范化计算；两者还绑定model/revision、tokenizer、geometry和arrival。
结构改革运行器必须把这些字段与access manifest及自身实际argv逐项对账。
`baseline-carry-forward.v1`的调用方必须明确声明`semantic`或`performance` lane；两者不能交叉
复用，performance还必须绑定环境SHA。candidate commit不属于LRU身份，但bundle、LRU实现、runner、
metric contract或环境的相应SHA任一变化都会使继承失效。

## 2. 逻辑访问输入

`policy-access-stream.v1`只表达策略到达前已经确定的逻辑需求：

- 单调`event_seq`、`request_id`、`arrival_offset_us`和请求内位置；
- `logical_content_id`、`token_start/token_count`；
- `expected_group_indices`和`logical_bytes`；
- 完整逻辑block的`request_logical_block`访问事件；
- trace中的scenario/state/session/tenant/reuse lineage只作为`analysis_metadata`。

回放器传给policy的`PolicyAccessEvent`不含这些metadata，也不含可被策略解析出场景的
request ID。

### 2.1 两种key域

离线`logical_content_id`使用trace token父链和明确版本生成，只证明同一锁定trace内的内容
相等关系。它不是vLLM `OffloadKey`，不得写成原生物理key。

原生`OffloadKey`由vLLM运行时block hash和KV group组成，可能受vLLM版本、hash函数、父链和
extra keys影响。只有reference telemetry显式提供
`logical_content_id -> native key ids`且全部KV group闭合时，才允许逐key生产保真对账。
映射缺失、重复或版本不一致时fail closed。

### 2.2 不得进入输入的字段

以下字段受策略、数据路径或未来请求影响，不得预写入access stream：

- resident、candidate、selected victim或insert/admission结果；
- CPU-primary、SSD-promotion、job/flight、GPU completion；
- next-use、reuse-before-eviction、未来总fanout或Belady victim；
- 实际TTFT/E2E、HTTP finish reason或输出正确性；
- 由某次online/LRU运行推断的“最近请求”owner。

arrival是外生身份，但request实际完成时间可能受策略影响。v1逻辑回放使用固定事件顺序，
只评价replacement质量；不声称复现原生并发时延。

## 3. Oracle隔离

`policy-oracle-labels.v1`与access stream共享trace SHA和logical key域，至少可包含：

- `next_use_event_seq/distance`；
- `reuse_before_eviction`标签；
- 未来总fanout；
- Belady/连续prefix约束上界；
- 最长连续可复用prefix和对应avoided recompute tokens/us；
- oracle regret。

Oracle文件由独立命令生成。策略adapter只接收不含oracle路径或对象的context；validator必须
拒绝access/decision输入出现oracle字段。trace的`eligible_reuse_tokens`、
`reuse_source_request_id`、`reuse_intent`和expected reuse类别在阶段0只作oracle/分析证据，
不得作为在线策略特征。

## 4. Replacement接口

稳定接口语义为：

```python
class EvictionPolicy:
    def on_access(self, event: AccessEvent) -> None: ...
    def select_victims(self, context: EvictionContext) -> VictimDecision: ...
    def on_feedback(self, feedback: PolicyFeedback) -> None: ...
    def finish_chain(self, generation: int, *, event_seq: int,
                     commit_allowed: bool) -> None: ...
```

数据层回放器拥有resident、容量、成功eviction状态和反馈时机。策略只从已经安全过滤的
候选中请求victim，不修改payload、ref、index、allocator或异步状态。

策略可以维护由`on_access`与成功`on_feedback`学习到的有界shadow元数据，例如频次、
ghost list、前驱关系和连续resident span；不得在`select_victims`热路径扫描完整shadow
resident或读取当前`EvictionContext.candidates`之外的驻留对象。选择阶段只能形成pending
projection，失败feedback、异常或LRU fallback必须清除pending且不得提交ARC/SIEVE等状态。

`EvictionContext`至少包含：

- `decision_seq/logical_step`、明确`replay_mode`、完整容量和required bytes/count；
- 决策前resident hash；
- 按确定tie-break排序的候选；
- 每候选logical key、bytes和当时可观测信号；
- candidate-window是否截断。

当前合同还显式携带：

- decision前的`PressureSnapshot`；逻辑模式只有
  `cpu_pressure=resident_bytes/capacity_bytes`可用，其余SSD/队列字段保持`None`；
- `CandidateWindowContract`，记录窗口单位`physical_key`、KV group数、请求物理victim数、
  `max(64,4*n)`物理上限及其完整逻辑块换算；
- pressure的source/scope必须写明它只是pre-insert顺序回放代理，不是原生并发压力。

`VictimDecision`至少包含：

- policy ID/version；
- selected logical IDs；
-稳定reason和可选有限score；
- policy state digest；
- 策略选择区间墙钟elapsed（历史字段`decision_cpu_ns`）和算法特有有界开销。

非法、重复、数量不足、越界或异常结果确定性回退LRU并记录fallback。只有真实成功eviction
后才发`eviction_success`；后续同logical key真实access才可产生ghost recall。失败或
resource-skipped不产生resident、命中或正反馈。

回退LRU时策略只能同步真实resident变化：实际victim从shadow resident删除，新插入对象按
冷T1处理；不得把回退victim写入ARC ghost、不得提交暂态`p`或把本次ghost recall当作成功
学习。成功eviction后若后续insert失败，已经发生的resident删除保留，但暂态`p`和incoming
学习不提交。

## 5. 回放模式

同一access stream支持：

1. `logical_full_resident`
   - 在全部安全resident中选择；
   - 衡量算法本身，不代表当前生产适配。
2. `logical_production_bounded`
   - 使用`max(64, 4*n)`窗口及相同tie-break；
   - 衡量候选窗口内的可部署行为。
3. `reference_snapshot`
   - 使用diagnostic记录的resident/candidate/PolicySignals；
   - 只检查当前LRU/SAVER对相同快照的逐决策重现；
   - 不把一侧运行的后续resident/source当成另一策略的滚动反事实。

所有结果必须携带mode，禁止跨mode合并统计。

`ghost-pace.v12`在上述bounded合同内让`recency`按LRU顺序、`chain_anchor_recency`按最低已提交
精确完成时钟和LRU tie-break分别产生完整方案。完整ready结果在opaque chain中暂存；clean finish
才为每个content发布自身完成代次与最多4个去重的直接上游content锚。查询值取自身与当前锚的
最大已完成代次，未知为0；当前链证据、request ID、未来长度和未来结果均不可见。准确算法名是
“Ghost引导的负熵正则乘法权重更新”：两个pressure bank均从`0.5/0.5`中性先验开始；
`effective_pressure<=0.20`硬选择recency，更高压力由双专家fast/slow权重通过确定性weighted-fair
调度控制方案频率。权重只通过成功eviction后的延迟双侧相对loss事务更新，不宣称完整
FTRL-Proximal或bandit regret保证。它可以维护有界chain-anchor摘要、Ghost和resident shadow
registry，但选择阶段只能读取当前候选窗口；phase/scenario/pressure_class分析标签和oracle
sidecar永远不可见。失败、fallback或未发生逻辑删除的feedback必须清除proposal且不得登记
Ghost/shadow。
逻辑`on_access`只表示需求到达，不足以消费Ghost或提交chain-anchor状态；只有事件与content逐项
匹配的后续成功`logical_hit`或`logical_inserted`反馈才对应生产ready边界，并把访问角色、结构顺序
与Ghost credit暂存到opaque chain。chain-anchor recency与权重都直到请求结束的`finish_chain`才可
提交；失败insert保持Ghost、不产生内容或锚状态。`ghost-pace.v11`及更早identity只读，不得由当前
源码重建后冒充历史工件。
生产PACE在固定物理窗口内按native content对可见KV group分组、按逻辑块评分一次，并仍精确释放
请求的物理victim数；Ghost同样按逻辑content只登记/消费一次。逻辑access stream只保存逻辑
resident顺序，没有生产物理group的真实LRU交错和安全过滤顺序；因此`kv_group_count=1`时bounded
窗口可逐项同义，多group的`physical_candidate_limit // kv_group_count`只是不扩窗的完整逻辑块
投影，不能声称生产物理victim逐项重现。多group最终证据必须来自带
`logical_content_id/group_index/expected_kv_groups`的native reference snapshot，并由完整group
physical reconciliation判定；逻辑结果无论资格字段如何都不获得native claim。
CPU hit/miss pressure是lookup边界已经发生的观测，故失败insert仍计一次miss pressure；这不等于
ready、resident、reuse或正学习。
runner在逻辑hit/miss及全部KV group闭合后维护hard cap 4096的Prefix-Break tracker。此前链
连续时当前首个miss分类`true`，此前已有miss才分类`false`；token 0 miss同样是`true`。
完整hit同时分类为`prefix_hit`（此前连续）或`scatter_hit`（此前已有miss）；miss角色为
`unknown`。乱序、残缺、未闭合multi-group、descriptor/result淘汰均分类`unknown`。每个完整
result保留到成功逻辑反馈边界消费。显式注册为request分配单调generation；被淘汰request的晚到
事件仍携旧generation，只能得到unknown，观察路径不能因position 0自动重新开始。
raw request ID只存在于runner内部关联表，不进入`PolicyAccessEvent`、`ReplayFeedback`或策略
摘要；tracker digest仅由单调generation/outcome sequence、状态和计数组成，不依赖request
字符串内容。策略接收的新增输入仅为`prefix_break_recall=true|false|unknown`、
`access_role=prefix_hit|scatter_hit|unknown`和opaque `chain_generation`，不接收
phase/scenario、未来长度或oracle字段。
只有pending projection经成功`logical_applied`且selected/applied顺序与完整logical geometry逐项闭合
后，才原子登记selected-exclusive Ghost和alternative-exclusive resident shadow；共识项不产生
相对责任。后续真实成功`logical_hit/logical_inserted`匹配content时才消费反馈：Ghost的`true`给
selected expert产生`decay` loss，shadow的`prefix_hit`给alternative expert产生`decay` loss；
`false/scatter`只作复用审计，`unknown`消费记录并使整链不可提交。两专家chain loss减去共同
baseline，相同loss不改变相对权重。失败/resource-skipped/partial apply不登记反馈，失败ready不
消费或学习。
访问按generation写入最多65,536项的chain-anchor-recency tracker事务；pending chain和pending
result全局各hard cap 4096。clean finish才按严格递增的`token_start`顺序为每个结果提交自身精确
完成代次和最近4个去重上游锚；访问角色只作反馈质量与审计，不改变结构分数。rollback、unknown、
cap/order异常整链丢弃。时钟上限为`2^63-1`，只在请求终结边界取已观测generation单调最大值；
stage不推进时钟或暴露当前请求证据，重复/乱序finish不按次数推进，失败finish只推进代际不提交
内容或锚。event step继续校验调度单调性和计算Ghost年龄；查询和暂存摊销`O(1)`，finish为
`O(该请求结果数)`。true只在驱逐与结束仍处于同一已观测高压episode时进入fast，同时始终可进
slow；跨episode true只进slow。unknown、不完整、rollback和cap/order异常整链abort。episode只由
`effective_pressure > 0.20`的在线低/高切换产生，不读取分析标签；切换只标记目标regime fast
bank，在干净finish时重置一次并保留slow memory。
v2–v6的`reuse/frontier` history、compiled protection、v10 prefix frequency、v11 marginal prefix
coverage和scalar ranking不属于当前producer；不能从raw token位置重算后送回v12，也不能用历史
字段替代chain-anchor clock。
上述公式版本必须写入policy config和native pre-decision state；当前scoring contract固定为
`pace.causal-chain-anchor-recency-bilateral-loss-two-proposal.v12`，compiled-state contract固定为
`pace.compiled-chain-anchor-recency-clock.v8`。chain clock范围为`[0,2^63-1]`，17个pressure bin的
双专家整数权重总和为256；常见单group、单victim路径一次min-scan且不构造wrapper/bucket/set，
通用路径使用8趟固定8-bit稳定radix排序精确时钟，总复杂度保持`O(window)`。reference
reproduction必须核对生产实际捕获的chain-anchor clock、group geometry和captured learner weights；
任一缺失、陈旧或不闭合都fail closed，不得从raw protection/coverage字段推导替代值。
`trace-role=diagnostic`可选生成完整candidate table，且必须逐项覆盖当前有界窗口：两套1-based
expert rank、一个`chain_anchor_recency`精确时钟、两套proposal membership、selected、selected
expert和精确责任。v12行使用`clocks`字段；v7–v11历史行仍只读验证`tiers`。
此前最近一次真正应用到learner的Prefix-Break反馈单独记录为decision-level
`last_applied_prefix_break_feedback`；candidate row不携带反馈字段，避免暗示当前victim已经有
未来recall。可选`diagnostic_event_seq`只允许在diagnostic role下选择一个非负event；该event
必须产生decision和完整表，其他event不得生成表或第二次扫描。calibration/heldout及普通summary
不生成完整表。

Ghost-PACE v4曾有默认关闭、独立于candidate table的最小feedback ledger，现只作为冻结历史
证据保留。当前v12 factory明确拒绝`feedback_ledger=true`，也不得用当前源码重建v4后生成新账本。
冻结v4 direct replay当时只有同时把policy与`ReplayConfig.feedback_ledger`设为`true`才可生成；
两侧配置必须严格相等。
policy在一次真实匹配Ghost recall后最多暂存一行，replay在每次`on_feedback`返回后立即drain到
`ReplayResult.feedback_rows`，policy不保留历史行。该开关、待drain行和ledger计数不进入选择、
state digest或candidate table；开关前后的decision semantic必须逐字相同。

每行schema固定为`saver.pace-feedback-ledger.v1`，字段严格限定为`schema_version`、
`event_seq`、`logical_content_id`、`eviction_event_seq`、`age_steps`、`eviction_pressure`、
`eviction_pressure_bin`、`feedback_class`、`feedback_weight`、`feedback_class_scale`、
`feedback_scale`、`censored`、`expert_blame`和`learner_updated`。`feedback_class`保持
`true|false|unknown`；unknown的class scale和最终scale均为
`null`，不能伪装为false。`expert_blame`只含recency、reuse-density和prefix-frontier三项且和为
1。行内禁止request ID、phase、scenario、未来长度或oracle字段；这些分析标签只能在policy结束
后由外部按`event_seq`关联。

`ReplayResult.feedback_summary`必须与行和Ghost registry计数同时闭合：
`total_recalls=true+false+unknown=ledger_rows`，行内`learner_updated`数量等于learner updates，
且`total_evictions=total_recalls+registry_overflow_evictions+overwritten_evictions+`
`final_registry_entries`。严格validator还核对类型、范围、event递增、
`age_steps=event_seq-eviction_event_seq`、17-bin pressure换算、decay/class/final scale关系、
censored与零权重关系、blame归一化及无多余字段。该ledger只服务本次direct diagnostic，不扩展
CLI、不写入大decision trace，也不改变既有diagnostic candidate table语义。
有效pressure以已发生hit/miss的`alpha=0.05` EWMA为主、当前occupancy为`0.15`下限；当前
miss可在已经确定需要replacement时计入，普通miss在`logical_inserted`反馈时计入，按
`event_seq`去重。该派生状态必须进入policy state digest；尚未闭合的access事件及已选择但未
feedback的双proposal、有序victim、selected expert、精确pressure和逐victim责任也必须进入
digest，不能让两个不同
事务状态共享摘要。该摘要规模必须受当前窗口/selected上限约束，仍不代表原生并发或队列压力。
逻辑回放没有生产侧active-request集合，因此`shared_prefix_degree`必须保持未观测并在共享评分核
中按中性项处理，不能写成“观测值为0”；该信号的收益或代价只能由native snapshot/A/B验证。
生产`dependent_count`是请求完成后得到的后缀长度上界，而当前逻辑policy surface没有同语义的
request-finish事件；回放不得用相邻access次数冒充它，同样保持未观测并中性化。
生产key状态保留首次已观测`token_start`，回放必须使用相同稳定语义，不能随最近一次请求位置
改写。生产`is_complete`表示owner已完成且当前无活跃请求，不等于“逻辑KV group齐全”；当前
逻辑回放没有owner完成事件，因此该项也必须保持未观测并中性化。
生产位置尚未绑定时必须记录`position_known=false`，默认数值0不能贡献前缀头部保护。逻辑
access事件本身携带已确定位置，故其编译状态使用`position_known=true`；但有界history截断后
无法恢复该位置的候选必须重新标为unknown，不能把数值占位0当成已知。v3已知位置保护为
`max(0, 10 - (token_start // token_count).bit_length())`，在长上下文内缓慢衰减而非256 tokens
后归零；它只依赖已观测首位置，不读取未来request length。低压
`effective_pressure<=0.20`时v3按窗口LRU顺序选择，但仍等待成功eviction feedback后才写Ghost；
这条旁路用于保留低压LRU行为，不改变高压学习分支或任何资格门。

`arc-byte-aware.v1`冻结为历史实现，并保留原有full/bounded回放语义以便复核既有工件；新实验
不得再把它当作推荐bounded候选。稳定别名`arc`从v2起指向`arc-lru-window.v2`。新版在
bounded模式中只单遍分类
`EvictionContext.candidates`，按窗口LRU顺序形成T1/T2分区，并把成功反馈维护的ARC目标
`p_bytes`按`window_bytes/capacity_bytes`投影为窗口目标。窗口外T1/T2对象的身份、顺序和
人口分布不得改变同一窗口、同一`p/capacity`下的victim；B1/B2只以增量字节摘要计算本次
incoming ghost待成功插入后提交的下一决策`p`，不得反向改变本次bounded victim。选择阶段
时间和临时空间均为`O(window)`，完整T1/T2/B1/B2
字节、计数和fingerprint只在反馈阶段增量维护；bounded state digest不得枚举或编码隐藏ID。
full模式仍可执行完整ARC诊断，但不具可部署复杂度含义。

`compare-windows`从canonical access stream重新构造两侧resident和命中，逐行完整校验并读取
两份decision trace，同时核对run/evaluation/文件SHA，不把数GB decision轨迹整体载入内存。
evaluation中的命中汇总必须与原始访问/决策重算结果逐字一致。输出`window-analysis.json`和
`comparison-summary.json`；前者记录首次分叉、
共有/独有决策、victim差异、窗口和reason分布，后者记录overall/phase/scenario命中差值。
该命令不接收raw cost samples，因此固定`cost_available=false`、
`cross_mode_diagnostic=true`和`native_claim_eligible=false`；即使命中更高且语义稳定，也不能
替代同mode的LRU/Belady正式门禁。

当前实现开放前两种滚动回放，并提供raw native telemetry到`reference_snapshot`的严格
materializer及独立replay。没有clean process identity、reviewed geometry、
request/position/group到logical ID映射、完整PolicySignals、FTRL配置/weights/step、
必要RNG pre-state或selected→applied closure时，materializer明确fail closed；不得用逻辑
access stream滚动重建或猜测当前SAVER。

### 5.1 结构改革Signal Audit

`python -m experiments.policy_replay structural-signal`是
`ghost-survival-ranker.v1`的analysis-only单次校准入口，不是生产策略注册项。命令必须显式接收
canonical access/manifest、benchmark bundle lock、LRU carry-forward authority、当前baseline
identity、冻结LRU evaluation、capacity和全新output目录；carry-forward任一身份不匹配时在回放前
fail closed。cost profile与raw samples只能成对提供。命令只运行
`logical_production_bounded`、`trace_role=calibration`和非oracle候选，不接收heldout或oracle参数；
失败时删除staging目录，成功后原子发布decision、run manifest、evaluation、policy state、
adjudication及紧凑summary。

Signal门固定为：当前候选仓库clean、fallback 0、选择最多64个已评分候选、整体
连续prefix相对LRU至少`+0.50 pp`、`shift+adapt+recall`聚合高压力slice至少`+1.00 pp`、有效密集
feedback至少1,000、高压学习动作覆盖至少4/6场景、至少4/6场景不退化且单场景最大退化不超过
`0.25 pp`。phase/scenario仅由adjudicator在回放完成后分组，不得进入policy对象、特征或状态。
首个Signal run没有预先存在的同source semantic SHA，不能自证`semantic_stable`；该项只进入后续
Fast/Candidate资格，禁止把本次输出回填成自己的预登记authority。若提供完整成本authority，
Fast还要求semantic stable、绝对逻辑净节省为正且不低于LRU的90%，decision
total-wall P95不超过LRU的3倍。缺成本时Fast固定No-Go而Signal仍可裁决；无论结果如何，
`heldout_authorized`和`native_ab_authorized`都固定为`false`，必须由后续独立书面Go解锁。

### 5.2 Workload到策略的headroom交接

`python -m experiments.policy_replay headroom-audit`是新workload进入策略设计前的廉价筛选器：输入
一份已验证access stream/manifest和唯一CPU容量，输出`saver.analysis-policy-headroom.v2`紧凑JSON。
它独立滚动LRU、严格`max(64,4*n)`物理窗口ordinary Belady、同窗口prefix future control和
full-resident Belady，不生成decision trace、
不创建新SHA，也不把next-use、phase或scenario传给任何policy对象。未来信息只存在于analysis-only
oracle循环；结果不能冒充可部署策略、原生命中、吞吐或有效上下文扩展。
Belady优化普通next-use miss。prefix future control先淘汰无未来需求项，再优先淘汰未来复用位置更深
的block，并以更远请求和LRU稳定打破平局；它用于暴露连续prefix可行动空间，但仍是贪心控制，不是
连续prefix数学最优上界。输出必须显式保留这一claim boundary。

交接摘要至少包括：

- LRU实际access miss率、replacement触发率、决策前`resident_bytes/capacity_bytes`及窗口截断率；
- 三路overall/phase/scenario普通命中与连续prefix命中，以及两种oracle相对LRU的token、百分点和
  LRU miss-token降幅；
- bounded/full最大候选数、非LRU决策/受害者数；
- 每路被淘汰对象后续回访数，其中真正造成请求首个prefix缺口与首缺口后scatter回访分别计数。

pressure必须来自上述实际occupancy、miss和replacement观测；`cold/learn/shift/adapt/recall`只用于
事后解释，不能再充当资源压力。缓存满但full oracle仍只比LRU略好，或绝大多数回访只是scatter，
都表示该workload不适合验证新在线淘汰策略，应直接换负载而不是改公式、加seed或扫参数。

workload侧负责冻结具有高到达率、工作集略大于容量、重复长prefix、多租户冷热竞争、热点迁移和突发
概念漂移的trace/manifest；当前主线生产者为`experiments.workload_generation`，sql可按同一合同贡献
真实场景。策略侧只消费上述摘要，不要求生产者改policy接口或提供未来标签。新trace
先跑一次headroom audit；只有oracle空间和首缺口反馈密度足以支撑明显收益，`current-status`才可登记
一个高压单固定点Fast。候选显著获益后才补低压LRU旁路guardrail，最后才申请原生有效上下文扩展和
吞吐A/B。工具不内置机械Go阈值；每次冲刺在`current-status`只写一个最小值得继续的收益。相同
access、容量和实现的已闭合摘要直接复用，不重复运行。

外部生产者若暂时只输出LMCache lookup-hash JSONL，可用
`python -m experiments.policy_replay headroom-audit-lmcache`直接完成同一三路筛选，避免先改正式
trace/materializer合同。该入口只读取按`timestamp`稳定排序的请求、`chunk_size`、`prompt_tokens`
和`chunk_hashes`；只把完整prompt chunks转为逻辑访问，记录并忽略尾部decode hashes。容量单位固定为
逻辑block，chunk hash只作为analysis-only合成内容身份，不声称等于当前tokenizer父链ID或原生
`OffloadKey`。因此它不能产生policy replay、native或吞吐资格；一旦进入候选/原生阶段，仍须由带
prompt/tokenizer、arrival、model/geometry和完整manifest的正式trace重新物化。

`python -m experiments.policy_replay workload-quality`读取
`saver.policy-workload-manifest.v1`，按manifest中的共享资源容量运行上述v2 headroom，并检查trace
顺序/SHA、namespace伪命中、replacement、非LRU行动面、victim回访、首缺口及learn/shift/recall。
唯一校准点要求prefix future control相对LRU连续prefix至少`+5 pp`；未通过时只允许修正workload，
不得运行策略或扫seed/rate/capacity。

## 6. 成本与指标

成本统一采集但按动作解释：

- CPU victim：未来复用概率、连续prefix重算收益、bytes和驻留时间；
- SSD backing：预期reuse收益减未来store成本；
- SSD load：recompute、load和deadline比较；
- 已发生store成本是沉没成本，不提高victim保留价值。

阶段0的主要离线指标为：

- logical block与连续prefix token命中；
- avoided recompute us；
- regret vs明确标注的bounded Belady普通命中上界；
- victim逐key归属；
- 策略选择区间墙钟ns/event（历史字段`decision_cpu_ns`）、scan steps和metadata bytes/key。

普通命中只作诊断。主指标按每个request从`token_start=0`开始计数，遇到第一个miss后，该
request后续孤立resident block不再算连续可用prefix。报告overall、phase和scenario的
`eligible_prefix_tokens`、普通命中tokens、连续prefix tokens及rate，并同时报告策略选择区间
墙钟elapsed的sum/mean/p50/p95/p99、fallback、窗口截断和semantic SHA。

存在与model/context匹配且由run manifest绑定的冷重算及CPU→GPU load cost profile时：

```text
recompute_us_per_token = recompute.p50_us / block_tokens
cpu_load_us_per_token = cpu_load.p50_us / block_tokens
avoided_recompute_us = continuous_prefix_hit_tokens * recompute_us_per_token
cpu_load_us = continuous_prefix_hit_tokens * cpu_load_us_per_token
net_prefix_saved_us = avoided_recompute_us - cpu_load_us - sum(decision_total_wall_ns) / 1000
delta_net_vs_lru = candidate.net_prefix_saved_us - lru.net_prefix_saved_us
```

`net_prefix_saved_us`是兼容保留的历史字段名；新evaluation固定
`scope=logical_replay_proxy_not_native_performance`。它不包含真实并发、队列、GPU调度、
active ref和物理completion，不能直接写成吞吐、goodput、TTFT/E2E或有效上下文收益。

缺成本时上述收益保持`N/A`，候选不得进入原生A/B。`prefix-density.v3`只在canonical
calibration上比较alpha `{1,2,3}`，按“最大net、再最小decision p95、再最小alpha”选择；
heldout不得重新调参。

标准farthest-next-use Belady最小化总block miss，但它自身的continuous-prefix命中不一定
最优，不能把`Belady continuous`当作硬上界。可证明的门禁是：

```text
candidate continuous-prefix hits
<= candidate ordinary hits
<= bounded Belady ordinary hits
```

因此comparison使用`bounded Belady ordinary_hit_tokens`作为连续prefix的保守上界，同时必须
单独导出候选与`bounded Belady continuous_prefix_hit_tokens`的同指标差值；后者只表示当前
oracle策略下仍可观察的连续prefix headroom，不冒充理论硬上界。

`compare`与`select-alpha`不得直接采信可编辑evaluation JSON中的`repository_clean`、
`fallback_free`、`semantic_stable`或成本字段。两者必须接收共同canonical access/manifest/
cost以及每个策略的decision trace和run manifest，重新执行`analyze`后才生成门禁结果。
`compare`对calibration与heldout默认从上述source重新执行候选并核对decision semantic。
纯LRU和bounded Belady允许继承已经闭合的冻结基线，不因候选commit变化机械重跑；继承必须有
只读carry-forward authority，绑定旧run/evaluation/decision、access/manifest、cost profile及
其SHA，证明新旧点的access、capacity/mode、model/geometry和成本输入逐字相同，并逐路径审计
两commit之间没有改变LRU/Belady可见的事件、resident/candidate顺序、hit/prefix口径或选择计时
边界。只有LRU/Belady实现、公共回放语义或上述固定输入发生变化时，冻结基线才失效并重跑。
旧工具若因同commit约束拒绝合法继承，必须在comparison外显式记录该限制和carry-forward裁决；
禁止伪造commit，也禁止仅为满足工具而浪费性重跑。候选自身仍须在当前clean commit从source
独立重放，不能继承旧候选结果。
`--trace`、`--trace-manifest`、`--model-path`、`--alpha-selection`和calibration winner只属于
heldout上游authority，calibration比较不得被迫提供或伪造这些参数。新comparison必须显式记录
`trace_role`，并把对应门命名为`heldout_authority_satisfied_if_required`：它只表示“当前角色
不需要heldout authority，或heldout authority已闭合”，绝不表示已经运行heldout。validator仍
只为读取既有工件兼容历史`heldout_trace`字段，新producer不得继续生成旧名。
`select-alpha`还必须从冻结tokenizer、Synthetic adapter、480×4096、suffix128/output32、
high-burst 2 RPS、seed42重生成canonical calibration trace逐字比较；仅有`canonical`
标签不构成校准authority。
评估器还从access逐步重建resident hash、完整candidate rows/order/count/truncation。三方/三alpha的
commit、trace/layout、model/geometry、capacity/mode和完整cost SHA必须一致；
cost-profile v2还必须接收canonical raw samples JSONL，重聚合结果与profile逐字一致；
cost的commit/model/context及已提供的revision/tokenizer/geometry字段必须与run闭合。
alpha selection只有clean、fallback-free、semantic-stable、cost-complete的三项都合格时才
生成；heldout candidate必须与selection绑定的calibration winner之commit、source、
config和alpha一致。时间上的“先冻结、后heldout”仍需外部只读记录或先前commit证明。

离线结果不得写成SAVER external hit、LMCache physical retrieved、GPU恢复、TTFT、吞吐、
goodput或有效上下文扩展。物理指标只能来自原生`completed`事件。

### Ghost chain-survival成本Fast

`chain-survival-signal-lmcache`继续只运行候选，LRU指标从同一workload quality/headroom工件
carry-forward，`lru_replay_run_count`固定为0。成本Fast在每个候选实际64块窗口内同步计时纯LRU
selector，并记录候选从context构造到eviction feedback闭合的完整decision墙钟。为了得到可比较的
完整decision guardrail，LRU control保持候选的非selector墙钟不变，只把候选selector替换为同步
测得的LRU selector；该control不是第二次LRU resident replay。

冻结旧commit的action-cost profile只能以
`external_logical_proxy_not_native_performance`接入。它必须保持自身commit/context和原始SHA，且
block token geometry须与Signal一致；不得改写成当前commit成本authority。相对净值只扣同步selector
墙钟差，避免把共享context/apply回放开销单方归给候选：

```text
gross_us_per_token = (recompute.p50_us - cpu_load.p50_us) / block_tokens
delta_gross_us = delta_continuous_prefix_hit_tokens * gross_us_per_token
incremental_selector_us = candidate_selector_us - same_context_lru_selector_us
delta_logical_net_us = delta_gross_us - incremental_selector_us
```

Fast仅在workload quality、Signal、clean同commit、fallback、连续prefix严格正增益、逻辑净值严格
正增益及完整decision P95不超过LRU control `3x`全部通过时为Go。即使通过，它仍只解锁后续
adaptability guardrail，不直接构成heldout、原生有效上下文、goodput或吞吐资格。

`ghost-chain-survival-evidence-gated-takeover.v1`是独立候选身份，不改写v1历史结果。它继续使用v1
的chain heat排序，只在高压且历史接管证据达到阈值时允许偏离LRU。接管证据仅由成功、已完成并在
chain finish事务提交的physical Ghost recall和physical eviction计数构成；分别维护`alpha=1/2`
快EWMA和`alpha=1/8`慢EWMA，组合比率为：

```text
evidence = (fast_recalled + slow_recalled / 4)
         / (fast_evicted + slow_evicted / 4)
takeover = evidence >= 1 / 64
```

分母为0、证据不足、低压力，或当前64物理块窗口内的完整逻辑groups累计仍不能释放所需单位时硬
LRU。证据允许接管后按固定rank累计多个完整groups；未完成、失败或abort chain不发布接管证据。
该门只消费过去已完成反馈，不能读取phase、scenario、tenant、future reuse或oracle；状态为固定
常数，选择仍只扫描当前64物理块窗口。

该候选的replay adapter与production `chain` mode必须共同调用
`src.saver.engine.chain_survival.EvidenceGatedChainSurvivalEngine`，production不得反向依赖
`experiments/`。replay的logical release unit可为冻结trace字节单位，production则为物理key数；两侧
都只把完整KV group合并为一个logical candidate，并在同一短事件流上得到相同victim、reason和状态
摘要。production只有terminal selected→applied closure登记Ghost，只有完整ready/load反馈进入clean
finish提交；proposal、lookup、catalog或策略事件本身不构成反馈。

逻辑evaluation只可给出`logical_replay_candidate_eligible`；没有原生snapshot、内容身份和
physical completion闭环时，`native_candidate_eligible`与comparison中的
`native_ab_qualified`必须固定为`false`。进入heldout前，calibration候选须同时达到连续
prefix至少`+0.25 pp`、上述逻辑净节省严格高于LRU、eviction-decision total-wall P95
不超过LRU `3x`；任一
失败立即停止，不追加seed、rate或容量点。

## 7. Decision与物理对账

原生diagnostic使用独立的`saver.native-eviction-decision.v1`事件，不能冒充离线
`saver.policy-decision-trace.v1`。原生decision row至少记录：

- decision/logical step、请求释放的physical key数；
- resident hash、native过滤候选顺序及真实窗口截断状态；
- PolicySignals快照、selected victims、score/reason/fallback；
- 成功`policy_eviction_applied`结果、state digest和策略选择区间墙钟elapsed；LRU不产生学习
  feedback。

当前producer的native单位是physical key。diagnostic decision现在同时记录：

- 每decision独立的完整ordered resident rows及protected/ref/backing/in-flight/filter原因；
- 每candidate完整`PolicySignals`，未观测值保持`null`；
- native content hash、KV group、request positions和last binding；
- 决策前在线学习器配置/全weights、engine step/counter及必要RNG pre-state；PACE还须绑定
  observed-pressure episode、双专家selector、chain-credit摘要和最后一次已提交反馈；
- proposed/selected/fallback、policy-state digest；
- 逐key applied index/count及terminal selected→applied有序闭环。

producer不猜model revision、row/logical bytes或离线logical ID。当前materializer能从clean
且唯一scheduler-owned的`process_start`、reviewed access geometry及
`(request_id, logical_position, group)`做诊断联结，但这不能证明model revision，也不能
证明自报native content hash确由同一token父链/namespace生成。因此snapshot明确记录
`native_ab_eligible=false`；在runner/spec revision/config与token-derived native hash
authority接入前，P4保持`unsupported/N/A`，不得把位置联结写成内容身份闭合。
完整GhostTracker registry不进入每decision快照：当前决策影响已经体现在捕获的weights；
ghost事件流单独审计。未来GPU/SSD completion只进入独立physical reconciliation，字段明确
`policy_input=false`。

snapshot identity必须绑定canonical access stream、access manifest和完整raw native event
SHA。每个selected key必须有唯一且按index连续的逐key`policy_eviction_applied`，随后才允许
出现terminal closure；resident与access-derived mapping、candidate与eligible resident有序
前缀、selected/proposed与candidate集合都要交叉闭合。`reference-replay`必须重新读取
access和raw事件物化同一snapshot并逐字比对，不能只凭手写snapshot返回成功。

PACE native candidate保留外层`PolicySignals`作输入审计，但当前v12只消费捕获时写入的
`pace_chain_anchor_recency_clock`、current compiled contract、LRU recency与逻辑group geometry；
reference不得从`token_start/reuse/dependent`或历史coverage重建时钟。captured clock→weights→victim
任一不闭合都fail closed。comparison工件只接受完整legacy、current或source-explicit形状，禁止把新
`trace_role`、heldout authority或continuous headroom字段拼到旧shape上获得资格。

可选physical reconciliation必须summary valid，且access/run/commit/dirty/model与snapshot
完全一致；reference replay必须重新提供同一SHA工件。`policy-physical-reconciliation.v1`
先复用现有
`external_gpu_source_attribution`对raw shard做prepare/complete、worker和promotion闭合，
再按request、logical position和完整KV group映射到logical key：

- 用户CLI只接受raw shard，不接受可手写绕过authority的normalized事件；
- raw shard必须属于单一run，scheduler/worker的process start必须同commit/model且clean；
- SSD source必须有job ID和flight generation；
- physical key账与logical position账分别闭合，raw时间戳证明prepare先于complete；
- 同一logical position全部group来源一致；
- prepared不是完成，只有成功GPU completed计恢复；
- 重复、缺失、source冲突、group不完整或计数不闭合令point无效。

source reconciliation只作事后验收，不得反向作为同次decision输入。

## 8. 冻结与停止条件

v1只有在以下条件全部通过后才可交给新策略：

- schema正例、未来泄漏反例和unknown/null语义通过validator；
- 相同输入工件SHA一致；
- LRU逻辑命中与独立参考实现一致；
- diagnostic LRU/current在reference snapshot上selected/proposed/applied victims逐项一致；
- 所有victim来自安全候选且KV group完整；
- oracle对象无法由策略adapter访问；
- physical prepared/completed逐request/key双向闭合。

离线候选进入原生A/B还必须同时满足：

- heldout固定为Qwen3-4B revision
  `1cfa9a7208912126459214e8b04321603b3df60c`、480×4096、suffix 128、output 32、
  high-burst 2 RPS、seed `20260731`、固定Synthetic adapter和content salt；
- capacity恰为`1073479680` bytes、mode为`logical_production_bounded`；
- identity/semantic SHA稳定、fallback为0、无oracle字段；
- 连续prefix严格高于LRU、`delta_net_vs_lru>0`，且不超过同窗口bounded Belady普通命中上界；
- runner/spec revision/config与token-derived native hash/namespace authority闭合后，
  LRU/current的native reference snapshot达到100% selected/proposed/applied/state闭合。

任何trace/tokenizer/hash、logical/native key映射、KV group、candidate/resident、未来泄漏或
source对账失败，立即停止，不实现生产策略、不运行原生收益A/B。

当前本地代码已经具备canonical/heldout trace、LRU/Belady与四个非oracle adapter、连续
prefix分析、alpha选择、三方比较，以及diagnostic raw snapshot materializer/reference
replay。native revision与token-derived native content identity authority尚未接入，故P4
代码主动标记不具原生A/B资格。真实Qwen3-4B heldout、正式native snapshot和任何性能收益
均未成立。
