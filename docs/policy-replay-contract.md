# 策略回放Stage 0与评估合同

本文冻结DDL-SAVER阶段0的离线策略实验边界。目标是给策略实现者提供确定、可复核且不泄漏
未来信息的CPU replacement输入；它不模拟完整vLLM并发服务，也不把离线命中冒充物理恢复、
吞吐或有效上下文扩展。

当前版本只覆盖CPU replacement。SSD backing/load/prefetch、W-TinyLFU admission和
expert mixer不在v1实现范围。

## 1. 工件与身份

阶段0基础层和评估层使用以下版本化工件：

| schema | 作用 | 是否可由策略读取 |
|---|---|---|
| `saver.policy-access-stream.v1` | 固定trace产生的逻辑访问需求 | 是 |
| `saver.policy-oracle-labels.v1` | next-use、Belady和连续prefix收益 | 否 |
| `saver.policy-decision-trace.v1` | 决策输入快照、victim和策略开销 | 只读自身历史反馈 |
| `saver.policy-cost-profile.v1` | 旧recompute/SSD成本；兼容读取但无净收益资格 | 仅decision前已观测字段 |
| `saver.policy-cost-profile.v2` | 增加CPU→GPU load并绑定raw samples SHA | 仅decision前已观测字段 |
| `saver.policy-physical-reconciliation.v1` | 原生source与GPU completion对账 | 否；只作事后验收 |
| `saver.policy-eval-run.v1` | 一次回放的代码、trace、geometry、策略和成本身份 | 否；只作 provenance |
| `saver.policy-evaluation.v1` | 普通命中、连续前缀、决策开销和净收益 | 否；只作事后分析 |
| `saver.policy-comparison.v1` | candidate相对LRU与bounded Belady的门禁 | 否 |
| `saver.policy-window-analysis.v1` | 同策略full/bounded决策逐事件流式对齐 | 否；只作跨mode诊断 |
| `saver.policy-window-comparison.v1` | full/bounded命中、阶段和场景差值 | 否；不能产生正式资格 |
| `saver.policy-alpha-selection.v1` | calibration上固定alpha网格的单次选择 | 否 |
| `saver.native-reference-snapshot.v1` | 每个原生decision的独立完整快照 | 只供reference replay |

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

`policy-eval-run.v1`另外绑定run ID、`calibration/heldout/diagnostic`角色、完整argv、
Python/platform、commit/dirty、access/decision/oracle/cost SHA、model/revision/tokenizer、
geometry、policy源码SHA与配置、capacity/mode和`perf_counter_ns`区间。heldout角色必须绑定
`policy-heldout-v1`及其layout-contract SHA；calibration必须绑定canonical layout。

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
net_prefix_saved_us = avoided_recompute_us - cpu_load_us - sum(decision_cpu_ns) / 1000
delta_net_vs_lru = candidate.net_prefix_saved_us - lru.net_prefix_saved_us
```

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

因此comparison使用`bounded Belady ordinary_hit_tokens`作为连续prefix的保守上界。

`compare`与`select-alpha`不得直接采信可编辑evaluation JSON中的`repository_clean`、
`fallback_free`、`semantic_stable`或成本字段。两者必须接收共同canonical access/manifest/
cost以及每个策略的decision trace和run manifest，重新执行`analyze`后才生成门禁结果。
`select-alpha`还必须从冻结tokenizer、Synthetic adapter、480×4096、suffix128/output32、
high-burst 2 RPS、seed42重生成canonical calibration trace逐字比较；仅有`canonical`
标签不构成校准authority。
评估器还从access逐步重建resident hash、完整candidate rows/order/count/truncation，并在
正式heldout比较中重新执行LRU、候选和Belady的确定性decision semantics。三方/三alpha的
commit、trace/layout、model/geometry、capacity/mode和完整cost SHA必须一致；
cost-profile v2还必须接收canonical raw samples JSONL，重聚合结果与profile逐字一致；
cost的commit/model/context及已提供的revision/tokenizer/geometry字段必须与run闭合。
alpha selection只有clean、fallback-free、semantic-stable、cost-complete的三项都合格时才
生成；heldout candidate必须与selection绑定的calibration winner之commit、source、
config和alpha一致。时间上的“先冻结、后heldout”仍需外部只读记录或先前commit证明。

离线结果不得写成SAVER external hit、LMCache physical retrieved、GPU恢复、TTFT、吞吐、
goodput或有效上下文扩展。物理指标只能来自原生`completed`事件。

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
- 决策前FTRL维度/边界/配置/全weights、engine step/counter及必要RNG pre-state；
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
