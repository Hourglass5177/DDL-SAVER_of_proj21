# 策略回放v1合同

本文冻结DDL-SAVER阶段0的离线策略实验边界。目标是给策略实现者提供确定、可复核且不泄漏
未来信息的CPU replacement输入；它不模拟完整vLLM并发服务，也不把离线命中冒充物理恢复、
吞吐或有效上下文扩展。

当前版本只覆盖CPU replacement。SSD backing/load/prefetch、W-TinyLFU admission和
expert mixer不在v1实现范围。

## 1. 工件与身份

阶段0使用五类版本化工件：

| schema | 作用 | 是否可由策略读取 |
|---|---|---|
| `saver.policy-access-stream.v1` | 固定trace产生的逻辑访问需求 | 是 |
| `saver.policy-oracle-labels.v1` | next-use、Belady和连续prefix收益 | 否 |
| `saver.policy-decision-trace.v1` | 决策输入快照、victim和策略开销 | 只读自身历史反馈 |
| `saver.policy-cost-profile.v1` | 有来源和样本单位的实测成本 | 仅decision前已观测字段 |
| `saver.policy-physical-reconciliation.v1` | 原生source与GPU completion对账 | 否；只作事后验收 |

access/oracle工件manifest必须记录：

- schema版本、上游trace JSONL SHA、arrival身份SHA、request数和固定顺序SHA；
- model/revision、tokenizer、native namespace/hash及逻辑父链算法；
- block tokens、KV group数、row bytes、完整逻辑块bytes和geometry来源；
- access/oracle文件SHA。

所有JSON使用UTF-8、排序key和紧凑分隔符生成；JSONL每行以单个LF结尾。access、oracle和
decision语义投影在相同输入和配置下必须一致。`decision_cpu_ns`是实测值，因此完整
decision文件SHA不承诺跨run相同；`decision_semantic_sha256`明确排除该时钟字段。未知数值
为`null`，实际观测为零才写`0`。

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

`EvictionContext`至少包含：

- `decision_seq/logical_step`、mode和required bytes/count；
- 决策前resident hash；
- 按确定tie-break排序的候选；
- 每候选logical key、bytes和当时可观测信号；
- candidate-window是否截断。

`VictimDecision`至少包含：

- policy ID/version；
- selected logical IDs；
-稳定reason和可选有限score；
- policy state digest；
- decision CPU时间和算法特有有界开销。

非法、重复、数量不足、越界或异常结果确定性回退LRU并记录fallback。只有真实成功eviction
后才发`eviction_success`；后续同logical key真实access才可产生ghost recall。失败或
resource-skipped不产生resident、命中或正反馈。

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

当前v1实现只开放前两种滚动回放。`reference_snapshot`在原生事件尚未补齐并规范化
resident/candidate、protected/ref、backing及GPU-completion状态前明确fail closed；不得用
逻辑access stream重建或猜测当前SAVER。

## 6. 成本与指标

成本统一采集但按动作解释：

- CPU victim：未来复用概率、连续prefix重算收益、bytes和驻留时间；
- SSD backing：预期reuse收益减未来store成本；
- SSD load：recompute、load和deadline比较；
- 已发生store成本是沉没成本，不提高victim保留价值。

阶段0的主要离线指标为：

- logical block与连续prefix token命中；
- avoided recompute us；
- regret vs明确标注的Belady上界；
- victim逐key归属；
- policy CPU ns/event、scan steps和metadata bytes/key。

离线结果不得写成SAVER external hit、LMCache physical retrieved、GPU恢复、TTFT、吞吐、
goodput或有效上下文扩展。物理指标只能来自原生`completed`事件。

## 7. Decision与物理对账

原生diagnostic使用独立的`saver.native-eviction-decision.v1`事件，不能冒充离线
`saver.policy-decision-trace.v1`。原生decision row至少记录：

- decision/logical step、请求释放的physical key数；
- resident hash、native过滤候选顺序及真实窗口截断状态；
- PolicySignals快照、selected victims、score/reason/fallback；
- 成功`policy_eviction_applied`结果、state digest和decision CPU时间；LRU不产生学习feedback。

当前producer的native单位是physical key，只报告requested key数；每key bytes及完整
protected/ref/backing/GPU-completion快照仍待reviewed geometry与原生runner组合。因此该事件
足以审计候选/选择/应用，不足以单独启用`reference_snapshot`。

`policy-physical-reconciliation.v1`先复用现有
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
- LRU/current在reference snapshot上selected victims、reason和fallback逐项一致；
- 所有victim来自安全候选且KV group完整；
- oracle对象无法由策略adapter访问；
- physical prepared/completed逐request/key双向闭合。

任何trace/tokenizer/hash、logical/native key映射、KV group、candidate/resident、未来泄漏或
source对账失败，立即停止，不实现生产策略、不运行原生收益A/B。

当前本地实现已经具备schema、v3 materializer、LRU/Belady逻辑回放、成本聚合、raw事件
规范化与物理对账，并新增diagnostic eviction事件。策略侧另有纯离线SIEVE、
byte-aware ARC和LHD-inspired value-density adapter；它们只消费本合同的policy-visible
字段，不改变五类工件schema、resident生命周期或物理对账。

当前尚未物化真实Qwen3-4B工件，也未取得可用于`reference_snapshot`的完整原生快照。
因此这些adapter只能生成逻辑回放候选；“LRU/current逐决策重现”、跨策略正式比较和原生
资格仍是后续门禁，不得写成已经通过。
