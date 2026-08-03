# 策略回放Stage 0实现报告

> 历史实现检查点。Stage 1、ARC-LRU v2及四策略校准已在后续报告完成；本文末尾的缺口和
> 下一步不得当作当前任务。现状见[当前状态](../current-status.md)。

日期：2026-07-29

## 1. 结论

本轮已经实现可交给策略侧消费的本地Stage 0骨架，但尚未取得当前SAVER的原生快照重现或
任何性能收益：

- formal v3 trace可物化为策略无关的完整逻辑block访问流；
- future/oracle标签位于独立sidecar，普通policy接口不可见；
- LRU和显式oracle-only Belady可进行CPU replacement回放；
- 当前SAVER不能由逻辑访问流无歧义重建，adapter按合同fail closed；
- scheduler diagnostic新增完整native candidate/victim事件，summary热路径不生成；
- 实测cost支持缺样本为`null`；
- raw native source先经现有严格aggregator验证，再映射到logical key并闭合
  prepared→completed、KV group、source和SSD flight。

这是一套公平实验输入和审计工具，不是新驱逐策略，也没有修改SSD、promotion、payload、
allocator、ref或生产默认值。

## 2. 关键边界

### 2.1 logical key不是native key

`logical_content_id`使用带domain/version的token父链SHA256。每个block的身份包含此前完整
prefix，避免“当前token块相同但父prefix不同”被错误合并。geometry必须同时冻结：

- model/revision和tokenizer；
- logical content算法；
- native hash和namespace身份；
- block tokens、KV group、row bytes和完整逻辑块bytes；
- geometry来源。

该logical ID只用于锁定trace内公平比较，不能写成vLLM `OffloadKey`。

### 2.2 policy看不到分析标签

access artifact保留scenario/state/session/tenant/prefix lineage供事后切片，但
`PolicyAccessEvent`不携带analysis metadata或request ID。next-use、future fanout、
reuse-before-eviction和Belady信息只存在于oracle sidecar。

### 2.3 原生与离线decision分开

- `saver.policy-decision-trace.v1`：离线logical replay输出；
- `saver.native-eviction-decision.v1`：scheduler diagnostic原生候选/选择事件。

原生事件记录resident/candidate顺序和SHA、candidate signals、proposed/selected、
fallback、policy state SHA、策略选择区间墙钟elapsed（历史字段`decision_cpu_ns`），并用
`decision_id`连接成功
`policy_eviction_applied`。SAVER另外发学习feedback，LRU保持零学习事件。finished owner
从活动映射移除后，diagnostic仍保留一个有界的最后
request/position绑定，用于后续logical/native映射；summary模式不维护该表。同一run内
cache reset只清待处理映射，不重置decision序号，避免reset前后的applied链使用重复ID。

### 2.4 source对账不把全部demand当external

GPU/APC/local demand可以完全没有external事件；因此对账的期望集合不是整条access stream。
一旦某个logical block进入external prepared集合，则它的全部预期KV groups、source及
SSD job/generation必须一致，且每组必须存在唯一且按时间排序的completed。prepared-only、
同块缺组、未知request/position/logical key、source/flight冲突均失败关闭。
raw shard还必须属于同一run；scheduler与worker的`process_start`必须具有相同非空
commit/model且`git_dirty=false`。SSD完成记录的flight generation必须为正数；不能用
generation 0伪造已完成的物理恢复。

## 3. 实现位置

- `experiments/policy_replay/contracts.py`：五类v1合同、canonical JSON/SHA和严格validator；
- `experiments/policy_replay/materialize.py`：v3/tokenizer/geometry核验与access/oracle物化；
- `experiments/policy_replay/replay.py`：接口、LRU、Belady、bounded/full回放和语义SHA；
- `experiments/policy_replay/artifacts.py`：cost、raw source规范化和物理对账；
- `experiments/policy_replay/__main__.py`：materialize/replay/cost/reconcile/validate CLI；
- `src/integration/vllm/offloading/policy.py`：diagnostic-only native eviction decision事件。

`logical_production_bounded`把生产`max(64, 4*n)`物理key窗口按KV group换算为完整logical
block窗口；不能释放所需bytes时不静默扩大窗口。

## 4. 当前证据与限制

本轮聚焦正反例覆盖：

- parent-chain同prefix相等、异prefix分离；
- access/oracle相同输入稳定SHA；
- request rows连续不回流、arrival恒定、token位置从0连续；
- 递归future字段泄漏拒绝，oracle标签从access逆序重算并逐项核对；
- policy不可见analysis metadata/request ID；
- manifest geometry与每条row强绑定；
- LRU logical replay与current-SAVER fail-closed；
- cost无样本保持`null`；
- raw source复用现有aggregator；
- prepared-only、同块缺KV group和未知logical映射失败；
- native decision与成功eviction applied/feedback以decision ID闭合，reset前后ID不重复；
- summary模式不生成大candidate事件。

用户CLI只开放raw source输入；内部normalized rows只是经过authority校验后的纯函数边界，
不能从命令行手写并生成物理有效报告。

最终本地验证为两个受影响文件`103 passed`、全核心`200 passed`；module boundaries、
repository hygiene、compileall、全部policy-replay CLI help和`git diff --check`通过。
独立tester和最终只读auditor结论均为`NO-BLOCK`。auditor另行验证了Belady必须显式启用
oracle、构造序列的LRU/Belady差异、重复回放semantic SHA稳定，以及多KV-group下候选窗口
换算和truncated标记。

尚未完成：

- 真实Qwen3-4B tokenizer与reviewed production geometry的正式Stage 0工件；
- 完整native reference snapshot及LRU/current逐decision 100%重现；
- 连续prefix Belady收益、ARC/SIEVE/value-density策略；
- 任何原生A/B、吞吐、有效上下文、命中率或延迟收益。

因此正式性能仍为No-Go，云端、goodput、容量搜索、完整消融和最终矩阵继续冻结。

## 5. 下一步

实现和合同已以`72a82300d261d863349bc704e3f37a881b08670f`提交并推送`gzy`。后续：

1. 把schema和最小示例交给ljx，先只实现纯策略adapter。
2. 后续取得单独书面Go后，才用真实Qwen3-4B物化一组Stage 0工件并采集一次
   diagnostic reference snapshot。
3. 只有LRU/current snapshot复现和physical reconciliation全部闭合，才进入
   LRU/ARC/SIEVE/Belady离线比较；失败立即停在合同层。
