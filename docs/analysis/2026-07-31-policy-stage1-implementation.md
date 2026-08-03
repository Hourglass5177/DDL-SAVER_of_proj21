# 2026-07-31 策略Stage 1本地实现与下一阶段门禁

> 历史实现检查点。本文记录合同代码和当时缺口；后续已完成ARC-LRU v2及四策略calibration，
> 但仍无heldout、完整current-SAVER snapshot或原生A/B。现状见
> [当前状态](../current-status.md)。

## 1. 结论

ljx首轮Qwen3-4B离线结果不能支持“新策略无效”的泛化结论，但足以否决当时三份实现直接进入
生产：

| policy | 普通命中率 | 命中块 | decision p50 |
|---|---:|---:|---:|
| LRU | 66.569% | 4090 | 44.20 us |
| ARC | 62.712% | 3853 | 956.65 us |
| SIEVE | 12.223% | 751 | 869.20 us |
| value-density | 12.223% | 751 | 1551.97 us |

SIEVE与value-density完全相同的命中数不是“两个算法数学等价”的证据。静态审计发现：

1. 两者都可能在同一访问流、同一容量和同一fallback路径下退化到相似选择；
2. 旧value-density没有成本时把所有candidate score写成`null`，工件无法证明真实排序；
3. 旧bounded SIEVE仍沿global hand扫描并清除窗口外visited状态，违反生产窗口可观测边界；
4. 旧ARC在`select_victims`成功feedback之前更新`p`等状态，fallback/失败会污染下一决策；
5. 原报告只统计散点block hit。对prefix KV而言，第一个miss之后的孤立hit通常不能作为从
   token 0开始的完整可复用上下文。

因此正确处理不是继续相信或重复旧命中率，而是先修合同和实现，再用连续prefix与净节省重新
评价。当前本地树已经完成这条实现；尚未生成正式Qwen工件，也没有新的性能结论。

## 2. 本轮实现

### 2.1 工件与CLI

新增：

- `saver.policy-eval-run.v1`：绑定run、trace role/layout、argv、环境、commit/dirty、
  access/decision/oracle/cost SHA、模型、geometry、策略源码/config、capacity/mode及计时；
- `saver.policy-evaluation.v1`：普通命中、连续prefix、phase/scenario、策略选择区间墙钟
  elapsed（历史字段`decision_cpu_ns`）及成本；
- `saver.policy-comparison.v1`：candidate相对LRU和bounded Belady普通命中上界的硬门禁；
- `saver.policy-alpha-selection.v1`：固定alpha网格选择；
- `saver.native-reference-snapshot.v1`：每decision独立原生快照。

CLI新增：

- `replay`输出`run-manifest.json`；
- `analyze`输出evaluation；
- `select-alpha`只接受alpha 1/2/3；
- `compare`执行LRU/candidate/bounded-Belady门禁；
- `materialize-snapshot`只接受raw native events并作诊断access联结；
- `reference-replay`独立重现native LRU/current-SAVER；
- `validate`覆盖新增工件。

独立tester最初复现了两类证据绕过：编辑evaluation的自报clean/semantic字段可骗过
`compare`，不同cost SHA也可能被混比；手写snapshot无需raw/access即可得到LRU
`valid=true`，且删掉逐key applied事件仍可只靠terminal closure通过。当前实现已关闭：

- `compare/select-alpha`不再接受evaluation JSON作为资格输入，必须从共同canonical
  access/manifest/cost和每个策略的decision trace/run manifest重新执行分析；
- cost的完整SHA三方一致，commit/model/context及已提供的revision/tokenizer/geometry与
  run闭合，baseline/candidate/Belady的clean/fallback/semantic/cost共同进入硬门禁；
- snapshot绑定access stream、access manifest和raw native event SHA；
- 每个selected key必须有唯一连续index/count的逐key applied事件，且时间位于decision和
  terminal closure之间；
- resident/position mapping、candidate/eligible prefix、proposed/selected/applied交叉闭合；
- `reference-replay`强制重新读取raw/access物化snapshot并逐字比对，不能只读手写snapshot。

### 2.2 连续prefix与成本

分析器从access和decision trace重建每个event前后的resident。对每个request：

1. 从`token_start=0`开始；
2. resident block计普通hit；
3. 第一个miss关闭该request的continuous-prefix窗口；
4. 后续孤立hit仍保留在普通命中统计，但不进入连续prefix；
5. 按overall、phase、scenario分别汇总。

成本定义冻结为：

```text
recompute_us_per_token = recompute.p50_us / block_tokens
cpu_load_us_per_token = cpu_load.p50_us / block_tokens
avoided_recompute_us = continuous_prefix_hit_tokens * recompute_us_per_token
cpu_load_us = continuous_prefix_hit_tokens * cpu_load_us_per_token
net_prefix_saved_us = avoided_recompute_us - cpu_load_us - decision_cpu_ns_sum / 1000
delta_net_vs_lru = candidate.net_prefix_saved_us - lru.net_prefix_saved_us
```

cost profile必须同时具备冷重算与CPU→GPU load实测、绑定canonical raw samples SHA，并
由资格路径从样本重聚合逐字核对；还须与run manifest SHA、模型和完整request context
匹配。缺失或不匹配时收益为`N/A`，candidate不能进入原生A/B。

最终auditor指出标准farthest-next-use Belady只最大化普通block hit，它自身的连续prefix
不一定最优。当前门禁因此不再比较`candidate continuous <= Belady continuous`，而使用
可证明的`candidate continuous <= Belady ordinary hits`；后者由“连续命中是普通命中的
子集、标准Belady最大化普通命中”得到，是保守但有效的上界。

### 2.3 heldout

canonical trace默认行为保持不变。新增`policy-heldout-v1`：

- Qwen3-4B revision：
  `1cfa9a7208912126459214e8b04321603b3df60c`；
- 480 requests、4096 context、128 suffix、32 output；
- high-burst、2 RPS、seed `20260731`；
- 固定`SyntheticEngineeringContentAdapter`，content salt：
  `ddl-saver-policy-heldout-v1`；
- cold_start/learn/shift/adapt/recall分别把六个scenario左旋1/2/3/4/5；
- 每个phase×scenario内部16个role顺序不变。

生成器拒绝任何不一致参数或替换content adapter；manifest冻结layout contract、content
identity、salt、各phase scenario顺序和role。正式compare还用本地冻结tokenizer、固定
Synthetic adapter和全部冻结参数重生成完整trace逐字比对，再重新物化access，不能靠自报
layout/content标签制造reuse。旧canonical trace SHA与排序不因新variant改变。

### 2.4 adapter

当前离线adapter：

- `sieve-exact.v1`
  - full模式保留精确FIFO/hand语义；
  - bounded模式只读取和修改当前candidate window；
  - 窗口外visited/hand不被扫描或提交；
- `arc-byte-aware.v1`
  - hit、ghost adaptation、capacity、`p`和eviction全部先形成pending projection；
  - 仅成功feedback提交；
  - failed feedback清除全部pending；
- `lhd-inspired-value-density.v2`
  - 保留旧路线作为冻结对照；
  - 有成本时输出真实value-density；
  - 无成本时输出实际decayed-frequency排序值，不再用全`null`伪装可解释性；
- `lhd-inspired-prefix-density.v3`
  - 仅从已观测access和成功feedback维护有界history/predecessor/resident shadow；
  - 缺失resident ancestor的orphan优先逐出；
  - feedback阶段增量维护最长连续resident descendant span；
  - selection只线性访问当前window；
  - keep density为
    `frequency/(age+1)^alpha * recompute_us_per_token * span_tokens/logical_bytes`；
  - tie-break固定为orphan、score、last access、logical ID；
  - alpha只允许1、2、3；无成本只使用unit cost作开发排序，正式net仍为`N/A`。

冻结接口不提供request ID或显式父边。v3只在相邻event具有相同arrival、相同KV groups且
token位置连续时学习保守前驱；无法确认时按orphan处理，不读取analysis metadata。

### 2.5 native snapshot

diagnostic producer在不改变默认策略或SSD/payload/ref/allocator/async生命周期的前提下，
新增：

- 全部ordered resident、protected/ref、backing/in-flight及filter原因；
- 每candidate完整`PolicySignals`；
- native content hash、group、request positions和last binding；
- current FTRL全weights/config、step/counter及必要RNG pre-state；
- proposed/selected/fallback、state digest；
- 逐key applied index/count和terminal selected→applied有序闭环。

producer不猜模型revision、row bytes、logical bytes或离线logical ID。materializer当前要求：

1. raw events只有一个run；
2. 所有`process_start`提供同一clean commit和model；
3. access geometry的model/group/bytes可用于诊断联结；
4. 每个native key可由request position和group联结到唯一logical ID；
5. producer invariant failures为空；
6. terminal applied与selected逐项同序；
7. future GPU/SSD completion从不作为policy input。

独立reference replay对LRU取candidate前N；对current-SAVER重建相同engine/FTRL weights/step和
RNG，再从完整PolicySignals计算候选。Ghost registry不需要复制：它对当前decision的影响已
包含在捕获weights；ghost event stream单独审计。

但当前raw producer没有runner/spec的resolved revision/config/tokenizer authority，也没有
从冻结token父链重算native content hash与namespace的证据。相同request ID/position并不能
证明相同内容。为避免虚假P4通过，snapshot新增authority边界并固定
`model_revision_closed=false`、`native_content_identity_closed=false`、
`native_ab_eligible=false`。这保留decision诊断价值，但P4在补齐上述authority前明确为
`unsupported/N/A`。

## 3. 所有权

### gzy负责

- `experiments/policy_replay/replay.py`、contracts、materializer、evaluation、snapshot、
  artifacts、CLI；
- heldout trace生成与冻结；
- native producer、snapshot materialization与production adapter边界；
- 正式工件、门禁、集成测试、current-status/analysis/handoff；
- 后续若门禁通过，将winner移植为显式非默认production mode。

### ljx负责

- 只负责`experiments/policy_replay/policies.py`中的离线adapter算法；
- 在canonical calibration上诊断SIEVE/ARC/v2/v3；
- v3只运行alpha 1/2/3，不增加隐藏参数、seed或trace变体；
- 提交算法说明、复杂度、policy config和semantic SHA；
- 不修改core replay/CLI、生产默认策略、SSD、payload、allocator、ref count或async状态。

共享测试最终由gzy整合到现有表驱动函数；`tests/test_saver`收集数必须严格保持200。

## 4. 后续执行顺序

### P2 calibration

1. 以固定Synthetic adapter、480×4096、suffix128/output32、high-burst 2 RPS和seed42
   重生成并逐字核对旧canonical calibration语义（历史SHA仅有截断记录，不单独作authority）；
2. capacity固定`1073479680` bytes，mode固定bounded；
3. 同一cost profile运行LRU、bounded Belady、SIEVE、ARC、v2及v3 alpha 1/2/3；
4. 每个策略做一次确定性repeat，冻结semantic SHA；
5. `select-alpha`按最大net、再最小CPU p95、再最小alpha选择；
6. 冻结adapter commit/config/source SHA、cost SHA、trace SHA和semantic SHA。

### P3 heldout

1. 只生成一次固定`policy-heldout-v1`；
2. 只运行预注册LRU、bounded Belady及选中的v3；
3. 不根据heldout修改alpha、权重、shadow上限或tie-break；
4. `compare`要求：
   - identity一致、clean、无oracle泄漏；
   - fallback 0、semantic稳定；
   - continuous prefix严格高于LRU；
   - `delta_net_vs_lru>0`；
   - 不超过bounded Belady普通命中上界。

phase/scenario连续prefix rate相对回退超过5%只记录warning；不会把整体硬门禁改成通过。

### P4 native reference（当前blocked）

先让runner/spec发出并绑定resolved revision/config/tokenizer及token-derived native
hash/namespace authority。完成后才在同一clean commit采集LRU和current-SAVER diagnostic
raw事件，分别执行`materialize-snapshot`与`reference-replay`并要求所有decision 100%闭合。
当前位置联结snapshot只能诊断，不构成P4通过。

### P5 production/native A/B

只有P3和P4全部通过且用户再次明确云端Go时：

- 新增显式`policy_mode=prefix-density-v3`，默认保持不变；
- 不修改manager、SSD、payload、ref或async状态，只接薄策略边界；
- 固定heldout trace，同资源，A=production LRU、B=candidate，顺序A→B，各一次；
- 不重试、不调参；
- request/response、trace/arrival、output、source/flight/group和资源任一失败立即停止。

单固定点最多形成该点的命中、连续prefix、延迟和吞吐结论，不能外推完整goodput、有效上下文
扩展倍数或最终矩阵。

## 5. 当前证据边界

本轮只形成本地代码和合同。尚缺：

- 正式Qwen3-4B calibration及heldout物化工件；
- 身份匹配的正式cost profile复核；
- 所有策略的新evaluation/comparison；
- native revision/content authority及正式LRU/current snapshots与100%重现；
- 新策略production adapter；
- 原生A/B、吞吐、有效上下文、物理命中率和延迟收益。

因此项目正式性能仍为No-Go。goodput、容量搜索、完整消融和最终矩阵继续冻结。

## 7. 最终独立复核

实现检查点`b796456`和状态检查点`3713b70`均已推送到`origin/gzy`。

- 独立tester：`NO-BLOCK`；
- 最终独立auditor：`NO-BLOCK`；
- `tests/test_saver`严格200项且`200 passed`；
- tester独立完成calibration seed42与heldout seed20260731的480×4096双生成，二者均
  deterministic；
- 修改聚合cost p50但保持原raw samples会被重聚合门禁拒绝。

以上仍是本地合同证据，不包含真实Qwen/GPU、正式性能、跨重启或P4 native authority资格。

## 6. 停止条件

任一项发生立即停止当前阶段：

- trace/layout/salt/model/revision/tokenizer/geometry/capacity/mode不一致；
- oracle/future字段进入普通policy；
- fallback非0或semantic SHA不稳定；
- cost缺失/不匹配；
- continuous prefix不高于LRU或net不为正；
- candidate连续prefix超过bounded Belady普通命中上界；
- native mapping、filter、FTRL/RNG/state digest或selected→applied不闭合；
- 原生request/output/source/flight/group/arrival/resource门禁失败。
