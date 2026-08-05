# Ghost-PACE之后的策略结构改革：审计、测量合同与实施计划

> 日期：2026-08-05
> 当前实现身份：`ghost-survival-ranker.v1`
> clean source checkpoint：`815b7dbffd69cb0817a24c4e32bc7880119adc97`
> 准确名称：Ghost引导的自适应前缀价值—生存排序器
> 当前裁决：Measurement Fast与analysis-only骨架已闭合；第一次canonical Signal尝试在回放完成后
> 因继承成本的commit合同冲突退出，属于workflow-analysis `N/A`而非策略No-Go。源修复与冻结工件
> 预检已闭合；等待一次明确重试Go。未接生产、未运行heldout或原生A/B。

## 1. 结论先行

v1-v12已经证明，问题不主要是学习率或Python速度，而是两套完整proposal高度共线、首缺口反馈
稀疏、scatter奖励污染主目标，以及一跳诊断不能代表滚动resident闭环。新路线把在线学习从
“选择整套淘汰方案”下沉到64个LRU安全候选内部的固定维度联合排序：每个候选同时计算recency、
快慢prefix生存、条件生存、复用与Ghost regret，fast/slow两套负熵正则乘法权重用fixed-share
追踪概念漂移。

LRU在这里是低压保险、冷启动和确定性tie-break，不再是策略主体。候选的目标不是尽可能远离LRU，
而是在replacement频繁、历史信号充分时直接保留更可能贡献未来**连续prefix**的块；低压力和证据
不足时退回精确LRU。公开表述只使用“Ghost引导的负熵正则乘法权重更新”，不把历史实现夸大为
完整FTRL-Proximal。

当前只完成了可便宜证伪的测量和analysis-only实现。D187复核证明云端数据盘XFS、RAID1和实际字节
复制/校验均正常，先前卡顿主要是大文件经SSH标准输出的传输表现，不是坏盘或文件系统损坏证据。
冻结access、manifest、LRU evaluation和cost profile/samples已经按完整SHA闭合，没有重生成数据或
改写authority。第一次candidate replay实际完成并生成decision trace，但后处理错误地把合法继承的
旧成本profile送入要求同commit的全局evaluation，随后退出且未形成可用candidate指标。因此该次仍
为`N/A`，不能把decision存在、历史Belady或一跳AUC冒充新路线通过。

## 2. 指标树与决策口径

| 层级 | 指标 | 当前可用性 | 决策用途 |
|---|---|---|---|
| 1 | 原生有效上下文扩展倍数 | `N/A`，需方向性原生固定压力点 | 最高结果指标；决定是否值得继续 |
| 2 | 原生request goodput、token throughput | `N/A` | 与上下文倍数共同决定Release价值 |
| 3 | 真实GPU-ready连续prefix复用 | reducer已实现，尚无新run | 原生因果桥；完整KV group与GPU load是硬前提 |
| 4 | 逻辑连续prefix命中 | 冻结calibration可测，当前工件不可读 | Signal/Fast筛选，不冒充原生收益 |
| 5 | 普通命中 | 可测 | 只作scatter/污染诊断 |
| guardrail | decision total-wall、资源、fallback | 可测 | P95最多LRU 3倍；不因1-3倍变慢否决显著顶级收益 |

Fast预登记门为：整体连续prefix至少`+0.50 pp`、高压力至少`+1.00 pp`、六场景至少4个不退化、
单场景最大回退`0.25 pp`、逻辑净节省绝对为正且至少为LRU的90%、decision total-wall P95不超过
LRU 3倍。Fast仍只是代理；最终是否接受由原生有效上下文与goodput裁决。

## 3. 当前调用链和状态所有权

生产路径当前仍是冻结的v12路径，本轮未修改：

```text
vLLM CachePolicy / primary manager
  -> SAVERAdvisoryCachePolicy.evict
     -> ref==0、非protected的LRU安全窗口
     -> SAVERPolicyCoordinator.rank_eviction_candidates
        -> PACEEvictionEngine形成pending proposal
     -> manager实际删除physical keys
     -> record_eviction / terminal decision close
  -> 后续完整logical KV groups真正ready
     -> PrefixBreakOutcomeTracker给出prefix_hit/scatter_hit/unknown
  -> finish_request
     -> opaque generation事务提交学习反馈
```

新analysis-only路径独立存在，不是生产注册项：

```text
PolicyAccessEvent（无request/scenario/oracle标签）
  -> CausalSurvivalAuditPolicy.on_access暂存
  -> replay重建resident和有界LRU候选
  -> PrefixSurvivalRanker.rank（最多64候选、6维）
  -> replay实际应用logical victims
  -> on_feedback(evict)精确闭合后发布Ghost/prediction
  -> hit/miss结果按opaque generation暂存
  -> finish_chain(commit_allowed=True)才更新快慢压力、生存表和权重
```

| 状态 | 唯一所有者 | 新路线边界 |
|---|---|---|
| resident/LRU顺序、ref、protected、物理slot、真实删除 | vLLM CachePolicy/回放数据层 | 策略只读当前安全窗口，不改ref、不扫窗口外resident |
| payload、SSD、promotion、flight、allocator | 现有数据面 | 完全不修改 |
| request身份与prefix首断点内部状态 | PrefixBreakOutcomeTracker | 策略只见opaque generation和终态三分类 |
| 64候选的瞬时feature/score | ranker调用栈 | `O(window*d)`临时空间，调用后释放 |
| candidate-local历史 | PrefixSurvivalRanker | 最多4096 content；仅已闭合访问更新 |
| 条件生存表 | PrefixSurvivalRanker | 固定`16×4` cells |
| fast/slow feature weights与bank mixing | PrefixSurvivalRanker | 6维常数状态，fixed-share适应漂移 |
| 精确Ghost | PrefixSurvivalRanker | 最多512项；unknown/overflow只censor |
| pending request feedback | adapter | 最多2048项；整链失败全部丢弃 |
| 快慢miss pressure | adapter | 只由已闭合历史hit/miss更新；当前请求不能影响自身选择 |
| benchmark/trace/oracle身份 | bundle lock | oracle强制`analysis_only`，候选对象不可读取 |

## 4. v1-v12教训如何进入新结构

| 失败证据 | 本轮继承 | 禁止复活 |
|---|---|---|
| 两proposal共线，v8/v12等于LRU | 学习器直接组合候选级特征 | `ghost-pace.v13`、再调proposal常数 |
| v2/v5/v11普通hit改善却不改善连续prefix | prefix/scatter分开；scatter是0目标 | 用普通hit补首缺口主门 |
| 104个first-break正例淹没于13,219次recall | retained prefix/scatter提供密集Brier反馈，first-break只高权重纠错 | 只靠稀疏Ghost训练 |
| 旧ARC隐藏T1/T2、full-resident扫描 | 只看最老64个安全候选 | 窗口外resident或隐藏完整cache状态 |
| proposal先学、实际删除后失败 | eviction exact terminal close才commit | fallback、partial、resource-skip学习 |
| block-event时钟在长请求内把信号衰减掉 | 访问反馈按完成chain提交 | 当前未闭合请求推进学习时钟 |
| 一跳AUC与静态position混淆 | 只接受完整滚动replay结果 | position/request/tenant/phase/scenario/future作为policy输入 |
| v1/v7 Python热路径昂贵 | 6维、64 buckets、无排序、硬状态上限 | per-candidate dict/wrapper、heap或full sort |
| v8以后成本已非主因但质量仍弱 | 允许P95 1-3倍换显著顶级收益 | 为极小延迟牺牲上下文与吞吐 |

## 5. 前沿技术对比与取舍

完整来源、PDF SHA和许可边界见[策略改革论文索引](../references/policy/README.md)。

| 技术 | 可借鉴点 | 复杂度/适配 | 风险与不可照搬 |
|---|---|---|---|
| LHD / SAECache | 条件生存概率、时间分布随workload变化 | 固定64-cell生存表，选择`O(window*d)` | 不引入语义token类别、多队列或全cache heap；SAECache为新预印本 |
| LRB / 3L-Cache | 密集延迟标签、过滤低价值训练、降训练频率 | 只把未来next-use用于独立分析；在线用已完成prefix/scatter | next-use是未来信息，不能送入policy |
| LeCaR / Cacheus | regret与资源受限时适应收益变大 | regret下沉到稳定feature bank | v1-v12已否决两套完整proposal轮转；不复活LRU/LFU专家混合 |
| fixed-share / delayed online learning | shift后恢复、反馈归属原动作 | 快慢bank + fixed-share；Ghost绑定真实eviction | 瞬时候选不是稳定bandit arms；未返回不等于奖励 |
| TinyLFU | one-hit污染、低成本近期频度 | 当前只用精确access count诊断 | admission不是本轮replacement合同；sketch碰撞不能承担Ghost责任 |
| SIEVE / S3-FIFO | scan resistance、lazy promotion、quick demotion | 若本路线无headroom，作为下一条独立结构候选 | 需要queue/admission状态，不能冒充标准实现或塞进本候选调参 |
| learning-augmented caching | 预测失准时的稳健fallback | 低压LRU保险、oracle隔离 | 论文advice不可假定在线存在 |
| SGLang RadixAttention / vLLM APC | prefix连续性与吞吐才是系统目标 | 物理reducer只认完整block/group和真实GPU completion | 不改vLLM radix/hash、ref、free queue或allocator |

推荐顺序只有一条：先证伪生存排序器；如果其rolling headroom不足，整条停止，再另立
TinyLFU/SIEVE/S3-FIFO式admission/queue结构，不做混合补丁。

## 6. 已落地模块

| 文件 | 职责 | 与sql工作解耦方式 |
|---|---|---|
| `experiments/policy_replay/authority.py` | bundle lock与LRU carry-forward | 锁定clean commit、实际argv、policy/native资源和semantic/performance lane，不改变access生成schema |
| `src/runtime/prefix_reuse_metrics.py` | 物理连续prefix reducer | 消费请求与GPU completion标准行；不依赖workload生成器内部对象 |
| `src/saver/scoring/prefix_survival.py` | 纯因果评分与在线学习核心 | 不导入vLLM、replay、payload或物理ID |
| `experiments/policy_replay/structural_audit.py` | analysis-only回放适配器 | 只消费冻结`PolicyAccessEvent/EvictionContext/ReplayFeedback`合同 |
| `experiments/policy_replay/structural_gate.py` | 预登记Signal/Fast裁决 | phase/scenario只在事后分组，不进入策略输入 |
| `experiments/policy_replay/structural_run.py` | authority-bound单次运行器 | baseline不匹配时回放前停止；staging失败自动清理 |
| `tests/test_saver/test_policy_structural_reform.py` | authority和物理指标反例 | 合成小事件，不生成trace |
| `tests/test_saver/test_prefix_survival.py` | 排序、学习、状态和事务 | 纯内存单元测试 |
| `tests/test_saver/test_structural_audit.py` | replay边界与压力因果性 | 合成access stream，不接benchmark runner |
| `tests/test_saver/test_structural_gate.py` | 固定门禁和CLI authority | 合成六场景，不读取真实benchmark |

sql可以独立改trace/workload/benchmark，只要输出既有access schema和新的bundle lock；策略侧只通过
SHA与合同消费，不读取她的generator实现。双方合并时先比bundle lock和metric contract，再决定
哪些baseline可carry forward，candidate commit本身不会让LRU失效。

## 7. 复杂度与信号设计

特征维度固定为6：

1. `recency`：当前64窗口内的LRU rank；
2. `prefix_fast`：近期已闭合连续prefix概率；
3. `prefix_slow`：长期已闭合连续prefix概率；
4. `survival`：按age与reuse桶统计的条件生存概率；
5. `reuse`：有界压缩后的访问次数；
6. `ghost_regret`：真实淘汰后形成首缺口的近期后悔。

分数是6维权重的凸组合，最低价值先淘汰。采用64个固定score bucket保持线性选择和LRU tie-break；
不使用sort、heap、窗口外身份或未来标签。fast bank快速追shift，slow bank避免短噪声，bank间也用
fixed-share。dense retained反馈权重1，真实first-break Ghost权重4，scatter/确定false为0目标，
unknown和未返回均censor。

实现审计时发现replay的`cpu_pressure`在淘汰点几乎恒为1，不能表达用户要求的低/高访问压力。
适配器因此改用**已经完成并commit的历史hit/miss**快慢EWMA，再与当前CPU占用合成压力；当前请求
的miss在自身finish前不可影响选择。这个修复使“低压LRU、高压学习”成为真实动作差异，而非名称。

## 8. Fast → Candidate → Release执行计划

### Fast A：Measurement（已完成）

- 修改：`authority.py`、`prefix_reuse_metrics.py`及聚焦测试；
- 主指标：物理连续prefix统计是否fail closed；
- guardrail：oracle隔离、完整KV group、payload/load completion、N/A语义；
- 证据：全部四个新增聚焦测试文件纳入当前`35 passed`。

### Fast B：Signal Audit（源修复完成，等待一次明确重试Go）

- 输入：冻结calibration access/LRU/oracle、455块bounded、既有SHA；
- baseline：LRU carry-forward，不重跑LRU；
- 主指标：analysis-only causal rolling连续prefix；
- 继续门：整体`+0.50 pp`、高压`+1.00 pp`、密集有效反馈至少1000、高压覆盖至少4/6场景；
- guardrail：oracle不进入policy对象，fallback 0，64窗口，有界状态；
- 执行器：`structural-signal`已实现并预登记固定阈值。candidate manifest/evaluation固定no-cost并
  绑定当前commit；继承成本profile/samples独立验证canonical bytes、SHA、重聚合、模型、tokenizer、
  geometry、context后，只用于明确标注为非原生性能的external logical proxy；
- 第一次有效尝试完成了122,880-event replay并生成约1.37 GiB decision trace，随后因旧实现把
  `105d0a9`成本profile送入`66b1b36`全局evaluation而退出2。该失败是`N/A`，不是Signal No-Go；
- `815b7db`修复后，云端authority、LRU legacy claim内存兼容视图和继承成本预检全部通过，正常输出
  与`.failed-analysis`均尚不存在；按实验规则不自动重试；
- 停止：任一主门失败，只允许一次诊断分类，不调seed/rate/capacity/常数。

### Fast C：唯一canonical逻辑点（未解锁）

- 只有Fast B通过才实现生产adapter并冻结候选source SHA；
- 继承同bundle的LRU、Belady和cost，不重复运行；
- 运行一次candidate bounded replay并source-first分析；
- 同时满足第2节全部Fast门才升级；否则路线终止，不做v2式渐进修补。

### Candidate（未解锁）

- 只重复candidate固定点一次确认语义和收益；
- 补受影响生产状态机的聚焦错误路径，不跑SSD/restart/MLT无关矩阵；
- 重复通过后才申请heldout Go；heldout只跑一次且不调参。

### 方向性原生点与Release（未解锁）

- heldout前方向性原生点虽获原则许可，仍需`current-status`独立Go和完整lane身份；
- 同trace、arrival、模型、geometry、资源和`--workload-gpu-blocks`比较LRU；
- 先验证same-boundary正确性与真实GPU load，再按有效上下文倍数、goodput/吞吐、物理连续prefix、
  延迟/资源顺序裁决；
- 最终候选才运行Release测试和正式容量/goodput矩阵。

## 9. 当前验证、故障复盘与阻断

- 项目环境：本地`/home/hourglass5177/miniconda3/envs/proj21-vllm/bin/python`；云端正式环境
  `/root/miniconda3/envs/proj21-vllm/bin/python`；
- 初始结构实现聚焦结果为`35 passed in 0.40s`；成本隔离与失败工件修复由实际
  `gpt-5.6-sol + high` coder完成，相关两文件最终为`35 passed in 0.98s`，目标`compileall`与
  `git diff --check`均通过。按提效规则主Agent未机械重跑同组测试；
- `git diff --check`：通过；
- 默认base Python缺pytest的首次命令在collection前退出，不计测试失败；
- Luna-max只读审计发现并已修复：部分/乱序淘汰可误提交、plan可重复消费、Ghost与chain时间倒流、
  chain逐条提交非原子、state digest遗漏学习状态、authority未锁lane/schema/argv，以及物理reducer
  对不可哈希source抛异常。修复后exact terminal、批量预检、增量mutation-chain digest、
  canonical bundle/scope和malformed N/A均有聚焦反例；content-cap丢失prediction也显式计数；
- D187磁盘复核：`/root/autodl-tmp`为`/dev/md127`上的XFS，RAID1为`[UU]`，约24 GiB可用；实际
  XFS→`/tmp`字节复制与SHA成功，内核无XFS/RAID错误。较大JSON直接经SSH stdout超时属于传输/输出
  现象，不能据此诊断坏盘；未运行`xfs_repair`、格式化、覆盖或替换canonical工件；
- canonical access为`111,012,826 bytes / 122,880 events`，SHA
  `422ace7f...88b`；manifest、LRU evaluation、cost profile/samples的冻结SHA均已重新闭合。LRU
  carry-forward继续使用total-wall sum `55,131,961,296 ns`、P95 `1,295,734 ns`和逻辑净节省
  `16,774,036.393659942 us`，不重跑基线；
- 第一次有效Signal尝试在clean `66b1b36`、CPU0、`PYTHONHASHSEED=0`运行约425秒，replay完成时
  decision trace为`1,371,697,947 bytes`；随后全局evaluation报
  `cost profile commit differs from replay repository commit`并退出2。runner清理了staging，磁盘
  回到约24 GiB可用；没有evaluation/adjudication可作策略结论。driver stderr SHA为
  `2a8ef354...61a0`，该次Material Passport状态为crashed/N/A；
- 修复checkpoint `815b7db`已推送并在云端建立clean隔离worktree
  `/root/autodl-tmp/proj21-structural-signal-815b7db`。新bundle lock SHA为
  `827a6433...e6da`，carry SHA为`64ef0797...a734`；122,880-event只读预检确认context 4096、
  block 16、LRU carry无mismatch，且成本commit豁免被显式记录；
- Signal指标、candidate fixed point、有效上下文、吞吐和物理新run结果仍全部为`N/A`。

当前恢复条件不是修盘，而是用户对已解释的crashed/N/A尝试给出一次明确重试Go。收到Go后只运行
`815b7db`冻结Fast B一次；不得重生成或替换工件、重跑LRU/Belady/cost，或借heldout绕过。

## 10. 停止条件

- Signal Audit低于整体`+0.50 pp`或高压`+1.00 pp`；
- 有效密集反馈不足1000，或高压力覆盖少于4/6场景；
- 唯一Fast净节省非正、低于LRU 90%，或连续prefix未达门；
- 任何policy输入含request/tenant、phase/scenario、静态位置、未来长度或next-use；
- 扫描64窗口外resident、状态无硬上限、复杂度超过`O(window*d)`；
- 修改SSD、payload、allocator、ref、promotion、async或vLLM源码；
- D187时重生成工件、猜geometry或把N/A写成No-Go/Go；
- 为失败候选追加seed、rate、8192、容量、heldout、原生A/B或`ghost-pace.v13`式修补。

## 11. 当前文件级下一步

收到明确重试Go后，先不改生产源码：用`815b7db`已冻结的`structural-signal`入口在calibration只
运行一次，保存decision、no-cost evaluation、ranker终态、external logical proxy、bundle lock和
紧凑adjudication；post-replay后处理失败时原子保留`<output>.failed-analysis`及`failure.json`，不再
丢弃昂贵decision工件。只有全部Signal门通过，才修改：

- `src/integration/vllm/offloading/policy.py`：生产信号规范化与事务adapter；
- `src/saver/engine/`：接入纯ranker，不复制学习逻辑；
- `docs/policy-contract.md`、`docs/policy-replay-contract.md`：冻结新identity与生产/replay同义；
- 只补对应聚焦测试。

若Signal门失败，上述文件一个都不改，直接冻结`ghost-survival-ranker.v1` analysis路线，下一次改革
另立admission/queue结构，不做渐进修补。
