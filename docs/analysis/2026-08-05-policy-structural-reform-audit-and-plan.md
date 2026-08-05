# Ghost-PACE之后的策略结构改革：审计、测量合同与实施计划

> 日期：2026-08-05
> 当前分析身份：`causal-prefix-leaf-signal.v1`
> clean source checkpoint：`28e8c4ecf97802cd215b07ac1d4a561874ce5682`
> 准确名称：已闭合请求链驱动的64窗口局部后代叶信号审计
> 当前裁决：唯一完整滚动Signal为**No-Go**。48,340次结构动作只增加112个连续prefix tokens，
> 整体`+0.005697 pp`、高压`+0.009494 pp`，局部叶优先/cohort路线停止，不做v2或学习器补丁。

## 1. 结论先行

v1-v12证明两套完整proposal高度共线、首缺口反馈稀疏、scatter奖励污染主目标，一跳诊断也不能
代表滚动resident闭环。`ghost-survival-ranker.v1`随后检验了更强假设：把在线学习下沉到64个LRU
安全候选内，以recency、快慢prefix生存、条件生存、复用和Ghost regret联合排序，能否在高压力下
直接保留更可能贡献未来连续prefix的块。该假设已被唯一滚动Signal固定点否决。

失败不是策略没路由：49,357次决策中32,737次进入自适应路径，自适应路径约66.6%选择非LRU头，
score spread也从未为0；但连续prefix只增加16 tokens，且全部来自`learn/multi_tenant`，
`shift/adapt/recall`合计增益为0。公开名称仍只使用“Ghost引导的负熵正则乘法权重更新”，不把它
夸大为完整FTRL-Proximal；本实现不接生产，也不做参数修补。

测量合同、analysis-only实现和唯一Signal均已完成。D187复核证明云端数据盘XFS、RAID1和实际字节
复制/校验均正常，先前卡顿主要是大文件经SSH标准输出的传输表现，不是坏盘或文件系统损坏证据。
冻结access、manifest、LRU evaluation和cost profile/samples已经按完整SHA闭合，没有重生成数据或
改写authority。第一次candidate replay实际完成并生成decision trace，但后处理错误地把合法继承的
旧成本profile送入要求同commit的全局evaluation，随后退出且未形成可用candidate指标。修复后按
明确Go只重试一次，正常退出0并得到本报告No-Go；前一次仍保持`N/A`，没有被改写成策略失败。

随后完成的window-local SIEVE控制也与LRU等价。最后一个结构入口
`ghost-adaptive-prefix-admission.v1`不再重排resident，而是在容量冲突时选择“接纳incoming并淘汰
LRU victim”或“拒绝incoming并保留victim”。这条路线已用独立合同、单遍流式runner和唯一固定点
闭合：成本明显下降，但连续prefix整体`-1.336263 pp`、高压力`-0.775825 pp`，六场景只有`agent`
不退化。它证明**公开CPU准入接口可实现、当前双Ghost反事实信号不可用**，不授权生产接线。

随后唯一`causal-prefix-leaf-signal.v1`把动作进一步收窄为：LRU头若在当前64窗口内存在由已闭合
父边证明的后代叶，就逐出最老后代叶，否则回退LRU。它在49,367次容量决策中实际触发48,340次，
且六场景无退化，说明实现、事务边界和结构动作都有效；但完整滚动连续prefix只增加112 tokens，
全部来自`shift/multi_tenant`。因此失败不是没路由，而是局部父子关系缺乏足够预测区分力。

## 2. 指标树与决策口径

| 层级 | 指标 | 当前可用性 | 决策用途 |
|---|---|---|---|
| 1 | 原生有效上下文扩展倍数 | `N/A`，需方向性原生固定压力点 | 最高结果指标；决定是否值得继续 |
| 2 | 原生request goodput、token throughput | `N/A` | 与上下文倍数共同决定Release价值 |
| 3 | 真实GPU-ready连续prefix复用 | reducer已实现，尚无新run | 原生因果桥；完整KV group与GPU load是硬前提 |
| 4 | 逻辑连续prefix命中 | 已完成唯一calibration Signal | Signal/Fast均No-Go，不冒充原生收益 |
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

已冻结的analysis-only路径独立存在，不是生产注册项：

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

本轮新增的准入分析路径同样独立，不改变上述全局replacement replay：

```text
PolicyAccessEvent incoming
  -> replay检查容量冲突并截取最多64个LRU resident候选
  -> AdaptivePrefixAdmission比较incoming与确定LRU victim
     -> admit：淘汰victim、插入incoming、发布eviction Ghost
     -> reject：保持resident、发布rejection Ghost
  -> 后续terminal first-break recall精确消费origin Ghost
  -> 两个稳定动作做负熵正则乘法更新
  -> streaming evaluator只发布紧凑汇总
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
| TinyLFU | one-hit污染、低成本近期频度 | SAVER manager可在上游`prepare_store`前过滤incoming；先扩展analysis admission合同 | vLLM `CachePolicy`没有admission；没有window/main结构时不能称W-TinyLFU，sketch不承担Ghost责任 |
| SIEVE / S3-FIFO | scan resistance、lazy promotion、quick demotion | window-local SIEVE唯一控制已完成 | 99.66%仍选LRU头且收益为0；需要全局queue/hand，已停止，不再塞进本候选 |
| learning-augmented caching | 预测失准时的稳健fallback | 低压LRU保险、oracle隔离 | 论文advice不可假定在线存在 |
| SGLang RadixAttention / vLLM APC | prefix连续性与吞吐才是系统目标 | 物理reducer只认完整block/group和真实GPU completion | 不改vLLM radix/hash、ref、free queue或allocator |
| KVCache Cache in the Wild | 复用概率与head offset/空间局部性随workload变化 | 用已闭合prefix结构作Signal切片 | request类别不可见，静态offset已有混淆，不能直接作policy分数 |
| Preble | 全局radix中的共享prefix eviction cost | 只抽取当前64窗口的内部头/后代叶关系 | 不复制全局树、request-sharing rate、跨实例调度或未来队列 |

生存排序器、window-local SIEVE和**incoming admission versus LRU victim**均已完成唯一固定点并
冻结。准入路线确实改变了resident人口，也维持了64块窗口、硬状态上限和事务反馈；但3,721次拒绝
造成连续prefix显著退化。51,023次容量冲突只有34次可归因Ghost反馈，47,483个Ghost在反馈前被淘汰，
动作权重最终回到95.10%偏向admit。TinyLFU频度比较和双Ghost在线更新都不能据此继续微调。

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
| `src/saver/scoring/prefix_admission.py` | 双Ghost有界准入核心 | 不导入vLLM、replay、workload或未来标签 |
| `experiments/policy_replay/admission_contract.py` | 独立准入结果合同 | 不修改sql可并行维护的冻结access schema |
| `experiments/policy_replay/admission_replay.py` | 单遍resident重建与terminal反馈 | 拒绝incoming时不伪造eviction/insert/hit |
| `experiments/policy_replay/admission_gate.py` | 固定Fast裁决与外部成本代理 | phase/scenario只用于事后分组 |
| `experiments/policy_replay/admission_run.py` | authority-bound流式单点runner | 复用LRU/cost SHA，不产出GB级decision trace |
| `tests/test_saver/test_prefix_admission.py` | 核心、事务、状态、runner与gate反例 | 云端项目环境`12 passed in 0.36s` |
| `experiments/policy_replay/causal_prefix_leaf_signal.py` | 双resident滚动闭环、已闭合父边与固定Signal门 | selector只看当前最多64项，不读oracle或当前请求边 |
| `experiments/policy_replay/causal_prefix_leaf_run.py` | 复用冻结LRU authority的单遍紧凑runner | 不重跑LRU、不生成decision trace |
| `tests/test_saver/test_causal_prefix_leaf_signal.py` | 事务可见性、叶动作、闭环指标与门禁 | 项目环境`6 passed in 0.19s` |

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

### Fast B：Signal Audit（已完成，No-Go）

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
- `815b7db`修复后按明确Go只重试一次，exit 0、stderr空、全部紧凑工件与真实decision trace SHA
  闭合；
- 结果：连续prefix `1,168,720 / 59.444173%`，相对LRU仅`+16 / +0.000814 pp`；高压力
  `+0.000000 pp`；dense feedback `245 < 1000`；逻辑净节省`-45.434451 s`；
- Signal与Fast均No-Go。本路线停止，不调seed/rate/capacity/常数，不实现生产adapter。

### Fast C：唯一canonical逻辑点（永久未解锁）

- 只有Fast B通过才实现生产adapter并冻结候选source SHA；
- 继承同bundle的LRU、Belady和cost，不重复运行；
- 运行一次candidate bounded replay并source-first分析；
- 同时满足第2节全部Fast门才升级；否则路线终止，不做v2式渐进修补。

### Candidate（本路线永久未解锁）

- 只重复candidate固定点一次确认语义和收益；
- 补受影响生产状态机的聚焦错误路径，不跑SSD/restart/MLT无关矩阵；
- 重复通过后才申请heldout Go；heldout只跑一次且不调参。

### 方向性原生点与Release（本路线永久未解锁）

- heldout前方向性原生点虽获原则许可，仍需`current-status`独立Go和完整lane身份；
- 同trace、arrival、模型、geometry、资源和`--workload-gpu-blocks`比较LRU；
- 先验证same-boundary正确性与真实GPU load，再按有效上下文倍数、goodput/吞吐、物理连续prefix、
  延迟/资源顺序裁决；
- 最终候选才运行Release测试和正式容量/goodput矩阵。

### Fast D：双Ghost incoming admission（已完成，No-Go）

- 实现：clean `1d124e4`，仅新增独立纯核心、准入合同/回放/gate/runner和一个聚焦测试文件；全局
  replay/evaluation、生产adapter和数据面未修改；
- 验证：本地最终`12 passed in 0.23s`，云端项目环境`12 passed in 0.36s`，目标`py_compile`、
  `git diff --check`和clean检查通过；Luna-max审计未返回交付，因此没有冒充独立复核证据；
- 执行：CPU0、`PYTHONHASHSEED=0`、hard timeout 1800秒，单遍22.020877314秒，exit 0、stderr空；
  只运行candidate一次，LRU/Belady/cost均为0次；
- 质量：连续prefix `1,142,432 / 58.107096354%`，相对LRU
  `-26,272 / -1.336263 pp`；高压力`-0.775825 pp`；场景delta为`agent 0`、`code_scan -0.517578`、
  `cold_hot_migration -2.749023`、`conversation -3.388672`、`multi_tenant -0.512695`、
  `rag -0.849609 pp`；
- 成本：capacity-conflict decision P95 `264,007 ns / 0.203751x LRU`，全部核心动作总墙钟
  `12.175322 s`；外部逻辑净节省代理`58.114258 s / 3.464536x LRU`。这些只说明廉价实现可行，
  不能覆盖连续prefix主门失败，也不冒充原生吞吐；
- 信号：51,023次容量冲突中9,797次adaptive admit、3,721次adaptive reject；eviction/rejection
  Ghost只有`10/24`次可归因反馈，47,483次censor，最终权重`0.951033/0.048967`；
- 工件：结果目录32 KB；evaluation/adjudication/external proxy/state/run manifest/summary SHA分别为
  `0a2ca129...c9a4`、`23886894...958c`、`feddcd95...927d`、`942d6818...9d1`、
  `206c89e3...187b`、`c75e1c25...51d3`。Material Passport SHA为`43228d18...c320`。

### Fast E：64窗口局部后代叶Signal（已完成，No-Go）

- 实现：clean `28e8c4e`，只新增analysis-only双闭环、轻量runner和一个6项聚焦测试文件；本地项目
  环境`6 passed in 0.19s`，目标`py_compile`、runner help和`git diff --check`通过；
- 执行：冻结access SHA `422ace7f...a688b`、LRU evaluation SHA `1b6c1944...e3863`、455块，
  CPU0、`PYTHONHASHSEED=0`；LRU由同一流式闭环逐段精确复现，LRU运行数0；
- 动作：49,367次容量决策中48,340次选择LRU头的窗口内后代叶，仅1,027次无可达后代回退；窗口
  始终64，最终已提交直接边36,583项，无冲突或容量淘汰；
- 结果：ordinary `+224`，连续prefix `+112 / +0.005697 pp`；高压力连续`+112 / +0.009494 pp`；
  仅`shift/multi_tenant +112`，其余phase和五场景为0；
- 裁决：动作覆盖、baseline exact、六场景不退化均通过，但整体`+0.50 pp`和高压`+1.00 pp`失败。
  Signal No-Go，不解锁在线学习Candidate、成本代理、heldout、原生A/B或goodput；
- 工件：`result.json` 10,588 bytes，SHA `9f75db670e8bb530d074674e30afbad520f45599dc80ed889ca249baf80475f5`；
  stdout 177 bytes，stderr为空。隔离checkout和传输bundle已删除，紧凑结果保留，云盘约24 GiB可用。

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
- 修复后的唯一Signal在clean `815b7db`、CPU0、`PYTHONHASHSEED=0`运行444秒，exit 0、stderr空。
  decision trace SHA为`a2540eeb...b341`，evaluation/adjudication/summary SHA分别为
  `39f73d1f...45b8`、`741e1d76...6746`、`4c6ca9e1...fef9`；Luna-max独立复算全部闭合；
- 候选普通命中`1,169,088`，比LRU多384，但连续prefix只多16；新增普通命中绝大部分仍是首缺口后
  scatter。整体连续增益`+0.000814 pp`、高压力0、六场景只有`multi_tenant +0.004883 pp`；
- decision total-wall为`117.341433 s`、P95 `2.808819 ms / 2.167743x LRU`，3x速度guardrail通过，
  但逻辑净节省`-45.434451 s`，绝对正值与LRU 90%门均失败；
- 唯一诊断确认49,357个窗口全部为64项、每次只选1项；32,737次adaptive中只有10,934次选择LRU
  头，且score spread从未为0。失败来自活跃但无目标质量的信号，而非fallback、未路由或tie；
- Luna-max tester独立复算SHA、overall/high-pressure、scenario、外部成本、net ratio和P95 ratio，结论
  一致且未发现合同矛盾。并行Sol-xhigh architect在多次等待与中断请求后仍未返回交付，已明确关闭；
  没有静默降级模型，也没有把其未完成工作写成证据；
- ranker只产生245次dense update与957次Ghost update；73,045个prefix observation并未转化为足够
  稳定的candidate反事实训练。pressure在全部淘汰点的原始CPU快照均为1，低压差异只能依赖已闭合
  miss EWMA；最终miss EWMA仍接近1；
- Fast日常工件已收口：原始1.37 GB decision trace在SHA与诊断闭合后精确删除，保留56 KB紧凑
  目录。artifact manifest SHA为`9644123f...0544`，诊断SHA为`59eded94...9198`，云盘恢复约24 GiB
  可用；删除的trace可由冻结输入重建，但本路线禁止repeat。
- clean `cef8888`上的唯一window-local bounded SIEVE控制运行132秒、exit 0、stderr空。候选连续与
  普通命中均为`1,168,704 / 59.443359375%`，相对LRU及六场景全部为0，高压力连续增益也为0；
  total-wall `57.433767 s`、P95 `1.373899 ms / 1.060325x LRU`，外部逻辑净节省
  `14.472231 s / 0.862776x LRU`。49,381次选择中49,215次选择LRU头，仅166次分叉，证明窗口内
  SIEVE坍缩为近似LRU，而非未路由或速度失败。
- SIEVE control adjudication、evaluation、external proxy、diagnostic SHA分别为
  `e867e3e2...9310`、`1007939c...68f0`、`f0778313...813b`、`7615d03b...19b7`。原始
  `1,327,036,049 bytes` decision trace在SHA `ce74ab35...0d43`与紧凑诊断闭合后精确删除；15 KB
  保留目录manifest SHA为`d9b07c74...789d`，云盘恢复约24 GiB。
- 本次后处理第二次整体物化decision JSON时RSS约4.8 GiB，超过早期RSS三倍但远低于内存上限，记为
  experiment-agent资源异常而非结果无效。后续admission runner必须单遍/流式产出汇总，禁止为了
  analysis再次整体加载GB级decision文件。
- vLLM 0.23.0公开`CachePolicy`只有`get/insert/remove/touch/evict/clear`，没有admission；上游
  `CPUOffloadingManager.prepare_store`会对调用者给定的`keys`执行exact eviction/allocation。
  DDL-SAVER现有`SAVERPrimaryTierOffloadingManager.prepare_store`已在调用上游前按`SAVERDecision.admit`
  过滤key，因此CPU incoming拒绝可在自有公开adapter边界实现，不需修改vLLM源码、allocator或payload。
  但当前`EvictionContext`没有incoming，回放在miss后无条件evict+insert，故必须先显式扩展analysis
  admission动作；现有SSD store/load/backing admission不能冒充该CPU cache admission。

因此恢复条件已消失：`ghost-survival-ranker.v1`结论是正式逻辑Fast No-Go，不再等待重试，也不能借
heldout、原生A/B、goodput或换容量绕过。

## 10. 停止条件

- Signal Audit低于整体`+0.50 pp`或高压`+1.00 pp`；
- 高压力覆盖少于4/6场景，或任一场景连续prefix回退超过`0.25 pp`；双Ghost反馈量必须报告，但不以
  稀疏本身绕过或代替真实收益裁决；
- 唯一Fast净节省非正、低于LRU 90%，或连续prefix未达门；
- 任何policy输入含request/tenant、phase/scenario、静态位置、未来长度或next-use；
- 扫描64窗口外resident、状态无硬上限、复杂度超过`O(window)`；
- 修改SSD、payload、allocator、ref、promotion、async或vLLM源码；
- D187时重生成工件、猜geometry或把N/A写成No-Go/Go；
- 为失败候选追加seed、rate、8192、容量、heldout、原生A/B或`ghost-pace.v13`式修补。

## 11. 准入终止与新的局部叶优先信号审计

准入实现满足原计划的接口、复杂度和工作流目标，但收益门失败，因此**incoming admission路线**到此
停止：

- 保留六个独立analysis文件和聚焦测试，供复核“拒绝incoming”的语义与低成本流式实验工作流；
- 不把它接到`SAVERPrimaryTierOffloadingManager.prepare_store`，不修改生产策略身份；
- 不做准入v2、Ghost cap/学习率/warmup/频度窗口调参，不用seed、rate、容量或heldout绕过失败；
- 不复活SIEVE/S3-FIFO queue、候选生存ranker或Ghost-PACE v13式渐进补丁。

用户随后给出新的明确Go。两项并行只读审计先闭合了入口：生产侧可在现有clean-finish事务边界提交
父链摘要，但当前紧凑LRU工件没有`victim -> first-break request/cohort`联结，104个首断点正例也不足以
直接授权新的在线学习policy。因此不先实现cohort人口配额或Ghost learner，而先运行唯一
`causal-prefix-leaf-signal.v1`结构可分性审计。

### 11.1 新动作与旧PrefixDensity的边界

新审计不是把`lhd-inspired-prefix-density.v3`换名复活：

| 对比 | 旧PrefixDensity v3 | causal-prefix-leaf signal v1 |
|---|---|---|
| 状态 | 全resident shadow、反向child map、ancestor span | 仅有界已闭合`child -> direct parent`历史 |
| 选择依据 | orphan、frequency/age、cost、全resident descendant span | 只问当前LRU头在当前窗口内是否有可达后代叶 |
| 窗口外影响 | parent resident与span可影响当前score | 窗口外resident身份完全不可读 |
| 复杂度 | feedback最坏沿prefix更新，selection含浮点density | 每次窗口诱导图一次遍历，`O(window)` |
| 动作 | 全窗口重新排名 | 只有“LRU头”或“该头的最老窗口内后代叶”二选一 |
| 证据目标 | 普通/value density | 完整滚动连续prefix可分性 |

这个动作的因果动机很窄：若已闭合直接边证明块B是块A的prefix后代，则任何连续请求命中B之前都必须
先经过A；在A和B都处于本次安全窗口时，先逐出A会让B更容易沦为首缺口后的scatter。该关系只说明
值得做滚动证伪，并不证明在分支、漂移和容量竞争下必然胜过LRU，所以禁止用一跳oracle或AUC代替完整
resident闭环。

### 11.2 唯一固定点与停止条件

- 输入仍是冻结access SHA `422ace7f...a688b`、455块、bounded；冻结LRU evaluation SHA
  `1b6c1944...e3863`必须由同一次流式重建逐段精确复现，LRU运行数为0；
- 当前请求父边在本请求结束前不可见；request、phase、scenario、tenant、future、next-use和oracle
  不进入victim selector；
- 仅处理单victim、等geometry、最多64候选；不满足即逐次LRU fallback并计数；
- 输出紧凑overall/phase/scenario连续prefix、动作覆盖、边事务和窗口统计，不生成GB级decision trace；
- 继续门为整体`+0.50 pp`、高压`shift/adapt/recall +1.00 pp`、至少4/6场景不退化、最大场景损失
  `<=0.25 pp`、至少1000次合格叶动作；任一失败即冻结整个局部叶优先/cohort路线，不做v2或参数搜索。

即使信号通过，也只说明值得设计一个独立analysis-only在线候选。后续必须把已闭合请求链作为比单块
Ghost更密集的反馈单位，在叶动作间保留**Ghost引导的负熵正则乘法权重更新**、快慢压力记忆、低压
LRU保险和高压快速适应；在连续prefix与净节省同时严格提高前，不解锁heldout或原生指标。

### 11.3 实际结果否决局部叶/cohort微改革

完整滚动结果为`1,168,816 / 59.449056%`连续prefix，相对冻结LRU只多112 tokens。高压力三阶段也
只多112 tokens；六场景全部不退化，但只有`multi_tenant +0.034180 pp`为正。48,340次adaptive动作
覆盖97.92%的容量决策，却只改变0.005697 pp主指标，说明这不是fallback、边稀疏或实现未路由问题，
而是“当前LRU头拥有窗口内后代”在本trace上过于普遍，无法预测哪条已闭合链会再次贡献连续prefix。

因此局部叶优先和以同一局部父边作权重/深度修补的cohort微改革一起冻结。下一结构入口必须改变预测
单位，而不是继续改victim score：优先静态审计已闭合请求链之间的transition/reuse horizon，令每个
完成请求产生一个密集、可归因的下一链预测反馈，再决定是否值得在64候选内保护预测cohort。该入口
尚未获得性能Go，也不能使用当前请求、future、scenario或tenant标签。

## 12. 请求链Transition在实现前No-Go

### 12.1 生产边界可行，信号独立性不可行

只读源码审计确认`SAVERPolicyCoordinator.finish_request()`和PACE clean-finish事务足以在清除私有
request状态后，原子发布匿名`previous clean cohort -> just closed cohort`；选择仍可只扫描当前64
候选，保护预测cohort成员并对其余候选保持LRU。这不要求SSD、allocator、promotion或数据面变化。

但“能接线”不等于“有预测力”。在实现前对冻结access做了一次无policy、无decision、无输出工件的
单遍上界统计：直接把analysis-only `prefix_group`当作理想稳定cohort标签，按前序数据在线学习
`previous cohort -> next cohort`一阶转移。该标签真实policy不可见，因此结果只会高估可实现信号。

| 预测器 | 整体准确率 | 有历史覆盖 | 解释 |
|---|---:|---:|---|
| 全局最频繁cohort | 5.427975% | 100% | 多cohort workload下无用 |
| 上一cohort原样复用（recency） | 56.784969% | 100% | 当前最强廉价基线 |
| 在线一阶Markov top-1 | 43.423800% | 68.058455% | 低于recency 13.36 pp |
| 在线一阶Markov top-4 | 45.302714% | 68.058455% | 增加候选仍低于recency |

五阶段Markov top-1整体只在`37.89%–51.04%`，各阶段recency为`56.25%–58.95%`；六场景结论一致。
虽然全序列拟合后的条件熵从`6.158`降到`0.952 bits`，但这是看完整序列后的描述，不是在线准确率。
更关键的是scenario转移在有历史时达到`93.868922%`，暴露出trace编排顺序的强结构；不能把这种
analysis metadata可预测性写成生产policy收益。

因此即使乐观标签也不能打败recency，真实的匿名content anchor、last prefix-hit或reuse horizon只会
更稀疏、更漂移。transition路线在代码实现前正式No-Go，不实现高阶Markov、top-k平滑或新Fast点。

### 12.2 前沿方案说明了缺失的不是更复杂学习器，而是可用信息

- [KVFlow](https://arxiv.org/abs/2507.07400)利用已知Agent Step Graph计算距离下一次执行还有几步；
  DDL-SAVER当前没有workflow图，不能从访问历史凭空恢复该未来调度。
- [PBKV](https://arxiv.org/abs/2605.06472)结合历史workflow和目标workflow当前上下文预测未来数步，
  并保守使用预测；当前policy既看不到目标workflow上下文，也不能把benchmark scenario当输入。
- [SHiP](https://istc-cc.cmu.edu/publications/papers/2011/SHiP.pdf)说明稳定signature可以在线学习复用
  倾向；DDL-SAVER现有content/anchor/局部父链已经是最接近的通用signature，但v12、leaf和本次
  optimistic transition都未产生足够收益。

这把根因收敛到信息时序与合同，而不是再换一个online optimizer：在请求到达前没有workflow/语义
类别，在请求到达后第一个miss又已经打断连续prefix。继续在相同信号面上增加模型复杂度，只会重演
v1-v12和本轮四个结构No-Go。

### 12.3 下一改革需要显式合同选择

若继续策略层，推荐的结构方向不再是新victim公式，而是新增一个**可选、因果、非未来的cache-class/
workflow hint**：来源必须在生产请求进入前真实存在，schema与sql的scenario/phase/tenant标签解耦，
缺失时严格LRU，在线学习只调各hint class的保留强度。它可吸收SAECache的类别自适应和PBKV的保守
预测思想，同时保留Ghost负熵乘法更新、快慢漂移适应和高压力增强。

这是对policy信号合同的实质扩张，不能由本报告自行授权。若不允许新增这类生产可得信号，则当前
64窗口、无未来的通用策略层应停止继续堆候选，把比赛资源转向有效上下文测量、workload代表性或已
允许的数据路径瓶颈。

## 13. Cache-class乐观上界仍无行动差异

用户继续Go后先闭合了生产可得性：vLLM 0.23.0会把公开请求字段`kv_transfer_params`原样放进
`ReqContext`，`SAVERTieringOffloadingManager.on_new_request()`收到它的时间早于逐块external-prefix
lookup。因而可选应用hint不需要修改vLLM或新建传输通道；当前缺的是语义信号及其收益证据。

随后只运行一次`cache-class-signal-audit.v1`。冻结access中的analysis-only `scenario`被临时当作
理想应用已经提供的粗类别；策略只用已经到达的请求做一阶转移统计，每个content的类别在请求边界
提交，在当前64块LRU窗口内保留current/online-next class。首次临时执行因错误地只收集一个候选而
判无效；修复为严格64窗口后，冻结LRU overall、五phase和六scenario均逐字复现。

有效结果没有留下模糊空间：49,381次容量决策的`max_window=64`，但`non_lru_count=0`；候选普通与
连续prefix均为`1,168,704 / 59.443359375%`，相对LRU严格`+0 tokens / +0 pp`，高压力三阶段也为
`+0 pp`。粗类别即使理想提前到达，也没有在当前窗口中提供“LRU头应被保护、另一个块应被淘汰”的
可行动区分。故cache-class/workflow-hint路线停止，不实现合同，不试更细类别、字段组合、高阶转移、
平滑、分区、seed/rate/capacity或heldout。

这个结果进一步说明CPU replacement已不是高收益入口。下一步只读审计策略层对现有SSD backing的
选择权：如果公平LRU尚未等价使用全部SSD容量，可以在不改SSD格式、payload、allocator、ref、
promotion和异步数据面的前提下，让Ghost在线学习决定哪些CPU驱逐块值得保留到既有SSD层，直接面向
有效上下文与真实GPU-ready恢复；若LRU已同等全量backing，则该方向也在实现前停止。

## 14. Multi-tier backing也缺少可竞争headroom

只读调用链确认普通run使用deferred/adaptive backing；LRU与在线策略共享同一store/backing、SSD容量、
队列和promotion合同，区别主要是CPU victim learner及其反馈。已有同数据面原生policy pair已经给出
最便宜的反事实：两边demote/promote均为`342/561`、physical external-hit均为`9680 tokens`、
SSD→GPU completed均为`8976 tokens`，在线策略有281次学习更新而LRU为0，物理结果仍完全相同。

后续3 RPS工件证明SSD路径本身可帮助固定压力点的SLO goodput，但它不证明选择性backing有新增命中
空间。原始事件中306个backing块有277个明确reuse；剩余29个未reuse块即使全部安全省掉，也只对应
约9.5%的SSD写入上界，且受trace结束右删失影响。更关键的是现有证据没有SSD容量竞争下“有价值块因
错误选择未保留”的反事实。此时新learner首先优化的是写放大，不是有效上下文、goodput或连续prefix。

因此multi-tier路线也在实现前No-Go：不新增backing learner，不调admission、watermark、队列预算或
SSD容量，不运行新原生点。策略层下一次重入必须来自sql独立workload/trace改革后的真实headroom：
要么64候选内出现足量、因果且可行动的victim分叉，要么有限SSD容量中出现可归因的有价值块竞争。
否则冻结LRU并停止继续堆策略公式；需要全局queue、精确请求前demand、payload压缩或promotion变化的
方向属于明确的架构边界扩张，不能冒充当前策略合同内的小改。

## 15. 全局未来Oracle也证明当前trace缺少大收益空间

为区分“64窗口限制”与“workload本身接近LRU”，最后运行一次不产出decision工件的
`oracle-action-surface-audit.v1`。分析器先逐项复现冻结bounded Belady的overall、五phase、六scenario
和47,951次决策，再把同一未来next-use oracle的候选范围从LRU最旧64块扩大到全部455个resident。
LRU仍直接引用冻结evaluation，没有形成新baseline点。

| 范围 | 连续prefix tokens | 相对LRU | 决策数 | 非LRU victim |
|---|---:|---:|---:|---:|
| LRU authority | 1,168,704 | 基线 | 49,381 | 0 |
| bounded Belady 64 | 1,190,448 | `+21,744 / +1.105957 pp` | 47,951 | 47,817 |
| full-resident Belady 455 | 1,223,536 | `+54,832 / +2.788900 pp` | 45,954 | 45,904 |

full oracle相对bounded再增加33,088个连续tokens（`+1.682943 pp`），但相对LRU的797,376个miss
tokens只减少54,832，即6.88%。这已经使用不可部署的完整未来信息；其continuous值仍只是以普通命中
最优为目标的Belady轨迹观测，不应写成连续prefix数学上界。即便如此，它足以回答工程问题：在当前
trace和455块容量上，单靠扩大victim范围不可能产生用户要求的较大提升。

因此不申请扩大64窗口，不实现全局queue或Belady近似，也不通过换容量重做结论。与sql的解耦重入
接口收敛为一份紧凑headroom摘要：新workload在冻结配置下报告LRU连续prefix、bounded/full oracle
差、oracle相对LRU miss-token降幅、64窗口可行动分叉数和有限SSD容量中的有价值块竞争。oracle与
scenario/phase继续只在分析侧；只有新trace先证明明显更大的理论空间，策略侧才设计保留Ghost负熵
乘法更新和高压快速适应的因果候选。

该接口现已实现为`experiments.policy_replay headroom-audit`。它在云端冻结122,880-event access上
逐字段复现旧LRU和bounded Belady的overall/phase/scenario，并再次得到full结果；单次约25秒，只写
紧凑summary。实际压力摘要确认LRU 49,381次replacement、决策前occupancy pressure始终为1、access
miss率40.56%，但13,219次victim回访中只有104次（占全部victim 0.2106%、占回访0.7867%）造成首个
prefix缺口，另13,115次只是scatter。由此以后先同时检查“资源压力、oracle空间、有效反馈密度”，
不再把缓存塞满或phase标签本身当作策略可辨识性。

## 16. sql生成器首个headroom筛选：空间存在，但尚非自适应固定点

只读获取`origin/sql@b7001a4`后确认该分支当前交付的是五个LMCache lookup-hash生成器，没有生成后的
trace/manifest。RAG、Agent和对话能形成连续共享prefix；Beam Search包含剪枝/分支；但没有一个场景
同时包含多租户竞争、热点A→B→A迁移和突发概念漂移。`zipf_stress`还有直接语义缺陷：hot content
被串入带前驱的chain hash，不同随机前缀下相同content ID不会产生相同hash，不能支持文档声称的任意
hot-block复用。因此不直接合并该分支，也不把模拟器hash冒充正式tokenizer/native身份。

为解除双方格式耦合，新增`headroom-audit-lmcache`薄适配，只在analysis侧把完整prompt hash转为
逻辑block，并忽略尾部decode hash；正式policy access合同未放宽。随后只生成一次sql默认
`rag_long_doc`：16请求，每请求8,256 tokens/516 blocks，576个unique blocks，prompt chunk复用率
93.02%，沿用455-block容量。结果如下：

| 方法 | 连续prefix | 普通命中 | replacement | 首缺口反馈 |
|---|---:|---:|---:|---:|
| LRU | 0 / 0% | 0 / 0% | 7,801 | 15 |
| bounded Belady 64 | 4,128 / 3.125% | 63,136 / 47.7955% | 3,855 | 15 |
| full-resident Belady 455 | 108,960 / 82.4855% | 108,960 / 82.4855% | 991 | 15 |

这证明固定长prefix顺序扫描确实能制造LRU的巨大结构headroom，旧trace的低空间不是普遍结论；同时也
暴露两个新瓶颈：大部分连续收益位于64窗口之外，且7,801个LRU victim只有15个首缺口反馈，单一静态
RAG不能验证高压在线适应。该点只作为管线和机制证据，不通过增加query、换容量或复活旧position参数
直接登记策略Fast。下一份可准入负载必须在相同正式工件内加入多租户冷热竞争、A→B→A突变/recall，
并在64窗口内形成更大的连续prefix可行动空间；届时再设计chain级Ghost在线学习，而不是重做victim
级微调。

## 17. 高压力且高headroom的结构Signal：chain survival通过

在不接管sql正式生成器的前提下，策略侧只构造一个一次性diagnostic固定点验证“新负载是否值得写
策略”。输入为48个请求、两租户交替、`learn(A/B)→shift(C/D)→recall(A/B)`三段各16请求；每个
请求包含240个可复用prefix blocks和4个唯一query blocks，共244 blocks/3,904 tokens。每段活动
prefix工作集为480 blocks，略大于455-block容量；总访问11,712 blocks、unique 1,152 blocks，
prompt block复用率90.16%。phase/tenant只用于事后分组，策略不可见。该输入是策略可辨识性探针，
不是sql正式trace、tokenizer身份或原生性能工件。

一次headroom summary同时闭合LRU、64物理块窗口bounded Belady和full-resident Belady；后续策略
Signal直接继承该LRU，不重复测试：

| 方法 | 连续prefix | 普通命中 | replacement | 首缺口/回访反馈 |
|---|---:|---:|---:|---:|
| LRU | 0 / 0% | 0 / 0% | 11,257 | 44 / 10,560 |
| bounded Belady 64 | 19,248 / 10.271516% | 107,184 / 57.197746% | 4,558 | analysis-only future |
| full-resident Belady 455 | 152,544 / 81.403689% | 152,544 / 81.403689% | 1,723 | analysis-only future |

该点同时满足高occupancy、高复用、冷热竞争、突变/recall及64窗口可行动headroom。bounded Belady的
连续值仍不是专门以连续prefix为目标的数学上界；它只回答普通next-use oracle在真实窗口里能否偏离
LRU。与旧固定点相比，10,560次victim回访提供了更密集的因果chain-demand反馈，不再只有“缓存很忙”。

随后只运行一个不用未来的动作探针：严格64窗口内淘汰更深的已观测`token_start`，相同位置保持LRU。
它得到24,192连续tokens（12.909836%），learn/shift/recall分别为22.592213%、7.530738%、
8.606557%。这证明当前窗口内存在可执行动作，但静态位置本身对漂移适应不足，不应复活为又一版位置
参数策略。

唯一在线Signal`ghost-chain-survival.v1`以每个已到达chain首content作为匿名cohort；只在请求完成
后事务提交content→cohort/position，以真实hit和Ghost recall估计该cohort未来需求。cohort按请求代际
维护`alpha=1/2`和`1/8`的惰性衰减EWMA，选择heat固定为`fast + slow/4`；64窗口内先淘汰最低heat，
同heat淘汰更深position，最后保持LRU。结果为40,320连续tokens（21.516393%）和92,800普通命中
tokens（49.521858%），5,457次replacement中5,453次偏离LRU；learn/shift/recall连续prefix分别为
22.592213%、19.364754%、22.592213%。三段均超过LRU，且shift/recall显著高于静态动作探针，说明
Ghost反馈、快慢记忆和高压在线接管在有headroom的负载上确实能产生所需的适应性，而非只换了LRU
tie-break。

独立正式实现随后经`chain-survival-signal-lmcache`只运行候选一次，LRU从同一headroom工件
carry-forward且`lru_replay_run_count=0`。正式事务接口逐项复现上述结果：40,320连续tokens、92,800
普通命中tokens、learn/shift/recall三段完全一致；5,457次replacement中5,453次非LRU，fallback为0。
状态最终为4个cohort、1,152项content metadata、697项Ghost、4,760次成功Ghost recall，三个有界表
均未触发capacity eviction。`perf_counter_ns`选择墙钟elapsed总计173,325,756 ns，mean 31,762 ns、
P50 26,454 ns、P95 54,288 ns；这不是进程CPU时间。它确认算法、事务实现和临时Signal语义一致，
但还没有测量context构造、apply和feedback在内的完整decision wall，因此仍不能据此声称净节省。

这次Signal已解锁同算法的独立事务化policy和summary-only runner，且正式固定点通过；它仍不证明
净节省、原生有效上下文倍数、goodput或吞吐。原计划的下一道Fast将补完整decision-wall，并在候选
实际窗口内同步计时LRU selector；外部净增益只扣相对selector差，不把共享replay管线开销单方归给
候选。用户在正式Signal闭合后暂停目标，因此该成本Fast没有Go、没有实现、没有运行。现在先等待sql
把上述合成机制变成正式可复现的多租户漂移trace；新trace须先通过一次headroom/反馈密度筛选，再复核
同一候选，之后才决定是否恢复成本Fast。当前输入和Signal不重跑，也不提前运行heldout或原生A/B。
