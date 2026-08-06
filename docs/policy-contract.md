# 数据层与策略层接口合同

本文定义 `saver-offload` 主路径中数据层向策略层提供的稳定合同。目标是让策略开发只依赖真实、可追踪的 scheduler 信号，并通过决策对象请求动作；策略代码不得直接修改 CPU/SSD payload、vLLM block、SQLite 索引、引用计数或异步任务状态。

## 1. 所有权与调用链

```text
vLLM scheduler lifecycle
  lookup / prepare_store / touch / request_finished / schedule_end
                    |
                    v
SAVERPolicyCoordinator（单 scheduler 所有者）
  信号状态 + sticky store decision + Ghost/在线权重反馈 + 策略遥测
        |                 |                    |
        v                 v                    v
primary admission    CPU replacement     SSD backing/load gate
        |                 |                    |
        +-----------------+--------------------+
                          |
                          v
              vLLM原生完整块tiering生命周期
```

- `SAVERPolicyCoordinator` 只存在于 scheduler 侧，并由 primary manager、tiering manager 和 SSD tier 共享。
- `SAVERPolicyEngine` 是策略实现边界；`PolicySignals` 是只读输入，`SAVERDecision` 是输出。
- `SAVERAdvisoryCachePolicy` 只负责符合 vLLM `CachePolicy` 合同的 CPU 候选排序。ref count 非零或受保护 key 永远不进入候选集合。
- `SAVERSSDSecondaryTier` 执行完整块原子发布、校验和 staged load；策略无权绕过这些数据门禁。

当前生产接口接受五个规范化mode：

| mode | CPU replacement | 发布状态 |
|---|---|---|
| `saver` | 既有八维评分 + Ghost引导的负熵正则乘法权重更新 | 默认兼容路径 |
| `pace`（输入别名`ghost-pace`） | `ghost-pace.v12` chain-anchor-recency双proposal + 双侧请求链事务反馈 | 非默认候选 |
| `chain` | `tiered-second-touch-exchange.v1`的second-touch准入、CPU→SSD staging与exact CPU reclaim | 唯一新增非默认候选 |
| `lru` | 同数据面、准入和backing合同下的LRU候选顺序 | baseline |
| `arc` | vLLM原生ARC路径 | 历史诊断基线 |

底层与competition runner使用显式`--saver-policy-mode {saver,pace,chain,lru}`传递并记录上述selector；
`pace`不得由任何ablation推断。same-boundary/capacity-boundary等物理资格诊断独占确定性LRU，
若同时传入selector必须拒绝，不能让artifact身份与实际server mode分离。

`pace`不是把完整resident换一种方式扫描。adapter仍只接收LRU顺序的有界物理key窗口：上限
为`max(64, 4*n)`，其中`n`是本次需要释放的物理key数；选择和临时空间均为`O(window)`。
不同KV group数下，逻辑回放必须先按物理上限换算能容纳的完整逻辑块数，不能把“64”误写
成永远有64个逻辑候选。

`chain`固定只读取最旧64个已由adapter完成ref/protected/backing过滤的物理LRU候选；在窗口内按
native content identity合并完整KV group并对每个逻辑content评分一次，再按固定rank依次累计多个
完整逻辑group直至达到所需物理释放量。窗口内完整groups累计仍不足、低压或Ghost证据不足时直接
返回既有LRU fallback；不得扩窗或扫描resident全集。选择为`O(64 log 64)=O(64)`，请求完成提交为
`O(该请求已完整ready的content数)`。

## 2. 信号合同

`PolicySignals` 中观测不到的数值使用 `None`，不使用伪造的 `0`。`0` 只表示实际观测值为零。

| 字段 | 来源与语义 | 当前状态 |
|---|---|---|
| `key` | canonical content hash + KV group，不是物理槽位 | 可用 |
| `token_start` | 请求内 canonical内容顺序乘block tokens；同内容的多个KV group共享位置 | 可用 |
| `token_count` | OffloadingSpec 的完整 hash block token 数 | 可用 |
| `access_count` | 块真实 ready/touch 后的访问次数；lookup miss 不计 | 可用 |
| `reuse_count` | 同一内容在已有访问后再次真实 ready/touch | 可用 |
| `request_seen_count` | 当前活跃owner与已完成owner之和，不按KV group重复计数 | 可用 |
| `recency_steps` | 当前scheduler步减最后真实访问步；不使用engine-local access counter | 可用 |
| `is_complete` | 至少一个拥有者完成且当前无活跃请求 | 可用 |
| `active_request_count` | 当前引用该逻辑 key 的请求数 | 可用 |
| `shared_prefix_degree` | `max(active_request_count - 1, 0)` | 可用 |
| `dependent_count` | 同一请求中位于该块之后的完整块数上界 | 可用 |
| `ref_count` | vLLM CPU `BlockStatus.ref_cnt` 的候选排序时快照 | 可用 |
| `cpu_resident` | CPU cache policy insert/remove 的物理状态 | 可用 |
| `ssd_resident` | SSD 索引和文件存在，或成功发布后的状态 | 可用 |
| `ssd_backing_state` | `unavailable/not_requested/requested/inflight/resident/failed/evicted` | 可用 |
| `cpu_pressure` | primary 已分配块数/总块数 | 可用 |
| `ssd_pressure` | `(used + reserved) / capacity` | SSD启用时可用 |
| `pending_ssd_jobs` | 当前 SSD tier 未回收异步任务数 | SSD启用时可用 |
| `pending_ssd_read_jobs` | 当前未回收的SSD读取任务数 | SSD启用时可用 |
| `pending_ssd_write_jobs` | 当前未回收的SSD写入任务数 | SSD启用时可用 |
| `pending_ssd_write_bytes` | 已为异步写任务预留、尚未回收的payload估算字节 | SSD启用时可用 |
| `max_pending_ssd_write_jobs` | SSD tier当次实例的物理在飞写job上限 | SSD启用且tier已汇报stats时可用 |
| `max_pending_ssd_write_bytes` | SSD tier当次实例的物理待写字节上限 | SSD启用且tier已汇报stats时可用 |
| `ssd_store_cost_us` | SSD store job wall latency的EWMA | 首次store完成前不可用 |
| `load_cost_us` | 成功SSD load job按完成block归一后的EWMA，在请求级按候选物理block数聚合 | 首次成功load前不可用 |
| `recompute_cost_us` | 同model/context的cold TTFT实测画像，按本次物理可复用tokens缩放 | 请求未携带有效画像时不可用 |
| `apc_tokens` | vLLM APC 对同一请求的物理覆盖 tokens | 尚不可用 |
| `last_action` / `last_action_success` | 最近 store/load/evict/SSD store 动作及完成状态 | 可用 |

策略必须显式处理 `None`。当前 load gate 在 APC 和成本不可用时保持正确性优先，允许已校验的外部块恢复；不得把未知重算成本当成 0 后错误拒绝全部 SSD load。重算画像通过请求`kv_transfer_params`携带`saver_recompute_cost_us`、`saver_recompute_tokens`和`saver_recompute_source`；duration和tokens必须有限且为正。正式goodput只接受同commit、同model、同context、native/no-APC低负载顺序cold prefill的中位数画像，功能门禁中实际token数不足的短target不得外推。SSD catalog逐块探测不做成本准入，完整prefix收集后才以聚合成本决策一次，避免固定margin被逐块重复放大。

`reuse/frontier` tier和v11 `marginal_prefix_coverage`只属于冻结历史证据，当前v12 victim排序不得
读取或重新编译它们。通用`PolicySignals`仍保留`access_count/reuse_count/dependent_count`供非PACE
策略、准入和诊断使用，但生产PACE候选输入只能携带当前逻辑content的已提交
`pace_chain_anchor_recency_clock`、逻辑group geometry与LRU顺序；失败insert不得提交链状态。

`pace`选择压力由当前adapter已观测的CPU miss EWMA（`alpha=0.05`）和occupancy组成：miss
churn占`0.85`，occupancy只作`0.15`下限，避免“只要发生replacement就永远等于1”的退化。
生产侧任一预期KV group缺失即可确认一次逻辑miss；只有全部预期group均已观测resident才确认
逻辑hit。请求结束时仍未闭合的group观测保持未知并单独计数，不能由第一个物理group代替完整
逻辑块。
若两者都不可用，学习器使用显式中性插值，原始信号仍保持`None`。逻辑回放的原始
`PressureSnapshot`只能由决策前`resident_bytes/capacity_bytes`得到，策略再用已发生的逻辑
hit/miss维护同式EWMA；它仍是顺序replacement压力代理，不包含active ref、并发请求、SSD
队列或异步在飞任务，不能称为high-burst原生资源压力。
诊断必须把中性`effective_pressure=0.5`与原始`pressure_available=false`同时记录，不能因
学习器总能得到一个插值值就声称底层压力信号已经可用。
PACE native reference replay必须从捕获的raw occupancy、miss EWMA和样本数重新计算同一
effective pressure，并逐项核对availability；不得直接信任一个可手改的最终pressure数值。

PACE v12每个逻辑content维护一个按请求链事务提交的精确63-bit完成代次和最多4个去重的直接
上游content锚。完整ready结果先按opaque generation和当前请求内严格递增的`token_start`暂存；
clean finish才把该content自己的完成代次及最近4个已观测上游锚原子发布。查询值为该content
自身与其当前仍在有界表内锚的最大已完成代次；未知为0。访问角色只服务反馈质量和审计，
`token_start`只闭合请求内因果顺序，两者都不作为静态位置分数；pending请求与未来结果不可见。
状态最多65,536项，时钟上限为`2^63-1`；查询、更新、容量淘汰和增量fingerprint均为摊销
`O(1)`，clean finish为`O(该请求结果数)`且不扫描整张表。pending chain和pending observation
各自hard cap 4096；乱序、残缺、rollback或tracker淘汰整链丢弃。时钟只在请求终结边界取
已观测generation的单调最大值；失败finish推进已发生代际但不提交内容或锚。

`recency`按当前窗口LRU顺序提出完整方案；`chain_anchor_recency`按最低精确完成时钟、再按LRU
顺序提出另一完整方案。两个pressure bank均从`0.5/0.5`中性先验开始；
`effective_pressure<=0.20`硬选择`recency`，更高压力使用确定性weighted-fair调度，随后只由可归责
双侧相对loss事务修改fast/slow权重：selected-exclusive真实删除项只在后续首断点Ghost recall时
给selected expert产生loss；alternative-exclusive保留项只在后续真实`prefix_hit`时给alternative
expert产生loss；相同loss减去共同baseline后不得改变相对权重。常见单group、`n=1`路径一次扫描
同时取得LRU头与最低时钟，不构造candidate wrapper、bucket或proposal set；多group/`n>1`
通用路径使用8趟固定8-bit稳定radix排序精确63-bit时钟，仍为`O(window)`。当前scoring contract为
`pace.causal-chain-anchor-recency-bilateral-loss-two-proposal.v12`，compiled candidate contract为
`pace.compiled-chain-anchor-recency-clock.v8`。v6 reuse/frontier compiler、v10绝对
`prefix_frequency`、v11 marginal-prefix-coverage与scalar ranking均为历史只读证据，不能送入v12选择。普通生产的单group、
`n=1`由adapter在候选窗口、group geometry和content identity闭合后走可信内部pair stream；外部、
diagnostic与native输入仍走完整Mapping/schema校验。两条路径必须产生相同proposal、责任和victim。

## 3. 决策合同

`SAVERDecision` 字段：

| 字段 | 语义 |
|---|---|
| `action` | 对外为`store`或`load`；策略引擎内部可用`backing`表达SSD副本准入；CPU驱逐由候选排序接口处理 |
| `admit` | 是否允许该动作进入数据生命周期 |
| `target_tier` | 动作完成后的直接目标；primary store 为 CPU，load 为 GPU |
| `backing_tier` | primary store 后是否请求 SSD 物理副本；`None` 表示明确不发布 |
| `score` | 策略内部可比较分数，不替代物理性能指标 |
| `reason` | 稳定、可聚合的原因码 |
| `metadata` | 诊断扩展；不能携带 tensor payload 或改写数据状态 |

行为规则：

1. store decision按canonical内容在全部KV group间原子共享。sticky只允许“拒绝→CPU”和“CPU→SSD backing”两次单调升级，不允许降级或随回调抖动。
2. `run + adaptive + deferred`性能路径未显式配置时，首个请求接纳prefix前64个完整逻辑block，随后每增加一个真实owner按factor 4几何扩大frontier，并受leading完整KV-group容量clamp约束；restart、eager及其他非性能路径保持16-block、factor 1的旧线性默认，显式配置优先。原拒绝决策只能在进入当前有界frontier后单调升级，不能一次解锁整个prefix。SSD backing只有在真实CPU reuse，或聚合store+load成本低于同prefix重算成本时才升级。`all`用于三级链路/restart资格配置，所有正常接纳块维持原有backing语义。
3. 策略明确返回 `backing_tier=None` 时，SSD tier 不写文件，但仍以成功的父任务结束，确保 vLLM 正确释放 CPU ref count。
4. load rejection 只把该 SSD payload 当作本次 miss，不删除仍有效的文件；checksum/geometry/namespace 失败才隔离或删除。
5. 策略抛异常、返回错误 action 或非法驱逐集合时，store/load 安全接纳，CPU 驱逐确定性回退 LRU。fallback 必须记录原因。
6. 数据层对策略只有“请求动作”的承诺，不保证请求一定成功。capacity、queue、I/O、checksum 和 copy 失败均以完成反馈和遥测返回。
7. 写队列或待写字节达到资源上限时，数据层可把尚不存在的backing标为`ssd_store_skipped`并让CPU父任务成功；这表示本次没有请求SSD持久化，不是resident、失败store或命中。策略可用分离的read/write queue和store/load成本信号调整后续动作。
8. deferred模式中，replacement发现安全候选不足时必须原子返回`None`并登记urgent backing，不得部分逐出。达到有界重试上限后可以丢弃未备份块并转为重算，但必须记录`backing_failopen_drop`。
9. background backing服从全局前台读优先、有界读突发、最大在飞写job和最大活跃前台请求预算。存在promotion或SSD read时不得启动新写；非urgent写超预算只延后，不修改resident或命中状态。请求在第一个完整block出现前就登记为活跃，避免keyless阶段绕过前台预算。
10. deferred候选以一个逻辑block的全部预期KV group为原子执行单元；缺group或整组超过单步物理字节预算时整体延后，不能部分发布。非紧急写只在一次低压到高压的pressure episode内获得有界信用，目标钳制到SSD容量；没有净储备增长时信用耗尽并停止继续调度。
11. SSD准入学习只使用worker实际执行的store/load耗时；submit到scheduler迟轮询的生命周期延迟保留为用户可见遥测，但不得反馈为物理I/O成本。
12. backing/store写准入使用SSD tier实际汇报的读写job和待写字节预算。存在前台读时延后新backing，写job或字节达到物理上限时拒绝本次写建议；load不受写退避阻断，底层数据层仍负责最终并发和容量门禁。
13. 已知成本下，load效用为`recompute-load-margin`；backing预期效用为`reuse_probability*(recompute-load)-store-margin`。效用不大于0时拒绝，成本缺失时保持既有正确性优先规则。

## 4. 在线反馈闭环

物理反馈顺序为：

1. CPU 实际逐出后记录 eviction 和当次八维贡献，不在“成为候选”时记录。
2. 被逐出的 canonical key 后续真实 ready 时才算 ghost hit；普通 lookup miss 不训练。
3. GhostTracker 只接收正的有限贡献，按原驱逐贡献最高的top-K维度归一化分配blame；
   单个物理事件的总学习权重不超过1，新增事件只消费一次。
4. Ghost 命中同时更新分位置组的乘法权重和轻量 action weights。
5. SSD store/load 完成后回写 resident、failure 和 load latency；失败不得产生正命中。
6. 策略引擎分别累计物理 store/load 的成功、失败和资源跳过。低于4个结果样本时以显式
   保守先验和confidence调整已有观测成本，达到阈值后使用衰减失败率；成本缺失仍保持
   `None`，不得因历史失败伪造为0或直接拒绝正确性优先的外部恢复。store样本以单个物理
   key的发布结果为单位；load样本以数据层原子完成或整体失败的load job为单位，遥测必须
   保留该单位差异，不能直接比较两者的原始样本数。
7. 逐canonical物理key（content hash + KV group）的reuse/ghost历史使用有界LRU保存，
   默认最多64000个key；cache reset清除key级历史，位置组权重和全局动作结果可继续服务
   同一进程内的后续请求。模型或namespace隔离仍由上层生命周期保证，不能跨不兼容
   namespace共享反馈。
8. 动作可靠性使用有界衰减统计，低样本阶段以保守先验和显式confidence调整已观测成本；
   reuse/ghost影响按scheduler recency半衰期衰减。累计原始计数只用于审计，不能替代当前
   风险率。所有衰减参数和置信度必须进入决策metadata并保持确定性。
9. ghost命中仍按物理key只消费一次，但学习损失必须按原驱逐决策中正的维度贡献归一，
   使单次事件的总blame有界；从驱逐到recall的距离按显式半衰期衰减。分位置组权重每次
   更新允许小幅回归冷启动先验，避免一次旧热点迁移造成永久惩罚。物理ghost事件计数与
   供学习使用的分数权重必须分开记录。年龄衰减只约束对旧驱逐决策的blame；recall当下
   已真实发生的reuse仍是新鲜正反馈。权重衰减为0时允许更新load/keep的reuse奖励，但不得
   更新drop/demote或FTRL的旧驱逐惩罚。
10. 生产Ghost年龄统一使用scheduler step。专用`local_access`诊断只切换成功eviction的
    observation和`on_access` recall age；victim scoring、`recency_steps`和探索始终使用
    scheduler step。该模式只用于同提交A/B证伪历史机制，不得作为新生产策略发布。

`pace`另遵守以下反馈事务：

1. 先在原`max(64,4*n)`物理候选窗口内按native content identity合并同一逻辑KV块的可见group，
   对逻辑块只评分一次，再从选中逻辑组中精确返回`n`个原窗口物理key；不得扩窗、读取窗口外
   resident对象或因group交错把每个物理key独立当成不同逻辑收益；
2. victim选择只形成物理pending proposal，不创建Ghost/shadow、不更新专家；`recency`与
   `chain_anchor_recency`分别给出完整方案后，只有两方案的exclusive逻辑content才具有相对责任。
   adapter必须等terminal decision close逐项核对原proposal、selected/applied顺序、全部physical
   apply和完整logical group size；全部闭合后才原子发布selected-exclusive Ghost与
   alternative-exclusive resident shadow，各自最多512项。两方案共识项不登记相对责任；
3. 进入下一次decision仍未应用的proposal必须丢弃；fallback、无proposal物理淘汰或未应用
   proposal都不训练；
4. 同一请求的全部预期KV group真实ready后，逻辑content才可产生一次延迟loss，并把本次
   `prefix_hit/scatter_hit/unknown`访问角色、Ghost credit和resident-shadow credit写入同一opaque
   generation的有界事务；请求结束前不得改变learner或chain-anchor recency。按scheduler step
   半衰期衰减，过旧反馈记为censored，不把“长期没回来”反推为奖励；
5. Ghost/shadow的registry溢出、recall和censored recall分别计数；同一content已有未消费记录时
   保留首次责任，不以较晚proposal覆盖。shadow项若后来被真实淘汰、重插入、scatter命中或
   unknown观察则censor，不能把已不再resident的反事实保留项记成正证据；
6. 低/高压力各保存fast/slow两份常数规模权重，快速记忆追踪phase shift，慢速记忆和向先验
   小幅回归防止一次热点永久主导；在线pressure发生regime切换时只标记目标fast bank，直到
   干净chain finish才事务化重置一次并重置selector credit，slow memory保留。只在事务提交后
   编译17个pressure bin，选择仍只遍历当前候选窗口；
7. current compiled-only候选只允许当前contract、`pace_chain_anchor_recency_clock`和必要的
   LRU/group字段；
   不得混入reuse/frontier、旧recency、raw protection或错误geometry。不匹配的contract、缺失/
   越界时钟、陈旧compiled weights均fail closed并由adapter回退LRU。native reference只复用捕获的
   current chain-anchor clock，不从raw token/frontier/coverage状态重算替代值。
8. 数据层只在完整逻辑CPU访问结果闭合后生成`prefix_break_recall=true|false|unknown`：此前链
   连续时当前首个miss为`true`（`token_start=0`的miss也属于首缺口），此前已有miss才为
   `false`；乱序、残缺、未闭合multi-group或tracker淘汰均为`unknown`。完整hit同时产生
   `prefix_hit`（此前连续）或`scatter_hit`（此前已有miss），并保留到真实ready/成功逻辑反馈
   边界消费；miss的访问角色为`unknown`。runner/coordinator拥有tracker，active descriptor和待消费result
   各自hard cap 4096；显式注册返回单调generation，descriptor淘汰后携旧generation的晚到事件
   只能得到unknown，观察路径绝不自动重新注册。
   request ID只作tracker内部关联，策略只收到三态和opaque generation；tracker decision摘要仅含单调generation、
   outcome sequence、状态和计数，不含request ID的明文、repr或hash。
9. selected-exclusive Ghost只有首断点`true`形成selected expert的`decay` loss；`false`只作复用
   审计，`unknown`消费Ghost并令整链不可提交。alternative-exclusive shadow只有后续真实
   `prefix_hit`形成alternative expert的`decay` loss；scatter/unknown不更新。chain finish对两专家
   聚合loss先减去共同baseline，相同loss严格不改变相对权重。一旦出现unknown、乱序、残缺、
   rollback或tracker/cap淘汰，Ghost/shadow credit和全部已暂存访问角色都随整条generation丢弃。
   完整事务固定为pending decision → terminal selected/applied close → Ghost/shadow → 真实ready
   recall → clean chain finish；resource-skipped、partial/失败删除、失败ready或未应用proposal都
   不得学习。
10. 同一expert同一generation只保留最强有界loss；重复false只合并计数，多个后续块不得重复放大
    同一proposal责任，也不得把首断点之后的散点复用转成连续prefix收益。
11. true始终允许进入slow；只有其驱逐episode与请求结束时当前episode相同、且两端都处于已观测
    高压区时才同时进入fast。跨episode或低压true不得追写fast。episode只由
    `effective_pressure > 0.20`的在线变化生成，不读取phase/scenario/pressure_class标签。
12. Ghost chain ledger最多4096条，每条只保存常数大小的双专家loss、质量、pressure和来源计数；
    chain-anchor-recency事务全局最多4096个pending结果。每个结果暂存/丢弃摊销`O(1)`，clean finish提交为
    `O(该chain结果数)`，整条请求摊销仍为每结果`O(1)`。生产和replay必须在同一结束边界提交，
    原生决策快照同时绑定episode、Ghost/shadow/chain-anchor事务摘要和最后一次已应用反馈。

PACE策略身份为`ghost-pace.v12`，scoring/learner contract为
`pace.causal-chain-anchor-recency-bilateral-loss-two-proposal.v12`；compiled-state contract为
`pace.compiled-chain-anchor-recency-clock.v8`。v1–v11只读历史身份不得由当前factory构造。

`chain`在`SSD + adaptive + deferred`三级配置下的生产身份为
`tiered-second-touch-exchange.v1`。它在真实`prepare_store`回调中只读取最旧64个物理resident entry，
按完整KV group把CPU内容分为probation与protected：满载时first-touch incoming直接drop；second-touch
incoming依次替换最旧probation、已完成SSD backing的最旧protected。若只剩未backed protected，策略
把其既有CPU store decision升级为SSD backing并进入原urgent backing队列，本次截断；SSD真实完成后，
下一次`prepare_store`精确回收该CPU victim，SSD副本继续作为promotion来源。allocator、ref count、
protected过滤、SSD完整块发布和物理删除仍由现有数据面拥有。

旧Ghost chain-survival与TierJoint实现保持冻结，仅供非三级兼容路径和历史工件解释；新exchange的
exact eviction不向旧Ghost事务发布反馈，也不复合旧候选公式。

既有`saver`的准确公开名称是“Ghost引导的负熵正则乘法权重更新”；`pace`是其压力条件化双proposal
精确责任改革候选；`chain`准确称为“second-touch CPU/SSD staging exchange”。除非后续给出与实现
一致的目标函数和推导，比赛材料都不得扩大表述为已经
证明的完整FTRL-Proximal、LeCaR、CACHEUS或bandit regret保证。

生产适配器默认关闭随机探索。专门策略实验若显式启用探索，必须先经过cold-start观察，
且只能在有界高分候选窗口内选择；实验应固定随机seed并单独记录身份。不得把无界随机
淘汰接入默认服务，也不得用探索绕过ref count、protected key或SSD backing安全条件。

固定trace的online/LRU策略配对即使运行在`connectivity-only`开发模式，也必须共享一次
隔离的native/no-APC cold-prefill实测profile，或共享同一份显式、可追溯的实测profile。
profile必须包含正的耗时、token数和来源；不得让一侧使用成本、另一侧落入
`cost_unavailable`。普通非策略connectivity仍可不执行该额外校准。

## 5. 遥测与验收

run-scoped JSONL 至少包含。汇总consumer兼容可选的`event_count`并按其展开逻辑反馈数，
以便审计历史batched工件；当前producer仍逐事件记录策略decision/feedback：

- `policy_decision`：action、accepted、target/backing tier、reason、`recompute_cost_us`、`load_cost_us`和不可用字段。内置adaptive引擎可将同一请求中由prefix预算确定的连续拒绝压缩为一条事件；此时必须写`batched=true`、`decision_count`、逻辑/物理block数及token范围，汇总和phase归属按`decision_count`展开。原始JSON行数不等于逻辑决策数。自定义策略不得被该快路径绕过。
- `policy_feedback`：access、reuse、ghost hit、eviction 和 load result。
- `policy_weight_update`：更新前后分组权重。
- `policy_fallback`：异常或非法结果的回退原因。
- `policy_feature_summary`：各信号的 available/nonzero/min/max/mean。
- `chain_eviction_funnel`：只读汇总diagnostic decision/closure；按`decision_id`闭合fallback、proposal、
  与native LRU前`n`项不同的non-LRU proposal，以及selected=applied的实际takeover。没有diagnostic
  decision时`available=false`且计数为`None`，不得把缺样本写成0。
- `backing_admission` / `sticky_store_upgrade`：请求级物理成本、升级原因和有界次数。
- `ssd_backing_deferred`：`foreground_read_priority`、`write_job_budget`、`foreground_request_budget`、`incomplete_kv_group`、`logical_group_byte_budget`或`pressure_episode_budget`。
- `ssd_store_complete`：包括 `policy_skipped_key_ids`和`resource_skipped_key_ids`，与completed/skipped-existing分开；同时记录durability和SSD阶段耗时。
- diagnostic-only `external_gpu_load_prepared/completed`：逐request、logical position、
  完整KV group和`cpu_primary|ssd_promotion`来源；SSD来源必须携带
  `job_id/flight_generation`。physical-key账用于worker搬运/SSD子集和物理命中，
  logical-position账只用于请求内因果顺序，二者不可互推。缺失、重复、来源不一致、
  计数不闭合或malformed aggregate event令整点funnel无效；`prepared`不计GPU完成。

PACE的`policy_feedback`和`policy_weight_update`必须携带`policy_mode=pace`；逻辑ready反馈还须
携带logical content identity、三态Ghost反馈、access role及实际scale；Ghost事件携带
`ghost_feedback_scope=logical_content`。
请求结束才产生的权重事件使用`ghost_feedback_scope=logical_content_chain`，并记录opaque
generation、事务提交摘要及更新前后权重；不得把recall时的stage遥测冒充已更新learner。
diagnostic decision可记录完整有界candidate table；v12每行只含两个expert rank、一个
`chain_anchor_recency`精确时钟、两个proposal membership、selected、全表一致的selected expert
和仅分歧selected项存在的责任。
此前最近一次真正更新learner的反馈只能作为decision-level
`last_applied_prefix_break_feedback`记录；它不是当前candidate或当前selected victim的未来反馈。
诊断可再用显式`diagnostic_event_seq`只对一个预登记decision生成完整表；其他decision不得二次
扫描。summary/calibration不生成该表。汇总中的
`eviction_count`是兼容性的物理删除条数，不等于学习次数；真实提交分别由
`policy_eviction_learner_commits`和`pace_logical_eviction_commits`计数。`ftrl_updates`只保留
历史SAVER/未知旧工件的兼容含义，PACE乘法权重更新必须进入`pace_weight_updates`，不得公开称为
FTRL更新。

同步由 `ReqContext` 触发的 decision、access/reuse/ghost-hit、weight update、store fallback、load fallback、`backing_admission` 和 `sticky_store_upgrade` 必须原样记录非空 `request_id`。该字段只用于把稳定 trace request 关联到 phase；不得用 key、时间或“最近请求”推断。异步 SSD 完成/跳过/load result、eviction、urgent backing、feature summary 和 reset 没有唯一请求 owner，必须省略 `request_id` 并保持 aggregate-only；`unassigned_event_count` 因此不等同于失败。

`single_result.json` 的 `saver` 段会汇总 decision、reason、backing tier、feedback、fallback、weight update 和 feature summary。策略功能门禁至少要求：

```bash
python -m pytest tests/test_saver -q

# 原生Linux；先按实际设备预检参数，不使用正式性能口径
python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload multi_round \
  --model <actual-model> --model-path <actual-path> \
  --require-offload-roundtrip --output-dir <new-run-dir>
```

报告必须同时检查 exact、物理 demote/promote/external tokens，以及策略特征可用性和 decision/feedback 分布。权重发生变化只证明闭环执行，不证明策略优于 LRU/ARC；收益结论仍需系统稳定后的重复对照和消融。

## 6. 策略开发边界

ljx 或其他策略实现者应优先修改：

- `src/saver/runtime/policy_engine.py`：store/load决策和可解释原因码。
- `src/saver/engine/eviction.py`、`src/saver/scoring/`：候选评分与在线学习。
- 对应 `tests/test_saver/` 策略单元测试。

除非经过 gzy/Codex 的数据边界审查，不修改：

- `SAVEROffloadingSpec`、manager 生命周期和 vLLM ref count处理。
- `SharedOffloadRegion`、SSD 文件格式、原子发布、checksum、namespace和reconcile。
- MLT/native copy 的 geometry、stream、guard和fallback。
- external hit、demote/promote等物理指标定义。

新增信号时先定义来源、采样时机、请求/进程作用域、缺失语义和重启行为，再加入 `PolicySignals`。无法由当前主路径可靠观测的字段保持 `None`，不得从 TTFT 或物理 allocator slot 反推。

## 7. 离线策略回放

SIEVE、LHD-inspired value density等新replacement候选进入生产代码前，必须先遵守
[策略回放v1合同](policy-replay-contract.md)。离线trace-domain logical content ID不得
冒充vLLM原生OffloadKey；next-use、Belady、未来fanout和场景意图只能存在于oracle/分析
侧车。reference snapshot只证明对同一候选快照的决策复现，不得作为跨策略滚动性能反事实。
