# DDL-SAVER 当前状态

> 2026-08-10。这里只保存恢复当前工作所需的事实；完整根因、历史候选与原生证据见
> [GPU APC性能回退审计与修复计划](gpu-apc-performance-recovery.md)。

## 已完成且不重做

- canonical suite已恢复十个互补点，正式场景直接验证parent/branch/growing、phase barrier、真实token
  LCP、arrival、model route和GPU/CPU/SSD geometry。旧平坦重复trace、单层replay与旧逻辑正收益只作
  历史诊断。
- CPU primary、SSD完整块发布、promotion shared flight、并发/bytes上限、CRC32、fallback和物理prefix
  reducer保持有效。正命中只来自GPU-local或完整payload真实完成GPU load的CPU/SSD事件。
- production GPU APC hook保持`None`，replacement使用vLLM原生LRU。custom victim/admission、
  pre-forward demote及阶段M/O/P/Q/R/S/T候选均已由原生Fast证伪并从活跃实现退役。
- 固定率INT4与SSD-exclusive CPU staging严格No-Go；不得恢复或扫描bit width、dtype、backend、释放比例、
  水位、rate、seed或capacity。
- 通用测量修复保留：动态真实source输出target、实际physical/logical页字节geometry、现有工件capacity
  assessor；isolation核对真实来源、成功状态和相同token边界。

## 已闭合FP8容量基线

已闭合的平坦容量baseline为修复后FP8 LRU，工件
`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`。BF16 identity继续只读继承。两者使用同Qwen3-4B、
同trace、60请求、3 RPS、GPU blocks 160和相同CPU/SSD字节预算，均60/60。

| 指标 | BF16 identity | 修复后FP8 LRU | 差值 |
|---|---:|---:|---:|
| 逻辑页字节 | 2,359,296 | 1,216,512 | -48.4375% |
| GPU/CPU/SSD逻辑块 | 160/192/224 | 160/372/434 | 总量576→966 |
| score连续prefix | 4,896/38,384 | 18,672/38,384 | +13,776 / +35.8900 pp |
| 全phase连续prefix | 15,792 | 40,368 | +24,576 |
| request throughput | 2.560047 RPS | 2.596435 RPS | +1.4214% |
| token throughput | 4,341.840 tok/s | 4,403.554 tok/s | +1.4214% |
| promotion fallback | 14 | 0 | -14 |
| TTFT/E2E P95 | 720.449/1,018.145 ms | 640.590/936.255 ms | -11.08%/-8.04% |

request 0025真实完成100块/121,651,200 bytes的SSD load和GPU load，来源为`ssd_promotion`，1,600-token
boundary输出与同server GPU reference一致。压缩资格通过并作为后续策略共同数据面；静态逻辑容量上界
576→966约1.677倍属于压缩收益，不冒充迁移策略收益。该60请求点只有1,600-token平坦root，既没有
parent growth，也没有强制tier pressure；它不再作为下一轮三级策略的正式workload authority。

## 最近结构候选结论

阶段O到T都使用相同FP8、模型、trace、arrival、字节预算与160/372/434 geometry；LRU未重复运行。

| 阶段 | 结构动作 | 原生结论 |
|---|---|---|
| O | SSD-backed CPU scan-ahead | prefix -12.34%，吞吐 -4.91%，热CPU副本被过早逐出 |
| P | nonresident direct SSD→GPU staging | prefix +3.085%，吞吐 -0.7812%，重复SSD读和RSS增加 |
| Q | promotion-coupled三层轮换 | 完整可配对动作0；Python热路径查询还扰动promotion readiness |
| R | promotion后消费SSD副本 | 100块释放后全部回写，prefix -14.31%，吞吐 -0.684% |
| S | promotion lease驱动SSD victim | 100块覆盖后全部反向demote，prefix -5.74%，fallback 3 |
| T | reciprocal CPU victim | 可用pair仅34/100，实际选择/应用0，prefix -14.31%，fallback 4 |

Stage T工件为`/root/autodl-tmp/promotion-reciprocal-cpu-victim-fast-4e38355/lru`。60/60，0025真实SSD
source、完整GPU load和同1,600-token boundary输出有效，但严格No-Go：

| 指标 | FP8 LRU | Stage T | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 16,000 | -2,672 / -14.31% |
| 全phase连续prefix | 40,368 | 37,696 | -2,672 |
| token throughput | 4,403.554 tok/s | 4,394.774 tok/s | -0.1994% |
| request throughput | 2.596435 RPS | 2.591258 RPS | -0.1994% |
| SSD load | 3 jobs / 167 blocks | 1 / 100 | -2 / -67 |
| SSD store | 82 jobs / 2,203 blocks | 76 / 2,236 | -6 / +33 |
| promotion fallback | 0 | 4 | +4 |

漏斗为lease marked/selected 100、pair ready 34、pair fallback 100、reciprocal selected/applied 0、
pressure release applied 0、persistent union gain 0。原先“SSD发布完成的B可直接释放CPU”的预证明不成立：
B在真实异步touch/ref/protection/事务时序中仍然热，无法组成原子动作。不得通过等待、partial、放宽
touch/ref或参数扫描挽救。Stage T活跃实现、CLI、summary、owner补丁和专用测试已精确退役。

## 当前唯一任务

Stage T退役已提交、推送并同步云端，site-packages中的专用owner hook也已撤销。比赛/workload独立审查
确认旧60请求点不能代表长对话或三级增长。`tier-growing-recall`现保持48请求和42条parent edge，把A/B
turn-06单列为GPU+CPU边界上的`cpu-recall`，再经E/F压力后以turn-07..09形成SSD-zone `recall`；评分
phase为两次recall，output probe允许GPU/CPU/SSD任一真实复用来源。固定点评分不再让过时冻结SLO否决
容量收益，改为物理连续prefix优先、request/token throughput均至少保留LRU的95%；延迟和资源继续报告。

首次云端Qwen3-4B正式物化在严格manifest检查处停止：CharacterTokenizer单测曾给出
136/336/352/504/552，但真实Qwen完整token-block path并集为137/341/358/514/563，`cpu-recall=358`
已越过GPU+CPU的352-block边界。唯一一次同义修复只把C/D root从32缩到29 blocks，48请求、42条
parent edge、phase顺序、A/B长度和8-block增长均不变；正式期望改为137/335/352/508/557，仍对应
GPU/CPU/CPU/SSD/SSD。manifest严格检查未放宽，CharacterTokenizer不再作为正式geometry证据。

下一候选为`physical-completion-committed-ssd-recency.v1`。当前SSD在catalog probe、promotion重分类和
load submit尚未形成物理命中时反复更新LRU，最后一次还遍历无逻辑顺序的set；SSD victim却直接消费
这个逐key顺序。候选让probe/submit成为纯查询，只有完整payload真实完成GPU load后才按logical position
从深到浅一次提交SSD recency，使浅prefix最后成为MRU。它不改容量、I/O、GPU/CPU allocator、ref count、
副本所有权或SSD payload，也不恢复阶段H的全局position victim rank。

先在新语义`tier-growing-recall`上只运行一次FP8 LRU，建立160/192/224 logical-block正式baseline并检查
实际SSD promotion及其后reservation密度；若动作密度为零，不实现候选。CPU/SSD字节预算固定为
233,570,304/272,512,128 bytes，GPU 160 blocks，Qwen3-4B、3 RPS、FP8/Triton和其余配置同候选。

该唯一baseline已在`e0d161a`完成，工件为
`/root/autodl-tmp/tier-growing-fp8-baseline-e0d161a/lru`。48/48、无失败，真实geometry为160/192/224，
tier qualification与physical prefix均有效；output probe由`cpu_primary`真实恢复并与同边界GPU reference
一致。`cpu-recall/recall`连续prefix为176/5,104 tokens，总score 5,280；request/token throughput为
2.956023 RPS/3,115.649 tok/s，fallback为3，TTFT/E2E P95为153.757/448.501 ms。

baseline有1次完整SSD promotion、3块，8个请求共109块真实external GPU load；SSD store为79次/714块。
B06 promotion在SSD load及GPU load完成后，后续仍连续发生SSD store，因此promotion后的真实replacement
动作空间非零。候选实现Go已满足：现在只修正SSD read-recency提交时机，不改变其它变量。

候选本地实现已完成：tiering preliminary touch只更新CPU；SSD lookup/plan/submit不再提前改LRU；
`complete_load`只把exact、完整、真实`ssd_promotion`组按深到浅提交，并记录最小动作计数。未改GPU/CPU
allocator、ref count、容量、payload或I/O。manager/SSD两个聚焦测试文件共37项通过。

`e94e389`原生Fast工件为
`/root/autodl-tmp/tier-growing-fp8-completion-recency-e94e389/lru`。48/48，output、physical和tier资格
均有效；recency commit为2次/33块。`cpu-recall/recall`连续prefix为528/5,104，总score 5,632，较LRU
+352/+6.67%，两个phase均不退化。request/token throughput为2.954924 RPS/3,114.490 tok/s，较LRU
均为-0.0372%；fallback 3→1。SSD load从1次/3块增至2次/33块，SSD store从79次/714块增至
91次/832块；TTFT/E2E P95为157.254/453.113 ms，分别增加2.27%/1.03%。Fast通过，但这些数字仍只
是单次固定点，不冒充有效上下文扩展倍数。

Candidate重复工件为
`/root/autodl-tmp/tier-growing-fp8-completion-recency-repeat-e94e389/lru`。prefix、promotion、commit、
fallback和store计数与Fast逐项相同；request/token throughput为2.956524 RPS/3,116.176 tok/s，较LRU
高0.0169%，与Fast的-0.0372%共同视为测量噪声，只证明吞吐不退化；TTFT/E2E P95为
148.562/443.180 ms。重复点通过，completion-recency结构保留。

两次候选的5/28-block promotion从reserve到SSD load分别占16.46/24.26 ms和16.49/24.93 ms；窗口内
只有lookup与foreground-read defer，没有CPU store、admission或其它请求竞争。因而“SSD读完后才绑定
CPU slot”在当前点没有可兑现动作，静态停止。剩余直接损失稳定集中在A07/B07首块缺口，其中B07唯一
fallback为`cpu_allocation_unavailable`；下一审查只针对“SSD load强制占持久CPU resident slot”。

接口审查确认现有SSD `bytearray`不是worker可见DMA source；绕过CPU必须恢复Stage P的第二共享pinned
pool，已被重复SSD读和约1 GiB额外RSS证伪。最初考虑的source-slot exchange也不是当前最短路径：
shadow发现reserve失败不是全局victim不足，而是deferred LRU先截取最老`n`个候选，再因其中存在未
backing块整批返回`None`，不会继续寻找后面的SSD-backed victim。

第一版零动作工件`/root/autodl-tmp/tier-growing-fp8-exchange-shadow-0ead020/lru`保持score 5,632和一次
B07 fallback；事件为required 58、eligible 182、完整CPU-only 56。原条件错误地要求56覆盖全部58，
忽略了正常SSD-backed victim可先释放槽。修正口径工件
`/root/autodl-tmp/tier-growing-fp8-backing-shadow-770175e/lru`进一步给出三次reserve的
`required/global SSD-backed`分别为5/169、67/131、59/126，均有充足的union-preserving victim。
该诊断版把字符串分类误放进`can_evict_without_backing`热路径，扰动异步时序并使score降至5,552；
它只作动作密度证据，不作性能候选，热路径已恢复原直接布尔实现。

当前候选为`promotion-scoped-backing-aware-lru.v1`：只在promotion的初始deferred候选不足时，按全局
CPU LRU继续扫描最老且真实SSD-resident、ref0、非protected的exact `n`个victim；普通store、chain
最旧64窗口和现有urgent backing保持不变。vLLM仍原子执行evict/free/allocate，候选不改SSD catalog、
I/O、ref count或payload。状态转换仅为`B: CPU+SSD -> SSD`、`I: SSD -> CPU+SSD`，unique tier union
不减少。候选本地实现及27项policy/manager聚焦测试已通过。

审查发现并修复了chain promotion也会越过最旧64窗口的问题；全局scan现只允许LRU promotion，新增
回归后聚焦测试28项通过。`016cc0e`原生Fast工件为
`/root/autodl-tmp/tier-growing-fp8-backed-victim-fast-016cc0e/lru`：48/48，output、physical和tier资格
均有效；backing-aware action为2次，promotion fallback为0，真实SSD promotion为3次/90块。
`cpu-recall/recall`为528/6,192，总score 6,720，较completion-recency 5,632增加1,088/+19.32%，
较正式LRU 5,280增加1,440/+27.27%；总物理连续prefix为36,208。

B07从0提升到1,088连续tokens，promotion 58块；B08/B09随后由GPU-local与CPU primary复用，没有再次
SSD promotion。request/token throughput为2.939719 RPS/3,098.464 tok/s，较正式LRU均为-0.5515%，
通过95% guardrail。TTFT/E2E P95为183.255/474.982 ms，较LRU增加19.19%/5.90%；按当前指标优先级
保留并报告该代价。Fast通过，但仍需一次同commit Candidate重复，不能把单次结果冒充最终容量倍数。

同commit Candidate重复工件为
`/root/autodl-tmp/tier-growing-fp8-backed-victim-repeat-016cc0e/lru`。连续prefix、score、两次action、
3次/90块promotion和fallback 0与Fast逐项相同；request/token throughput为2.952265 RPS/
3,111.687 tok/s，较正式LRU仅-0.1272%。TTFT/E2E P95为145.490/440.336 ms，较LRU降低5.38%/1.82%，
说明Fast的延迟升高是单次波动，不是稳定退化。Candidate通过并保留；固定点仍不等于容量边界。

容量Fast首次物化在模型启动前发现manifest把960个可复用root blocks写成泛化的
`working_set_blocks`，而60个固定4-block一次性suffix还会形成恒定240-block压力。trace、请求数、访问
顺序和容量变量本身正确；只把合同字段更正为`reusable_working_set_blocks`，明确960不包含恒定suffix。
validator原生支持该字段，workload语义测试9项通过。正式bundle为
`/root/autodl-tmp/backed-victim-capacity-960-4df65f7/workloads/canonical-capacity-960-blocks`：60请求、
五phase、3 RPS、每个root 1,280 tokens/80 blocks、每请求固定64-token suffix；learn/shift/recall/
reshift/rerecall末尾累计物理footprint为528/1,056/1,104/1,152/1,200 blocks。

同bundle的唯一LRU容量baseline工件为
`/root/autodl-tmp/backed-victim-capacity-960-4df65f7/e0d161a-lru`。60/60、physical和tier有效；
`recall+rerecall`为6,144/30,720 tokens=20%，request/token throughput为2.674332 RPS/
3,679.881 tok/s，fallback为8。固定output target 0059成功但无真实复用，因此output qualification无效；
这是容量失败而非测量器错误。LRU只读继承，不再运行。

`4df65f7` backed-victim容量工件为
`/root/autodl-tmp/backed-victim-capacity-960-4df65f7/4df65f7-candidate`。60/60、physical和tier有效；
`recall+rerecall`为12,800/30,720=41.6667%，较LRU增加6,656 tokens/+108.33%，但未达到60%；
request/token throughput为2.662744 RPS/3,663.935 tok/s，较LRU仅-0.433%。固定target 0059仍无复用，
output qualification无效。该结果保留为当前最佳中间候选，不重跑。

失败漏斗暴露的是可修复结构缺口，而不是无动作空间：0008/0020/0035/0044/0046/0059六次promotion
reserve均满足`required=safe+unsafe`且`exchangeable_complete=unsafe`，总required/safe/unsafe为
423/126/297 blocks；每次incoming SSD source slots都足以容纳exact victim。现有全局SSD-backed scan
在六次都不足，必须把尚无SSD副本的CPU victim写入incoming已经完整读入staging的旧SSD source slot，
再由vLLM精确evict/free/allocate并把incoming staging发布到CPU。`safe`中还混有CPU-only
`droppable/retry_exhausted`，所以不能只交换297个unsafe块；exact victim集中所有实际非SSD-resident的
完整块都必须交换，只有真实SSD-resident victim可直接驱逐。真实交换量由运行时residency决定，静态
范围为297–423 blocks。

`c4b6ef0`的唯一source-slot exchange Fast工件为
`/root/autodl-tmp/source-slot-capacity-960-c4b6ef0/lru`。60/60、physical、tier和output qualification均
有效；target 0059从SSD真实promotion 1,280 tokens并与同边界reference一致。5次promotion共395个
actual incoming blocks，其中372块完成source-slot exchange；全部完成source read、victim rewrite、
exact CPU reserve和terminal commit，无fallback、rollback或残留
flight；另有6次backing-aware eviction全部成功。`recall+rerecall`为15,200/30,720=49.4792%，较
`4df65f7`增加2,400 tokens/+18.75%，较LRU增加9,056/+147.40%；request/token throughput为
2.674042 RPS/3,679.482 tok/s，较LRU均仅-0.0108%。事务实现成立，但LRU placement未达到60%，因此
source-slot exchange作为独立候选No-Go，不把49.48%夸大为容量边界；它保留为下一策略候选已闭合的数据面。

容量审计确认每个评分phase的同phase重复理论上限为7,680 tokens，当前各7,600，只各差5块；所有12个
评分phase首访请求连续复用均为0。60%目标18,432恰好要求在两次barrier后额外保留合计192 blocks，当前
距离目标为202 blocks。一次性suffix位于adaptive first-owner frontier之外，不占CPU store；workload、
token LCP与reducer无错误。剩余问题是跨barrier语义选择，不是再调exchange、容量或trace。

静态审查发现chain尚未接上该数据面：deferred safe不足时只有LRU会全局scan或构造source-slot offer；
chain在oldest-64排序前直接返回`None`。因此`c4b6ef0`只证明LRU动作，不能证伪chain。另一个真实但未由
当前raw直接归因的问题是CPU+SSD→SSD demotion未提交SSD-only recency；本轮不与首要接线修复混合。

`afa29ff`的首次chain Fast工件为
`/root/autodl-tmp/chain-source-slot-capacity-960-afa29ff/chain`。60/60，request/token throughput为
2.678908 RPS/3,686.177 tok/s，较`c4b6ef0`均高0.1819%；但`recall/rerecall`只有6,320/7,168，
总score 13,488，低于`c4b6ef0`的15,200。8次`n<=64` source exchange均exact成功；唯一fallback发生在
target 0059：需要80块时chain按预期回到全局LRU候选，但旧mode条件既不构造exact offer也不执行exchange。
raw已证明该点有39块SSD-backed和41块完整exchangeable victim，恰好可满足80块；实际cached=0，导致
output qualification无效。这是明确的n>64 LRU-fallback数据面接线错误，不是策略结论。

本次raw没有shutdown `chain_survival_summary`：native runner的SIGTERM路径没有可靠调用manager shutdown；
GPU APC hook为0则是当前显式native LRU配置的预期。主指标已经失败，本冲刺不为累计策略遥测增加热路径
事件或重构shutdown；后续不声称该run的takeover/Ghost累计闭合，只按物理exchange、load、score和输出
判定。修复0059即使恢复完整1,280 tokens，总分上界也只有14,768，仍比`c4b6ef0`少432、比60%少3,664。

`86fe7c1`已闭合上述`n>64`数据面错误：0054需要80块时真实完成80块source-slot exchange，整次run的
8次exchange/279块全部exact成功，fallback为0；因此不再修改source-slot事务。60/60请求完成，request/
token throughput为2.687556 RPS/3,698.077 tok/s，较`c4b6ef0`均高0.505%。但`recall/rerecall`只有
6,320/8,960，总score为15,280/30,720=49.7396%，recall低于LRU 1,280 tokens，0059仍全miss且output
qualification无效，未达到18,432门槛。该结果是完整公开chain组合（Chain Survival、second-touch和
source-slot exchange）的No-Go，不能单独归因于victim rank或source exchange。

复核确认`second-touch`不是意外混入的无关模式：`c7c3667`起稳定设计就把它并入公开`chain`，LRU保持
纯基线。但组合内部仍有三个可修正漏洞：无Ghost证据时second-touch已经改变store admission；普通store
的exact plan直接绕过现有`(heat,-position)`排序；`retry_exhausted` resident虽然在普通policy中可安全
逐出，却被tier planner反复登记为永远无法兑现的backing pending。86 raw的60次planner callback实际
store 921块、demote 713块、pending 28次、drop incoming 2,113块；recall/reshift/rerecall共有518个
backed-protected动作，具备一次结构修复的动作密度。

本轮书面Go为`evidence-ranked-protected-tier-exchange.v1`。它只复用现有Ghost evidence/压力门控和
同一`(heat,-position)`：门控未开时跳过second-touch exact path，普通chain自然hard-LRU；门控打开后，
probation和first-touch规则不变，只让protected incoming与oldest-64内完整、安全的protected resident
共享排序，incoming严格更冷才停止leading frontier；相等保持既有LRU接纳语义。SSD-backed及普通
droppable/retry-exhausted为safe victim，真实unsafe且仍可调度backing的组才产生pending。不新增阈值、
公开模式、专家、容量、I/O、allocator或ref-count动作。

本地实现已完成：engine暴露共享只读priority，manager只在同一takeover gate打开后构造新identity的exact
plan；现有事件只增加comparison/rejection/真实applied ranked victim三个计数。独立终审发现并修正了
exact plan失配时planned victim被误报为applied action的问题；最终聚焦测试49项、受影响compileall和
`git diff --check`通过，无P0/P1阻断。

`337df74`原生Fast工件为
`/root/autodl-tmp/evidence-ranked-protected-capacity-960-337df74/chain`。60/60、output、physical、
geometry和tier来源均有效，fallback及event failure为0；score为`recall/rerecall=9,984/9,984`，合计
19,968/30,720=65%，较`c4b6ef0`增加4,768 tokens/+31.37%，超过18,432门槛1,536 tokens。request/
token throughput为2.728815 RPS/3,754.850 tok/s，均比c4高2.048%；固定旧SLO下goodput为2.046611，
也比c4的1.738128高17.75%，但两者都不满足该冻结SLO，继续如实报告而不用于否决容量Fast。

正式60请求有29次evidence-ranked comparison且29次都拒绝严格更冷的incoming；另1次raw rejection来自
output reference probe，不计入正式漏斗。`ranked_victim_groups=0`，因此本轮收益准确归因于共享rank
改变ordinary admission frontier，不能宣传为ranked resident victim原生覆盖。门控前0000--0008没有
tier事件，随后reshift 12个请求全部拒绝incoming；最终CPU保留两个完整80-block root及第三个浅32块，
精确产生两个评分phase各9,984 tokens。两次80/32-block promotion的reserve、SSD load、source-slot
exchange、actual eviction、flight completion和release全部闭合。

代价同样明确：全phase物理prefix为29,648，低于c4的32,896共3,248 tokens/-9.87%；shift/reshift从
5,008/7,680降至2,336/2,336。该候选是为跨barrier working-set survival主动牺牲扫描期即时复用，当前
只能判容量Fast通过，不能外推为一般命中率或adaptability。SSD store从124次/2,058块降至17次/272块，
load从15次/820块降至2次/112块，说明吞吐提升来自更少无效迁移而非隐藏额外I/O。

同配置Candidate重复工件为
`/root/autodl-tmp/evidence-ranked-protected-capacity-960-repeat-27124d0/chain`。代码与Fast相同，repeat
commit只增加状态文档且dirty为false；60/60、output、physical、geometry与tier来源有效，fallback为0。
`recall/rerecall`仍各9,984，总score仍为19,968/30,720=65%，全phase物理prefix仍为29,648；正式
comparison/rejection仍各29次，ranked resident victim仍为0。request/token throughput为
2.728974 RPS/3,755.069 tok/s，较c4均高2.0543%，与Fast的物理结果及I/O计数逐项相同。重复点通过，
`evidence-ranked-protected-tier-exchange.v1`当时进入heldout；这只闭合容量固定点可复现性，不构成正式
容量边界。

独立语义heldout工件为
`/root/autodl-tmp/evidence-ranked-tier-growing-heldout-1372485/chain`，继承已闭合且新增source-slot分支
休眠的`016cc0e` LRU。48/48，正式输出48/48一致，同boundary probe、physical和tier资格有效，fallback
为0；request/token throughput为2.961204 RPS/3,121.109 tok/s，较LRU均高0.3028%。但`cpu-recall`
从528降至384 tokens，复用率下降6.6667 pp，超过当时内部0.25 pp容差；`recall`从6,192增至6,992、
总score和全phase都净增656。该逐phase回退仍须如实报告，但赛题没有逐phase全胜要求，因此
`phase_non_regression=false`只保留为诊断，不能再单独把总目标确有收益的候选自动判失败。

物理根因已闭合：A06不变，B06由LRU的27块SSD+1块CPU连续恢复变成chain的15块SSD+4块CPU，首缺口
提前9块，精确损失144 tokens；第二个barrier的A07由0增至1,072 CPU-primary tokens，B07不变，A09/
B09又因未保留增长tail分别损失128/144。正式rank漏斗为30次comparison、14次rejection、16个ranked
victim全部实际应用，source-slot、load和输出均无失败。三路独立审查未发现可翻转结果的实现、trace、
reducer或数据面错误；该结构真实地以浅prefix survival换取后期barrier收益，同时伤害早期recall和增长
tail，因此按预写停止条件退役，不再调整阈值、Ghost、rate、capacity或geometry。

审查另发现一个不改变本次人工结论的测量漏检：tier manifest已经声明
`recall_requires_completed_external_load`，runner却没有把它落实到invalid reason。当前heldout的A07/B07
确有完整CPU-primary load，修复后仍有效；修复只要求recall phase至少一次完整真实CPU或SSD external
GPU load，不把catalog、store或tier标签当作命中。

## 下一步

`52cabf7`已精确删除`evidence-ranked-protected-tier-exchange.v1`及旧second-touch公开激活路径、dead engine
模块和专用测试，没有恢复旧实现；Ghost/chain victim核心及completion-recency、backing-aware LRU、
source-slot staging/catalog/rollback/exact reserve与`n>64`通用数据面保留。同一提交落实既有
`recall_requires_completed_external_load`语义；聚焦测试75项、受影响compileall和`git diff --check`
通过。本次No-Go不重跑模型。

`actual-cpu-demotion-committed-ssd-recency.v1`的两次原生运行稳定复现同一物理收益：41次/525块真实
demotion commit，`cpu-recall/recall`从528/6,192增至1,280/7,264，总score从6,720增至8,544，增加
1,824/+27.14%；request/token throughput仅比LRU低约0.13%--0.21%，48/48、fallback 0且既有B09
CPU-primary same-boundary probe通过。最新工件为
`/root/autodl-tmp/demotion-recency-tier-growing-correctness-2051395/lru`。

该候选仍按预写正确性停止条件No-Go。A06/B06在baseline LRU、独立chain和fresh GPU reference三方分别
稳定为`0555.../1555...`，而候选两次稳定为`0000.../59985...`；候选新增的384/896-token纯SSD恢复因此
不能按现有exact-output规则合格。B07/A08的串行GPU reference自身又相对baseline漂移，证明把所有
cross-run mismatch自动升级为串行hard gate是过度测量：正式workload的分段producer、batch和chunk与
一次性prefix prime并不等价，尤其不能据此定位FP8 raw页错误。

静态和事件审计未发现新的数据面损坏：demotion候选只对SSD catalog执行`move_to_end`，不读写payload、
slot、allocator、ref count或DMA；A06/B06都是单consumer、无coalescing、无source-slot exchange的完整
promotion，SSD和GPU load均成功，每块精确搬运1,216,512 bytes。现有证据不能证明FP8完整页截断复发，
也不能用SSD CRC证明producer页与串行prime逐字节相同。

候选callback、事件和专用测试现已精确退役；source-slot、backing-aware LRU、completion-recency、FP8
完整页和既有代表性output probe保持不变。候选专属的动态mismatch probe及其硬门禁也已删除，跨run
文本继续只作diagnostic。当前不重跑模型；唯一任务是完成聚焦测试和提交，然后从现有raw中预证明下一个
三级驱逐/加载方向的动作密度，再另写单变量Go。若未来必须区分FP8传输与producer语义，只允许一次临时
完整raw页逐字节对账，不新增持久摘要、版本或门禁。

`d032904`已完成上述退役，70项聚焦测试通过，云端同步后工作树clean。随后对原始source-slot事件复核：
5次promotion的incoming/actual共395块、真实source-slot exchange共372块；旧摘要中的393不是raw事件
口径，后续以395/372为准。现存placement、recency、lease和副本回收候选均与已失败方向重复，不再启动
新的容量placement冲刺。

当前唯一书面Go为`ordinary-promotion-direct-to-reserved-cpu.v1`，只优化普通SSD promotion加载路径。
vLLM已在`reserve_promotion`中分配完整、未发布的CPU block IDs；现路径仍先把SSD payload读入等大的
`bytearray`，全部stripe成功后再逐块复制到这些CPU rows。保留的tier-growing固定点有5/27/58块三次
普通promotion，共90块/109,486,080 bytes，具备真实动作密度。候选让identity payload的`preadv`
直接写入这些reserved rows，保留header、CRC32、active ref、pending budget和全job成功后CPU发布；
source-slot exchange及其rollback staging完全不变，不修改placement、allocator、ref count、SSD格式或
GPU DMA。

先在同一云端SSD、1,216,512-byte页和5/27/58块形状上做非模型microbench。主要指标为58块load wall，
最小继续收益为至少3 ms或10%；不达标立即退役且不跑模型。microbench通过后才允许一次既有
tier-growing固定点Fast；物理prefix必须保持6,720、fallback为0、代表性输出有效，且最大promotion
critical path或服务吞吐必须有正收益，否则No-Go。

`30a5e41`已完成Fast。云端同形状microbench中，staged→direct的5/27/58块median分别为
14.681→7.436 ms、48.378→18.781 ms和87.835→20.729 ms；58块减少67.105 ms/-76.4%，超过继续门槛。
原生Fast工件为`/root/autodl-tmp/direct-reserved-tier-growing-fast-30a5e41/lru`：48/48、output有效、
fallback 0且无event failure；`cpu-recall+recall`仍为6,720、全phase physical prefix仍为36,208，逐phase
完全不变。SSD load P95从继承LRU的63.399降到27.609 ms/-56.45%，request/token throughput从
2.952265 RPS/3,111.687 tok/s增至2.962162/3,122.119，均为+0.3353%；RSS peak减少74.2 MB。候选实际
读取91块而baseline为90块，因此不能把收益解释为少做I/O；该候选只证明加载数据面优化，不证明
placement、命中率或有效上下文扩展。

独立代码终审未发现P0--P2：reserved CPU rows在terminal success前不可读取/驱逐，全部stripe结束后才
发布；失败、取消或consumer消失会释放而不发布；source-slot和非promotion staging未变。当前Candidate
Go只重复一次相同tier-growing候选，LRU继续只读继承。继续条件为48/48、output有效、fallback和event
failure为0、6,720/36,208物理指标不变，SSD load P95严格低于LRU且request/token throughput均不低于
LRU。任一失败即退役，不追加重复、rate、geometry或placement修改。

Candidate repeat工件为`/root/autodl-tmp/direct-reserved-tier-growing-repeat-ea379fc/lru`，读取块数与Fast
相同为91。48/48、output、fallback、event failure和6,720/36,208物理指标再次逐项闭合；SSD load P95
为35.919 ms，仍比LRU低43.34%，request/token throughput为2.962537 RPS/3,122.514 tok/s，较LRU均高
0.3479%。`ordinary-promotion-direct-to-reserved-cpu.v1`作为纯数据面优化通过Candidate并保留；其收益
只计入加载延迟、吞吐和内存，不计入策略、命中或有效上下文扩展。补充的promotion direct CRC测试确认
真实走`staging=None`、terminal failure且腐坏SSD key退役；`test_core_ssd.py`共26项通过。

当前不再运行该候选的模型重复、rate或geometry。下一唯一任务是从保留工件和当前代码预证明另一个未被
Stage M/O/P/Q/R/S/T、evidence-ranked、demotion-recency或本次direct load覆盖的三级驱逐/加载动作；
没有真实动作密度和明确关键路径就停止，不以参数扫描代替新结构。

下一唯一书面Go为`promotion-source-slot-parallel-publish-copy.v1`。source-slot的完整incoming read、CRC、
victim rewrite、catalog发布和exact CPU reserve全部不变；只把
`complete_source_slot_exchange()`中阻塞scheduler的staging→reserved CPU rows逐块串行复制改为使用既有
有界worker pool的固定stripe并行复制，等待全部完成后才返回并发布。它不新增pool、I/O、配置、状态、
placement、allocator/ref count或rollback分支，也不混入SSD victim rewrite并行化。

现有c4 raw中5次exchange的incoming/exchange blocks为80/80、80/80、75/60、80/80、80/72，终态复制
合计372块/约452.6 MiB；SSD load完成到source-slot terminal event的wall分别为10.554、10.445、9.029、
9.695和9.116 ms，属于真实阻塞路径。先在同一云端用1,216,512-byte页和60/75/80块形状做非模型copy
microbench；80块wall至少降低3 ms或10%才允许实现，否则立即停止。实现后才允许一次继承c4 baseline的
960-block固定点；必须保持15,200 score、逐phase不退、fallback 0、5/395/372 exchange闭合和0059输出
有效，并且source-exchange wall或request/token throughput严格改善。失败即No-Go，不调worker数、stripe、
rate或capacity。

`6ad88d7`的原生Fast工件为
`/root/autodl-tmp/source-slot-parallel-publish-capacity-6ad88d7/lru`。copy terminal wall从baseline中位
9.695 ms降至5.519 ms，request/token throughput从2.674042 RPS/3,679.482 tok/s升至
2.732821/3,760.362，约+2.20%；但正式score从15,200降至13,344（-1,856/-12.21%），全phase physical
prefix从32,896降至29,808，直接违反预写guardrail。动作闭合也从5次/395 incoming/372 exchange变为
2次/160/160，不能把吞吐提升归因于同shape publication copy。

针对性审计未发现row映射、partial publish、recency事件或executor竞争错误。前两次copy各提前约5 ms
释放scheduler后，后续CPU LRU、deferred backing和promotion frontier的累计交错真实改变；baseline在
0035/0047/0059的75/80/80块source-slot动作，在候选中变成SSD 18/3/16块加CPU 62/77/64块的普通
promotion。保持旧layout只能人为等待、调worker/stripe或另建跨生命周期依赖，不属于本候选的小修。
因此`promotion-source-slot-parallel-publish-copy.v1`严格No-Go并精确退役，不重跑模型；ordinary
direct-to-reserved promotion继续保留。

`4766c4c`已完成上述精确退役，core SSD与tier exchange聚焦测试32项通过，本地和云端工作树clean。
该检查点没有已批准的性能冲刺或模型run。下一方向必须重新证明一个未被既有No-Go覆盖的placement或迁移动作，
不能继续压ordinary promotion或source-slot publication热路径。

## 赛题对齐与当前书面Go

赛题正式性能指标是KV命中率、平均访问延迟、有效上下文扩展倍数和吞吐提升；60%复用率、95%吞吐
保留以及逐phase 0.25 pp容差都是内部实验口径，不是官方规则。固定点继续完整报告phase差异、TTFT/E2E、
CPU/RSS/SSD和物理来源，但只有总目标、正确性、真实物理load、fallback、吞吐及场景角色决定是否继续。
现有单点都没有闭合容量边界，有效上下文扩展倍数仍为N/A，禁止用score或命中率替代。FP8容量收益继续
作为独立压缩模块保留；所有迁移策略A/B使用相同FP8、模型、trace、arrival、字节预算和geometry，压缩
收益不得计入placement收益。

历史`1372485`在`tier-growing-recall`上总score、全phase prefix和吞吐分别增加656、656和0.3028%，
说明后期barrier survival可能值得借鉴；其`cpu-recall -144`是真实代价。旧evidence-ranked实现已经退役，
原退役的唯一硬失败来自现已修正的逐phase门禁，而不是总目标、正确性或数据面失败。

`source-consumed-recall-second-chance-shadow.v1`已在运行模型前由实现测试和独立静态审查证伪，未提交
实现、未运行云端。它原拟在ordinary驱逐的首批LRU victim含CPU-only marked组、且最旧64中存在足量
SSD-backed替代组时保留marked组；但当前chain+deferred路径本来就对整个最旧64先过滤unsafe，safe数量
足够时再从safe集合实际驱逐。因此shadow的swap opportunity必然已由现路径完成同类保留，没有新增动作
空间。只在LRU、窗口外、promotion/exact或partial group上才可能不同，而这些都越过了本候选边界或污染
LRU baseline。四文件shadow diff已用`apply_patch`精确撤销，工作树恢复clean。

raw的807/820 backing overlap、567次块重驻留和source-slot路径320次仍是生命周期诊断，不再冒充新动作
密度。修订后的“reback后仍保留provenance”确实不被safe-filter覆盖，但只在两个CPU+SSD副本间换位，
不增加三级union；现有raw也不能证明actual safe-victim pair，且source-slot固定消费深尾组，可能逆着连续
prefix保护无贡献尾部。因此该方向后置，不先花模型shadow。

当前唯一书面Go恢复`evidence-ranked-protected-tier-exchange.v1`的精简同义实现。修正后的当前评估器对
既有c4重复与tier-growing heldout离线重算均为`passed=true`；heldout继续报告
`phase_non_regression=false`，其它正确性、physical、tier、fallback、吞吐和总目标资格全为true。c4两次
稳定得到score +4,768 tokens/+15.52 pp和吞吐约+2.05%，heldout总score、全phase prefix和吞吐分别
+656、+656和+0.3028%，已有真实动作与跨场景正向证据。

实现不恢复旧`src/saver/engine/tier_exchange.py`、通用second-touch路径、GPU hook或新公开mode；只在现有
chain Ghost takeover gate打开后，让protected incoming与最旧64内完整、安全的protected resident共享
同一`(heat,-position)`priority，incoming严格更冷时停止leading admission frontier，否则通过一次exact
plan替换resident。gate未开仍为hard-LRU，LRU模式完全不变。短事件流须与`337df74`的接受/拒绝和actual
victim同义，聚焦测试通过后才同步云端。

唯一模型Fast使用当前direct-to-reserved数据面和既有`tier-growing-recall`，继承
`/root/autodl-tmp/direct-reserved-tier-growing-repeat-ea379fc/lru`，不重跑LRU；Qwen3-4B、3 RPS、
FP8/Triton、GPU/CPU/SSD 160/192/224及全部trace/arrival/字节预算不变。继续条件为48/48、output/
physical/tier有效、fallback 0，`cpu-recall+recall`严格高于6,720、全phase physical prefix严格高于
36,208，request/token throughput均至少保留LRU的95%。phase、TTFT/E2E和资源全部报告但不单独否决。
失败只允许修一次明确的同义接线错误，不调priority、阈值、rate、capacity、seed或geometry；通过后才
另写正式有效上下文容量边界Go。

`5f182f7`首次原生工件为
`/root/autodl-tmp/evidence-ranked-direct-load-heldout-5f182f7/chain`。48/48、output、physical、tier
有效且fallback为0，但`cpu-recall/recall=384/6,208`，总score 6,592、全phase prefix 36,080，分别
低于LRU 128 tokens；request/token throughput只低0.1134%。退化只发生在B07：旧候选和LRU都恢复
1,088 tokens，当前只恢复304，恰少49块/784 tokens。直接原因是前一请求B06在旧候选接纳49块，当前
却在evidence gate打开后一次rank comparison拒绝整个49块frontier；B07的56次ranked victim是该缺口
的后果，不是原因。

raw与请求时序闭合了唯一一次同义修复：A06和B06在两版都重叠启动，旧staged/source-slot路径的A06
E2E为486 ms，当前direct-load为409 ms。B06已经在A06结束前执行`on_new_request`，但placement到store
时才读取live全局EWMA；direct-load把A06 clean finish提前约77 ms，使同一B06请求在执行中途跨过takeover
阈值。修复不改证据公式或阈值，只在现有request begin事务中冻结该generation的takeover evidence，
让placement与victim在整条请求内使用同一快照；同时恢复`evidence_ranked_store.request_id`。聚焦测试
通过后只允许重跑上述原失败命令一次：B06不得再因中途gate翻转丢49块，且仍须满足原Fast全部条件；
否则立即No-Go并退役精简placement实现。

`910e3f0`唯一复跑工件为
`/root/autodl-tmp/evidence-ranked-request-snapshot-heldout-910e3f0/chain`，并精确闭合了上述根因。B06不再
进入中途翻转的placement gate而恢复接纳49块，B07从304恢复到1,088连续tokens；正式rank漏斗回到
20个带request id的事件、30次comparison、14次rejection和A07/B07的9+7=16个actual ranked victim。
48/48、output、physical、tier有效且fallback为0；`cpu-recall/recall=384/6,992`，总score 7,376，
较LRU增加656 tokens；全phase prefix 36,864，同样增加656。request/token throughput为
2.966958 RPS/3,127.174 tok/s，较LRU均增加0.1492%。修正后的离线评估`passed=true`；早期
`cpu-recall -144`继续作为diagnostic报告，后期`recall +800`形成净正收益。该同语义修复和精简placement
实现保留，不再重复tier-growing模型点。

`request-snapshot-evidence-ranked-capacity-960.v1`已按唯一书面Go执行。只在现有正式
`canonical-capacity-960-blocks`上运行一次当前chain，继承且不重跑
`/root/autodl-tmp/source-slot-capacity-960-c4b6ef0/lru`；Qwen3-4B、3 RPS、FP8/Triton、160/192/224
geometry、CPU/SSD字节预算、trace、arrival和output target全部相同。该点用于确认request snapshot与
direct-to-reserved数据面组合后仍能兑现历史两次稳定的65%评分phase复用，不把单点冒充最终有效上下文
倍数。继续条件为60/60、output/physical/tier有效、fallback 0，`recall+rerecall`严格高于LRU 15,200且
至少18,432 tokens/60%，request/token throughput均至少保留LRU的95%。失败即No-Go，不修第二次、
不调阈值、priority、rate、capacity、seed或geometry；通过后才另写正式LRU/chain容量边界搜索Go。

`ff50c0c`容量工件为
`/root/autodl-tmp/evidence-ranked-request-snapshot-capacity-960-ff50c0c/chain`，严格No-Go。60/60、output和
physical有效、fallback与事件failure为0，token throughput 3,719.622 tok/s还比LRU高1.091%；但
`recall/rerecall=9,472/3,872`，总score 13,344，低于LRU 15,200达1,856/-12.21%，也未达到18,432/
60%。全phase prefix为27,376，LRU为32,896。它不能进入有效上下文容量边界搜索。
这里的LRU是书面授权继承、且LRU placement语义未变的`c4b6ef0`；其commit早于通用direct-to-reserved
数据面，因此这组数值用于停止候选，不扩大为最终同commit吞吐A/B或正式容量倍数。

raw确认没有第二个同义接线错误。首个分叉在重叠的0008/0009：0009在0008 clean finish前已经begin；
旧实现到0009 store才读取live gate并拒收64块，修正后0009按begin时冻结的off证据正常写入64块。旧容量
优势依赖已修掉的mid-request gate竞态，不能恢复。当前因此在后续reshift真实换入112块，短期增加3,584
tokens，却破坏learn resident并使rerecall损失6,112；全run实际ranked victim为256、CPU store 801、
SSD store 515，所有promotion/source-slot均exact完成，无shortfall或fallback可修。旧run ranked victim为0，
本质是live gate提前冻结working set，而不是稳定的evidence ranking收益。

`evidence-ranked-protected-tier-exchange.v1`由此终止：精确删除manager placement planner、exact plan、事件和
专用测试，不恢复旧tier-exchange框架。`910e3f0`的request-begin evidence snapshot作为通用chain victim
并发正确性修复保留；ordinary direct-to-reserved、completion recency、backing-aware LRU、source-slot
事务和全部GPU/CPU/SSD数据面也保留。退役后58个相关测试通过，compileall和
`git diff --check`通过；manager、policy和manager lifecycle测试与扩展前`863184d`一致，
engine相对扩展前只保留request-begin快照。

后续独立审计发现一个未被既有No-Go覆盖、且已有非零动作密度的加载关键路径：普通promotion完成后，
vLLM OffloadingConnector仍让请求进入`WAITING_FOR_REMOTE_KVS`，CPU→GPU按完整cross-layer页搬完并跨
scheduler step恢复，已有`wait_for_layer_load`逐层同步边界完全未使用。现有`tier-growing-recall`有
8个请求共109块真实external GPU load，包含5/27/58-block形状，不需要新造workload证明动作。

`layerwise-overlapped-primary-to-gpu-load.v1`已在运行模型前严格No-Go并精确撤销。首轮把layer当连续
slice的微基准无效；修正后的Triton HND必须按8个KV head拆fragment。真实5/27/58-block copy-only开销
相对整页为+65.08%/+35.70%/+16.60%，首层就绪0.062/0.174/0.347 ms。独立copy/compute stream加
36段GPU kernel的9个critical-path组合全部落后，范围为-3.23%到-16.86%。问题来自HND小fragment提交与
数据搬运没有形成可兑现重叠，不是再改预取层数可修的小错误；因此未写vLLM patch、未运行云端模型，
本地site-packages和仓库草稿均已恢复。

当前唯一书面Go为`reusable-working-set-lower-bound-480.v1`。容量family的任意`<960`限制没有IR或runner
依据，builder合法域已恢复为大于等于12且为12倍数，960点语义完全不变。先只物化并运行一次当前FP8
LRU的480-block点；Qwen3-4B、3 RPS、GPU/CPU/SSD 160/192/224、CPU/SSD字节预算、arrival、suffix和
五phase顺序与960 family一致。通过要求60/60、output与physical有效、fallback 0、评分phase连续复用率
至少60%且request/token goodput资格通过。失败则该family仍无可用下界，停止容量搜索并重审其pass定义；
通过才另写当前commit的上界点Go，不能直接把旧960失败与新480拼成正式倍数。

`4641a5f`的480-block LRU工件为
`/root/autodl-tmp/reusable-working-set-lower-bound-480-4641a5f/lru`。60/60、output、physical和tier来源
均有效，target 0059由`cpu_primary`真实恢复并与同边界GPU reference一致；fallback为0。GPU/CPU/SSD
geometry为160/192/224 blocks，`recall+rerecall`连续复用为10,224/15,344=66.6319%，全phase为
20,656/30,704=67.2746%。request/token throughput为2.984844 RPS/2,196.845 tok/s，原生
request goodput资格通过。该点由此成为当前数据面的观测通过下界，但单次通过不等于已确认边界，也不产生
扩展倍数。

下一唯一书面Go为`reusable-working-set-upper-bound-960-current-data-plane.v1`。旧
`/root/autodl-tmp/source-slot-capacity-960-c4b6ef0/lru`来自direct-to-reserved之前的数据面，只能作为
历史失败，不能与当前480拼成同实现边界。现在只在当前commit重新物化并运行一次960-block FP8 LRU；
模型、3 RPS、160/192/224 geometry、CPU/SSD字节预算、suffix、五phase、arrival及全部runner参数与480
完全相同，唯一变量为可复用root工作集480→960。通过条件仍为60/60、output与physical有效、fallback 0、
`recall+rerecall`连续复用率至少60%且request/token goodput资格通过。若960通过，它只是当前搜索上限的
单次通过点；若失败，则形成当前数据面的480-pass/960-fail初始括号，下一轮另写720中点和通过点确认Go。
不拿候选作为reference、不用同一结果自比较，也不在本run调rate、容量、dtype或geometry。

`9836cc7`的960-block LRU工件为
`/root/autodl-tmp/reusable-working-set-upper-bound-960-9836cc7/lru`。60/60、output、physical和tier来源
有效，target 0059由`ssd_promotion`真实恢复80 tokens并与同边界reference一致，geometry仍为
160/192/224。`recall/rerecall`为6,688/4,160，总score 10,848/30,720=35.3125%；request/token
throughput为2.693693 RPS/3,706.522 tok/s。它同时未达到60%和2.85 RPS goodput下限，但还不能登记为
正式首次失败上界：13次promotion中有2次source-slot exchange在完整SSD read和victim rewrite之后因
`cpu_reserve_failed`回滚，fallback为2，违反本点预写的零fallback条件。

raw已闭合这两次失败的同一根因。0046和0058的48-block exchange窗口内都恰有一批19-block deferred
backing完成并解除CPU ref；offer生成时这些块因ref>0正确排除，terminal时却重新进入更老LRU前缀。
现代码随后要求`current_lru == selected`，把这个无关的eligibility变化误判为exact victim失效。offer
victim本身贯穿I/O保持pin，内容已写入对应SSD source slots；terminal真正需要复核的只有distinct数量、
resident、ready、ref0、nonprotected和完整KV group。当前失败rollback各约44.5 ms，而同shape成功
terminal约8--9 ms，具备明确正确性和性能修复空间。

下一唯一书面Go为`source-slot-terminal-ownership-validation.v1`。只把source-slot exact terminal的二次
校验从“重新成为当前LRU/chain窗口”改为上述ownership与完整组条件；初始LRU/chain victim选择、SSD读、
victim rewrite、catalog、staging、allocator、ref count、direct-to-reserved和失败rollback全部不改。
ref>0、protected、缺失、未ready或不完整group继续失败，不新增等待、lease、retry或状态机。聚焦测试须
证明order/window变化不再否决仍有效的exact victims，ref/protected仍回滚，并覆盖更老deferred-backing
块在terminal解pin的真实时序。

修复后同一960 LRU命令已在`8e075eb`只重跑一次，工件为
`/root/autodl-tmp/source-terminal-ownership-960-8e075eb/lru`。60/60、output、physical和geometry有效，
fallback与全部event failure为0；本次实际形成3次source-slot exchange且全部成功。动作次数少于旧run的
5次是异步完成顺序改变后的真实路径变化，不是漏计：promotion flight/SSD load均为15次，0046和0058
由0恢复为1,280 cached tokens，0059由80恢复为480。`recall+rerecall`从10,848升至
12,256/30,720=39.8958%，request/token throughput从2.693693 RPS/3,706.522 tok/s升至
2.725997 RPS/3,750.972 tok/s，修复同时兑现+1,408 tokens和约+1.20%吞吐，因此保留。

该点仍同时低于60%复用率和2.85 RPS goodput下限，现登记为当前数据面的首次有效失败上界。480点的
source-slot exchange为0，故本次事务修复在该已通过点没有动作；480仍是单次观测通过下界，不能与960
直接发布为精确倍数。

`reusable-working-set-midpoint-720.v1`已在`93ace84`完成，工件为
`/root/autodl-tmp/reusable-working-set-midpoint-720-93ace84/lru`。正式输入为60请求、五phase各12、12个
60-block root，真实prompt为960 prefix + 64 suffix tokens，3 RPS arrival和固定family invariant有效。
原生结果60/60，output、physical和160/192/224 geometry有效；target 0059由`ssd_promotion`恢复160
tokens并通过同边界输出比较，fallback和全部event failure为0，2次source-slot exchange全部成功。
request/token throughput为2.943253 RPS/3,108.075 tok/s，goodput通过；但`recall+rerecall`只有
9,728/23,040=42.2222%，因此该点是仅因物理连续复用率失败的有效中点。

480确认点已在`d1cfa3b`完成，工件为
`/root/autodl-tmp/reusable-working-set-confirm-480-d1cfa3b/lru`。60/60、output、physical和geometry有效，
target 0059由`cpu_primary`真实恢复624 tokens并通过同边界输出比较，fallback、source-slot exchange和
全部event failure均为0。`recall+rerecall`再次得到10,224/15,344=66.6319%，request/token throughput
为2.986982 RPS/2,198.418 tok/s；与首次480的prefix逐项相同，吞吐差异仅+0.0716%。

逐请求独立反证推翻了上述正式容量解释：旧score把同一phase内重新装入后的即时重复也计入。若只计
每个score phase中每个root跨barrier后的首次访问，480为2,560/7,680=33.33%，720为
704/11,520=6.11%，两点都未达到60%。因此480-pass/720-fail只保留为旧grain的frequency-aware
survival证据，不能发布为有效上下文边界或720/480倍数；正式capacity搜索恢复为N/A。正式grain须由
capacity manifest明确列出每个score phase的first-root request，并从逐请求physical counter汇总。

720仍是有效的placement Fast：60/60、数据面闭合，全部请求ordinary与continuous一致；16次promotion、
2次source-slot exchange、fallback和event failure均无异常。旧score距60%恰差4,096 tokens；两个family
各有频次4/3/2的3个hot root，共360 blocks，而CPU+SSD有416 slots。其余6个单次root与60个一次性
suffix共600个低频blocks，已有充分victim动作密度。瓶颈是CPU/SSD按近因LRU放置，却看不到GPU-local及
recompute请求的clean distinct-request frequency，不是promotion或I/O失败。

下一唯一书面Go为`clean-request-frequency-tier-placement.v1`。先修正式capacity score grain；候选沿用
`chain`模式，从现有connector请求路径stage完整full-block序列，只有clean finish才提交每content的请求
频率，abort丢弃。CPU和SSD只在既有victim扫描内按低频先逐、LRU解平局并保持完整KV group；LRU模式、
GPU原生LRU、store frontier、promotion、source-slot、allocator、ref count、payload、I/O、dtype与geometry
全部不变，不注册GPU APC custom hook。

本地聚焦测试通过后只运行一次同720 FP8/Qwen3-4B/3 RPS/160-192-224 Fast，继承现有LRU。继续条件为
60/60、output/physical/tier有效、fallback和event failure为0；旧grain至少13,824/23,040，新
barrier-first grain至少4,800/11,520（两者均净增至少4,096 tokens）；request throughput至少2.85 RPS，
request/token throughput均至少保留LRU的95%。任一失败即退役，不调频率权重、窗口、rate、capacity、
seed或geometry。即使通过也只证明placement Fast，必须用修复后的grain重新寻找LRU与候选正式边界后
才能发布有效上下文倍数。

`ca2078c`候选Fast工件为`/root/autodl-tmp/clean-request-frequency-720-ca2078c/chain`。新bundle的trace与
LRU逐字节相同，仅manifest新增12个first-root score IDs。结果60/60，output、physical、geometry有效，
fallback和全部event failure为0；16次promotion、16次source-slot exchange和805块SSD load全部成功。
request/token throughput为2.942785 RPS/3,107.581 tok/s，相对LRU均为-0.0159%，性能guardrail通过。

候选旧phase grain从9,728升至15,360/23,040=66.67%，净增5,632；但正式first-root grain只从704升至
3,840/11,520=33.33%，净增3,136，低于预写绝对4,800和净增4,096各960 tokens，因此严格No-Go。它只
恢复0024/0025/0048/0049的L0/L1各960，LRU原有0027 L2的704反而归零。后续同一L2在0035/0059均完整
命中，证明identity、clean frequency、store/load和事务接线正常；根因是两family的L2同为两次请求，
`frequency + LRU tie`必然逐出更老family，不是可修的同义实现错误。改变tie、恢复Ghost/second-chance或
扩大跨层unique union都属于新策略，不能用微补丁挽救本候选。

频率placement生产改动与专用测试已由`42c8f40`精确退役；正式first-root reducer、source-slot ownership、
当前LRU与全部通用数据面修复保留。下一唯一任务是只读审查一个真正统一GPU/CPU/SSD unique-union所有权
与keep/demote/drop动作的结构方案，必须证明不同于已失败的generic duplicate-first、consume/lease和
reciprocal victim，且在写代码前给出720 first-root目标请求、物理动作密度和吞吐成本上界。当前不得运行
新模型点或把旧grain正收益宣传为容量收益。

上述统一所有权审查已经完成并判No-Go。720 LRU与frequency raw都缺GPU逐key resident/victim、CPU普通
eviction victim ID和SSD replacement删除key，不能重建任一时刻的全局duplicate/unique union。可闭合的
动作里，120次/1,763 block-occurrence deferred SSD发布和14次/620 block-occurrence ordinary promotion
确实制造大量副本；但删CPU、删SSD、promotion配对换槽和duplicate-first victim分别重复已失败的Stage
M、R/S、Q/T和Stage F。frequency raw的两次完整60-block source-slot发生在0020/0030；前者虽早于全部
first-root却搬运shift root，后者已晚于前四个recall首访。即使极宽松地假设两者都跨两次barrier兑现，
相对LRU净增上限仍只有3,840 tokens，低于原定4,096；严格直接因果最多只有960 tokens。frequency平局
时反向保留旧内容同样最多定向补0027的960 tokens，既
无法由raw证明实际兑现，也会迎合当前older-learn评分顺序而伤害drift/新热点，因此不实现、不跑模型。

审查同时发现容量family仍有更根本的口径错误：`build_capacity_point(720)`把720平均分给12个root，正式
first-root却只评分6个learn root，所以真实scored working set只有360 blocks，另360只是shift pressure。
旧480/720/960名称、阈值和结果都不能组成有效上下文倍率；这些工件继续只作placement/事务诊断。

当前唯一任务改为修复既有capacity family本身，不新增第二套场景：输入`value`明确表示6个scored learn
root的总blocks，6个shift root作为等量独立pressure写入manifest；继续使用每个score barrier中每个root
第一次请求，但capacity模式缺少这些ID时必须直接报无效，不能回退phase聚合。评估分别报告并判定recall
与rerecall，不能用pooled平均掩盖某个barrier全失；同一搜索中的grain、每barrier root数和pressure关系
必须一致。先完成builder/materializer、runner/evaluator和聚焦测试，不运行模型；修复闭合后再另写新的
LRU固定点Go，旧工件不重命名、不重算成容量baseline。

该capacity修复已经闭合。builder现在把`value`平均分给6个scored learn root，并生成等量且独立的6个
shift pressure root；manifest同时记录逐barrier first-root IDs。runner直接核对active trace的五phase、
完整请求顺序、每root `value/6` geometry、scored/pressure分离与跨value同shape，不再只信manifest；LRU、
chain和standalone assessment都要求全run physical有效、recall/rerecall各6条证据分别过线且fallback为0。
独立终审提出的manifest虚报、5/7 barrier错分、全局physical无效、跨value root/repeat漂移、reference
漏检和LRU fallback豁免均已修复。三份聚焦测试共72项通过，受影响compileall和`git diff --check`通过。

下一唯一书面Go为`scored-working-set-lower-bound-120.v2`。只物化并运行一次修复后capacity family的FP8
LRU 120-block点：6个learn root各20 blocks，6个shift root各20 blocks，因此正式scored working set为
120 blocks、等量pressure为120 blocks，不能把二者相加或互换命名。Qwen3-4B、3 RPS、FP8/Triton、
GPU/CPU/SSD 160/192/224 blocks、CPU/SSD 233,570,304/272,512,128 bytes、60请求、64-token suffix和
32 output tokens保持既有数据面配置；旧工件不继承、不作reference，本次不运行chain。

继续条件为60/60、output/physical/geometry有效、fallback和event failure为0，recall与rerecall两个
barrier的first-root连续复用率都至少60%，request throughput至少2.85 RPS。通过只登记一个观测lower
bound，仍不发布容量倍率；失败则停止搜索并重审更小固定点，不在本run调value、rate、dtype、geometry
或策略。只有该点通过后，才另写下一容量点或新placement候选Go。

容量与吞吐搜索器另有一个已修测量错误：搜索到maximum仍全通过但没有`first_failing`时，现在保留
`max_passing`作为删失下界但令`confirmed=false`，scorecard不再发布伪精确倍率；当前reference tuple
形状经独立审计一致，无需修改。

该family测量的是可复用工作集扩展倍数，不是单请求最大上下文长度；当前LRU仍没有确认后的最大通过点和
第一失败点，所以该倍数仍为N/A。真正8K+单请求能力仍需独立长parent-chain场景。

`scored-working-set-lower-bound-120.v2`已在`fe2e4c5`完成，工件为
`/root/autodl-tmp/scored-working-set-lower-bound-120-fe2e4c5/lru`。60/60、output、physical和
160/192/224 geometry有效，request throughput为3.007030 RPS，fallback与event failure均为0；但正式
first-root grain的`recall/rerecall`分别为960/1,920=50%与1,920/1,920=100%，因此严格失败并停止搜索。
全phase的87.5%及recall phase的75%混入同phase即时重复，不能替代该判定。

逐root和生命周期审查确认这不是容量下界：旧order把六个root预热为4/3/2/1/1/1次，deferred backing
只让前三个多owner root在首个barrier前持久化；首次recall又完成后三个root的预热，所以第二个barrier
自然变为100%。每phase另有12个独立4-block suffix，共48个未评分完整块；它们在120点进入adaptive
frontier，但在更大root点会越过frontier，使所谓单变量family同时改变真实admission/placement语义。
缩小value、增加等待、只计rerecall或改eager backing都只会掩盖该缺陷。

`steady-state-capacity-lower-bound-120.v3`在`69ecde1`完成了同一capacity family的结构修复：
learn与shift都按六个root各两次的平衡顺序预热，capacity请求不再生成可驻留的一次性suffix；recall、
reshift和rerecall使用同一平衡顺序，评分仍只取recall/rerecall各root跨barrier首访。invariant更新以禁止
旧bundle混入；output probe从实际命中的12个评分首访中选择，不再验证同phase即时重复。真实Qwen物化
已验证60请求、每phase12条、每root两次、prompt恰为20个完整block、scored/pressure各120 blocks。

唯一原生工件为`/root/autodl-tmp/steady-state-capacity-lower-bound-120-69ecde1/lru`。主workload 60/60、
physical和geometry有效，fallback与event failure为0，request throughput为3.012343 RPS；正式
`recall/rerecall`分别为1,600/1,920=83.33%与1,728/1,920=90%，已消除旧50%→100%的预热偏置。
但run按预期以退出码1阻断：动态target `0025`真实从SSD恢复320 tokens且输出文本一致，随后构造的
GPU reference却从CPU恢复末尾1 block，`gpu_reference_used_external_load`使output qualification无效。
因此v3不登记为通过下界，也不重跑原命令。

根因是零suffix令完整320-token prefix同时成为full prompt；锁定vLLM在full-prompt hit上必须重算最后
一个token，reference因而再次查询低层末块。下一唯一书面Go为
`subblock-suffix-capacity-lower-bound-120.v4`：capacity请求保留恰好1-token suffix，使20个完整prefix
block仍是唯一可驻留/评分工作集，但同边界GPU reference的320-token boundary不再等于prompt终点。
其它workload继续64-token suffix；模型、FP8/Triton、3 RPS、160/192/224 geometry和字节预算不变。
先完成IR/materializer、active trace validator和聚焦测试，再只重跑一次新的v4 LRU 120点。

继续条件不变：60/60、output/physical/geometry有效，fallback和event failure为0，recall与rerecall
各自至少60%，request throughput至少2.85 RPS。通过只登记steady-state观测下界，不发布容量倍率；失败
则登记真实placement或output失败并停止，不改value、rate、dtype、geometry、arrival或策略。

`subblock-suffix-capacity-lower-bound-120.v4`已在`6456e77`完成，工件为
`/root/autodl-tmp/subblock-suffix-capacity-lower-bound-120-6456e77/lru`。60/60、output、physical和
160/192/224 geometry有效；动态target `0025`由`ssd_promotion`真实恢复320 tokens，并与同一
321-token prompt、320-token GPU-resident boundary的reference输出一致，reference没有访问CPU或SSD。
fallback与全部event failure为0，request/token throughput为3.016257 RPS/1,064.739 tok/s，TTFT/E2E
P95为60.552/347.542 ms。正式first-root `recall/rerecall`分别为1,600/1,920=83.33%与
1,728/1,920=90%，合计3,328/3,840=86.67%；两个barrier分别通过60%条件。

因此120 blocks只登记为当前稳态capacity family和当前LRU数据面的观测通过下界。它没有失败点括号、
没有候选对照，也没有单请求长上下文语义，仍不得发布有效上下文扩展倍数。下一模型点必须先由该run的
逐root/逐层事件预证明策略行动空间并另写唯一Go；不得把全phase 94.58%或同phase第二次即时重复混入
正式first-root容量口径。

逐层事件已经闭合下一固定点选择：120点有16次/308块完整SSD promotion、30次/296块SSD store，CPU
192槽上累计600块成功新分配，replacement动作充足；但正式缺口只有32/240个评分块且集中于SSD retention。
公开chain仍只控制CPU victim，GPU hook和SSD victim保持原生LRU，因此`chain@120`容量信息量低，不运行。
LRU的`gpu_apc_*` hook计数为0也是显式`set_gpu_apc_hook(None)`的预期，只表示未注册custom GPU hook，
不能解释为vLLM没有发生原生GPU victim。

下一唯一书面Go为`steady-state-capacity-structural-knee-192.v4`。仍使用同一v4 capacity family，只把每个
scored/pressure family从120增至192 blocks，即每个root从20增至32 blocks；单family首次超过GPU 160
且等于CPU 192，两family合计384恰等于GPU160+SSD224的理想exclusive union，任何跨层重复和迁移暂态
都会在该点暴露。先只运行一次FP8 LRU，不运行chain；Qwen3-4B、3 RPS、160/192/224 geometry、CPU/SSD
字节预算、1-token suffix、五phase和arrival均与120点相同。

继续条件为60/60、output/physical/geometry有效，fallback和event failure为0，recall与rerecall两个
first-root barrier各自至少60%，request throughput至少2.85 RPS。通过只把观测下界推进到192；若复用率
失败但数据面闭合，192才成为后续覆盖GPU/SSD放置候选的唯一同点baseline。不得在本run调value、rate、
dtype、geometry或阈值，也不得把120与192拼成有效上下文倍率。

`steady-state-capacity-structural-knee-192.v4`已在`db48156`完成，工件为
`/root/autodl-tmp/steady-state-capacity-knee-192-db48156/lru`。60/60、output、physical和160/192/224
geometry有效；target `0029`从SSD真实恢复512 tokens并与同一513-token prompt、512-token GPU reference
输出一致。fallback与全部event failure为0，request/token throughput为3.004636 RPS/1,637.527 tok/s，
TTFT/E2E P95为64.348/353.188 ms。

该点只因placement正式失败：first-root `recall`只有`0029`完整恢复，512/3,072=16.67%；`rerecall`只有
`0051/0052`分别恢复208/304 tokens，合计仍为512/3,072=16.67%。全phase的58.33%主要来自同phase第二次
即时访问，不能替代正式grain。192由此成为当前数据面闭合的LRU失败点，但120只跑过一次，因此仍不发布
精确边界或倍率。下一步只从该run的raw事件预证明一个覆盖GPU/SSD放置的结构候选；CPU-only chain不运行，
在动作与目标score blocks闭合前没有新的模型Go。

raw已定位确定根因：learn先写满192块，shift再写192块时SSD 224只有32个空槽，物理LRU必然覆盖160个
旧learn块，所以首次barrier只剩一个完整root；第二次barrier的13/19块碎片仍合计32。CPU累计28次/
864块store与4次/96块promotion，容量守恒至少发生768块eviction；SSD 54次/864块store且无skip，至少
发生640块victim删除。全部48个可复用请求GPU-local均为0。失败不是load、source-slot或fallback。

发布时才执行的lower-tier-ready GPU admission无法修复：GPU allocation/victim早于admission，bypass
incoming时旧learn已经被覆盖，对12个正式first-root请求可直接挽回0块，因此不实现、不运行。

下一唯一书面Go为`last-copy-aware-ssd-shadow-192.v1`，只做一次同192 LRU diagnostic，不作性能A/B。
passthrough GPU hook仍原样选择vLLM native victim，只补齐actual GPU residency；SSD reservation同时统计
完整组的`incoming已有CPU/GPU副本 -> native victim为SSD-only最后一份`，promotion reserve反事实统计
现有source-slot事务能形成的exact swap blocks。opaque key只透传，不新增hash、摘要、等待、I/O、容量、
策略动作或恢复分支；shadow结果不计吞吐候选，也不改变LRU baseline。

只有shift和reshift各至少出现160个完整duplicate-incoming/SSD-only-victim blocks，并且后续各至少存在
160个exact source-slot swap blocks，才另写`last-copy-aware SSD write admission + source-slot swap`的
实现Go；任一密度不足立即No-Go并精确删除shadow，不运行候选模型。理论score上限为两个barrier各从32
提升到192 blocks，即合计最多增加320 blocks/5,120 tokens；该上限不是收益结论。

`e10427e`的唯一原生shadow运行目录曾为
`/root/autodl-tmp/last-copy-shadow-192-e10427e/lru`；摘要闭合后已删除该262 MB可再生目录，120通过
baseline与192 LRU失败工件继续保留。主workload 60/60、output、physical和geometry
有效，fallback与event failure为0；passthrough GPU hook的native selected/applied相同，正式主指标与
既有LRU一致，确认shadow没有改变placement。排除metrics freeze之后的output probe事件，正式区间40次
SSD replacement shadow在shift与reshift各观察到160个完整
`duplicate incoming -> SSD-only victim`块，54次SSD store及4次SSD load全部terminal success。

但实际`promotion_source_slot_exchange`事件为0、exact swap blocks为0；四次promotion observed offer的
exchangeable blocks也全为0且明确标记`counterfactual_exact=false`。因此预写的两个barrier后续各160个
exact swap条件均未满足，`last-copy-aware-ssd-shadow-192.v1`严格No-Go。不得把replacement配对本身当作
可兑现收益，不实现write-admission候选、不运行候选模型；专用GPU/SSD shadow、CLI和测试精确退役。
下一方向必须先证明一个不依赖不存在source-slot swap的GPU或三级迁移动作，并另写单变量Go。

当前唯一书面Go为`request-finish-cpu-backed-gpu-restore-shadow-192.v1`，仍只运行一次同192 LRU diagnostic，
不作性能A/B。它保留native LRU victim、allocation、forward和free语义，只记录actual applied GPU victim；
在clean request finish且vLLM尚未free其block table时，核对旧key仍有完整CPU副本、目标slot仍由该请求
单独持有、当前incoming已形成完整APC块。key只作为进程内不透明对象，事件用单调整数identity、首次观测
request及logical position表达，不序列化key、不新增hash、I/O、等待、allocator/ref修改或placement动作。

正式离线归属只使用metrics freeze前事件和canonical request ID。shift与reshift各自必须观察到至少160个
不同的learn-family完整块满足上述finish closure，并且按六个root的原logical position汇总可组成至少160个
连续浅prefix块；block occurrence、深尾scatter、abort、ref共享或CPU副本已失效都不计。任一phase不足
160立即No-Go并删除shadow；通过也只证明动作密度，先用既有CPU→GPU handler测32-block恢复wall和是否可
在3 RPS间隙异步完成，再另写实际restore候选Go。实际候选不得先free再抢slot、不得由SAVER改ref count或
复制allocator；只能由vLLM拥有窄的request-owned restore begin/commit和正常free生命周期。

`5e7d21e`的唯一原生运行目录曾为
`/root/autodl-tmp/gpu-restore-closure-shadow-192-5e7d21e/lru`；摘要闭合后删除该264 MB可再生目录，
正式120通过baseline与192 LRU失败工件继续保留。60/60、output、physical和geometry有效，
fallback与event failure为0；主物理结果仍为16,896/24,576 tokens，native selected/applied及LRU placement
未被shadow改变。metrics freeze前共有1,881个actual victim closure事件，全部clean、无preemption；其中
1,736个同时满足finish时CPU ready、request-owned、sole-owner和完整incoming APC映射。

严格按当前request phase、first owner为learn family、content identity去重并只计从position 0连续的浅
prefix，shift与reshift结果完全相同：六个learn root分别为`0/23/32/32/32/32` blocks，合计151 blocks。
没有同phase重复、owner歧义或deep scatter可修；两个phase均比预写160-block条件少9块。因此
`request-finish-cpu-backed-gpu-restore-shadow-192.v1`严格No-Go，不把151 occurrence改写成候选收益，
不实现restore、不运行CPU→GPU microbench或模型Fast。专用hook、只读inspection、CLI和测试精确退役；
下一结构不得把同一151-block post-forward restore改名后恢复。

后续两个替代动作已静态证伪，不写shadow。GPU-resident incoming的CPU exclusive handoff按字面条件没有
可逐出的CPU-only last-copy块，动作密度为0；放宽后则重新组合已失败的duplicate-first、同步pre-forward
demote与lease/reciprocal状态机。CPU-primary-load-coupled GPU↔CPU source-slot swap在shift与reshift各有
192-block load/victim occurrence上限，但这些请求逐出的全是shift family，learn连续victim上限均为0，
不能改善下一barrier。recall/rerecall的192-block learn victim已经晚于对应首访，不得混入pressure证据。

复审同时纠正了`last-copy-aware-ssd-shadow-192.v1`的解释：它按当时预写的复合门槛确实No-Go，但该门槛
错误地要求由第一动作创造的后续catalog和source slots提前出现在未处理baseline中，并把可由安全
SSD-backed CPU副本循环替代的exchange误当成收益必要条件。因此actual exchange=0只证伪“预先必须有
160 exchange”的诊断设计，不能证伪pairwise SSD store admission本身；这不是把151-block GPU restore
改名恢复。

当前唯一书面Go为`pairwise-last-copy-ssd-store-admission-192.v2`。SSD仍按原LRU选择free slots与native
victim，不扫描或重排；只有完整KV group的incoming在CPU/GPU已有副本、而本次native victim是SSD-only
最后一份时，job-local地跳过该incoming写入、保留victim和slot。intentional skip不登记SSD pending、
不增加backing attempt或retry-exhausted，不保存pair/lease/等待；同job其它keys照常异步写，manager仍
对原metadata完成CPU source release。GPU hook保持`None`，reservation只读取vLLM原生BlockPool的实时
APC映射，不维护第二份residency状态；native victim、allocator和applied路径不变。既有source-slot事务、
CPU victim、allocator/ref、payload、容量和I/O实现不改。

同192固定点的块守恒预证明为：learn末CPU/SSD均为192 learn；shift只写32个free-slot shift并跳过160个
有害覆盖，phase末CPU为192 shift、SSD为192 learn+32 shift，L/S unique各192。后续每次32-block
promotion可由安全SSD-backed CPU victim循环或既有exact source-slot exchange任意组合完成；exchange
合法最小值为0，不能为了制造事件而禁止安全路径。

聚焦测试通过后只运行一次同192 FP8/Qwen3-4B/3 RPS/160-192-224 Fast，继承`db48156` LRU。正式shift
区间必须intentional skip 160个完整块且SSD payload只写32个free-slot块；60/60、output/physical/
geometry/tier有效，fallback与event failure为0；recall和rerecall first-root各至少116/192 blocks，
即至少1,856 tokens且各自较LRU增加至少1,344 tokens；request throughput至少2.85 RPS，request/token
throughput均至少保留LRU的95%。实际出现的source-slot exchange必须全部exact成功，但数量可为0。
任一条件失败即退役，不调capacity、rate、victim顺序、水位、retry、seed或geometry。

`0ea1e21`首次Fast云端目录曾为
`/root/autodl-tmp/pairwise-last-copy-ssd-192-0ea1e21/lru`，摘要闭合后已删除该262 MB可再生目录。主workload
60/60，physical、geometry和tier
事件有效，fallback、event failure和source-slot exchange均为0；正式first-root recall与rerecall都从
LRU的512/3,072提升到3,072/3,072，全trace连续prefix从16,896提升到24,576。request/token throughput为
2.988479 RPS/1,628.721 tok/s，较LRU均只下降0.5377%。正式区间134个SSD store job实际写467块，另有
1,749次intentional-skip occurrence；后者包含同一块的重复backing提交，不能冒充1,749个唯一块。

该run按退出码1停止，不能登记为正确候选：动态target `0024`由32块SSD promotion完整恢复，但输出与
GPU reference不一致。独立复核确认这不是pairwise slot/key错配：继承的`db48156`在同一root0上也稳定
出现cold `series...`、CPU-primary cached `string...`，而旧动态probe只抽中恰好稳定的root5/`0029`。
临时33792-byte per-layer FP8原生GPU→CPU→GPU DMA round-trip逐字节相等，差异块数为0。

真正的oracle漏洞是reference用截断的512-token prompt生产GPU snapshot，而正式CPU/SSD snapshot来自
完整513-token prompt；两者只共享缓存边界，不共享FP8 prefill producer形状。当前唯一同义修复把prime
改为完整513-token原prompt，仍要求reference真实GPU-local命中前512 tokens，并保持target/reference的
513-token prompt、512-token boundary和32-token输出完全一致。聚焦测试通过后只允许重跑一次原
`0ea1e21`固定命令；策略、模型、dtype、arrival、geometry和阈值均不改。若同producer reference仍不匹配，
才按数据面正确性失败退役候选；若匹配，则按原Fast阈值正式判定。

同义修复后的唯一Fast工件为
`/root/autodl-tmp/pairwise-last-copy-ssd-192-468b423/lru`，退出码0。60/60、output、physical、geometry和
tier资格均有效；target `0024`真实完成32块/512 tokens SSD promotion，与完整513-token同producer
GPU reference输出一致。fallback、event failure、parse error和source-slot exchange均为0。

正式first-root recall与rerecall均为3,072/3,072=100%，较LRU各增加2,560 tokens；全trace连续prefix为
24,576/24,576，较LRU 16,896增加7,680 tokens/+45.46%。request/token throughput为2.991875 RPS/
1,630.572 tok/s，较LRU均仅下降0.4247%，通过95% guardrail。TTFT/E2E P95为77.314/366.939 ms，较LRU
64.348/353.188 ms增加20.15%/3.89%，如实保留但不否决当前prefix优先的Fast。144个SSD terminal中实际
写467块、intentional skip为1,915次重复occurrence，resource skip为0；不得把occurrence当作唯一容量。

Candidate重复工件曾为
`/root/autodl-tmp/pairwise-last-copy-ssd-192-repeat-b2bfae8/lru`，退出码0；摘要与独立性能审计闭合后已删除
该262 MB可再生云端目录，最佳Fast与LRU边界工件继续保留。60/60、output、physical、
geometry和tier资格再次有效；target `0024`仍为32块SSD promotion并与同producer GPU reference一致。
两个first-root barrier、全phase及全trace prefix逐项保持100%，fallback、event failure、parse error、
resource skip和source-slot exchange仍为0；142个SSD terminal实际写467块，intentional skip为1,883次
重复occurrence。

重复的request/token throughput为2.985851 RPS/1,627.289 tok/s，较LRU均下降0.6252%，继续通过95%
guardrail。TTFT/E2E P95为115.890/402.760 ms，较LRU增加80.10%/14.04%；两次候选prefix完全稳定、
吞吐只下降0.42%–0.63%，但SSD load P95与TTFT尾延迟存在明显波动，后续容量结论必须同时报告该代价。
Candidate通过并保留。

`pairwise-physical-working-set-boundary.v1`已在同FP8/Qwen3-4B/3 RPS/160-192-224条件下完成。LRU 132
两次通过，recall/rerecall分别为66.67%/60.61%，138则为50.00%/55.80%且只因physical reuse失败，故
LRU离散边界已闭合为`[132 pass, 138 fail]`。pairwise 372通过，378又连续两次在两个barrier都达到100%；
378两次request/token throughput相对同点LRU分别保留98.49%和98.21%，60/60且same-producer output、
physical、geometry和tier有效，fallback、event failure、parse error及resource skip均为0。

378首轮TTFT mean/P95为158.08/283.49 ms，对应LRU为103.85/141.82 ms；E2E mean/P95为
499.29/643.36 ms，对应LRU为436.59/499.20 ms。该代价如实保留，但没有越过95%吞吐guardrail。由于378
仍通过且没有first failing，`capacity.json`正确记录pairwise `confirmed=false`、正式extension factor为N/A；
当前只能称为上述固定六root、等量独立pressure、双barrier、60%物理连续复用条件下的稳态有效可复用
prefix working-set扩展下界`>=378/132=2.8636x`，不能称为exact或单请求最大上下文。

先前把SSD 224当作候选唯一容量的静态预测错误。378每轮24次source-slot exchange全部成功，exchange
合计1,033 blocks；每次先把63个SSD incoming完整读入有界staging，再把无SSD副本的CPU victim写入即将
释放的source slots，随后exact CPU reserve把incoming放入CPU。staging不形成resident容量，真实可恢复
learn上限是CPU 192 + SSD 224 = 416 blocks；GPU在等量shift/reshift后已由native LRU换成pressure family，
不能计入barrier起点。完整GPU-load事件与逐请求reducer确认收益来自真实三级滚动换位，不需要新增探针或
production补丁。

当前唯一书面Go改为`pairwise-physical-working-set-boundary.v2`。现有capacity family、资源、模型、dtype、
arrival、60%门槛与输出资格全部不变，只新增相邻6-block点690与696：它们分别为115/116 blocks per root，
输入1841/1857 tokens加32 output仍低于2048；690需要414个可恢复blocks，容量上可行，696需要418而物理
上限只有416，必然失败。先各运行同点vanilla LRU throughput reference与pairwise 690；690通过后才运行
696 A/B，最后只重复pairwise 690并复用其reference，正常路径5次原生run。690失败则不跑696，只在
378--690内按6 blocks二分；696仍通过则立即停止并审计归因，不向上扫。

每个candidate点仍必须60/60、same-producer output、physical/geometry/tier有效，fallback、event failure、
parse error和resource skip为0，recall与rerecall分别达到60%，request/token throughput均至少保留同点LRU
的95%。高点LRU因没有实际复用target而output probe为N/A，只作为60/60同输入吞吐reference，不能作为
passing容量点。若690 pass、696仅因physical reuse fail且690重复通过，则pairwise边界为`[690,696]`，正式
扩展倍数为`690/132=5.2273x`；否则按实际相邻括号报告，不追加seed、rate或geometry。

`f09fd68`的690点已完成，目录为
`/root/autodl-tmp/pairwise-capacity-boundary-final-f09fd68`；696因690失败而未运行。690候选60/60、
same-producer output、physical geometry和tier事件有效，但recall/rerecall first-root都只有
3,680/11,040=33.33%，request throughput为2.27636 RPS，并出现4次
`promotion_fallback=cpu_allocation_unavailable`，因此完整容量合同失败，不能作为纯placement上界。
四次fallback都发生在前一个promotion仍占用CPU slots期间：后一请求需要102或115 blocks，当时只有77个
eligible victims；前一source-slot exchange在其后58--142 ms即成功完成，全部SSD I/O和exchange事件本身
均无失败。当前实现把该短暂资源竞争误判成永久容量不足并立即删除scan，污染了物理prefix与goodput。

当前唯一书面Go改为`promotion-transient-cpu-slot-retry-690.v1`。最小源码修复只在CPU reserve和exact
source-slot offer都不可用、且另一个promotion plan仍活跃时保留当前scan到下一scheduler周期；本轮已取得的
CPU ready pin必须先归还。已有plan完成、stall、request finish和shutdown生命周期继续负责释放；等待scan
不持slot、pin、SSD job或reserved key。没有active plan时仍按原路径立即fail-open，不新增线程、timer、
参数、通用队列或独立状态机。

聚焦生命周期测试通过后，只重跑一次原690 pairwise候选并继承同点LRU reference；模型、FP8、trace、
arrival、160/192/224 geometry、字节预算和命令其余部分不变。继续条件为4次allocation fallback降为0、
60/60及same-producer output继续有效、两个first-root barrier各至少60%，request/token throughput各至少
保留同点LRU的95%。任一失败即停止并按新证据审计，不运行696、不调参数；全部通过后再另写696/确认点Go。

`93821ce`的首次源码修复复跑目录为
`/root/autodl-tmp/pairwise-capacity-boundary-retry-93821ce`。60/60、same-producer output、physical geometry
和tier事件仍有效，candidate request/token throughput为2.33609 RPS/4,375.50 tok/s，较同点LRU的
2.32664 RPS/4,357.79 tok/s都提高0.41%；因此不存在相对LRU吞吐退化。但它仍低于3 RPS的2.85 goodput
门槛，两个barrier仍各为3,680/11,040=33.33%，allocation fallback只从4降到3，完整容量合同继续失败。

剩余竞态位于已有promotion plan释放之后：locked vLLM的CPU `prepare_load`已把真实source block
`ref_cnt`加一，GPU DMA完成后的`complete_load`才减回零；SAVER在两者之间释放plan是正确的，因为plan
自己的额外read pin必须归还，但只检查active plan会漏掉仍被DMA占用的CPU slots。allocator本身也只允许
`ref_cnt == 0`的block成为victim，因此primary原生block状态是唯一正确的临时占用authority。

当前唯一书面Go改为`promotion-inflight-cpu-slot-retry-690.v2`。只在CPU reserve和exact source-slot offer
都失败后，短路检查primary现有block中是否仍有`ref_cnt != 0`；若有则归还本轮ready pin并保留scan到下一
scheduler周期，否则保持原fail-open。该检查不进入正常成功热路径，不新增owner状态、timer、线程、队列、
参数或ref写入；attribution继续只做遥测，plan生命周期不变。29项聚焦生命周期测试通过后，只允许在新
commit上再运行一次原690 candidate命令并继承既有LRU690。继续门槛仍为fallback 0、两个barrier各至少
60%、same-producer output有效、相对LRU request/token throughput均至少95%，且绝对goodput至少2.85 RPS。
任一失败即停止该点并转入干净边界定位，不运行696、不再次修补或调参。

`2298162`的最终690复跑目录为
`/root/autodl-tmp/pairwise-capacity-boundary-retry2-2298162`。60/60、same-producer output和physical
geometry继续有效，allocation fallback降到1，但两个正式first-root barrier都只到
5,520/11,040=50%；candidate request/token throughput为2.23419 RPS/4,184.63 tok/s，仅保留同点LRU的
96.03%，且绝对goodput仍低于2.85 RPS。因此690严格No-Go，不再修补或重跑，也不运行696；它不是干净的
placement上界，当前正式service-qualified与pure-placement下界都仍为378。

唯一terminal failure发生在非first-root评分请求`0054`：115-block SSD source-slot exchange本身成功，
但157.0 ms后的CPU exact reserve因planned victims被并发读取而失败；rollback正确恢复source，没有错误
payload或部分CPU发布。该失败不造成正式50% barrier，但暴露了真实性能竞态。最小修复在exact reserve全或
全无失败后只尝试一次普通safe reserve；它只能选择当下`ref_cnt == 0`且已有SSD backing或可安全丢弃的
victim。成功则从现有有界staging发布incoming，原planned victims保留为CPU+SSD duplicate；再次失败则
丢弃新offer并走既有rollback，不等待、不递归exchange、不新增跨周期状态或参数。该修复不再用690验证，
只做聚焦事务测试并进入下一固定点。

当前唯一原生Go为`pairwise-physical-working-set-boundary-c576.v1`。选择576而非数值中点534，因为它是
六个96-block root，`2 × 96 = 192`恰好等于CPU容量，是两个并发root promotion不超配的最大结构点；
lower-tier 416 blocks相对60%门槛所需346 blocks仍有70-block余量。prompt固定为1,537 tokens加32 output，
模型、FP8、3 RPS、160/192/224 geometry、五phase、arrival和1-token suffix全部不变。

先运行一次同点vanilla LRU576作为吞吐reference；其60/60、输入与geometry无效则立即停止。随后只运行一次
pairwise576，不重复、不跑534/690/696。正式通过必须同时满足60/60、same-producer output、physical/
geometry/tier有效，fallback、event failure、parse error和resource skip全为0，全部实际source-slot
exchange terminal success；recall与rerecall分别至少5,536/9,216 tokens；request throughput至少
2.85 RPS，request/token throughput分别至少保留同点LRU的95%。全通过则可复用working-set下界推进到
`>=576/132=4.3636x`但仍不称exact；physical通过而绝对goodput失败只推进pure-placement下界，正式服务
下界仍为378；任一barrier在干净数据面下失败则形成非相邻`[378,576]` placement bracket；数据面再失败则
576不作为placement fail。

`78f8b5c`的C576目录为`/root/autodl-tmp/pairwise-capacity-c576-78f8b5c`。LRU与pairwise都为60/60、
commit clean、physical geometry和tier事件有效；LRU因六个first-root全部0复用而没有可用output target，
只作为同点吞吐reference。pairwise same-producer target由96-block/1,536-token SSD promotion完整恢复并与
GPU reference一致，fallback、event failure、parse error和resource skip均为0；16次source-slot exchange
全部走exact路径并成功，没有触发新safe retry。

pairwise recall与rerecall first-root都为6,144/9,216=66.67%，即每道barrier四个完整96-block root；因此
pure-placement有效可复用working-set下界从378推进到576，相对LRU132为`>=4.3636x`，仍因没有first failing
point而不称exact。pairwise request/token throughput为2.42943 RPS/3,811.78 tok/s，较同点LRU的
2.47033 RPS/3,875.96 tok/s下降1.66%，通过95%相对guardrail；但两者都低于2.85 RPS绝对goodput，故
3 RPS service-qualified下界仍为378，并形成非相邻服务观测括号`[378 pass, 576 fail]`。pairwise TTFT
mean/P95为616.90/1,011.19 ms，较LRU增加19.91%/14.91%；E2E mean/P95为915.15/1,305.22 ms，增加
12.88%/10.02%。这些是扩展working set的真实延迟代价，不能被物理命中汇总掩盖。

边界闭合后的组合方向固定为`last-copy + chain`：last-copy先确定性保护最后副本并从动作空间删除这些位置；
chain只排序剩余完整KV group的admission/victim/keep-demote-drop，不能反转intentional skip。在线反馈只取
实际selected->applied及clean finish；在线学习带来的跨workload适应性仍是组合策略的核心特色，pairwise容量
不得重复计作学习收益。zero-I/O terminal job压缩的收益上限仅约1.8%，继续延后到组合策略容量闭合之后。

静态审查发现旧production顺序不满足该组合语义：promotion在判断CPU victim是否已有可靠下层副本前先调用
chain排序，学习器因此能选择unsafe victim并决定source-slot offer。当前修复把allocator eligibility、deferred
backing安全分类和完整KV group闭合放在chain之前；只有oldest-64窗口内足以释放所需blocks的完整safe residual
才进入现有Evidence-Gated排序。safe residual不足时由原物理LRU前缀确定backing/source-slot动作，chain不排名
unsafe或partial group；`n>64`继续走全局LRU。SSD last-copy intentional skip、exact plan、allocator/ref、payload、
selected->applied及clean/abort反馈边界均不改，且没有新增状态、参数、I/O或阈值。

C576不能作为当前组合Fast：每个root为96 blocks，超过固定64-block candidate window，正式评分promotion会
hard-LRU。C378每root虽为63 blocks，但`63 <= 64`只解除硬阻断，不能证明运行时已有clean-committed Ghost证据、
足够的完整safe residual或实际selected->applied；而且最多只有1 block的额外选择。既有pairwise raw使用
`policy=lru`，其24次source-slot exchange只能证明确定性三级压力，不能预证明chain动作。此前写入的
`last-copy-chain-residual-c378.v1`因此在执行前由独立审计判为No-Go，未运行模型、没有学习收益数字。

`832da1f`曾实现`ghost-chain-survival-residual-frontier.v1`：promotion把本次释放所需的`n`个基础候选与固定
64-block terminal-safe residual合并后交给chain，CPU-only完整group只能通过existing source-slot exact transaction
demote，active backing、partial、ref/protected和not-ready group仍不可选。72项聚焦测试闭合后，按书面Go只运行
一次C576；工件为`/root/autodl-tmp/lastcopy-chain-c576-832da1f/chain`。

该次原生run为60/60，same-producer output、physical、geometry和tier有效，fallback、event failure、parse error
及resource skip全为0，16次source-slot exchange全部exact success。策略真实完成64个residual selected->applied，
但唯一residual exact动作发生在`0049`，即第二个评分barrier已经开始后的第二个first-root请求；它来不及改变recall、
reshift形成的下一道survivor集合。两个first-root barrier仍各为6,144/9,216，合计12,288，与pairwise完全相同，
低于预写12,800继续线。request/token throughput为2.40853 RPS/3,778.98 tok/s，较同点pairwise再下降0.86%；
TTFT/E2E P95为1,226.49/1,537.59 ms，也更差。

独立因果审计确认request-begin证据冻结、`(heat,-position)`排序、content/cohort身份、完整KV group、动作分类和
terminal反馈均无实现错误。失败来自当前capacity trace的六root对称phase切换：clean feedback天然晚于形成当前
barrier保留集合，学习器只能事后适应刚结束的family，无法预知下一次切回。因此本次提交精确退役832的residual
扩域、identity和专属计数，保留pairwise last-copy、通用source-slot事务、request-begin snapshot、`f3cf766`的
base-first安全顺序及原有Ghost/chain核心；C576继续只作为pairwise确定性placement下界，不计在线学习收益。

`tier-growing-recall`活跃语义和历史raw已重新闭合。当前Qwen canonical bundle位于
`/root/autodl-tmp/lastcopy-chain-tier-growing-2c7891f/workload/tier-growing-recall`，48请求、42条parent
edge、3 RPS及160/192/224 geometry有效，物化后的五phase完整工作集为137/335/352/508/557 blocks。
runner严格等待A6/B6所在`cpu-recall`全部terminal，才执行E/F压力，再以A7→A6、B7→B6继续增长revisit；
因此它具备capacity对称trace缺失的`clean feedback -> pressure -> scored revisit`因果窗口。

历史`1372485/910e3f0`的`+656`是原生物理token收益，不是逻辑replay：`cpu-recall`相对LRU为-144，后续
`recall`为+800，全phase净+656，真实CPU/SSD GPU load、output和physical qualification均有效。逐事件复核
又纠正了原因果解释：E/F turn02--06恰好每请求一次comparison和incoming rejection，首个overflow group
更冷后即截断整段新tail；该区间ranked victim为0。16个ranked victim全发生在A7/B7 external load完成之后，
不可能产生当次A7/B7收益，只可能影响后续tail。故不能直接复活旧236行EvidenceRankedStorePlan，也不能声称
当前victim-only chain已有pre-revisit动作。

当前唯一实现任务为first-overflow admission veto：保留last-copy、`f3cf766` base-first安全顺序、oldest-64
窗口和现有ordinary chain victim排序，只恢复request-snapshot-gated `(heat,-position)` priority。CPU没有free
slot时，只把base admission后的第一个完整新group与oldest-64内第一个allocator-eligible、完整且direct-safe
resident group比较；incoming严格更冷才截断本次新tail，否则完全走现有路径。它不选择或暂存victim、不扩大
窗口、不扫描resident全集、不创建Ghost，不新增参数、I/O、状态机或阈值。SSD last-copy veto和source-slot
transaction继续先决定其已有确定答案的动作。

唯一原生Go为`last-copy-chain-first-overflow-veto-tier-growing.v1`。同一新commit下先运行一次
`policy=lru + ssd-last-copy-admission`，再运行一次`policy=chain + ssd-last-copy-admission`；不能继承未启用
last-copy的旧LRU。两侧使用上述同一bundle、Qwen3-4B、FP8/Triton、3 RPS、GPU/CPU/SSD 160/192/224、
CPU/SSD固定字节预算、`max-model-len=2048`、32 output和相同arrival。LRU输入、geometry或资格无效即停止。

候选必须48/48、same-producer output、physical和tier有效，fallback、event failure、parse error及resource
skip全为0；E/F turn02--06应各形成一次first-overflow comparison/veto且`cpu-recall`前不得提前veto。主要
指标为`cpu-recall+recall`连续prefix和全phase连续prefix都严格高于同点last-copy LRU；request/token
throughput均至少保留LRU的95%，request throughput同时至少2.85 RPS。逐phase、TTFT/E2E和资源完整报告但
不单独否决。任一条件失败即退役该veto，不关闭ordinary ranking挽救、不调priority、64窗口、Ghost阈值、
rate、capacity、seed或geometry，也不外推capacity；通过后才重复一次chain并另定容量验证。

`ae9e7d7`首次A/B在LRU后按正确性门禁停止，chain未启动。LRU主workload为48/48，动态target B09的正式
cached boundary为1,088 tokens，输出与完整1,600-token GPU reference一致；但当前probe用完整B09先prime，
vLLM reference按`prompt_length - 1`上限命中1,584 tokens，因此只有
`gpu_reference_cache_boundary_mismatch`使output qualification无效。这是测量oracle没有为增长链构造同一
producer、同一boundary的恢复对照，不是策略或正式请求失败；原始工件保留在
`/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-ae9e7d7/lru`，不得原命令重跑或放宽边界检查。

当前唯一源码修复Go为`growing-cold-producer-output-isolation.v1`。保持主B09的正式物理source与完整prompt
GPU文本对照；仅在二者text、prompt和output shape一致而cached boundary不同时，沿B09的parent链固定回溯
到同family冷producer B01。性能指标冻结后清空GPU APC，无salt完整重放B01，必须真实完成CPU/SSD到GPU
load；随后以唯一salt对完整B01做cold prime和GPU-only reference。两边prompt、output、text和560-token
boundary必须完全一致，reference不得使用外部tier。该代表性恢复闭合后才能消除主probe的boundary mismatch；
主B09自身的真实复用source资格仍保留。若B01已无lower-tier副本则直接资格失败，不动态换root、不重试、不改
workload、policy或数据面。聚焦测试通过后提交推送，只允许重跑一次LRU；LRU全部资格有效后runner才自动进入
原chain固定点，其余Fast门槛保持不变。

`47d7595`按上述Go完成唯一LRU复跑，48个主请求完成且主B09仍为1,088-token `cpu_primary`真实恢复、
完整1,600-token GPU reference文本一致；chain继续未启动。冷producer回溯正确找到B01，external真实从
`cpu_primary`恢复576 tokens，唯一salt prime为cold且无外部source，GPU reference也无外部source；但B01
本身恰好是36个完整block，external connector能加载全部576 tokens，而vLLM GPU APC对576-token prompt受
`prompt_length - 1`限制只能命中560。两边输出在末尾稳定为`identifier or hash`与`hash or identifier`，故
新isolation正确保持无效。这是冷producer方案少了continuation token的可修复测量构造错误，不是数据面损坏。

最后一次测量source修复Go固定使用B01沿B09 parent路径的直接child B02真实第577个token：无salt external和
GPU reference都使用`B01完整576 tokens + 1 token`的577-token prompt，预期并必须同为576-token cached
boundary；唯一salt prime仍使用完整576-token B01 cold prefill且只生成1 token。这样CPU/SSD与GPU的576个
KV pages都由同shape B01 producer生成，两侧再执行相同577-token continuation和32-token output。其余source、
文本和shape资格不变。聚焦测试通过后允许最后一次原LRU命令复跑；若仍失败，不换root/token、不再修补或重跑，
chain保持未运行并停止该Fast。若LRU闭合，才自动进入原chain固定点。

`b782e3d`同commit Fast A/B已完成并通过，工件为
`/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-b782e3d`。两侧均48/48、commit clean、
Qwen3-4B/FP8/Triton/3 RPS/160-192-224 geometry与字节预算一致；output、cold-root 577-token
same-producer isolation、physical和tier资格全部有效，fallback、event failure、parse error及resource skip
均为0。B01 external与GPU reference都在576-token boundary得到相同577-token prompt和32-token输出，前者
真实来源为`cpu_primary`，prime cold且prime/reference无外部source。

chain相对last-copy LRU的`cpu-recall/recall`连续prefix为`1,920/6,992`对`1,920/6,272`，正式score
增加720 tokens；全trace为38,400对37,056，增加1,344 tokens/+3.35 pp。额外624来自`cpu-spill`，
`gpu-fit/ssd-spill`不变；GPU-local总量不变，completed external `cpu_primary`从4,032增至5,376 tokens，
因此收益来自真实跨层GPU load，不是pairwise基座重复计分。request/token throughput为2.957609 RPS/
3,117.320 tok/s，相对LRU 2.964602/3,124.690均只下降0.2359%，且绝对goodput高于2.85 RPS。

metrics freeze前共有16次`chain_admission_veto`：`cpu-recall`前为0；E/F turn01各1次，turn02--06每个请求
恰好1次comparison和1次incoming rejection；recall的A/B turn08--09各1次。probe另有4次事件且已排除在
正式指标之外。TTFT/E2E P95为113.651/417.278 ms，较LRU增加12.77%/4.21%；GPU峰值不变，RSS增加3.13%，
写字节增加21.77%，均如实保留。该单次Fast证明last-copy基座之上的chain在线动作有正物理收益，但不能
冒充容量倍数或Release结论，也不把pairwise的确定性收益算入学习收益。

当前唯一原生Go为同commit Candidate repeat：只复用上述只读LRU目录，以完全相同模型、trace、arrival、
FP8、geometry、字节预算和native参数再运行一次chain；LRU不得重跑。重复必须继续48/48、全部资格有效、
fallback/event failure/parse error/resource skip为0，`cpu-recall+recall`和全trace连续prefix都严格高于
LRU，request/token throughput均至少保留LRU的95%且request throughput至少2.85 RPS。实际veto仍必须在
cpu-recall前为0并覆盖E/F turn02--06。任一失败即停止并退役first-overflow veto，不调priority、窗口、
阈值、rate、capacity、seed或geometry；全部通过才保留组合并另写适应性heldout或容量验证Go。

同commit chain-only Candidate repeat工件为
`/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-repeat-b782e3d`，复用上述LRU且再次通过。48/48、
output/same-producer isolation/physical/tier全部有效，fallback、event failure、parse error及resource skip仍为0；
`cpu-recall/recall`仍为1,920/6,992，全trace仍为38,400，external仍为5,376 tokens，三项相对LRU收益
精确保持`0/+720/+1,344`。metrics freeze前仍为16次veto，E/F turn02--06仍恰好10次。

repeat request/token throughput为2.952772 RPS/3,112.222 tok/s，较LRU均下降0.3990%，继续通过95%与
2.85 RPS门槛；TTFT/E2E P95为116.338/412.290 ms，较LRU增加15.43%/2.97%，GPU峰值不变，RSS增加
1.58%，写字节增加21.77%。两次candidate物理prefix与动作完全稳定，吞吐下降0.24%--0.40%；
`last-copy + chain first-overflow veto`作为当前组合Candidate保留。下一步只从现有canonical场景中静态选择
一个具备`clean feedback -> pressure -> scored revisit`的独立适应性heldout；动作密度与时序未预证明前不跑
模型，capacity对称trace继续只作为pairwise确定性placement证据。

独立静态筛选确认当时的其它canonical实例不能直接继承为该组合的同geometry heldout。旧版`conversation-
growing-recall`与`gradual-drift`最大prompt约3,648/3,008 tokens；`agent-branching-recall`约2,080 tokens且scored
retry间没有terminal barrier；`hot-cold-scan`没有feedback-pressure-revisit窗口。旧heldout bundle还使用727
GPU blocks、1/2 GiB CPU/SSD及4,096 max length，均不能继承baseline。后文冻结的conversation实例属于候选产生后
明确披露的prospective diagnostic，不追溯冒充这一轮缺失的预存heldout。

当前只读任务转回尚未产生动作的GPU APC residual：审查在同一已闭合tier-growing窗口中，能否在A/B clean
feedback后对E/F冷pressure做GPU admission bypass或victim选择，使chain只处理last-copy没有确定答案且已有
可靠下层副本的完整group；必须先证明hook时序、证据可用性和非零动作，并与已退役GPU候选区分。审查Go前
不实现、不跑模型、不新增trace、参数或状态机。

GPU APC residual审查结论为No-Go，不实现也不跑shadow。现有`admit()`在vLLM已经完成GPU slot分配和native
victim eviction之后才调用；返回false只是不发布APC hash，不能回收本次slot或保住已被E/F挤出的A/B，物理
收益上限为0。victim hook虽能在理论上补回scored recall尚缺的最多67 blocks/1,072 tokens，但它仍是已退役
Stage F/Q的oldest-64替换动作；当前E/F新块尚未进入free queue且热A/B与可替换冷块通常不在同窗，clean
feedback没有创造新的victim可达性。不得以passthrough shadow重复证明该动作仍为0，也不复活旧GPU hook。

组合候选现有主要代价转为写字节增加21.77%及TTFT P95增加12.8%--15.4%。当前只读审查先前延后的
zero-I/O terminal job收敛：只判断all-intentional-skip/zero-payload deferred backing是否仍创建queue/future/
worker和等待；若可在不改变last-copy decision、catalog、ref、owner、payload或学习反馈的情况下直接terminal，
才写单点Go。审查前不实现、不新增参数、状态或防御门禁。

zero-I/O terminal审查同样为No-Go，不实现、不跑模型。含probe的LRU `ssd_store_complete`为1,016次，其中
990次all-intentional-skip/zero-payload；chain为106/83次，metrics freeze前总job分别为945/102。
all-skip只创建已经完成的Future、SSD与manager两个job记录，并在下一scheduler poll释放CPU read ref和记录
terminal；它不进入executor/worker，不构造payload/header、不发布catalog且没有SSD I/O或阻塞等待。chain
no-op比LRU少约90%，却仍有TTFT相对代价，因此该路径既不能解释写字节增加21.77%，也不能解释相对延迟；
按旧1.8%上限随job数外推，chain单侧收益约0.15%，低于可靠单次测量。共享优化还会优先加速no-op多约12倍的
LRU并扩大相对差距，故不为它增加direct-terminal分支或模型run。

下一结构审查只追踪真实payload成本：正式区间chain相对LRU多82个CPU store blocks、16个SSD store blocks，
同时多84个/1,344 tokens真实external GPU load。先判断这些额外写入是否正是形成后续收益所需的survivor，或
是否存在不影响38,400 prefix与16次在线动作的重复驻留/无用backing；因果未闭合前不实现、不跑模型。

真实payload因果审查也为No-Go，不增加未来访问驱动的store skip。82个额外CPU-store occurrence中57个随后
在主run成为成功external source，25个到主run结束未再读；前者形成C/D深尾与A/B recall的真实CPU resident
survivor。写入当时没有可观测future-read信号区分这两类，统一削写会同时删除已兑现收益的57块。额外16个
SSD-store blocks都位于A06/B06 `cpu-recall` backing区间，而新增1,344 external tokens全来自`cpu_primary`；
现有跨进程opaque key证据不能安全归因其中哪块后续必要，因此不反推oracle、不新增阈值或状态。可行动的在线
边界继续是现有request-snapshot `(heat, position)`对完整冷tail的first-overflow拒绝。

当前组合Candidate与可复核收益已闭合，下一有效扩展必须先解决独立heldout的geometry与terminal barrier
缺口，或出现新的可观测三级动作空间；在此之前不继续微调策略、不重复tier-growing、不运行无效heldout。

组合架构继续固定为`last-copy -> chain residual`：last-copy先执行已经闭合的最后副本保护和exact
source-slot迁移，chain只在这些确定动作之外处理仍有歧义的完整KV group。学习器不得反转intentional skip、
allocator/ref约束或未完成事务；但在线Ghost反馈与跨workload自适应仍是组合策略的核心特色，不能因确定性
placement已经取得容量收益而删除。pairwise容量与chain在线收益继续分别归因，不重复计分。

现有`conversation-growing-recall`已冻结为一次prospective因果diagnostic，而非预先有效的heldout性能点：
同一A/B交错增长、C独立干扰、A/B暂停后续接语义使用96-block root、4-block增长、A/B learn各7轮、C shift
8轮、A/B recall各1轮和1-token非完整块suffix，共24请求；固定Qwen3-4B、FP8/Triton、3 RPS、GPU/CPU/SSD
160/192/224、`max-model-len=2048`和32 output。完整块工作集必须为learn/shift/recall `240/364/372`，
最长prompt必须1,985 tokens，独立root不能共享完整块LCP。该设计不依赖suffix制造tier crossing。

首次Qwen物化暴露并修复了一个通用parent-chain缺陷：任意拟合出的1-token suffix以`Requ`词片段结束时，
C5文本虽仍是C6文本前缀，Qwen BPE却在追加extension后重分词末尾，使token LCP少16 tokens，工作集错误变成
`240/365/373`。显式1-token suffix不再使用拟合词片段，只在换行与` |`两个固定候选中选择正好增加1 token
且不改写已有prefix token IDs的边界；云端静态探针已确认后者在全部21条parent edge追加下一段时保留完整token
前缀。必须在新commit重新物化并恢复`240/364/372`后才允许下述diagnostic。

独立终审确认容量算术不能单独证明在线动作：deferred backing允许A3--A7的CPU overflow因没有direct-safe
victim而不产生actual eviction，phase barrier也不保证后台backing已闭合。因此当前唯一原生Go只是同一新commit
的一次chain diagnostic，不运行LRU、不作性能结论。C1 begin之前必须按真实事件同时闭合：至少一次CPU
selected->applied eviction；随后A/B完整group Ghost recall并clean commit；C1 request snapshot takeover active；
以及C1 oldest-64内存在完整direct-safe reference并实际产生first-overflow comparison/veto。任一项缺失立即退役
该diagnostic，不重跑、不改root、extension、turn、suffix、rate、capacity、threshold或geometry。

`7de7881`的唯一chain diagnostic工件为`/root/autodl-tmp/conversation-causal-7de7881/chain-diagnostic`。
24/24，physical与tier有效，recall两请求都完成真实CPU+SSD到GPU恢复；输出资格仍保留invalid，因为runner把
1537-token cold-root prompt总长误当作APC边界。原始external与GPU reference实际都命中1536 tokens且prompt、
output和text一致，正确完整块边界应为`floor(1537/16)*16=1536`。源码现按root的block size向下取整该期望，
不追溯改写旧工件，也不为测量修复重跑本diagnostic；四项在线因果事件仍以原raw独立审计为准。

Luna独立raw终审将该diagnostic严格判为No-Go，不进入prospective A/B。C1在
`1786407250183446651 ns`确实记录一次`chain_admission_veto`，拒绝64 blocks/64 groups；按生产路径语义，
这证明C1 request-snapshot takeover active，且oldest-64内存在完整direct-safe reference，故四项中的第3、4项
通过。C1前另有7次A/B veto、7次CPU store complete/204 blocks和10次SSD store terminal，event failure、
parse error及resource skip均为0。

但工件没有导出exact CPU selected->applied eviction closure、Ghost recall或clean-finish policy summary；32次
`promotion_exchange_shadow`又全部是`backing_shortage`且`exchangeable_complete_blocks=0`。A8/B8随后分别完成
104/100 blocks真实external load也不能替代Ghost证据。因此预写第1、2项只能为N/A，不能从C1 veto反推为完整
因果工件。该点到此退役：不补遥测、不重跑、不改整数，也不运行LRU/chain性能A/B。tier-growing上已重复的
`+1,344`物理prefix在线收益仍是当前chain特色证据，last-copy容量与chain适应性继续分开陈述。

比赛对齐与C576工件审计把当前最高价值缺口固定为576-block工作集的服务吞吐：pairwise为2.42943 RPS，
同点LRU也只有2.47033 RPS，分别距2.85约14.76%/13.32%。pairwise相对LRU少计算18,384 prompt tokens、
多完成18,384 external tokens，但SSD load从7 jobs/387 blocks/470.8 MB增加到16/1,536/1.869 GB，累计load
latency从1.115 s增至4.589 s；dispatch lag反而更低。因此绝对缺口主要是共享冷计算/模型饱和，策略特有
1.66%损失才来自promotion，不能靠chain排序、GPU hook或placement微调补成2.85。

当前唯一便宜profiling Go为source-slot victim rewrite microbench，不改源码、不跑模型。固定FP8物理页
1,216,512 bytes、96 blocks、8 MiB stripe形成16个不重叠writes，对比production同shape的单线程串行与4路
并行pwritev；同一云端NVMe交替运行7次，bytes与stripe形状相同。96-block median必须至少降低3 ms
且10%才允许实现并行rewrite，否则该结构方向立即No-Go。即使microbench通过，也只能先证明平均迁移延迟
动作，不得宣称能补足C576约17%的端到端服务差距；实现后仍须保持source-slot placement与物理prefix不变。

该profiling在同一云端NVMe通过：串行7次median为85.602 ms，4路并行为36.370 ms，减少49.233 ms/
57.51%。因此只允许把source-slot incoming read成功后的victim stripes批量提交给现有有界SSD executor；整批
队列空间不足时保持现有串行rewrite。实现不新增pool、参数、状态、I/O或遥测，failure后仍完整恢复source，
全部rewrite成功后才提交catalog。该动作是SSD victim rewrite，不是`4766c4c`已经退役的terminal
staging-to-CPU并行publication copy。初版同池同步等待已在模型run前被双exchange审计复现并删除；当前实现
用异步二阶段continuation释放read worker，2-worker/2-exchange回归及SSD/manager聚焦测试65项通过。

唯一模型Fast继承并且只读使用C576旧pairwise baseline及其原trace，不重跑LRU或serial pairwise。candidate
必须同Qwen3-4B、FP8/Triton、3 RPS、160/192/224、相同CPU/SSD字节预算与完整argv；60/60、output、physical、
tier有效，fallback/event failure/resource skip为0，16次source-slot exchange及recall/rerecall各6,144/9,216
必须完全保持。主要指标为source-slot terminal wall或request/token throughput至少一项严格改善，另一项不得
退化超过1%；任一placement/prefix变化或无正收益即退役，不增加worker、stripe、rate、capacity或重复run。

`5c7f0a5`的唯一C576 Fast工件为
`/root/autodl-tmp/source-slot-rewrite-c576-5c7f0a5/pairwise`。candidate与继承baseline均60/60，output、
physical、tier和geometry有效，fallback、event failure、parse error及resource skip均为0；16次external load
完整恢复1,536 blocks，recall/rerecall first-root都精确保持6,144/9,216，逐请求物理prefix/source逐项相同。
request/token throughput从2.429435 RPS/3,811.783 tok/s升至2.463218/3,864.789，均为+1.3906%；运行时间
从24.6971 s降至24.3584 s。

完整source-slot SSD job的16个`ssd_load_complete.latency_s` P50从265.535 ms降至152.883 ms，线性插值
P95从357.748 ms降至176.680 ms；post-load `ssd_load_complete -> promotion_source_slot_exchange` terminal
wall P50从11.284 ms降至10.770 ms，但P95因0031与0055两个约19.5 ms离群点从13.256 ms升至19.542 ms。
因此该Fast按预写的throughput与median条件保留，但不得宣称全面tail-latency改善，也仍未通过2.85 RPS或
TTFT/E2E SLO，不能据此提高服务合格容量边界。

瞬态动作构成从1,242 source-slot rewrite blocks变为1,204，direct-safe从294增至332；required/actual eviction
仍均为1,536，最终跨barrier保留集合与全部物理prefix不变。累计CPU/SSD store-path overlap 262->268只是
曾经经过两层的key集合，不是最终resident snapshot；SSD actual store blocks从300增至370，作为I/O代价保留。
进程平均CPU cores从1.432升至1.575，RSS peak降低0.55%，process write bytes降低27.11%。本点不重复、不扫参。

下一唯一任务回到`last-copy -> chain residual`组合：先只读证明last-copy intentional skip与exact source-slot
动作在chain之前已经终结，列出学习器真正仍可行动的完整group及其feedback发生在后续评分压力之前的固定场景。
容量对称barrier不再承担chain学习验证；没有非零residual selected->applied密度与既有同点baseline时不改代码、
不跑模型。在线Ghost/chain适应性必须保留，但不得反转last-copy已经验证的确定性收益。

该静态审计已闭合且无需新策略实现。SSD intentional skip在tier内部完整group规划后直接终结，chain无入口；
promotion source-slot先按oldest-64、backing safety和完整group生成exact offer，terminal exact reserve绕过chain，
只有exact状态因并发失效后的一次ordinary safe retry属于residual；GPU production hook仍为`None`。ordinary CPU
路径先过滤allocator/ref/protected和backing safety，chain只对剩余direct-safe完整group做first-overflow veto或
oldest-64 victim排序。exact last-copy eviction登记Ghost只观测真实applied动作，request-begin冻结证据保证它
不能反转当前事务。

现有`tier-growing-recall`仍是唯一闭合的在线因果点：A/B cpu-recall clean terminal先于E/F pressure，后者又
先于A/B scored revisit；两次`b782e3d` candidate均稳定取得score +720、全trace +1,344 tokens。正式freeze的
16次veto在cpu-recall前为0；takeover前提在代码上至少蕴含一次更早的exact selected->applied eviction、Ghost
recall和clean commit，但raw没有单独持久化三者精确数量，因此不得补写数值或为此增加遥测/重跑。

source-slot并行rewrite实际触及上述历史chain的2次/41 blocks，历史同点last-copy LRU触及0次。因此唯一受影响
路径资格Go为在当前commit只运行一次chain，继承且不重跑
`/root/autodl-tmp/lastcopy-chain-first-overflow-tier-growing-b782e3d/lru`。模型、trace、arrival、FP8/Triton、
160/192/224 geometry、CPU/SSD字节预算和全部native参数必须相同；48/48、same-producer output、physical、tier
有效，fallback/event failure/parse error/resource skip为0，`cpu-recall/recall=1,920/6,992`、全trace38,400
tokens及正式16次veto必须保持。request throughput至少2.85 RPS，request/token throughput均不得低于
继承LRU的95%。
失败只允许修一次明确的数据面同义错误，不调策略、worker、stripe、rate、capacity、seed或geometry。

`cefe897`的唯一受影响路径回归工件为
`/root/autodl-tmp/lastcopy-chain-source-rewrite-tier-growing-cefe897/chain`，全部条件通过。48/48、
same-producer output、physical、tier和geometry有效，fallback、event failure、parse error及resource skip为0；
`cpu-recall/recall=1,920/6,992`、全trace38,400，继续相对继承LRU精确增加`0/+720/+1,344` tokens。
正式freeze仍为16次veto，raw连同输出probe为20次；2次/41 blocks source-slot exchange全部成功且动作数不变。

当前chain request/token throughput为2.950094 RPS/3,109.399 tok/s，较继承LRU均为-0.4894%，高于2.85
且远高于95%门槛；较旧chain为-0.2541%，不宣称本点吞吐改善。TTFT/E2E P95为123.096/424.582 ms，
较LRU增加22.14%/6.04%，继续作为组合的tail-latency代价。至此当前代码上的`last-copy + chain residual +
parallel source-slot rewrite`组合资格闭合，不重复模型、不增加遥测或调参；在线学习特色及其可重复物理收益保留。

当前容量目录保留`/root/autodl-tmp/pairwise-capacity-boundary-a6ce88b`中的LRU132通过、138失败、同点378
LRU reference、pairwise378最佳点和`capacity.json`，保留C576完整A/B与最终C690失败；首次修复C690 raw及
原始C690 candidate已在摘要闭合后删除。Git历史与本状态保留其余结论。

后续在线策略的集成层次固定为`last-copy deterministic base -> chain residual learning`。last-copy先终结
已有完整证据的keep/demote/drop、intentional skip和exact source-slot事务；chain只能在这些规则没有确定
答案的完整group剩余动作中排序或准入，不能反转已经验证的结构收益。真实selected->applied terminal closure
及后续clean recall仍可反馈给chain，使学习器在有因果间隔的recurrent/growing流量上持续适应。在线学习是
比赛方案的核心特色，不因确定性基础规则通过而删除；相反，确定性规则缩小并净化学习动作空间，chain负责
静态规则无法预知的租户、链增长和热点变化。

比赛指标复核同时确认：现有capacity family的`value`是六个learn root的合计可复用blocks，另有六个
独立shift root施压；`132/138/378/C576`只能称为跨请求可复用prefix working-set证据，不能称为单请求
最大上下文或正式“有效上下文长度扩展倍数”。当前正式该指标仍为N/A。只删除native runner中
`max_model_len <= gpu_blocks * block_size`检查也不能构成修复：锁定vLLM的full-attention `allocate_slots`
仍要求活跃request全部KV槽位可分配，空间不足时会preempt、释放整条request并把computed tokens归零；现有
connector只恢复已完成请求的prefix，不提供attention执行中的active-KV分页。因此160 GPU blocks上直接构造
576/640-block单session阶梯不会验证三级迁移，只会命中allocator上限。正式单请求扩展必须先有独立的
active-request GPU KV paging/layerwise attention数据面；在此前不得用修改runner门禁或多root求和制造倍率。

下一唯一结构冲刺为`tier-backed-active-kv-streaming-attention`的无模型单层证伪，不直接改scheduler或跑
160->640。它不同于已退役的layerwise HND prefix-copy：固定复用当前FP8/Triton 3D attention已有的
segment accumulator/max/expsum和最终softmax reduce，让同一层的lower-tier KV分块进入有界GPU scratch，
而不是把完整prefix恢复成GPU APC。Qwen3固定shape为32 query heads、8 KV heads、head dim 128、36 layers、
block size 16；逻辑上下文256 blocks/4,096 tokens。相同GPU KV字节预算160 blocks必须包含scratch，故候选
布局为96 hot resident + 64 scratch + 160 CPU source，CPU source按64/64/32 blocks处理，不能写成160
resident外加scratch。全256 GPU reference只提供相同FP8 payload的数值与速度上界，不冒充同预算baseline。

该microbench只允许一次云端固定点：逐token-head FP8 payload/scales相同，candidate最终输出相对全GPU
reference的max/mean absolute error分别不超过`2e-2/2e-3`；GPU KV resident+scratch不得超过160-block
物理页字节，H2D payload必须精确对应160个external blocks；candidate单层copy+attention+reduce P50不得
超过3 ms。通过才允许设计live logical/nonresident页表与scheduler/model-runner最小切口，并把256 blocks
登记为1.6x active-context原型目标；任一条件失败立即No-Go，不换dtype/backend、chunk、block count或模型。
即使通过，也不得直接宣称模型级有效上下文收益，正式原生仍需同FP8、同总GPU/CPU/SSD字节预算和输出闭合。

唯一云端microbench已在clean `13c39fa`、RTX 4090、锁定vLLM 0.23.0上通过，结果为
`/root/autodl-tmp/active-kv-streaming-microbench-13c39fa.json`。相同逐token-head FP8 payload下，candidate
相对全GPU reference的max/mean absolute error为`4.8828125e-4/3.4484e-5`；candidate单层P50/P95为
`1.1683/1.2688 ms`，全GPU速度上界为`0.2295/0.2376 ms`。candidate每层H2D 5,406,720 bytes，按36层
等价为每decode token 194,641,920 bytes；96 hot + 64 scratch每层5,406,720 bytes，36层等价
194,641,920 bytes，精确闭合160个正式FP8逻辑页预算。物理copy使用分离的FP8 data与FP32 scales，字节和
数值语义等价但未冒充vLLM inline raw page。

因此书面Go进入active-KV最小架构与本地实现：live external logical blocks在vLLM request block table中用
既有null block保持位置但不绑定GPU APC slot；SAVER CPU primary继续拥有并pin其native inline FP8页，
attention层只消费resident suffix与64-block tier scratch。Triton先对每个external chunk执行所有query均可见的
`past-only` partial，再对resident suffix和当前prefill chunk执行原生local-causal partial，最终以现有
accumulator/max/expsum稳定归并。第一步必须先让`q_len>1`相对dense FP8 oracle数值闭合，并用未来KV扰动
确认早期query没有causal泄漏；此前不得接scheduler或启动模型。

该第一步已本地闭合：锁定Triton kernel的默认关闭参数新增`past_only`/
`defer_segment_reduce`，external shard对所有query可见，local partial仍用原生causal mask，最后使用
现有segment reducer归并。Qwen FP8_PER_TOKEN_HEAD的`q_len=16/1`两个CUDA用例均通过；相对
dense的max absolute error均为`4.8828125e-4`，mean absolute error分别为`3.4944e-5/
3.1095e-5`，严格满足`2e-2/2e-3`门槛。对future local KV的扰动保持前8个query逐位不变，
证明未把未来local token泄漏给早期query。独立终审未发现kernel P0/P1；原测试过宽的
relative-tolerance已改为直接检查上述max/mean绝对误差，未增加测试矩阵。

模型Fast采用真实canonical parent chain而非人工snapshot。candidate与LRU都固定同一个160页
vLLM cross-layer GPU KV tensor；candidate由vLLM allocator从其中保留64个physical block ID作跨36层
scratch，剩余96页中1页是公共null block、95页可存hot data。不另建GPU pool，不把96+64
误写成额外容量；LRU同样使用160页但scratch为0。
长trace固定为`root80 -> middle160 -> target250`个完整prefix blocks，每条再加1-token tail和32 output；
三条active长度分别83/163/253 blocks，external CPU prefix为0/80/160，hot部分最大93，CPU source不超过
现有192容量且固定点实际只用160。target prompt为4,001 tokens，其中parent已完成、可从CPU
连续复用的prefix为2,560 tokens，新墑本地prefill为1,440 tokens；4,000是target的总完整prompt
prefix边界，不冒充可复用命中。
vanilla LRU160在middle应因只有159个data slots而失败；GPU254全驻留同trace只作target输出oracle，不是
同预算性能baseline。

共同边界吞吐A/B固定为`root80 -> child156`，child含tail与32 output后的active长度为159 blocks，LRU160与
candidate 96+64均能完成；candidate request/token throughput都必须至少为LRU的95%。长点通过才可登记
`253/159 = 1.5912x` active-context扩展。active逐层重复搬运不能进入普通physical-prefix hit counter，只在
整个请求真实完成后单独汇总logical source blocks、covered positions、completed layers和H2D bytes。失败只修
一次明确同义接线错误，不调chunk、geometry、dtype、backend或模型。

本地生产接线现已闭合到可运行Fast的最小范围。锁定vLLM补丁在同一160页cross-layer tensor内由allocator
永久持有1个null页和64个scratch页，GPU APC实际hot容量为95页；usage分母也只统计这95页。active request
独占batch并强制eager，external逻辑位置使用null占位且不申请GPU slot，CPU primary在request生命周期内只pin
一次。每层按64-block chunk把HND inline FP8 data与scale搬到正式scratch ID，依次生成external past-only
partial、local causal partial及4-slot reduce；单次forward创建一个约91.47 MiB workspace并由36层共享，层热路径
不再分配partial tensor。

独立终审发现并修复了两个模型前阻断：active HND状态原先初始化在不会被uniform cross-layer布局调用的注册路径，
现移到真实`register_cross_layers_kv_cache`；clean request最后一个forward的worker telemetry原先晚于finish到达，
现沿用同一个terminal dict，在同step metadata合并为精确层数/字节后才发布唯一success并删除状态，abort的晚到
metadata直接丢弃。active integration、Triton streaming、canonical runner与workload语义组合测试现为72项通过；
组合vLLM补丁可直接应用于官方v0.23.0源码，默认inactive路径未发现语义回归。该结论仍只是本地功能资格，未运行模型。

输出oracle同时改为真实parent-boundary producer：inactive的LRU/GPU oracle先prime目标的parent request，再对完整
target生成GPU-local reference，因此boundary/long的reference边界分别为1,280/2,560 tokens；active candidate
必须从已完成oracle工件继承同一target，不能prime超出95页hot容量自我作证。active streamed tokens从API cached
中扣除并只记入独立terminal摘要，不进入GPU-local、CPU/SSD external或continuous-prefix分子。云端Qwen物化已闭合：
boundary的prompt长度为1,281/2,497、parent LCP为1,281，long为1,281/2,561/4,001、相邻parent LCP为
1,281/2,561，arrival均为3 RPS。

clean `77bf76b`上的首次boundary LRU工件为
`/root/autodl-tmp/active-kv-streaming-77bf76b/boundary-lru`：2/2成功，输出与1,280-token parent-boundary
GPU reference一致，physical为1,280/1,280，request/token throughput为1.364611 RPS/2,621.417 tok/s。
同commit首次active工件`/root/autodl-tmp/active-kv-streaming-77bf76b/boundary-active`虽2/2完成，但只获得
1,024/1,280 cached tokens，输出不一致且没有有效terminal摘要，因此严格无效；其1.341024 RPS/2,576.107 tok/s
不得解释为性能结果。

该失败已定位为两个相互独立的真实接线错误。runner原先把所有原生点硬编码为`adaptive` admission，deferred
probation只发布root80的前64 blocks，确定地产生1,024-token child source；active固定点现显式要求`all`，公平LRU
也使用同一值。锁定Triton的FP8 scale view又错误地把cross-layer HND layer slice当作连续NHD，丢失
`storage_offset`及真实block/token/head/KV-half stride；现直接从layer view的真实offset和stride构造K/V scale，
不改变dtype、payload或geometry。新增聚焦测试闭合三层HND的K/V scale隔离、root80全量admission与child plan80，及
metadata bind后36层两chunk真实worker生命周期。active integration、Triton streaming与canonical runner共64项
通过；组合补丁可从官方vLLM 0.23.0 clean tree应用。

`c8fa508`修正后的公平LRU工件为
`/root/autodl-tmp/active-kv-streaming-c8fa508/boundary-lru-all`：2/2、同边界输出和GPU-local
1,280/1,280均有效，request/token throughput为1.374856 RPS/2,641.099 tok/s。它固定显式`all`并替代旧
adaptive LRU，后续active接线修复不改变inactive LRU路径，故该baseline只读继承、不重复。

同commit的`boundary-active-all`实际从CPU匹配了1,280 external tokens，但输出仍不一致，且无
`active_kv_streaming_completed`/H2D摘要，因此严格无效；其2.262562 RPS/4,346.382 tok/s受前轮Triton编译缓存
和错误null attention共同影响，不得计为收益。根因不是workload无动作：connector已经设置active request并绕过
GPU APC，allocator也创建null external prefix及80-block lease；真正运行Qwen的默认V2
`vllm/v1/worker/gpu/model_runner.py`没有任何active bridge，先前实现误写在未执行的旧runner。于是普通attention
直接读取null prefix，精确解释了`cached_tokens=1,280`、输出错误和H2D/terminal为0的组合。

该production同义遗漏现已最小修复：V2 runner在真实InputBatch绑定lease row、active step强制eager，并在36层
attention metadata挂同一个plan/shared workspace；不改attention数学、workload、allocator或geometry。另修复
worker telemetry早于request finish时terminal永不发布的生命周期缺口：已有36层/bytes当场只发布一次并清状态，
late-meta和abort语义保持不变。真实V2 execute路径及early/late/abort聚焦测试已加入；active integration、
Triton streaming、canonical runner和workload语义共78项通过，组合补丁可从官方vLLM 0.23.0 clean tree应用。

最后一次修复复验为`cc34b51`的
`/root/autodl-tmp/active-kv-streaming-cc34b51/boundary-active-all`。root成功，但child首个active forward使
EngineCore退出，只有1/2请求成功；output probe、physical和terminal全部无效，long点因此取消。traceback已经证明
V2 bridge和workload确实进入了`_forward_active_kv_streaming -> load_active_kv_layer_chunk`，随后在真实worker的
`_active_kv_handler.copy_hnd_layer_to_gpu`处因handler仍为`None`失败。这排除了“场景无动作”和“仍走普通null
attention”，同时暴露此前所谓cross-layer worker注册闭合并未覆盖默认V2生产注册路径。

本run的性能资格仍为No-Go，失败数字2.034280 RPS/2,671.010 tok/s不得解释为收益，`253/159`也仍是未实现目标。
但用户已明确要求先修完可观测、可修复的实现漏洞，再判断策略；因此不能用固定重试次数把明确数据面bug误判成
架构No-Go。独立审计进一步证明只初始化handler同样错误：默认V2不是单一cross-layer HND tensor，而是36个
per-layer canonical tensors；旧HND公式会把每层33,792-byte页面误算为每块936 bytes，静默丢失约35/36数据。

当前书面Go只允许一次有界的V2 per-layer DMA修复：V1 cross-layer路径不动；V2在实际`register_kv_caches`后绑定
既有CPU->GPU handler和layer map；active layer copy按canonical ref的真实tensor index选择该层src/dst，每block
一个descriptor并复制完整page，保留inline FP8 data/scale。不改runner、attention数学、workload、geometry、rate、
chunk或策略。3-layer独立tensor测试必须逐字节证明只改目标layer/blocks，现有V1 HND测试必须继续通过。通过后仅
重跑原`boundary-active-all`一次并继承LRU；若仍有输出错误、crash、非36层terminal或无真实H2D，才正式终止
active-KV路线。默认inactive的`last-copy deterministic base -> chain residual learning`及在线学习收益始终不受影响。
该双布局实现现已本地闭合：故意打乱3个tensor顺序后仍按canonical ref选中目标layer，两个block精确复制
`2 × 1,536 = 3,072` bytes，其他layer/row逐字节不变；V1 HND、V2 integration、Triton streaming、canonical
runner和workload语义共79项通过，组合补丁可从官方vLLM 0.23.0 clean tree应用。

`35bc833`随后在同一个`boundary-active-all`固定点继续暴露了一个更窄的数据面bug：root完成，child已进入
per-layer active copy，但`cuMemcpyBatchAsync`在第一条descriptor返回`CUDA_ERROR_INVALID_VALUE (1)`，工件为
`/root/autodl-tmp/active-kv-streaming-35bc833/boundary-active-all`。逐项核对证明CPU layer view地址已含
`storage_offset`、CPU row stride为1,216,512 bytes、GPU page为33,792 bytes、canonical tensor index、scratch
IDs与host registration均正确；真正差异是active热路径直接在V2默认/legacy NULL CUDA stream提交batch copy，
而该API明确不接受legacy NULL stream。云端method-level微检在相同33,792-byte page和相同指针上复现：默认流
无论`is_src_access_order_any`真假均返回error 1，显式非默认流则逐字节复制一致。因此该失败不能归咎于
active streaming结构或per-layer页布局。

最小修复只在CPU->GPU handler首次active copy时懒创建并复用一条专用流：专用流先等待当前compute流，提交
两种布局共用的batch copy后，再由compute流等待专用流。这样同时保证上一chunk/layer消费完scratch后才覆盖、
本chunk attention读取前H2D已完成；普通async transfer pool、attention数学、策略、dtype、容量和inactive路径均不改。
真实CUDA 33,792-byte copy已逐字节通过，stream创建/双向等待顺序、V1 HND与V2 per-layer隔离均有聚焦覆盖；
active integration、Triton streaming、canonical runner和workload语义共80项通过，组合补丁继续可从官方vLLM
0.23.0 clean tree应用。当前只允许将该补丁同步到云端并重跑原`boundary-active-all`一次，公平LRU继续继承；
只有输出一致、80个source blocks、完整层forward terminal和真实H2D同时闭合，才进入long点。若出现新的明确实现漏洞，先按
最短路径修复；若数据面已无可修问题仍无收益，才对该结构作No-Go。

该复验已在`c74d506`完成，工件为
`/root/autodl-tmp/active-kv-streaming-c74d506/boundary-active-all`。DMA不再crash，2/2请求完成，active source
精确为80 blocks，physical source有效且无event failure；但target输出为`10000000000000000000000000000000`，
与继承GPU reference不一致，因此正确性仍为No-Go。其0.486920 RPS/935.373 tok/s只有公平LRU的35.42%/35.42%，
不得计为性能结果。原terminal记录`1,116 layers / 3,016,949,760 bytes`精确等于31次`36 × 80 × 33,792`
传输，但不是只执行31次forward：clean finish在final worker meta到达前提前发布并丢掉第32次。生命周期现改为无论
是否已有历史telemetry都保留同一terminal fields，合并同step final meta后唯一发布；聚焦回归要求
`31 × 36 + 36 = 1,152 layers`。同时修复active terminal缺失时API cached被错归GPU-local的问题：active模式
只有成功signature且`source_blocks × block_tokens == cached_tokens`才可归为active source，否则physical无效；
inactive与本次80-block有效分解均不变。

正式geometry微检已进一步排除通用LSE公式、neutral slot、inline scale view和整页scratch copy：Qwen
32Q/8KV/128、external 64+16、local77、q_len1217下streamed与dense无NaN且max/mean误差仅
`1.2207e-4 / 6.67e-6`，但约38.09%的BF16元素不逐位相等。当前最高概率根因是三个独立softmax partial再归约
改变了原生dense的累积顺序，36层后翻转首个token；生产CPU source页或逻辑顺序仍是次选且尚未直接对账。

`ordered-active-attention-state`现已通过无模型GPU证伪并接入production。Prefill用一份跨chunk持续的FP32
`M/L/acc`按全局key顺序处理external64、external16和local，最后只归一化一次；正式inline FP8 geometry的
q_len1217与dense逐位一致，kernel由`3 attention + 1 reduce`减为`3 attention`。Decode保留原生16个全局segment，
只对跨chunk边界的segment续写状态，q_len1/full_seq2498的4,096个元素也与dense逐位一致。简单强制decode 2D会
留下1,997/4,096个差异，已明确舍弃。boundary prefill workspace由77.251 MiB降至19.313 MiB（-75%），long
q_len1440由91.406 MiB降至22.852 MiB；默认inactive通过constexpr保持旧路径。

当前只允许先把该组合补丁同步云端并重跑同一个强制streaming boundary一次，确认完整输出、80 source blocks、
`1,152=36×32` layer-forwards和真实H2D；它仍会每forward重复传80 blocks，所以本轮吞吐只用于量化剩余成本，不能
作为最终候选收益。若输出仍错，只做一次同生命周期root GPU→CPU→scratch原始页逐字节/顺序对账，不使用hash。
若正确性闭合，下一唯一结构动作是容量感知resident fast path：boundary的80 external+79 local恰好等于159个可用
数据页，先由BlockPool公开释放64 scratch，再让vLLM普通allocator/load路径持有完整159页，恢复原生dense/graph并
只加载一次；真正超过159页的long点才重新预留scratch进入ordered streaming。不得直接改refcount或把scratch物理ID
塞入请求block table。last-copy继续先处理确定性放置，chain随后只学习它没有确定答案的剩余动作，在线学习特色与
已验证结构收益均保留。

该强制streaming复验已在`6b2c3ca`闭合，工件为
`/root/autodl-tmp/active-kv-streaming-6b2c3ca/boundary-active-all`：2/2成功，输出与继承GPU reference一致，
source为80 blocks，terminal为`1,152=36×32` layer-forwards与`3,114,270,720` H2D bytes，physical有效且
无event failure。这证明ordered attention、逐层DMA和terminal数据面正确；但它每个forward重传完整80块，最终仅
`0.215678 RPS / 414.317 tok/s`，相对只读LRU `1.374856 / 2,641.099`明显退化，TTFT/E2E P95也从
`728.068/1,022.733 ms`升到`4,378.546/8,195.426 ms`。因此强制streaming只保留给超过resident容量的请求，
不再作为boundary性能候选。

容量感知resident fast path现已本地实现：BlockPool经原生free queue释放/重建64个scratch，connector在external
lookup后、allocator分配前按`prompt + max_output`与真实可分配页逐请求选择；boundary的`2,497+32`恰为159页，
走普通async `cpu_primary` load与原生dense/graph，160页及以上重新预留scratch并走ordered streaming。offloading
scheduler的lookup、lease与worker metadata均改为逐请求语义；physical reducer与继承oracle只接受完整80块
`cpu_primary`或完整active terminal，不能把缺失、SSD或两种partial来源拼接归为resident/GPU-local。组合聚焦88项、补丁apply-check与diff-check
通过。当前唯一Go是同步该实现并只跑一次resident boundary；继续阈值固定为输出一致、完整1,280-token
`cpu_primary`物理来源、无failure，以及至少LRU 95%的`1.306114 RPS / 2,509.044 tok/s`。未通过即先按一次事件
漏斗区分普通load/allocator与调度成本，不运行long或容量搜索。

resident Fast已在`93b8b7a`完成，工件为
`/root/autodl-tmp/active-kv-streaming-93b8b7a/boundary-resident-all`：2/2成功，commit/dirty闭合，target由一次
完整`cpu_primary` external load恢复80 blocks/1,280 tokens，`position_scope=full_prefix`，active terminal为
N/A，输出与继承GPU reference一致，physical continuous/ordinary均为1,280/1,280且event failure为空。实测
`2.298414 RPS / 4,415.253 tok/s`，超过预写95% LRU门槛；TTFT/E2E P95为`147.273/446.527 ms`，相比
强制streaming分别降低96.64%/94.55%。相对较早LRU工件观测到的+67.17%吞吐包含Triton热缓存时序差异，只解释为
明确non-regression，不夸大为resident策略吞吐提升；runner通用的绝对2.85 RPS goodput条件仍显示false，而同一两请求
LRU也只有1.374856 RPS，因此该绝对口径不用于本Fast的单变量判断。

Fast通过后按Candidate规则只允许重复一次同一resident命令，LRU继续只读继承；重复仍须完整CPU来源、输出/physical
正确且达到95% LRU门槛。重复通过后才另立long有效上下文Go，并为long使用对应2,560-token GPU254-only oracle；不得
把boundary的1,280-token工件或强制streaming结果当作有效上下文扩展倍数。

Candidate repeat已在`6bd519f`完成，工件为
`/root/autodl-tmp/active-kv-streaming-6bd519f/boundary-resident-repeat`：完整80-block `cpu_primary`来源、输出、
physical与空event failure再次闭合，active terminal仍为N/A；`2.281136 RPS / 4,382.062 tok/s`较Fast仅-0.75%，
TTFT/E2E P95为`145.087/445.447 ms`，继续远高于95% LRU门槛。resident fast path因此成为当前best candidate，
不再重复该点。

当前书面Go转为有效上下文long单点：先用相同Qwen/FP8/Triton与long trace运行GPU254-only输出oracle，要求target的
2,560-token parent boundary全部GPU-local、external为0且3/3输出成功；oracle失败立即停止。oracle通过后只运行一次
GPU160+CPU192+SSD224、scratch64、ordered streaming的long candidate，要求target从CPU primary取得完整160 blocks、
输出与oracle逐字一致、active terminal与H2D闭合且3/3成功。成功后按可运行的完整request geometry报告
`253/159 = 1.5912×`有效上下文扩展；GPU254只作输出正确性reference，不作性能baseline，吞吐与延迟如实报告。
不得运行rate/容量扫描或把FP8页大小重复计为该倍率来源。

GPU254 long oracle已在`3eb9ce1`闭合：3/3成功，target的2,560-token parent boundary全为GPU-local、external为0，
输出与同服reference一致。其通用output qualification因manifest仍声明`active_cpu_stream`而报告source mismatch；
candidate只继承已经闭合的target文本与GPU-local physical target，不把该标签当作oracle资格，也不重跑oracle。

同commit首次GPU160 long candidate没有进入请求执行：vLLM启动期
`_check_enough_kv_cache_memory`仍要求`max_model_len=4,096`全部驻GPU，并以160页只能支持2,560 tokens为由退出。
这是active-KV已替代的旧静态假设，不是模型输出、allocator或streaming数据面失败。最小修复只复用现有connector extra
config中的`active_kv_streaming`：GPU容量仍须严格大于0；active时跳过“完整max length全驻GPU”检查，inactive保留原
ValueError；后续KV config仍按override生成160页，运行时由既有external-null allocation与scratch streaming承担。
active/inactive两项启动聚焦与全active integration共23项通过。当前只允许重跑原GPU160 long命令一次；若进入运行后
仍不能取得完整160-block active source或输出错误，再按实际运行路径定位，不修改dtype、容量或workload。

修复复验已在`6ebb728`成功，工件为
`/root/autodl-tmp/active-kv-streaming-6ebb728/long-active-candidate`：3/3成功，commit/dirty与event failure闭合；
middle/target分别取得完整80/160-block active source，target输出与GPU254 oracle逐字一致，terminal为
`1,152=36×32` layer-forwards和`6,228,541,440` H2D bytes。GPU160的159个数据页由此完成253页完整request，
当前几何倍率为`253/159 = 1.5912×`，来自external-null allocation、CPU staging与逐层加载，不包含dtype/codec变化。
实测`0.602778 RPS / 1,595.151 tok/s`，TTFT/E2E P95为`286.853/2,509.465 ms`；正确性与上下文目标通过，
但32次forward重复传输160块仍是明确性能代价。

下一步暂不运行模型或参数扫描，只允许只读量化H2D/attention/调度漏斗并预证明一个结构加载动作；候选必须保持同FP8、
160/192/224 geometry、workload和ordered输出语义。last-copy继续作为确定性放置基础，chain只在其没有确定答案的残余
动作空间学习；本次active数据面闭合不删除或替代在线学习模块。

独立口径审计确认，`253/159 = 1.5912×`只称为固定16-token-block parent-chain下的
**effective complete-request KV-footprint capacity**：分母是`ceil((2,497+32)/16)=159`个vanilla可驻留数据页，
分子是`ceil((4,001+32)/16)=253`个已完成且oracle-matched的数据页。它不是冷启动任意单请求最大context或吞吐提升；
target依赖root→middle先把2,560-token parent boundary物化到CPU primary。GPU160 LRU long只会重复已知的159页上限，
不新增证据，故不运行。

只读漏斗进一步证明target的32次forward逐层搬运160页，精确产生`6,228,541,440` bytes；target的1.801 s dispatch
lag几乎全是parent dependency wait，client queue仅约0.03 ms，主要新增服务成本仍是串行重复H2D。当前唯一书面Go为
`request-scoped persistent-tail scratch`无模型Fast：64 scratch固定分为48页流式区+16页请求内常驻尾段；首个forward
搬160页，后31个只搬144页，预期H2D精确降至`5,625,151,488` bytes（-9.6875%），每层仍3次DMA/4次attention，
GPU geometry、refcount、APC/physical-hit语义均不变。先只跑`1 cold + 31 warm`固定点，必须逐位一致、scratch仍64页、
H2D与launch次数精确且copy+attention P50严格改善/P95不退化；任一失败停止，不扫描48/16、chunk、dtype或geometry。

persistent-tail本地32项与逐位/H2D证据均通过，独立终审发现的同ID新lease旧tail污染也已修复；但唯一云端固定点
`/root/autodl-tmp/active-kv-streaming-777166e/long-persistent-tail`未满足预写综合性能条件。它保持3/3、完整160-block
source、oracle输出和`1.5912×`容量，H2D精确降至`5,625,151,488` bytes（-9.6875%），TTFT/E2E P95改善为
`279.568/2,422.039 ms`（-2.54%/-3.48%）；但request/token throughput降至
`0.578052 RPS / 1,529.718 tok/s`（-4.10%）。结构与正确性已无未修漏洞，故该候选正式No-Go：`777166e`已通过
非改写历史的精确revert撤回production补丁与专属测试，不重复run、不调整48/16。`6ebb728`的ordered streaming、
resident fast path和`1.5912×`capacity继续作为当前基线/最佳结构。

下一加载方向只允许先审计“解除copy stream与compute stream逐chunk双向等待”的真实重叠机会；必须在不增加H2D、
scratch页、attention launch或改变ordered状态的条件下预证明可重叠关键路径，再另写Go。不得恢复persistent-tail或改成
其它常驻页比例，也不得用run波动挽救其吞吐失败。last-copy基础放置与chain残余在线学习集成仍保留为后续策略主线。

静态审计已找到唯一满足上述约束的shape：保持64/64/32与同一64 scratch，利用相邻model layer的canonical KV tensor
物理独立，在当前层完成第三次copy后，以同一DMA stream预取下一层首64块；该预取可与当前层最后32块attention、local
attention及层间compute重叠，下一层首次attention前只等待对应ready event。H2D仍`6,228,541,440` bytes、每层仍
3 DMA/4 attention，ordered顺序仍external64/64/32/local；35个steady layer的64-block预取共
`2,422,210,560` bytes（38.8889%）具备重叠机会，其余60%仍串行。32/32双缓冲会各增加2,304次DMA与attention，
明确排除。

当前唯一Go只是无模型36-layer×32-forward timeline：逐位等于dense，scratch64、H2D与3,456/4,608 launches精确不变，
35个跨层机会必须稳定正重叠，copy+attention critical P50至少改善5%、P95不退。任一失败立即No-Go，不写production、
不跑模型；通过后才另立production/long Go。

该无模型固定点已在本地RTX 4060 Laptop GPU完成并正式No-Go。serialized与lookahead均逐位等于dense，scratch仍64页，
H2D仍`6,228,541,440` bytes，逻辑DMA/attention launches仍为`3,456/4,608`；5个样本中
`5,600/5,600`个跨层机会均观测到正重叠，重叠P50/P95为`0.220/0.274 ms`。但critical path P50仅从
`2,212.794 ms`降至`2,127.700 ms`（-3.846%），低于预写5%继续阈值；P95从`2,344.382 ms`降至
`2,279.080 ms`（-2.785%）虽未退化，也不能挽救主门槛失败。按既定规则不接入production、不跑Qwen、不重复固定点，
也不拆32/32或增加DMA/attention launch。当前best仍是`6ebb728` ordered streaming及其`1.5912×`有效完整请求
KV-footprint容量；下一方向必须重新找到具有更高结构收益上限的加载/执行动作，再单独书面Go。

联网核对后，CUDA官方要求pinned host memory、非默认stream与事件依赖才能让H2D和kernel重叠，并建议先提交独立动作、
尽量延后同步；vLLM layerwise-offload RFC与LMCache也都采用当前层计算时预取另一层KV的流水线。现有锁定路径没有
host-mapped KV attention入口，因此不新造UVA kernel。下一唯一Go改为`same-layer adjacent-slice double-bank overlap`：
同一64个scratch block IDs在36个layer tensor/slice中本来就有互不别名的物理页，layer L用自身slice作bank A、相邻
slice作bank B；先串行copy64→A，attention A时copy64→B，attention B时copy32→A，最后仍按external64/64/32/local
的ordered顺序合并。它不降低每decode 160页H2D，也不冒充驻留收益，只把其中96/160页变为可重叠动作；总H2D仍
`6,228,541,440` bytes，DMA/attention launches仍`3,456/4,608`，可重叠字节上限为`3,737,124,864`。

只运行一个无模型CUDA固定点：真实Qwen FP8页布局同时检查decode与一次long prefill逐位等于serialized/dense，正式
36-layer×32-forward只计时decode；必须保持scratch64及上述字节/launch精确，两个bank的copy/attention重叠机会全部为正，
critical P50至少改善5%、P95不退。任一失败立即No-Go，不改bank比例、stream数或chunk；通过后才实现production并另写
一次long Go。该流程不增加独立CPU布局审计或额外资格矩阵。

该唯一CUDA固定点已完成并正式No-Go。修正一次仅影响prefill探针buffer形状的脚本错误后，原命令成功闭合：decode、
long prefill与dense全部逐位一致，scratch64、`6,228,541,440` H2D bytes和`3,456/4,608` launches均未改变；但只有
`2,105/2,304`个copy/attention机会出现正重叠。serialized P50/P95为`2,757.824/3,069.071 ms`，double-bank为
`2,706.422/3,194.422 ms`，即P50仅改善1.864%、P95反而退化4.084%，同时违反收益和guardrail。该硬件上资源竞争与
事件等待抵消了静态并发机会，因此不写production、不跑Qwen、不调整bank映射、stream或chunk。固定字节下的两种纯重叠
shape均已证伪；下一方向必须真正减少重复H2D或改变active KV所有权，而不是继续编排相同160页传输。

联网与源码审计确认了一个新的所有权缺陷：当前64个scratch logical block IDs在Qwen36层实际占
`64×36×33,792=77,856,768` bytes，但任一时刻只消费当前层的64个page。vLLM layerwise-offload RFC明确建议多层复用
同一个GPU KV tensor，LMCache与LayerKV也采用layer-local共享staging；因此下一结构候选改为全模型唯一64-page
auxiliary scratch，而不是继续保留64个全层logical blocks。固定GPU160等价预算为`194,641,920` bytes；main pool降为
158 blocks后占`192,208,896` bytes，auxiliary占`2,162,688` bytes，总计`194,371,584`，仍少于原预算270,336 bytes。

long专用布局固定为158-block main pool中的null1、resident external prefix64和local93，以及auxiliary中流式external suffix96；
vLLM继续拥有main allocator/refcount，前64块只做一次普通`cpu_primary` load，后96块保持request-scoped active lease。
ordered attention仍为resident64→stream64→stream32→local，last-copy继续处理确定性跨层放置，chain仍只学习其没有确定答案的
残余动作。target总H2D预计从`6,228,541,440`降至`3,814,981,632` bytes（-38.75%），active DMA从3,456降至2,304，
attention仍4,608。该启动配置会失去159-page boundary resident fast path，因此只作为高压力long配置；现有160-block模式
和已验证boundary fast path不删除，符合比赛中优先有效上下文、允许特定长上下文场景牺牲部分通用性能的目标。

当前唯一Go是云端RTX4090无模型固定点，不先重复本地：同一脚本比较现有all-stream160与main158+layer-local scratch，
覆盖q_len1和一次long prefill的逐位输出，正式计时36-layer×32-forward，并按实际tensor bytes证明candidate不超原GPU160
预算。继续条件只保留三项：输出逐位一致；H2D/active DMA/attention分别闭合为`3,814,981,632`、`2,304`、`4,608`；
critical P50至少改善10%且P95不退。失败立即No-Go；通过后才实现mixed allocator、普通resident load、auxiliary worker/attention
接线及physical reducer，随后只跑一次既有long。

该固定点已由`1839207`在RTX4090一次完成，工件为
`/root/autodl-tmp/active-kv-layer-local-scratch-1839207.json`。decode与long prefill相对all-stream和dense均逐位一致；
candidate占`194,371,584` bytes，低于GPU160预算270,336 bytes；H2D为`3,814,981,632` bytes（-38.75%），
active DMA为2,304，attention为4,608。all-stream与candidate的critical P50分别为51.001/44.017 ms（+13.69%），
P95为54.592/47.635 ms（+12.74%），首个candidate样本已包含resident64的一次加载。当前Go升级为生产接线：只实现
long专用main158+single-layer aux64、resident-prefix64普通load、streamed-suffix96 active lease及其ordered attention/物理归因；
保留既有160-block模式、last-copy确定性规则与chain残余学习器。聚焦正确性闭合后只重跑一次既有long，输出不一致或吞吐不高于
`6ebb728`的0.602778 RPS即停止，不追加geometry或chunk扫描。

layer-local生产接线最终No-Go，专属实现已由`e6c61d2`、`098156f`、`617be0c`非改写历史撤回。真实long曾观测
`0.666259 RPS / 1,763.144 tok/s`，相对`6ebb728`约+10.53%，但middle与target输出均不匹配GPU reference，
所以该数字不构成性能收益。定位期间修复并验证了resident position归因与HND→aux逐head映射，但输出仍未闭合；实际
boundary进一步确认resident CPU IDs为`0..63`、streamed为`64..79`，scheduler destination与attention resident table
逐项同为`83..146`，local 77页不重叠。RTX4090上的真实handler组合复验覆盖GPU→CPU store、resident64、aux16、
main158真实物理ID和middle的`q_len=1217/local77`，resident与aux均0 mismatch，ordered与dense逐位一致。因已无
可观测的小实现漏洞且真实模型仍错，按停止条件不再追加日志、geometry、chunk或模型run；临时诊断代码已从本地与云端
installed vLLM撤除。当前best恢复为`6ebb728`的ordered streaming与`1.5912×`完整请求KV-footprint容量；下一方向必须
另立能减少真实H2D/改变active KV所有权的结构动作，或回到last-copy确定性基础上的chain残余在线学习，不复活本候选。

下一唯一Go为`request-scoped layer-resident active-KV bank.v1`的无模型固定点。保持现有GPU160中的64个跨36层scratch
logical IDs，不分配aux、不改main allocator；其`64×36=2,304`个page-layer重新静态打包为一个64页流式bank和14个
完整model layer的160页request内执行副本，恰好`64+14×160=2,304`。首forward仍加载全部36层；后31个forward只为
其余22层搬160页，预期H2D从`6,228,541,440`降至`3,882,024,960` bytes（-37.6736%），DMA从3,456降至
2,154，attention仍4,608。CPU primary继续是权威副本；last-copy确定性放置、source-slot事务与chain残余学习均不改。
该shape不复活single-layer aux、persistent token tail或纯copy/compute overlap。

只运行一次RTX4090 true-inline-FP8 `36 layers×32 forwards`无模型fixed point，覆盖decode和一次long prefill；必须相对
all-stream与dense逐位一致，实际GPU KV字节不超过现有main160预算，H2D/DMA/attention精确闭合为上述数值，新lease首轮
不得读取旧resident layer，且critical P50至少改善10%、P95不退。任一失败立即No-Go，不扫描resident层数、bank、chunk、
dtype、rate或geometry；通过后才允许最小production接线并只运行一次既有long。

该唯一fixed point已在RTX4090完成并正式No-Go，工件为
`/root/autodl-tmp/active-kv-bank-v1-fast.json`。decode与q_len=1,441 prefill相对all-stream和dense均逐位一致；
2,304个scratch page-layer地址恰好覆盖现有预算且互斥，foreign resident slices不改local93，新lease首轮36层全部加载。
H2D/DMA/attention精确为`3,882,024,960 / 2,154 / 4,608`，candidate P50从51.559 ms降至44.012 ms
（-14.64%）；但P95从62.447 ms升至66.016 ms（+5.72%），违反预写“不退化”条件。因此不接production、不跑模型，
也不扫描resident层数、bank、chunk或geometry。当前active-KV best仍为`6ebb728`；last-copy基础上的chain residual已由
`tier-growing-recall@cefe897`保留`+720`计分tokens、`+1,344`全trace tokens与16次正式veto证据，无需重跑。

下一唯一Go转为有效完整请求KV-footprint容量单点，不继续编排相同H2D。新增显式-only
`active-kv-capacity` parent chain，三个请求的完整prompt prefix固定为`100/192/284` blocks，每请求仍为1-token
tail、32 output和3 RPS。GPU160 candidate保留null1+scratch64+hot95、CPU192、SSD224、FP8/Triton和
`store-admission=all`；middle只向CPU发布192个完整prompt块，target从CPU active stream恢复完整192-block parent，
其92-block增长加tail/output恰占95个hot数据页。完整target为`ceil((4,544+1+32)/16)=287`页，vanilla GPU160
仍只能容纳159个数据页，因此预写主指标为`287/159 = 1.805031×`，不重复计算FP8压缩收益。

固定执行顺序只有两次模型run：先运行GPU288-only oracle，要求target 4,544-token boundary全部GPU-local、external为0且
3/3成功；随后只运行一次GPU160 candidate，要求3/3、target active source精确192 blocks、输出与oracle逐字一致、
terminal/H2D有效且无fallback或event failure。GPU288只作同边界正确性reference，不作吞吐baseline；candidate吞吐、
TTFT/E2E与资源如实报告，不以已知的streaming代价否决更高优先级容量收益。任一正确性或来源条件失败立即停止，只针对
原失败路径修一次，不扫描rate、capacity、scratch、dtype或geometry。通过后再把last-copy确定性基础与chain残余在线学习
接回新的有因果反馈场景，不能让学习器推翻已验证的放置规则。

该固定点已在`9fd966c`一次闭合。GPU288 oracle工件为
`/root/autodl-tmp/active-kv-capacity-9fd966c/gpu288-oracle-fixed`：3/3成功，target的3,072-token parent boundary
全部GPU-local、external为0，physical有效且event failure为空。GPU160 candidate工件为
`/root/autodl-tmp/active-kv-capacity-9fd966c/gpu160-active-candidate`：3/3、output qualification与physical均有效，
middle/target分别取得完整100/192-block active source；target terminal为`1,152=36×32` layer-forwards和
`7,474,249,728` H2D bytes，输出与GPU288 target逐字一致。由此当前固定parent-chain的有效完整请求KV-footprint
容量从159页提高到287页，即`287/159 = 1.805031×`；收益来自CPU staging与逐层active load，不重复计FP8压缩。

该更长点的实测request/token throughput为`0.428853 RPS / 1,331.588 tok/s`，TTFT/E2E P95为
`1,600.386/3,985.642 ms`；GPU process memory peak约8.74 GiB，process-tree RSS peak约3.81 GiB。吞吐和延迟代价
如实保留，GPU288 oracle不作为性能baseline。下一唯一任务转为结构性接回在线学习：last-copy继续先终结有确定答案的
keep/demote/drop与source-slot动作，chain只处理其后真实存在且反馈发生在后续压力/再访问之前的残余选择；先从现有raw和
代码证明非零因果动作，不重跑本容量点，也不让chain改写已闭合的active执行数据面。

只读结构审查确认该最小接回已经存在，无需新增dispatcher、策略或模型run。active-KV固定点强制
`store-admission=all`，GPU hook为`None`，CPU active source由primary lease/ref保护，因此chain没有权限修改null/scratch/
hot、逐层H2D或active source。SSD intentional skip与exact source-slot事务先终结确定动作；ordinary CPU路径随后才允许
chain在oldest-64内对完整、ref0、非protected、direct-safe group排序，或在`adaptive + deferred + CPU full`时执行已有
first-overflow admission veto。复杂度保持`O(本次store blocks + 64)`，actual selected→applied与clean finish反馈语义不变。

在线学习因果证据继续只读继承`tier-growing-recall@cefe897`：A/B cpu-recall clean terminal之后出现E/F压力，再到A/B
scored revisit；16次正式veto使计分prefix相对last-copy LRU增加720 tokens、全trace增加1,344 tokens，48/48与输出/
物理来源闭合，request/token throughput仅-0.4894%。该收益不与`1.805031×`相乘或混写：前者证明chain residual适应性，
后者证明active三级执行容量。当前组合因此保留且停止，不新增shadow、trace、状态、阈值或重复run；未来只有出现现成的
`feedback → pressure → active revisit`场景并预证明非零residual时，才验证active+chain统一运行，否则直接No-Go。

比赛吞吐缺口的下一唯一Go为`shared-parent active cohort.v1`，不继续压单链或改变attention语义。现有1.805×点的
target已占满95个hot/local页，两个同类target需要`1+64+2×95=255`个GPU blocks，解除单请求限制在GPU160下物理不可行。
新显式branch固定点改为一个156-block root和两个各增长36 blocks的siblings；每个child完整request为195页、超过vanilla
159页，但live local仅39页，两child并发只占`1 null + 64 scratch + 2×39 local = 143`页。两child的156-block parent
opaque key tuple完全相同，因此每层只搬一次64/64/28 parent chunks，并让两行query分别维护ordered softmax状态、消费同一
scratch和各自local block table；vLLM继续拥有allocator/refcount，CPU primary对同一parent作两个read lease，last-copy与
chain路径不改。

主指标固定为两个child阶段的total-token throughput，baseline为同workload、同GPU160/CPU192/SSD224、FP8/Triton、3 RPS
和`store-admission=all`下的现有串行active实现；guardrail为两个child均与GPU-resident oracle逐字一致。理论H2D从
`12,145,655,808`降至`6,072,827,904` bytes，DMA/attention launch从`6,912/9,216`降至`3,456/4,608`，不增加GPU
KV字节。先只做云端RTX4090无模型36-layer×32-forward固定点，必须逐位等于两次串行dense、H2D不超过baseline 55%、
child critical P50至少改善10%且P95不退；失败即No-Go，不写production、不扫cohort大小/rate/chunk/geometry。通过后才
实现最小cohort lease与显式-only workload，再跑一次GPU-resident oracle、一次串行baseline和一次candidate；模型Fast仍要求
总token throughput至少+10%、child阶段至少+15%、E2E P95不退超过5%、无fallback/event failure。最后只回归一次既有
1.805× candidate确认单plan路径不退化。

该唯一无模型Fast已在RTX4090完成，工件为`/root/autodl-tmp/shared-parent-active-cohort-fast.json`。decode与577-token
long prefill的serial siblings、B2 cohort及dense输出全部逐位一致；GPU KV为143 blocks/173,961,216 bytes，低于
GPU160预算20,680,704 bytes。H2D精确从`12,145,655,808`降至`6,072,827,904` bytes，logical DMA、attention和
segment reduce分别从`6,912/9,216/2,304`减至`3,456/4,608/1,152`。5个样本的critical P50从
`1,492.985`降至`731.220 ms`（-51.02%），P95从`1,991.726`降至`999.973 ms`（-49.79%），远超预写门槛。
当前Go升级为production：只增加shared-parent cohort plan、双row ordered状态和同arrival的显式branch workload；单plan
active、1.805×容量、allocator/refcount、last-copy与chain均保持原路径。实现聚焦闭合后严格按oracle→串行baseline→candidate
各一次执行，不先跑其它模型或矩阵。

该production Fast已完成并正式No-Go，候选实现已用独立revert撤回，显式workload、probe修复与工件保留。GPU238 oracle为
`/root/autodl-tmp/active-kv-shared-branch-e4f2748/gpu238-oracle-fixed`：3/3、两个siblings均只命中真实2,496-token
shared parent、external为0，branch-b与同边界GPU reference输出一致。GPU160串行baseline为同目录
`gpu160-serial-baseline`：3/3、两child各完成156-block active source，总token/request throughput为
`1,223.546 tok/s / 0.420029 RPS`。GPU160 cohort为`gpu160-cohort-candidate`：3/3、两个输出与oracle一致，
两request均有`1,152=36×32` logical layer-forwards；物理H2D/loads从理论串行
`12,145,655,808/6,912`精确减半为`6,072,827,904/3,456`，physical与output资格均有效。

但cohort总token/request throughput只有`736.984 tok/s / 0.252998 RPS`，相对baseline下降39.77%。两child TTFT均约
6.323秒，TTFT后到完成约4.973秒；后者几乎等于baseline两轮decode之和4.959秒，额外wall主要来自首次B2 Triton特化，
而稳态完整Qwen计算已由Amdahl上限主导。日志中的三次`cannot store blocks`只是在CPU被两份read ref占用时跳过本轮后台
store，没有等待或状态阻塞，GPU→CPU store总耗时仅23ms，不是根因。唯一替代Fast在本地CUDA把共享DMA保留、attention改回
两次single-row；q=577/1仍逐位一致且H2D/loads正确，但P50/P95从B2的`894.661/935.491 ms`退化到
`1,267.486/1,317.264 ms`，分别差41.67%/40.81%，因此不写row-serial、不用startup warm隐藏请求成本，也不追加rate、
cohort大小或geometry。当前production恢复为单plan ordered active-KV，1.805031×容量、last-copy与chain均未改变。

SSD绕过CPU resident slot的direct promotion已静态No-Go，不实现、不跑模型。该方案与退役Stage P的第二pinned
`SharedOffloadRegion`完全同义；Stage P真实执行6 jobs/472 blocks后仅增加576 prefix tokens，却使吞吐下降0.7812%、
fallback从0增至1、SSD读从167增至472 blocks并增加约1.00 GiB RSS。当前ordinary promotion已由`preadv`直接写入
reserved pinned CPU rows再走vLLM handler，58-block load已从87.835 ms降到20.729 ms；active 1.805×点没有SSD动作，
C576的16次/1,536-block loads又全部属于不可绕过last-copy事务的exact source-slot exchange。RTX4090不在NVIDIA GDS
支持的Quadro/Data Center范围，现有SSD slab也不满足`O_DIRECT`对齐。故不恢复direct staging、不新增pinned pool、GDS、
GPU CRC或CPU-admission状态机。

下一唯一Go改为active ordered路径的CUDA Graph兼容性探针，只处理已确认的eager/launch开销，不改变H2D、attention数学、
dtype、geometry或三级所有权。先在本地单层固定地址下捕获现有非默认active stream上的batch H2D，再加入q_len=1的ordered
Triton attention与stream event依赖；要求replay逐位一致、H2D与launch计数不变，warm P50至少改善5%且P95不退。若
`cuMemcpyBatchAsync`不能被stream capture，或必须按动态shape建立多套graph，立即No-Go，不改C++ op、不改成逐descriptor
copy，也不跑Qwen。只有单层探针通过，才允许写一次36-layer×32-forward无模型Go。

该CUDA Graph探针已在本地RTX4060/CUDA13.0/PyTorch2.11/vLLM0.23完成并于Stage 1正式No-Go。固定64个
descriptor、pinned host source与descriptor、非默认stream和固定2,162,688-byte H2D下，现有eager
`swap_blocks_batch` P50/P95为`0.220352/0.265043 ms`；capture同一`cuMemcpyBatchAsync`直接返回CUDA error 900，
graph为空，说明当前batch memcpy路径不支持stream capture。按预写规则未进入ordered attention、未改C++ op、未改逐
descriptor copy、未跑36-layer或Qwen；探针保留`/tmp/proj21_active_cuda_graph_probe.result.json`。当前不再通过编排
相同H2D、共享query batch、额外staging或Graph隐藏active成本；production best保持1.805031×单计划容量、last-copy确定
放置与chain残余在线学习，下一优化必须具有新的真实字节减少或新可行动放置空间。

联网研究后的下一唯一Go为exact CPU/GPU collaborative attention的单层乐观上限探针，不先写Qwen/FP8 production。
ScoutAttention的主要收益依赖Quest top-k且只报告相对精度差，不满足本项目全量attention；只借其near-data compute与partial/LSE
merge思想。NEO公开PACPU是成熟的ISPC/OpenMP全量paged attention，但只支持FP16、固定32Q/8KV/128形状；该形状与
Qwen3-4B head geometry相同，可先作为不含FP8解码成本的乐观上限。云端Xeon8352V虽有双路128逻辑CPU，但cgroup只有
12核额度，因此只跑一次单层、3,072-token/192-block decode：将NEO PACPU限制12线程，与同页数现有H2D+Triton external
attention比较。必须全量读取K/V、partial output/LSE数值与dense reference一致，且CPU P50至少快10%、P95不退；否则
FP8 per-token-head适配必然更慢，立即No-Go，不安装production kernel、不改active scheduler。只有该乐观上限通过，才允许
另写FP8 scale-aware ISPC microbench Go；不得使用top-k、丢token或以非逐字最终输出冒充Release正确性。

该乐观上限已在云端Xeon Platinum 8352V、12核cgroup额度与RTX4090上单次闭合，结果保留为
`/root/autodl-tmp/proj21-pacpu-upper-bound-result.json`。固定Q32/KV8/D128、block16、3,072 tokens/192 blocks和
FP16全量K/V；PACPU P50/P95为`0.515310/0.524746 ms`，同页数12,582,912-byte H2D+vLLM Triton为
`1.081344/1.090592 ms`，CPU P50/P95分别改善52.35%/51.88%。PACPU与Triton对dense的最大绝对误差分别为
`9.31e-9/5.28e-6`；早期Triton大误差已定位为探针把NEO的`[block,head,slot,dim]`直接交给vLLM
`[block,slot,head,dim]`，修正布局后不存在正确性缺口。这只证明CPU attention值得继续，不计为系统或策略收益。

下一唯一Go是同几何的FP8 per-token-head scale-aware ISPC微基准，仍不改production。CPU端必须直接消费
当前inline FP8完整页的K/V与逐token/head scale，全量读取3,072 tokens，输出与LSE对同一解码payload的
dense reference数值一致；baseline是同FP8页的H2D+Triton，不再用FP16对照。仍只跑12线程一个固定点：CPU
P50至少快10%且P95不退才能进production接线；失败立即No-Go，不扫线程、sequence、dtype、NUMA或分块。通过后
才能把CPU external partial与现有GPU local partial/LSE merge接入active-KV，并只跑一次现有long；last-copy、chain、allocator/
refcount和三级放置所有权不改。

该FP8微基准已在同一云端固定点一次通过，结果保留为
`/root/autodl-tmp/proj21-fp8-pacpu-result.json`。CPU直接消费`[block,2,slot,head,132 bytes]`的
6,488,064-byte inline FP8页，计时内完成E4M3FN解码、逐token/head scale、QK、softmax与PV；没有完整
反量化K/V副本。CPU P50/P95为`0.477986/0.478623 ms`，同一raw页的完整H2D+FP8 Triton为
`0.541696/0.548768 ms`，分别改善11.76%/12.78%。CPU output/LSE对量化payload dense reference的最大误差为
`8.61e-9/9.54e-7`，GPU为`4.47e-5/9.54e-7`，全部通过预写数值条件。初版探针的varying FP8 LUT与
GPU端四次多余D2D copy在上云前已删除；最终CPU用整数位解码，GPU直接对raw payload建立零拷贝K/V/scale view。

当前唯一Go升级为production的单请求CPU/GPU collaborative attention。只在现有`ActiveKVLease`和Qwen V2
per-layer canonical CPU primary上接入该ISPC内核：CPU计算external full-token partial output/LSE，GPU同时计算local
partial，再用现有稳定softmax merge合并。不改GPU160/CPU192/SSD224、FP8、64 scratch、allocator/refcount、
last-copy确定放置、chain残余学习和SSD生命周期；不让SSD直接参与attention。聚焦正确性通过后只跑一次现有
`active-kv-long`模型Fast，继承`6ebb728`的GPU reference与原active baseline；必须3/3、最终输出逐字一致、真实CPU/GPU
partial都非零、fallback/event failure为0，且request或total-token throughput至少一项严格高于已闭合baseline。失败只修一次
真实正确性/接线缺陷；若无可修缺陷仍无收益即No-Go，不扫核数、sequence、chunk、dtype、rate或geometry。

该production Fast已完成并严格No-Go，活跃实现已用两个独立revert退役。首次Fast的可再生raw在摘要闭合后已删除：
3/3请求与active physical来源有效，middle/target
分别完成80/160-block CPU source，target的active H2D从原ordered路径`6,228,541,440`降至
`213,069,312` bytes（-96.58%）；但target输出为`9locklock...`，不等于同边界GPU oracle的
`9eb6791423af...`，且total-token throughput只有`1,257.611 tok/s`，较`6ebb728`的
`1,595.151 tok/s`下降21.16%。

根因是首版ISPC复现了完整反量化dense reference，而不是Triton FP8的16-token tile online-softmax、BF16
舍入和scale顺序。唯一允许的同义修复只调整ISPC：raw K dot后乘k-scale、`P*v_scale`按RN-even舍入BF16，
并按16-token tile维护M/L/acc；不改线程、布局、merge、telemetry或三级所有权。该修复的可再生raw已在最终根因
闭合后删除；3/3与物理来源继续有效，H2D保持上述精确值；
request/total-token throughput达到`0.643818 RPS / 1,703.758 tok/s`，相对ordered baseline提高6.81%，
但target仍稳定生成相同的`9locklock...`并再次违反输出硬底线。CPU ISPC无法自然复现Ada tensor-core MMA、
Triton exp与归约位序，按预写规则不再仿真tensor-core、不扫线程/sequence/NUMA或误差容忍。该方向的字节
和吞吐正收益只作结构研究证据，不能作为可用系统收益；production恢复为`6ebb728`的exact ordered active-KV。

用户在看到`14abb03`的+6.81%吞吐和-96.58% H2D后明确要求继续定位正确性，前述数值No-Go因此只保留为
历史结果，不再作为停止实施的依据。结构复查已找到更前置且确定的production接线错误：云端Qwen V2把36层
CPU primary保存为36个per-layer canonical tensor，但CPU attention无条件读取`src_tensors[0]`，并按单一
cross-layer HND tensor计算offset/stride。真实单层page为33,792 bytes，旧代码却得到`layer_bytes=117`、
`head_stride=4,212`，且把V base从16,896误算为2,112；此前测试只覆盖手工HND payload和V2 DMA，恰好没有覆盖
V2 CPU attention。两次数值修复后错误文本完全不变也与该布局错误压倒舍入差异一致。

第一项修复把CPU kernel输入统一为显式`block_stride/k_base/v_base/slot_stride/head_stride`：HND继续使用跨层
偏移；V2按当前layer的`tensor_idx`选择source，使用`k_base=0`、`v_base=16,896`、`slot_stride=1,056`、
`head_stride=132`。打乱tensor顺序与非顺序block table的V2聚焦测试已经闭合，31项通过；相对Triton的output
max/mean仍为`1.32136e-4/2.10207e-5`，LSE max为`4.76837e-7`，证明页布局已修复但仍有第二个数值结构缺口。

逐阶段差分已确认第二根因不是不可控的tensor-core舍入：CPU与Triton在同一16-block segment内的output误差仅
`1.8626e-8`，但CPU固定12个normalized partition、GPU local先独立reduce、最后二元merge会把误差扩大到
`2.4766e-5`；纯GPU按相同拆分也会产生该误差。相反，external与local复用同一global-16 `M/L/unnormalized acc`
state并只reduce一次时，相对完整GPU路径的output与LSE逐位一致。当前唯一实现因此改为CPU按vLLM同一全局16-segment
边界产出未归一state，GPU local续写跨界segment并统一调用一次`reduce_segments`；彻底删除旧12-way normalized
O/LSE与`merge_attn_states`路径。不新增模式、门禁或状态机，不改allocator/refcount、last-copy、chain和三级生命周期。

先在external80/global2721与external160/global4001两个无模型shape上要求最终BF16相对全GPU ordered逐位一致，并
闭合middle跨界bridge、target整数segment边界、实际state H2D字节和HND/V2布局。通过后只重跑一次原
`active-kv-long`命令；输出逐字一致且request或token throughput严格高于`6ebb728`才保留，否则再正式No-Go，
不追加线程、segment、dtype、rate、geometry调参或误差容忍。

最终无模型实现已闭合35项聚焦测试。middle external80/global2721相对全GPU ordered BF16逐位一致；target
external160/global4001剩余13/4,096个元素相差1 ULP，max为`3.0517578125e-5`、mean为`2.41416e-8`。
有限的sequential、pairwise、VDPBF16PS-like累加拓扑最多复现503/512个Tensor Core tile元素，没有唯一CPU
同义顺序；继续仿真硬件内部MMA没有证据。该attention级1-ULP口径只用于结束无模型定位，不替代最终正确性：
真正硬门槛仍是原Qwen同边界target 32-token输出逐字一致。鉴于两个确定性大错误已经修复、middle已bitwise、
target仅13个BF16元素1-ULP，且`14abb03`曾证明+6.81%吞吐潜力，现在书面Go只重跑一次原
`active-kv-long`命令。若最终文本仍错则立即No-Go；若文本正确且吞吐严格高于`6ebb728`则保留，不再追加
V-only、P_v、线程或容差分支。

`14d655c`的唯一原生Fast工件为`/root/autodl-tmp/active-kv-cpu-gpu-14d655c/long-fast`，结论仍为
严格No-Go。3/3请求、active physical与source均有效；middle/target state H2D为`245,882,880 / 380,344,320`
bytes，相对ordered external KV分别降低92.10%/93.89%。但middle输出从oracle的`7555...`变为`7777...`，
target从`9eb679...`变为`945555...`；total-token/request throughput只有`913.969 tok/s / 0.345372 RPS`，
较`6ebb728`下降42.70%。V2错址与归约拓扑已修后，剩余1-ULP Tensor Core PV差异仍足以翻转敏感token；
global-state每层96个小descriptor及128个CPU segment×head任务又把真实控制成本放大。不得把旧错址版本的
+6.81%吞吐当作可恢复收益，也不继续优化该global-state实现。

CPU attention路线最后只允许一个不改production的V-only数值证伪：CPU保留QK/softmax并产出每16-token tile的
`P_v/alpha`，GPU使用原生`tl.dot`重做PV。先要求CPU与Triton的`P_v/alpha`逐位一致，再要求GPU replay的segment
acc逐位一致；任一失败立即结束该路线。若通过，理论上只搬V平面与小state，每block为18,048 bytes，较完整页
33,792 bytes减少46.59%，才允许另立production候选；当前不新增V-only代码或模型run。

V-only前置证伪已在相同external160/global4001 payload上收口：CPU与Triton的`P_v`为
`24,576/24,576`逐位一致，但跨tile `alpha`有`113/1,536`个FP32元素不同，max为`1.78814e-7`；
累计M/L也分别有527/739个元素不同。GPU Tensor Core PV不是剩余阻断，CPU QK/max/exp产生的跨tile rescale
才是13个BF16 1-ULP的来源。按预写条件V-only严格No-Go；要消除alpha差异必须把K/QK/softmax也迁回GPU，
接近恢复完整K+V传输，不再有可预证明的结构收益。collaborative CPU attention路线至此正式结束，不实现V-only、
top-k K correction、动态误差gate或容差放宽；production恢复`6ebb728` exact ordered active-KV。

## 当前唯一冲刺：exact active-KV + last-copy + chain统一固定点

已完成且不重做：`6ebb728/9fd966c`已经分别闭合exact ordered active-KV的`1.5912×/1.805031×`
有效完整请求KV-footprint；`cefe897`已经闭合last-copy确定性放置之后的chain residual在线学习，取得
计分prefix `+720 tokens`、全trace `+1,344 tokens`，吞吐代价`-0.4894%`。collaborative CPU
attention已因输出错误和吞吐退化完整退役，production保持exact GPU ordered attention，不再开启新attention方向。

当前唯一任务是一次统一原生A/B，不新增策略或数据面。显式only `active-kv-tier-growing`先运行四请求
active parent chain：`80 -> 156 -> repeat 156 -> 248 blocks`。前两个请求的完整KV-footprint为83/159页，
继续走resident路径；repeat让adaptive admission发布完整156-block CPU source，target恰以
`156 external + 95 local + 64 scratch + 1 null`执行exact active streaming，并证明
`251/159 = 1.578616×`完整请求KV-footprint。随后原样复用`tier-growing-recall`的48请求、五phase、
42条parent edge和`clean feedback -> E/F pressure -> A/B scored revisit`时序。active prelude放在学习阶段
之前；在线阶段仍由last-copy/source-slot先终结确定动作，chain只处理ordinary backing-safe完整group和
既有first-overflow residual。

固定比较为同一Qwen3-4B、FP8 per-token-head/Triton、3 RPS、GPU/CPU/SSD=`160/192/224 blocks`、
adaptive+deferred、last-copy启用和相同arrival。先运行一次GPU252 output oracle，再各运行一次LRU与chain；
不扫rate、seed、capacity、frontier或geometry。必须52/52、target与GPU oracle逐字一致、target真实完成156-block
active CPU source、physical有效且fallback/event failure为0。manifest的score phases包含`active-context`以让
target承担输出probe，但主要策略指标单独只取`cpu-recall+recall`连续物理prefix：
chain必须严格高于LRU；综合guardrail为total-token throughput不低于LRU的95%，并如实报告request throughput、
TTFT/E2E、active H2D、CPU/RSS/GPU/SSD。若chain在scored revisit前没有policy-caused residual物理差异，或prefix
不增，立即停止该统一点；不调参。该结果只用于说明两个已验证模块在同一高压力长对话配置下能否同时兑现，
不得把chain增量与active容量倍数相乘。

Fast已经在云端真实RTX 4090/Qwen3-4B完成并通过。GPU252 oracle为52/52、output/physical有效；GPU160
LRU与chain同样均为52/52，target均与oracle逐字一致，并真实完成`156 blocks / 2,496 tokens` active CPU
source、`1,152`次layer-forward和`6,072,827,904` bytes H2D，证明active容量路径没有被策略切换破坏。
`251/159 = 1.578616×`只作为该固定几何的完整请求KV-footprint扩展，不与策略增量相乘。

仅计`cpu-recall+recall`，LRU为`7,680/10,192 = 75.3532%`连续prefix，chain为
`9,072/10,192 = 89.0110%`，即`+1,392 tokens / +13.6578 pp / +18.125%`。逐请求可见LRU始终停在
60 blocks；chain从64 blocks继续增长到67/68/76 blocks。chain的request throughput为`2.525071 RPS`、
total-token throughput为`2,960.354 tok/s`，相对LRU的`2.493386 / 2,923.208`均提高1.2707%。TTFT
P95从`429.993`增至`436.906 ms`（+1.61%），E2E P95从`791.367`增至`794.480 ms`（+0.39%）；
GPU峰值两边同为`9,500,098,560` bytes，CPU/RSS和写字节无实质退化，event failure均为0。

本点没有触发`chain_admission_veto`；正收益来自ordinary CPU victim ranking，而该路径当前没有单独的
selected→applied事件。物理前缀增长和只改变policy的同边界A/B足以继续一次最便宜Candidate复验，不为补计数
新增遥测或门禁。下一步只重复一次chain原命令，继承上述LRU与oracle；repeat仍须52/52、output/physical/active
有效、评分prefix严格高于7,680 tokens且total-token throughput不低于LRU 95%。通过则把
`last-copy确定性放置 + chain残余在线学习 + exact active-KV`保留为统一候选；失败立即停止，不调参。

Candidate复验已经通过：chain repeat再次为52/52，output/physical/active均有效，target仍为156-block source、
1,152 layer-forwards和`6,072,827,904` bytes H2D；评分结果逐token复现为`9,072/10,192`。repeat达到
`2.518149 RPS / 2,952.239 tok/s`，相对只读LRU分别提高0.993%/0.993%，并远高于95% guardrail；TTFT/E2E
P95为`439.496/794.461 ms`。GPU峰值仍完全相同，RSS峰值反而略低于LRU。统一候选因此保留：在同一
高压力长对话运行中，exact active-KV兑现`1.578616×`完整请求footprint，last-copy保持确定性放置，chain在
剩余CPU victim动作空间稳定增加`1,392`连续prefix tokens且不牺牲吞吐。该结论仍是当前固定点Candidate，
不是heldout或Release；下一结构优化须以这组LRU与两次chain工件为只读baseline，不重跑。

随后对比赛四项核心指标做结构复查，发现统一点仍有一个前置GPU APC公平性缺陷。全局active模式在
`on_new_request`先把每个请求的`skip_reading_prefix_cache`置为true；scheduler又在connector判断请求是否需要
streaming之前先查询GPU APC。旧resident分支虽然释放64 scratch并把`active_kv_streaming`改回false，却没有恢复
该标志，也没有让本轮已经错过的APC查询重试。因此active target语义正确，但其余本可完整驻GPU的短/中请求被
错误地绕过vLLM APC，压低吞吐/平均延迟，也可能放大CPU replacement动作密度。前述`+1,392 tokens`保留为发现
该缺陷前的诊断证据，不再作为最终公平baseline。

最小修复只在resident分类成立时恢复`skip_reading_prefix_cache=false`并返回一次pending，让下一scheduler轮重新
执行原生APC查询；不新增状态、hook、门禁或策略分支，active target、CPU lease、last-copy、chain和三级所有权均
不变。聚焦active integration 23项已通过。当前唯一Fast复用同一GPU252 oracle和workload，只各重跑一次修复后的
GPU160 LRU/chain；必须52/52、target仍为156-block active source且逐字正确，普通请求GPU-local prefix必须实际
出现，chain仍须严格高于LRU的`cpu-recall+recall`连续prefix，吞吐或TTFT/E2E mean至少一项改善。若公平APC吸收
压力后chain不再有剩余动作或收益，则如实退回“active容量 + last-copy”而不调参挽救；若仍有收益，新的两份工件
替代旧baseline/candidate。之后才允许在新baseline上比较active PIECEWISE graph或连续descriptor合并，不能混跑。

修复后LRU已完成52/52且target继续逐字正确、156-block active source与H2D完全不变；request/total-token
throughput达到`2.622063 RPS / 3,074.066 tok/s`，相对旧LRU提高5.16%，TTFT mean/P95从
`143.455/429.993`降至`67.427/171.455 ms`，E2E mean/P95从`479.343/791.367`降至
`393.086/465.482 ms`。这确认GPU APC旁路就是实际性能瓶颈，而不是策略参数。

该run最初只被physical reducer判为`active_kv_physical_source_incomplete`：旧reducer把全局active开关等同于每个
cached请求都必须有active terminal，无法表达同一run中合法的GPU-resident请求。测量修复改为仅对manifest明确的
`active_cpu_stream` target要求完整active signature；其余请求按既有GPU-local/CPU/SSD物理来源归因，不放宽target
正确性。canonical bridge 53项已通过。该修复只重归约已完成LRU工件，不重跑模型；归约有效后才运行一次chain。

最终公平A/B已经闭合。`4853020b`下LRU、chain与chain repeat均为52/52，output/physical/active有效；target
继续精确完成156-block source、1,152 layer-forwards和`6,072,827,904` bytes H2D。普通请求重新出现真实
GPU-local APC，且GPU/CPU/SSD来源可在同一连续prefix中正确合并。只计`cpu-recall+recall`：LRU为
`8,192/10,192 = 80.3768%`，两次chain均逐token复现为`8,528/10,192 = 83.6735%`，即
`+336 tokens / +3.2967 pp / +4.1016%`。逐请求上LRU八个评分请求均为64 blocks；chain在turn07--09按
A/B稳定达到67/68 blocks，证明vLLM APC公平启用后仍存在并已利用ordinary CPU victim residual。

性能出现与policy无关的约5%双峰：同一数据路径两次LRU为`2.622063`与`2.493553 RPS`，两次chain为
`2.623503/2.625249 RPS`；因此只结论为chain吞吐不退化，不把快慢档差异宣传成策略吞吐提升。chain两次
TTFT mean为`68.054/69.945 ms`、E2E mean为`393.081/394.164 ms`，与快档LRU的`67.427/393.086 ms`
等价；GPU峰值同为`9,439,281,152` bytes，chain CPU time、RSS峰值和写字节均未增加。当前可信统一候选是：
exact active-KV提供`1.578616×`固定完整请求footprint，last-copy保持确定性放置，chain在剩余动作空间稳定增加
3.2967 pp连续prefix且综合性能不退化。旧绕过APC的`+13.6578 pp`只作缺陷诊断历史，不再引用为正式收益。

下一性能冲刺不能再减少active H2D而破坏exact或恢复已退役方案。两个尚未重复的最小候选是：active request
runtime强制使用vLLM PIECEWISE CUDA Graph（attention与`cuMemcpyBatchAsync`仍在graph外，只图化其前后模型片段），
以及V2连续CPU/GPU rows合并为单descriptor。前者直接对应吞吐/平均延迟且潜在收益更大，优先做一次Fast；后者
只在PIECEWISE无收益后再考虑，不能叠加。两者都不得改变H2D字节、迁移语义、last-copy、chain或三级所有权。

PIECEWISE Fast已书面Go。vLLM v0.23默认把`vllm::unified_attention_with_output`作为splitting op；active
`cuMemcpyBatchAsync`与ordered attention位于该opaque op内部，因此PIECEWISE只图化其前后QKV/MLP模型片段，
DMA仍在graph外。这与已退役`1605c96`直接capture batch memcpy并触发CUDA error900不是同一路径。实现只允许
active runtime选择已在startup捕获的PIECEWISE descriptor；不能简单取消eager后命中FULL，不能修改全局graph模式、
attention、DMA、workspace或三级状态。

APC修复后的`active-kv-long` eager baseline为3/3、output/physical/active有效：middle/target分别完成80/160-block
source，target H2D为`6,228,541,440` bytes；性能为`0.688903 RPS / 1,823.068 tok/s`，TTFT mean/P95为
`208.814/261.215 ms`，E2E mean/P95为`1.451475/2.154281 s`。唯一Candidate必须保持逐字输出、source、H2D和
容量完全相同，实际runtime mode为PIECEWISE，total-token throughput至少提高3%至`1,877.760 tok/s`，且E2E mean
不得退化超过5%。通过后只重复一次candidate；失败则精确revert并转连续descriptor探针，不调capture size或全局
compilation配置。

PIECEWISE Fast已经严格No-Go并精确退役。云端`05ac8568`候选仍为3/3，output/physical/active全部有效，
middle/target source与target `6,228,541,440` bytes H2D逐项不变；但total-token throughput只有
`1,802.409 tok/s`，较eager baseline的`1,823.068 tok/s`下降1.13%，未达到`1,877.760 tok/s`门槛。
request throughput同样从`0.688903`降至`0.681097 RPS`，E2E mean从`1.451475`增至`1.468103 s`
（+1.15%）。因此不重复、不调整capture size或graph模式，production恢复active eager路径。

下一唯一Fast转为V2 canonical连续row的DMA descriptor合并，不与PIECEWISE叠加。统一target的156-block
active source在36层、32次forward中保持`6,072,827,904` bytes H2D、3,456次batch copy调用和4,608次
attention；当前逐block路径构造179,712个descriptor。若CPU source IDs、GPU scratch IDs与两侧row stride
均连续，则每个64/64/28 chunk直接提交一个连续descriptor，否则沿用原batch，不新增staging、stream、
allocator状态或策略分支。无模型固定点必须逐位一致、H2D/copy/attention计数不变，descriptor降至3,456，
copy+ordered-attention critical P50至少改善5%且P95不退；否则立即No-Go，不运行Qwen。通过后才允许在现有
`active-kv-long`命令上做一次模型Fast，输出/source/H2D必须不变且token throughput严格高于eager baseline。

连续descriptor无模型Fast在云端RTX 4090通过：输出逐位一致，H2D仍为`6,072,827,904` bytes，batch copy与
attention仍为3,456/4,608次，descriptor从179,712降至3,456；critical P50从`66.846`降至`61.155 ms`
（-8.51%），P95从`72.537`降至`64.967 ms`（-10.44%）。但唯一Qwen Fast虽保持3/3、逐字输出、
middle/target source与H2D全部正确，total-token throughput却只有`1,650.624 tok/s`，较eager
`1,823.068 tok/s`下降9.46%；request throughput从`0.688903`降至`0.623740 RPS`，E2E mean从
`1.451475`增至`1.603154 s`（+10.45%）。按模型Fast停止条件该候选已精确revert，不重复、不调chunk，
也不把无模型copy收益宣传成系统收益。当前数据面恢复公平APC后的exact eager active-KV；下一主线回到
last-copy确定性放置之后的chain残余在线学习结构优化。

下一策略Fast书面Go为`GPU-observed unified chain cohort`，不新增公开模式。chain模式只启用锁定vLLM GPU
APC hook的access tracking，admission与victim selection保持关闭；真实scheduler step完成后，把GPU-local full-block
hit与新发布完整块按绝对逻辑位置提交到现有唯一chain request generation。GPU hit只更新完整parent chain的cohort、
heat和clean reuse，不得关闭CPU Ghost、增加takeover evidence或登记GPU eviction；CPU Ghost仍只来自真实CPU
selected→applied后的external recall。last-copy intentional skip、promotion source-slot exact transaction、allocator/
ref/protected/backing-safe过滤继续先终结确定动作，chain仍只在first-overflow和oldest-64 CPU residual中行动。

唯一原生Fast复用现有`active-kv-tier-growing`、GPU252 oracle与公平chain baseline，不重跑LRU；Qwen3-4B、FP8
per-token-head/Triton、3 RPS、GPU/CPU/SSD=`160/192/224`、adaptive+deferred、scratch64和last-copy全部固定。
active target只验证156-block CPU source、1,152 layer-forward、`6,072,827,904` H2D与逐字输出，不计在线策略收益。
因果主分只取E/F压力后每root首次revisit的A7/B7；当前chain为67/68 blocks、合计2,160 tokens。候选至少达到
2,320 tokens（再增10 blocks），52/52、physical/output/active有效、fallback/event failure为0，GPU admission/victim
动作必须为0，request与token throughput均不低于同commit observation-off chain baseline的95%。通过后只重复一次
candidate；失败立即移除只读hook接线，不调EWMA、Ghost阈值、64窗口、rate、capacity或geometry。该Fast只证明
在线策略物理命中收益；既有`1.578616×/1.805031×`固定footprint仍属于数据层，不与策略增量相乘。

该Fast已经严格No-Go并精确revert。云端`94b8a4af`候选为52/52，output/physical/active均有效，target继续
完成156-block CPU source、1,152 layer-forward与`6,072,827,904` H2D；request/token throughput为
`2.633908 RPS / 3,087.953 tok/s`，未产生性能退化。但因果主分A7/B7仍逐token等于baseline的
`1,072/1,088 tokens`，合计2,160 tokens、67/68 blocks，未增加任何物理prefix。说明GPU只读观测虽能补齐
cohort输入，却没有改变评分前发生的CPU residual victim结果；不得用0.33%吞吐波动替代命中目标。observer与
专用状态已删除，不调EWMA、Ghost、64窗口、rate或geometry。production继续保留已复现的last-copy确定性放置、
chain CPU residual `+336 tokens / +3.2967 pp`和exact active-KV固定footprint；下一策略结构候选必须直接扩大
chain可控制的终态安全动作空间或改变跨层keep/demote/drop所有权，不能再只补观测信号。

## GPU soft-retention结构冲刺结论

`29c96dd/5fbb031`实现了chain驱动的GPU priority-at-free：clean request在vLLM free前给完整GPU块发布
soft priority，allocator/ref count仍由vLLM拥有，ordinary LRU先淘汰、retained块再按在线priority淘汰；last-copy、
source-slot和CPU chain残余动作均未改。官方vLLM clean patch、云端site-packages和97项组合聚焦测试闭合。

首次云端Fast为48/48、same-boundary output、physical/tier有效、event failure为0，request/token throughput为
`2.907079 RPS / 3,064.061 tok/s`；但`cpu-recall/recall`从现有chain的`1,920/6,992`降为`1,040/3,504`，
全trace从38,400降为31,984。逐请求A/B被固定偏置成`80/960 tokens`。根因是cohort级fast heat作为全局第一
排序维度，把微小decay差异放大为整条root starvation，而非external load漏发布；后者已有真实
`cache_blocks -> stage_new_blocks -> complete_gpu_access`闭环。

唯一允许修复`094cfce`改为position-major `(-position, reuse_count)`，保持连续前缀浅层优先、同位置再比较历史
复用频次。第二次同命令仍只有`cpu-recall/recall=1,104/4,032`、全trace31,728；A/B仅改善为`144/960`，远低于
预写的`>1,920`与合计`>8,912`门槛。吞吐`2.915478 RPS / 3,072.914 tok/s`且正确性继续有效，说明失败是该
GPU动作与多根交替/阶段切换负载的结构不匹配，不是数据面错误。

GPU soft-retention生产实现、vLLM patch增量、adapter和专用测试现已精确退役；不再改score、TTL、scope、阈值、
rate、capacity或workload挽救。备忘录继续保留为设计参考。production恢复公平vLLM GPU APC、last-copy确定性
放置、CPU chain residual在线学习与exact active-KV；当前正式策略收益仍是公平统一点两次复现的`+336 tokens /
+3.2967 pp`且吞吐不退化，数据层有效footprint扩展仍单列`1.578616×/1.805031×`。

## CPU residual对象级局部排序结论

`7069ef8`实现了无参数的candidate-local midrank融合：只对ordinary CPU chain residual，把oldest-64内既有
LRU次序、衰减cohort heat、clean `finished_owners`与深prefix位置转换到相同候选尺度后等权求和；last-copy、
backing legality、完整group、promotion/exact source-slot、Ghost gate和selected→applied反馈均未改变。大量并列
值使用tie-aware midrank，避免LRU的0--63序位在形式等权时实际压倒其它特征。云端与本地聚焦测试均为47项通过。

唯一云端Fast工件为`/root/autodl-tmp/chain-local-rank-7069ef8/fast`。同一Qwen3-4B、FP8/Triton、3 RPS、
GPU/CPU/SSD `160/192/224`和既有LRU reference下，结果48/48，output、physical与tier有效，event failure与
parse error为0；request/token throughput为`2.934975 RPS / 3,093.464 tok/s`，TTFT mean/P95为
`78.263/142.540 ms`，E2E mean/P95为`379.938/500.844 ms`。但`cpu-recall/recall`仍逐token等于现chain
baseline的`1,920/6,992`，总分仍为`8,912`，没有增加一个完整block，未达到预写`>=8,928`继续线。

因此该局部rank融合严格No-Go并由`bb59475`精确退役；不调权重、特征、窗口、EWMA、Ghost阈值、rate、capacity、
seed或workload，也不运行heldout挽救。production继续保留已经两次复现正收益的公平GPU APC、last-copy确定性
放置、原始CPU chain residual和exact active-KV。后续策略改革必须先找到新的终态安全动作或所有权边界；仅重排
当前oldest-64 safe集合、补观测或把同类特征换成另一种公式，均不再作为新路线。

## CPU冷tail完成态probation结论

`d8e79c6`实现了无参数的`pre-evidence-cold-tail-probation.v1`：仅在ordinary GPU→CPU store成功、payload
ready且ref为0之后，把first-owner、未命中、未复用的完整逻辑group按深位置放到CPU LRU前端；后续真实CPU命中
仍由原有touch升到MRU。它不改变LRU、promotion/source-slot、last-copy、chain学习状态、payload或三级容量。
本地与云端聚焦验证均为策略43项、生命周期2项通过。

唯一云端Fast工件为`/root/autodl-tmp/chain-cold-probation-d8e79c6/fast`。同一Qwen3-4B、FP8/Triton、
3 RPS和GPU/CPU/SSD `160/192/224`下，结果48/48，same-boundary output、physical与tier有效，fallback、event
failure和parse error均为0。request/token throughput为`2.974181 RPS / 3,134.786 tok/s`，TTFT mean/P95为
`54.838/86.602 ms`，E2E mean/P95为`347.512/382.138 ms`。最终recall从现chain的6,992增到7,024，
合计从8,912增到8,944；但预写的因果主指标`cpu-recall>=1,936`未通过，仍为1,920。候选没有在声称的
C/D pressure→cpu-recall边界保住一个完整block，晚期32-token改善不能在结果出来后替换事前主指标。

因此该probation严格No-Go并由`4cb1c31`精确退役；不调整owner定义、frontier、位置顺序、窗口、rate、容量或
workload，也不追加repeat/heldout。该结果同时说明简单改变CPU新块插入位置不足以稳定改善在线学习的核心因果
窗口；production继续以公平统一点已两次复现的chain正收益作为正式策略结论。

## agent branching独立heldout Go

现有conversation diagnostic已书面退役，gradual-drift与hot-cold-scan又分别超过2,048-token服务边界或缺少
`feedback -> pressure -> revisit`窗口，均不重跑或临时放宽资源。唯一新heldout修复`agent-branching-recall`：
保留原15请求和两条search/deploy分支，把8个独立tool-noise root缩为每个48 blocks，并用1-token非完整尾部，
使最大prefix/prompt/含32-token输出footprint为`1,984/1,985/127 blocks`。真实phase barrier改为
`learn -> pressure-1 -> feedback(search retry) -> pressure-2 -> recall(deploy retry)`；累计唯一工作集依次为
`152/344/360/552/568 blocks`，固定GPU/CPU/SSD=`160/192/224`，不改变dtype、模型、arrival或策略参数。

该设计让search branch先在第一轮工具噪声后完成真实外部恢复与clean feedback，再让第二轮独立噪声形成chain可
行动的压力，最终只以sibling deploy retry作为因果主指标。先物化真实Qwen trace并核对上述长度、parent edge、
独立root LCP和tier contract；随后只运行一次LRU。LRU必须15/15、output/physical/tier有效、feedback request有
真实external source，且deploy retry尚未完整命中全部eligible tokens，才允许同输入运行一次chain。

chain继续线预写为：deploy retry连续物理prefix至少比LRU增加一个完整block（`+16 tokens`）；15/15、output、
physical与tier有效，fallback、event failure、parse error和resource skip为0；request/token throughput均至少为
LRU的95%。TTFT/E2E、CPU/RSS、GPU与SSD I/O全部报告但不新增门槛。LRU没有辨识空间则场景N/A；chain无block
收益或越过正确性/吞吐底线则heldout No-Go，不调root、noise、phase、score、rate、capacity、窗口或策略。通过后
结合已经两次复现的tier-growing收益即可冻结`last-copy deterministic base -> chain residual learning`策略层；
active-KV有效上下文与pairwise容量继续独立归因，不与在线学习增量相乘。

云端真实Qwen物化与唯一A/B已经完成，工件为`/root/autodl-tmp/agent-branching-heldout-c9a053a`。物化得到
15请求、6条parent edge、最大prefix/prompt/footprint=`1,984/1,985 tokens/127 blocks`，各phase工作集与
`152/344/360/552/568`完全一致。LRU和chain均15/15，same-boundary output、physical、tier有效；event
failure、parse error为0，且未记录fallback或resource skip事件；search feedback和deploy recall都完成真实
external load。

LRU与chain的feedback/recall连续prefix都分别为`1,408/1,728 tokens`，全trace也同为`7,680/8,320`，所以
chain没有达到deploy `+16 tokens`主门槛，该heldout严格No-Go且不重复、不改场景或策略。但它是有效的branch
非退化guardrail：request/token throughput从`2.825190 RPS / 3,371.959 tok/s`升到`2.833319 /
3,381.660`（`+0.288%`）；TTFT P95从144.709降到142.185 ms，E2E P95从442.467降到438.640 ms；GPU峰值
相同，进程写字节从160,866,304降到136,495,104（`-15.15%`）。结果中的旧绝对goodput 2.85门槛让两侧
`request_performance.passed=false`，这是五段barrier下共同的场景开销，不影响预写的相对95%guardrail。

策略层到此冻结：保留两次复现的tier-growing在线物理收益、agent branching原生非退化guardrail、last-copy
确定性放置和exact active-KV；退役的GPU soft-retention、GPU observation、局部rank融合与CPU probation不再
复活或调参。当前证据支持“在recurrent growing高压流量上提高物理命中，在branch工具压力下不退化”，不声称
所有场景均优于vLLM，也不把策略收益、pairwise容量和active-KV有效上下文倍数相乘。

## 停止条件

- 不得重跑阶段M/O/P/Q/R/S/T或恢复其实现，也不把它们改成比例、水位、等待或partial微调。
- 本轮迁移策略不再运行BF16↔FP8或其它dtype/codec扫描；已闭合FP8压缩模块保留，策略A/B固定相同FP8页
  和geometry，后续压缩研究必须独立归因。
- 不复制scheduler/allocator，不直接修改GPU/CPU ref count；vLLM继续拥有allocator和物理槽生命周期。
- source-slot exchange必须先完整读取incoming并保留现有有界staging；catalog发布前失败不得覆盖source，
  catalog发布后CPU exact reserve只允许一次普通safe reserve；两者均失败必须从staging恢复source。只处理
  这些真实事务失败，不扩写恢复体系。
- 不实现generic duplicate-first、promotion source consume/lease或reciprocal victim；它们分别重复
  Stage R/S/T且不能先解决所有首访为0的语义选择缺口。
- 不恢复旧通用second-touch或整套tier-exchange框架；不得恢复C576 residual-frontier、改变64窗口或微调
  priority、Ghost阈值、rate、seed或geometry。capacity对称barrier只保留为pairwise确定性放置证据，不再作为
  chain在线学习Fast；新的学习候选必须先证明反馈发生在后续评分压力和再访问之前。
- demotion-recency已由A06/B06 exact-output No-Go，禁止恢复、调参或追加模型run。
- direct-to-reserved-CPU仅限普通identity promotion；不得把source-slot exchange改成direct read，也不得
  为候选新增staging pool、codec分支、placement动作或容量搜索。
- source-slot parallel publication已由动作闭合与prefix退化No-Go，禁止用sleep、worker/stripe、executor
  priority或重复run挽救。
- 新方向必须保留同dtype、模型、trace、arrival和GPU/CPU/SSD字节预算，只能把真实三级放置、驱逐或
  加载动作作为收益来源；无预证明动作密度或单点无正收益即停止。
- layerwise HND fragment路线已由正确布局的copy/compute微基准证伪；不得改成预取层数、切换NHD或
  直接上模型挽救，后者会改变attention baseline而不再是单变量加载优化。
