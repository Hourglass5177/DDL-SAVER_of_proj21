# DDL-SAVER 当前状态

> 2026-08-09。这里只保存恢复当前工作所需的事实；完整根因、历史候选与原生证据见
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
validator原生支持该字段，workload语义测试9项通过；旧物化bundle不进入正式运行，下一步重新物化。

## 下一步

1. 容量Fast书面Go：用现有`canonical-capacity-960-blocks` family按真实Qwen tokenizer重新物化，固定
   60请求、五phase、3 RPS；不修改workload family或阈值。
2. 在clean detached `e0d161a` worktree只运行一次正式LRU，再在clean `016cc0e`运行一次候选；两者均
   使用同trace/manifest、Qwen、FP8/Triton、GPU 160、CPU 233,570,304 bytes、SSD 272,512,128 bytes和
   `max-model-len=2048`。候选以LRU result作reference；不使用旧160/372/434 capacity工件。
3. 主指标为manifest `recall+rerecall`的物理连续复用率。候选必须严格高于LRU且达到既有60%容量门槛，
   60/60、output/physical有效、fallback不增加、request/token throughput均不低于LRU的95%。任一点
   不满足则停止容量方向，不追加1200/1440或搜索；满足后才另写正式boundary Go。
4. 两次运行结束后移除clean detached worktree；结果保留完整argv、commit/dirty、请求和原始事件。

## 停止条件

- 不得重跑阶段M/O/P/Q/R/S/T或恢复其实现，也不把它们改成比例、水位、等待或partial微调。
- 不再运行BF16↔FP8或其它dtype/codec压缩实验；策略A/B固定相同FP8页和geometry。
- 不复制scheduler/allocator，不直接修改GPU/CPU ref count；vLLM继续拥有allocator和物理槽生命周期。
- baseline若没有真实SSD promotion或promotion后没有replacement，不实现recency候选；不为它换rate/seed/容量。
- candidate若没有真实非零完整组recency commit，或不能闭合完整payload GPU load及同boundary输出，立即停止。
- 原生Fast若有效上下文/prefix没有超过预写最小收益，或吞吐超过预写容忍范围，按实No-Go；只允许
  同义实现错误修一次，不追加rate、seed、capacity或参数矩阵。
