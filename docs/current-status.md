# DDL-SAVER 当前状态

> 2026-08-09。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

## 性能结论冻结

2026-08-08 workload/runner/metric 审计发现旧固定点由等长平坦 prefix、相邻重复、跨 phase
并发和错误复用分母主导。此前发布的 `tiered-second-touch-exchange.v1` 数字降级为诊断记录，
不能再支持多会话增长、有效上下文扩展、渐进适应或一般命中率结论。capacity boundary 与 reuse
rate 在新的单变量合同和原生 A/B 完成前均无正式结论资格；当前 chain 状态为 No-Go。

## 已完成且不重做

- CPU primary、SSD staging、完整块 promotion、GPU APC admission/victim hook、64 项 victim 窗口和
  selected→applied closure 均保留 vLLM allocator/refcount 所有权；SSD 整批发布、并发上限、CRC32
  和 promotion fail-open 未退化。
- 活跃策略只保留`lru`与`chain`。canonical suite 已恢复十个互补点及真实 parent/depends、phase
  barrier、token LCP、model route、单变量 capacity 和 tier geometry；非 tier 历史容量只作描述。
- 原生 runner 在启动前核对最大请求与 GPU block geometry；probe 前冻结 measured metrics，probe
  不污染吞吐、物理 prefix、fallback、tier store 或资源统计。
- 输出资格使用稳定suffix的测量阶段target，对比同server、同cached boundary的GPU reference；物理
  来源只取target原请求，tier只要求任一external，SSD压力由独立tier qualification证明。
- vLLM 将 GPU`num_computed_tokens`传给 SAVER manager；promotion/direct-ready load 能把 GPU prefix
  base 合入绝对逻辑位置，scan 外 key 保持 batch-only。云端受影响测试在`9e5ece1`为71项、在
  `970509f`为57项通过。
- 旧 replay、退休策略、历史 trace 和旧性能数字不恢复、不重跑；历史过程只查 Git 与保留工件。

## 当前任务

比赛目标已按原始评分顺序重新校准：有效上下文扩展优先于吞吐、命中、延迟和资源。SSD固定率INT4
表示的唯一原生Fast已经完成并严格No-Go；它没有恢复输出资格，score phases复用仍未达到60%，
request与token throughput均只有identity的94.8156%。当前唯一任务是退役失败的INT4公开路径，保留
已验证的capacity评分修复和identity decode提交修复，并依据原生事件漏斗选择下一项结构候选。不得
补跑960，不扫bit width、group、rate、seed或capacity，也不恢复历史completion-aging、triple、
handoff或任何已失败placement动作。

GPU APC victim、CPU tier-exchange与SSD position-first victim方向均已被原生Fast证伪并从production
退役；`chain`恢复hook-off、vLLM原生GPU LRU与已闭合的CPU/SSD基线。SSD候选在measurement内真实
执行了40次带替换的store completion、淘汰371个key，但把连续物理prefix降到37,424；它证明瓶颈
不是“SSD victim hook未触发”，而是块位置不能单独代表整条连续prefix的未来价值。当前唯一任务转为
SSD completion-aging已把物理prefix提高272 tokens，但无差别移动全部625个完成块，额外制造7次SSD
load，把goodput/token throughput拉低约0.53%，TTFT P95升至119.7 ms；候选按书面guardrail No-Go并
退役。triple-only completion过滤也已被唯一Fast证伪：552个三重组真实移老、67个GPU-absent组跳过，
但prefix与broad aging逐请求完全相同，仍有7次SSD promotion，吞吐低0.425%、TTFT P95高21.08%。
completion时的GPU residency不是未来CPU承接价值信号，该动作已退役；当前唯一任务转为依据该结论
实现的parent-edge prefix-closed SSD frontier也已被唯一Fast证伪：它只写入120个无重复块，118个
nonroot parent-closed append真实生效，却因1,684次缺parent暂缓而未填满224-block SSD，leaf victim和
SSD promotion均为0；prefix比LRU少32。候选已退役，当前唯一任务转为依据exclusive tier ownership
设计的精确demote-intent handoff也已被唯一Fast证伪：3个完整intent均真实发布并由vLLM allocator
释放CPU槽，但首个迁移源立即从SSD召回，物理prefix与LRU完全持平，吞吐与TTFT同时回退。该候选已
退役，CPU/SSD placement方向终止；当前唯一任务转为只读定位下一可控的结构瓶颈，不再组合或微调
上述placement动作。该只读审计也已闭合：GPU admission、pre-forward demote、CPU frontier retry及
三级placement都已有真实原生负结果；SSD job内部已有batch/stripe并发，当前没有独立证据支持跨request
融合位于关键路径。三级cache control-plane方向正式终止。完整历史审计见
[GPU APC性能回退审计与修复计划](gpu-apc-performance-recovery.md)。

## 本轮书面 Go

- capacity evaluator语义修复获Go：只改现有runner/metrics，使容量资格使用manifest声明的
  `recall/rerecall`物理连续复用和原始request throughput；冻结TTFT/E2E只报告，不隐式否决容量。
- SSD fixed-rate codec结构冲刺获Go。瓶颈是假设identity slot使SSD逻辑容量被原始BF16 KV字节锁死；
  baseline为现有identity数据面及其已闭合固定点，首个新原生baseline仅允许
  `canonical-capacity-1200-blocks`的identity LRU一次，随后只读继承。
- 固定点为Qwen3-4B、60请求、3 RPS、`max_model_len=2048`、GPU/CPU/SSD=160/192/224；candidate
  只改变SSD codec，GPU/CPU字节、模型、arrival和trace不变。主指标是score phases上的最大可复用
  working set机会，Fast要求60/60、输出正确、完整压缩payload真实decode并完成GPU load、物理prefix
  不低于同点identity；共同工作集token throughput至少为identity的90%，TTFT仅报告。
- 静态实现若固定槽有效密度低于3倍，或真实decode不能恢复完整KV块，立即停止，不运行原生；原生
  1200点失败则不补跑960、不扫bit width、group、rate、seed或capacity。单点通过只允许另立正式
  boundary Go，不能直接发布有效上下文倍数。
- 上述codec Fast已在commit `6f4f196`完成并触发停止条件：candidate虽把SSD logical slots从224提高
  到716，并完成43次压缩store、15次压缩load及600个SSD-load→GPU-load key交集，但recall/rerecall
  合计连续复用仅`16,848/38,384=43.8933%`；末target没有形成复用边界，同server输出资格无效。
  跨run文本仅54/60一致，只作有损表示风险诊断，不替代同server资格。候选吞吐`4,116.74 tok/s`，
  identity为`4,341.84 tok/s`；candidate不重复，正式boundary与heldout均不运行。
- vLLM原生per-token/head FP8 KV结构Fast获Go。它不是INT4 bit-width扫描：量化在GPU写入APC时由
  `TRITON_ATTN`原生完成，CPU/SSD只搬同一完整物理页，SSD恢复identity，不再有自定义CPU codec。
  唯一固定点仍为现有1200-block trace与BF16 identity LRU baseline；candidate为LRU/hook-off、
  `fp8_per_token_head + TRITON_ATTN`，GPU blocks仍160、CPU/SSD字节预算不变。输出probe只覆盖原trace
  中已知可触发SSD的0058请求并要求`ssd_promotion`，不改请求、arrival或模型。继续条件为60/60、
  同server同boundary输出一致、FP8页真实贯穿SSD→CPU→GPU、recall/rerecall连续复用至少60%且严格
  高于identity、request与token throughput均至少为identity的95%。任一失败立即终止，不试plain FP8、
  E5M2、INT8、scale、backend、rate、seed、960或其他capacity点。

- SSD position-first的唯一Fast已完成并No-Go，不重复、不改排序、不扫描任何参数。它的正确性、物理
  来源、tier压力和真实SSD promotion均有效，因此该方向的负结果可以直接采信。
- completion-aging唯一Fast已完成并No-Go，不重复、不调整LRU位置/预算/水位或阈值。它的48/48、
  output/physical/tier和真实SSD promotion均有效，prefix收益可以采信，但吞吐、TTFT和overlap guardrail
  失败，不能升级Candidate。
- triple-only completion唯一Fast已完成并No-Go，不重复、不调整membership查询时机、LRU位置或阈值。
  48/48、output/physical/tier、triple staged和GPU-absent skipped均有效，prefix +272可以采信；但7次SSD
  load、goodput/token/TTFT guardrail失败，不能升级Candidate。
- parent-edge frontier唯一Fast已完成并No-Go，不重复、不调整frontier、batch、leaf exposure、rate、
  seed或capacity。虽然goodput/token与TTFT守住基线，但leaf victim为0、SSD promotion未出现、tier资格
  无效，prefix为37,712且低于LRU；动作密度与主指标停止条件同时失败。
- 精确demote-intent handoff唯一Fast已完成并No-Go，不重复、不扩展到全部urgent/completion。3个
  intent/publish/release及free-list增量闭合，但1个迁移源立即recall；prefix仍为37,744，goodput/token
  同降0.131%，TTFT P95升至104.677 ms，SSD load为2次、store为58 jobs。候选已退役，CPU/SSD
  placement方向终止；形成新的结构动作、固定点和停止条件前不运行模型。
- 三路独立只读审计未找到未被证伪且有非零有效上下文动作密度的新控制面。本轮不再打patch或运行模型。
  未来只允许在独立profiling先证明相同placement下data movement本身造成关键路径stall后，另立纯吞吐
  冲刺；不得组合退休placement动作，也不得换workload为失败候选追收益。

## 下一步

1. GPU/CPU/SSD、测量和workload三个独立只读复核，以及clean GPU-hook-off消融均已完成。
2. 全局victim、native fallback、takeover单次排序、空admission和blank allocation快速路径已修复；
   GPU hook、chain核心与CPU owner聚焦测试共45项通过；独立审计发现的mixed cached/blank误逐出也已
   修复并覆盖。
3. 本地64-candidate微基准中，证据不足fallback平均`0.50 us`、P95 `0.54 us`；接管排序平均
   `238.69 us`、P95 `424.12 us`。它只衡量Python selector，不替代原生scheduler wall。
4. 云端Fast已完成：chain物理prefix与LRU同为37,744，吞吐低0.379%，未通过严格继续条件；不重复
   run，不扫rate、seed、capacity或survival阈值。
5. 逐请求审计显示18次takeover只有一次邻接Ghost recall；根因是admission关闭后新计算和external
   promotion块没有进入GPU chain。`stage_new_blocks`现只登记实际发布块，normal compute等model
   output完成，成功external load在ready后完成；本地相关聚焦测试47项通过。
6. lifecycle Fast已完成：物理prefix仍为37,744，吞吐3,193.42 tok/s、比LRU低0.107%；按停止条件
   不重复run、不再调整证据或EWMA，已升级到request/group级keep/demote/drop规划。
7. `e52a954`零复制Fast已完成并停止：物理prefix 37,440（LRU 37,744）、吞吐3,185.88 tok/s
   （LRU 3,196.85）；421个custom victim全部backed、账面union gain 312仍未转化为收益。不重复、
   不扫参数。
8. 新候选始终使用vLLM原生`popleft_n`；chain只反事实识别原生victim中的高价值unbacked块。actual
   applied闭合后才融资CPU空槽或精确逐出oldest-64内SSD-ready/ref0块，同一scheduler step下发
   GPU→CPU job，worker在forward覆盖物理槽前同步等待；完成后才发布CPU ready并进入urgent backing。
9. 独立审计修复了两项提交前漏洞：`>64`分配现在闭合全部actual GPU eviction并更新residency，但作为
   结构fallback不训练Ghost；CPU融资从selected阶段延后到actual applied。blank-only只检查native前
   `n`项，不扩64窗口、不调用hook，保持原生单遍allocation。聚焦组合65项、patch reverse dry-run和
   `git diff --check`均通过，未发现当前单GPU固定点可触发的其他P0/P1。
10. `26597d7` pre-forward Fast已完成并停止：7个actual demotion分布在4次decision，但物理prefix仍为
    37,744，与LRU完全相同；吞吐3,191.94 tok/s，比LRU低0.154%。48/48、输出、物理来源和tier
    qualification均有效。不重复run、不扫参数、不批量化CPU scan；该GPU动作候选终止。
11. Fast后收尾已完成：同一terminal disposition同时进入CPU事务，clean才commit/increment owner，
    abort清理并丢弃；deferred burst按实际`keys_to_store`更新，reserve target不再按schedule轮询衰减，
    low/mid idle与foreground超预算都在tier stats/reserve scan前返回。
12. production已退役失败的preforward DMA、负job completion、CPU融资、SAVER GPU consumer和第二chain
    engine；通用vLLM APC插桩默认休眠以保留下一结构研究入口。hook=None、blank和`>64`均为原生无回调
    快路。聚焦52项、compileall、patch正反检查和`git diff --check`通过。
13. `cf6ee1f`已推送到`gzy`并同步云端源码及安装态vLLM；云端受影响GPU hook、manager、tier exchange
    和物理metrics聚焦回归52项通过，仓库clean。下一轮只从新的可证伪结构假设启动，不恢复或微调本轮
    已失败的union-preserving与pre-forward候选。
14. 三层去重候选已实现并完成唯一Fast：vLLM content map提供O(1)只读membership，CPU oldest-64
    仅查询SSD-ready完整group。8个事件实际回收53个三层重复group-occurrences，物理prefix为37,824，
    比LRU多80 tokens；但request/token throughput同降0.23747%，按严格guardrail判定No-Go，不重复、
    不扫参数，production路径退役。
15. 该Fast同时闭合下一根因：3个`demote_pending`事件分别同时发生部分keep与incoming drop，合计至少
    72个protected incoming group被跳过。scheduler只要收到非`None`结果就会在有store时把所有group的
    `next_stored_block_idx`推进到完整frontier；空store也直接推进。因此现有单元测试手工发起“第二次
    prepare_store”并不代表原生请求会重试，当前应修复这一真实调度语义而非继续置换优先级。
16. transient defer handshake的唯一Fast已完成并No-Go：物理prefix 37,104，比LRU少640；request/token
    throughput同降0.105%，TTFT P95增加19.55%。153个measurement pending逐项对应153条scheduler
    `cannot store blocks`，6个请求中4个到末尾仍未闭合；SSD完成写122，比LRU多47。候选不重复、不调参。
17. handshake已从production退役，非文档代码恢复`cf8383a`语义；聚焦测试33项、compileall和
    `git diff --check`通过。下一候选不得扩展vLLM partial-progress合同或direct staging，只验证一次
    无新增I/O的incoming-vs-resident生存比较；失败即终止CPU tier-exchange策略方向。
18. 零I/O候选已实现：共享chain核心把既有heat/position次序抽成只读批量ranking；manager只在原
    pending冲突对oldest-64完整ready/ref0 unbacked resident与pending incoming排名一次。incoming严格
    胜出才逐出resident，输或平局终态drop tail；低压/证据不足回退oldest LRU。无urgent backing、
    `None`重试、新SSD I/O或常驻表；聚焦测试44项、compileall和`git diff --check`通过，独立最终审计
    未发现ranking、fallback、完整组、Ghost closure、热路径或遥测上的P0/P1阻断。
19. 零I/O唯一Fast已完成并No-Go：39个direct unbacked victim、0个pending与0条cannot-store warning；
    goodput/token throughput升0.184%，TTFT P95降6.79%，但prefix为37,632、比LRU少112，SSD load为0、
    tier qualification失败。候选已退役，非文档代码恢复`d27d6d9`，聚焦测试40项、compileall和
    `git diff --check`通过。CPU tier-exchange策略方向终止。
20. SSD position-first候选已实现：仅chain满载reserve检查oldest-64，合并完整KV group，按unknown先、
    更深committed position、低heat、catalog LRU淘汰；active/protected sibling整组排除，不能精确释放
    则原physical LRU。catalog只多保存已有OffloadKey引用，完成事件记录真实`evicted_key_ids`。无新I/O、
    job/bytes预算或状态表；聚焦测试37项、compileall和diff-check通过，独立审计未发现P0/P1阻断。
21. `026e6f4` SSD position-first唯一Fast已完成并No-Go：48/48且output、physical、tier均有效，1次真实
    SSD load/promotion；measurement内40个store completion实际淘汰371个key，后置probe另增1/1但不计
    正式指标。连续prefix为37,424，比LRU少320，cpu-spill少16、recall少304；goodput为2.98103 RPS、
    token throughput为3,195.67 tok/s，也都低于
    LRU。SSD写59次/595 blocks，低于LRU的75次/727 blocks，但没有转化为吞吐或prefix收益。候选已从
    production精确退役；非文档代码恢复`17ddb75`语义，聚焦测试31项、compileall和diff-check通过。
22. completion-aging候选已实现：只在chain+deferred的non-promotion完成分支先`complete_read`，再将
    exact job中SSD-ready、CPU-ready/ref0的完整组稳定移到CPU LRU最老端；后续touch仍回MRU，现有
    tier planner/eviction自然回收。无resident扫描、直接evict/allocate/refcount修改、I/O、重试、阈值
    或状态表；completion只记录attempted/staged blocks/groups摘要。受影响聚焦测试53项、compileall和
    diff-check通过，独立代码审计未发现时序、模式隔离、完整组、失败/skipped、promotion或热路径P0/P1。
23. `20e26e1` completion-aging唯一Fast已完成并No-Go：625/625个完成块实际stage，后续demote applied
    549 groups，drop incoming为240并通过预写的`<382`阈值，但历史旧chain run为237，不能单独归因成
    改善；重复SSD写从144降至137。物理prefix为38,016，比LRU多
    272，recall多288；但SSD load从1次增到8次，goodput/token throughput同降约0.53%，TTFT P95从
    95.621升到119.714 ms，CPU∩SSD overlap中位/末值反而为142/150。逐请求只有A06 +48、B06 +256、
    cpu-c08 -16、A08 -16改变prefix；A09、B08、B09发生SSD promotion却没有prefix增量，是无差别aging
    把CPU命中变成SSD恢复的直接证据。候选按停止条件退役，不重复；非文档代码恢复`87f1f68`语义，
    聚焦测试26项、compileall和diff-check通过。
24. triple-only completion候选已实现：锁定vLLM block pool增加O(1)只读membership，connector绑定query
    后仍显式hook-off；只在chain+deferred non-promotion完成并释放pin后，移动同时GPU/CPU/SSD-ready、
    CPU ref0的完整exact group，GPU-absent sibling使整组保持原位。无resident scan、selector/rank、立即
    eviction、allocator/refcount、I/O、表、重试或阈值。summary区分attempted、triple-staged与
    GPU-absent-skipped。受影响聚焦测试62项、compileall和diff-check通过；独立审计确认key类型、content
    map authority、完成时序、模式隔离、稳定顺序及锁定vLLM patch正向应用均无P0/P1阻断。
25. `1b81e6b` triple-only completion唯一Fast已完成并No-Go：48/48且output、physical、tier均有效；
    56个正式completion事件检查619组，552组实际移老、67组因GPU absent跳过。连续prefix为38,016，
    比LRU多272且与broad aging逐请求完全相同；SSD promotion仅从8次降到7次。goodput/token throughput
    为2.96947 RPS/3,183.27 tok/s，比LRU同降0.4247%，TTFT P95为115.780 ms、升21.08%。drop incoming
    249、SSD store 56 jobs/619 blocks、重复写136均在上限内，但SSD load与端到端性能停止条件失败；
    production已恢复`c0ed79c`的hook-off与CPU/SSD基线语义。
26. `b9929e2` parent-edge frontier唯一Fast已完成并No-Go：48/48、output和physical有效；118个nonroot
    append写入120个唯一块、无重复写，但1,684个group因缺parent暂缓，SSD未填满且leaf victim为0。
    recall比LRU多928 tokens，cpu-spill少960，合计prefix 37,712、净少32；SSD promotion为0使tier资格
    无效。goodput/token为2.98543 RPS/3,200.38 tok/s、TTFT P95 78.249 ms，虽守住性能guardrail也不能
    抵消主指标与动作密度失败。候选不重复、不调参，production代码恢复`82570ec`基线。
27. `6832b2a`精确demote-intent handoff唯一Fast已完成并No-Go：3个intent全部SSD publish并由vLLM
    allocator释放3个CPU block，free-list增量逐项一致；但首个迁移key随即从SSD召回。物理prefix与LRU
    同为37,744；cpu-spill -16与recall +16抵消。goodput/token为2.97823 RPS/3,192.66 tok/s，同降
    0.131%；TTFT P95为104.677 ms，SSD load为2次，store为58 jobs/608 blocks。逐请求仅cpu C08
    -16、recall B06 +80、A08 -64。六项预写条件失败，candidate不重复、不扩展，production恢复
    `57e456d`的CPU/SSD基线语义。
28. 最终控制面审计闭合：GPU admission旧Fast bypass 1,980 blocks且prefix -23,696；真实pre-forward
    demote 7个victim仍无prefix收益；scheduler retry 153个pending已No-Go；SSD内部已有per-job batch和
    stripe并发。所有同边界placement候选中仅completion aging得到净+17 blocks，却增加6–7次SSD load。
    exact handoff仅3/2,557 eligible blocks且首个立即recall。当前无资格开启新placement或I/O冲刺。

## 停止条件

- 最新authority：`/root/autodl-tmp/d1d80bb-qualification/fast-comparison-b52d4eb.json`；LRU与chain
  原始run分别在`native-tier-lru-018b2a6`和`native-tier-chain-018b2a6`，commit`018b2a6`、dirty=false、
  Qwen3-4B、3 RPS、GPU/CPU/SSD=160/192/224、均48/48成功。两者run contract相等。
- 新manifest的trace与两次run所用trace逐字节相同；在`b52d4eb`的`any_external`合同下离线重算，
  LRU与chain output qualification均有效，physical和tier qualification也均有效。
- chain观测45次CPU store、58次SSD store、478个CPU→SSD重叠key-block；LRU分别为48/75/488。
  chain b09的0..41 blocks为GPU-local、42..83为完整external，连续命中1,344 tokens。
- GPU reset保留external connector后的singleton b09命中1,472 tokens，输出仍为`1a355...`；纯GPU
  1,344/1,472-token reference也能生成同一文本。旧prompt首token多个候选logprob完全相等，差异来自
  退化输出负载而非CPU/SSD payload。
- Fast结果：LRU为37,744/40,912 tokens（92.2566%），chain为36,688（89.6754%），chain减少
  1,056 tokens、回退2.5812 pp；gpu-fit持平，cpu-spill/ssd-spill/recall分别少512/272/272 tokens。
- chain request goodput为2.9425 RPS，低于LRU 2.9821；total-token throughput为3154.38 tok/s，低于
  LRU 3196.85。chain TTFT P95为163.82 ms，LRU为95.62 ms，Fast判定No-Go。
- 聚焦测试为canonical/metrics/runner 52项与vLLM manager/metrics 20项通过；云端worktree clean。
- GPU-hook-off消融authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-gpu-hook-off-dd58189`，commit
  `dd58189`、dirty=false。它保留CPU chain、tier exchange和SSD，把物理prefix恢复到37,744，
  total-token throughput为3,196.44 tok/s；旧manifest仍把output source写成`ssd_promotion`，
  实际target为完整CPU external且与同边界GPU reference一致，按现行`any_external`合同有效。
- 修复后Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-global-7d831e8`，commit `7d831e8`、
  dirty=false；48/48、output、physical与tier qualification全部有效。连续物理prefix为37,744，
  GPU-local/external分别为35,744/2,000，均与LRU相同；吞吐为3,184.72 tok/s，比LRU低0.379%。
  仅4个请求发生物理差异且正负抵消；95次victim decision中77次fallback、18次takeover。
- lifecycle Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-lifecycle-2099f5c`，commit `2099f5c`、
  dirty=false；48/48、output、physical与tier qualification有效。物理prefix仍为37,744；吞吐
  3,193.42 tok/s。Ghost recall 323、30次fallback、73次takeover，SSD load与LRU同为1次，证明反馈
  时机已修复但局部victim动作不能扩展物理working set。
- union-preserving Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-union-e52a954`，commit `e52a954`、dirty=false；
  48/48、output、physical与tier qualification有效。连续物理prefix为37,440，GPU-local/external为
  33,696/3,744，吞吐3,185.88 tok/s；62次custom、421个backed victim、0个unbacked victim，预测
  union gain 312但实际低于LRU 304 tokens，证明当前unique-count代理不足。
- pre-forward demotion Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-preforward-26597d7`，commit `26597d7`、
  dirty=false；48/48、output、physical与tier qualification有效。7个actual demotion没有改变总连续
  prefix：仍为37,744，GPU-local/external仍为35,744/2,000；吞吐3,191.94 tok/s，比LRU低0.154%，
  因此按停止条件终止该候选。
- triple-replica Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-triple-011b095`，commit `011b095`、
  dirty=false；48/48、candidate输出、物理来源与tier资格有效。物理prefix为37,824，比LRU多80，
  request goodput为2.97505 RPS、token throughput为3,189.25 tok/s，均比LRU低0.23747%。8个事件实际
  回收53个三层重复group-occurrences；动作真实但吞吐guardrail失败，候选No-Go。LRU工件自身仍携带
  旧`expected_source=ssd_promotion`而显示output invalid；按双方共同`any_external`合同离线对账时其
  CPU-primary target有效，不能把旧合同差异当成candidate优势。
- transient-defer Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-retry-41ca575`，commit `41ca575`、dirty=false；
  48/48、output、physical与tier qualification有效，GPU hook计数全0。物理prefix为37,104，比LRU少
  640；request goodput为2.97900 RPS、token throughput为3,193.49 tok/s，均低0.105%。TTFT P95为
  114.31 ms，比LRU高19.55%。153个measurement pending只闭合2个request，SSD完成写122；该结构
  No-Go并已退役。
- zero-I/O Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-zeroio-df6347b`，commit `df6347b`、
  dirty=false；48/48、output和physical有效，物理prefix为37,632，比LRU少112。request goodput为
  2.98761 RPS、token throughput为3,202.72 tok/s，均高0.184%；TTFT P95低6.79%。但SSD load为0，
  tier qualification因`recall:ssd_promotion_not_observed`失败；39个direct victim只影响3个请求的
  prefix，候选No-Go并已退役。
- SSD position-first Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-ssd-position-026e6f4`，commit `026e6f4`、
  dirty=false；48/48且output、physical和tier qualification有效。连续prefix为37,424，比LRU少320；
  goodput 2.98103 RPS、token throughput 3,195.67 tok/s，均低于LRU。候选在measurement内40次完成
  事件实际淘汰371个key，并完成1次10-block SSD promotion，证明失败来自策略语义而非hook未触发。
  原始事件的41/372包含后置output probe，不进入正式汇总。逐请求净差为
  cpu-c08 -16、recall b06 +80、a08 -64、a09 -304、b09 -16；按停止条件退役且不重复。
- completion-aging Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-staging-20e26e1`，commit `20e26e1`、dirty=false；
  48/48且output、physical和tier qualification有效，58个summary事件把625/625 blocks实际移老。连续
  prefix 38,016，比LRU多272；goodput 2.96634 RPS、token throughput 3,179.92 tok/s，均低约0.53%，
  TTFT P95 119.714 ms。SSD完成写58 jobs/625 blocks、load 8 jobs，5个recall请求实际发生SSD promotion；
  drop incoming 240、repeat writes 137，但overlap中位/末值142/150未降。按全部继续条件判定No-Go。
- triple-only completion Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-triple-completion-1b81e6b`，commit `1b81e6b`、
  dirty=false；48/48且output、physical和tier资格有效。552个三重组实际stage、67个GPU-absent组跳过，
  但prefix仍为38,016且逐请求与broad aging相同；7次SSD load、goodput 2.96947 RPS、token throughput
  3,183.27 tok/s、TTFT P95 115.780 ms均未守住LRU。候选No-Go并退役，不调整membership时机或阈值。
- parent-edge frontier Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-parent-frontier-b9929e2`，commit `b9929e2`、
  dirty=false；48/48且output、physical有效，连续prefix 37,712比LRU少32。SSD正式114次completion只
  写入120个唯一块，118个nonroot append、1,684个parent-missing defer、0个leaf victim、0次SSD load；
  tier因未观察到recall SSD promotion而无效。吞吐虽高0.111%、TTFT P95低18.17%，仍按预写主指标和
  动作密度停止条件No-Go。
- exclusive handoff Fast authority为
  `/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-exclusive-6832b2a`，commit `6832b2a`、
  dirty=false；48/48且output、physical、tier均有效。3个正式handoff各发布并释放1 block且free-list
  增量一致，其中1个released key进入后续SSD load；总load 2 blocks。prefix为37,744，goodput
  2.97823 RPS、token throughput 3,192.66 tok/s、TTFT P95 104.677 ms，按全部继续条件No-Go。
- 不重复LRU，不扫描rate/seed/survival阈值。hook-off若没有恢复至少当前1,056-token缺口，停止GPU
  selector方向并隔离CPU tier exchange；修复后的chain若未严格超过37,744 tokens或吞吐低于基线，
  停止该候选，不写阈值微补丁。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
- phase 是执行 barrier；下一 phase 的任何请求不得早于上一 phase 全部完成。
- reuse 分母只使用 tokenizer 验证的完整 block LCP；缺少 cached detail 或 external telemetry 时 N/A。
- tier workload 的 nominal GPU/CPU/SSD 区间只用于设计校验；正式资格还必须同时观测到完成的 SSD
  store，以及 recall 请求对应的 `ssd_promotion`，否则结果标记为 tier pressure 不合格。
