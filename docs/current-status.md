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
  pre-forward demote及CPU/SSD placement候选均已由原生Fast证伪并退役。
- 固定率INT4与SSD-exclusive CPU staging均已严格No-Go并退役；不得恢复或扫描bit width、dtype、
  backend、release比例、水位、rate、seed或capacity。
- 通用测量修复保留：动态真实source输出target、实际physical/logical页字节geometry、现有工件
  capacity assessor；isolation现在核对真实来源、成功状态和相同token边界，不再把串行CPU重放当作
  SSD证据。

## 最新原生结论

独立FP8压缩资格在commit `98b8ece`完成，工件为
`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`。BF16 identity继续只读继承；两者同Qwen3-4B、trace、
60请求、3 RPS、GPU blocks 160和相同CPU/SSD字节预算，均60/60。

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
boundary输出与同server GPU reference一致；页和160/372/434 geometry有效。压缩资格通过，FP8修复
保留并成为后续策略共同数据面。静态逻辑容量上界576→966约1.677倍属于压缩收益，不属于策略收益。
该单点raw吞吐提高1.42%，不能冒充稳健均值；冻结SLO goodput仍未通过，作为次级诊断保留。

阶段M的exclusive release/write-around仍严格No-Go并已退役；它的失败根因仍是SSD promotion必须先占
CPU resident slot。旧截断FP8工件只作P0诊断，不再作为baseline。

## 当前唯一任务

回到三级迁移策略主线。共同baseline固定为上述修复后FP8 LRU；候选必须使用相同FP8、1,216,512-byte
页、模型/trace/arrival、GPU/CPU/SSD字节预算和160/372/434 geometry。阶段O/P/Q已经分别证伪CPU
scan-ahead、nonresident direct staging和promotion-coupled三对象轮换。保留已经闭合的最小GPU APC
alternate-victim API，但退役Stage Q专用shadow adapter。Stage R/S进一步证明释放或按需覆盖promotion
后的SSD副本会被CPU eviction原样写回。当前只实现上述reciprocal CPU victim，补齐“逐出已有SSD副本的
B而不是回写I”的缺失动作；不恢复此前失败机制。

阶段O的`ssd-backed-victim-scan-ahead.v1`已由唯一原生Fast严格No-Go并从活跃代码退役。它确实触发
28次、选择2,032个SSD-backed CPU块，把measurement SSD backing从2,203降至1,786块（-18.93%），
但把SSD load从167放大到754块、promotion fallback从0增至4，说明它提前驱逐了后续仍热的CPU副本。

| 指标 | FP8 LRU baseline | scan-ahead | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 16,368 | -2,304 / -12.34% |
| token throughput | 4,403.554 tok/s | 4,187.445 tok/s | -4.91% |
| request throughput | 2.596435 RPS | 2.469013 RPS | -4.91% |
| SSD backing | 82 jobs / 2,203 blocks | 54 / 1,786 | -28 / -417 |
| SSD load | 3 jobs / 167 blocks | 11 / 754 | +8 / +587 |
| promotion fallback | 0 | 4 | +4 |

两边均60/60，但candidate的target 0025不再有cache boundary，正式source/output资格失败；TTFT/E2E P95
还分别回退42.31%/28.92%。这不是SSD payload或执行失败，而是placement动作与未来热度相反。不得重跑、
增加scan参数或用局部`avoided_backing_blocks`冒充端到端净收益。

阶段P的`ssd-direct-gpu-staging.v1`也已完成唯一原生Fast并严格No-Go，工件为
`/root/autodl-tmp/ssd-direct-gpu-staging-fast-524fddf/lru`。它真实绕过CPU resident：6个job、472块、
574,193,664 bytes的reserve/ready/release全部闭合；0025/0027/0030/0034/0047/0059分别direct加载
100/34/100/100/69/69块。60/60、输出和0025同boundary SSD来源有效。

| 指标 | FP8 LRU baseline | direct staging | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 19,248 | +576 / +3.085% |
| 全phase连续prefix | 40,368 | 42,048 | +1,680 |
| token throughput | 4,403.554 tok/s | 4,369.156 tok/s | -0.7812% |
| request throughput | 2.596435 RPS | 2.576153 RPS | -0.7812% |
| SSD load | 3 jobs / 167 blocks | 6 / 472 | +3 / +305 |
| promotion fallback | 0 | 1 | +1 |
| TTFT/E2E P95 | 640.590/936.255 ms | 702.862/996.226 ms | +9.72%/+6.40% |

direct staging确实释放了CPU slot并提高prefix，但把本可复用的CPU resident变成nonresident，随后重复
从SSD读，进程树RSS峰值还从4,529,840,128升至5,533,331,456 bytes。吞吐和fallback硬条件失败，不能
用局部prefix收益掩盖净回退；该实现、CLI和专用测试已从活跃树退役，不扫staging参数或扩展mixed
source。历史提交和失败工件保留。

## 本轮书面 Go

Stage S `promotion-leased-ssd-victim.v1`在commit `4a131aa`完成唯一原生Fast，工件为
`/root/autodl-tmp/promotion-leased-ssd-victim-fast-4a131aa/lru`。60/60、0025真实SSD source、完整GPU
load和同1,600-token boundary输出有效；100 blocks真实完成不同key payload覆盖和lower-tier union gain，
提前原样回写为0。但这100 blocks随后全部demote backed并真实CPU eviction applied，净placement收益
归零。

| 指标 | FP8 LRU baseline | Stage S | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 17,600 | -1,072 / -5.74% |
| 全phase连续prefix | 40,368 | 39,296 | -1,072 |
| token throughput | 4,403.554 tok/s | 4,401.861 tok/s | -0.0385% |
| request throughput | 2.596435 RPS | 2.595437 RPS | -0.0385% |
| SSD load | 3 jobs / 167 blocks | 1 / 100 | -2 / -67 |
| SSD store | 82 jobs / 2,203 blocks | 76 / 2,236 | -6 / +33 |
| promotion fallback | 0 | 3 | +3 |

prefix只在0027/0051分别回退544/528 tokens，三个fallback均为`cpu_allocation_unavailable`。根因是
CPU policy只会把当前I写回SSD再逐出I，丢失了“不同key B刚刚占用I的SSD槽、且B仍有CPU+SSD副本”的
因果关系。Stage S实现、CLI、summary和专用测试已退役；不重跑或调lease参数。

下一唯一候选为`reciprocal-cpu-victim.v1`。SSD用B成功覆盖promotion lease I时保存短生命周期I↔B
配对；I成为CPU eviction blocker时，若对应完整B组已经SSD-ready、CPU-ready、ref0且不受保护，CPU
policy直接逐出B的CPU副本。最终I留CPU、B留SSD，释放同量CPU槽，不写I、不读B、不改变三级union；
B不可用时严格走原demote fallback。只对当前blocker做pair的O(1)查询，不扫描resident、不增加ranker、
等待或DMA。

0027的首个fallback发生在9.601s，早于首个normal demote的10.515s；但此时已有66个配对B完成SSD
发布。故promotion首次原子reserve失败时，候选还会从ready pair取足完整B组，经vLLM allocator owner
窄接口一次性释放B的CPU副本，并在同一调用内只重做一次reserve。不足时不partial、不等待、不循环。
该动作由真实I→B槽交换和真实promotion缺槽共同触发，不恢复Stage M对所有SSD-backed内容的无条件
release/write-around。

- baseline继续只读继承FP8 LRU；候选使用相同codec、页、模型、60请求、3 RPS、trace、字节预算和
  160/372/434 geometry。
- Stage S raw中三批I blocker为29/38/33 blocks；同job B在demote前完整发布为29/36/33。坚持整批原子、
  不等待pending，第1/3批预证62-block normal reciprocal动作；0027 promotion failure前另有66个B已
  发布，可在owner的ready/ref0检查通过后闭合pressure release。
- Fast必须`reciprocal_applied_blocks>0`，score prefix严格高于18,672，token/request throughput不低于
  4,403.554 tok/s和2.596435 RPS，fallback=0，SSD load/store不超过3/167和82/2,203；60/60、0025
  真实SSD source、完整GPU load和同boundary输出保持。
- 任一主条件失败即退役，不把selected、pair-ready或避免回写计为端到端收益，不追加等待、partial、
  参数、rate、seed或capacity。

Stage T实现与终审已闭合。SSD reservation按真实被覆盖slot形成完整I↔B，只有同job B完整payload发布
才pair-ready；pending期间B被touch、失败或resource-skipped只取消pair并保留I为CPU-authoritative，
不得提前回写。normal eviction先恢复完整safe过滤，再做整批reciprocal；promotion pressure只调用一次
vLLM owner原子release并最多retry一次，首次失败的backing意图成功时丢弃、失败或异常时准确提交。
selected、ready、applied和persistent union gain分开计数，只有alternate lease避免真实SSD-only native
victim的applied动作计gain。111个受影响聚焦测试、compileall、diff hygiene、owner patch dry-run和
`docs/contest/`零改动检查通过；独立终审修复4项P1与1项P2后无未解决P0/P1/P2，可以进入唯一Fast。

Stage R `promotion-consumes-ssd-copy.v1`在commit `46eb6a4`完成，工件为
`/root/autodl-tmp/promotion-consumes-ssd-copy-fast-46eb6a4/lru`。它真实消费并立即释放100个完整SSD槽，
active-ref退休槽为0，但这100块随后全部被deferred backing写回，净容量收益为0；SSD backing虽然从
82 jobs降为78 jobs，实际写块却从2,203增至2,297。

| 指标 | FP8 LRU baseline | Stage R | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 16,000 | -2,672 / -14.31% |
| 全phase连续prefix | 40,368 | 37,696 | -2,672 |
| token throughput | 4,403.554 tok/s | 4,373.419 tok/s | -0.684% |
| request throughput | 2.596435 RPS | 2.578667 RPS | -0.684% |
| SSD load | 3 jobs / 167 blocks | 1 / 100 | -2 / -67 |
| promotion fallback | 0 | 4 | +4 |

60/60和target 0025真实SSD来源、完整GPU load、同1,600-token boundary输出有效；4次fallback均为
`cpu_allocation_unavailable`。结果同时违反prefix、吞吐、fallback和rewrite停止条件，不重跑、不扫
水位/延迟/容量。Stage R实现、CLI、summary与专用测试已从活跃树退役，提交和原始工件保留。

Stage Q唯一shadow诊断在commit `78624cd`完成，工件为
`/root/autodl-tmp/gpu-rotation-shadow-fast-78624cd/lru`。60/60、物理prefix、target 0025的真实SSD来源、
同1,600-token boundary输出、selected=native及selected=applied均有效，但score可配对完整组为0：0025
的100-block promotion走原生大批量路径，没有victim call；0027的34-block call观察到1个CPU duplicate
候选组，却没有GPU-only原生victim组。不得实现真实槽handoff或通过放大窗口、放宽N/V资格来挽救该候选。

shadow热路径还把SSD promotion从baseline的3 jobs/167 blocks变为2/134，并产生3次
`promotion_fallback`；score连续prefix从18,672降至16,544（-2,128），全phase从40,368降至38,240。
token throughput虽从4,403.554微升至4,417.201 tok/s（+0.31%），但这只是无策略动作的单次时序扰动，
不能作为收益。该结果说明Python victim窗口扫描本身足以改变promotion readiness；后续候选不得在
allocator热路径做同类resident状态查询。

## 下一步

提交Stage S No-Go与退役检查点；实现、审计并同步reciprocal CPU victim，云端聚焦测试通过后只运行
上述唯一Fast。LRU继续只读继承，不运行第二次或参数扫。

## 停止条件

- 不得重跑阶段M/O、恢复exclusive release/write-around/scan-ahead或改成比例/水位微调。
- 不再运行BF16↔FP8或其它dtype/codec压缩实验。
- 不恢复direct staging、scan-ahead或此前失败的custom takeover、union-preserving、pre-forward demote、
  selective admission。
- 不恢复Stage R/S的无条件SSD副本消费；reciprocal B不满足完整ready/ref0条件时只允许继承原demote。
- 不实现Stage Q槽handoff，不放大victim窗口或放宽GPU-only/CPU-duplicate资格来制造配对。
- 新候选若没有真实alternate victim动作，或不能完成完整payload GPU load及同boundary输出，立即停止。
- 原生Fast若prefix或吞吐低于共同FP8 baseline，按实No-Go；只允许同义实现错误修一次，不追加矩阵。
- 后续策略A/B必须同dtype、同页大小和同geometry；不复制scheduler/allocator，不直接改GPU ref count。
