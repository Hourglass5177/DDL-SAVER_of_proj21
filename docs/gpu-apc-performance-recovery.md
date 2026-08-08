# GPU APC 性能回退审计与修复计划

## 结论

当前 `tier-growing-recall` Fast No-Go 是真实的。固定点没有再次犯旧 workload/trace 的核心错误；
首要结构缺陷位于 production GPU victim adapter：

1. adapter 先按 `cpu_ready -> ssd_ready -> unbacked` 分桶；
2. chain engine 只在单个桶内排序；
3. engine 即使返回 hard-LRU fallback，adapter 仍在当前桶内选择 victim并返回 custom plan，而不是
   交还 vLLM 全局 free-queue LRU。

因此 backing tier 被错误提升为无限权重的主排序。CPU frontier 倾向保存前缀前部，GPU tier-first
又优先驱逐已有 backing 的块，导致本应留在 GPU 的早期连续 prefix 被换成 CPU/SSD 恢复，甚至在
后续增长请求中形成更早的首缺口。

本轮修复只追求可测性能，不改 allocator/ref count 所有权，不重写 scheduler/cache manager，不增加
新 hash、SHA、fingerprint、schema 或防御性门禁。

## 已闭合证据

authority 为 commit `018b2a6` 的原生 LRU/chain run，以及 `b52d4eb` 的策略无关
`any_external` 离线资格结果。两边均使用 Qwen3-4B、48 请求、3 RPS、
GPU/CPU/SSD=160/192/224 blocks，48/48 成功，trace、模型、arrival、geometry 和资源合同一致。

| 指标 | LRU | Chain | Chain - LRU |
|---|---:|---:|---:|
| GPU-local连续prefix | 35,744 | 30,544 | -5,200 tokens |
| 完整external load | 2,000 | 6,144 | +4,144 tokens |
| 总连续物理prefix | 37,744 | 36,688 | -1,056 tokens |
| 物理复用率 | 92.2566% | 89.6754% | -2.5812 pp |
| request goodput | 2.9821 | 2.9425 RPS | -1.328% |
| total-token throughput | 3,196.85 | 3,154.38 tok/s | -1.328% |
| TTFT P95 | 95.62 | 163.82 ms | +68.20 ms |
| E2E P95 | 400.75 | 465.41 ms | +64.66 ms |

物理差额集中在 11/48 个请求。按阶段分解，`gpu-fit` 持平，`cpu-spill`、
`ssd-spill`、`recall` 分别减少 512、272、272 tokens。首批差额出现在 CPU C/D turn 06，
当时仍主要是 evidence-insufficient hard-LRU fallback，证明回退先于 active takeover，不能只归咎
EWMA 参数或学习速度。

chain 共执行 118 次 victim decision，处理 7,404 个候选、需求 947 blocks，应用 771 个 custom
victims，其中 35 次标记为 fallback。GPU admission 处理 1,259 blocks，全部 admitted；当前
admission 没有选择收益。

## 责任边界

### 已证实

- 当前 adapter 的 fallback 不等于全局原生 LRU。
- GPU-local 少 5,200 tokens、external 多 4,144 tokens，跨层移动是主要延迟来源。
- admission 全量接受，只增加 Python 调用、对象构造和遥测。
- backing classification 在一次 victim 调用中为遥测和选择重复计算。
- `demoted_blocks` 当前表示“逐出时已有 backing”，并不表示 hook 执行了 demote I/O。
- request goodput与request throughput在48/48都满足SLO时是同一 makespan 的重复表达；
  total-token throughput的分子也固定。

### GPU hook因果消融已闭合

commit `dd58189`只停止注册GPU hook，CPU chain ranking、tier exchange、SSD、模型、trace、
arrival和geometry全部保持不变。单次原生run把连续物理prefix从36,688完整恢复到37,744，精确等于
LRU；total-token throughput为3,196.44 tok/s，与LRU 3,196.85只差0.013%，TTFT也回到接近LRU的
区间。因此1,056-token物理回退来自GPU adapter总体，而不是CPU/SSD策略的独立回退。

该消融关闭了victim、admission、access与相关遥测，不能只凭消融把全部差额分给tier-first一行代码；
不过静态时序已经证明最早损失发生在adapter改写后的fallback，故全局victim语义仍是第一修复项，
空admission和热路径成本紧随其后。

### 不是当前根因

- 两边均48/48成功，失败请求没有制造吞吐差额。
- 物理reducer使用相同40,912 eligible tokens，并只接受GPU-local或完整且真实完成GPU load的
  CPU/SSD位置。
- admission没有绕过任何块；custom和native victim不会在同一次allocation中双重执行。
- 当前workload具有真实parent增长、phase barrier和三层压力，不是旧平坦重复trace。

## 全部已发现缺陷

### P0：先修的结构性缺陷

1. **tier-first victim排序破坏全局LRU fallback。**
   删除选择前分桶；完整64-window只投影和排序一次。engine返回fallback时adapter必须返回
   `None`，由vLLM原生free queue决定victim。
2. **backing状态被当作无限优先级。**
   takeover后仍以chain survival为主序；backing只能作为有限恢复成本或最终tie-break，不能让冷的
   可恢复前缀无条件压过更热的GPU-local前缀。
3. **GPU与CPU策略组件没有实验隔离。**
   先做一次短生命周期、clean commit的GPU-hook-off消融，不增加永久公开模式；消融完成后立即进入
   正式修复。

### P1：同一热路径上的性能与语义漏洞

4. **GPU admission是空操作。**
   当前全部accept，应取消admission回调注册以及vLLM侧candidate/mask/close构造；保留victim和access
   hook。以后只有存在真实bypass策略且固定点获益时才恢复。
5. **候选投影重复。**
   backing class、content grouping、logical position和key转换一次完成，选择与summary遥测复用同一
   投影；不再为metrics重复扫描64窗口。
6. **fallback仍支付完整Python策略成本。**
   generation缺失、低压力或证据不足应尽早返回；只有takeover active才构造chain排序所需的完整对象。
7. **逐调用JSON遥测侵入scheduler热路径。**
   Fast默认只保留内存计数与延迟聚合；逐victim候选位置和reason明细只在diagnostic运行输出。物理
   load/store终态仍即时保留。
8. **native fallback训练语义不明确。**
   evidence-LRU的真实eviction/recall可以形成接管证据；窗口不完整、owner缺失和超64申请等非策略
   fallback不能混入学习。native applied closure必须携带最小reason/disposition，不能把全部原生逐出
   都视为同一种训练样本。
9. **动作遥测命名错误。**
   `demoted_blocks`改为真实含义`backed_evicted_blocks`；只有实际发生跨层写入才称demote。
   decision为`None`不能同时写成custom success。
10. **CPU tier exchange与GPU recoverability形成反馈环。**
    GPU全局排序修复后，比较hook-off与hook-on的`cpu_ready`比例、external blocks和SSD时序；
    若GPU已恢复而CPU路径仍回退，再单独修exchange，不能同时改公式掩盖责任。
11. **访问反馈存在批量对象成本。**
    vLLM只传本次真实cached span；adapter批量接收位置/key，避免重复tuple、`OffloadKey`和状态查找。
    是否继续下沉到vLLM侧轻量结构由selector/event漏斗实测决定。
12. **固定64窗口与大申请/多KV group边界没有统一训练口径。**
    当前Qwen单group继续走64窗口；大申请和hybrid保持原生vLLM，不在本轮复制allocator。它们的
    fallback不参与chain学习，后续只有出现真实模型需求才扩展hook。
13. **blank-only allocation仍扫描完整64窗口。**
    vLLM先检查原生将取的前`n`项；全blank时直接走原生快速分配。只有确实需要cached victim且
    `n<=64`才扩展窗口并进入Python selector。若队首混有cached块但窗口内已有足够blank块，则直接
    摘取blank并保留cached块，不能退回`popleft_n`误逐出有效前缀。
14. **CPU eviction使用全局current generation。**
    并发promotion scan可能让较早请求借用最后一次lookup请求的owner。store/promotion必须把明确的
    request generation随一次exact eviction plan传递，不能依赖可被覆盖的全局owner。
15. **deferred backing burst计数失效。**
    deferred模式的`backing_tier`恒为None，导致recent-store blocks恒为零；reserve target又按
    schedule step衰减。应按本次新接受且原先非resident的块更新EWMA，只在store事件衰减。
16. **无backing工作时仍读取tier stats并扫描coordinator state。**
    schedule end先用O(1) pressure、urgent和active状态判断；只有pressure active或存在urgent工作时
    才读取完整stats和reserve counts。
17. **GPU状态与请求trace存在无收益常驻成本。**
    GPU engine request在首次真实GPU access时再懒启动；删除不参与决策的gpu-resident镜像、
    step/last-access、空stats回调和只写不读的store-cost状态。若profile仍显示容器成本，再合并
    request trace的OrderedDict/list/cursor。

### P2：测量与覆盖漏洞

18. **当前只有每策略一轮。**
    Fast先看确定的物理prefix；只有转正才重复一次candidate以估计timing稳定性。
19. **phase barrier放大少数尾延迟。**
    保留该语义，但同时报告phase span、dispatch lag和逐请求TTFT，不能把传播后的makespan当成三份
    独立吞吐证据。
20. **四个非target请求文本跨run不同。**
    保持稳定同边界target作为硬正确性；其余文本差异继续报告为diagnostic，不把低精度生成波动扩成
    全请求门禁。
21. **当前固定点短且只有一次最终recall。**
    它足以判定本次GPU/CPU/SSD结构修复，但不能代替conversation、agent branch、stable、drift和容量
    边界。
22. **旧正收益不可继承。**
    单层455-block replay、旧平坦重复原生trace和不安全TierJoint geometry只作历史诊断，不参与新
    candidate资格。

## 目标热路径

```text
vLLM oldest free queue (<=64 physical candidates)
          |
          | no owner / incomplete / low evidence
          +------------------------------------> native LRU
          |
          | takeover active
          v
one projection: content + group + position + backing cost
          |
global chain-survival ranking
          |
exact selected handles ----vLLM applies----> selected/applied closure
          |
request terminal commit + physical recall feedback
```

原则是默认路径比当前更短：不注册空admission，不预分tier，不重复投影，不为summary序列化候选列表。
只有接管已激活时才支付chain排序成本。

## 自动执行计划

### 阶段A：因果消融（已完成）

- 在独立clean commit中只停止注册GPU hook；保留chain的CPU ranking、tier exchange、SSD和全部参数。
- 继承现有LRU，不重跑；运行一次相同`tier-growing-recall`。
- 主指标：连续物理prefix；诊断：GPU-local/external来源、TTFT和hook funnel。
- 实测恢复1,056 tokens，GPU adapter责任闭合；不进入CPU exchange分支。

### 阶段B：修复GPU victim语义

- production adapter删除tier-first循环，对完整窗口全局调用engine一次。
- low-pressure/evidence/incomplete fallback直接返回native LRU。
- takeover后将backing成本限制为tie-break或小于chain heat的次级项。
- selected/applied、abort和request terminal语义保持不变。
- 聚焦测试只覆盖：跨tier全局LRU、fallback返回native、takeover全局选择、64窗口、完整group、
  actual applied closure。

### 阶段C：压缩热路径

- 拆开victim与admission注册，移除全accept admission路径。
- blank-only allocation在vLLM内直接走原生快速路径，不构造64-window。
- 合并candidate projection与遥测计数。
- summary只累计整数；diagnostic才保留positions/reasons。
- 用本地micro benchmark比较单次64-candidate selector延迟和对象分配；目标是P95不超过原生LRU
  adapter成本的2倍，并显著低于当前chain。

当前结构补丁的同进程10,000次微基准为：证据不足直接回原生LRU平均`0.50 us`、P95
`0.54 us`；接管激活后的64-candidate全局排序平均`238.69 us`、P95 `424.12 us`。这组数字只用于
比较Python selector路径，不替代云端scheduler wall或端到端吞吐。

### 阶段D：固定点Fast

- 使用与authority完全相同的Qwen3-4B、48请求、3 RPS、160/192/224 blocks。
- LRU只读继承；修复后的chain运行一次。
- 继续条件：
  - 物理连续prefix严格高于37,744 tokens；
  - total-token throughput不低于3,196.85 tok/s；
  - 48/48成功，稳定target输出与同边界GPU reference一致；
  - external来源全部为完整payload且真实GPU load；
  - fallback/事件漏斗能解释选择，不能出现隐藏native/custom双动作。
- 任一失败停止，不扫rate、capacity、seed或survival阈值。只允许修一次明确的同义实现错误。

commit `7d831e8`的单次Fast已完成：48/48成功，输出、物理来源和tier pressure均有效；连续物理
prefix为`37,744/40,912`，与LRU完全相同，total-token throughput为`3,184.72 tok/s`，比LRU
`3,196.85 tok/s`低`0.379%`。因此adapter回退已消除，但该候选未达到“严格高于LRU”的继续条件，
不得直接进入重复run或capacity boundary。

两边GPU-local均为`35,744 tokens`、external均为`2,000 tokens`。仅4个请求不同：
`cpu-c-turn-08 -16`、recall的`gpu-a-turn-06 +64`、`gpu-b-turn-06 +16`、`gpu-a-turn-08 -64`，
正负在phase间完全抵消。95次workload victim decision中77次为原生evidence fallback、18次为真实
takeover；后者只有B-turn-07附近兑现一次Ghost recall，其余发生在请求已形成或external load之后。
这说明下一瓶颈是决策时机和动作空间，而不是takeover阈值。

进一步沿vLLM时序审计发现，更短的首要修复不是恢复选择性admission，而是补齐GPU完整块的访问
生命周期：admission关闭后，GPU-local hit仍会stage，但新计算块和external promotion后首次写入APC
catalog的块没有进入GPU chain。结果是第一次真实external recall不能关闭GPU Ghost，必须等下一请求
再次GPU-local命中才产生证据，恰好晚一轮。

生命周期修复在`cache_full_blocks()`只stage真正发布的非null、非masked、未bypass完整块；普通计算仍
等待model output后complete，成功external load则在ready后complete。它不改变allocator、ref count、
公式或tier状态，也不使用CPU eviction证据激活GPU。

### 阶段E：GPU materialization生命周期

- 增加非admission的`stage_new_blocks`回调，复用既有request generation、content去重和completion
  cursor。
- normal compute只在model output后完成；成功external load可在cache publish后立即完成；abort只
  丢弃pending chain。
- 本地GPU hook、chain核心和CPU owner聚焦测试共47项通过。
- 仍只允许一次同边界Fast；必须严格超过37,744 tokens并满足3,196.85 tok/s吞吐guardrail，否则
  停止lifecycle候选，升级到request/group级keep/demote/drop规划。

### 阶段F：CPU/SSD跨层修复

只有GPU修复Fast通过，或hook-off消融证明CPU路径仍有独立回退时进入：

- 把tier exchange从“是否可恢复”改成真实迁移收益：GPU保留价值、CPU容量、SSD写入与未来promotion
  成本统一为有限成本，不再形成相互强化的硬优先级。
- 修复CPU eviction的request generation所有权、deferred burst EWMA和无工作时的backing快速返回。
- 检查CPU→SSD overlap、写放大、pending jobs/bytes、promotion flight等待和首缺口；只修观测到的
  最大瓶颈。
- 数据面完整批次发布、CRC32、slot引用、并发上限和promotion fail-open保持不变。

### 阶段G：Candidate与比赛目标

Fast通过后才：

1. 重复一次chain固定点，LRU继续继承；
2. 运行正式capacity boundary，第一主指标为有效上下文扩展倍数且必须严格大于1；
3. 验证最大working set下total-token throughput严格高于LRU且物理prefix不回退；
4. 运行最小heldout：conversation growing、agent branching、stable与drift各一个；不得根据heldout
   调参；
5. 最终候选才执行Release测试和实际触及的数据面原生资格。

## 工作流与所有权

- 主Agent负责文档、跨模块集成、Git、SSH、云端进程和最终A/B。
- 架构Agent只负责GPU/vLLM hook与coordinator的高风险设计复核。
- 实现Agent按不重叠文件拆分：GPU adapter/vLLM patch；metrics/runner；测试。
- tester负责数值复算、micro benchmark和原生工件，不重复实现审阅。
- 独立reader持续反证workload/trace/measurement，不参与候选代码。

每一阶段只保留baseline、best candidate和last failure。不得用新增rubric、schema、测试矩阵或文档
代替实际物理prefix、有效上下文和吞吐收益。
