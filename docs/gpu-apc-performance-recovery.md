# GPU APC 性能回退审计与修复计划

## 结论

截至阶段M，旧 workload/trace 缺陷、GPU custom victim/admission、CPU/SSD placement、固定率INT4、
原生FP8和promotion后CPU独占释放均已由原生固定点区分。production GPU APC继续使用vLLM原生LRU；
已失败的custom hook和placement候选不再留在公开热路径。

唯一产生显著容量收益的结构动作是vLLM原生`fp8_per_token_head`：物理页从2,359,296降到1,216,512
bytes，同字节预算下CPU/SSD槽位从192/224升到372/434，score-phase连续复用从12.7553%升到
43.1013%，请求吞吐只下降1.2573%。但审计随后定位出一个早于阶段M的P0：锁定vLLM把完整raw页映射
到worker后，DMA descriptor仍使用不含内联per-token/head scale的`real_page_size_bytes`。每层每块
实际只复制32,768/33,792 bytes；Qwen3-4B的36层每个逻辑块共少搬36,864 bytes。此前FP8性能数值
仍可作为错误版本的诊断对照，不能再作为正确数据面的baseline。

阶段M已经证明“SSD有副本就立刻释放CPU”与当前数据面不兼容。168块promotion staging释放和541块
write-around都真实执行，但SSD→GPU仍必须先占CPU staging；结果recall连续prefix再少2,352 tokens、
fallback从2增到4、吞吐下降0.667%。动态SSD target的live输出也未与GPU reference一致。该方向是
结构性No-Go，不是动作没有生效或trace不同步；实现、公开CLI和vLLM release API均退役，原生失败
工件保留。

阶段M没有制造该输出错误：baseline与candidate的request 0025都经SSD promotion得到相同错误文本，
每个run内部的store→load key/size/CRC与GPU-load事件均闭合。SSD完整保存并恢复的是已经被GPU→CPU
截断的snapshot；CRC只能证明SSD I/O没有再次损坏它。当前首要任务因此不是直接复制scheduler实现
SSD→GPU，而是先修复这条共享的GPU↔CPU字节路径，恢复完整payload底线，再重测FP8实际收益。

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

commit `2099f5c`的单次Fast已经证伪该候选作为独立性能方向：物理prefix仍为`37,744`，但Ghost
recall从135增至323、fallback从77降至30、takeover从18增至73，说明生命周期确实提前了反馈；SSD
promotion从2次恢复为LRU同样的1次，吞吐恢复到`3,193.42 tok/s`，仅比LRU低`0.107%`。73次接管仍
没有增加任何物理token，因此不再改证据或EWMA，下一步正式升级为三级request/group级
keep/demote/drop动作规划。

### 第二轮根因：策略在重排副本，没有扩大三级唯一工作集

`2099f5c`的457个custom victim按逐出瞬间的真实backing状态分为：333个`cpu_ready`、8个
`ssd_ready`和116个`unbacked`。前两类只删除GPU重复副本，最后一类会删除GPU/CPU/SSD中的唯一
副本。当前chain并未把“native本会丢唯一副本”作为接管前提，也允许custom plan主动选择
`unbacked`；因此73次takeover可以显著改变Ghost状态，却不保证增加三级缓存的union working set。

逐请求差异进一步证实问题不在GPU-local命中：相对LRU只有`cpu-c-turn-08 -16`、recall的
`gpu-b-turn-06 +80`和`gpu-a-turn-08 -64`，GPU-local部分均相同，差额全部来自external
continuity，最终净值仍为零。当前最大瓶颈是副本布局和下层连续性，不是学习速度。

vLLM数据路径审计还闭合了两个易误判点：

- 当前`demoted_blocks`只表示“逐出GPU时已经存在CPU或SSD副本”，hook本身没有执行GPU→CPU复制；
- 正常GPU→CPU store并非只在request finish发生。scheduler每步为新完成prompt block准备store，
  worker在后续step启动复制；request finish只保护尚未发出的GPU源block。eager模式成功写CPU后还会
  级联写SSD，所以大量CPU→SSD重叠是当前inclusive层级的自然结果，不是更多唯一容量。

真实的eviction-time demote技术上可行，但现有hook只拿到逻辑handle/key，worker才拥有GPU tensor。
若要复制刚被选中的unbacked victim，必须把其瞬时physical block ID通过scheduler metadata送到
worker，并在下一次forward覆盖该slot之前同步完成GPU→CPU复制。这会增加pre-forward stall，不应在
尚未证明零复制placement收益前盲目加入。

### 阶段F：union-preserving完整组placement

本阶段先完成不新增I/O的数据布局改革。vLLM在64项窗口内同时告诉hook“若不接管，原生free queue
会逐出哪些handle”；coordinator按完整KV group比较native与custom对三级唯一内容的损失：

1. `KEEP_GPU`：不选该group；
2. `DEMOTE_CPU_READY`：CPU已有完整ready payload，只删除GPU重复副本；exact applied后把该CPU
   group提交现有urgent/deferred CPU→SSD backing，避免随后CPU eviction切断continuity；
3. `DROP_GPU_SSD_READY`：SSD已有完整payload，删除GPU重复副本且不新增I/O；
4. `MIXED_LOWER_READY`：完整group的每个member都至少在CPU或SSD之一ready；exact applied后只把
   尚无SSD副本的CPU member提交urgent backing；
5. `unbacked`不能成为custom victim，只能由native fallback按基线语义逐出。

只有同时满足以下三项才允许custom takeover，不新增可调参数：native plan至少会逐出一个在下层
没有ready副本的必需physical group member；窗口内完整backed group足以释放全部required units；
custom plan与native不同且预测
`union_gain_blocks > 0`。否则立即返回native。engine只在这些backed eligible groups上调用一次，
仍按chain survival决定保留价值；选择不完整group、selected/applied不一致或请求abort都不发布
Ghost或urgent backing。

对multi-KV group，native只丢一个必需member就会让整个logical block不可复用，因此baseline union
loss按logical content计一次，不能要求native逐出整个group才算loss。custom执行仍必须选择完整group，
且当前hook要求selected physical handles恰好等于required；若完整group无法精确满足requested units，
即使已识别native loss也必须fallback，不能多逐出物理块。

聚焦验证只覆盖native victim传递、混合blank/cached窗口、完整group、CPU-ready和SSD-ready动作、
backed不足fallback、exact closure与urgent backing。随后只运行一次相同Qwen3-4B固定点；LRU继续
继承。必须同时满足物理prefix严格高于37,744、吞吐不低于3,196.85 tok/s、48/48与输出/物理来源/
tier资格有效、custom unbacked恒为零且每个custom plan的union gain严格为正。失败即停止该同步
victim方向，不扫描阈值、rate、seed或capacity。

commit `e52a954`的单次原生Fast已证伪该零复制placement。48/48、输出、物理来源和tier资格均有效，
62次custom plan的421个applied victim全部已有ready lower-tier副本，`unbacked=0`，账面
`union_gain=312`；但连续物理prefix只有`37,440`，比LRU少304 tokens。GPU-local从35,744降到
33,696，external从2,000升到3,744，增加的1,744 external tokens没有覆盖损失的2,048 GPU-local
tokens。total-token throughput为`3,185.88 tok/s`，比LRU低0.343%；selector P95为810.56 us。

回退集中在ssd-spill的E/F turn-06（合计-272 tokens）和recall B-turn-07/A-turn-08；recall早期A/B
turn-06虽增加176 tokens，仍被后续首缺口抵消。说明“保住更多当前唯一content”不是未来连续prefix
的充分代理：该规则再次把backing变成无限优先级，可能为了保留永不再用的unbacked冷块而逐出马上
复用的GPU热副本，并产生额外lower-tier读取。该方向按预设条件终止，不重复run、不调阈值。

事件漏斗与这一因果一致：external load从LRU/`2099f5c`的125 blocks、2,000 tokens增至234 blocks、
3,744 tokens，完成事件从9/8次增至13次；CPU→SSD overlap相对`2099f5c`多22 blocks。E/F turn-06
本来分别有1,088 GPU-local tokens，placement在此前逐出位置51..59及2..9/67附近的backed热块，
随后只能恢复160 external tokens并在位置60/59出现首缺口，分别净损失128/144 tokens。selector自身
约3 ms的新增总成本不是主因，主要回退来自额外external load、lookup碎片和SSD写入。

### 阶段G：剩余CPU/SSD与热路径漏洞

placement固定点闭合后，无论其性能结果如何，都按证据次序收掉已经确认的正确性/效率漏洞，但每次
仍只改一个瓶颈：

1. native fallback只让真正的evidence-LRU selected→applied eviction参与Ghost训练；owner缺失、
   超64、窗口不完整等结构fallback不训练；
2. CPU primary把一次exact eviction plan的request generation显式传到底层，abort/rollback不再
   使用可被其他请求覆盖的全局generation，也不提交未clean结束的事务；
3. deferred backing burst按本次新接受且原先非resident的block更新，只在真实store事件衰减，不能
   继续读取恒为`None`的`backing_tier`；
4. schedule end在没有urgent/active pressure时O(1)返回，不读取完整tier stats、不扫描coordinator
   state；
5. 把`demoted_blocks`改成真实的`backed_evicted_blocks`或按placement action分别计数；summary只
   累计数值，候选位置明细仅在diagnostic保留；
6. 删除不参与决策的GPU residency镜像、空stats回调和只写不读状态；profile仍显示对象成本时才继续
   合并request trace容器。

union-preserving placement已经失败。下一项结构候选扩展hook的pre-forward urgent demotion
metadata：保持vLLM原生GPU LRU victim顺序，只为其中chain判断有未来价值、且下层无ready副本的完整
group预留CPU slot并同步GPU→CPU；其余native victim不增加I/O。复制完成后复用既有CPU→SSD路径。
这不再通过逐出GPU热副本换取账面union，而是在不改变GPU-local baseline顺序的前提下抢救原生本会
丢失的内容。必须在worker下一次forward覆盖旧physical slot之前完成复制，并用单次同边界Fast验证
新增external prefix能否覆盖同步stall；不能把所有unbacked victim无条件demote。

### pre-forward真降级实现与提交前审计

候选已经按上述边界实现，不再改写GPU replacement：vLLM仍直接执行原生`popleft_n`，hook只读取
oldest-64反事实窗口。chain选出的高价值对象若同时属于原生actual victim且下层没有ready副本，才在
actual applied闭合后申请CPU槽；CPU满时只精确融资oldest-64内ready、ref0且已有完整SSD副本的块。
同一scheduler step把物理GPU block ID和CPU block ID组合成一个preforward job，worker在
`execute_model()`最前端同步等待GPU→CPU复制，随后才更新请求状态、执行external load或forward。
逻辑window handle只参与chain排序，physical block ID只参与DMA。

独立审计在Fast前发现并修复两项实质漏洞：

1. 大于64 blocks的allocation原先因candidate窗口为空而上报空closure。现在仍禁止selector和demotion，
   但完整上报actual cached eviction并更新GPU residency；它属于结构fallback，不登记Ghost、不训练
   chain。
2. CPU槽原先在selected阶段预留，rare selected→applied不一致会白白逐出一个SSD-ready CPU副本。
   现在CPU融资只发生在actual applied交集之后，selected-only不改变CPU working set，复制时序仍在
   forward之前闭合。

同时恢复blank-only热路径：`num_blocks<=64`时先只看原生将取的前`n`项；没有cached victim便不扩展
64窗口、不构造policy对象、不调用hook，直接执行原生单遍allocation。只有前`n`项确有cached victim
才收集完整反事实窗口。最终聚焦组合65项通过，独立复核的两文件22项通过，vLLM patch reverse
dry-run和`git diff --check`通过。剩余非阻断成本是CPU满且一次降级`k`块时最多`O(k*64)`的短扫描；
真实DMA预计占主导，先由唯一Fast的decision wall和吞吐决定是否值得批量化，当前不预先扩写状态机。

commit `26597d7` 的唯一原生Fast已经证伪该动作候选。运行在同一Qwen3-4B、48请求、3 RPS、
GPU/CPU/SSD=160/192/224 blocks边界，48/48成功，输出、物理来源和tier pressure资格均有效。
115次decision中4次触发pre-forward demotion，共复制7个actual native victim；但连续物理prefix仍为
`37,744/40,912`，GPU-local/external仍为`35,744/2,000`，与LRU逐项相同。total-token throughput为
`3,191.94 tok/s`，比LRU `3,196.85`低约`0.154%`，decision P95为`705.25 us`。这证明同步复制路径
真实执行且没有破坏正确性，但总external仍与LRU同为2,000 tokens，7个抢救位置均未形成后续额外
连续external reuse；TTFT P95也从LRU的`95.62 ms`升至`113.65 ms`，新增DMA/selector成本未由命中
收益覆盖。按预设条件停止，不重复、不扫rate/seed/capacity/阈值，也不为此候选批量化CPU扫描。

### Fast后退役与阶段G收尾

失败动作没有留在production。`chain`不再绑定SAVER GPU hook，GPU admission与victim恢复vLLM原生
语义；preforward metadata、同步DMA、负job completion、CPU槽融资、SAVER GPU consumer、第二套GPU
chain engine及专用测试均已删除。锁定版vLLM只保留默认休眠的通用APC admission/access/victim插桩，
下一轮若有新的keep/demote/drop结构可复用该插入点；当前hook为`None`时在任何window/list构造前走
原生快路，blank与大于64 blocks的allocation也不回调。

同时关闭阶段G中已确认的正确性与热路径漏洞：

- connector只计算一次terminal disposition；clean finish才提交CPU chain并增加finished owner，abort
  清理请求状态并丢弃事务，GPU退役后不再有两套terminal状态。
- deferred backing不再读取deferred模式恒为`None`的`decision.backing_tier`，而是按真实
  `PrepareStoreOutput.keys_to_store`更新burst EWMA；reserve target成为纯读，衰减只发生在真实store
  事件。
- promotion检查后先读O(1) CPU pressure与urgent集合；low/mid idle和foreground request超预算均在
  tier stats、job list和全coordinator reserve scan之前返回。urgent与真实高压episode语义不变。

本地受影响聚焦回归52项通过，compileall、patch对pristine/installed的正反检查和`git diff --check`
通过；`cf6ee1f`同步到云端源码和安装态vLLM后，同一组GPU hook、manager、tier exchange与物理metrics
聚焦回归也是52项通过，云端仓库clean。该收尾不触及CPU/SSD allocator、tier exchange、完整块发布、
CRC32、promotion或物理指标，按修改面不再重复Qwen模型Fast；性能基线直接继承已经闭合的hook-off
authority。

### 阶段H：三层重复回收与stored-frontier漏洞

三层重复候选只在CPU oldest-64窗口内识别同时具有完整GPU resident与SSD ready副本的完整group，
并把它们排在probation和普通SSD-backed protected之前。它不启用GPU hook、不维护residency镜像，
只通过vLLM原生content map做O(1) membership查询。唯一Fast中8个事件实际回收53个group-occurrences，
物理prefix从LRU的37,744升至37,824（`+80`），说明动作和局部收益都是真实的；但request goodput从
2.98213降至2.97505 RPS，token throughput从3,196.85降至3,189.25 tok/s，两者均下降0.23747%。
因此该候选按预设条件No-Go，不重复、不扫描参数，production路径必须退役。

这次Fast暴露了更直接的staging-tier语义错误。48个测量事件中有3次`demote_pending`，每次都同时
部分接受前缀并拒绝protected incoming尾部，三次`drop_incoming_groups`合计至少72。当前manager先把
最旧unbacked protected resident加入urgent SSD backing，再把接受的子集传给CPU store；vLLM scheduler
随后无论结果为空，还是只包含接受子集，都会把该请求所有KV group的`next_stored_block_idx`推进到完整
offloadable frontier。也就是说，SSD backing虽然真实发生，被拒的incoming却已经被标为“处理完毕”，
不会像单元测试中手工调用第二次`prepare_store`那样自然重试。

下一候选修复调度语义而不扩写架构：计划一旦包含`demote_pending`，只提交现有urgent backing，不执行
任何部分CPU逐出或写入，并向scheduler返回暂不可存；stored frontier保持不动。后续调度步先由既有
`_maybe_process_finished_jobs`闭合SSD结果，再对同一完整frontier重新规划，backed resident此时可作为
真实victim，incoming才能被CPU接受。该路径不改GPU replacement、allocator/refcount、SSD payload、
promotion或队列上限，热路径仍为既有oldest-64 `O(64)`规划；没有pending时不增加新分支成本。

实现已经完成并保持单变量：失败的GPU membership查询与triple排序全部删除；pending事件改记
`retry_pending_groups`且不再冒充终态drop。聚焦测试同时覆盖首次defer零逐出、同request/frontier在
SSD ready后成功、accepted-prefix加pending-tail整批defer、first-touch终态drop，以及vLLM scheduler
收到`None`时不推进并在下一步提交同一key。35项聚焦回归、compileall、补丁正反检查和
`git diff --check`均通过；下一步只运行一次既定Qwen3-4B Fast，不叠加其他placement变化。

该唯一Fast严格No-Go。48/48、输出、物理来源和tier资格有效，但物理prefix只有37,104，比LRU少640，
其中recall少624；request/token throughput均低0.105%，TTFT P95高19.55%。6个请求进入retry，a06、
b06、a07、b07各重试32次仍无closure，只有a08和b08分别在6次、19次后闭合。measurement阶段153个
pending事件与153条scheduler `cannot store blocks`逐request完全一致；SSD完成写122，比LRU的75多
47。all-or-nothing虽然修复了frontier语义，却把一次容量冲突放大为逐step retry、warning和SSD竞争，
因此不能靠静音日志、缩短重试或partial-progress合同继续微调。该实现已退役，production恢复
hook-off与原CPU tier-exchange基线。

下一且最后一个CPU tier-exchange候选不再制造副本。free、probation与SSD-backed victim耗尽后，
把pending incoming和oldest-64内完整、ready、ref0的unbacked protected resident放入既有
chain-survival heat/position顺序做一次批量比较：incoming胜则直接逐出最弱resident并沿现有CPU store
写入，resident胜则终态drop incoming；无Ghost evidence时继承oldest LRU。该动作不发urgent backing、
不返回`None`、不改vLLM scheduler/allocator，也不增加SSD I/O。固定点已有3次冲突、至少72个incoming
group且后续仍有A/B增长请求，具备最便宜的证伪密度。若它不能同时严格增加prefix并守住LRU吞吐，
CPU tier-exchange策略方向终止，不再进入partial handshake或direct GPU staging。

实现保持上述单变量。共享chain核心只把既有`(heat, -position)`公式抽成只读批量ranking，policy一次
投影完整组；manager只有首轮计划出现原pending冲突时才排名，并用结果进行一次精确重规划。普通free、
probation与SSD-backed路径不调用ranking。incoming严格胜出时才形成exact resident victim；输或平局
终态drop tail；低压或Ghost evidence不足时逐出oldest resident并接受incoming，等价于CPU LRU。
新增summary仅包含direct-unbacked victim与terminal incoming drop两个计数。额外复杂度为一次
`O(K+64)`只读rank、最多一次`O(64 log 64)`resident排序和一次线性规划，无`K×64`扫描。聚焦回归
44项、compileall和`git diff --check`通过；下一步仍只有一次既定Fast。

唯一Fast证明该取舍真实但仍不合格。39个direct unbacked victim集中在recall a06/b06，pending与
scheduler `cannot store blocks`均为0；SSD store event从LRU的75降至52，goodput/token throughput
提高0.184%，TTFT P95降低6.79%。但物理prefix只有37,632，比LRU少112；SSD load为0，recall没有
promotion，tier qualification失败。逐请求只有cpu-c08少16、recall b06少80、a08少16，其余45个
请求不变。减少写放大确实改善吞吐，但直接丢失unbacked resident切断了跨层recall，因此该候选No-Go
并已退役，CPU tier-exchange策略方向终止。

下一结构问题转移到SSD自身：在维持较低写入量的同时，SSD admission/victim必须保留未来recall会形成
连续prefix的完整链，而不是靠CPU conflict创建更多副本。先只读审计现有SSD replacement、完整组发布
和deferred backing候选；在找到单变量动作并写出独立Fast Go前，不再运行模型，也不恢复任何失败的
GPU/CPU selector、retry或direct staging。

SSD审计确认当前没有独立admission：上游提交的eligible完整组都会尝试写入；容量满时slab catalog按
physical key LRU逐个拿slot，只排除本job与active I/O。它不知道chain position或完整KV group，长期
暂停的A/B会先于后续C/D/E/F深尾块被淘汰，multi-KV场景还可能拆散logical block。首个SSD候选因此只
改变reserve victim顺序：oldest-64内先合并完整组，以“更深position→更低既有heat→当前SSD LRU”的
固定字典序淘汰。position是连续prefix目标的直接序关系，不是带权公式或可调参数；窗口无法完整释放时
回到原LRU。写入budget、jobs/bytes、promotion、CPU pin、allocator/refcount与批次发布均不变。

为闭合“从未写入还是写后淘汰”，现有`ssd_store_complete`只补一个`evicted_key_ids`字段，直接复用
catalog已有opaque key文本，不计算新hash、digest或fingerprint。Fast必须实际改变至少一个完整组victim，
随后观察真实SSD load与request级promotion，并同时严格超过37,744 prefix、守住LRU goodput/throughput、
不超过LRU的75次SSD store写放大；任一失败立即退役，不修改position顺序或扫描任何参数。

实现已经闭合：catalog entry只额外保留同槽已有`OffloadKey`引用，没有新表；仅chain满载reserve进入
oldest-64投影，unknown metadata固定先淘汰，known按`-position, heat, catalog LRU`。active或本job
protected sibling使整组不可选，不能按完整组精确释放时回到原physical LRU。真实reservation victim ID
随现有pending job进入store completion event；free、lookup、load、LRU模式与所有I/O预算不调用ranking。
聚焦回归37项、compileall和diff-check通过，独立最终审计未发现ranking、完整组、ref生命周期、catalog
removal、遥测或`O(64 log64)`热路径上的P0/P1阻断。

唯一原生Fast已证伪该方向。`026e6f4`在同一Qwen3-4B、48请求、3 RPS和160/192/224 geometry下
48/48成功，输出、物理来源、tier压力均有效，也完成了1次10-block真实SSD promotion。候选不是空跑：
正式measurement内40个`ssd_store_complete`实际携带victim，共淘汰371个既有key；原始事件另含后置
output probe的1次/1个，不进入正式汇总。但连续物理prefix为37,424，比LRU
37,744少320；goodput为2.98103 RPS、token throughput为3,195.67 tok/s，也分别低于LRU的2.98213
和3,196.85。逐请求差异集中在cpu-c08 -16与recall的b06 +80、a08 -64、a09 -304、b09 -16。
position-first保住了B开头10个块，却破坏了A在65处的连续链；单块“更浅”不等于完整前缀更有价值，
只要中间出现首缺口，后续保留块都不能贡献连续prefix。该候选已退役且不再调整victim顺序。

原始事件同时暴露了下一处更基础的生命周期失配：measurement内59次deferred SSD backing全部是
`urgent`，没有一次来自high-watermark预留；后置probe另有1次。CPU满时遇到unbacked protected
resident，现有路径先把该resident写入SSD；
写完只更新backing状态并释放读引用，CPU副本仍保留在原LRU位置。于是“SSD-backed staging”实际上
长期保持inclusive副本，直到后续CPU store才可能回收，既占CPU union capacity，也继续驱动urgent写入。
下一轮先审计backing completion能否通过现有CPU LRU顺序把已完成、ready、ref0的副本自然变成最老
victim；allocator/refcount仍由vLLM拥有，不能在SSD completion里直接释放物理槽。它若不能用一个无扫描、
无新I/O的单变量动作闭合，就转向写入admission；不得恢复已失败的selector扫描、partial retry或SSD
victim ranking。

独立审计进一步闭合了该候选的动作密度。59个measurement store job共写595 block-occurrences，但只有
451个unique key，重复写144次；350个unique victim中21个又被逐出。每次提交记录的CPU∩SSD resident
均值130.6、中位128、最高179、末次129，49/59次不低于100、17次不低于170，而CPU总容量仅192。
recall nominal working set 563小于GPU+CPU+SSD总容量576，本应还有13-block余量；大量跨层副本使可用
union反而不足。A06已经在SSD找到内容却因`cpu_allocation_unavailable`失败，也是CPU工作槽不足的直接
证据。继续改SSD victim或拒绝写入都不会释放这个槽，后者还会让urgent状态延续。

因此下一唯一候选是completion aging：只在chain+deferred的non-promotion backing成功后，manager先
调用现有`complete_read`释放本job pin，再把该job exact keys中SSD-ready、CPU-ready、ref0的完整KV组
稳定移到CPU现有LRU最老端。它不立即逐出、不扫描或排序resident、不修改allocator/refcount，也不增加
I/O、重试、状态表、预算或阈值；真实访问仍通过现有`touch()`回到MRU。相较失败的triple-reclaim，它
不在冲突热路径扫描CPU/SSD membership或自定义victim，只对刚完成批次做O(B)的O(1)顺序移动。

唯一Fast仍使用同一Qwen3-4B、48请求、3 RPS、160/192/224 geometry和`max_model_len=2048`，LRU只读
继承。除48/48、output/physical/tier、真实SSD promotion、prefix严格大于37,744、goodput/token不低于
2.98213/3,196.85和TTFT P95不高于95.621 ms外，还必须观察staged与后续自然回收，drop incoming少于
382、重复写少于144、store不高于59 jobs/595 blocks，CPU∩SSD overlap中位和末值同时低于128/129。
任一失败立即退役，不追加immediate eviction或调整LRU位置、水位、预算和阈值。

实现已经闭合上述边界。`SAVERTieringOffloadingManager`只在non-promotion完成分支先执行vLLM既有
`complete_read`，随后由primary在chain+deferred模式处理exact job keys；policy按content合并，只有
完整KV group且全部SSD-ready、CPU-ready/ref0才逆序调用`move_to_end(last=False)`，从而保持批次内
原顺序。它不删除entry、不归还slot、不改refcount；后续`touch`仍移动到MRU。每个completion只写一条
`ssd_backing_cpu_lru_staged`摘要，包含attempted/staged blocks/groups，不记录key身份。受影响聚焦回归
53项、compileall和diff-check通过；独立只读审计确认新顺序会直接进入现有oldest-64 tier planner和
eviction window，且未发现时序、模式隔离、失败/skipped、promotion或热路径上的P0/P1阻断。

唯一原生Fast证明completion aging命中了union瓶颈，却没有守住综合性能。`20e26e1`在同一固定点
48/48成功，output、physical、tier均有效；58个summary事件将625/625个完成块实际移老，后续现有
planner demote applied 549 groups，drop incoming从382降到240、重复SSD写从144降到137。连续物理
prefix达到38,016，比LRU多272，recall阶段多288，说明结构动作真实扩展了可复用集合。drop incoming
为240，满足预写`<382`阈值；但历史旧chain run的同字段为237，跨commit调度结果不能作为aging改善的
单独证据，正式结论只依赖同边界物理prefix、吞吐、延迟和本候选动作漏斗。

代价同样明确：SSD load从LRU的1次增到8次，goodput从2.98213降到2.96634 RPS、token throughput从
3,196.85降到3,179.92 tok/s，均回退约0.53%；TTFT P95从95.621升到119.714 ms。SSD完成写625
blocks也超过预写的595-block上限。CPU∩SSD overlap
中位和末值反而从128/129升到142/150。逐请求prefix只有A06 +48、B06 +256、cpu-c08 -16和A08 -16；
A09、B08、B09虽然触发SSD promotion却没有任何prefix增量，证明无差别aging把本可CPU命中的双副本
推到了SSD，额外I/O吞没了prefix收益。该候选按预设guardrail退役，不追加位置、预算或水位微调。

下一轮只审计一个更窄的生命周期动作：在completion exact keys上复用vLLM GPU APC已有的O(1)只读
membership，只把GPU+CPU+SSD真三重副本移到CPU最老端。它若成立，既保留union回收，又不会主动降级
仅CPU+SSD的快速副本；实现不得恢复`011b095`在冲突热路径扫描oldest-64与自定义victim的成本。未形成
该单变量的动作密度和书面Go前不再运行模型。

独立架构审计认为该假设值得唯一一次Fast，但现有aggregate事件不能宣称已经证明completion当刻的GPU
membership。历史`011b095`在同一固定点实际发现53个三重group-occurrences并增加80 prefix tokens，
说明动作不是稀有零样本；它失败的成本来自冲突热路径扫描oldest-64、查询candidate并改变victim类别。
新候选只复用其中vLLM content map的O(1)只读membership，不恢复selector、rank或显式eviction。

接线固定为：vLLM block pool补回`contains_cached_block(key)`窄接口；connector绑定query且保持GPU hook
为`None`；non-promotion SSD backing完成后先`complete_read`，再对exact job keys按完整KV group查询。
只有全组同时GPU-resident、SSD-ready、CPU-ready/ref0才稳定移到CPU LRU最老端，任何GPU-absent sibling
都使整组保持原位。最多查询本轮已有625个completion block-occurrences，无resident iteration、新key、
状态表、allocator/refcount修改、I/O或重试。summary区分attempted、triple-staged与GPU-absent-skipped。

唯一Fast仍用同一Qwen3-4B固定点，LRU不重跑。除48/48、output/physical/tier、prefix严格大于37,744、
goodput/token不低于2.98213/3,196.85、TTFT P95不高于95.621 ms外，必须同时出现triple staged与
GPU-absent skipped，SSD load completion恰好1次并有真实recall promotion，drop incoming少于382，
SSD store不高于58 jobs/625 blocks、重复写不高于137。总CPU∩SSD overlap不再作为硬条件，因为该粒度
无法区分应回收的三重副本与应保留的双副本。任一失败立即退役，不调整membership时机、LRU位置或阈值。

实现已闭合：锁定vLLM block pool的`contains_cached_block`直接查询现有GPU APC content map；connector
按geometry→bind query→hook `None`顺序接线。tiering manager只在non-promotion完成先`complete_read`，
再把exact keys与query交给primary；policy只遍历该批次，要求完整KV group、CPU-ready/ref0、SSD-ready
且全组GPU-present，随后稳定移到CPU LRU最老端。任一GPU-absent sibling整组不动，缺query不退化为
all-aging。summary仅记录attempted、triple-staged、GPU-absent-skipped blocks/groups。受影响聚焦测试
62项、compileall和diff-check通过；独立审计确认OffloadKey与GPU map key运行时同型、content map会随
GPU eviction更新、动作不触碰allocator/refcount且完整patch可正向应用到干净vLLM 0.23.0。

该唯一Fast同样严格No-Go。`1b81e6b`在固定点48/48成功，output、physical和tier资格有效；正式
measurement中56个completion事件检查619个组，实际移老552个GPU+CPU+SSD三重组，正确跳过67个
GPU-absent组，证明membership查询和完整组过滤真实生效。连续物理prefix为38,016，比LRU多272，
但逐请求结果与无差别completion aging完全相同：仍只有cpu-c08 -16、recall A06 +48、B06 +256和
A08 -16四处变化。被跳过的67组没有改变任何连续prefix，只让B08从SSD promotion变成直接CPU load。

剩余7次SSD promotion共43 blocks仍发生在cpu-d08/c09/d09和recall A06/B06/A09/B09；completion时的
GPU membership只能描述当前inclusive副本，不能预测该内容在后续GPU eviction后是否仍需CPU承接。
因此该过滤把broad aging的8次promotion减少到7次，却没有改变prefix收益，goodput仍为2.96947 RPS、
token throughput为3,183.27 tok/s，均比LRU低0.4247%；TTFT P95为115.780 ms，比LRU高21.08%。
drop incoming 249、SSD store 56 jobs/619 blocks、重复写136均满足本轮上限，但SSD load必须恰好1次和
三项端到端性能guardrail失败，足以判定结构无效。候选已退役；不得调整membership查询时机、LRU位置
或阈值，也不得把同一completion动作换名重跑。

### 阶段I：parent-edge frontier及其原生结论

下一结构候选把clean请求内相邻content提交为parent edge；chain+deferred SSD只发布完整root，或直接
parent已resident/同batch闭合的完整child group。resident group形成prefix-closed forest，容量满时只
按leaf exposure FIFO回收suffix，lookup/touch不改leaf顺序。提交前独立审计修复了deep→shallow输入
导致的单遍闭包失效、frontier defer误耗retry、多KV group不能over-release，以及victim/completion复制
resident全集四项实现问题；本地和云端受影响聚焦测试均59项通过。完整实现由`b9929e2`保留。

唯一Fast仍使用同一Qwen3-4B、48请求、3 RPS、160/192/224 geometry与只读LRU。`b9929e2`为48/48，
output target与同边界GPU reference一致，physical有效。正式114个SSD completion尝试1,802 blocks，
实际完成120个且全部唯一；其中118个是nonroot parent-closed append，另1,684个因parent未ready暂缓。
SSD未达到224-block容量，leaf victim为0，external load只有CPU primary的3 jobs/123 blocks，SSD load和
promotion均为0，因此tier qualification以`recall:ssd_promotion_not_observed`无效。

物理连续prefix为37,712，比LRU 37,744少32。gpu-fit与ssd-spill不变；cpu-spill从15,776降到14,816，
recall从7,584升到8,512，说明两条旧A/B chain的CPU恢复收益被C/D尾部和后续recall的GPU损失抵消。
仅10个请求变化：cpu C08/D08/C09/D09分别`-64/-176/-288/-432`，recall A06/B06/A08/B08/A09/B09
分别`+960/+880/-64/-160/-304/-384` tokens。
goodput为2.98543 RPS、token throughput 3,200.38 tok/s，均高LRU约0.111%；TTFT P95为78.249 ms、低
18.17%，E2E P95为374.112 ms、低6.65%。这些收益来自只写120个块、完全没有SSD读取的较低I/O成本，
不能替代tier有效性或prefix主指标。

该候选同时触发三项预写停止条件：leaf victim没有发生、tier无效、prefix未严格超过LRU。它证明严格
parent-closed admission在现有second-touch/deferred credit下把SSD剪枝成旧CPU prefix副本，既没有形成
可区分victim，也没有扩展三层unique working set。候选已退役，不调整frontier、batch、leaf exposure、
rate、seed或capacity。下一结构若继续，必须直接改变CPU→SSD exclusive migration/ownership，且不能
复活无差别completion aging造成的7–8次SSD promotion税。

### 阶段J：精确demote intent独占handoff及其原生结论

parent-edge frontier失败后，最后一个CPU/SSD placement候选只处理
`TierExchangePlan.demote_pending_keys`指定的完整resident victim。普通reuse backing和通用urgent
仍是copy；精确组在SSD真实发布并由`complete_read`解pin后，才通过锁定vLLM的窄接口原子执行CPU
policy removal、free-list回收和原生removal event。实现不恢复completion aging、GPU membership、
victim ranking、重试或阈值。53项本地与云端聚焦测试通过，独立终审未发现P0/P1阻断；实现提交保留在
`6832b2a`。

唯一Fast继续使用相同Qwen3-4B、48请求、3 RPS、160/192/224 geometry和只读LRU。`6832b2a`为
48/48，output、physical和tier qualification均有效。正式measurement出现3个精确intent，3个SSD
publish和3个CPU source release；每次均为1 block，allocator free-block增量也均为1，动作与所有权
漏斗完全闭合。但第一个释放key随后立即从SSD promotion回来，迁移源recall为1 block；总SSD load由
基线1次增为2次。SSD完成写为58 jobs/608 blocks，job数也超过预写56上限。

连续物理prefix仍为37,744，与LRU完全相同：cpu-spill少16、recall多16，其余phase不变。逐请求只有
cpu C08 `-16`、recall B06 `+80`、A08 `-64`，正负完全抵消。request goodput从2.98213降至
2.97823 RPS，token throughput从3,196.85降至3,192.66 tok/s，均回退0.131%；TTFT P95从
95.621升至104.677 ms。候选同时失败prefix严格转正、吞吐、TTFT、SSD load、store jobs和迁移源不
recall六项预写条件，因此严格No-Go并从production退役，不扩展到全部urgent/completion，也不追加
阈值、rate、seed或capacity。该结果证明真实demote intent在当前固定点出现太晚且密度只有3 blocks，
无法扩大用户可见working set；当前CPU/SSD placement方向终止。

### 阶段K：三级placement控制面穷尽

Fast后的独立代码与数值审计没有发现可直接实现的新placement候选。GPU admission是唯一发生在新块进入
APC、即压力形成前的接口，但旧候选实际bypass 1,980 blocks并把prefix降低23,696；GPU victim hook
只有handle、block ID和key，不带payload，真正pre-forward copy的`26597d7`已复制7个actual victim却
没有prefix收益。CPU store的partial/nonempty结果会终态推进scheduler frontier，`None`重试又已用153个
pending被原生Fast证伪。SSD已按job做block batch和stripe并发；跨request融合只可能改变吞吐，不能让
prefix高于37,744，且当前没有同step多job或store worker位于关键路径的证据。

同边界所有结果中，只有completion aging稳定得到+17 blocks，但需增加6–7次SSD load；每次额外
promotion对应约0.071–0.076个百分点吞吐损失。精确handoff只有3/2,557 eligible blocks动作密度，且首个
动作立即召回。换另一个workload为该失败候选寻找更高动作密度会违反固定点停止条件，不能据此继续。
因此本轮不打新patch、不运行新Fast，三级replacement/placement控制面正式终止。未来只有独立profiling
先证明“相同placement下，物理提交方式本身造成可测stall”时，才可另立纯data-movement吞吐冲刺；该冲刺
主指标必须是prefix保持37,744且吞吐严格提高，不能与任何退休placement动作组合或宣传有效上下文收益。

### 阶段K.1：比赛目标重审与数据面结构出口

前述“三级placement控制面穷尽”只对同一160/192/224固定点上的keep/demote/drop、victim和
completion顺序成立，不能外推成“有效上下文已经无法继续提高”。赛题把长上下文容量置于核心指标，
当前实现却仍以未压缩完整KV字节为单位：CPU primary中的每个逻辑块原样写入一个固定SSD slot，
`IdentityCodec`不改变payload尺寸，SSD可容纳块数严格等于`capacity_bytes // (header + raw block)`。
这使数据面表示本身成为尚未验证的结构动作，而不是又一个placement参数。

正式capacity测量也存在两项会改变结论的缺陷。第一，`evaluate_capacity_point`借用冻结TTFT/E2E SLO
过滤后的request goodput，因此TTFT上升会让容量点失败；这与“有效上下文扩展优先，延迟作为次级代价
报告”的比赛目标不一致。第二，capacity workload已经声明只评分`recall/rerecall`，evaluator却用五个
phase的全局reuse rate，把learn/shift冷启动混入容量资格。修复后容量通过只依赖：请求全部成功、同
server输出资格、声明评分phase中的真实连续物理复用、原始服务吞吐、token吞吐和fallback；TTFT/E2E、
CPU/RSS/GPU/SSD消耗完整报告但不再隐式决定容量边界。

成熟系统也把tiered KV data movement与表示压缩作为同一个设计面：[LMCache](https://docs.lmcache.ai/)
在CPU hot cache之后提供disk/remote层、异步offload/prefetch和可插拔KV transformation/serialization，
现有[KV serde](https://docs.lmcache.ai/mp/serde.html)提供FP8等压缩；
[SGLang HiCache](https://sgl-project.github.io/advanced_features/hicache.html)区分write-back、
write-through和selective策略，并为下层存储提供prefetch。[CacheGen](https://arxiv.org/abs/2310.07240)
等研究证明KV表示可以显著降低传输字节，但后续系统研究也表明压缩若不能直接适配paged/
flash attention，编码开销和较长输出会吞掉真实吞吐收益。因此下一轮不引入通用codec框架或参数矩阵，
而按最短证据路径推进：先修正capacity语义；再对真实Qwen3-4B完整KV块测压缩率、encode/decode成本
和恢复输出；只有单一固定格式同时给出非零容量倍数与可接受吞吐上界，才接入SSD固定槽并运行一个
1200-block原生容量点。

历史completion-aging与triple-replica候选只在旧固定点分别得到272和80 tokens的prefix增量，且增加
SSD promotion或降低吞吐；它们不能作为首个容量候选复活。若新表示在相同placement下先取得容量正
收益，后续才允许把placement作为正交消融。若真实KV静态profile没有足够压缩率，或codec microbench
已经超过可节省的SSD传输时间，则立即停止该格式，不运行模型、不调压缩参数。

真实Qwen3-4B profile进一步确定了首版格式。模型为BF16、36层、8个KV head、head size 128；一个
16-token完整逻辑块含1,179,648个值、2,359,296 bytes。由于scheduler拿不到worker attention backend
的实际NHD/HND layout，首版不硬编码K/V分轴，而把raw BF16 row每32个连续值做一次affine INT4：16
bytes nibbles加FP16 min/scale 4 bytes，固定payload为737,280 bytes，密度精确3.2倍。同一物理SSD从
224个identity槽提高到约716个压缩槽，三级理论逻辑容量从576提高到约1,068 blocks，即1.85倍；这只是
静态上界，不能代替物理命中或正式capacity boundary。

真实KV抽样中，PyTorch向量化量化/反量化后，无论只替换最后16-token块还是替换全部192-token cache，
下一token argmax一致且top-5完全重合。production codec把SSD worker外层并发与2个Torch intra-op线程
配合后，单块顺序encode/decode均值约6.31/1.74 ms，4块并发完整cycle约4.11 ms/block；纯NumPy实现
实测约21.6/13.4 ms每块，已在接线前淘汰。该profile只支持进入Fast，不是输出正确性结论；
正式资格仍要求SSD encoded payload完整decode、真实GPU load后与同边界GPU reference输出一致。

### 阶段K.2：固定率INT4原生Fast结论

唯一1200-block codec-only Fast已在commit `6f4f196`完成。identity与candidate都使用vLLM原生LRU，
Qwen3-4B、60请求、3 RPS、`max_model_len=2048`及GPU/CPU/SSD字节预算完全相同；唯一变量是SSD
payload表示。identity工件只运行一次并只读继承，candidate没有启用chain placement或GPU hook。

| 指标 | identity | INT4 candidate | 差值/比值 |
|---|---:|---:|---:|
| SSD logical slots | 224 | 716 | 3.196倍 |
| recall+rerecall连续prefix | 4,896 / 38,384 | 16,848 / 38,384 | +11,952 tokens |
| score-phase连续复用率 | 12.7553% | 43.8933% | +31.1380 pp |
| 全phase连续prefix | 15,792 | 36,368 | +20,576 tokens |
| request throughput | 2.56005 RPS | 2.42732 RPS | 94.8156% |
| total-token throughput | 4,341.84 tok/s | 4,116.74 tok/s | 94.8156% |
| 运行时长 | 23.4371 s | 24.7186 s | +1.2815 s |
| 进程CPU时间 | 51.50 s | 58.63 s | +7.13 s |
| RSS峰值 | 4.662 GB | 5.689 GB | +1.027 GB |

物理路径是真实的：candidate的43次SSD store全部写入`kv-int4-v1`完整payload，共700 blocks；15次
SSD load全部成功，共1,084 block-occurrences。测量摘要中20个external GPU load有效，600个唯一
SSD-load key与`ssd_promotion` GPU-load key逐一相交，CRC、事件解析和数据面fallback均无错误。该结果
证明容量与prefix增长不是catalog或文件数假命中。

候选仍同时失败四项正式条件。recall+rerecall只有43.8933%，低于60%；原始request throughput只有
offered 3 RPS的80.91%；token吞吐只有identity的94.8156%，低于正式95%线；末target没有任何复用，
无法建立同server external-vs-GPU输出边界。跨run诊断中54/60文本一致，6个差异请求都使用完整1,600
external tokens，其中既有轻微后缀分歧，也有退化为重复零的明显差异。这强烈指向有损KV误差风险，
但跨server比较按现有合同只作诊断，不能替代缺失的同server因果资格。

吞吐根因由worker时间闭合，而不是GPU victim策略。identity累计SSD worker时间约5.793 s；candidate
约6.898 s，多1.105 s，解释了1.282 s运行时长差额的86.2%。按block折算，store worker从约1.668 ms
升到6.613 ms，load从0.538 ms升到2.093 ms。压缩虽把正式写入从198 jobs/3,413 blocks和约1.060 GB
降到43 jobs/700 blocks和约0.519 GB，但新增encode/decode成本和更多SSD recall仍落在请求关键路径；
CPU时间与RSS同步增加。此前单prompt top-5 profile因此被正式workload反证，不能外推成输出安全或
吞吐可接受。

本方向严格No-Go：不补跑960，不扫bit width、group、rate、seed或capacity，不重复candidate，也不
进入正式boundary/heldout。`kv-int4-v1`从production与公开CLI退役；仅保留identity数据面、修正后的
capacity phase/throughput口径，以及identity codec decode返回值真实提交这一独立正确性修复。下一
候选必须是不同的数据路径结构，并在书面Go前先证明不会把逐block CPU codec重新放入critical path。

### 阶段L：统一原生FP8物理页及原生Fast结论

INT4失败说明正确结构不是在SSD边界额外编码，而是让较小物理页从GPU创建时就贯穿三级。锁定的
vLLM 0.23.0已经公开`fp8_per_token_head` cache dtype，并在Triton attention中按token/head保存FP8
K/V与内联动态scale；CPU offload按实际GPU页字节计算容量，不需要SAVER再写量化器。这里原报告的
“原样DMA”判断已被后续源码与输出审计推翻：allocator按完整页定容，worker却用较短的unpadded长度
生成DMA操作：

- [CacheConfig公开dtype](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/config/cache.py#L19-L35)
- [Triton attention支持列表](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/v1/attention/backends/triton_attn.py#L267-L292)
- [per-token/head动态量化kernel](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L135-L268)
- [CPU offload按真实页字节定容](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/v1/kv_offload/cpu/spec.py#L41-L63)

Qwen3-4B、16-token block下，K/V每个token/head从`2 * 128 * 2=512` BF16 bytes变为
`2 * (128 + 4)=264` bytes，完整逻辑页从2,359,296降到1,216,512 bytes，密度约1.939倍。保持GPU
blocks=160以及CPU/SSD字节预算不变，预期geometry从160/192/224变为约160/372/434，总union从576
升到966 blocks，即约1.677倍。它的容量上界低于INT4，但动作覆盖全部KV页，SSD仍是identity fixed
slot，读写关键路径不再执行逐block CPU encode/decode。

唯一Fast继续继承1200-block BF16 identity工件，不重跑baseline。candidate只增加vLLM原生
`--kv-cache-dtype=fp8_per_token_head`与`--attention-backend=TRITON_ATTN`，policy保持LRU、GPU hook关闭，
模型、60请求、3 RPS、`max_model_len=2048`、GPU blocks和CPU/SSD bytes不变。原capacity target0059在
identity与INT4失败点都没有复用，无法验证SSD恢复；runner因此只覆盖同一trace内的0058，要求其测量
来源包含`ssd_promotion`后，再以相同cached boundary建立同server GPU reference。这只修输出探针的
实际覆盖，不改prompt、顺序、arrival或评分phase。

Fast必须同时满足：60/60；0058完整SSD payload→CPU→GPU后与同boundary GPU reference输出一致；
观测页约1,216,512 bytes且CPU/SSD至少372/434 blocks；recall+rerecall连续物理复用至少60%且严格高于
identity的12.7553%；request与total-token throughput都不低于identity的95%。任一失败终止整个原生
FP8方向，不试plain FP8、E5M2、INT8、scale、另一个backend、rate、seed、960或其他capacity点。只有
明确的dtype/backend参数未生效或页scale未被完整搬运这类同义实现错误，才允许修一次并重跑原命令。

只有该Fast通过，才另立正式boundary Go并重复一次candidate；LRU仍只读继承。之后依次验证有效上下文
倍数、最大working set吞吐与prefix、最小heldout和Release资格，不把单点正收益直接写成正式结论。

唯一Fast已在commit `76d5dd4`完成，工件位于
`/root/autodl-tmp/native-fp8-capacity-fast-76d5dd4`；identity继续只读继承
`/root/autodl-tmp/ssd-int4-capacity-fast-3e6b7b5/comparison/capacity/lru/1200/attempt-1`。
两边均为同一Qwen3-4B snapshot、60请求、3 RPS、GPU blocks 160、CPU 0.421875 GiB、SSD
0.49220001697540283 GiB、`max_model_len=2048`，且均60/60成功、工作树clean。

| 指标 | identity BF16 | native FP8 | 差值/比值 |
|---|---:|---:|---:|
| 逻辑页字节 | 2,359,296 | 1,216,512 | 51.5625% |
| CPU logical slots | 192 | 372 | 1.9375倍 |
| SSD logical slots | 224 | 434 | 1.9375倍 |
| recall+rerecall连续prefix | 4,896 / 38,384 | 16,544 / 38,384 | +11,648 tokens |
| score-phase连续复用率 | 12.7553% | 43.1013% | +30.3460 pp |
| 全phase连续prefix | 15,792 | 38,240 | +22,448 tokens |
| request throughput | 2.56005 RPS | 2.52786 RPS | 98.7427% |
| total-token throughput | 4,341.84 tok/s | 4,287.25 tok/s | 98.7427% |
| TTFT P95 | 720.45 ms | 1,311.31 ms | +82.01% |
| E2E P95 | 1,018.15 ms | 1,605.79 ms | +57.72% |

原生页和物理恢复全部生效。server实际使用`fp8_per_token_head + TRITON_ATTN`；SSD仍原样搬运
完整FP8物理页。正式measurement完成85个SSD store jobs、2,101 blocks，以及2个SSD load jobs、
134 blocks。134个唯一SSD-load key与GPU `ssd_promotion` key全量相交，没有load-only或GPU-only
孤儿；这只能证明事件和物理load闭合，不能单独证明payload输出。measurement实际还有2条
`promotion_fallback(reason=cpu_allocation_unavailable)`（请求0030、0047，event blocks为0），此前写成
fallback为零是报告错误，现已更正。0058同server探针文本与GPU reference一致，但实际来源为
`cpu_primary`，因此只证明该CPU恢复边界输出一致，不能据此宣称SSD路径正确。

Fast仍严格No-Go。该LRU/native-FP8固定点的score phases只有43.1013%，低于预写60%；0058探针虽然有完整1,600-token
external prefix且输出一致，测量来源却是`cpu_primary`，不满足预写`ssd_promotion`来源，正式输出
资格无效。request与token throughput守住95%线，但TTFT/E2E明显上升，只作次级代价报告。server日志
同时记录首次inference期间的Triton attention JIT，因此不能把整段尾延迟都归因于FP8页或SSD；单次
Fast仍按观测结果No-Go，不追加一次warmup重跑。按停止条件
不重复candidate，不试其他dtype、scale、backend、rate、seed、960或capacity点，不进入正式boundary。

探针失败同时暴露了独立测量缺陷：来源会随页密度和tier容量变化，不能把另一geometry下的请求编号
硬编码成SSD target。measurement中SSD job 17先恢复了100个key并由请求0025真实完成GPU load；这些
key之后仍保留在CPU，0058再次访问同一100个key时全部走`cpu_primary`。正式store路径的1,100个
SSD key也全部出现在CPU完成集合中。也就是说，FP8解决了物理页密度，却没有消除promotion和backing
形成的inclusive重复；新增槽没有等量转化为unique working set。

因此后续修复拆成两个互不混淆的动作：runner在measurement冻结后从真实source事件解析score-phase
探针，不再跨geometry猜target；数据面只审计“SSD promotion完成GPU load后，CPU是否应作为临时
staging精确释放本批SSD-ready副本”。后者不是GPU victim/admission或已失败的CPU completion aging，
只有在allocator/refcount时序能由现有vLLM接口安全闭合时才进入一个单变量Fast。

### 阶段M：SSD-authoritative、CPU-transient staging

只读生命周期审计确认该动作可以沿vLLM owner边界闭合，但不能只做promotion后的release。SSD load
完成后，manager先把页发布到CPU primary并为shared-flight consumer加pin；scheduler只有在所有worker
报告CPU→GPU load完成后才调用`complete_load`，此时上游先释放本次load pin。只有这个回调之后，
完整group才可能同时满足SSD-ready、CPU-ready和ref0，适合调用CPU allocator拥有的原子释放接口。

0058时序还证明单次release不够：job 17为0025恢复100块后，0030又把其中35块写回CPU，0049再把
100块全部写回。因此同一结构必须同时保持两个动作：

1. `complete_load`先完成并记录现有物理GPU-load事件，再从本次attribution中提取来源全为
   `ssd_promotion`、属于同一flight且全组SSD-ready的完整group；调用vLLM owner的
   `release_ready_blocks`，任一member仍有ref则整组不动。shared flight首个consumer不会释放，最后
   一个consumer完成后才可能成功。
2. CPU `prepare_store`仍用完整输入观察请求，但传给allocator前按本批聚合完整group；全组已经
   SSD-ready时直接write-around，不分配CPU槽、不发GPU→CPU store job，也不重复提交SSD。非完整或
   任一member没有SSD backing时保持原路径。

当前安装态vLLM没有公开release接口，因此锁定patch只恢复commit `6832b2a`已经验证过的窄API：先对
完整输入检查ready/ref0，再由owner policy remove、free-list回收并发布原生removal event。SAVER不得
直接访问allocator私有字段。该API此前随失败的demote-intent候选一起退役，但失败原因是旧动作密度和
收益，不是allocator生命周期错误；本轮只复用owner边界，不恢复旧intent、GPU hook或placement策略。

唯一Fast以刚完成的native FP8工件为只读baseline，而不是BF16 identity；这样唯一变量才是CPU/SSD
exclusive residency。模型、trace、60请求、3 RPS、`max_model_len=2048`、原生FP8页、Triton backend、
GPU/CPU/SSD=`160/372/434`及字节预算全部不变。继续条件为60/60、动态解析到真实score-phase SSD
target且同boundary输出一致、SSD→GPU key闭合、两项动作均非零、score连续prefix至少60%且严格高于
16,544/38,384、request与token throughput均不低于FP8 baseline、fallback为0。任一失败立即退役，
不扫release比例、水位、rate、seed、capacity或dtype。

唯一Fast已在commit `0fbb25c`完成，工件位于
`/root/autodl-tmp/ssd-exclusive-staging-fast-0fbb25c`。candidate与FP8 baseline均为60/60、同一模型、
trace、arrival、FP8/Triton和160/372/434 geometry；锁定评估结果为No-Go：

| 指标 | native FP8 baseline | exclusive staging | 差值 |
|---|---:|---:|---:|
| recall连续prefix | 8,544 | 6,192 | -2,352 tokens |
| rerecall连续prefix | 8,000 | 8,000 | 0 |
| score连续prefix | 16,544 / 38,384 | 14,192 / 38,384 | -6.1276 pp |
| 全phase连续prefix | 38,240 | 35,888 | -2,352 tokens |
| request throughput | 2.527859 RPS | 2.510998 RPS | -0.6670% |
| total-token throughput | 4,287.250 tok/s | 4,258.653 tok/s | -0.6670% |
| promotion fallback | 2 | 4 | +2 |
| measurement SSD load | 2 jobs / 134 blocks | 4 jobs / 202 blocks | +2 / +68 |

候选的3次release共168块、7次write-around共541块，全部报告成功，SSD-load key与GPU
`ssd_promotion` key也完全闭合。损失只来自recall的0028（-752）和0034（-1,600）：0025/26/27
promotion后CPU副本被释放；0028的34块SSD load虽完成，却没有GPU-load completion，plan最终以
`request_finished`释放；0034则直接出现`cpu_allocation_unavailable`。这说明独占释放把后续CPU hit
变成了仍需CPU槽的SSD promotion，在压力下制造pending miss和额外fallback。

动态target 0025的正式测量来源确为`ssd_promotion`，但greedy输出在字符114起与同boundary GPU
reference不同，硬正确性失败。随后串行isolation虽文本一致，事件却显示它实际走`cpu_primary`；它
只能说明另一路径的串行重放一致，不能推翻SSD资格失败。runner现会为isolation记录实际来源和
`source_qualified`，并核对成功状态、cached/prompt/output token边界，避免再把“external”标签或
不同边界文本当成物理证据。

该候选已从manager/spec/native CLI/专用assessor和锁定vLLM patch退役；通用的动态source探针、实际
页字节geometry与既有工件capacity assessor保留。不得重跑、调release比例或恢复同义变体。

### 阶段N：FP8 per-token/head offload页截断根因与修复

阶段L和M的共同SSD target 0025在两个run中生成相同文本，并都与串行GPU-resident reference从字符
114起分歧。阶段M的CPU释放发生在该请求GPU load完成之后，所以不能解释首次分歧。逐层追踪锁定
vLLM 0.23.0后，字节路径闭合为：

1. Triton量化kernel把K/V的per-token/head FP32 scale写在KV head padding中，attention读取时也从
   同一raw页恢复scale；它不是独立、可省略的元数据。
2. `AttentionSpec.page_size_bytes`包含这些scale，`real_page_size_bytes`不包含。worker以完整前者建立
   GPU raw storage view，却把`CanonicalKVCacheRef.page_size_bytes`设成后者。
3. GPU→CPU与CPU→GPU handler都直接把ref长度写入DMA descriptor。因此两个方向都只搬每层raw页的
   连续前缀，CPU物理row尾部从未获得有效scale/值字节。
4. SSD store/load对整个CPU row做一一映射、key/group/size/CRC32校验和完整发布。active CPU ref从
   store提交保持到worker完成，SSD slot在load期间也不可复用；事件与代码均不支持stale slot、错key
   或未完成GPU→CPU竞争。SSD只是可靠保存并恢复了已截断的CPU snapshot。

Qwen3-4B、36层、16 token、8 KV heads、head size 128的单逻辑块字节如下：

| 组成 | 字节 |
|---|---:|
| FP8 K/V值 | 36 × 2 × 16 × 8 × 128 = 1,179,648 |
| 内联FP32 scale | 36 × 2 × 16 × 8 × 4 = 36,864 |
| 完整raw页 | 1,216,512 |

修复只改锁定vLLM worker的一处元数据：per-token/head量化使用完整`page_size_bytes`作为ref传输长度；
其它AttentionSpec继续使用`real_page_size_bytes`。现有双向handler因此自动搬完整页，不修改SAVER
manager、SSD、allocator、ref count、copy kernel或scheduler。聚焦测试直接捕获注册后的
`CanonicalKVCacheRef`：FP8 per-token/head必须为33,792而非32,768 bytes；非量化路径保持原值。

FP8在本项目中属于独立的KV表示压缩线路，不是GPU APC或三级迁移策略。下面只允许一次根因修复后的
原生LRU固定点，不是重跑阶段M，也不恢复exclusive staging。复用阶段L的
Qwen3-4B、1200-block canonical trace、60请求、3 RPS、`max_model_len=2048`、GPU/CPU/SSD
`160/372/434`、原生LRU、FP8 per-token/head与Triton配置。只读比较对象为正确的BF16 identity工件
以及错误DMA的阶段L FP8工件；它只验证压缩的正确性与综合收益，不能证明策略改善。资格通过后FP8
LRU可以取代BF16成为后续策略的共同数据面baseline；资格失败才回到BF16。

继续条件固定为：60/60成功；request 0025实际来自`ssd_promotion`，完整GPU load后与同boundary
GPU-resident reference输出一致；物理连续prefix严格高于BF16 identity的4,896/38,384；request与
total-token throughput均不低于BF16的95%；完整页geometry仍为1,216,512 bytes。任一正确性失败立即
停止，性能结果按实报告，不扫dtype、backend、rate、seed或capacity。只有命令/补丁未生效这类同义
错误允许修一次原命令。

该LRU固定点只收口压缩资格，不在压缩线路运行chain，也不把BF16→FP8的容量、命中或吞吐差值记为
三级策略收益。若通过，压缩实现继续保留，后续LRU与策略候选共同使用相同FP8、物理页、模型、trace、
arrival、GPU/CPU/SSD字节预算和160/372/434 geometry；若失败则共同使用BF16。策略的有效上下文增量
只能来自更好的admission/victim、keep/demote/drop、staging生命周期、promotion和重复驻留消除。

唯一修复后run已在commit `98b8ece`完成，工件为
`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`，压缩资格Pass：

| 指标 | BF16 identity | 修复后FP8 LRU | 差值 |
|---|---:|---:|---:|
| 完整逻辑页 | 2,359,296 bytes | 1,216,512 bytes | -48.4375% |
| GPU/CPU/SSD逻辑块 | 160/192/224 | 160/372/434 | 总量576→966 |
| recall+rerecall连续prefix | 4,896/38,384 | 18,672/38,384 | +13,776 / +35.8900 pp |
| 全phase连续prefix | 15,792 | 40,368 | +24,576 |
| request throughput | 2.560047 RPS | 2.596435 RPS | +1.4214% |
| total-token throughput | 4,341.840 tok/s | 4,403.554 tok/s | +1.4214% |
| promotion fallback | 14 | 0 | -14 |
| TTFT P95 | 720.449 ms | 640.590 ms | -11.08% |
| E2E P95 | 1,018.145 ms | 936.255 ms | -8.04% |

60/60成功，physical reducer与external telemetry有效。request 0025的job 17从SSD完整读取100块、
121,651,200 bytes，随后GPU load记录100块/1,600 tokens且来源全为`ssd_promotion`；测量输出与同server
GPU reference在相同1,600-token boundary一致。generic capacity assessor全部检查通过。

该结果把旧截断FP8的score再提高2,128 tokens、fallback从2降到0，并关闭了真实payload正确性漏洞。
相对BF16的静态576→966约1.677倍容量上界、命中和I/O差值只登记为压缩收益；单次raw吞吐+1.42%
不能写成稳健均值。冻结SLO goodput仍未通过，不能声称正式SLO提升。FP8完整页修复从此保留，后续
策略共同baseline固定为该FP8 LRU和160/372/434 geometry；所有新增收益只按同配置A/B计算。

### 阶段O：SSD-backed CPU victim scan-ahead

修复后基线改变了下一瓶颈：3次promotion共167块全部成功，`promotion_fallback=0`，所以此前拟议的
demand-promotion exchange动作数为零，已在实现前停止。真实非零成本是measurement内82个urgent
SSD backing jobs、2,203 blocks、2,679,975,936 bytes，而SSD load只有3 jobs/167 blocks。run-level
reducer还有1,100个CPU/SSD完成key历史集合交集；它不证明这些key同时驻留，也不证明任一backing
提交时存在可直接demote的CPU副本。

代码静态时序显示，现有deferred eviction先取最老的恰好n个可驱逐候选，再过滤是否已有安全backing；
只要其中混有CPU-only块，即请求urgent SSD write并返回等待，不检查LRU稍后位置。事件没有逐job
key清单，累计overlap也不能预先保证每次提交时都有足量victim。
`ssd-backed-victim-scan-ahead.v1`只扩大placement feasibility搜索：保持LRU顺序向后找足n个完整
SSD-backed group，直接demote其CPU副本；找不足才保留原urgent backing。它不扩大chain评分窗口、
不丢唯一CPU副本，也不修改promotion、SSD、GPU hook、allocator或ref count；非零动作是继续条件。

唯一Fast继承commit `98b8ece`的FP8 LRU，不重跑baseline。candidate只增加一个默认关闭的scan-ahead
开关；模型、trace、60请求、3 RPS、页、GPU/CPU/SSD=`160/372/434`及全部字节预算相同。主指标为
total-token throughput严格高于4,403.554 tok/s；scan动作必须非零，measurement backing blocks从
2,203至少减少20%至不高于1,762。60/60、输出/source、fallback=0、score prefix至少18,672及request
throughput至少2.596435 RPS作为guardrail。任一失败立即退役，不扫scan长度、水位、rate、seed或容量。

唯一Fast在commit `d730eb5`完成，工件为
`/root/autodl-tmp/ssd-backed-victim-scan-ahead-fast-d730eb5/lru`。候选触发28次、选择2,032块，
measurement backing为54 jobs/1,786 blocks，比baseline少417块（-18.93%），没有达到20%门槛。
更重要的是，SSD load从3 jobs/167 blocks放大至11/754，4个请求出现
`cpu_allocation_unavailable` fallback。score prefix从18,672降至16,368（-12.34%），total-token
throughput从4,403.554降至4,187.445 tok/s（-4.91%），TTFT/E2E P95分别回退42.31%/28.92%。
60/60虽成功，target 0025却不再有external cache boundary，source/output资格失败。

动作计数、geometry和SSD payload telemetry都有效，失败原因不是实现未触发或数据损坏，而是向后扫描
优先删除已有SSD副本时没有未来热度约束：少写417块，却在后续recall多读587块并耗尽CPU promotion
slot。逐eviction的`avoided_backing_blocks`合计1,515只是局部计数，不能冒充端到端净节省。该候选
严格No-Go并从活跃代码退役，不重跑或增加scan参数。

### 阶段P：SSD→GPU nonresident bounded staging

固定FP8 baseline已有3个完整纯SSD promotion plan，共167块：0025为100块、0027为34块、0051为33块。
现有时序必须先`primary.reserve_promotion()`占CPU allocator slot，将SSD bytearray复制到CPU mmap，
发布CPU ready后再由worker做CPU→GPU。下一唯一候选只移除这项强制CPU常驻：为纯SSD prefix使用独立
有界shared/pinned staging source，SSD完整校验后由worker直接复制到GPU；mixed source和已有shared
flight继续走原路径。

staging不是新缓存tier，不计入有效上下文容量；它只持有一次GPU load job，容量固定受现有SSD
pending-read byte budget约束。SSD slot lease保持到read完成，staging lease保持到所有worker GPU
completion；direct key不调用CPU primary reserve/complete/prepare-read，不形成CPU resident副本。
source仍记为`ssd_promotion`并附加direct transport，只有完整payload真实GPU load完成才计物理命中。

唯一Fast仍继承`98b8ece` baseline，不重跑；同模型、trace、60请求、3 RPS、FP8/Triton、页、字节预算和
160/372/434 geometry。主指标为recall+rerecall连续prefix严格高于18,672；token/request throughput不低于
4,403.554/2.596435，fallback=0，60/60，target 0025同1,600-token boundary输出和真实SSD source有效。
direct动作至少一次，CPU allocation/publication为0，staging reserve/ready/release与byte bound闭合。
任一失败退役；不扫池大小、chunk、owner、rate、seed、capacity或dtype，不在首版实现mixed source，
也不同时修改GPU victim。

实现已收敛为自定义source spec、第二个`SharedOffloadRegion`有界slot pool、vLLM原生
`SingleDirectionOffloadingHandler`、纯SSD gate及direct SSD destination。取消中的SSD read等terminal
后才释放slot；已prepare的GPU DMA等`complete_load`后才释放。Stage O活跃代码已移除。本地71项聚焦
测试、compileall、diff检查及独立高风险审阅通过；真实shared mmap、pin、FP8完整页与收益留给上述
唯一云端Fast闭合。

唯一原生Fast在commit `524fddf`完成，工件为
`/root/autodl-tmp/ssd-direct-gpu-staging-fast-524fddf/lru`。候选真实执行6个direct job，共472块、
574,193,664 bytes，reserve/ready/release逐job闭合；0025/0027/0030/0034/0047/0059分别加载
100/34/100/100/69/69块。60/60成功，输出资格有效，0025仍为完整`ssd_promotion`并与同1,600-token
boundary reference一致。score连续prefix为19,248，比baseline增加576（+3.085%），全phase从40,368
增至42,048。

但它没有通过综合性能条件：total-token/request throughput分别为4,369.156 tok/s和2.576153 RPS，
均比baseline低0.7812%；SSD load从3 jobs/167 blocks放大到6/472，fallback从0增至1；TTFT P95从
640.590升到702.862 ms，E2E P95从936.255升到996.226 ms。进程树RSS峰值由4,529,840,128升到
5,533,331,456 bytes，第二个shared/pinned pool是主要静态资源增量。

因此失败不是动作未触发、payload错误或CPU slot没有释放，而是nonresident staging提高union capacity
的同时删除了热CPU副本，导致后续重复SSD读；额外pool与I/O吞掉prefix收益。候选严格No-Go，活跃实现、
CLI和专用测试已退役，源码恢复共同FP8 LRU数据面。不得扫描pool、chunk、owner、rate、seed或capacity，
也不得扩展mixed source。下一结构候选回到GPU APC alternate-victim/admission：需通过最小锁定vLLM
hook返回实际替代victim，同时继续由vLLM执行allocator/ref count/free queue生命周期。

### 阶段Q：promotion-coupled tier rotation动作密度

Stage P证明“去掉CPU resident副本”虽能增加prefix，却会放大重复SSD读；旧union-preserving又证明只换
GPU victim会为lower-tier读取支付额外代价。下一候选同时改变三层位置而不增加容量：仅在真实纯SSD
promotion时，保留原生将逐出的GPU-only完整组N；改为逐出GPU+CPU ready、SSD absent、尚未复用的
完整组V；promotion I完成GPU load后保留CPU副本，再把V的CPU payload写入I刚释放的SSD槽并发布，
随后通过现有CPU owner接口释放V。动作后N留GPU、V转SSD、I留GPU+CPU，没有GPU D2H、额外SSD槽、
临时staging pool、admission bypass或学习阈值。

该结构不同于已失败方向：它不是按lower-tier backing无限优先的GPU重排，不依赖Ghost takeover，不
拒绝新GPU块，不做pre-forward GPU→CPU复制，也不删除promotion的CPU副本。当前FP8 baseline确定有
3次/167块真实SSD promotion，但原始summary没有同一时刻oldest-64窗口与CPU/SSD residency交集，不能
据此宣称实际配对非零。

因此先做一次native-return shadow：锁定vLLM hook在`popleft`前暴露最多64项完整窗口并允许返回实际
handles，但shadow始终选择原生handles；vLLM继续独占queue removal、cache map eviction、ref count、
allocator和selected→applied closure。summary只累计promotion源机会、N/V资格、完整配对与失败原因，
不新增逐候选日志或内容标识。

诊断继承`98b8ece`的FP8 LRU，不重跑baseline；同Qwen3-4B、60请求、3 RPS、trace、页、字节预算与
160/372/434 geometry。主指标为score phase完整配对group严格大于0；60/60、输出/source、完整payload
GPU load、fallback=0和实际selected逐项等于native为正确性底线。吞吐只用于排除shadow热路径错误，
不计策略收益。配对为0立即终止，不实现槽handoff、不跑性能候选；非零后另写真实轮换Go。不得扫描
阈值、rate、seed、capacity或dtype。

唯一shadow诊断在commit `78624cd`完成，工件为
`/root/autodl-tmp/gpu-rotation-shadow-fast-78624cd/lru`。结果60/60，物理prefix reducer有效，target 0025
真实完成100-block SSD→GPU load并与同server GPU reference在1,600-token boundary输出一致；所有实际
selected逐项等于native，applied也逐项闭合。动作密度仍为零：0025一次分配100块，超过最小hook的64块
边界而保持原生路径；0027分配34块，窗口63个cached blocks中有1个CPU duplicate完整组，但原生34个
victim没有GPU-only完整组。因此score `pairable_groups=0`、`pairable_blocks=0`，满足预写停止条件，
`promotion-coupled-tier-rotation.v1`严格No-Go，不实现SSD槽handoff，不扩窗或放宽资格继续试。

该observe-only run还揭示热路径成本：尽管没有alternate victim，SSD promotion从baseline的3 jobs/167
blocks降为2/134，出现3次`promotion_fallback`；score连续prefix由18,672降至16,544（-2,128，-11.40%），
全phase由40,368降至38,240。token/request throughput为4,417.201 tok/s和2.604481 RPS，较baseline均
约+0.31%，但这是无策略动作、prefix明显回退时的单次时序差，不能作为收益。最可信解释是Python hook
在allocator路径同步分组并查询CPU/SSD状态，改变了promotion ready与调度相位；后续结构不能把同类
跨层状态扫描放在GPU allocator热路径。Stage Q专用adapter、CLI和summary reducer退役，通用且默认关闭
的alternate-victim API保留给未来低开销、预计算决策。

### 阶段R：promotion完成后消费重复SSD副本

Stage Q说明GPU allocator热路径不能同步扫描跨层状态；另一个仍未覆盖的容量浪费发生在promotion闭合
之后：同一完整内容同时驻留GPU、CPU和SSD。`promotion-consumes-ssd-copy.v1`在完整SSD promotion真实
完成GPU load后保留CPU副本，只退休重复SSD完整组并释放其槽；后续现有deferred backing自然用空槽
保存新的CPU victim。动作前为`I: SSD`，读完为`I: CPU+SSD`，GPU闭合后为`I: GPU+CPU`；不改变GPU/CPU
LRU，不绕过CPU，不新增I/O、pool、codec或热路径查询。

这与Stage M/P方向相反：M/P删除或绕过CPU热副本，导致重复SSD读取；本候选保留CPU，只把promotion后
的SSD三重副本变为CPU权威副本。它也不是Stage O的SSD-backed CPU scan-ahead，不提前逐出任何CPU项。
风险是CPU未来受压时可能把已消费内容urgent写回SSD，形成短暂借槽而非净容量收益，因此candidate必须
直接汇总consume后的rewrite，不能只报告释放槽。

实现将catalog消费和物理容量分开计量：`consumed_blocks`表示完整组退出SSD catalog，
`released_slots`只表示已经进入free queue并能被后续backing实际占用的槽，仍有active ref的槽单独记为
`retired_slots`。因此Fast不得用catalog删除量代理容量收益。

唯一Fast继承`98b8ece`的FP8 LRU，不重跑baseline；同Qwen3-4B、60请求、3 RPS、trace、1,216,512-byte
页、字节预算与160/372/434 geometry。动作必须至少一个完整组；主指标为score连续prefix严格高于
18,672。token/request throughput不得低于4,403.554/2.596435，SSD load不得超过3 jobs/167 blocks，
fallback=0，60/60及0025真实SSD source和同boundary输出必须保持。rewrite若抵消释放槽，或任一收益/
正确性条件失败，严格No-Go；不扫延迟、水位、rate、seed、capacity或dtype。

唯一Fast在commit `46eb6a4`完成，工件为
`/root/autodl-tmp/promotion-consumes-ssd-copy-fast-46eb6a4/lru`。动作真实非零：100个完整组全部立即释放，
无retired slot；但随后100块全部被deferred backing写回。SSD store从baseline 82 jobs/2,203 blocks变为
78/2,297，说明少了小批任务却多写94块，没有形成净容量。

score连续prefix为16,000，较18,672下降2,672（-14.31%）；全phase由40,368降至37,696。
token/request throughput为4,373.419 tok/s和2.578667 RPS，均下降0.684%；TTFT/E2E P95分别增加
33.447/33.115 ms。SSD load降至1 job/100 blocks，但出现4次`cpu_allocation_unavailable` fallback。
60/60、0025真实SSD source、完整GPU load及同1,600-token boundary输出保持有效。

结论是结构性No-Go：在现有urgent/deferred backing生命周期里，promotion后删除SSD副本只触发同内容
回写，并扰动后续CPU可分配性；它不是净容量扩展。实现、CLI、summary与专用测试已从活跃树退役；
不增加延迟、水位、容量、rate或seed继续尝试。

### 阶段S：promotion lease驱动SSD victim

`promotion-leased-ssd-victim.v1`把Stage R的立即消费改为延迟、需求驱动的backing placement轮换。
SSD promotion真实完成GPU load后，只把完整CPU+SSD duplicate组登记为lease，catalog和SSD resident状态
不变；同key deferred store因此保持existing no-op。只有后续不同key store真的缺SSD槽，reservation才
优先完整覆盖lease，而不是逐出原生SSD LRU中的SSD-only内容。

覆盖后旧内容仍有CPU owner，转为CPU-authoritative；普通reuse和压力backing不把它立即写回。只有它
真正成为CPU eviction blocker时，现有urgent backing才重新取得SSD副本，然后允许CPU eviction。这个
状态机把keep/demote/drop放到真实槽需求与真实CPU eviction边界，不在GPU allocator热路径扫描，也不
绕过CPU staging、shared flight、SSD完整payload或CRC32。

既有raw已预证动作密度：0025的100-block promotion闭合后，到0030首次再次读取同key前，baseline有
7次不同key SSD reservation/complete，共229块；首批37块在promotion后约0.142s提交、0.184s完成。
因此不需要observe-only模型run；候选Fast区分SSD reservation的`selected_blocks`和不同key payload
成功发布后的`consumed_different_blocks`，并记录相对原生CPU-absent SSD victim的CPU∪SSD
`lower_tier_union_gain_blocks`。consumed或gain为0即No-Go。该局部字段不推断GPU驻留，全三级收益仍只
看端到端物理prefix。

唯一Fast继续继承FP8 LRU的18,672 score prefix、4,403.554 tok/s、2.596435 RPS、3/167 SSD load、
82/2,203 SSD store和fallback=0。候选必须prefix严格提高，吞吐不降，SSD load/store不增，60/60、
0025物理SSD source及同1,600-token boundary输出保持；CPU eviction前同内容reback必须为0。任一失败
立即退役；合法demotion分别报告SSD backed和CPU eviction applied，不用store完成冒充迁移闭合。不扫
lease年龄、水位、容量、rate、seed或dtype。

commit `4a131aa`的唯一原生Fast严格No-Go，工件为
`/root/autodl-tmp/promotion-leased-ssd-victim-fast-4a131aa/lru`。候选60/60，0025真实SSD source、完整
GPU load和同1,600-token boundary输出有效；lease也不是空跑：100 blocks完成marked、selected、不同key
payload consumed和lower-tier union gain，`premature_rewrite_blocks=0`。但同一批100 blocks随后全部进入
CPU eviction blocker，demote requested/backed/applied均为100，局部union收益被完整回迁抵消。

| 指标 | FP8 LRU baseline | Stage S | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 17,600 | -1,072 / -5.74% |
| 全phase连续prefix | 40,368 | 39,296 | -1,072 |
| token throughput | 4,403.554 tok/s | 4,401.861 tok/s | -0.0385% |
| request throughput | 2.596435 RPS | 2.595437 RPS | -0.0385% |
| SSD load | 3 jobs / 167 blocks | 1 / 100 | -2 / -67 |
| SSD store | 82 jobs / 2,203 blocks | 76 / 2,236 | -6 / +33 |
| promotion fallback | 0 | 3 | +3 |

prefix回退只发生在0027的-544和0051的-528 tokens；三个fallback均为
`cpu_allocation_unavailable`。这证明根因不是SSD load或lease动作没有触发，而是CPU eviction动作空间只有
“把当前I写回SSD再逐出I”，不知道刚刚占用I槽的不同key B已经同时拥有CPU+SSD副本。于是I→B的槽覆盖
关系丢失，系统做完一次有效placement后又用反向I/O把它撤销。Stage S实现、CLI、summary和专用测试已
从活跃代码退役，不重跑或调整lease参数。

下一结构候选只补这个缺失动作，不增加第二套ranker。SSD用B成功覆盖promotion lease I时保留I↔B的
短生命周期配对。普通CPU eviction中I成为blocker时，若对应完整B组已经SSD-ready、CPU-ready、ref0且
不受保护，policy直接逐出B的CPU副本：I留CPU、B留SSD，并释放同量CPU槽，不写I、不读B、不改变三级
union。B不可用时严格继承现有demote fallback。

真实时序还把根因推进到promotion allocation本身：0027的`cpu_allocation_unavailable`发生在9.601s，
早于首个I demote request的10.515s；此时前两批66个B已分别在9.312s和9.351s完成SSD发布。因此只在
后续normal eviction换victim不能修首个fallback。Stage T在`reserve_promotion`首次原子reserve失败时，
才从ready pair直接取足完整B组，经vLLM CPU allocator owner的窄接口一次性释放B的CPU副本，并在同一
调用内只重做一次reserve；不足时不partial、不等待、不循环。这不是Stage M对所有SSD-backed内容的
无条件release/write-around，而是由I→B槽交换建立、只在真实promotion缺槽时闭合的需求驱动事务。

Stage S三批I blocker为29/38/33 blocks；同job B在demote前完整发布为29/36/33。普通eviction坚持整批
原子时，第1和第3批预证62-block reciprocal动作；promotion failure前另有66个已发布B可供需求驱动
release，具体ready/ref0数量由owner在同一scheduler线程静态检查，不需要observe-only模型run。

实现保持上述事务边界。SSD pending job保存真实slot覆盖形成的完整I↔B及其union-gain provenance；
B在pending或ready后被touch都会O(1)取消pair。取消、失败和resource-skipped不提前回写I，I继续
CPU-authoritative，只有真实normal blocker或promotion reserve failure才提交fallback。normal chain路径
仍先对完整窗口过滤safe candidate，reciprocal只替换原生前n个blocker；promotion路径捕获第一次失败的
backing副作用，只调用一次vLLM owner原子release并最多retry一次。owner先全量检查ready/ref0，再统一
policy remove、归还free list并发布原生removal event，SAVER不触碰allocator私有状态。

最终受影响聚焦回归111项通过；compileall、diff-check、owner patch dry-run及`docs/contest/`零改动检查
通过。独立终审期间修复了union-gain虚报、chain unsafe排名、pending B touch竞态、取消后提前回写I和
retry异常丢失captured backing，当前无未解决P0/P1/P2。下一步只同步并运行已写明的唯一Fast。

唯一原生Fast在commit `4e38355`完成，工件为
`/root/autodl-tmp/promotion-reciprocal-cpu-victim-fast-4e38355/lru`。60/60，target 0025真实完成SSD→GPU
load并与同1,600-token boundary输出一致；因此失败不是输出或物理来源无效。

端到端结果严格No-Go。score连续prefix为16,000，较FP8 LRU的18,672下降2,672（-14.31%）；全phase
连续prefix从40,368降至37,696。token/request throughput分别为4,394.774 tok/s和2.591258 RPS，均下降
约0.1994%；promotion fallback从0增至4。SSD load虽从3 jobs/167 blocks降至1/100，SSD store从
82 jobs/2,203 blocks变为76/2,236，但没有转化为更高的有效复用。

关键漏斗推翻了候选前提：lease marked/selected各100块，pair ready只有34块，pair fallback 100块，
reciprocal selected/applied、pressure release applied和persistent union gain全为0。请求0027、0032、
0051的连续prefix分别回退544、1,600、528 tokens。Stage S raw里的“B已发布到SSD”不等于运行时B的
CPU副本已经冷且可原子释放；异步touch、ref、protected和完整事务边界使66块在真正行动时不可用。
因此这是动作空间预证明错误，不是简单的实现漏接。

按预写停止条件不重跑、不等待72 ms、不做partial、不放宽touch/ref/protected，也不扫参数、rate、seed
或capacity。Stage T实现、CLI、summary、vLLM owner补丁和专用测试已从活跃树精确退役，提交与原始
失败工件保留。下一步先重新锚定比赛有效上下文目标并审查真实三级时间线；没有raw非零完整组动作和
净收益预证明前，不再创建相似placement候选。

## 工作流与所有权

- 主Agent负责文档、跨模块集成、Git、SSH、云端进程和最终A/B。
- 架构Agent只负责GPU/vLLM hook与coordinator的高风险设计复核。
- 实现Agent按不重叠文件拆分：GPU adapter/vLLM patch；metrics/runner；测试。
- tester负责数值复算、micro benchmark和原生工件，不重复实现审阅。
- 独立reader持续反证workload/trace/measurement，不参与候选代码。

每一阶段只保留baseline、best candidate和last failure。不得用新增rubric、schema、测试矩阵或文档
代替实际物理prefix、有效上下文和吞吐收益。
