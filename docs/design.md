# 设计方案

## 目标与边界

DDL-SAVER通过vLLM公开KV Connector接口管理跨请求的完整KV block副本，在GPU、CPU和SSD之间保存、降级、提升和回填，不修改vLLM源码。当前能力是外部prefix/KV复用，不拥有vLLM活跃请求的GPU block，也不能绕过vLLM启动时“至少容纳一个`max_model_len`请求”的KV pool检查。

## 当前主架构

```text
vLLM 0.23.0 Scheduler / Worker / PagedAttention
        |
        | built-in OffloadingConnector
        v
SAVEROffloadingSpec（仓库外加载）
  scheduler:
    SAVERPolicyCoordinator（信号、决策、反馈唯一所有者）
    sticky admission + Ghost-guided replacement
    SharedOffloadRegion（完整逻辑块CPU主层）
    SAVERSSDSecondaryTier（持久化SSD次层）
  worker:
    canonical KV cache handlers
    MLT H2D/D2H或经过遥测的安全fallback
        |
        v
run-scoped process-sharded JSONL metrics
```

唯一主入口是`--connector-mode saver-offload`，实现位于
`src/integration/vllm/offloading/`。旧`SAVERConnector`/`SAVERConnectorV2`及其runtime、
payload和storage数据面已从活跃源码退休，历史由Git与progress保留。量化与质量算法保留在
`src/saver/compression/`，但不是在线服务能力。

## 数据所有权

### GPU与CPU

- GPU KV block始终由vLLM拥有；SAVER只通过公开load/store spec读取或回填vLLM分配的物理槽位。
- `SharedOffloadRegion`的一行对应一个完整逻辑offload block，包含全部worker/rank切片；scheduler只在worker transfer成功完成后将其视为CPU可加载。
- logical content hash和group组成`OffloadKey`，物理GPU/CPU block ID只用于寻址，不参与内容身份或prefix位置计算。

### SSD

`SAVERSSDSecondaryTier`始终以完整逻辑block为发布和恢复单位，但`run`与`restart`使用不同的物理布局，不能只把二者理解为checksum强度不同：

- `run`用于单服务、run-scoped的可重建冷层，不承诺进程/主机故障后的复用。启动时创建并截断一个按完整block定长分槽的预分配slab，slot header保存key、group、长度和CRC32，catalog只在本进程内发布；条带worker使用`pwritev/preadv`批量处理任务，避免每个block创建文件、rename和提交SQLite。服务结束后该slab可直接删除，不能跨重启复用。
- `restart`用于跨服务复用和故障门禁；使用BLAKE2b-128，每个payload先`fdatasync`，同一批次按目录合并`fsync`，再批量提交索引，并要求稳定hash seed和完整namespace身份。

restart文件头记录schema、namespace、内容键、group、payload长度、checksum算法/值和effective codec；run slot header记录足以拒绝错key、错group、截断和checksum不符的数据。checksum算法和codec身份进入namespace。namespace schema变化会安全失效可重算的旧root；identity-v0 decoder只供显式迁移或格式诊断，活跃tier不会把identity-v1新对象继续发布到缺少codec身份的v0 root。两种模式的load都保留完整块、checksum和job级staged all-or-nothing CPU commit；`run`降低的是故障持久性、独立文件事务和密码学摘要强度，不是数据校验或命中门禁。算法或namespace不匹配必须拒绝，run payload不得作为restart复用证据。

SSD执行器把load/store拆成有界任务，worker按当前进程CPU affinity自动定容并共享全局load优先级；只要存在读取任务，任何worker都先服务恢复，但单个worker最多连续处理有界数量的load后必须给等待中的write一次机会，避免持续读流永久饿死紧急降级。已取消的排队任务立即从deque移除并唤醒等待worker，不能继续占用有界队列制造假性queue-full。store直接对被vLLM ref count保护的共享CPU行计算checksum并写入，不复制整块Python `bytes`。run按一个job的全部条带完成后一次发布内存catalog，任一条带失败则该run job不发布并归还全部slot。restart按完整key独立执行临时文件、原子rename、目录同步和索引/catalog发布；一个批次可以部分成功，`completed_key_ids`只能包含已完成rename/index/catalog发布的key，不能把未发布key计入物理store。任务、读/写job、待读/写bytes均有硬上限；超过写预算只产生可审计的resource-skipped，不能无界排队。

并发store先把key严格分为`existing`、`pending`和`new`。restart和run都不重复写另一个job已经
持有的pending key，但同一批次的new key仍可正常提交；完成事件分别发布
`skipped_existing_key_ids`、`skipped_pending_key_ids`和`resource_skipped_key_ids`。run写背压
只把本job的new key标为resource-skipped，绝不能把另一个job仍在写入的pending key改成失败。
这种合流减少重复物理I/O，但pending key的最终resident状态仍由原owner job唯一发布。
纯existing duplicate在分类后直接成功返回；即使无关写job已占满队列，也不能把它标成
`write_backpressure`，因为该请求没有产生新的物理写或资源需求。

读取先把同一promotion job的全部block按条带读入一个job级staging区并分别校验；任一block失败或收到取消时不修改CPU目标。全部条带校验成功且job仍有有效consumer后才一次性写入CPU共享区。取消区分排队任务、运行任务和已终态任务；运行中的系统调用可以自然结束，但迟到结果不得再次发布。LRU容量按实际slot/文件字节计算，活跃或受保护key不能被删除；restart启动时清理半写临时文件、删除失效索引并校验孤儿文件。

staging分配和I/O提交本身也属于事务边界：`MemoryError`、尺寸溢出或`submit_batch`
抛出的任意异常都必须回滚read-byte预算、活动key引用
和pending job状态。run catalog项被移除时，若仍有活动读引用，对应slot进入retired集合，直到
最后一个引用释放后才可回到free list，防止slot复用造成ABA式错读。主动取消只产生
`failure_code=canceled`，不把仍通过身份/checksum校验的restart payload当成corruption迁入
quarantine；只有真实解码、身份或checksum失败才隔离数据。

vLLM要求一个外部prefix的全部block同时在CPU primary ready后才会提交GPU load。当多个
请求的promotion总工作集超过CPU池时，直接并发promotion可能互相驱逐并活锁。SAVER
在一次scheduler lookup step内先收集一个请求从起点到首个真实miss之间的完整prefix，
不再逐块边查边分配。step结束时先用`prepare_read`临时pin住已在CPU ready的块，再用
primary的批量`prepare_store`一次性为全部SSD缺失块分配空间；候选不足时该调用不做部分
逐出，已加的临时引用也立即回滚。SSD job成功后在完成回调内立刻pin住新恢复块，直到正式
`prepare_load`已经取得CPU→GPU常规引用；准备失败、请求结束、超时和shutdown均成对释放。
promotion允许多个请求owner，但同时受三层硬预算约束：`promotion_max_owners`、SSD实际
`max_pending_read_jobs`以及所有活跃prefix物理block并集不超过CPU primary的
`promotion_reserve_ratio`。等待请求使用FIFO有界队列；单prefix本身超过预算时立即
fail-open重算。资源暂时不可用时，先比较本请求的真实重算成本、观测load成本、前置
waiter和owner数量：成本缺失或预计等待不再优于重算时立即fail-open；否则等待时间取
硬上限、重算收益余量和成本安全预算三者的最小值，且首次入队形成的绝对deadline不能被
reason变化或重试延长。队列只允许队首竞争reservation，超过`promotion_max_waiters`的新
请求立即重算。`promotion_queue_hard_timeout_s`只约束reserve前的资源等待；
`promotion_stall_timeout_s`只保留为已reserve/已提交I/O后的无进展watchdog，二者不得
混用。load策略决定在资源等待前按请求sticky一次，但预算耗尽始终允许单调退化为重算。
相同物理key同时只允许一个promotion flight。后到请求以consumer身份加入已有flight，按
自己完整prefix所依赖的全部private/shared flight等待；任一consumer结束只撤销自身依赖，
只有最后一个consumer离开才取消底层读取。flight成功后每个仍有效consumer分别取得自己的
临时pin，迟到、失败或已取消完成不得发布为ready。fallback不计external hit，也不会用无限
`deferred`换取虚假命中率。默认owner上限为2、CPU预留比例为1.0；它们是能力上限而非
固定并发承诺；queue硬上限、安全因子和waiter上限默认分别为1秒、2.0和64。实际能否并行
仍由本次prefix几何、联合key集合、成本收益和SSD队列决定。

当单请求完整prefix本身超过CPU联合预留，而KV几何为单group且`block_size_factor=1`时，
manager可以只选择从prefix起点开始、按完整逻辑block边界截断的最大可恢复前缀，尾部明确
返回miss并由vLLM重算。该路径绝不恢复中间洞或半个KV group；其他几何继续fail-open整请求
重算，直到有专门正确性矩阵证明部分恢复安全。

promotion scan只是初步观测。真正占用CPU reserve前，manager必须按所选完整prefix顺序重新
查询`primary ready`、已有active flight和secondary tier，并据此重建ready、dependency、
pending和secondary-load集合。这样同一scheduler step内被前一owner驱逐的“旧ready”块会重新
归入secondary，而不会在预留后形成前缀洞；若任一选中key在三处都不存在，则以
`source_missing_after_revalidation`整请求fail-open重算，不能预留剩余子集或制造虚假命中。

load准入比较的是请求级完整prefix成本。客户端通过`kv_transfer_params`提供经测量的
`cost_us + token_count + source`，scheduler只按本次可物理恢复tokens缩放；SSD侧仅用成功
load job更新每block EWMA，再按本次缺失物理block数聚合。正式吞吐的重算画像来自独立
native/no-APC、同model/context、单并发低负载cold prefill中位数，不能复用压力门禁中可能
远短于`context_len`的target。成本未知时保留`None`并fail-open正确性路径，不伪造0。

store与backing分两级准入。`run + adaptive + deferred`性能路径未显式配置时，第一次把
逻辑prefix前64个完整block接纳到CPU，随后每增加一个真实owner按factor 4几何扩大frontier；
容量clamp仍只保留leading完整KV group。restart、eager及其他非性能路径继续使用16-block、
factor 1的旧线性语义；显式配置优先。原拒绝决策只有进入本次有界窗口后才可单调升级为CPU
接纳，不能越过当前frontier一次解锁整个prefix。KV group只影响物理payload数，不重复占用
逻辑position或probation token预算。SSD backing还必须满足更强条件：
存在真实CPU reuse，或请求级预计重算收益大于本次全部物理block的store、未来load和margin。
成本未知且没有物理reuse时保持`backing_tier=None`。三级链路、restart和corruption资格配置
使用`store_admission_mode=all`，不能用自适应少写规避功能门禁。

adaptive内置引擎对超出本owner窗口的tail是由`token_start`和`request_seen_count`完全决定的
拒绝。该区间不再逐块构造完整feature和写重复JSON，而是返回相同的逐key sticky decision，
同时发布一个带`decision_count`、逻辑/物理block数和token范围的批量`policy_decision`。聚合器
按`decision_count`恢复逻辑计数；自定义策略引擎不走此快路径，防止绕过队友的新决策逻辑。
请求在尚未形成第一个完整block、因而还没有canonical key时就登记为活跃；结束或reset时
必须对称清除，避免前台请求预算把真实压力误判为空闲。SSD成本学习使用worker实际执行时钟，
submit到scheduler迟轮询的生命周期延迟只保留为用户可见指标，不能污染后续准入。

namespace至少包含模型ID、显式revision、解析后的HuggingFace commit、模型配置摘要、可选权重指纹、tokenizer、RoPE、KV groups、dtype、block几何、并行拓扑、vLLM/LMCache版本、prefix hash算法、Python hash seed身份和SSD持久化模式。可变本地权重目录应使用`--saver-model-fingerprint`提供不可变身份。显式`--saver-ssd-root`表示跨服务restart模式，runner在server进程启动前固定`PYTHONHASHSEED`；没有稳定seed的随机Python hash只能用于run-scoped目录，不能复用旧索引。

读任务、写任务和待写字节分别设置上限。写侧超过上限时，不阻塞vLLM CPU父任务，而是将尚未存在的SSD backing记为`resource_skipped`并允许后续重算；已存在的重复key保持resident。该路径不是I/O失败，也不产生physical store或external hit。读取队列饱和则返回失败，由tiering生命周期fail-open重算。deferred manager额外限制同时在飞的background backing job；只要存在promotion/SSD read就不启动新写，非urgent写还必须等待活跃前台请求数落入预算。urgent backing可以解开CPU逐出，但仍服从全局读优先、有界公平和在飞写上限。

普通run默认使用deferred backing：GPU→CPU成功后先让完整块在CPU可用，CPU超过高水位时只维持“已落SSD且可安全逐出”的滚动储备；储备目标结合CPU比例、已backed/inflight块和近期store burst的有界EWMA，并钳制到SSD物理容量。一次由低压跨越高水位只创建有限pressure episode信用；没有净储备增长时信用会耗尽并停止非紧急写，直到压力回落后才重置，避免持续高压形成无限写循环。候选按完整逻辑block及其全部预期KV group原子进入单步字节预算，缺group或整组超过硬上限时整体延后，不能写半组制造不可恢复状态。真正需要逐出未备份块时，replacement先请求urgent backing并原子返回deferred，绝不先丢数据；连续两次资源失败后才fail-open丢弃并允许以后重算。显式跨服务SSD root和corruption门禁默认使用eager backing，保证服务停止前已发布完整持久副本。`tier_stress`持续制造CPU逐出时，大部分被接纳块最终仍应写SSD；deferred减少的是尚未面临逐出的驻留块写放大，不会回避三级链路。

## MLT与fallback

`--mlt-mode auto|on|off`控制新路径的双向MLT：

- `auto`是默认值。只有单KV group、`block_size_factor=1`、单worker、标准五维同dtype布局、锁页连续staging和精确page geometry全部满足，并通过真实CUDA正确性自检及相对性能门禁后，才同时启用H2D与D2H MLT。相对性能门禁在未发布任何缓存状态前，使用少量未分配block交替测量三次MLT与vLLM native双向roundtrip中位数；MLT超过native的1.25倍时明确记录`requested=auto/effective=native`及测量值，避免能力可用但生产性能显著更差。固定性能诊断必须显式传`--mlt-mode off`，不能依赖默认值。
- `on`要求MLT能力、正确性自检和启动测量必须完成，否则服务启动失败；它忽略1.25倍慢速阈值并强制MLT，供严格功能门禁和专项优化使用，不代表默认性能选择。
- `off`明确使用vLLM native handler并保留同口径传输遥测。
- WSL的原生shared-mmap swap在本机出现过CUDA illegal address，因此`auto`明确使用同步canonical copy，effective engine记录为`wsl-safe-copy`。这不是原生Linux性能配置。

vLLM 0.23 canonical KV cache以二维`torch.int8` tensor暴露底层字节页。它是storage view，不代表逻辑KV采用FP8/int8量化。adapter必须从`AttentionSpec`取得逻辑dtype、`kv_quant_mode`、block/head geometry、padding和NHD/HND布局，再把完整字节页零拷贝解释成MLT需要的五维视图。当前只资格化单group、单worker、非量化、无padding且K/V对称的FP16/BF16/FP32 attention；真实量化或非标准page明确拒绝，不能猜测。

启动自检使用独立scratch KV tensor执行D2H/H2D roundtrip，并检查目标和guard block。运行时每个异步job持有staging、kernel参数和CUDA event直到完成；H2D consumer等待transfer event，D2H在生产stream之后提交。几何、布局、逻辑dtype、量化模式、边界、完整token数或copy结果不符均fail closed。

资格化的MLT主机页重排可使用`src/saver/dataplane/cpu_page_ops.cpp`窄C++快路径。它只负责canonical CPU字节页与连续MLT staging之间的同步pack/unpack，不接管状态机、SSD事务、CUDA kernel或vLLM生命周期。共享库使用稳定C ABI按源码和ABI摘要编译到用户缓存，不依赖PyTorch C++ ABI；`auto`编译/加载失败时回退Python，`on`明确失败，`off`强制Python。staging采用按精确shape复用的有界页锁定池，只有对应CUDA event完成后才可归还，容量不足时允许一次性分配而不破坏正确性。遥测分别记录staging获取、host pack/unpack、mapping准备和kernel提交时间；这些host阶段不能冒充GPU kernel完成时延。

旧LMCache-derived helper也遵守相同底线：不再静默替换block size，不截断仍在飞行的buffer引用，显式区分NHD/HND，并在MLT保存失败时回退到per-layer完整保存。

## 调度与策略

- primary、tiering和SSD tier共享一个scheduler侧`SAVERPolicyCoordinator`；策略接口和字段语义见`docs/policy-contract.md`。
- admission按canonical内容而非物理KV group使用有界sticky decision；最多只允许“拒绝→CPU”和“CPU→SSD backing”两次单调升级，已接纳或已backing的块不降级。
- replacement policy必须遵守vLLM ref count和protected key，候选不足时返回`None`，不得部分逐出。
- store decision同时表达CPU admission和可选SSD backing；load decision只控制本次promotion。策略不能直接改payload、索引、ref count或任务完成状态。
- `policy_mode=saver`接入Ghost/乘法权重ranking；只有物理逐出才登记ghost，之后真实ready才产生反馈。异常或选择结果非法时确定性回退LRU。
- 生产Ghost年龄统一使用scheduler step。`local_access`只允许在专用diagnostic A/B中复现
  旧engine-local counter，并且只改变成功eviction的observation和`on_access` recall age；
  victim scoring、recency和探索仍使用scheduler step，不能把它发布为第二套生产策略。
- `policy_mode=lru`是同数据面的公平静态基线：仍执行相同CPU/SSD准入、deferred backing、urgent backing、load和失败合同，但不构造Ghost/在线权重、不训练权重、不累计详细策略feature，也不发学习feedback；淘汰严格使用vLLM维护的LRU候选顺序，未完成SSD backing的块仍不得提前逐出。不能让名义LRU暗中承担SAVER学习开销或绕开数据安全生命周期。
- `policy_mode=arc`保留既有学习路径，但当前没有与deferred backing一致的ownership合同，因此配置组合`arc + deferred`在启动时明确拒绝；ARC只能配eager backing，不能静默降级或产生无owner的后台写。
- 八维position/dependency/access/recency/shared/ref/complete均已有scheduler真实来源；`request_seen_count`来自真实活跃/已完成owner，`complete`不再是死特征。请求可携带同context冷态TTFT实测成本，scheduler按物理可复用tokens缩放后与成功SSD store/load的每物理block EWMA比较；画像缺失或无成功I/O样本时对应字段保持`None`。APC同请求覆盖仍不可用。策略收益尚未验收，当前三级链路正确性不依赖策略收益结论。

## 指标语义

每个进程向`<run_id>.<role>.p<pid>.jsonl`追加事件。metrics schema v4汇总器只读取目标run ID，记录commit/dirty/model/port、MLT requested/effective/fallback reason及相对性能门禁明细、成功与失败block/token/bytes、admission、external lookup、SSD store/load、transfer latency以及策略feature/decision/feedback/weight/fallback。它还记录每个store prefix的CPU/SSD准入汇总、promotion进入队列/预留/等待/释放/回退的原因和耗时，以及background backing提交或延后的原因。SSD异步job只标记`foreground_store`、`deferred_backing`、`promotion_load`等origin，绝不按时间、key或“最近请求”反推HTTP请求归属；请求ID只出现在scheduler同步决策和完整prefix组装生命周期事件中。store/backing准入、sticky升级和background defer原因分别汇总，不能从最终文件数反推。遥测使用进程内共享长期开启的append fd和有界缓冲；`summary`省略可由job完成事件精确重建的逐块publish事件，`diagnostic`逐事件刷新，`off`只允许非证据型局部性能诊断。汇总consumer兼容可选的`event_count`并按其展开逻辑反馈数，以便读取历史batched工件；当前producer不合并逐请求策略事件。

diagnostic模式额外发布`external_gpu_load_prepared/completed`，按request、logical position、
完整KV group和`cpu_primary|ssd_promotion`来源归属；SSD来源还必须携带
`job_id/flight_generation`。worker搬运和SSD子集使用physical-key blocks/tokens闭合，
prefix coverage使用logical-position/group账闭合，两套账不能互相推断。缺失、重复、
来源不一致、计数不闭合或malformed aggregate event都会令funnel无效；`prepared`不算完成，
正式命中仍只采成功物理完成counter。

- `external_lookup_positive_count`：scheduler发现完整块已在CPU主层就绪的次数。
- `external_hit_tokens`：CPU到GPU handler成功完成的物理token数；失败job不计入。
- `demote_count`/`promote_count`：SSD job实际完成并物理发布/恢复的逻辑block数，不是尝试数或job数；部分失败只计已完成block和bytes，同时保留failure code与failed key。
- vLLM APC `cached_tokens`与SAVER外部token严格分开。
- 请求样本显式标记`cold`、`gpu_reference`、`pressure`和`recovery`；reference请求计入
  workload吞吐，但不混入cold/recovery平均延迟。吞吐窗口只覆盖实际请求和规定的
  arrival delay，不包含启动、环境采集或报告写入。
- GPU→CPU、CPU→SSD、SSD→CPU和CPU→GPU成功任务分别记录batch latency，聚合
  count/mean/p50/p95/p99/max。没有样本保持`null`，策略侧`load_cost_us` EWMA不能
  替代比赛访问延迟。MLT GPU↔CPU任务的总延迟从handler接受任务时开始，包含staging获取、
  映射准备、kernel提交、完成等待和必要的host gather/scatter；分段字段仅用于定位，不能与
  一个从中途开始计时的“总延迟”混用。
- MLT静态KV layer geometry、device `kv_ptrs`和block内slot offset在worker context内复用；
  每个job只把本次GPU block ID放到transfer stream，并在设备侧展开slot mapping。映射tensor
  与CUDA event一起由pending job持有到完成；block ID先写入锁页host tensor再异步上传，避免
  transfer stream等待计算流时同步阻塞提交线程。资格失败仍按`auto/on`合同fallback或拒绝启动。
- SSD store进一步拆分queue wait、CPU snapshot、encode/checksum、write、data sync、rename/dir sync、index commit、eviction和worker总耗时；SSD load拆分queue wait、index lookup、read、decode/checksum、CPU commit和worker总耗时。每项保留count/mean/p50/p95/p99/max，便于区分队列、事务和介质瓶颈。
- 单run只发布绝对request/output/total-token throughput。正式增幅由外部编排器在
  固定trace和SLO下配对计算；有效上下文扩展以固定请求长度的物理可复用工作集为
  对象，以GPU-only APC为基线，不使用单请求OOM边界。
- `competition_metrics.json.scorecard`直接按`native`、`apc`、`lmcache-cpu`和
  `saver-offload`给出四项比赛指标及系统开销。每个值必须同时携带unit、source、valid和
  unavailable_reason；KV命中来自同trace的reuse ledger，吞吐增幅只来自已确认goodput边界，
  上下文倍数只来自非右删失容量边界。scorecard不生成综合总分，也不从原始字段猜值。
- scorecard的物理命中分子还必须通过按mode固定的source白名单：SAVER只接受run-scoped或
  SAVER external-hit token counter，LMCache只接受physical-retrieved token counter，APC/native
  只接受逐请求API/detailed cached-token来源。来源未知、跨mode借用、同组point来源不一致或
  gate未标记verified时整项为N/A，不能因数值范围看似合理而采信。
- qualification gate中的整数counter和延迟必须是有限数；拒绝NaN、Inf、负数、非整数token、
  `hit_tokens > eligible_tokens`以及与token比例不一致的rate。统一`cache_hit_tokens`还必须与
  SAVER external、LMCache retrieved、APC API或native零命中的原始counter逐mode完全一致。
  SAVER的SSD load/CPU→GPU latency count和LMCache retrieve count必须是正整数，APC的external
  counter必须为0。
- SSD权威因果事件是成功`complete_load`之后发布的`promotion_gpu_load_completed`，其中携带
  实际完成的物理key；`promotion_gpu_load_prepared`只说明GPU load引用已准备，保留为诊断，
  不能证明传输完成。跨重启SSD恢复至少要求按timestamp排序的同key
  `ssd_load_complete → promotion_gpu_load_completed`；同run完整三级往返还要求同key
  `ssd_store_complete → ssd_load_complete → promotion_gpu_load_completed`。因果未闭合时
  `reuse_tier`必须为`cpu_or_ssd_unattributed`，不能仅凭总量相等推断SSD命中。
- 普通观测窗口可以保留restart部分失败批次中已真实发布key的因果链，因为链路只消费
  `completed_key_ids`；严格`functional_evidence_gate`除此之外还要求
  `ssd_store_complete`和`ssd_load_complete`的failure count都为0，部分成功不能冒充资格通过。

trace v2结构/连通性候选继续使用v2 schema且保持旧工件兼容。当前生成器实现版本为7，并新增
场景特有v3 schema。v3外层仍固定为6场景 × 5 phase × 16角色，但RAG、对话、Agent、代码扫描、
多租户和冷热迁移分别使用独立状态机；逐请求保存state、reuse intent、family/parent、
session/tenant、interference/pressure和arrival scale。

生成器先按family→parent→member构造真实层级token prefix，再把完整prompt拟合到目标token数。
对话turn-1→turn-2→turn-3是严格增长链。每个完整`prefix_group`继续保存
`reported_prefix_tokens`、`prompt_lcp_tokens`和`prompt_lcp_token_ids_sha256`；v3额外保存每条
请求与此前同family请求的最大token-ID LCP、来源request ID和SHA，以及family/parent lineage。
这些是逻辑可复用上界，不是物理命中预测。不能单独tokenize suffix后相加，也不能只用prefix
文本开头检查代替token-ID LCP，因为BPE merge可能跨边界。
每个manifest只冻结一个arrival profile及其`arrival_profile.offsets_sha256`；三种profile需要
分别物化为三个独立bundle，不能在同一manifest中事后切换。

competition入口必须用当次`--model-path`在本地重新加载tokenizer，先要求其identity与
manifest tokenizer identity完全一致，再重新tokenize全部prompt、计算每组LCP并核对上述
catalog字段。v3还必须重算eligible reuse来源和prefix lineage。结果写入
`token_lcp_verification`；只有基础、eligible reuse和lineage均verified才能进入运行。
结构coverage和prefix文本检查不能替代这一步，tokenizer identity或任何LCP证据不一致都拒绝。
verification后入口再次读取manifest并比较完整对象，而非只比较trace SHA，防止校验期间
catalog、tokenizer或LCP字段变化后验证结果与实际回放工件脱钩。

## 验证状态

动态状态统一见`docs/current-status.md`，本设计不维护滚动实验日志。当前证据必须按提交分层：

- `f5c3ea7`：short-write、queue saturation、native-copy三级恢复、MLT分类和强制双向功能；
  当次`auto`因MLT/native=1.527回退native。
- `7b2dcd3`（含`a30b155`）：原失败480请求trace确认promotion固定约30秒等待已闭合，
  queue p95为1.198 ms，物理三级恢复保留。
- `c0c57ce`：online/LRU同数据面配对入口和720项本地/原生测试；首次低压力配对物理结果
  相同，未证明在线策略收益。
- `db87c70`：真实Qwen3-4B tokenizer物化v3，并在同提交闭合persistence三运行/账本、
  shared-flight、partial-prefix和MLT off/auto/on最小原生资格；一次固定顺序校准出现
  可归属物理恢复分叉，但不证明策略收益。
- `ec027e9`：正式point对per-request same-boundary正确性证据fail closed；当前runner不会把
  cross-boundary digest或专项资格冒充本次480请求的payload oracle。
- `c947811`：两个固定pair在真实Qwen3-4B服务中闭合GPU-resident reference、
  SSD-only receipt、SSD→GPU promotion和输出一致性；该资格不覆盖普通480 replay或性能。
- `6e23d96`：`ljx-policy`合并态的唯一低压力原生点完成；online/LRU外部恢复总量同为
  111 blocks/1776 tokens，但来源构成不同且online端点更差，策略性能No-Go。
- `db4ba68`：本地闭合diagnostic-only逐request/source归属、physical-key与
  logical-position双账，以及固定`scheduler -> local_access` ghost-clock A/B runner；
  没有运行原生A/B，也没有性能结论。

当前没有正式性能、有效上下文扩展、吞吐增幅、在线压缩、多模型、多KV group或多GPU/TP/PP
结论。v2只具备历史结构/身份/连通性合同；v3已闭合单GPU最小资格、一次开发期物理分叉校准
和两个固定pair的same-boundary正确性，但普通480 replay仍没有逐请求同边界oracle，也缺
顺序平衡、多seed和SLO边界，不能升级为正式性能trace。

## 第三方边界

- vLLM：Apache-2.0；使用built-in `OffloadingConnector`、公开`OffloadingSpec`和canonical KV offload API，未复制或修改vLLM源码。
- LMCache：Apache-2.0；只调用已安装包的`multi_layer_kv_transfer`和布局工具，衍生适配文件保留来源说明。
- LMCache能力采用选择性复用，SAVER保留策略、promotion、SSD事务和指标所有权；完整
  make/buy/reuse决策见`docs/lmcache-integration-boundary.md`。
- 逐文件归属、版本和许可证见`third_party/README.md`及`docs/references/README.md`。
