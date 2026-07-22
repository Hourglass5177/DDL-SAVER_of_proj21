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

主入口是`--connector-mode saver-offload`，实现位于`src/integration/vllm/offloading/`。旧`SAVERConnectorV2`保留为`saver-v2-legacy`兼容、历史回归和尚未迁移的压缩实验路径，不再作为新增数据面功能的默认落点。

## 数据所有权

### GPU与CPU

- GPU KV block始终由vLLM拥有；SAVER只通过公开load/store spec读取或回填vLLM分配的物理槽位。
- `SharedOffloadRegion`的一行对应一个完整逻辑offload block，包含全部worker/rank切片；scheduler只在worker transfer成功完成后将其视为CPU可加载。
- logical content hash和group组成`OffloadKey`，物理GPU/CPU block ID只用于寻址，不参与内容身份或prefix位置计算。

### SSD

`SAVERSSDSecondaryTier`以一个不可变文件保存一个完整逻辑block。两种持久性共享临时文件完整写入、原子`rename`和批量SQLite WAL索引提交，但保证不同：

- `run`用于单服务、run-scoped的可重建冷层，不承诺进程/主机故障后的复用；使用CRC32检测传输/介质偶发损坏，省略逐文件`fdatasync`和目录`fsync`，使用批量索引事务降低热路径写放大。
- `restart`用于跨服务复用和故障门禁；使用BLAKE2b-128，每个payload先`fdatasync`，同一批次按目录合并`fsync`，再批量提交索引，并要求稳定hash seed和完整namespace身份。

文件头记录schema、namespace、内容键、group、payload长度、checksum算法/值和effective codec，checksum算法也进入namespace身份。两种模式都保留完整块、checksum、原子可见性和staged load正确性；`run`降低的是故障持久性和密码学摘要强度，不是数据校验或命中门禁。算法或namespace不匹配必须拒绝，run payload不得作为restart复用证据。

SSD执行器把load/store拆成完整块任务，读写worker按当前进程CPU affinity自动定容；读worker优先恢复、写worker优先降级，空闲时可以跨队列steal。store直接对被vLLM ref count保护的共享CPU行计算checksum并以`writev`写入，不再复制整块Python `bytes`；同一job的目录同步合并，最终只做一次SQLite事务。任务和待写字节仍有硬上限，不允许无界排队。

读取先把同一promotion job的全部block并行`pread`到一个job级staging区并分别校验；任一block失败时不修改CPU目标。全部校验成功后才一次性写入CPU共享区。`run`也遵守该规则，不能用降低持久性换取部分load可见。LRU容量按实际文件字节计算，活跃或受保护key不能被删除；重启时清理半写临时文件、删除失效索引并校验孤儿文件。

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
fail-open重算，暂时无owner/CPU/I/O额度时等待，超过`promotion_stall_timeout_s`后重算。
共享的在飞block只等待原owner完成，不重复读取。fallback不计external hit，也不会用无限
`deferred`换取虚假命中率。默认owner上限为2、CPU预留比例为1.0；它们是能力上限而非
固定并发承诺，实际能否并行仍由本次prefix几何和SSD队列决定。

load准入比较的是请求级完整prefix成本。客户端通过`kv_transfer_params`提供经测量的
`cost_us + token_count + source`，scheduler只按本次可物理恢复tokens缩放；SSD侧仅用成功
load job更新每block EWMA，再按本次缺失物理block数聚合。正式吞吐的重算画像来自独立
native/no-APC、同model/context、单并发低负载cold prefill中位数，不能复用压力门禁中可能
远短于`context_len`的target。成本未知时保留`None`并fail-open正确性路径，不伪造0。

store与backing分两级准入。run性能路径默认`store_admission_mode=adaptive`：第一次只把
逻辑prefix前16个完整block接纳到CPU，避免一次性长prefix在尚无复用证据时制造全量D2H；
每增加一个真实owner只把可接纳边界再扩展16个逻辑block，原拒绝决策只有进入本次有界
窗口后才可单调升级为CPU接纳，不能由第二个请求一次解锁整个prefix。KV group只影响物理
payload数，不重复占用逻辑position或probation token预算。SSD backing还必须满足更强条件：
存在真实CPU reuse，或请求级预计重算收益大于本次全部物理block的store、未来load和margin。
成本未知且没有物理reuse时保持`backing_tier=None`。三级链路、restart和corruption资格配置
使用`store_admission_mode=all`，不能用自适应少写规避功能门禁。

adaptive内置引擎对超出本owner窗口的tail是由`token_start`和`request_seen_count`完全决定的
拒绝。该区间不再逐块构造完整feature和写重复JSON，而是返回相同的逐key sticky decision，
同时发布一个带`decision_count`、逻辑/物理block数和token范围的批量`policy_decision`。聚合器
按`decision_count`恢复逻辑计数；自定义策略引擎不走此快路径，防止绕过队友的新决策逻辑。

namespace至少包含模型ID、显式revision、解析后的HuggingFace commit、模型配置摘要、可选权重指纹、tokenizer、RoPE、KV groups、dtype、block几何、并行拓扑、vLLM/LMCache版本、prefix hash算法、Python hash seed身份和SSD持久化模式。可变本地权重目录应使用`--saver-model-fingerprint`提供不可变身份。显式`--saver-ssd-root`表示跨服务restart模式，runner在server进程启动前固定`PYTHONHASHSEED`；没有稳定seed的随机Python hash只能用于run-scoped目录，不能复用旧索引。

读任务、写任务和待写字节分别设置上限。写侧超过上限时，不阻塞vLLM CPU父任务，而是将尚未存在的SSD backing记为`resource_skipped`并允许后续重算；已存在的重复key保持resident。该路径不是I/O失败，也不产生physical store或external hit。读取队列饱和则返回失败，由tiering生命周期fail-open重算。deferred manager额外限制同时在飞的background backing job；只要存在promotion/SSD read就不启动新写，非urgent写还必须等待活跃前台请求数落入预算。urgent backing可以解开CPU逐出，但仍服从读优先和在飞写上限。

普通run默认使用deferred backing：GPU→CPU成功后先让完整块在CPU可用，CPU超过高水位时只维持“已落SSD且可安全逐出”的滚动储备；储备下限取CPU块数5%与最近store批次的较大值。真正需要逐出未备份块时，replacement先请求urgent backing并原子返回deferred，绝不先丢数据；连续两次资源失败后才fail-open丢弃并允许以后重算。显式跨服务SSD root和corruption门禁默认使用eager backing，保证服务停止前已发布完整持久副本。`tier_stress`持续制造CPU逐出时，大部分被接纳块最终仍应写SSD；deferred减少的是尚未面临逐出的驻留块写放大，不会回避三级链路。

## MLT与fallback

`--mlt-mode auto|on|off`控制新路径的双向MLT：

- `auto`是默认值。只有单KV group、`block_size_factor=1`、单worker、标准五维同dtype布局、锁页连续staging和精确page geometry全部满足，并通过真实CUDA正确性自检及相对性能门禁后，才同时启用H2D与D2H MLT。相对性能门禁在未发布任何缓存状态前，使用少量未分配block交替测量三次MLT与vLLM native双向roundtrip中位数；MLT超过native的1.25倍时明确记录`requested=auto/effective=native`及测量值，避免能力可用但生产性能显著更差。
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
- 八维position/dependency/access/recency/shared/ref/complete均已有scheduler真实来源；`request_seen_count`来自真实活跃/已完成owner，`complete`不再是死特征。请求可携带同context冷态TTFT实测成本，scheduler按物理可复用tokens缩放后与成功SSD store/load的每物理block EWMA比较；画像缺失或无成功I/O样本时对应字段保持`None`。APC同请求覆盖仍不可用。策略收益尚未验收，当前三级链路正确性不依赖策略收益结论。

## 指标语义

每个进程向`<run_id>.<role>.p<pid>.jsonl`追加事件。metrics schema v4汇总器只读取目标run ID，记录commit/dirty/model/port、MLT requested/effective/fallback reason及相对性能门禁明细、成功与失败block/token/bytes、admission、external lookup、SSD store/load、transfer latency以及策略feature/decision/feedback/weight/fallback。它还记录每个store prefix的CPU/SSD准入汇总、promotion进入队列/预留/等待/释放/回退的原因和耗时，以及background backing提交或延后的原因。SSD异步job只标记`foreground_store`、`deferred_backing`、`promotion_load`等origin，绝不按时间、key或“最近请求”反推HTTP请求归属；请求ID只出现在scheduler同步决策和完整prefix组装生命周期事件中。store/backing准入、sticky升级和background defer原因分别汇总，不能从最终文件数反推。遥测使用进程内共享长期开启的append fd和有界缓冲；`summary`省略可由job完成事件精确重建的逐块publish事件，`diagnostic`逐事件刷新，`off`只允许非证据型局部性能诊断。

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

## 已验证与未验证

提交`a6ed2eb`在WSL、Qwen3-1.7B、`SAVER_LOAD_VERIFY=1`、`tier_stress`下完成40/40请求并`exact_match=true`；429个完整block保存并降级到SSD，8个block从SSD提升并回填GPU，外部恢复128 tokens，SSD读写均非零。工件为`tmp/saver-offload-tier-a6ed2eb/`，只作开发功能证据。

clean原生Linux证据已分别完成：`9471389`记录三运行跨服务持久化、首次新store前复用、定点corruption/quarantine和exact自愈；`e963aa2`记录`mlt-mode=auto`的双向MLT strict roundtrip。两者证明当时clean commit上的单卡Qwen3-4B功能，不证明正式性能、多拓扑或多模型。

策略数据合同和单次SSD故障hook在232项单元测试通过。clean提交`60426bc`的原生`auto` strict运行完成双向MLT、三级物理闭环、128 external tokens和exact recovery；`multi_round`完成712次Ghost/FTRL更新，access/reuse/complete/recency等核心信号非零。ENOSPC、publish后index前错误和load commit前取消也已形成原生定点工件。仍未完成：并发shared信号、APC/recompute成本、真实crash/short-write/queue saturation/NVMe长压、多模型/非标准KV group、策略收益、冷层压缩、多GPU/TP/PP以及正式五维矩阵。完整证据边界见`docs/analysis/2026-07-14-native-policy-and-fault-gates.md`。

## 第三方边界

- vLLM：Apache-2.0；使用built-in `OffloadingConnector`、公开`OffloadingSpec`和canonical KV offload API，未复制或修改vLLM源码。
- LMCache：Apache-2.0；只调用已安装包的`multi_layer_kv_transfer`和布局工具，衍生适配文件保留来源说明。
- 逐文件归属、版本和许可证见`third_party/README.md`及`docs/references/README.md`。
