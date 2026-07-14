# DDL-SAVER 系统审计与决赛整改报告

日期：2026-07-13

首版审计基线：`gzy` 分支，提交 `d49ec03`；整改起点为审计提交 `a35b55e`

审计范围：源代码、测试、README、设计/复现文档、实验指南、历史结果与本地赛题要求

报告状态：第五版；首版审计提交为`a35b55e`，2026-07-14已记录原生OffloadingSpec主路径、完整块SSD、MLT能力门禁、策略合同和clean原生功能证据

## 1. 报告目的

本报告用于回答四个问题：

1. 当前代码实际支持什么，不支持什么。
2. 哪些问题是确定的代码缺陷，哪些只是尚未验证。
3. 哪些历史指标仍可作为背景，哪些不能再用于决赛结论。
4. 决赛前应按什么顺序修复、验证和整理材料。

本报告不以测试数量代替系统正确性，也不把 WSL 功能 smoke 当作原生 Linux 性能证据。涉及真实性能、SSD 长压、正式矩阵和平台通用性的任务，必须在 AutoDL 原生 Linux 或其他正式环境完成后再关闭。

## 2. 审计方法与证据等级

本次审计按以下顺序进行：

- 阅读 `README.md`、`docs/design.md`、`docs/reproduction.md`、赛题摘要和实验指南。
- 顺着 `SAVERConnectorV2` 的 scheduler lookup、metadata、worker load、save、catalog、movement、SSD、eviction、telemetry 调用链阅读源码。
- 对照 `tests/test_saver/` 判断正常路径、失败路径和并发路径的覆盖情况。
- 对照最近 WSL smoke 工件及历史 AutoDL 结果，核查指标是否能证明对应代码路径。
- 对照比赛评分项检查性能、开销、通用性、创新性、工程质量和披露材料。

证据等级：

| 等级 | 含义 |
|---|---|
| E1 | 可从当前源码直接推出的确定缺陷或行为 |
| E2 | 已有单元测试、WSL smoke 或结果工件支持 |
| E3 | 高风险设计缺口，需要故障注入或真实环境验证 |
| E4 | 只能在 AutoDL/正式环境确认的性能或平台结论 |

## 3. 当前系统边界

当前主线是vLLM内置`OffloadingConnector`加载仓库外`SAVEROffloadingSpec`，主要能力包括：

- 通过公开`OffloadingSpec`和canonical KV offload API接入，不修改vLLM源码。
- 使用vLLM `SharedOffloadRegion`保存完整逻辑CPU block，由scheduler管理tier生命周期。
- 使用SAVER完整块SSD次层实现原子写、checksum、SQLite WAL index、restart reconciliation和LRU容量。
- 使用sticky admission、受ref/protected约束的advisory replacement和run-scoped telemetry。
- 使用启动自检后的双向MLT；不满足门禁时使用明确记录effective engine的安全fallback。

必须明确的限制：

- legacy V2仍受单进程tensor payload限制；新主路径的CPU数据由vLLM shared region管理，但多进程/多GPU拓扑尚未形成正式验证证据。
- 旧WSL工件报告为Qwen3-1.7B但EngineCore实际加载默认Qwen3-0.6B，其模型标签已作废。提交`a6ed2eb`的干净WSL新主路径确认实际Qwen3-1.7B：40/40、exact match、429个demote、8个promote、128 external tokens和双向SSD I/O。
- 历史 APC-first 矩阵中 SAVER 外部 load 为 0，不能证明 CPU/SSD/MLT 回填收益。

## 4. 执行摘要

当前项目已完成数据主路径收敛和单卡原生功能验收：OffloadingSpec通过go/no-go，CPU/SSD以完整逻辑block为事务单位，SSD具备原子发布、checksum、跨服务复用、损坏隔离和定点故障门禁，MLT默认`auto`并在clean原生Linux通过双向strict gate。策略合同也已接入真实物理动作和Ghost/FTRL反馈。仍不能把“MLT/策略性能收益、多模型/多拓扑通用性、正式系统开销、上下文扩展能力”作为已证实结论。

剩余最高优先级工作集中在四类：

1. 补真实并发shared工件、APC/recompute成本来源和真实crash/short-write/长压门禁。
2. 扩展非Qwen、多KV group、多GPU/TP/PP和不同MLT布局的功能矩阵。
3. 由ljx在稳定合同上实现并验证LRU/ARC/GDSF与在线策略，由sql实现冷层在线压缩。
4. 系统稳定后，通过关闭功能验证开关的多次重复矩阵证明策略、MLT和压缩收益。

后续顺序为：AutoDL 功能门禁 → 系统开销采样 → 正常性能矩阵 → 策略/MLT/压缩消融 → 上下文 sweep → 决赛材料。

### 4.1 2026-07-14主路径复核

本轮没有继续为legacy V2叠加第三套状态机，而是完成了本报告第7节建议的限时原型并通过go/no-go：

1. vLLM内置`OffloadingConnector`拥有scheduler/worker lifecycle；SAVER不再自行模拟完整块完成通知。
2. CPU主层只有canonical shared row这一种物理表示；SSD以完整row为事务，不存在per-layer catalog先完成、payload后补齐的窗口。
3. SSD写入使用临时文件、数据同步、原子rename、目录同步和WAL索引；load先全量staging/checksum再修改CPU目标。
4. MLT由几何/布局/拓扑/锁页内存和CUDA roundtrip共同门禁，requested/effective/fallback reason进入run-scoped指标；WSL不再调用会触发illegal address的shared-mmap native swap。
5. admission对logical key做sticky decision，SSD成功block数、CPU→GPU成功token和scheduler ready事件分别计数，不用job数或TTFT代替物理量。

本轮新发现并已关闭的问题包括：legacy MLT静默替换block size、在飞行H2D buffer只保留最近32个、默认stream与current stream排序错误、MLT pin分配/packed保存失败后丢弃deferred payload、SSD重启reconcile使用陈旧known集合、删除文件未同步目录、offload指标未透传commit/dirty身份。

该段记录的是主路径原型阶段状态；后续clean原生工件已经关闭单卡BF16 MLT、跨服务SSD复用、定点corruption、ENOSPC、load cancel和publish-window错误。仍保持OPEN：真实crash/short-write/queue saturation/NVMe长压；TP/PP/多GPU/多group；非Qwen模型；并发shared与APC/recompute信号；SSD在线压缩；正式性能和消融。旧A01-A23的`RESOLVED_LOCAL`只描述legacy实现本身，不自动构成新主路径的性能或平台证据。

### 4.2 2026-07-14策略与故障门禁复核

提交`60426bc`在clean原生Linux完成`auto` MLT strict三级闭环、84请求`multi_round`和三种SSD定点故障。`multi_round`产生2132次物理驱逐、712次Ghost命中和712次FTRL更新；access/reuse/complete/recency/dependency/tier信号均有非零样本，策略fallback为0。shared仍因顺序workload为0，ref=0是驱逐候选约束，APC/recompute明确unavailable。

ENOSPC失败块未计入completed，publish后index前失败由后续重试对账，load commit前取消整批0块完成且后续重试恢复；所有运行最终exact。完整工件、命令和限制见`docs/analysis/2026-07-14-native-policy-and-fault-gates.md`。

## 5. 详细问题清单

### A01：movement queue 拒绝后 catalog 留在迁移中

- 严重度：P0
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/runtime/runtime.py::enqueue_transition`

现象：代码先调用 `catalog.begin_transition()`，再调用 `movement.submit()`。当 queue 达到 `max_pending` 时，`submit()` 返回 `None`，但 catalog 不回滚。

影响：对象可能永久停留在 `DEMOTING_TO_SSD`、`STAGING_TO_CPU` 等状态，既无法作为 ready payload 命中，也可能无法重新提交同方向迁移。

可能原因：catalog generation 与 movement queue 被分成两个独立操作，没有定义提交失败事务。

计划方案：

1. 在提交前保存原 tier/state，或为 catalog 增加“撤销当前 generation”的原子 API。
2. queue 拒绝时恢复原 ready state 并记录明确错误。
3. 对 `expired` job 也执行 transition failure，而不是只从 queue 丢弃。

验收：queue 满、deadline 过期、重复提交、旧 generation 四类测试均不留下不可恢复中间态。

### A02：V2 部分层 payload 可能被计为完整命中

- 严重度：P0
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/connector_v2.py::_load_request_blocks`

现象：CPU 路径使用 `bool(tensors)` 判断 hit；只要返回一个 layer，就记录一个完整 block 的 external hit token。SSD 路径也会接受非空但不完整的 layer dict。

影响：部分 KV layer 被写回 GPU，外部命中和 token 数仍增加，违反“完整 payload 才能返回正命中”的核心不变量，严重时会导致输出错误。

可能原因：scheduler lookup 已做完整性检查，worker 路径错误地假设 payload 在两阶段之间不会变化。

计划方案：worker 再次执行 all-layer 完整性校验；不完整时不得 copy、不得记 hit，并记录 `partial_payload` 错误类型。MLT 和 unpack 路径同样要求完整 block 计数。

验收：V2 CPU/SSD 缺一层、copy 中途失败、越界 block 均记录 miss/error，external hit token 不增加，目标 KV 不发生部分修改。

### A03：load admission 拒绝可能被 fallback 绕过

- 严重度：P0
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/connector.py::update_state_after_alloc`

现象：`runtime.plan_load()` 返回空计划后，代码仍尝试从 stored token IDs 或 block mapping 构造 load keys，并加入 `_pending_loads`。

影响：`apc_already_better`、`load_not_cheaper` 等拒绝决策不能真正阻止外部加载；同时 rejected path 没有 payload pin，可能与 CPU LRU 释放产生竞态。

计划方案：区分“catalog key 生成失败”和“策略明确拒绝”。明确拒绝必须停止 enqueue；仅在 key 映射兼容问题且策略仍允许时使用 alt key fallback。

验收：APC 覆盖、load 成本过高、无 saved token 三种拒绝均不生成 load metadata，也不增加 pin。

### A04：MLT packed save 绕过容量控制和版本失效

- 严重度：P0
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/dataplane/memory_payload_store.py::save_packed_block`

现象：`save_packed_block()` 增加 `_used_bytes` 后直接返回，没有调用 `_evict_to_capacity()` 和 `_bump_version()`。

影响：MLT D2H 路径可以突破 CPU pool 上限；其他 store 实例的 complete cache 可能看不到本次替换；CPU pressure 和 SSD demotion 触发时机失真。

计划方案：与 per-layer/direct-packed 路径统一容量事务；保存后 bump version，再执行受保护 key 的 LRU；若单块大于容量则明确拒绝或采用 oversize 策略，不能静默超限。

验收：packed overwrite、超容量、pinned victim、单块 oversize、drop callback 均有单测，`used_bytes <= capacity` 或返回明确失败。

### A05：实际迁移完成与 catalog generation 结果未绑定

- 严重度：P0
- 证据：E1/E3
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/connector.py::_drain_movement_queue`

现象：物理 layer migration 成功后调用 `complete_transition()`，但忽略返回值。若 generation 已过期，仍可能删除 CPU payload并记录 demote。

影响：物理数据在 SSD、catalog 却处于其他状态，或者 CPU payload 已删除但 catalog transition 未完成。

计划方案：只有 generation commit 成功后才能删除源 payload和记录成功；commit 失败时回滚物理迁移或进入可诊断的 reconciliation 状态。

验收：人为制造 stale generation，验证 catalog、ledger、CPU payload 和 SSD payload 最终一致。

### A06：ghost 和 eviction 在实际逐出前记录

- 严重度：P1
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/engine/eviction.py::select_victims`、`src/saver/engine/coordinator.py::_evict_tier`

现象：victim selection 时立刻写 ghost；coordinator 按 victim 列表记录 eviction 指标，而非按成功迁移/删除结果。被 pin 或迁移失败的 block 也可能留下 ghost。

影响：后续普通访问被误判为 ghost hit，FTRL 学到错误反馈，eviction 指标高于真实逐出量。

计划方案：selection 只返回候选和 blame 信息；由 coordinator 在物理动作成功后提交 ghost/eviction。失败和 pin skip 使用独立计数。

验收：pinned、demote failure、force_evict failure 不生成 ghost，不增加 successful eviction。

### A07：8 维特征大部分没有真实运行时信号

- 严重度：P1
- 证据：E1/E2
- 状态：PARTIAL_LOCAL
- 位置：`src/saver/scoring/features.py`、`src/saver/engine/coordinator.py`

现象：connector 创建的 block metadata 主要只有 token_start、block_id、layer_name；`ref_count`、`access_count`、`last_access_step`、`dependent_count`、finished request 集合没有被持续更新。complete 维度在 eviction 时固定传空集合。

影响：所谓 8 维评分实际主要退化为 token position、默认 recency 和 size；shared、complete、frequency、chain 的解释性和自适应贡献缺乏事实基础。

计划方案：定义统一 `BlockRuntimeStats`，在 lookup、load、request finish、prefix sharing 和 dependency 建立时更新；无法获得的信号从正式声明中移除，不用默认 0 冒充真实特征。

验收：每个维度至少有一个真实生命周期测试和一项消融；运行工件能导出 feature snapshot。

### A08：Admission 当前几乎等价于“全部保存”

- 严重度：P1
- 证据：E1/E2
- 状态：PARTIAL_LOCAL
- 位置：`src/saver/runtime/admission.py::decide_store`

现象：达到一个 block 的 token 数后，只要 CPU pressure 未超过 SSD 阈值就直接 admit CPU；`min_reuse_probability` 和 `cpu_hot_ratio` 没有参与普通 store gate。最近 smoke 为 224 accept / 0 reject。

影响：无法证明准入门控减少一次性噪声，admission ablation 可能没有实际差异。

计划方案：先明确 gate 目标和成本函数，再让 reuse probability、CPU pressure、recompute/load cost 真正决定 CPU admit；冷启动可采用可解释的保守默认。

验收：too-short、low-reuse、CPU-hot、SSD-budget-exhausted、high-value prefix 都产生预期决策及 reason 分布。

### A09：FTRLLearner 名称与算法实现不一致

- 严重度：P1
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/scoring/ftrl_learner.py`

现象：当前 update 是按累计 ghost count 对权重做指数衰减并归一化，没有标准 FTRL 的累计梯度、二阶项和正则化状态；Ghost 集合又是累计而非逐事件梯度。

影响：比赛材料中的“FTRL 在线学习”可能被追问算法依据；重复更新会反复使用旧 ghost 信号，难以解释收益来源。

计划方案有两种：

- 实现真正的 FTRL-Proximal/在线线性模型，并记录每次事件梯度；或
- 诚实更名为 Ghost-guided multiplicative weights，降低算法声明强度。

采用哪条路线应由架构负责人决定；在消融完成前不得宣称优于 LRU。

### A10：V2 只支持单进程，但 connector 本身没有强制保护

- 严重度：P1
- 证据：E1/E3
- 状态：RESOLVED_LOCAL
- 位置：`src/runtime/saver_bench.py::_start_server`、`SharedPayloadManifest`

现象：benchmark 设置单进程环境变量，但用户直接通过 vLLM 加载 connector 时可能仍使用多进程。manifest 的 ready 标记不携带 tensor payload。

影响：scheduler 可看到 ready，worker 却没有进程内 tensor，形成假命中或 load failure。

计划方案：初始化时检测并拒绝不支持的多进程拓扑，或真正接入共享/独立数据后端。决赛前优先实现 fail-fast，并在材料中明确支持边界。

### A11：SSD index/allocator 不能正确重启恢复

- 严重度：P1
- 证据：E1
- 状态：PARTIAL_LOCAL
- 位置：`src/saver/storage/ssd_tier.py`

现象：启动时读取 JSON index，但不恢复 `_allocations`、block ID、allocation counter；新 allocation 可能与旧 alloc ID 冲突。上层 ledger/catalog 也不持久化。

影响：当前 SSD 是同一进程内的临时 segment log，不是可重启恢复的缓存层。

计划方案：若决赛需要持久恢复，则 index 必须包含 block key、alloc ID、offset、logical size、checksum/generation，并能重建 allocator 与 catalog。若不做持久恢复，文档必须明确“进程生命周期内 SSD spill”。

验收：关闭后重建对象能读取旧数据，新 ID 不冲突；损坏 index/data 能安全拒绝而非返回错误 payload。

### A12：SSD free/compact 不回收物理容量

- 严重度：P1
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/storage/ssd_tier.py::free/compact`

现象：free 只删 index；`_current_size` 不减少；compact 只清理 index，不重写 segment 文件。

影响：长压场景即使持续逐出旧块也会永久耗尽 capacity。

计划方案：实现 live-entry compaction + 原子文件替换，或使用可复用 extent/free-list。第一阶段可实现确定性的 rewrite compaction并添加阈值。

验收：多轮 allocate/free/compact 后能重新利用容量，所有存活 payload byte-exact。

### A13：SSD I/O 失败时内存 fallback 会伪装成 SSD 成功

- 严重度：P1
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/storage/ssd_tier.py::allocate/write_data`

现象：OSError 后把数据放入 `_mem_cache`，接口仍返回成功，ledger/catalog 可继续标为 SSD。

影响：demote_count、SSD bytes 和三级链路结论可能实际来自 RAM fallback。

计划方案：区分 `SSD_READY` 与 `DEGRADED_MEMORY`，正式测试默认 fail-closed；只有明确配置时允许内存降级，并单独计数。

### A14：metrics 文件可能读取旧运行或半写 JSON

- 严重度：P1
- 证据：E1/E3
- 状态：RESOLVED_LOCAL
- 位置：`src/saver/telemetry/metrics_collector.py::dump_to_file/load_from_file`

现象：固定使用 `tmp/saver_metrics.json`，写入非原子，run 前未绑定 run ID。读取失败时返回空，读取旧文件时没有 commit/model/port 校验。

影响：矩阵下一行可能读取上一服务的非零指标，或在写入中读到空 JSON。

计划方案：每个 server/run 使用独立 metrics path；临时文件 + `os.replace` 原子写；schema 包含 run ID、PID、commit、port、timestamp；benchmark 校验一致性。

### A15：GPU、CPU peak 和 SSD 开销指标不可信

- 严重度：P0（比赛证据）
- 证据：E1/E2
- 状态：PARTIAL_LOCAL_AUTODL
- 位置：`src/runtime/saver_bench.py::_collect_system_metrics`

现象：GPU memory 使用 benchmark 客户端进程的 PyTorch allocator，不是 vLLM 进程；CPU 只采前后两个瞬时点；SSD read/write 字段没有实际赋值。最近 WSL smoke 在真实占用 GPU 时仍报告 0 MB。

影响：比赛系统开销 20% 维度目前没有可用数据。

计划方案：

- 使用 NVML/nvidia-smi 按 server process group 采 GPU memory。
- benchmark 期间以固定周期采 CPU RSS/CPU%、GPU memory 和 process I/O，记录 peak/mean。
- SSD 结合 SAVER tier bytes、文件 stat 和进程 I/O，区分逻辑迁移字节与设备 I/O。

验收：运行中采样值非零，结束后工件包含采样时间序列、采样失败原因和统计方法。

### A16：completion token 计数使用 SSE chunk 数

- 严重度：P0（比赛证据）
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/runtime/saver_bench.py::_send_request`

现象：代码读取 usage 的 prompt tokens，却用 `len(tokens)` 作为 completion tokens；SSE chunk 与 tokenizer token 没有一一对应保证。

影响：总 token、吞吐率、上下文统计均可能偏差。

计划方案：优先使用 usage `completion_tokens`；缺失时用当前 served tokenizer 对完整输出编码；将 chunk count 仅保留为诊断字段。

### A17：cache hit fallback 是估算值，不是物理命中率

- 严重度：P0（比赛证据）
- 证据：E1/E2
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/metrics.py::compute`

现象：external/cached token 为 0 时，以同长度冷热 TTFT 推算命中率。该模型受排队、kernel、保存开销、CPU 调度和 decode overhead 影响，源码注释却称“exact”。

影响：历史 98%/99% 图不能作为 SAVER 物理命中率证据。

计划方案：正式报告只使用 connector/LMCache 各自可审计的物理 hit tokens；TTFT 推算单独命名为 estimated reuse，不参与正式 hit rate。没有统一物理指标时明确报 N/A。

### A18：上下文扩展倍数定义错误

- 严重度：P0（比赛证据）
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/metrics.py::compute`

现象：当前用整场 workload 的总 prompt+completion tokens 除以估算 GPU capacity。这不是单请求最大可完成上下文，也不是 SAVER/native 最大上下文比。

影响：单行 `context_extension_factor` 没有比赛语义。

计划方案：单配置报告该字段为 N/A；只由 expansion sweep 在相同硬件/模型/正确性门槛下计算 `max_context_saver / max_context_native`。

### A19：未知模型会回退到 0.6B 容量参数

- 严重度：P1（通用性）
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/runtime/saver_bench.py::_model_params`

现象：本地 config 推断失败后使用 Qwen3-0.6B 参数继续运行。

影响：GPU block、filler、OOM skip 和压力等级全部可能错误，却仍生成看似正常结果。

计划方案：正式 matrix 对未知模型 fail-fast；只有显式 `--allow-estimated-model-params` 才能使用带警告的估算，并在 artifact 标记 `capacity_estimated=true`。

### A20：GPU 清理可能杀死同机无关任务

- 严重度：P1（工程安全）
- 证据：E1
- 状态：RESOLVED_LOCAL
- 位置：`src/runtime/saver_bench.py::_cleanup_gpu`

现象：按全局进程名扫描并 SIGKILL 非祖先进程，最后还扫描 `/dev/nvidia*` 所有 PID。

影响：共享 AutoDL/工作站上可能杀死队友或其他实验；也不利于保留故障现场。

计划方案：只清理本次保存的 process group/PID registry；全局清理改为显式 `--force-clean-gpu`，执行前打印目标。

### A21：策略、数据面和插件存在重复路线

- 严重度：P2
- 证据：E1
- 状态：RESOLVED_ARCHITECTURE

现象：主线 V2 connector、`SAVERPolicyEngine`、`SAVEREvictionEngine` 和实验性 `lmcache_plugin` 各自维护部分策略；插件没有主线测试，配置也不被 benchmark 直接消费。

影响：材料容易把“存在代码”误写成“主线已验证能力”，后续 agent 也可能修错路线。

解决：冻结主线为`saver-offload`/`SAVEROffloadingSpec`；V2改为legacy，plugin继续标注experimental。新增数据面功能只进入OffloadingSpec边界，策略通过manager接口选择候选。

### A22：测试数量充足但关键故障路径缺失

- 严重度：P1
- 证据：E2/E3
- 状态：RESOLVED_LOCAL

首版审计时的 141 tests 已覆盖压缩、基础 storage roundtrip、packed/per-layer、GPU MLT roundtrip、catalog generation 和 WSL 外部恢复，但当时以下路径没有系统覆盖：

- queue full/expired 后 catalog 回滚；
- stale generation 与物理 migration 冲突；
- V2 CPU/SSD partial layer；
- MLT `save_packed_block` 容量和 cache version；
- SSD restart、ID collision、index/data corruption、真正 compaction；
- metrics run isolation、completion tokens、GPU/SSD sampling；
- admission reject 真实阻止 metadata；
- pinned/failed eviction 不产生 ghost。

### A23：正式结果与当前代码版本脱节

- 严重度：P0（交付）
- 证据：E2
- 状态：OPEN_AUTODL

现象：README 保留历史 AutoDL 表格和图片，同时声明该轮 external load 为 0、4-bit 修复发生在之后。

影响：评委可能直接引用表格中的 14.6%、7.2%、98% 等数字，而这些数据不能证明当前 SAVER 数据路径收益。

计划方案：在新原生 Linux 矩阵完成前，将旧结果统一标为历史配置观测，不作为最终摘要；最终材料只引用带 commit、run ID、原始工件和指标定义的新结果。

### A24：第三方与 AI 披露仍需决赛级收口

- 严重度：P2
- 证据：E2
- 状态：PARTIAL_LOCAL_TEAM

问题：LMCache-derived 源码有头部说明，但 `third_party/` 没有对应 Apache-2.0 LICENSE/NOTICE 副本和逐文件来源映射；AI 文档为汇总叙述，仍需与最终设计/PPT/提交记录一致。

计划方案：增加第三方清单（项目、commit、许可证、文件、用途、本队改动）；保存代表性 AI 交互摘要，不包含凭据；在设计文档、PPT 和最终 README 使用同一口径。

### A25：全局 last-token fallback 可加载其他请求的 KV

- 严重度：P0
- 证据：E1/E3
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/connector.py::_alt_block_keys_from_stored`

现象：首次整改后的 WSL smoke 出现 `18/18` 请求成功但 `exact_match=false`。当当前请求的块已被驱逐时，兼容路径使用最近一次保存的其他请求 token IDs 构造 load keys，7 个完整但不相关的 KV block 被写回当前请求。

解决：备用 token 序列必须与当前请求完整一致；同时统一 scheduler/worker 的规范 key，显式 BlockKey 优先，其次使用 token 内容哈希，只有没有 token 时才使用 vLLM raw hash。跨请求全局 last-token 不再产生正命中。

验收：新增“其他请求 token 不得兼容命中”和“双输入角色 key 一致”测试；最终 WSL smoke `exact_match=true` 且物理 external hit 为 112 tokens。

### A26：物理 block ID 被误当作逻辑 token 位置

- 严重度：P1
- 证据：E1/E3
- 状态：RESOLVED_LOCAL
- 位置：`src/integration/vllm/block_planner.py`、`src/integration/vllm/connector.py::save_kv_layer`

现象：store plan 只携带 vLLM 物理 block ID，admission、catalog 和分级保护使用 `block_id * block_size` 作为 token offset。物理槽位与请求中的逻辑位置无关，导致 prefix/body/decode 特征和保护窗口失真。

解决：`StorePlanEntry` 增加 `block_index`；metadata 和本地 planner 两条保存路径都把逻辑 index 传入 token_start，物理 block ID 只用于 GPU KV 槽位访问。

验收：planner 单测验证物理 ID `[10, 11, 12]` 对应逻辑 index `[0, 1, 2]`；最终 WSL smoke 保持真实回填和 exact match。

## 5.1 第二版整改复核

| 范围 | 已完成 | 尚未关闭 |
|---|---|---|
| 状态机与完整性 | queue reject/expiry 回滚；stale generation 物理回滚；V2 all-layer 二次校验；明确 load reject 不走 fallback；packed capacity/version 事务 | GPU copy adapter 在底层不可恢复硬件错误下仍只能 fail-closed 计 miss，原生 CUDA 故障注入留 AutoDL |
| 淘汰与在线学习 | 候选选择不再写 Ghost；只在真实 demote/evict 后提交；访问/复用/recency/dependency/finished信号接入；原生multi_round产生712次Ghost/FTRL更新 | 并发shared、APC/recompute成本、策略收益和消融尚未完成 |
| SSD | index v3保存complete/checksum；跨服务复用/corruption；原子index；live compaction；demote-before-drop；原生ENOSPC/publish-window/cancel定点工件 | 真实crash/short-write/queue saturation和NVMe长压尚未完成 |
| Metrics | run ID/独立路径/原子文件；usage completion tokens；取消 TTFT 假命中；单配 context extension 为 N/A；进程树周期采样；逻辑 SSD 字节 | WSL 的 NVIDIA 进程级显存记账不可用，正式 GPU peak、设备 I/O 和时间序列工件留 AutoDL |
| 工程安全与合规 | connector 多进程 fail-fast；manifest 不冒充 payload；unknown model fail-fast；GPU cleanup 只处理登记进程组；第三方清单与 Apache-2.0 副本 | PPT/视频/最终设计的 AI 与第三方口径需团队最终复核 |
| 测试 | 全量单测232项；WSL三级压力；clean原生MLT strict、策略闭环、持久化/corruption和定点故障工件 | 多模型/拓扑、真实NVMe长压和正式矩阵未执行 |

## 6. 整改路线与依赖

### R0：冻结证据口径

本地可完成：

- 停止把 TTFT 推算值称为物理 cache hit。
- 停止把单行 total-token 比值称为上下文扩展倍数。
- 明确 V2 单进程边界、plugin 实验性边界和历史结果边界。

### R1：修复正确性和事务边界

本地可完成：A01-A06，包括 queue rollback、partial load、admission reject、packed capacity、stale generation 和实际 eviction 后提交 ghost。

注意：每项先写失败测试，再修改实现；避免一次大改同时改变策略和数据面。

### R2：修复 SSD 与 metrics 基础设施

本地可完成：

- metrics 原子隔离、completion token、上下文指标、GPU process sampling 基础实现；
- SSD allocation ID 恢复、原子 index、compaction、degraded 状态区分和故障测试。

AutoDL 依赖：真实 NVMe I/O、长压吞吐、SSD 延迟和 GPU/CPU peak 的正式采样。

### R3：收敛策略闭环

本地可完成：

- 已接入逻辑 token position、access/frequency 信号；finished/share/dependency 继续列为留项；
- 已修复 load reject 和 CPU-hot/low-reuse store gate；
- 已把实现和文档统一为负熵正则 FTRL 的乘法权重闭式形式，并改为新增事件、分位置组消费；
- 已把 Ghost/eviction 提交统一到真实物理动作成功之后。

AutoDL 依赖：LRU、Ghost-only、learner-off、admission-off、full policy 的公平消融和统计显著性。

### R4：本地验证

- 完整 `tests/test_saver`。
- WSL `SAVER_LOAD_VERIFY=1` 功能 smoke。
- WSL `mlt_mode=auto`按能力门禁选择`wsl-safe-copy`：实际Qwen3-1.7B三级压力40/40、exact match、128 external hit tokens并有双向SSD I/O。
- 本地 SSD 小容量压力、故障注入和 restart 测试。

WSL 结果只证明功能和回归，不进入最终性能表。

### R5：AutoDL 正式验证

1. 当前 commit 的单元测试和环境 capture。
2. SAVER-first 功能矩阵：确认 external load、CPU/SSD、MLT、exact match。
3. APC-first 正常性能矩阵：SAVER、LMCache-cpu、native，至少三次重复。
4. 上下文 expansion sweep：以 exact match 和请求成功作为门槛。
5. 策略/压缩/MLT 消融。
6. 系统开销：CPU peak、GPU peak、SSD bytes/latency、startup。

### R6：材料收口

- README、design、reproduction、最终分析、PPT、视频采用同一份 run manifest。
- 每个正式数字可追溯到 commit、环境、命令、JSON/CSV 和图表脚本。
- 完成 AI、LMCache-derived、论文和许可证披露。

## 7. 验收矩阵

| 能力 | 本地验收 | WSL 验收 | AutoDL 验收 |
|---|---|---|---|
| Catalog/movement | 故障与 generation 单测 | smoke 不出现中间态 | 长压状态一致 |
| CPU payload | 容量/partial/pin 单测 | external recovery exact | 正常与高压恢复 |
| SSD | restart/compact/corrupt 单测 | 小容量 roundtrip | NVMe 长压与延迟 |
| MLT | CUDA roundtrip | WSL 默认 fallback | native MLT H2D/D2H |
| Admission | 决策和 metadata 单测 | accept/reject 可观察 | 消融有公平对照 |
| Ghost/learner | 成功逐出后反馈单测 | 功能计数 | 多轮收益与方差 |
| Metrics | parser/run isolation 单测 | 非零且有来源 | 五维正式 scorecard |
| Context extension | sweep 逻辑单测 | 仅功能 | SAVER/native 最大上下文比 |

## 8. 实施注意事项

- 不修改 vLLM 源码；所有变化继续留在 connector、adapter 和 benchmark 边界。
- 正命中必须同时满足：scheduler 判断完整、worker 再检查完整、真实 copy 成功、指标在成功后提交。
- catalog state、tier ledger、payload store 和 telemetry 的成功顺序必须统一；任何失败都要回滚或进入可恢复状态。
- 不用吞异常来维持“成功”表象。关键路径至少记录结构化 error reason。
- 不因修复指标定义而追求与历史数字连续；新旧口径必须分开。
- GPU cleanup、SSD compaction、删除 payload 等动作必须限定所有权范围。
- 本地修复完成不等于性能目标完成；所有 AutoDL 留项保持 OPEN。

## 9. 工作分配建议

适合 Codex/高可信审查：A01-A10、A14-A18 的架构和指标定义、真实 FTRL/更名决策、最终结论审核。

适合 DeepSeek/Claude 在明确验收条件后完成：失败测试、metrics schema 字段、采样脚本、SSD compaction 测试、配置矩阵、结果整理和文档同步。

团队成员负责：正式环境授权与执行、结果筛选、比赛口径、PPT/视频、第三方和 AI 最终披露。

## 10. 第二版结论

当前最可靠的项目陈述是：DDL-SAVER通过vLLM公开OffloadingSpec实现完整CPU KV block保存、SSD降级和外部恢复；clean原生单卡Qwen3-4B/BF16已完成双向MLT strict三级闭环、跨服务复用/corruption、策略Ghost/FTRL反馈和三种SSD定点故障。多模型/多拓扑、真实crash/short-write/长压、并发shared与成本信号、策略/MLT/压缩收益和五维正式性能数据仍未完成。

在 AutoDL R5 完成以前，仍不应宣称“生产级三级存储完成”“FTRL 已证明优于 LRU”“外部命中率 98%”或“上下文扩展倍数已提升”。历史 TTFT 推算图只能标为历史 estimated reuse，不是物理 cache hit。
