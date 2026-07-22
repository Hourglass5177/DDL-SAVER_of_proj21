# DDL-SAVER 决赛阶段高级审计与开发计划

> 审计日期：2026-07-13
>
> 审计基线：`gzy` 分支，commit `911e146`
>
> 审计方式：源代码静态审计、历史工件交叉检查、WSL 单元与聚焦诊断；随后按本计划实施首轮数据链路整改
>
> 适用阶段：2026 年 7 月中旬至 8 月中旬决赛
>
> 维护责任：架构、验收口径或优先级变化时更新本文件；临时执行记录写入 `handoff/gzy/`

> 2026-07-13 优先级更正：AutoDL SAVER-first 已实际触发外部恢复但输出错误，且当时真实 SSD 闭环未出现。数据正确性和三级链路因此先于策略、压缩、性能与消融。
>
> 2026-07-14 实施状态：原生OffloadingSpec原型通过go/no-go并成为主路径。干净提交`a6ed2eb`的实际Qwen3-1.7B WSL三级压力为40/40、exact match，出现429个demote、8个promote、128个physical external-hit tokens和双向SSD I/O。原生Linux MLT、正式NVMe性能/长压、多模型、策略和压缩仍未验收。
>
> 2026-07-14 复核更正：旧AutoDL单服务原生三级闭环有效，但其跨重启SSD复用和corruption结论无效；canonical `torch.int8`也被误判为FP8。提交`0abac5b`已修复稳定hash身份、canonical MLT adapter、SSD完成量/失败遥测和三运行持久化门禁，本地201项单测通过；提交前同内容的dirty WSL工作树完成40/40 exact三级回归，只作开发证据。原生Linux MLT、跨重启复用和定点corruption必须在clean提交上重新验收，验收前继续暂缓策略/压缩/性能消融。

> 2026-07-14 clean原生复验更新：单卡BF16的`mlt-mode=on`通过CUDA guard、双向MLT事件和exact external recovery；旧`auto`只有MLT D2H而没有H2D完成事件，已按失败更正。三运行持久化/corruption门禁已通过；run2总复用112个run1 key，其中94个在本轮首次新物理store前完成。commit `c4316ec`新增物理硬门禁后重新确认`auto`双向MLT、128 external tokens和exact recovery；仍不进入策略、压缩或正式性能消融。

> 2026-07-14 策略合同更新：提交`60426bc`已把PolicyCoordinator接入primary/SSD/MLT生命周期，并在clean原生Linux完成`auto` strict三级闭环、84请求`multi_round`、712次Ghost/FTRL更新及ENOSPC/publish-window/cancel三种故障工件。数据合同已开放给ljx进行策略实现；shared并发工件、APC/recompute成本、多模型/拓扑、压缩和正式收益矩阵仍未完成。完整证据见`docs/analysis/2026-07-14-native-policy-and-fault-gates.md`。

> 2026-07-16 SSD热路径复验：实现已区分run-scoped快速冷层与restart严格持久化，加入批量索引事务、访问时间缓冲、读写独立回压、待写字节上限和metrics v3阶段耗时；正式四指标编排器默认run模式，持久化/corruption门禁继续使用restart。两种模式均在clean原生Linux通过exact三级/MLT门禁，本地与云端为285项单测。修正工作集reference后，SAVER在12717 tokens定点上8/8 exact且物理覆盖率不低于0.9892，但该点是右删失下界。统一2 RPS诊断中SAVER仅1.391 RPS，LMCache-cpu为1.946 RPS，当前P0.5转为减少全量SSD backing、checksum/编码和队列长尾；详细证据见`docs/analysis/2026-07-16-ssd-hotpath-and-goodput.md`。

> 2026-07-16 数据路径性能整改：提交`b9d0d2b`至`5dc417e`修复promotion组装引用、run-scoped校验成本、恢复竞争放大、point级SSD归属和shared mmap泄漏；最终树本地与原生Linux均为302项单测。相同2048 context、2 RPS诊断点上，SAVER由1.055提升至1.864 RPS，较最近LMCache-cpu的1.942 RPS低约4.0%，但goodput仍低约22%、SLO通过率仅81.25%。这只表示单点吞吐短板大幅收敛，不是正式性能胜出；下一步优先校准重算成本、设计prefix容量预留和有界多owner，完整矩阵继续暂缓。详见`docs/analysis/2026-07-16-data-path-performance-remediation.md`。

> 2026-07-17 MLT主机页快路径：提交`87f7a07`和`81726c7`加入独立C++ pack/unpack、构建缓存、Python fallback、有界页锁定staging池和分阶段遥测。原生Linux微基准在1/8/32 blocks上分别获得pack 4.32/4.69/2.69倍、unpack 4.97/5.75/3.35倍；严格`mlt-mode=on`三级门禁18/18 exact且13项物理谓词全部通过。2048/2 RPS单点相对`c14f4f1`的吞吐提升约4.4%、goodput提升约12.4%，但SLO率仍仅87.5%；4096/2 RPS点因单owner并发promotion门禁未发生SSD提升，SLO率仅6.25%。因此快路径有效，但prefix容量预留和有界多owner已成为下一数据层P0，不能宣称短中或长上下文性能达标。详见`docs/analysis/2026-07-17-native-cpu-fast-path.md`。

> 2026-07-17 prefix恢复与成本接入：提交`a197db8`把逐块即时promotion改为scheduler step末尾的完整prefix原子预留；多个owner同时受owner数、SSD read队列和联合CPU工作集预算约束。提交`b1eaaa7`改用native/no-APC同context cold prefill生成正式重算画像，拒绝把短`tier_stress` target外推，并消除raw metrics同盘复制放大。本地319项单测通过，原生4096已出现119 blocks SSD promotion，但固定2 RPS仅1.299 RPS吞吐和6.25% SLO率；下一P0是request/prefix级store/backing准入和后台I/O预算，不能宣称性能短板已修复。详见`docs/analysis/2026-07-17-prefix-reservation-and-recompute-cost.md`。

> 2026-07-17 数据生产预算整改：提交`8dee815`至`8ae796e`把CPU store与SSD backing拆成请求/prefix级两级准入，加入canonical内容sticky有界升级、真实store/load/recompute成本比较、前台读优先和后台D2H/SSD write预算。原生严格`all`门禁18/18 exact且MLT双向三级谓词通过；adaptive 4096固定2 RPS诊断相对整改前吞吐提高约30%、goodput约4.2倍、D2H字节减少约94%，但SLO率仍只有约20%，不能宣称4096达标。最终clean commit的2048单点达到1.946 RPS和100% SLO率，因CPU足够而未发生SSD恢复，只能作为CPU外部复用诊断。详见`docs/analysis/2026-07-17-data-production-budget.md`。

> 2026-07-22 当前阶段硬约束：继续以数据层错误修复、热路径提优、资源治理、失败语义和默认配置效率为最高优先级。最终矩阵、正式goodput/容量边界、完整消融和比赛结论测试全部暂缓；当前只运行能够定位根因、验证单项修复或防止回归的最小定点测试。只有已知P0/P1问题闭合、主路径和失败路径稳定、资源开销有界、代表性定点不存在未解释的结构性退化、默认配置不会启用显著慢于fallback的实现、接口与指标合同稳定后，才进入最终系统性测试。

## 1. 执行摘要

DDL-SAVER 当前已经具备以下可信能力：

1. 通过 vLLM V1 KV Connector 在不修改 vLLM 源代码的前提下保存和恢复完整 KV block。
2. WSL 上已有干净提交的Qwen3-1.7B三级压力开发门禁：40/40、输出exact match，429个完整block降级SSD、8个block提升并回填GPU、128个external hit tokens和双向SSD I/O。
3. CPU/SSD 字节迁移、SSD allocator、重启 ledger、compaction 和部分失败回滚具备单元测试覆盖。
4. 具备内容寻址 BlockKey、catalog、movement、admission、Ghost/FTRL、packed payload、GPU copy fallback、压缩和 benchmark 骨架。

但是，当前项目还不能对外宣称已经完成“生产级 GPU-CPU-SSD 三级 KV 存储系统”。最重要的事实边界如下：

- SAVER 当前保存的是 vLLM 已生成 KV 的外部副本，并不拥有活跃 GPU KV block 的分配和逐出。
- CPU→SSD→CPU→GPU 已在WSL干净历史提交和当前整改工作树跑通；旧AutoDL也证明单服务原生闭环，但跨服务持久化证据失效，最终提交上的原生Linux/NVMe复验仍是P0。
- vLLM 启动时要求 GPU KV pool 至少容纳一个 `max_model_len` 请求；Connector 无法在该检查前把活跃 KV 迁移到 CPU/SSD。
- 首轮修复已把 CPU 容量淘汰改为 demote-before-drop；SSD 写入失败时保留旧 CPU payload 并拒绝新 admission。
- 历史AutoDL两次legacy SAVER-first均出现`load_count=7`、`external_hit_tokens=112`且`exact_match=false`；该证据已隔离。新主路径WSL exact恢复通过，但仍须在原生Linux确认问题没有环境相关残留。
- 八维策略只有少数特征接入了真实动态信号；历史结果中的两个 0 是 Ghost 归因计数，不是权重。
- KIVI 压缩配置当前会异常并静默回退为不压缩；MLT packed 与 SSD 镜像也没有形成端到端压缩链。
- 新主路径已移除legacy scheduler monkey patch和tensor payload单例依赖，但高性能MLT、多进程/多GPU、AMD/XPU和多模型通用性仍缺正式证据。

决赛主线应遵循以下优先级：

1. 首先全面修复数据层错误和失败状态，统一数据所有权、完整块、CPU/SSD事务、并发与资源边界，确保真实三级闭环健壮可信。
2. 随后持续优化数据热路径、默认传输引擎、调度/序列化开销、CPU/GPU/SSD并行和资源效率，使代表性诊断不存在未解释的严重短板。
3. 数据层达到开发就绪门槛后，再完善策略、在线压缩、多模型与拓扑适配；策略和压缩不得绕过数据层接口或掩盖基础开销。
4. 全部关键实现稳定后才运行正式benchmark、goodput/容量边界和完整消融，并据此制作README、PPT、视频和最终结论。

## 2. 审计范围和证据等级

### 2.1 审计范围

- 协作和比赛约束：各执行环境本地维护且由Git忽略的`AGENTS.md`、`CLAUDE.md`，以及仓库内`docs/contest/比赛摘要.md`。
- 架构和复现：`README.md`、`docs/design.md`、`docs/reproduction.md`、`docs/repository-layout.md`。
- vLLM 集成：`src/integration/vllm/`。
- SAVER 主线：`src/saver/engine/`、`runtime/`、`storage/`、`dataplane/`、`scoring/`、`compression/`、`telemetry/`。
- 实验：`src/runtime/saver_bench.py`、`saver_pressure_bench.py`、`saver_ssd_gate.py`、`experiments/` 和历史结果。
- 测试：`tests/test_saver/`。
- 本机已安装 vLLM 0.23.0 的 OffloadingConnector、KV offload 和 tiering 扩展接口。

### 2.2 证据等级

| 等级 | 定义 | 本报告使用方式 |
|---|---|---|
| E1 | 当前 commit 上可重复的真实模型端到端证据 | 可支撑受限功能结论 |
| E2 | 当前 commit 上通过的单元/聚焦测试 | 只支撑局部行为，不替代真实 vLLM/NVMe 性能 |
| E3 | 当前代码静态可确定的控制流、数据流或未接线状态 | 可确认缺陷存在，但修复效果需测试 |
| E4 | 历史结果或旧 commit 工件 | 只用于发现问题，不能直接进入最终结论 |
| E5 | 待 AutoDL、其他模型或其他硬件验证 | 明确列为未验证，不写成已完成 |

正式AutoDL环境不固定具体GPU型号，只规定能力下限为RTX4090级别、GPU显存不少于24GiB、系统内存不少于90GiB；实际可能使用5090或其他更高配置。每次正式运行必须实时记录完整硬件和软件环境，并按实际KV容量重新校准矩阵参数。

## 3. 本轮验证记录

### 3.1 完整单元基线

```bash
python -m pytest tests/test_saver -q
```

结果：2026-07-14持久化与canonical MLT整改后为`201 passed`；提交文档前完整复跑耗时12.16s。

解释：现有局部契约无回归，但不能证明真实 SSD 压力能触发、策略特征有效、压缩矩阵可信或性能有收益。

### 3.2 SSD 迁移聚焦测试

```bash
python -m pytest tests/test_saver/test_connector_payload.py \
  -k 'ssd or demot or promot' -vv
```

结果：3 项通过，包括 V2 SSD demote/promote、逻辑 catalog 更新和 stale generation 物理回滚。

结论：迁移函数和局部事务可以工作；这不等于真实容量压力一定会调用这些函数。

### 3.3 八维和低利用率分支诊断

当前 body 组初始权重均非零：

```text
[0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10]
```

在 `finished_ids=set()` 时，`complete` 加权贡献为 0；加入对应 request id 后为 0.45。`gpu_memory_utilization=0.40` 时 `_use_lru_eviction=True`，0.45 时为 False。

历史 `matrix_results.json` 的 Ghost 归因为：

```text
shared=551, complete=0, chain=551, recency=0,
frequency=551, cost=451, phase=534, size=534
```

历史工件没有权重快照。因此“两个权重一直为 0”应修正为：“两个 Ghost 归因计数为 0；其中 complete 是结构性死特征，recency 未进入 top-K 归因；实际在线权重不可观测”。

### 3.4 压缩诊断

- `per_tensor` 8-bit 成功，样例有效压缩比约 `1.999x`。
- `kivi_asymmetric` 抛出 `ValueError: Unknown method: QuantMethod.KIVI_ASYMMETRIC`。
- 上层 `_compress_kv` 捕获异常并回退为原始 payload，因此旧 KIVI/激进压缩结果不能作为压缩收益证据。

### 3.5 CPU 容量和重复存储诊断

用 700 字节容量连续保存三个 256 字节 block：

```text
k0: used=256, ratio=0.366
k1: used=512, ratio=0.731
k2: used=512, ratio=0.731, dropped=[k0]
```

内部 payload store 在达到 85% demote 水位前先删除旧块，使后置压力检查长期看不到高水位。这是三级链路难以触发的确定性原因之一。

`CpuTier.write_data` 同时把相同数据写入 Python `_payloads` 和 ctypes `_buffer`；V2 之外还存在 `CpuTensorPayloadStore` tensor 表示，因此当前 CPU 数据和容量记账不是单一所有者。

另一个策略诊断显示：对 `token_count=16` 的普通 block，当 CPU pressure 从 0.84 上升到 0.85 时，store 决策从接受 CPU 直接变为拒绝，reason 为 `cpu_pressure_no_ssd_budget`。原因是 SSD admission 默认要求 256 saved tokens，而当前决策粒度只有一个 16-token block；`should_demote_to_ssd` 也没有实际调用点。因此 admission 当前不会把普通高压 block 直接送入 SSD。

### 3.6 WSL 文件 I/O 门禁

```bash
python src/runtime/saver_ssd_gate.py \
  --repeat 3 --file-size 33554432 --sequential-size 16777216 \
  --chunk-size 4194304 --block-size 262144
```

观测到 256 KiB 随机读取中位数约 40 微秒、4 MiB chunk 中位数约 1037 微秒、顺序读取约 2.98 GB/s。该数据可能受 WSL 文件系统和页缓存影响，且缺少真实单 token decode 延迟，只能证明门禁脚本可运行，不能代表 AutoDL NVMe 性能。

## 4. 当前架构事实模型

### 4.1 当前路径

```text
vLLM GPU KV block（vLLM拥有）
  │ sealed block save
  ▼
CpuTensorPayloadStore（Tensor/packed，GPU恢复主路径）
  │ 同时镜像序列化字节
  ▼
TieredStorageManager + CpuTier（迁移源）
  │ CPU压力或coordinator逐出
  ▼
SsdTier segment log
  │ 命中后逐层读取/反序列化
  ▼
CPU payload重建 → GPU copy → vLLM KV slot
```

这里存在两个不同概念：

1. 外部 prefix/cache reuse：已完成请求的完整 block 被保存，后续相同内容请求可以恢复。这是当前 Connector 能实现的核心价值。
2. 活跃请求 KV paging：正在生成的请求因 GPU block 不足而把部分活跃 KV 临时换出，继续扩展单请求上下文。当前 SAVER 没有拥有这条生命周期。

决赛材料必须明确区分两者。未经新的架构和证据，不得把外部 prefix cache 写成单请求无限上下文扩展。

### 4.2 vLLM 容量边界

vLLM 0.23 在创建 KV cache 时会先检查可用内存是否足以服务至少一个 `max_model_len` 请求。若不满足，Connector 尚未进入保存或加载阶段，SAVER 无法通过 SSD demotion 挽救启动。

因此三级压力实验应：

- 把 `gpu_memory_utilization` 保持在模型能够可靠启动的范围。
- 使用准确的 `max_model_len`、`max_num_seqs` 和实际 KV bytes/block。
- 通过缩小 SAVER CPU pool、增加唯一完整前缀和控制请求并发制造 SSD 压力。
- 把“跨请求外部缓存容量”和“单活跃请求最大长度”分别报告。

## 5. 八维策略专项审计

### 5.1 各维状态

| 维度 | 当前来源 | 当前有效性 | 主要问题 | 建议 |
|---|---|---|---|---|
| `shared` | `ref_count` | 近似常量 | coordinator 默认写 0，无真实共享引用统计 | 从内容键统计活跃/近期请求 fanout，或删除 |
| `complete` | `request_id in finished_ids` | 恒为 0 | eviction 始终传空集合，metadata 无稳定 request_id | 改为 sealed/active ownership；若完整 block 全部 sealed，则删除 |
| `chain` | `dependent_count` 和 prefix 常量保护 | 基本常量 | dependent_count 未写入，prefix 使用硬编码 3 | 建立内容前缀 DAG，记录真实子孙/fanout |
| `recency` | 两套 step clock | 部分有效 | 历史 top-K 归因为 0；clock 语义和缩放不清晰 | 统一单调 block-access clock，输出分布和排名贡献 |
| `frequency` | `access_count` | 部分有效 | 只有命中/查询链路更新，保存与 APC 行为覆盖不完整 | 定义物理 reuse 事件，按 block 聚合并做时间衰减 |
| `cost` | `token_count` 的固定公式 | 基本常量 | 没有模型、层、tier、codec 和实测延迟 | 使用 EWMA 重算成本、H2D/SSD/解压成本 |
| `phase` | `token_start` | 有位置变化 | prefix 恒 0；位置不完全等价于 prefill/decode 或语义价值 | 明确 prefill/decode/共享 prefix，保留位置作为独立特征 |
| `size` | `token_count/64` | 基本常量 | block_size 固定，未使用压缩后物理字节 | 使用实际 residency bytes 和 codec ratio |

### 5.2 学习闭环问题

1. Ghost top-K 只惩罚原决策贡献最大的维度，没有正奖励或显式机会成本，常量大维度容易长期垄断归因。
2. 当前实现是负熵正则下的 multiplicative update；若继续称为 FTRL，应给出目标函数、梯度、正则项和推导，并与代码一致。
3. `sample_size`、`cold_start_steps` 未参与算法，探索概率是无稳定种子的全局随机。
4. 低 GPU 利用率直接切 LRU，使压力配置和策略选择耦合，无法进行公平消融。
5. runtime 五动作权重与八维 eviction learner 并存，反馈目标和状态没有统一。
6. 强制逐出用于制造 Ghost 信号，会改变正常系统行为并污染性能结论。

### 5.3 推荐策略重构

短期决赛方案：

1. 建立统一 `BlockSignals`，每个字段必须有来源、单位、时间语义和缺失处理。
2. Admission、CPU replacement、SSD demotion 和 load/recompute 共用同一 cost model，但保留不同动作头。
3. 先实现可解释、确定性的 GDSF/LRU/ARC 基线，再启用在线学习。
4. 在线学习使用“是否在时间窗内复用”和“避免的重算成本减去传输/存储成本”作为反馈，而不是只看 Ghost 计数。
5. 如果无法在决赛前完成真正的 FTRL-Proximal，则诚实命名为 Ghost-guided multiplicative weights。
6. 生产默认关闭周期性强制逐出；仅在策略训练/消融配置中显式打开。

验收门槛：

- 每个活跃特征在正式 workload 中非零率和方差均可解释。
- 输出每组权重快照、原始/归一化特征分位数、决策原因和实际结果。
- 固定随机种子下 full policy 相对 LRU/ARC 至少在一个目标 workload 有重复可见收益，且绝对 TTFT/吞吐不恶化到不可接受。
- 删除或替换长期零值/常量维度，不以维度数量作为创新结论。

## 6. GPU-CPU-SSD 全链路专项审计

### 6.1 已完成和未完成

| 链路 | 代码状态 | 当前证据 | 结论 |
|---|---|---|---|
| GPU→CPU | Connector 保存完整 sealed block | WSL 真实恢复 E1 | 已打通外部副本保存，不等于 vLLM 活跃逐出 |
| CPU payload→SSD | vLLM完整CPU row→原子SSD block | 干净提交WSL E1 + 单元 E2 | 429个block成功；留原生Linux复验 |
| SSD→CPU | checksum校验、全job staging、再写CPU | 干净提交WSL E1 + 单元 E2 | 8个block成功；留原生NVMe复验 |
| CPU→GPU | batched copy/packed/MLT fallback | WSL no-MLT E1 | fallback 已证实；原生 MLT 留 AutoDL |
| SSD→CPU→GPU | tier promotion后canonical handler回填 | 干净提交WSL E1 | 128 tokens且exact；仍是正式环境P0门禁 |
| 活跃 KV preemption/offload | 当前 Connector 不拥有 | 静态 E3 | 未打通 |
| 单请求超 GPU KV 容量 | vLLM 启动/调度约束 | 静态 E3 | 当前架构不支持 |

### 6.2 主要根因

1. 数据所有权分裂：tensor payload、serialized CPU tier、ctypes buffer、Python bytes 和 catalog/ledger 分别维护状态。
2. 内部容量淘汰先发生：`CpuTensorPayloadStore` 先 drop，后置 demote 看不到压力。
3. Admission 粒度错误：每一层重复决策，可能形成不完整 block；计数也按 layer 放大。
4. `target_tier` 没有贯穿实际保存路径；`should_demote_to_ssd` 当前没有调用点。
5. 单 block 只有 16 tokens，而 SSD admission 默认要求 256 saved tokens，高水位时普通 store 直接拒绝，不能直接落 SSD。
6. coordinator 使用 catalog block 数而非真实物理字节判断压力，和压缩/模型大小不一致。
7. `cpu_pressure_blocks_auto` 依据模型权重大小缩放，而不是依据 KV bytes/block 和 CPU budget。
8. SSD complete 检查会读取完整 payload，正式 load 再次读取，查询成本与命中成本重复。
9. movement queue 在请求完成线程同步执行，I/O 长尾可能直接影响服务延迟。
10. SSD segment allocate 零填充、真实覆盖和多次 fsync 造成写放大；索引全量 JSON 重写不适合高频 block。
11. restart 只恢复 SSD ledger，不等于恢复完整 catalog、模型兼容元数据和可发布 manifest。

### 6.3 推荐修复顺序

1. 定义唯一 `BlockRecord`：内容键、模型/layout、完整性、物理表示、tier、bytes、pin/ref、generation、codec 和校验和。
2. Admission 改为 logical block 级 sticky decision，在所有层完成前不重新决策。
3. 让容量管理器在删除前请求 coordinator：优先 demote，demote 成功后再释放 CPU；失败时按明确策略 drop。
4. 统一 byte-based 水位线，设置 high/low watermark 和滞回，避免反复搬运。
5. 分离生产 pressure eviction 和测试 forced eviction。
6. SSD lookup 只查索引/manifest；真正 load 一次读取并验证 checksum。
7. movement 使用有界异步 worker、读优先队列、批处理、超时、取消和 backpressure。
8. 对 partial write、ENOSPC、短读、checksum mismatch、进程崩溃和 compaction 中断全部 fail closed。

## 7. vLLM 原生 Offloading 架构评估

本机 vLLM 0.23.0 已包含：

- `OffloadingConnector` 和 canonical KV cache layout。
- `CPUOffloadingSpec`、CPU shared offload region、GPU↔CPU handlers。
- `TieringOffloadingSpec`、异步 secondary tier manager。
- `fs` 文件系统 secondary tier和 `obj` object-store tier。
- 通过 `spec_module_path` 和 `spec_name` 加载仓库外 OffloadingSpec。
- CUDA-like 和 XPU 平台检查，比当前 CUDA 专用 copy 路线更接近比赛通用性要求。

### 7.1 原型结论（2026-07-14）

已实现out-of-tree `SAVEROffloadingSpec`，复用vLLM数据面和调度生命周期，仅替换策略适配、SSD backend、MLT capability gate和遥测，不修改vLLM源码。WSL小CPU池真实触发CPU→SSD→CPU→GPU并保持exact match，因此原型通过本地go/no-go，`saver-offload`成为新增数据面功能的唯一主路径；旧V2降为legacy，不再并行扩展。

本地已完成：

1. Qwen3-1.7B CPU save/load exact match和physical external tokens。
2. CPU pool很小时真实CPU→SSD→CPU→GPU恢复。
3. canonical共享区由vLLM管理，不依赖legacy tensor payload/catalog单例。
4. SSD完整块原子发布、checksum、restart、corruption和run隔离单测。
5. MLT双向门禁、启动自检、WSL安全fallback和requested/effective telemetry。

仍需原生Linux验证：

- 原生MLT H2D/D2H startup gate、exact recovery和与native handler的绝对性能。
- vLLM常规多进程、TP/PP、多KV group和非标准layout能力矩阵。
- 与vLLM LRU/ARC、LMCache和native的公平对照。
- 跨服务SSD复用、真实NVMe长压、ENOSPC/cancel/crash故障门禁。

### 7.2 不能由原生 offloading 自动解决的问题

- vLLM 启动时至少一个最大长度请求的 GPU KV 容量要求。
- 真正单请求 attention 级分页和超 GPU 活跃上下文。
- SAVER 自有在线策略的有效性和创新证据。
- SSD 压缩质量、成本模型和正式 NVMe 性能。

## 8. 在线压缩计划

### 8.1 当前缺陷

1. `kivi_asymmetric` 枚举未进入量化 axis 分支，配置静默失效。
2. `_compress_kv` 捕获所有异常且没有错误计数，实验可能把未压缩样本标记为压缩。
3. MLT `save_packed_block` 绕过 per-layer 压缩。
4. Tier manager/SSD 镜像保存原始序列化字节，SSD 容量和 I/O 没有获得压缩收益。
5. 压缩在 CPU save 热路径同步执行，缺少队列、预算和负载保护。
6. 压缩质量实验和真实 Connector 恢复路径没有统一工件。

### 8.2 推荐分层方案

决赛优先采用：

- GPU tier：保持原生 dtype。
- CPU hot tier：保持原生 dtype/pinned layout，保证 H2D 延迟。
- SSD cold tier：CPU→SSD 时异步压缩，SSD→CPU 时异步解压并校验。

优点：压缩直接减少 SSD 容量和 I/O，不在每次 CPU hit 上增加解压成本，也更容易与 vLLM 原生 shared CPU region 集成。

实施顺序：

1. 修复并严格验证 per-tensor INT8；异常时 fail closed 或显式标记 fallback。
2. 定义带版本、dtype、shape、codec、scale、checksum 的二进制 header。
3. 增加压缩/解压 bytes、耗时、队列等待、fallback reason 和质量指标。
4. 再实现并验证 KIVI 风格 K/V 差异化量化。
5. INT4/残差只作为高压档，不默认启用。
6. 基于热度、SSD压力、复用概率和实测编解码成本选择 codec，而不是静态全局开关。

验收：

- 实际 SSD 文件和 `ssd_usage_bytes` 与 codec ratio 一致。
- 每次压缩工件记录 requested codec 和 effective codec，禁止静默 no-op。
- INT8 在目标模型/任务上通过质量门禁；lossy 模式不要求逐 token exact match，但必须报告输出一致率、logit/KV cosine、困惑度或任务质量。
- 压缩后的端到端 TTFT、吞吐和 SSD I/O 有绝对值对照，不能只报告压缩比。

## 9. 多模型适配计划

### 9.1 当前风险

- benchmark 容量表和 GPU tier 估算以 Qwen 为主，存在 Qwen3-1.7B 硬编码。
- `tokenizer_hash`、`dtype` 常为 `unknown`，缺少 model revision、rope/scaling、KV layout 和并行拓扑。
- 默认假设标准 `[blocks, 2, block_size, num_heads, head_dim]`；MLA、hybrid、sliding window、FP8 KV 和非均匀 group 可能不兼容。
- layer name 排序和 packed layout 曾导致真实错层，说明模型 layout 不能靠字符串约定。
- 多模型服务共享进程时，class-level payload/catalog 状态存在污染风险。

### 9.2 能力探测代替模型白名单

从 vLLM `KVCacheConfig`、已注册 tensor 和模型 config 自动获得：

- KV cache groups、layer references、实际 block size 和 page size。
- dtype、shape、num layers、KV heads/head dim 或 canonical layout。
- TP/PP rank、world size、model/tokenizer revision、rope/sliding-window 配置。
- MHA/GQA/MLA/hybrid 类型和支持能力。

BlockKey 至少包含：模型内容身份、tokenizer 身份、KV group/layout version、dtype、block size、内容 hash 和必要的并行 rank 语义。

建议矩阵：

1. Qwen3-1.7B：WSL 快速门禁。
2. Qwen3-4B：AutoDL 正式主模型。
3. 一种不同系列 GQA 模型：证明不是 Qwen 专用。
4. sliding-window 或 hybrid 模型：只做能力探测和 fail-fast 也可。
5. DeepSeek/MLA：高风险探索项；不在没有 canonical layout 支持时承诺。

验收：未知 layout 必须明确拒绝并说明原因，不能套用 Qwen 参数生成看似成功的错误结果。

## 10. 可移植性和部署

### 10.1 当前限制

- 正式功能证据集中在 NVIDIA CUDA。
- MLT 和 C++ batch copy 依赖 CUDA/LMCache；WSL 已需要特殊禁用路径。
- legacy V2受单进程限制；新主路径使用vLLM shared region，但常规多进程和多GPU拓扑尚未验收。
- `CpuTier` 注释称 pinned，但 ctypes 分配并非 CUDA pinned memory。
- 本地路径、SSD 文件系统、模型下载和环境变量仍有平台差异。

### 10.2 分层能力矩阵

| 平台 | 最低正确路径 | 优化路径 | 决赛目标 |
|---|---|---|---|
| NVIDIA Linux | torch copy + CPU/SSD | pinned、batch copy、MLT | 正式性能权威 |
| WSL2 NVIDIA | torch/batch fallback | 默认禁用高风险 MLT | 回归和功能门禁 |
| AMD ROCm | torch/device-agnostic fallback | ROCm-aware copy 待验证 | 至少能力探测和不误启 CUDA |
| Intel XPU | vLLM native offloading 候选 | XPU handler | 原型/文档范围 |
| CPU-only | 存储、策略、SSD 单元 | 无 GPU 恢复结论 | 开发和故障测试 |

要求所有优化通过 capability detection 选择，并始终保留经过测试的正确 fallback。不得通过捕获所有异常后静默声称启用了优化。

## 11. 性能和工程效率

### 11.1 热路径问题

- legacy save 每层执行 `.cpu().contiguous()`，产生同步和大量小任务。
- admission、save metrics 和部分状态更新按 layer 重复。
- MLT save 失败 fallback 可能等待下一 forward，存在数据丢失窗口。
- SSD complete 查询读取真实数据；metrics dump 和 fsync 频率偏高。
- CPU/SSD 数据重复表示增加 RSS 和内存带宽。
- 强制逐出每隔少量 step 运行，会制造额外 I/O 和抖动。
- `connector.py`、`saver_bench.py` 职责过多，难以隔离性能和正确性问题。

### 11.2 优化顺序

1. 消除重复表示和重复序列化，比增加更多 CUDA kernel 优先。
2. block-major admission 和批量 save/load。
3. 有界 pinned pool、批量 H2D/D2H 和显式 stream 事件。
4. SSD 顺序批写、批读、read-priority、预取和请求级取消。
5. metrics 异步聚合、按 run 原子发布，避免每次 load fsync。
6. 根据观测证明瓶颈后再考虑 io_uring/direct I/O/GDS 等高复杂度路径。

## 12. 健壮性和数据完整性

必须覆盖以下状态：

- restart：catalog/manifest/ledger/SSD index 如何重建，旧模型数据如何隔离。
- duplicate call：同一 store/load/demote 重复调用是否幂等。
- partial write：缺层、短写、写成功但 index 发布失败。
- concurrent access：load 与 demote、compaction、drop 同时发生。
- disk full：ENOSPC、quota、只读文件系统和临时不可用。
- corruption：header、shape、dtype、checksum 或 generation 不匹配。
- cancellation：请求取消时 pin/ref、异步 job 和目标 slot 如何清理。
- GPU copy failure：部分 layer copy 后不得记录正命中；必要时阻止使用目标 blocks。
- compaction crash：data/index 发布顺序必须能恢复到旧版本或新版本之一。
- stale metrics：run ID、PID、创建时间和原子文件避免跨运行污染。

SSD payload 应增加 checksum 和 schema version；命中查询只使用可信索引，实际读取后再次验证。无法验证的 payload 必须计 corruption/miss 并删除或隔离，不能继续返回正命中。

## 13. Benchmark 和比赛证据计划

### 13.1 必须比较的基线

- native vLLM APC。
- vLLM 0.23 原生 CPU offloading/tiering 的 LRU 和 ARC。
- LMCache CPU。
- 当前 SAVER V2。
- 新 SAVER OffloadingSpec（若原型通过）。
- 策略消融：admission off、Ghost/learner off、force eviction off、compression off、MLT off。

### 13.2 Workload

| 类别 | 场景 | 目的 |
|---|---|---|
| 功能 | exact repeated prefix | 最小 CPU/SSD 恢复正确性 |
| 三级压力 | 小 CPU pool + unique fillers + recovery | 强制 CPU→SSD→CPU→GPU |
| 多轮 | shared prefix + conversation growth | reuse 与在线反馈 |
| RAG | 热文档、长尾文档、噪声查询 | 应用价值和共享程度 |
| 多租户 | 多组 prefix 和配额竞争 | 公平性、污染和 admission |
| 有效上下文 | 固定请求长度的可复用工作集边界 | APC GPU-only与三级缓存可保留KV容量 |
| 策略陷阱 | recency trap / hot-prefix-noise | LRU/ARC/SAVER 差异 |
| 故障 | ENOSPC、corruption、cancel、restart | 健壮性和 fail closed |

### 13.3 指标

绝对指标优先：

- cold/warm TTFT：p50/p95/p99。
- request latency、吞吐和并发。
- exact match 或 lossy quality 指标。
- SAVER external lookup/hit blocks/tokens，按 CPU/SSD 来源拆分。
- save/load/demote/promote bytes、次数、失败和延迟分布。
- GPU peak、CPU RSS/pinned bytes、SSD logical/physical bytes 和设备 I/O。
- compression requested/effective codec、ratio、encode/decode latency。
- policy feature/weight、decision reason、ghost/reuse 和实际 regret/cost。
- server startup、后台线程、队列深度和 compaction 开销。

四项赛题核心指标采用固定合同：物理token命中率；请求TTFT/E2E和四段tier latency；
固定单请求长度下的最大物理可复用工作集/APC基线；Poisson到达、显式SLO下的最大
可持续goodput及其配对增幅。工作集和RPS都使用指数建区间、二分定位，只在边界重复，
不再线性扫描单请求长度直到OOM。

每个正式结论必须记录 commit、环境、模型和 revision、命令、flags、重复次数、输出目录和限制。每个配置至少重复 3 次；按上下文和压力分层，不只报聚合均值。

### 13.4 两类正式矩阵

1. 功能证据矩阵：`SAVER_LOAD_VERIFY=1`，确保外部 CPU/SSD 路径实际执行；不得作为正常性能配置。
2. 正常性能矩阵：APC-first/正常调度，比较真实服务收益和额外开销。

两者不得混合。APC-first 中 external load 为 0 时，只能说明端到端观察，不能证明 SAVER 数据面收益。

## 14. 仓库和文档整理建议

本阶段只做必要整理，不进行大规模目录迁移：

1. 架构决策后拆分 `connector.py`：scheduler contract、worker save/load、tier movement、configuration 和 compatibility。
2. 拆分 `saver_bench.py`：server lifecycle、workload、runner、sampler 和 report schema。
3. 引入 typed config/schema，未知参数或无效组合明确失败。
4. 历史 `experiments/final_result/` 增加 evidence status，失效 KIVI/APC-first 工件移入历史区或显著标注，不再称 final。
5. 去除重复结果副本，原始大日志使用外部 artifact 路径和 manifest，不在 Git 中反复复制。
6. README 只保留当前可信结论和复现入口；详细审计和计划链接本文件。
7. 每阶段稳定成果压缩到 `docs/progress/`，执行细节写入 `handoff/gzy/`。
8. `AGENTS.md`和`CLAUDE.md`只在各执行环境本地维护长期原则，由Git忽略且不得上传；云端版本通过SSH直接维护。不要写具体当前通过数量或短期命令结果。

## 15. 分阶段实施计划

### 15.0 当前实施状态（2026-07-16）

| 阶段 | 状态 | 已完成 | 仍需完成 |
|---|---|---|---|
| A 数据正确性 | 单卡主路径完成，扩展矩阵待验 | OffloadingSpec go、canonical CPU owner、stable hash identity、MLT canonical ABI、clean原生单卡BF16 auto/on MLT、copy fail-closed、checksum | 多拓扑/模型复验 |
| B 三级闭环 | clean单卡原生与WSL通过 | 原子完整块SSD、三运行跨服务复用/定点corruption、自愈对账、40/40 exact recovery、原生ENOSPC/publish-window/cancel定点故障工件 | 真实short-write/crash/queue saturation和长压 |
| C 基线与证据 | 指标合同完成，性能仍未达标 | native/APC分离、动态压力、run-scoped JSONL、metrics schema 3阶段耗时、四项指标编排器、工作集reference边界修正、根manifest、C++主机页快路径与staging池 | prefix容量预留和有界多owner；短中上下文goodput/尾延迟门槛；随后正式RPS/容量边界 |
| D 策略/压缩/多模型 | 策略接口与原生反馈闭环完成，收益工作未开始 | 统一PolicyCoordinator、真实position/access/dependency/complete/ref和tier信号、store/load/backing真实动作；原生multi_round完成712次Ghost/FTRL更新 | 并发shared工件、APC/recompute成本、ljx策略优化、sql压缩、多模型和MLT能力矩阵 |
| E 正式实验 | 暂缓 | 单次固定2 RPS诊断已定位全量SSD预写与校验/队列长尾 | 性能门槛通过后再做重复矩阵和消融 |
| F 交付 | 未开始冻结 | 文档证据边界已更新 | 三人共同复核最终材料 |

### 阶段 A：数据正确性和实现路径收敛（立即执行）

交付：

- MLT/fallback 正确性二分和错误正命中根因记录。
- 唯一 CPU payload owner、logical `BlockRecord` 和状态转换设计。
- block 级 sticky admission、demote-before-drop 和 fail-closed load。
- SSD checksum、generation、partial-write/restart/corruption 门禁。
- 已完成vLLM native OffloadingSpec go/no-go；后续数据面只扩展`saver-offload`，legacy V2只修正确性回归。

退出标准：CPU 外部恢复在默认和安全 fallback 下均无错误正命中；团队明确只维护一条决赛主实现路径。

### 阶段 B：三级闭环和故障门禁

交付：

- logical block 级 sticky admission。
- 单一 CPU 容量所有者和 byte watermarks。
- demote-before-drop、SSD index-only lookup、单次读取和 checksum。
- 先完成同步迁移事务，再实现有界异步 movement、读优先和 backpressure。
- WSL/AutoDL CPU→SSD→CPU→GPU exact recovery。
- restart、ENOSPC、partial write、corruption、cancel 故障门禁。

退出标准：真实模型恢复发生 `demote_count>0`、`promote_count>0`、SSD physical bytes>0、external SSD hit tokens>0、输出正确，且 catalog/payload/ledger 一致。

### 阶段 C：基线语义和可观测性

交付：

- 独立的 native-no-cache、APC、LMCache 和 SAVER 模式。
- 实际 `num_gpu_blocks`、maximum concurrency、KV geometry 和动态 filler 计算。
- cgroup 有效资源、server log、run-scoped metrics、GPU/SSD 物理采样和 SHA256 manifest。
- 历史结果 evidence status 和不可信性能结论隔离。

退出标准：每次运行可追溯到 commit、环境、命令、完整日志和原始工件，且四种模式语义不重叠。

### 阶段 D：策略、压缩与多模型（数据门禁通过后）

交付：

- gzy已完成首版稳定`PolicySignals`/`SAVERDecision`数据合同和真实动作接线；后续合同以`docs/policy-contract.md`为准。
- 由 ljx 在该合同上完成LRU/ARC/GDSF和在线策略，补APC/recompute成本并校准特征，不直接修改数据生命周期。
- 由 sql 完成 SSD cold-tier INT8/KIVI、effective codec 和物理压缩比门禁。
- Qwen3-1.7B、Qwen3-4B 和另一 GQA 模型能力矩阵。
- 非标准 layout capability detection/fail-fast。
- NVIDIA native MLT 与 fallback 正确性和性能对照。
- AMD/XPU 能力矩阵和可运行条件说明。
- CPU RSS、GPU peak、SSD I/O 和队列时间序列。

退出标准：不能支持的模型/平台明确拒绝；支持路径不依赖 Qwen 硬编码或 `unknown` compatibility key。

### 阶段 E：正式实验和消融（系统稳定后）

交付：

- 功能矩阵和正常性能矩阵。
- 每配置至少三次重复，按上下文/压力分层。
- baseline、ablation、压缩、有效工作集边界和SLO约束goodput搜索。
- 原始工件 manifest、自动分析和图表。
- 对异常、失败、跳过和不可用指标的完整记录。

退出标准：所有最终图表可以追溯到 commit、命令和原始 JSON；结论没有使用 TTFT 反推命中率。

在阶段 A 至 D 的正确性、三级链路和证据门禁全部通过前，不运行也不解释正式策略、压缩或 MLT 性能消融。

### 阶段 F：提交和答辩（8 月 11 日至决赛）

责任：gzy、ljx、sql 三人共同完成并共同复核，不由任何一人单独承担最终交付。

交付：

- README、design、reproduction、progress、PPT、视频脚本统一。
- AI 使用、第三方派生、许可证和引用完整披露。
- 干净环境完整复现演练。
- 演示失败 fallback、离线材料和答辩问题清单。

退出标准：团队三人共同签字确认支持范围、性能数字、限制和演示流程。

## 16. 三人分工

以下分工基于当前仓库责任边界，可按三人的实际专长微调，但受保护架构边界必须由 gzy/Codex 或有经验成员复核。

### 16.1 gzy：架构和最终技术责任

- vLLM OffloadingSpec go/no-go。
- 主责数据侧：数据所有权、状态机、block contract、CPU/SSD payload、迁移事务、checksum、H2D/D2H、MLT/fallback、多模型布局、跨进程和持久性。
- 审核策略目标函数、统一信号和消融口径，但不承担策略侧日常实现。
- 关键 PR/commit 审核和主分支集成。
- 最终性能结论、限制、设计文档和答辩技术口径。
- 负责阶段 A、阶段 B 的退出门禁。

### 16.2 ljx：驱逐、加载和在线策略

- 驱逐、加载选择、admission、prefetch 和 tier placement 策略。
- Ghost/FTRL 或其替代在线学习算法、真实特征来源、反馈目标和策略遥测。
- LRU、ARC、GDSF 等确定性强基线和固定种子策略回归。
- 策略只能通过 gzy 定义的数据层接口请求 admit/load/demote/drop，不直接修改 payload、ledger 或 catalog 状态。
- 数据门禁通过前只做接口设计和纯策略单元测试，不进行收益消融或更改受保护数据边界。

### 16.3 sql：压缩、实验和指标

- SSD cold-tier 在线压缩的设计与实现，修复 KIVI 静默失效，并完成 INT8/KIVI/INT4 的质量、速度和物理压缩比验证。
- 压缩 requested/effective codec、编解码耗时、fallback reason、SSD bytes 和质量指标的遥测与分析。
- benchmark runner、workload、process sampler、run manifest 和分析脚本。
- native/APC、vLLM offloading、LMCache 和 SAVER 的 runner、环境采集与正式矩阵；LRU/ARC/SAVER 策略实现由 ljx 负责。
- RAG、多轮、多租户、tier stress、有效工作集边界和goodput数据。
- 实验图表、结果表和历史工件 evidence status，为三人共同制作最终材料提供可追溯数据。
- 不独立解释异常性能数字；最终结论由 gzy 对照原始工件复核。

### 16.4 协作节奏

- README、设计、复现、PPT、视频脚本、AI/第三方披露和最终提交由 gzy、ljx、sql 三人共同制作、交叉复核并共同确认，不指定单一负责人包办交付材料。
- 每个任务先写 invariant、输入输出、失败行为和验收命令。
- 每天把短期执行状态写入 `handoff/gzy/`，每个稳定阶段更新 `docs/progress/`。
- 架构/状态/指标变更小提交；代码和对应测试同 commit 或紧邻 commit。
- 每两天集成一次，避免三条长期分叉的大分支。
- sql 先提供可信 runner 和工件门禁；gzy 先稳定数据接口；ljx 在该接口上开发策略。三人都不得在正确性和正式重复实验完成前写收益结论。

## 17. 优先级总表

### P0：决赛必须完成

1. 消除外部恢复错误正命中，任何 copy/layout/generation 失败均 fail closed。
2. block 级 admission、单一容量所有权和 demote-before-drop。
3. 真实 CPU→SSD→CPU→GPU exact recovery 与故障门禁。
4. 已完成native OffloadingSpec主路径go/no-go和首版模型/layout compatibility namespace；继续补多模型门禁。
5. 原生 Linux 正式功能矩阵、可靠物理指标和历史证据隔离。
6. 数据稳定后再完成真实策略信号、KIVI/effective codec 和最终收益验证。

### P1：高价值改进

1. SSD cold-tier 在线 INT8/KIVI 压缩。
2. 异步批量 I/O、预取、读优先和 backpressure。
3. 第二模型系列和标准 GQA 通用性。
4. 多进程或明确的单进程支持边界。
5. restart/corruption/ENOSPC/cancel 长压。
6. vLLM原生 LRU/ARC/GDSF 强基线消融。

### P2：有余力再做

1. 多租户配额、污染控制和公平性。
2. 跨实例共享、对象存储和分布式 prefix cache。
3. 自适应预取和请求到达预测。
4. AMD/XPU 实机优化。
5. MLA/hybrid cache 深度支持。
6. 活跃 KV paging 和真正单请求超显存上下文。
7. io_uring、direct I/O、GDS 或更复杂 SSD engine。

P2 不得挤占 P0 的正确性、证据和交付时间。

## 18. 风险、降级和停止规则

| 风险 | 预警信号 | 降级方案 |
|---|---|---|
| native offloading API 不稳定 | exact mismatch、接口频繁变化 | 固定vLLM 0.23并保留legacy仅作应急正确性回归，不双线扩展 |
| MLT/CUDA hang或ABI误判 | 请求无响应、stream不完成、把canonical int8误写成FP8 | `auto`能力门禁；按AttentionSpec解释byte page；失败记录effective fallback，`on`严格拒绝 |
| SSD 性能不及重算 | load cost高于recompute | SSD只作 backing store，不宣称性能层 |
| lossy压缩影响质量 | 输出/任务质量超过阈值 | 默认原精度或INT8，INT4仅实验 |
| 策略不优于 ARC/LRU | 重复实验无稳定增益 | 使用简单强基线，降低在线学习声明 |
| 多模型时间不足 | layout适配持续失败 | 完成一种第二系列标准GQA，其他fail-fast |
| AutoDL时间不足 | 正式矩阵无法跑完 | 优先P0功能、核心上下文点和3次重复，删减P2 |
| 文档与代码漂移 | 命令/字段/数字不一致 | 最终冻结commit后统一生成材料 |

## 19. 最终完成定义

只有同时满足以下条件，项目才可以在决赛材料中表述为“三级 KV Cache 存储系统已打通”：

1. 指定 commit 和原生 Linux 环境中，真实模型发生 GPU生成→CPU保存→SSD降级→CPU恢复→GPU回填。
2. `demote_count`、`promote_count`、tier bytes、external SSD hit tokens 和 SSD I/O 均为物理实测且 run-scoped。
3. 恢复请求输出正确；任何缺层、checksum、copy 或 generation 错误均不增加正命中。
4. CPU RSS、GPU peak、SSD占用、TTFT、吞吐和启动开销均有绝对值。
5. 与 native vLLM、vLLM tiering LRU/ARC 和 LMCache 使用相同 workload 公平比较。
6. 至少一个非 Qwen 专用能力证据，或对不支持模型做明确 fail-fast。
7. 策略特征和在线权重可观察，消融能区分策略收益和数据面收益。
8. 压缩结果记录实际生效 codec、物理压缩比、质量和端到端成本。
9. README、设计、复现、PPT、视频、AI披露和引用使用同一证据集。

在这些门禁完成前，最准确的项目陈述是：DDL-SAVER已通过vLLM公开OffloadingSpec实现完整CPU KV block的外部保存、SSD降级、提升和GPU回填，并在WSL及clean原生Linux完成真实模型三级功能闭环；原生单卡BF16的`mlt-mode=auto/on`已分别观察到双向MLT和exact external recovery，三运行跨服务持久化/corruption也已通过事件级复核。正式性能、多拓扑、自适应策略收益、在线压缩、多模型、完整故障注入和跨平台能力仍处于决赛开发与验证阶段。
