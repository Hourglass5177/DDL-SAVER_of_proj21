# DDL-SAVER 决赛阶段高级开发计划

更新日期：2026-07-22

本文只维护决赛阶段的稳定目标、优先级、架构边界、分工和完成定义。当前执行细节见`handoff/gzy/`，已完成成果见`docs/progress/`，技术审计和证据边界见`docs/analysis/`。禁止把单次运行结果继续追加到本文。

当前仓库收敛和最小原生门禁以[仓库收敛、数据面门禁与原生连通性整改计划](analysis/2026-07-22-repository-consolidation-and-native-gates.md)为唯一执行清单。系统达到开发就绪门槛前，最终性能矩阵、正式goodput、容量边界和完整消融继续冻结。

## 1. 总目标

DDL-SAVER面向显存受限、长上下文、高压力和动态在线负载，在不修改vLLM源码的前提下实现GPU、CPU、SSD三级KVCache管理。决赛系统应同时满足：

1. 完备：完整块GPU→CPU→SSD→CPU→GPU闭环、正确恢复、持久性和故障语义闭合。
2. 健壮：队列、内存、promotion和后台任务有界；失败可观测且能安全重算。
3. 高效：低压力下不显著弱于合理基线，高压力和长上下文下放大外部容量与复用优势。
4. 自适应：Ghost/FTRL和准入/驱逐/加载策略能在cold、learn、shift、adapt阶段形成可归属反馈，并优于确定性LRU基线。
5. 可移植：当前先做好vLLM单卡主线，同时为多模型、不同GPU和其他推理引擎保留清晰adapter边界。
6. 可评审：比赛四项指标、系统开销、正确性、资源和限制均能直接输出，不依赖人工从原始日志推算。

## 2. 固定优先级

所有开发决策按以下顺序裁决：

1. **错误与数据层修复**：状态机、完整块、引用、并发、持久性、失败路径、指标真实性。
2. **短板提高**：TTFT、goodput、SLO、CPU/SSD放大和默认路径结构性退化。
3. **长板放大**：高压力、长上下文、低资源下的命中、容量、吞吐和在线适应优势。
4. **功能增加**：在线压缩、多模型、多GPU、其他推理引擎、预取和产品功能。

不能为获得漂亮的局部速度数字关闭三级路径、削弱正确性门禁或改变比较工作集。也不能要求SAVER在每个单项上胜出：允许付出受控迁移和CPU/SSD开销，前提是换来可验证的命中、有效工作集、goodput或适应性收益，并在低压力下保持退化有界。

## 3. 当前架构边界

### 3.1 主数据路径

唯一新增数据层能力落点是：

```text
vLLM OffloadingConnector
  -> SAVEROffloadingSpec
  -> SharedOffloadRegion
  -> SAVERPrimaryTierOffloadingManager
  -> SAVERSSDSecondaryTier
  -> MLT/native handler
```

主路径使用`saver-offload`。它拥有完整块SSD事务、namespace/checksum、promotion、run/restart持久性、准入适配和run-scoped telemetry。

### 3.2 legacy边界

`SAVERConnectorV2`只通过`saver-v2-legacy`服务历史正确性回归。它不得接收新的CPU、SSD、MLT、namespace、状态机和正式指标能力，并明确拒绝已经退休的运行时压缩配置。量化与质量算法可独立研发；服务级压缩只能在主SSD codec边界重新接入。旧数据面按剩余历史回归价值另行整体退休。

### 3.3 LMCache边界

LMCache是工程基线和成熟数据移动原语来源。当前只在显式adapter中复用安装包的MLT、布局和页锁定能力，不复制LMCache生命周期，也不让LMCache内部策略替代`PolicySignals`/`SAVERDecision`和SAVER完整块事务。

### 3.4 策略合同

策略层只能输出准入、保护、placement、驱逐和预取建议；不得直接修改payload、SSD索引、ref count、promotion flight或指标。不可观测信号使用`None`，不能伪造为0。

## 4. 决赛核心工作包

### 4.1 数据面正确性与结构性性能

负责人：gzy；Codex负责架构、受保护边界和最终审计。

必须完成：

- 完整块CPU/SSD协议、namespace、checksum、staged load和restart reconciliation。
- prefix容量预留、有界多owner、shared promotion flight、取消和迟到完成治理。
- request/prefix级真实重算成本、store/backing准入和sticky单调升级。
- promotion/read优先、后台SSD写job/字节/活跃请求预算及resource-skipped语义。
- run-scoped快速冷层与restart严格持久层分离。
- MLT capability、正确性和相对native性能门禁；默认选择实际更安全高效的engine。
- GPU copy、CPU pack/unpack、SSD slab/批量I/O的fallback、边界检查和物理计数。
- 故障、重启、并发、部分prefix和资源泄漏的服务级门禁。

### 4.2 四项指标与系统开销

负责人：gzy定义合同；sql协助实验、统计和可视化；三人共同审核结论。

所有SAVER和baseline统一直接输出：

- KV缓存命中率：物理命中tokens/eligible tokens，SAVER按CPU和SSD分层。
- 平均访问延迟：TTFT/E2E和GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU的count/mean/p50/p95/p99。
- 有效上下文扩展倍数：固定单请求长度和资源预算下，可循环物理复用的最大唯一前缀工作集，相对vLLM APC GPU-only边界。
- 吞吐提升幅度：固定trace、Poisson到达和TTFT/E2E SLO下的最大可持续goodput，相对同配置baseline。
- 系统开销：进程树CPU core-seconds/配额、RSS/额外内存、GPU显存归属、SSD/进程I/O、迁移延迟、启动时间和采样器开销。

无物理计数或样本时写`N/A`及原因，不能写0。正式比例必须同时给出绝对值、置信区间、正确性和资源条件。

### 4.3 在线策略

负责人：ljx；gzy提供稳定数据接口和最终审计。

工作包括：

- 重新审计8维信号来源、尺度、初值、监督和死维度。
- 优化驱逐、加载、准入、tier placement和有证据的预取。
- 建立确定性LRU、无学习和无准入对照。
- 在cold_start、learn、shift、adapt阶段记录可归属的Ghost/FTRL更新和SLO恢复时间。
- 保证策略建议不破坏数据面状态机，并在观测不足时安全退化。

策略收益在数据面服务级门禁通过后验证，不能用策略调参掩盖数据传输短板。

### 4.4 在线压缩

负责人：sql；gzy/Codex审核完整块、namespace和恢复边界。

工作包括：

- 在主SSD完整逻辑块codec边界实现压缩，不继续扩展legacy connector。
- 比较identity、低风险量化和候选稀疏/在线压缩方案。
- checksum、codec版本、量化元数据和模型身份进入文件头/namespace。
- 同时报告物理压缩比、质量、encode/decode、CPU、SSD、TTFT和goodput代价。
- 解码失败或不兼容必须整块回退重算，不能部分发布。

### 4.5 正式trace与适应性负载

负责人：gzy定义合同；sql负责生成、统计和可视化；ljx负责策略场景合理性。

正式trace覆盖：RAG、多轮对话、Agent工具调用、代码扫描、多租户、冷热迁移和概念漂移。每个bundle必须版本化物化JSONL与manifest，记录tokenizer、request/session/tenant/phase/prefix、到达offset、采样、来源和SHA256。

同一bundle由全部connector固定顺序回放。场景不能为SAVER定制胜负：既包含低压力稳定段，也包含高压力、长上下文、低资源、热点变化和租户竞争；结果按场景和phase分层，不用总体均值遮蔽退化。

### 4.6 兼容与迁移

负责人：gzy。

优先顺序：

1. vLLM单GPU、不同模型和KV geometry。
2. 不同GPU/驱动/逻辑dtype的能力检测和fallback。
3. 多KV group、TP/PP和多GPU功能矩阵。
4. 将策略、块身份和tier provider抽象为不绑定vLLM allocator ID的稳定接口。
5. 对其他推理引擎做最小adapter可行性验证，而不是复制主数据面。

### 4.7 工程与交付

负责人：三人共同完成。

- 收敛主路径、legacy、diagnostic、generated和historical目录。
- 保留必要回归，不以减少测试数量为目标。
- 更新README、design、reproduction、仓库布局、AI usage、第三方和引用。
- 最终PPT、视频、前端、报告、答辩和公开claim由三人共同审核。

## 5. 阶段路线

### 阶段A：仓库与数据层收敛

入口：当前。

完成条件：

- 唯一主数据路径和legacy边界清楚。
- 失效脚本、生成结果和错误文档入口清理。
- 故障、并发、部分prefix、restart和指标合同有聚焦测试。
- 默认队列、内存、promotion和后台任务有界。

### 阶段B：原生最小门禁

先在原生Linux运行单元、smoke、off/auto/on三级roundtrip、restart/corruption、预期故障、shared-flight并发和部分prefix。全部通过后，只做一次锁定v2 trace低压力连通性，不搜索RPS或容量边界。

### 阶段C：数据层定点提优

用最少高信息量点分解GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU、scheduler wait、队列和资源成本。只有发现结构性瓶颈后才改代码；每次改动使用相同定点做前后对照。

### 阶段D：策略与压缩

数据接口稳定后并行推进在线策略和主路径冷层压缩，分别使用公平基线和质量/资源门禁，不互相混淆收益。

### 阶段E：兼容性

补多模型、GPU能力和拓扑功能矩阵。任何fallback必须记录effective path，不能把兼容运行写成优化生效。

### 阶段F：正式实验

达到开发就绪门槛后，依次运行功能资格、四项指标、系统开销、适应性场景、策略/压缩消融和统计复验。最终图表只能来自同一最终commit和可追溯工件。

### 阶段G：交付

冻结代码和环境，完成仓库整理、复现、AI披露、第三方归属、PPT、视频、前端、答辩和备份方案。

## 6. 三人分工

| 成员 | 主责 | 必须协作的边界 |
|---|---|---|
| gzy | 数据面、vLLM集成、指标合同、兼容迁移、架构和最终审计 | 为ljx/sql提供稳定接口；审核策略/压缩与状态机交界 |
| ljx | 驱逐、加载、准入、预取、tier placement、Ghost/FTRL | 不直接修改payload/ref/index；与gzy核对信号和动作合同 |
| sql | 冷层在线压缩、trace生成、实验统计和可视化 | 与gzy核对codec/指标；与ljx核对场景和策略事件 |

最终设计、比赛claim、PPT、视频、AI披露和答辩材料由三人共同完成。

## 7. 开发就绪与停止规则

进入最终系统性测试前必须满足：

- 已知P0/P1数据层错误闭合。
- 主路径正常、失败、restart、并发和部分状态稳定。
- CPU/GPU/SSD队列、内存、promotion和后台任务有界。
- 代表性定点无未解释的结构性退化。
- 默认配置不会选择已知显著慢于安全fallback的实现。
- 四项指标、系统开销、trace和正确性合同稳定。

出现以下任一情况立即停止扩大测试：

- exact、request identity、token-LCP、digest或物理命中证据失败。
- 需要修改vLLM/LMCache安装源码才能继续。
- 需要降低压力到目标三级/并发路径不再发生才能通过。
- 资源归属、commit、dirty、环境或run identity缺失。
- 默认路径仍有无界任务、promotion thrash、SSD写放大或SLO结构性退化。

## 8. 最终完成定义

决赛系统完成必须同时具备：

1. 当前最终commit上的原生三级正确性、持久性、故障和并发证据。
2. 四项比赛核心指标和系统开销对SAVER及全部baseline的直接可读值。
3. 多场景正式trace上的正确性、适应阶段、绝对指标和统计不确定性。
4. 策略相对LRU的可归属收益，压缩的质量/容量/成本联合收益。
5. 至少一个非默认模型以及能力受限环境的明确fallback证据。
6. README、design、reproduction、AI usage、第三方、handoff和progress互相一致。
7. 所有公开结论都能回溯到commit、环境、命令、原始工件和限制。
