# DDL-SAVER 决赛阶段高级计划

更新日期：2026-08-03

本文只维护稳定目标、优先级、工作包、分工和完成定义。动态状态见
[current-status.md](current-status.md)，当前执行事实见
[`handoff/gzy/2026-07-24-repository-closeout.md`](../handoff/gzy/2026-07-24-repository-closeout.md)。
禁止把单次运行数字持续追加到本文。

## 1. 总目标

DDL-SAVER面向显存受限、长上下文、高压力和动态在线负载，在不修改vLLM源码的前提下管理
GPU、CPU和SSD三级KVCache。决赛系统需要：

1. **正确**：完整块闭环、真实GPU恢复、持久性、故障、并发和引用语义闭合。
2. **有界**：队列、内存、owner、promotion、后台任务和SSD写放大均有硬预算。
3. **高效**：低压力退化有限，高压力/长上下文/低显存下换取更大工作集、命中和goodput。
4. **自适应**：在线策略在cold/learn/shift/adapt/recall形成可归属反馈，并在公平配对中
   产生优于确定性LRU的可解释物理结果。
5. **可移植**：先做好vLLM单卡主线，再扩展模型、GPU能力、拓扑和其他引擎adapter。
6. **可评审**：四项指标、系统开销、正确性、资源和局限都能直接输出。

## 2. 固定优先级

所有决策按以下顺序：

1. 错误与数据层正确性；
2. 短板提高，避免明显弱于合理基线；
3. 长板放大，证明高压、长上下文和低资源优势；
4. 新功能，包括压缩、模型、拓扑和引擎兼容。

允许付出受控迁移和CPU/SSD开销，前提是换来可验证的命中、有效工作集、goodput或适应收益，
且低压力退化有界。禁止为速度关闭三级路径、削弱正确性或改变比较工作集。

## 3. 固定架构边界

- 唯一主路径：`OffloadingConnector -> SAVEROffloadingSpec -> SharedOffloadRegion ->
  SAVERSSDSecondaryTier -> MLT/native handler`。
- 旧connector、payload、catalog/movement和storage第二套数据面不恢复。
- 策略只经`PolicySignals`/`SAVERDecision`行动，不碰payload、index、ref或flight状态。
- 服务压缩只从主SSD完整块codec边界进入。
- LMCache是基线和公开数据移动原语来源，不接管SAVER生命周期或策略。
- GPU、CPU、SSD正命中、APC内部复用和策略反馈分别计数。

## 4. 工作包

### WP1 数据面资格与结构性性能

负责人：gzy；架构和受保护边界由Codex/有经验评审者审核。

- 在最终候选提交闭合restart/corruption三运行、事件/索引/文件账本对账、受影响故障、
  shared-flight、partial-prefix和off/auto/on最小门禁。真实crash-phase及after-publish
  orphan的跨重启reconciliation在没有runner-owned hook时保持`unsupported/N/A`。
- 继续检查prefix容量预留、有界owner、shared flight、取消、迟到完成和shutdown。
- 校验真实重算成本、request/prefix级store/backing准入和sticky单调升级。
- 控制promotion/read优先、SSD写job/bytes/活跃请求预算和resource-skipped。
- 保持run快速布局与restart强持久布局分离。
- MLT必须报告requested/effective、资格、guard和相对native门禁。
- 只用高信息量定点定位TTFT、尾延迟、goodput、CPU和SSD放大的结构性短板。

### WP2 Trace与在线适应

gzy定义trace/benchmark；ljx审查策略场景；sql协助生成与统计。

trace v2只保留为历史兼容和结构/连通性候选。trace v3已为六类场景分别建模：

- RAG热点文档、相似查询与一次性噪声；
- 多轮会话回访、隔离与旧轮次再激活；
- Agent工具分支、失败重试与分支回归；
- 代码仓库层级局部性、依赖与扫描顺序变化；
- 多租户隔离、干扰、公平性与热点租户切换；
- 冷热集合A→B→A、变速到达与旧热集回访。

trace v3还保存token lineage、eligible reuse来源、pressure epoch和分段arrival，并已用实际
Qwen3-4B tokenizer/KV geometry完成物化和最小资格；一次开发期策略校准也已完成。顺序平衡、
多seed和SLO边界正式配对继续冻结。当前策略下一步遵循WP3的calibration门禁，不重复trace
物化或恢复旧trace-first路线。

### WP3 在线策略

负责人：gzy；ljx有时间时可在稳定接口内贡献离线adapter，最终合同和审计仍由gzy负责。

- gzy维护policy replay核心、合同、CLI、heldout、native snapshot和正式门禁；
- 策略贡献只在`experiments/policy_replay/policies.py`迭代SIEVE、ARC、value/prefix density等
  离线adapter，不修改生产默认策略或SSD/payload/allocator/ref/async状态；
- canonical calibration只在alpha 1/2/3中选一次；heldout禁止调参；
- 只有candidate连续prefix和扣除CPU→GPU load后的净节省都严格优于LRU、不超过bounded
  Belady普通命中上界，补齐revision/content authority且LRU/current native reference
  逐decision 100%重现，才进入显式非默认production adapter；
- 按phase/scenario记录连续prefix、动作、CPU成本和回退，不用散点hit掩盖prefix断裂。

算法公开表述为“Ghost引导的负熵正则乘法权重更新”；历史类名和counter可保留`FTRL`，
但收益必须由公平实验而非名称证明。

### WP4 四项指标与系统开销

gzy定义和实现合同；sql协助统计、可视化；三人共同采信。

全部connector直接输出：

- KV物理命中率及CPU/SSD/APC分层；
- TTFT/E2E和四段迁移count/mean/p50/p95/p99；
- 固定单请求长度下相对APC的有效唯一prefix工作集扩展；
- 固定trace和TTFT/E2E SLO下最大可持续goodput及相对增幅；
- CPU core-seconds/配额、RSS、GPU显存/利用率、进程I/O、SSD字节、启动和采样开销。

无样本为`N/A`。比例必须同时给绝对值、正确性、资源条件和统计不确定性。

### WP5 在线压缩

负责人：sql；gzy/Codex审核codec和恢复边界。

- 在主SSD完整块codec边界比较identity和候选压缩。
- codec版本、量化元数据、checksum和模型身份进入header/namespace。
- 同时报告压缩比、质量、encode/decode、CPU、SSD、TTFT和goodput。
- 解码失败整块回退重算，绝不部分发布。

### WP6 兼容、实验与交付

- gzy：不同模型/KV geometry、GPU能力、多KV group、TP/PP/多GPU及其他引擎最小adapter。
- sql：实验统计、图表和可视化。
- 三人共同：最终设计、claim、PPT、视频、文档、AI披露、第三方归属和答辩。

native传输fallback只证明传输选择，不证明整个SAVER多拓扑支持；所有组合必须单独资格化。

## 5. 阶段与准入

### A. 最终候选功能闭环

`db87c70`已在单GPU Qwen3-4B上闭合同提交persistence三运行/账本、shared-flight、
partial-prefix和MLT off/auto/on最小合并资格。真实crash-phase/orphan跨重启、多KV group
和多拓扑仍未资格化。

### B. Trace与策略校准

trace v3已用真实Qwen3-4B tokenizer/KV geometry物化并完成最小资格；`c947811`另用两个
固定pair闭合per-request same-boundary payload correctness。最新逻辑校准中ARC-LRU v2
bounded命中微升但净节省低于LRU，已按门禁停止。新的书面Go只允许先开发64候选窗口内的
低成本评分；calibration和heldout依次通过后，才进入native reference及非默认原生A/B。

### C. 策略/压缩开发

稳定接口上并行开发；分别使用公平策略基线和质量/资源门禁。

### D. 兼容性

先多模型和GPU能力，再多KV group/多GPU/TP/PP，最后其他引擎adapter。

### E. 正式实验

只有书面Go/No-Go通过后，才依次运行功能资格、四项指标、系统开销、适应性、消融和统计
复验。图表只来自同一最终commit和可追溯工件。

开发期ghost-clock或source-attribution配对只用于解释策略决定到物理执行之间的机制，
不构成新驱逐/加载策略，也不具备性能claim资格。其精确提交、授权和下一步始终以
`docs/current-status.md`为准，不在本计划维护滚动实验数字。

### F. 交付

冻结代码/环境，完成复现、披露、材料和备份。

## 6. 分工

| 成员 | 主责 | 边界 |
|---|---|---|
| gzy | policy replay核心/工件、数据面、vLLM、trace/benchmark、指标、兼容、架构和最终审计 | 为ljx/sql提供稳定接口并拥有正式门禁 |
| ljx | 有时间时贡献`policies.py`离线adapter、复杂度和semantic SHA | 不修改核心回放、生产默认策略或payload/ref/index/async；当前不作为阻塞依赖 |
| sql | 在线压缩、实验统计与可视化 | 从codec接入并遵守指标合同 |
| 三人共同 | 正式结论、PPT、视频、文档、答辩和披露 | 逐项核对证据 |

## 7. 最终测试Go/No-Go

进入最终系统性测试前必须满足：

- 已知P0/P1数据层错误闭合；
- 两个固定pair的same-boundary正确性资格已闭合，普通正式point仍须逐点fail closed；
- 最终候选的正常、restart、故障、并发、partial和传输资格稳定；
- CPU/GPU/SSD队列、内存、promotion和后台任务有界；
- 代表性定点无未解释结构性退化；
- 默认配置不选择已知显著慢于fallback的实现；
- trace场景确有不同机制，online/LRU校准出现可解释物理分叉；
- 四项指标、资源、正确性和跨connector公平合同稳定。

任一身份、arrival、正确性、物理命中、资源归属或pair合同失败即停止扩大测试。

## 8. 最终完成定义

1. 最终commit上的原生三级、持久化、故障、并发和传输证据。
2. SAVER与全部baseline的四项指标和系统开销直接可读。
3. 多场景trace的正确性、phase适应、绝对指标和不确定性。
4. 在线策略相对LRU的可归属收益。
5. 压缩的质量、容量和成本联合收益。
6. 至少一个非默认模型及能力受限环境的明确fallback证据。
7. 文档、代码、工件、AI披露和第三方归属一致。
