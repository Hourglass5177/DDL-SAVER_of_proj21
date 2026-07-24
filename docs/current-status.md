# DDL-SAVER 当前状态

> 最后核对：2026-07-24，分支`gzy`，代码与运行证据基线`0aa8f6b`。本文是项目动态状态的唯一权威入口。
> 运行结论仍绑定各自代码提交和原始工件；后续纯文档提交不自动继承新的系统证据。

## 1. 阅读顺序与事实层级

新成员或新对话按以下顺序恢复上下文：

1. 本文：当前完成项、证据边界、唯一任务和停止条件。
2. [设计文档](design.md)：稳定架构、状态机和失败语义。
3. [策略合同](policy-contract.md)：数据层与策略层的唯一接口。
4. [复现说明](reproduction.md)：安装、运行、门禁和工件要求。
5. [高级计划](advanced_plan.md)：优先级、分工和最终完成定义。
6. [当前阶段报告](progress/004-main-dataplane-closeout.md)：上阶段完整总结。
7. [当前交接](../handoff/gzy/2026-07-24-repository-closeout.md)：精确提交、工件和下一条任务。
8. 需要排障时再读[实验指南](../experiments/EXPERIMENT_GUIDE.md)和
   [排障手册](../experiments/BENCHMARK_PITFALLS.md)。

事实冲突时按“当前代码与原始工件 > 本文 > 当前analysis报告 > progress > handoff >
历史文档”处理。单元测试、WSL smoke和历史报告不能覆盖原生Linux的运行事实。

## 2. 当前架构

唯一主数据面是`saver-offload`：

```text
vLLM Scheduler / OffloadingConnector
        |
        v
SAVEROffloadingSpec
  ├─ SharedOffloadRegion：canonical完整KV block的CPU primary
  ├─ SAVERSSDSecondaryTier：完整块SSD backing、checksum、索引与恢复
  ├─ PromotionManager：prefix容量预留、shared flight、有界等待与fail-open
  ├─ MLTHandler：能力/正确性/相对性能门禁后的GPU传输
  └─ PolicyAdapter：PolicySignals -> SAVERDecision
        |
        v
Ghost追踪 + 在线乘法权重 / 确定性LRU
```

- 不修改vLLM源码，复用其公开Offloading生命周期和canonical shared region。
- CPU是vLLM要求的primary ready层，SSD是SAVER实现的secondary backing层。
- 正命中必须把完整payload真实恢复到GPU；catalog、APC counter或策略事件都不算外部命中。
- 策略只请求准入、保护、驱逐和加载，不直接修改payload、索引、引用计数或异步状态。
- 在线服务当前仅有`identity-v1` codec；量化/压缩模块仍是离线算法，未进入主路径。
- 旧`SAVERConnector`、`SAVERConnectorV2`及其第二套payload/catalog/storage数据面已从活跃树
  退休，仅能通过Git历史和历史索引查阅。

## 3. 已完成且可复用的事实

### 3.1 代码与仓库收敛

- 唯一主路径、模块边界检查、repository hygiene和runner职责拆分已经落地。
- SSD区分`run`与`restart`语义，使用完整块、namespace、checksum、原子发布和有界队列。
- request/prefix级准入、真实重算成本、有界owner、prefix容量预留、shared flight、
  promotion/read优先和后台写预算已进入主路径。
- short-write与queue saturation有安全故障hook；resource-skipped不会伪装成resident或命中。
- MLT为`auto/on/off`三态；`auto`会做正确性和相对native性能门禁，慢时明确回退native。
- 比赛四项指标、系统开销、trace身份、逐请求正确性和SLO边界已有结构化schema与runner；
  这表示“可采集”，不表示已有正式成绩。
- 本地与原生Linux在策略配对提交`c0c57ce`均为`720 passed`。此数字绑定该提交，文档变化
  不需要重复运行全套。

### 3.2 原生Linux证据

证据按提交分层，不能合并成一个虚构的“当前候选全通过”：

| 能力 | 绑定提交 | 结论 |
|---|---|---|
| short-write、queue saturation、native-copy三级恢复、MLT分类/严格功能 | `f5c3ea7` | 通过；`auto`在当次环境因MLT/native=1.527回退native，`on`严格双向功能通过 |
| promotion约30秒固定等待修复 | `7b2dcd3`，含`a30b155` | 同一480请求trace通过，queue p95从约30秒降为1.198 ms |
| 在线策略/LRU同数据面配对入口 | `c0c57ce` | 合同和连通性通过；两者物理结果相同，未证明在线策略收益 |
| restart/corruption三运行门禁 | 较早提交 | 有历史证据，但`f5c3ea7`之后SSD/codec变化较大，当前候选尚缺同提交复验 |

promotion复验的关键事实：

- 480/480请求、零错误、exact arrival；
- 最大dispatch lag 2.392 ms；
- promotion queue mean/p95/p99/max为0.732/1.198/1.901/1.996 ms；
- demote/promote为342/561，physical external-hit为9680 tokens；
- 57次plan reservation全部释放，reserve后I/O stall为0。

这些是单GPU、单模型、特定资源合同下的功能与结构性诊断证据，不是正式goodput或最终性能。

### 3.3 在线策略配对事实

在线策略与LRU在同一SAVER数据面、相同trace、资源、到达过程和SLO下完成首次低压力配对：

- 两点均480/480、零错误、SLO成功率1.0；
- demote/promote、external-hit、SSD→GPU completed完全相同；
- 在线策略产生281次Ghost命中和281次权重更新，LRU为0；
- goodput基本相同，在线策略的CPU与迁移开销略高。

因此只能说明学习链真实活动、配对runner可用。不能说明在线策略优于LRU，也不能把权重变化
当成物理收益。当前v2六类场景仍主要共享同构A→B→A骨架，是连通性候选，不是冻结的正式
适应性benchmark。

## 4. 未完成与已知风险

### P0：启动云端策略校准前必须闭合

1. 在当前SSD/codec候选提交上重跑restart/corruption三运行门禁，并完成事件、索引和文件
   账本对账（accounting reconciliation）。
2. 把正式策略配对的资格条件提升为硬门禁：SLO、物理外部恢复、LRU零学习、请求级事件归属。
3. 设计能让在线策略和LRU产生可解释物理分叉的开发trace；当前低压力同构trace信息不足。

### P1：正式跑分前必须闭合

1. 用场景特有机制重构RAG、多轮对话、Agent、代码扫描、多租户和冷热迁移trace。
2. 少量校准working-set压力，确认策略动作、物理淘汰/恢复和重算成本确实分叉。
3. 对4096及更长上下文的尾延迟风险做定点归因，不能用单次16请求diagnostic定论。
4. ENOSPC、after-publish、load-cancel、short-write和queue saturation沿用现有安全hook；
   真实crash-phase及after-publish orphan的跨重启reconciliation补runner-owned hook或明确
   保留`unsupported/N/A`。
5. 锁定指标合同、trace版本、环境采集和跨connector公平性后，进行Go/No-Go评审。

### P2：最终矩阵及以后

- 正式四项指标：KV物理命中率、平均访问延迟、有效上下文扩展、SLO约束最大goodput增幅。
- 系统开销：进程树CPU、RSS、GPU显存与利用率、进程I/O、SSD字节和迁移尾延迟。
- 多模型、不同KV geometry、不同GPU能力、多GPU/TP/PP/多KV group。
- 在线压缩接入主SSD codec边界及正确性、质量、压缩比和资源收益。
- 最终可视化、PPT、视频、答辩、AI使用和第三方归属三人共同审核。

## 5. 当前唯一任务

先在本地完成“场景特有开发trace + 受控working-set压力”的设计、实现和聚焦验证。随后补齐
当前候选P0原生功能资格，再运行极少量在线策略/LRU校准点。六类场景至少应分别表达：

- RAG：热点文档迁移、相似查询共享与一次性噪声；
- 多轮对话：会话内回访、会话间隔离和旧轮次再激活；
- Agent：工具分支、失败重试、共享系统前缀和分支回归；
- 代码扫描：仓库/目录层级局部性、跨文件依赖和扫描顺序变化；
- 多租户：租户隔离、热点干扰、公平性和冷热租户切换；
- 冷热迁移：显式A→B→A、变速到达、容量压力和旧热集回访。

校准只有在相同数据面下出现可归属、可解释的策略动作和物理结果差异时才继续。若仍只有
权重更新而没有物理差异，返回trace/策略设计，不增加seed、不跑正式矩阵。

## 6. 暂停项与停止条件

在P0/P1未闭合前，继续冻结最终跨connector矩阵、正式goodput边界、容量搜索、完整消融和
比赛性能结论。开发阶段只做能定位根因、验证修复或确认设计分叉的最小高信息量测试。

立即停止当前实验并保留工件的条件：

- 请求ID、trace SHA、arrival、输出正确性或配对合同失败；
- 30秒promotion stall复发或资源/引用未释放；
- 两种策略的数据面、资源、trace或SLO不一致；
- LRU出现Ghost/在线学习事件；
- 没有物理外部恢复却被写成SAVER性能点；
- 仍只有策略权重差异，没有可解释的物理选择差异。

## 7. 分工

| 负责人 | 当前职责 |
|---|---|
| gzy | 数据面、vLLM集成、trace/benchmark与四项指标、兼容迁移、架构和最终审计 |
| ljx | 准入、驱逐、加载、预取、tier placement和在线策略；遵守`policy-contract.md` |
| sql | 在线压缩、实验统计与可视化；压缩只从主SSD codec边界接入 |
| 三人共同 | 最终实验采信、PPT、视频、文档、答辩、AI披露和第三方归属 |

## 8. 证据地图

- 当前原生资格：[2026-07-24-native-closeout-qualification.md](analysis/2026-07-24-native-closeout-qualification.md)
- promotion与策略配对：[2026-07-24-promotion-native-and-policy-pair.md](analysis/2026-07-24-promotion-native-and-policy-pair.md)
- 当前阶段总结：[004-main-dataplane-closeout.md](progress/004-main-dataplane-closeout.md)
- 历史证据状态：[historical-evidence-index.md](analysis/historical-evidence-index.md)
- 当前执行交接：[2026-07-24-repository-closeout.md](../handoff/gzy/2026-07-24-repository-closeout.md)
