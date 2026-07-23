# 仓库收敛、数据面门禁与原生连通性整改计划

日期：2026-07-22
执行分支：`gzy`
起始提交：`24bf6aff4de1c8adcbe4c3d8c2a70785fe3d275d`
状态：P0/P1/P4/P5/P6范围内已完成；P2/P3基础收敛完成但自动边界和职责拆分未完成；
后续以`2026-07-24-repository-closeout-execution-plan.md`为执行基线

## 1. 执行摘要

本轮工作的目标不是立即取得最终跑分，而是把多轮开发后形成的重复实现、失效脚本、历史结果和不清晰边界收敛为一条可维护的数据面主路径，并补齐能暴露真实错误的最小原生 Linux 门禁。

执行优先级固定为：

1. 数据层正确性和失败语义。
2. 结构性性能短板和无界资源开销。
3. 比赛四项核心指标及系统开销的证据合同。
4. 长 trace 和在线适应负载的低压力连通性。
5. 最终矩阵、正式 goodput、容量边界和消融。

第五项在本轮明确冻结。仓库尚存在未收敛的 legacy 数据面、失效结果入口和服务级故障/并发门禁缺口时，不允许用大量矩阵掩盖结构性问题。

## 2. 已阅读材料与证据边界

本计划形成前已核对：

- `README.md` 的架构、测试、历史结果、目录和已知限制章节。
- `docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`。
- `docs/contest/比赛摘要.md` 的评分和提交约束。
- `docs/advanced_plan.md` 的架构、数据链路、性能、阶段计划和完成定义。
- `docs/progress/README.md` 及最新 `024-data-layer-structural-optimization.md`。
- `handoff/README.md`、`handoff/gzy/README.md` 及最新数据层交接。
- `experiments/EXPERIMENT_GUIDE.md` 和 `experiments/BENCHMARK_PITFALLS.md`。
- 当前源码、测试、配置和历史目录的文件与引用关系审计。

证据等级沿用项目既有约定：单元测试只证明局部合同；WSL 证明开发回归；原生 Linux 定点运行证明指定数据路径；只有固定 commit、环境、trace、命令、原始工件和限制均完整时，结果才可进入正式结论。

## 3. 当前事实模型

### 3.1 唯一主数据路径

```text
saver_bench --connector-mode saver-offload
  -> vLLM OffloadingConnector
  -> SAVEROffloadingSpec
  -> SharedOffloadRegion
  -> SAVERPrimaryTierOffloadingManager
  -> SAVERSSDSecondaryTier
  -> MLT/native handler
  -> run-scoped telemetry
```

`src/integration/vllm/offloading/` 是新增数据层能力的唯一入口。它复用 vLLM 的 offloading 生命周期，自主维护完整块 SSD 事务、namespace、checksum、promotion、准入适配和指标证据。

### 3.2 共享策略与历史数据面

`src/saver/runtime/`、`engine/`、`scoring/` 中仍有可复用的策略合同和学习组件，但旧 `connector.py`、`connector_v2.py`、旧 payload/runtime/storage 形成一套并行数据面。它仍承载历史正确性回归，因此本轮不进行危险的“删一半”操作。旧压缩入口存在异常时静默回退未压缩存储的问题，本轮明确退休；量化与质量算法独立保留。

legacy 路径必须满足：

- CLI 名称明确包含 `legacy`，不能成为默认或正式 benchmark 入口。
- 不接收新的 CPU、SSD、MLT、namespace、指标或状态机能力。
- 只保留AI归属和少量历史正确性回归，不再提供运行时压缩入口。
- 服务级压缩只能在主SSD完整块codec边界重新实现；旧数据面按剩余回归价值整体归档或删除，不长期维护第二套主数据面。

### 3.3 LMCache 复用边界

当前工程不是 LMCache 的完整分支，而是“vLLM 原生 offload 生命周期 + SAVER 状态机/策略/三级事务 + LMCache-derived MLT 与页锁定原语”。后续优先通过显式 provider/adapter 复用成熟能力，不复制第二套引擎生命周期，也不让 LMCache 替换 SAVER 的策略合同和完整块 SSD 事务。

当前固定栈为 vLLM 0.23.0 与 LMCache 0.4.7。本轮不升级推理栈；升级必须是独立兼容性任务，先完成 API、CUDA、MLT、connector 和指标矩阵。

官方参考：

- LMCache 架构：<https://docs.lmcache.ai/developer_guide/architecture.html>
- LMCache MP 架构：<https://docs.lmcache.ai/mp/architecture.html>
- LMCache L2 存储：<https://docs.lmcache.ai/mp/l2_storage.html>
- LMCache 存储插件：<https://docs.lmcache.ai/developer_guide/extending_lmcache/storage_plugins.html>
- vLLM LMCache connector：<https://docs.vllm.ai/en/latest/examples/others/lmcache/>

## 4. 审计发现

### 4.1 仓库与文档冗余

1. `experiments/results/` 混入可再生成的跟踪结果，既不是长期证据，也不是源代码。
2. `experiments/final_result/` 保留已撤销的历史 JSON 和图片，README 仍把它们放在“最终测试结果”下，容易被误引用。
3. 多个一次性 benchmark、全局 GPU 清理和模型下载脚本已被统一 runner 取代，部分脚本还违反进程所有权规则。
4. `examples/traces/` 链接到不存在的 JSONL 或归档模拟器，当前不可复现。
5. 已完成的云端 prompt 和与长期分析重复的 handoff 占用交接入口。
6. `docs/advanced_plan.md` 采用追加式维护，已完成事项与待办交错；长期事实应回到 design/reproduction/progress，本文件只保留当前阶段路线。
7. README、design、trace 指南、第三方说明和测试数量存在相互矛盾或过时表述。

### 4.2 模块边界问题

1. `src/saver/lmcache_plugin/` 是未接入主路径的实验插件，内部 catalog、FTRL 和 fallback 又形成独立状态，不能作为当前能力。
2. legacy connector 仍可从若干脚本以近似主路径的方式进入，增加队友误用风险。
3. 一次性 runtime 脚本和旧清理器绕过统一 runner 的环境、进程归属与工件合同。
4. `src/events/` 是零调用、零测试的第三套事件模型，已被`adaptive_trace`和offloading telemetry分别覆盖。
5. `saver_pressure_bench.py`以非流式E2E冒充TTFT并直接管理旧connector服务；`saver_analyse.py`会把撤销矩阵和缺失字段汇总成比赛结论。
6. 四个实验脚本仍导入已归档、当前不存在的`src.simulator`，在活跃目录中必然启动失败。

### 4.3 测试结构问题

当前约 491 个收集项并非简单重复：未发现可直接删除的同体测试。问题是大文件和语义分类不足，而不是数量本身。

必须保留：

- 完整块状态机、checksum、namespace 和 restart reconciliation。
- promotion shared-flight、取消、迟到发布、引用与容量边界。
- MLT 资格、自检、fallback 和双向事件。
- 指标非有限值、run identity、物理命中和分层延迟合同。
- trace identity、逐请求 digest、资源归属和 goodput 门禁。

允许的整理：

- 标记 `legacy`、`native_toolchain`、`gpu`，便于聚焦选择。
- 将超大测试文件按责任拆分，但不减少断言和参数覆盖。
- 合并重复 fixture 和辅助构造器；只有断言、失败语义和分支完全等价时才参数化。

### 4.4 原生门禁缺口

现有 runner 能严格拒绝普通失败，但还不足以证明以下场景：

1. 预期 SSD 故障被安全 fail-open，而不是被普通“全成功”门禁误判。
2. 多个重叠请求共享同一 promotion flight，且取消或竞争后不重复读、不泄漏、不误报命中。
3. 部分 prefix 只恢复完整连续前缀，开放 tail 重算，没有洞和越界恢复。
4. 锁定 v2 trace 可以在低压力下完整连通逐请求身份、token-LCP、digest、phase 和资源窗口，而不启动 RPS 搜索或形成性能结论。

## 5. 目标架构与目录分类

所有活跃文件应归入以下一种类别：

| 类别 | 含义 | 允许的入口 |
|---|---|---|
| `main` | `saver-offload` 主数据面、正式指标和正式 trace | README/reproduction 正式入口 |
| `shared-policy` | 只通过 `PolicySignals` / `SAVERDecision` 服务主路径的策略组件 | 主路径 adapter |
| `legacy` | 冻结旧数据面和历史正确性回归 | 显式 `saver-v2-legacy` |
| `diagnostic` | 单问题、高信息量、不得进入正式结论 | 明确 diagnostic CLI/文档 |
| `generated` | run-scoped 工件、图表、临时报告 | `tmp/` 或忽略目录 |
| `historical` | 已撤销证据或不可执行实现 | 压缩报告或 Git 历史 |

新代码不得落入“暂时不知道放哪里”的并行模块。

## 6. 分阶段实施计划

### P0：建立执行基线

状态：已完成。

1. 新增本计划并登记到 `docs/analysis/README.md`。
2. 记录起始 commit、工作树、当前测试收集数和引用审计。
3. 所有并行修改分配不重叠的文件所有权；受保护边界由主代理或 architect 复核。

验收：计划可由队友按阶段、文件、门禁和停止条件独立执行。

### P1：确定性清理与文档事实修复

状态：已完成。

可直接清理的对象必须同时满足：零活跃引用、已有统一替代入口、无未迁移能力、无比赛披露义务。首批候选：

- `experiments/results/` 中跟踪的生成结果，目录仅保留忽略规则或占位说明。
- `src/runtime/_final_bench.py`、`_kv_compare.py`、`_mr_compare.py`。
- `experiments/run_batch_core.py` 和只为它服务的危险全局清理器。
- 被统一 runner 替代且硬编码环境的 demo/matrix/model 脚本。
- 旧`saver_pressure_bench.py`、`saver_analyse.py`，以及依赖不存在`src.simulator`的四个实验脚本。
- 零消费者且与正式trace/telemetry重复的`src/events/`。
- 全部链接失效的 `examples/traces/`。
- 已完成、且事实已进入 analysis/progress 的云端 prompt handoff。

需要先迁移事实再删除：

- `experiments/final_result/`：先在长期文档保留“为何撤销”的简洁记录，删除 README 的历史结果表和图片入口，再删除工件。
- `src/saver/lmcache_plugin/`：先确认零入口，更新第三方/架构说明后整体删除，不把内部未使用 catalog/FTRL 迁回主路径。
- legacy connector：本轮冻结为历史回归入口，并明确拒绝已退休的运行时压缩配置；后续按剩余回归价值整体退休。
- AI usage：先形成包含日期、工具、用途、产出和人工复核的结构化账本，再压缩零散记录。

文档事实修复：

- README 只保留当前架构、有效证据和清晰限制；撤掉被审计撤销的“最终结果”。
- `docs/repository-layout.md` 明确六类目录与 legacy 冻结边界。
- `docs/design.md` 删除旧测试数和过时提交事实。
- `experiments/traces/README.md` 补齐 v2 token-ID LCP、manifest、runtime verification 和 connectivity-only 规则。
- `third_party/README.md` 从 legacy Connector 叙述切换为当前 MLT/provider 边界。
- `configs/ablation/README.md` 明确只服务 legacy 或将有效内容合并到测试指南。

验收：`rg` 无活跃断链；README 不展示撤销数据；删除对象可从 Git 历史恢复；第三方和 AI 归属不丢失。

### P2：入口与模块边界收敛

状态：基础入口和目录边界已完成；AST级导入依赖检查尚未完成，转入2026-07-24收尾计划。

1. 正式 CLI 只公开 `saver-offload`、公平 baseline 和明确 diagnostic。
2. `saver-v2-legacy` 保留显式名字并输出 legacy 标识；任何正式编排器拒绝它。
3. 删除未接入的 LMCache plugin 配置和文档入口。
4. 一次性诊断统一到 runner 的 run-scoped command/environment/result/manifest 合同。
5. 对主路径、共享策略、legacy 和 generated 目录建立静态引用检查。

停止条件：若删除会影响压缩质量校验、第三方归属或当前 runner，则只标记 deprecated，不做部分迁移。

### P3：测试结构收敛

状态：测试分类和稳定集合已完成；巨型runner、判定器和测试文件的职责拆分尚未完成，
转入2026-07-24收尾计划。

1. 在 pytest 配置登记 `legacy`、`native_toolchain`、`gpu` 标记。
2. 为 legacy 文件增加模块级标记，不改变默认完整回归覆盖。
3. 审计超大测试文件是否存在责任混杂；本轮未发现值得冒险拆分且能减少维护成本的重复体，因此暂不机械搬动文件。
4. 提取本地 fixture，禁止跨测试依赖全局残留。
5. 建立三个稳定集合：快速主路径、完整单元、原生工具链准备检查。

验收：完整收集不意外减少；快速集合覆盖主路径 P0/P1；无 unknown marker；全套耗时和失败定位可读。

### P4：服务级最小门禁

状态：本地生产器、严格判定、回归测试和P6原生最小执行均已完成。后续运行若缺少任一
客户端或manager物理证据，仍必须失败或报告`unsupported/N/A`。

#### P4.1 预期 SSD 故障门禁

增加专用 diagnostic 编排，不修改正常成功门禁。每个故障必须有安全 hook 才能执行，并验证：

- 请求零崩溃或按合同明确失败。
- CPU 父任务不因可重算 SSD backing 失败而损坏。
- 故障 key 不进入 SSD resident/physical store/external hit。
- short-write 不发布最终文件；corruption 被 quarantine；ENOSPC/queue saturation 记录 resource-skipped。
- 取消与 crash 后 restart reconciliation 收敛。

#### P4.2 重叠并发恢复门禁

固定同一完整 prefix 同时发送多个请求，要求：

- 输出和 GPU-resident reference 一致。
- 相同 key 只创建一个 promotion flight，其他请求等待、复用或有界 fail-open。
- SSD 物理读量与唯一 key 集合一致，不按请求倍增。
- 引用、in-flight、deferred 和 staging 在请求结束后归零或回到基线。
- 竞争失败不计 external hit，CPU-ready 命中保留且不触发 thrash。

实现约束：

- `shared_flight`只通过`--service-gate-evidence`诊断入口运行，普通benchmark不启用。
- warmup/reference/三级压力串行，最后两个完全相同prompt用不同`X-Request-Id`并发发送。
- 两个恢复任务先创建再由barrier释放；客户端使用schema v2唯一请求账本记录精确phase、
  请求ID回显、prompt/output SHA、token数和缓存边界；是否共享由
  `waiter -> SSD load -> 每consumer request job -> flight -> 至少一次完整GPU restore`
  原始事件重建。未重复H2D的consumer归类为GPU-resident reuse，不重复计算external hit。
- 最终零状态取最后一个正常`request_finished`快照，禁止使用shutdown清场或手写JSON。
- promotion泄漏只检查SSD active read，后台write单独报告；raw result必须明确不可用于性能结论。

#### P4.3 部分 prefix 门禁

构造完整块 prefix + 开放 tail：

- 只报告从 block 0 开始的连续完整物理恢复 token。
- tail 和首个缺口之后全部重算。
- token-ID LCP、block geometry、load token 和 external-hit token 三账一致。
- 截断、tail、partial-hit 指标显式非零且不超过请求 token 数。

实现约束：

- 使用真实tokenizer生成token-ID prompt；primer固定为一个完整逻辑block，full prompt含
  多个完整block和非零开放tail。
- `primer -> full reference -> 三级压力 -> full recovery`保证reference与recovery处于同一
  一块缓存边界；默认极小reserve ratio只触发manager的最小一块预留。
- 固定受控`no_ghost_ftrl`/LRU隔离数据面驱逐前置条件，并按真实模型KV geometry只为该诊断
  补足完整reference CPU容量；显式记录requested/effective/minimum预算与有效policy mode。
- manager按vLLM prefix lookup顺序发布候选逻辑位置，并在GPU `complete_load`后单独发布
  实际完成位置。判定器要求两者都为`[0]`、首个重算位置为1，并让同一selected key完成
  SSD publication/complete→load→job→flight→GPU因果闭合。
- prompt SHA、token数、缓存token、输出SHA、逻辑位置、物理key和external token必须互相
  对账；不能从TTFT或总命中数反推。
- primer、reference和recovery使用同源显式block geometry，并对账token-ID前缀摘要；
  reference/recovery/primer只能从唯一请求账本按精确ID和phase回查。
- 通过不外推默认SAVER在线策略驱逐效果、适应性或性能收益。

#### P4.4 v2 trace 低压力连通性

为正式 trace 编排器增加 `connectivity-only` 模式：

- 只运行一个低到达率点，不进行 RPS 搜索、重复边界确认或跨模式收益比较。
- 固定已物化 v2 JSONL/manifest，按原 offset 回放。
- 验证 request ID、prompt SHA、token-ID LCP、phase/session/tenant、输出 digest、资源进程树和工件 manifest。
- 允许未发生 SSD 事件，但必须写明实际 `reuse_tier`；这不是三级性能证据。

### P5：本地验证与独立审计

状态：已完成。仓库收敛检查点为561项；补齐服务证据生产器后为605项；原生
partial-prefix首轮失败推动受控LRU前置条件、真实模型geometry、完整物理血缘及反例收紧后，
最新完整回归为695项，compileall、CLI help和diff检查均通过。独立审计结论记录在最新
handoff。

顺序固定：

1. 新增/修改模块的最窄测试。
2. 主路径聚焦集合。
3. `python -m pytest tests/test_saver -q`。
4. `python -m compileall` 覆盖活跃 Python 目录。
5. `git diff --check`、断链扫描、CLI help smoke。
6. 未参与实现的 tester/auditor 复核正常、失败、并发和指标语义。

单元测试数量变化必须在报告中解释；不得以减少数量为整理目标。

### P6：云端原生最小验证

状态：已完成。expected-fault、shared-flight、修复后的partial-prefix和唯一一次锁定v2
低压力connectivity均在clean原生Linux环境通过。详细证据、工件和限制见
[`handoff/gzy/2026-07-23-native-p6-minimal-gates.md`](../../handoff/gzy/2026-07-23-native-p6-minimal-gates.md)。

只允许在 clean detached worktree 或干净 `gzy` 上按以下顺序运行：

1. 完整单元测试一次。
2. `saver-offload` 短 smoke。
3. 同配置 `tier_stress`：MLT `off`、`auto`、`on`，严格 roundtrip 门禁。
4. 固定 restart SSD root 的复用、reconciliation、corruption。
5. 已实现安全 hook 的预期故障定点。
6. shared-flight 并发恢复定点。
7. 部分 prefix 定点。
8. 前述全部通过后，只运行一次锁定 v2 trace 的低压力 connectivity-only 点。

禁止：最终矩阵、goodput RPS 搜索、context capacity 搜索、完整策略/压缩/MLT收益消融、多 profile 跑分。

connectivity通过仅表示480请求trace、身份、token-LCP、arrival、资源和工件链路连通。
该点SLO成功率为0.94583，且保留1组跨数值路径output digest差异；报告明确禁止性能资格，
也不能替代同边界payload正确性或跨connector baseline digest门禁。

每项门禁必须保存 commit、dirty、环境、完整 argv、结果、metric shards、日志、资源归属和 `MANIFEST.sha256`。同一失败在前提未变化时最多重试两次。

### P7：压缩迁移与 legacy 退休

状态：后续阶段。

1. 在主 SSD 完整逻辑块的 codec 边界定义 `encode/decode/metadata/compatibility` 合同。
2. 先实现无压缩 identity codec，再迁移一个可验证的在线压缩 codec。
3. checksum 覆盖明确的压缩后物理 payload；namespace 包含 codec 和版本。
4. staged load 解码失败必须全量回退重算，不能部分发布。
5. 完成质量、压缩比、CPU/SSD成本和兼容门禁后，删除 legacy connector 的数据面实现，只保留必要算法模块和历史披露。

### P8：最终测试就绪评审

状态：后续阶段。

只有同时满足以下条件才解冻正式测试：

- 已知 P0/P1 数据层错误闭合。
- promotion、写队列、待写字节、CPU pool、staging 和后台任务均有界。
- 正常、restart、fault、concurrency、partial-prefix 门禁通过。
- 默认 MLT 和 backing/admission 配置没有已知结构性退化。
- 四项比赛指标与系统开销对所有 baseline 采用统一合同，可直接报告值和 N/A 原因。
- 正式 v2 trace 低压力连通性通过且逐请求证据完整。

## 7. 四项指标与系统开销合同

仓库整理不得破坏以下统一输出：

| 指标 | 必须直接给出的值 | 禁止做法 |
|---|---|---|
| KV 缓存命中率 | 物理 hit tokens / eligible tokens，按 CPU/SSD 分层 | 从 TTFT 或 APC counter 反推 SAVER 命中 |
| 平均访问延迟 | TTFT/E2E 与四段迁移 count/mean/p50/p95/p99 | 无样本写 0；混合成功/失败任务 |
| 有效上下文扩展 | 固定单请求和预算下可重复物理命中的最大唯一工作集 token，比 APC GPU-only 基线 | 增加 `max_model_len` 直到 OOM；单热点冒充工作集 |
| 吞吐提升 | 同 trace、资源、SLO 下的最大可持续 goodput 及相对同配置 baseline | 单配置 throughput 比值；错误请求或错误 digest 仍计入 |

系统开销同时输出 CPU core-seconds/配额利用率、进程树 RSS/额外内存、GPU 显存归属、SSD/进程 I/O、四段迁移延迟、启动时间和采样器开销。任一 connector 无法暴露物理内部计数时写 `N/A` 和原因，不伪造为 0。

## 8. 风险与停止规则

1. 任何修改触及完整块协议、namespace、checksum、ref/protected、promotion 所有权或物理命中定义，立即升级为受保护边界审查。
2. 清理对象一旦发现活跃调用、离线压缩算法、AI披露或第三方许可证依赖，停止删除并先迁移合同；会静默降级的旧服务入口应明确拒绝而不是伪装保留能力。
3. 测试整理若减少状态分支或失败断言，回退该整理，不以文件数和测试数作为成功指标。
4. 原生门禁若需要修改 vLLM/LMCache 安装源码、全局杀进程或降低压力到不再触发目标路径，停止并报告。
5. connectivity-only 发现 request identity、LCP、digest 或资源归属错误时，禁止继续正式矩阵。
6. 文档只能陈述当前提交已验证事实；计划完成不等同于功能或性能完成。

## 9. 提交与交接策略

本轮不为零碎步骤频繁提交。建议形成两个有回溯价值的稳定点：

1. 仓库收敛、事实修复和测试分类完成，完整本地回归通过。
2. 服务级门禁实现并通过本地合同测试，原生最小验证结果另行形成证据提交。

最终 handoff 必须记录：执行范围、起止 commit、删除/迁移清单、行为变化、验证命令、原始工件、未完成项、风险和下一步。不得提交本地 `AGENTS.md`、`CLAUDE.md`、凭证或大型日志。

## 10. 执行清单

- [x] P0：形成详细计划和起始事实模型。
- [x] P1：清理确定无效内容并修复长期文档事实。
- [ ] P2：入口已经收敛；仍需完成AST模块边界自动检查。
- [ ] P3：分类和覆盖已经收敛；仍需完成高风险巨型模块的职责拆分。
- [x] P4：实现严格故障、并发、部分prefix和connectivity-only编排，并补齐诊断专用生产器、请求身份、逻辑位置和正常生命周期终态快照。
- [x] P5：完成聚焦、完整、静态和独立审计。
- [x] P6：完成原生 Linux 预期故障、并发恢复、部分prefix和锁定trace最小验证。
- [ ] P7：迁移压缩并退休 legacy 数据面。
- [ ] P8：执行最终测试就绪评审。
