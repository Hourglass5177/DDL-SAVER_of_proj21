# 仓库收尾、数据面补强与最终测试准入执行记录

日期：2026-07-24
执行分支：`gzy`
起始提交：`e46527a`
状态：本计划的仓库收尾和promotion错误闭环已完成；本文保留实施轨迹，不再是唯一当前计划。
动态状态见`docs/current-status.md`。策略/LRU配对合同已通过，但正式性能仍等待场景特有trace、
可解释物理分叉、最终候选合并资格和正式重复配对。

## 1. 目标和范围

本轮在不修改 vLLM 源码、不改变既有正确性与指标定义的前提下，完成仓库和数据层的工程
收尾。工作优先级固定为：

1. 修复架构边界、失败语义和状态一致性问题。
2. 消除可维护性风险和已知结构性性能短板。
3. 固化 SSD codec、legacy、LMCache 复用和策略接口边界。
4. 补齐最终数据层提交所需的最小功能资格。
5. 通过书面 Go/No-Go 评审后，才解冻最终系统性测试。

本计划不以删除代码行数、减少测试数量或立即取得跑分为目标。测试只在能够定位症结、
验证一批修改或阻止回归时执行，不用海量 smoke 或矩阵代替审查。

## 2. 当前基线和准确状态

| 阶段 | 当前状态 | 本轮动作 |
|---|---|---|
| P0 数据层正确性阻塞 | 已完成 | 受影响时才复验 |
| P1 确定性仓库清理 | 范围内完成 | 只清理后续确认的 legacy-only 内容 |
| P2 模块边界 | 本轮完成 | AST 导入边界和 LMCache 决策记录已落地 |
| P3 代码与测试治理 | 范围内完成 | native gate已安全拆分；高耦合trace/runner不作机械拆分 |
| P4 故障语义 | 范围内完成 | short-write、queue saturation原生门禁通过；真实crash保持unsupported |
| P5 本地回归 | 本轮完成 | promotion候选713项通过，静态/边界/hygiene通过 |
| P6 原生最小门禁 | 范围内完成 | 新增SSD故障、native-copy和强制MLT三级门禁通过；auto正确fallback |
| P7 codec 与 legacy 收敛 | 本轮完成 | identity codec和legacy整体退休已落地并通过总回归 |
| P8 最终测试准入 | No-Go | promotion同trace复验已通过；等待场景特有trace、策略物理分叉和最终候选合并资格 |

起始提交工作树干净。上一轮独立复核记录的本地完整集合为 `695 passed`；该数字只描述对应
提交，不作为后续提交自动继承的证据。

## 3. 长期不变量

- 唯一主数据面保持
  `OffloadingConnector -> SAVEROffloadingSpec -> SharedOffloadRegion -> manager -> SSD tier`。
- 完整块、namespace、checksum、staged all-or-nothing load、promotion/ref 和物理命中定义
  不因重构、压缩或测试便利而改变。
- SAVER 选择性复用 LMCache 的传输、布局和页锁定原语；SAVER 自主管理策略、三级事务、
  promotion、持久化和指标。LMCache CPU connector只作正式基线。
- 策略层只使用 `PolicySignals` / `SAVERDecision`，不直接修改 payload、索引、ref count
  或异步任务状态。
- 默认 codec 为 identity。任意压缩 codec 必须证明正确性、物理压缩比和联合收益后才可
  成为候选配置。
- 缺少安全服务级 hook 的故障保持 `unsupported/N/A`，不得伪造覆盖。
- 不降低 digest、external hit、restart、MLT 或正式指标门禁以换取通过。

## 4. 执行批次

### C0：事实和执行基线

1. 将本计划登记到 analysis 索引。
2. 修正 P2/P3/P6 过时的“已完成/待执行”描述。
3. 更新 canonical handoff，记录起点、已读材料、批次状态和恢复方法。
4. 明确 LMCache 的 make/buy/reuse 决策及第三方边界。

验收：README、analysis、progress、handoff 不互相矛盾；历史证据不冒充当前提交证据。

### C1：P2 模块边界自动化

新增 AST 级导入图检查，并纳入聚焦测试：

- `main` 不得依赖 legacy connector、旧 payload store、旧 catalog 或旧 storage manager。
- `shared-policy` 不得反向依赖 vLLM 或主数据面。
- 正式 runner 不得依赖 legacy；legacy 只能依赖共享合同。
- codec 正式接入前，离线 compression 不得被主路径隐式调用。
- generated/historical 模块不得被活跃源码导入。
- 例外使用小型 allowlist，并写明原因和移除条件。

验收：合成违规 import 可稳定失败；当前活跃模块通过；repository hygiene 与模块边界职责
分离。

### C2：P3 职责拆分

按纯编排职责拆分，不改变 CLI、JSON schema、trace SHA、指标或状态机：

1. `saver_bench.py`：模型/服务配置、进程与 mmap 所有权、请求回放、工件发布、结果验证。
2. `run_native_data_gates.py`：公共解析、fault、partial-prefix、shared-flight、connectivity。
3. `run_competition_metrics.py`：资格、goodput、容量、四指标和资源 scorecard。
4. `adaptive_trace.py`：内容/token、到达计划/manifest、coverage、bundle I/O。
5. 对应巨型测试按职责拆文件并合并重复 fixture，不减少反例断言。

`ssd_tier.py` 和 `manager.py` 的状态机在 codec 合同落地前冻结，不为了文件大小机械拆分。

验收：公开入口和工件合同不变；导入方向清晰；删除测试必须有被删实现或等价主路径覆盖。

### C3：P7A IdentityCodec 合同

新增完整逻辑块 codec 接口，至少包含：

- `codec_id`、`codec_version`、兼容性元数据。
- encode/decode 和 expected geometry 校验。
- logical/physical bytes、encode/decode 延迟和失败码。
- codec 身份进入 namespace 与 SSD header。
- checksum 覆盖编码后的物理 payload。
- decode、checksum 和 geometry 全部通过后才提交 CPU target。

identity 保持当前零拷贝行为；namespace schema变化安全失效可重算旧root，禁止新v1对象写入
缺少codec身份的v0 namespace。未知版本、非规范整数、尺寸不符、损坏和 decode 失败必须整块
fail-open重算，不得发布部分payload或正命中。变长codec不得硬塞进固定run slab，另行设计
有界segment/index。

验收：identity 兼容、run/restart、损坏、未知版本和尺寸不符均有聚焦合同测试。

### C4：P7C legacy 整体退休

先生成逐文件依赖和测试迁移清单，再一次性收敛：

- 保留共享策略、`Tier` 合同、native CPU/MLT 组件、workload 和指标组件。
- 删除或归档仅服务旧 connector/runtime/storage/payload 的实现和专属测试。
- 移除正式/诊断 CLI 的 `saver-v2-legacy` 活跃入口；历史通过 Git 与 progress 保存。
- 同步 README、design、reproduction、third-party 和 AI 使用披露。

若仍有未迁移不变量，整组 legacy 保持冻结，不执行“删一半”的中间态。

验收：AST 图不存在主路径到 legacy 的路径；仍有价值的失败合同已迁到主路径测试。

### C5：P4 剩余安全故障语义

按风险顺序处理：

1. short-write：循环写能够补齐；不可恢复短写不得 rename、index 或 resident。
2. queue saturation：runner-owned 有界 barrier 占用本 run 写队列；可重算 SSD backing
   resource-skipped，CPU 父任务成功，无伪 resident/store/hit。
3. crash/reconciliation：仅在可精确终止 runner 登记进程组时实现，分别覆盖 data sync、
   rename、index commit 前后，且每个 phase 使用独立 SSD root。

验收：正常、失败、重试、restart 和 telemetry 五个视角一致。若 crash hook 无法安全归属，
保留为明确缺口，不阻塞无 crash 能力声明的基础数据面准入。

### C6：结构性性能整改

不运行最终矩阵，只用一个 2048 和一个 4096 定点诊断检查：

- canonical prefix 级 backing/admission 是否重复计费或重复物理写。
- promotion/read 是否优先于后台 write。
- 在飞 job、待写字节、staging、CPU pool 和多 owner 是否有界。
- scheduler wait、D2H、SSD write/read、H2D 和 fail-open 成本。
- 低压力下写放大、队列尾延迟和默认路径数量级退化。

优先修改调度、批量化、去重、预算和所有权等结构问题，不用仅对单一环境有效的阈值掩盖
根因。每个定点同时记录绝对延迟、物理 I/O、外部命中和资源开销。

### C7：最终候选资格

代码冻结后集中执行：

1. 聚焦测试和静态检查。
2. 本地完整 `tests/test_saver`。
3. 独立 auditor 复核正常、失败、并发和指标反例。
4. 原生 Linux 最小 MLT `off/auto/on` 三模式资格。
5. 只重跑本轮源码实际触及的 restart/fault/concurrency/partial 门禁。
6. 一个相同缓存边界的 digest oracle 诊断。

已经通过且本轮代码未触及的重型门禁不重复。上述只作功能分类和结构性诊断，不形成性能
收益结论。

### C8：P8 Go/No-Go

只有以下条件全部满足，才解冻最终矩阵：

- P0/P1 数据层错误闭合，主路径和失败路径稳定。
- 模块边界、legacy、codec 和策略接口稳定。
- CPU、promotion、SSD 队列、待写字节、staging 和后台任务全部有界。
- 当前提交 MLT 分类明确，默认配置不启用已知显著慢于 fallback 的实现。
- 低压力 SLO/shift/recall 退化和跨数值路径 digest 差异已有根因或正确边界说明。
- SAVER、native、APC、LMCache 的四项指标和系统开销能直接输出数值或有原因的 `N/A`。
- 长期文档、交接和证据索引一致。

不满足任一项时结论为 No-Go，继续定点修复，不启动正式 goodput、容量搜索或完整消融。

## 5. 批量工作与验证策略

为减少重复运行和上下文消耗，本轮采用以下节奏：

1. 同一不变量的一组代码、测试和文档组成一个修改批次。
2. 编辑阶段只运行语法、静态检查和最窄的纯函数测试。
3. 一个批次完成后运行该模块聚焦测试；多个相互独立批次稳定后再运行完整单元回归。
4. 云端只在最终候选或必须验证真实生命周期时运行，不上传长日志到对话或 Git。
5. 云端结果先由脚本生成小型结构化摘要，主代理只读取摘要、失败 traceback 尾部和 manifest。
6. 同一失败在前提不变时最多重试两次；没有代码、环境或配置变化不重复运行。
7. 一次任务形成重大稳定检查点后再提交，不为零碎修改频繁提交。

## 6. 分工

| 责任 | 负责人 |
|---|---|
| 架构、模块边界、identity codec、数据面状态机、最终审计 | gzy / Codex |
| 驱逐、加载、预取和在线学习策略 | ljx；只通过稳定策略合同 |
| 在线压缩 codec、统计和可视化 | sql；在 identity 合同冻结后实施 |
| 最终材料、结论和 AI/第三方披露 | 三人共同审核 |

子 agent 只承担有界、文件所有权不重叠的阅读、实现或复核任务。涉及凭据、云端进程、
受保护状态机或最终结论，由主代理执行和整合。

## 7. 上下文恢复与交接

每完成 C0-C8 的一个关键节点，更新：

- 本文件的状态和已完成项。
- `handoff/gzy/` 中唯一的本轮 canonical handoff。
- 涉及长期合同的 design/reproduction/repository-layout。
- 形成稳定阶段成果时更新 `docs/progress/`，不复制大段实时日志。

恢复上下文时按顺序阅读本文件、canonical handoff、当前 `git status`/`git log` 和受影响
diff；禁止仅凭旧对话重复已经完成的测试或修改。

## 8. 明确暂缓

- 最终性能矩阵、正式 goodput、容量边界和完整策略/压缩消融。
- 推理栈升级、多 GPU/TP/PP 和大规模多模型扩展。
- 复制 LMCache 完整引擎或让其接管 SAVER 状态机。
- 机械删除测试、部分转换 legacy、降低 digest/物理命中门禁。
- codec 合同完成前把现有离线量化直接接入服务路径。

## 9. 2026-07-24 执行状态

截至当前工作树，C0-C6已完成范围内本地实现。C2完成native gate公共解析/fault判定拆分；
trace bundle候选因引入全局注册和间接循环依赖而主动撤销，高耦合模块不作机械拆分。
C5完成真实正字节partial short-write和queue-saturation本地合同；真实
crash/reconciliation因缺少可精确归属的进程级phase hook继续为`unsupported/N/A`。

C6已完成以下结构性修改：

- SSD执行器全局优先前台load，并以有界load burst防止write永久饥饿。
- request进入时立即登记前台活跃状态，不再等完整OffloadKey出现。
- request初始化异常回滚本次活跃登记，避免永久压制后台backing。
- policy SSD成本使用worker完成时间，不混入scheduler迟轮询。
- repeated rejected sticky tail只评估新owner扩展出的窗口。
- deferred backing按经过预期KV group数校验的逻辑块提交，不跨step物理字节预算拆组。
- reserve target按SSD物理block容量收敛；每个CPU高压episode具有不退款的非紧急写credit，
  无净收益时停止继续轮换写。
- codec header使用严格JSON整数，identity-v1 namespace不与v0 root混写。
- 模块边界守卫禁止主路径和正式runner隐式接入离线compression。
- 旧`.pt` payload扫描及其零值伪指标从当前runner和报告schema删除。

已完成聚焦与首次完整验证：

```text
fault/SSD/runner/native-gate batch: 268 passed
policy structural batch: 66 passed
combined closeout batch before auditor fixes: 346 passed
full local suite before auditor fixes: 654 passed
auditor-fix focused batch: 363 passed
request/profile rollback focused batch: 69 passed
final local suite after auditor fixes: 667 passed
trace request attribution and replay dispatch fixes: 679 passed
module boundaries / repository hygiene / compileall / diff-check: passed
```

独立auditor发现的active request泄漏、namespace混写、边界方向、partial-write、codec严格性
和旧指标残留均已修复。请求启动失败时，本次新增的active owner与recompute profile会共同
回滚，而既有同ID状态保持；独立auditor已复验通过。C7的本地资格和新增SSD故障原生门禁
已完成。MLT三模式首次1 GiB运行的目标key均在recovery前被容量LRU淘汰；事件级证据已经
排除MLT、key、payload和promotion状态机共同失败。2 GiB固定工作集复验中，`off`完成
native-copy三级roundtrip，`on`在XFS SSD root完成MLT双向三级roundtrip，`auto`因启动性能
比值1.527高于1.25阈值而正确fallback native。一次`on`根盘运行受云端overlay物理ENOSPC
污染，保留为失败证据而未计入通过。

C7功能资格已经关闭。C6首次2048诊断已执行，但因dispatch lag超过250 ms和正式runner
错误构造trace请求前缀而无效；后者已按外部trace ID与vLLM锚定completion包络完成
fail-closed修复，并在提交`4b712c1`的原生2048点确认268个事件成功归入phase。该点的
SAVER与native仍同时因dispatch lag无效：锁定Poisson trace的最小相邻间隔即使降到
0.25 RPS也只有82.1 ms，而单请求E2E p99约为1.0至1.2 s，单并发客户端必然在burst处排队。
代码复核确认replay先等待planned arrival再等待semaphore，dispatch lag会正确包含客户端
排队；门禁校验scaled offsets但不要求单并发。已为该顺序补回归测试，并用同一v1 trace、
0.5 RPS、有界client concurrency 4和不变的250 ms门禁完成2048与4096 diagnostic。两点
均通过，2048基本持平；4096 TTFT mean约高3.6%、p95约高10.9%，但E2E和吞吐持平。它们
不能冒充v2 connectivity或性能结论，尾延迟需在可信配对中跟踪，但当前没有未解释的
数量级退化。

短定点完成后曾将C8更新为条件Go，并只解冻一次当前提交的锁定v2 low-pressure
connectivity。该点480/480正确且完成SSD三级链，但promotion reservation queue p95约
30.004 s，13次等待约30秒后才fail-open；learn/shift/recall TTFT p95约29.3/29.3/25.7 s。
SSD load与CPU→GPU p99仅约135/10.9 ms，证明瓶颈是CPU allocation/owner竞争等待，而不是
物理I/O。C8因此恢复No-Go：先将竞争路径改为基于本次观测promotion成本与竞争数的有界
fail-open，再做单点复验；最终matrix、goodput、容量、消融和比赛结论继续冻结。证据、
manifest和限制见
`docs/analysis/2026-07-24-native-closeout-qualification.md`和
`handoff/gzy/2026-07-24-repository-closeout.md`。

当前候选已完成该结构修复：reserve前队列保存稳定wait state，只有FIFO队首可以竞争；
缺成本或预测等待不优于重算时立即fail-open，否则使用不可续期的绝对成本deadline，并以
1秒硬上限和64 waiter限制兜底；策略load决定在一个queue residence内sticky一次。
原30秒`promotion_stall_timeout_s`不再参与reserve前等待，只保留为active-I/O无进展
watchdog。queue reason transition与每请求唯一终态延迟已拆分，reserve前/后的fallback也
分开计数。ready-prefix fallback还通过正式`prepare_read`生命周期一次性pin住连续完整
CPU前缀，GPU `prepare_load`取得常规引用后释放，消除了淘汰窗口和逐块前缀重扫。
结构修复形成时本地完整回归为713项；后续同一失败场景的最小原生复验结果见下一节。

### 9.1 原生复验与配对收尾

同一锁定v2 low-pressure trace的最小原生复验已经完成：480/480、零错误、exact arrival
通过，最大dispatch lag 2.392 ms，promotion queue p95/p99/max为
1.198/1.901/1.996 ms；demote/promote为342/561，physical external-hit为9680 tokens。
57次plan reservation全部释放，reserve后I/O stall为0。固定约30秒等待问题已在原复现场景
闭合，不再重复运行该点。

提交`c0c57ce`建立了同SAVER数据面的在线策略/LRU配对入口，并在相同锁定trace上完成首次
原生connectivity配对。两点都通过请求、arrival和clean commit门禁，本次观测的SLO成功率
均为1.0且都有物理恢复；在线策略有281次在线权重更新，LRU为0，但两者物理迁移、命中和
goodput基本相同。当前connectivity的`passed`不以SLO、物理恢复或LRU零学习事件为硬门禁，
正式配对前仍须独立审计这些条件。该点明确不具备性能声明资格。

因此本计划的仓库收尾与promotion错误闭环已经完成。后续任务转为：

1. 重构开发trace的场景特有复用机制和受控working-set压力；
2. 用少量定点确认策略动作会形成可解释的物理结果差异；
3. 只有上述条件成立，才执行顺序平衡、多seed和SLO边界的正式策略/LRU配对；
4. 跨connector最终矩阵、容量和完整消融在此之前继续冻结。

详细证据见`docs/analysis/2026-07-24-promotion-native-and-policy-pair.md`，当前执行状态见
`handoff/gzy/2026-07-24-repository-closeout.md`。
