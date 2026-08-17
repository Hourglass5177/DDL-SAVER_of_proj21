# DDL-SAVER 当前状态（2026-08-17）

本页记录当前 checkout 已实现的合同、本地检查和用于下一步决策的阶段性云端证据；单点诊断不写成正式收益。

## 当前收尾阶段（2026-08-17）

- 已完成且不重做：8+2 workload/trace 主体、双专家 `LRU + reuse_prefix`、连续前缀反馈、增长链
  store admission 修复，以及本机全仓 `682 passed` 后的相关聚焦回归。
- 当前唯一任务：在两台 RTX 5090D 上用 400-request 候选规模验证 Shared-prefix Fan-out 与
  Multi-turn RAG；该规模只用于策略正确性和收益筛选，不进入正式报告。
- 两台新云机的首次启动均在请求执行前被 FlashInfer sampler 拒绝。根因是系统 CUDA 12.8 与
  Blackwell sampler JIT 的版本组合，attention 后端本身正常；后续运行统一关闭 FlashInfer sampler，
  保持 FlashAttention，不升级依赖。
- 队友抢占工作已按当前架构适配：保留请求级 victim-set 规划、真实 scheduler hook 与 active-KV
  单请求 streaming，并让抢占优先选择拥有更多连续 CPU-ready KV 前缀的候选。正式矩阵仍只有
  `lru` 和 `regret2_two`；`regret2_preemption` 仅用于抢占密集场景的单变量候选验证。
- 下一步：同步当前代码与锁定 vLLM patch，重新并行运行上述两个候选点；随后只选择一个抢占密集
  场景对比 `regret2_two` 与 `regret2_preemption`。没有固定点收益则不扩矩阵。
- 停止条件：输出或物理恢复不正确立即停止；候选点连续物理复用仍显著低于冻结 LRU 时回到双专家
  动作/反馈根因；抢占候选不能改善抢断或主要指标时保留原 `sql` 策略并停止该方向。

## 已实现

- `business_*.py` 已注册 8 个业务场景、2 个退化护栏；active-KV 明确为独立 +1 赛道，不进入 business matrix。
- 每个 tier profile 有 10 点 `working_set_blocks` 容量轴，覆盖 GPU、GPU+CPU、GPU+CPU+SSD 边界的
  before/at/after 与 overflow。
- `trace_request_count=160` 仅用于 smoke；`>=800` 才标记 `reportable`。正式 scorecard 只接受 reportable
  workload。
- `lru`、`regret2_two` 由唯一 arm registry 定义；`native_profile` 提供公共 runtime profile，
  `native_runner` 不接受自由 policy、容量或 server 参数。
- `expected_recovery_cost` 保留为未注册的实验实现；ERC、`scan_lru2` 与 `scan_lru2_frontier` 均未达到正式候选
  条件，当前不存在第三正式 arm。新的第三专家只有在代表场景证明动作独立性和净收益后才重新注册。
- 旧 `chain`、offline replay、competition runner 已废弃并从活跃实现删除；历史只保留在 Git。
- `run_business_benchmark.py` 是唯一 8+2 matrix driver：按场景、10 点和两臂生成 plan，学习臂依赖同点 LRU，
  结果完成后生成 `scorecard.json`。
- native 输入以 bytes 稳定读取并持久化到 `inputs/`；全部 request terminal 之后，还必须出现
  `native_run_quiescent`，且 active/transfer/tier pending/primary inflight/promotion 全为零，才冻结 `events/`；
  probe/isolation 使用隔离的 runtime event namespace。
- `process_start` 记录实际 Python、SAVER repo/module、vLLM module path、role/rank/world size 与 PID。
  `resource-samples.jsonl` 是必需原始工件，scorecard 从
  输入 requests、输出 requests、formal events 和 resource samples 重算 throughput、physical、外部 KV latency
  与 resources。
- patched vLLM 将 manager 的 CPU/SSD/promotion/ref 后台工作计入 scheduler unfinished 状态，最后一个请求后继续
  零请求 drain step；最后 completion 的 one-shot latch 保证至少再推进一次完整 manager drain。quiescence
  reducer 对五项状态只接受精确整数零。scheduler 和 profile 规定的每个 worker rank 分别上报实际模块路径；
  rank 缺失、重复 PID 或 world size 不一致时结果不合格。
- matrix plan v3 直接绑定场景、容量点、arm、commit/dirty、模型、vLLM、逻辑块字节和公共 tier 资源；resume
  直接比较这些字段和完成状态，不使用内容摘要或内容封存。scorecard 还要求同一容量轴共享同一公共 profile。
- `ssd_bytes_to_use` 表示可用 KV payload；SSD tier 在已知物理 block 和 KV-group 数后，为每个 run-slab 槽补足
  60-byte 元数据空间，避免登记 224 个逻辑块却实际只有 223 个槽，并自然覆盖多 KV-group 模型。
- scorecard 每个场景固定输出五个指标组：跨请求有效上下文容量、连续物理复用率、总 token 吞吐、外部 KV 访问
  延迟、资源使用；不跨场景平均。
- 外部 CPU/SSD→GPU 完成事件显式记录 `prefill_scope=initial|post_preemption`。该身份直接来自 vLLM
  `Request.prefill_stats` 与 `num_preemptions` 生命周期，并沿 lookup、promotion scan/plan、load attribution 和
  reducer 传递；只有未发生抢占的首次 prefill 参与跨请求物理前缀归因。抢占后的请求内恢复仍纳入外部访问延迟
  和严格 KV-group 校验，但不冒充跨请求命中，也不会因与首次位置重叠而误判整次运行无效。
- 锁定 vLLM patch 只在 `num_preemptions == 0` 时写入首次 `PrefillStats`，避免首输出前发生抢占时，恢复阶段的
  GPU-local/external cache 数覆盖 API 初始统计并换一种来源身份进入跨请求物理复用率。
- load 的逻辑位置以 vLLM 当前 lookup batch 逐键提供的 offset 为权威来源，与 promotion 的 CPU/SSD 来源归因
  解耦。只有全部 loaded key 都有无冲突的验证位置时才授予 `full_prefix`；位置缺失、重复冲突或不完整 batch
  均降为 `load_batch_only`。这同时覆盖多 KV-group、异步 pending→ready 重试和逆序 lookup，promotion scan/plan
  不得用派生顺序覆盖上游位置。
- Regret2 正式主线只包含 LRU 与 reuse-prefix 两个专家；相对 LRU 的 paired advantage、完整反馈事务和三级
  last-copy 放置继续保留。第三专家 shadow lane 与 ERC paired budget 仍是实验能力，不进入正式矩阵。

## 本地检查

2026-08-15 在 `proj21-vllm` 环境完成 Release 全仓复核：`662 passed, 20 warnings`（12:04）。受影响文件 Ruff、
`compileall` 和 `git diff --check` 通过；违规的内容摘要与内容封存实现已从 `src/experiments/tests` 删除。
随后针对 SSD 精确容量与 matrix 恢复绑定完成 `61 passed, 20 warnings` 的定向复核；首次 prefill 与抢占恢复
归因修复完成 `166 passed, 2 warnings` 的定向复核，并完成 Release 全仓 `670 passed, 20 warnings` 复核。
lookup batch 权威位置修复及独立审计后，相关生命周期、prefix closure、scorecard 与 runner 回归完成
`136 passed, 2 warnings`，并完成 Release 全仓 `675 passed, 20 warnings` 复核；受影响文件 Ruff、
`compileall` 与 `git diff --check` 通过。
三专家 fallback 等价性与分层仲裁修复完成 `159 passed, 2 warnings` 的核心回归，并完成 Release 全仓
`681 passed, 20 warnings` 复核。
抢占恢复初始统计修复及一次独立只读审计后，connector、active-KV、native reducer 与 runner bridge 完成
`134 passed, 20 warnings` 的聚焦回归；锁定 patch 可从当前 vLLM 环境完整反向校验。
测试通过不等于云端性能收益，只有完整 8+2 scorecard 产生后才可讨论五指标结论：

```bash
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

## 当前唯一任务

已完成且不重做：本地 8+2 workload/matrix 重构、v2 排空修复、GPU 有界第三专家接入、摘要/内容封存体系删除和
Release 全仓复核。云端独立目录的首个 160-request LongDoc/LRU smoke 已闭合：160/160 请求成功，连续物理复用
`29376/29376=100%`，总 token 吞吐 `1640.86 token/s`，外部 KV 访问延迟
`1681.42 us/physical-key-block`；实际 cache geometry 为 GPU/CPU/SSD=`160/192/224`，event barrier、quiescence、
输出资格、tier pressure 与资源采样均有效。该点 WSS=144，属于低压正确性 smoke，不能用于性能收益结论。
800-request、WSS=576 的原生诊断进一步发现两个测量合同缺口：vLLM API 的 `cached_tokens` 只覆盖首次
scheduled prefill，而后续抢占恢复仍会产生合法 external-load；此外一个首次 CPU 恢复 batch 因 promotion 临时
状态丢失而退回不可信的 `prepare_key_order`。当前实现分别用显式 prefill 生命周期和逐键验证的 lookup batch
位置闭合；独立审计发现并阻断了 promotion 派生位置覆盖权威位置的问题，逆序、冲突、异步重试和 promotion-plan
路径均已加入回归。旧运行仅保留作根因证据，不进入正式结论。下一步是在新事件合同上重跑该三臂代表点，再根据
真实 ERC 漏斗决定策略单变量优化与正式 8+2 容量轴执行顺序。第三专家收益在合格三臂云端结果产生前保持
“尚未证实”。

新事件合同上的 LongDoc/WSS=576/n800 三臂固定点已全部通过 correctness、physical、tier pressure、output 与
resource 资格。该单点同时暴露策略回归：连续物理复用率 LRU/二专家/三专家分别为
`67.96%/66.79%/60.05%`，三专家仅有 32/1953 个 ERC opportunity 合格、3 次被选且都在 CPU；GPU 的 1814 次
机会被 source guard 拦截。根因不是“第三专家反馈无效”，而是三专家 arm 在 ERC 缺席时仍用 v3 更新基础专家，
并且可选 roster 暴露会扰动基础平滑轮转。当前 checkout 已修复这两项语义，下一步必须在全新结果根重跑同一
三臂点；单个 WSS 点不构成跨请求有效上下文扩展倍数，容量倍数仍只由每场景完整 10 点轴确定。

分层仲裁修复后的首个新结果根中，LRU 已合格，但二专家因一个首输出前抢占恢复 batch 被误标为 initial 而触发
`initial_external_position_exceeds_api_cached_tokens`，driver 按正确性底线在三专家前停止。根因现已闭合：
connector 与锁定 vLLM patch 同时区分首次 prefill 和抢占恢复。该失败根只保留作证据，不静默重试；下一步在新
commit、新结果根运行同一固定点三臂，确认计量资格和策略修复效果。

commit `686cb71` 的云端等价提交在全新根完成 LongDoc/WSS=576/n800 三臂，三臂均合格。连续物理复用率
LRU/二专家/三专家为 `67.78%/60.44%/62.89%`；三专家相对二专家提高 `4.05%`。外部 KV 块加权访问延迟为
`597.1/934.4/869.6 us`，三专家相对二专家降低 `6.94%`。总 token 吞吐为
`6139.84/6138.99/6046.01 token/s`，三专家相对二专家降低 `1.51%`；mean TTFT 为
`191.2/477.2/1399.2 ms`。该点证明第三专家已把反馈优势部分转化为命中和恢复成本收益，但仍低于 LRU，且
延迟 guardrail 不合格，不能扩展完整容量轴。

三专家仅选择 ERC 5 次、精确 GPU 应用 1 次，却写入 1,975 条逐机会和 23,645 条逐候选 prefix-shadow 事件；
CPU time 相对二专家增加 `14.9%`，process write bytes 增加 `53.7%`。当前唯一任务是把这些不参与动作的逐条
遥测改为已有 quiescence 事件中的紧凑累计摘要，保持 selection/application 严格等价，然后只重复一次该固定点
判断 TTFT 与吞吐回归中有多少来自热路径记账。单点 WSS 仍不构成有效上下文扩展倍数。

commit `f103343`（云端等价 `86a055a`）已完成上述遥测改革：删除逐候选/逐机会 JSONL，prefix/ERC 只在最终
quiescence 输出紧凑摘要；170 项本地与云端聚焦回归及独立审计通过。唯一三专家 Candidate 重复的连续物理复用
升至 `66.87%`，但总吞吐降至 `5717.78 token/s`、mean TTFT 升至 `3370.2 ms`，mean dispatch lag 为
`1251.2 ms`，因此延迟/吞吐 guardrail 不合格。该 run 的 ERC 实际选择为 0，不能把命中提升归因于第三专家。

动作统计表明真正结构瓶颈在 Regret2 的持续探索：二专家/旧三专家/最新三专家的学习选择分别为
`333/205/123` 次；干预越少，命中越接近 LRU。下一步不再优化遥测，也不扩容量轴，而是在已有反事实完整反馈上
加入相对 LRU 的保守接管：替代专家只有形成可信累计优势时才偏离 LRU，漂移后仍能通过衰减反馈重新接管。先用
动作固定测试证明无优势时退回 LRU、有优势时仍可选择 reuse/ERC，再跑同一 LongDoc 固定点。

当前 checkout 已实现 Paired LRU Advantage：每个 tier 只从 LRU 与替代专家共同参与的 clean 反事实事件累计
`loss_lru-loss_expert`，每个 clean request 最多衰减更新一次；reuse 的累计优势严格超过一个完整动作损失单位
`1` 才接管，ERC 还必须严格优于当前基础选择。ERC 缺席时不衰减其预算，reset 恢复 reuse=`0`、ERC=`-prior`；
正式 roster 重排及无 LRU sparse subset 仍按专家名保持等价，legacy/custom roster 保持原行为。旧的冷启动强制
轮转测试已改为先保持 LRU、再注入已学习预算验证 planner/application 闭合，不再为落后探索语义做兼容。

核心反馈、在线 ERC 与应用闭合测试为 `152 passed, 2 warnings`；改动前的同轮 Release 全仓为
`682 passed, 20 warnings`。独立审计发现并闭合了无 LRU sparse subset 使用 roster 数组索引打破平局的问题；
审计其余结论无实质缺陷。下一步只运行修复后的聚焦测试和静态检查，随后提交、同步云端并在冻结输入上依次跑
新的二专家和三专家；LRU 直接继承 `67.78%`、`6139.84 token/s`、mean TTFT `191.2 ms` 的合格结果。

Paired-LRU 首版在云端等价 commit `72346f7` 完成同一冻结点。新二专家合格：连续物理复用
`407488/625536=65.14%`，相对旧二专家 `60.44%` 明显恢复；吞吐 `6098.85 token/s`，mean TTFT
`652.3 ms`，mean dispatch lag `9.3 ms`。131 次学习选择中只有 10 次 CPU reuse，其余为 LRU。新三专家也通过
正确性资格，但连续物理复用降至 `59.84%`、吞吐 `6056.49 token/s`、mean TTFT `1118.0 ms`；ERC 的
1,868 次机会中 25 次 eligible、实际选择仍为 0。三专家同样只有 10 次 CPU reuse，却出现在不同请求时序。

根因已沿损失归因闭合：三方 action 的 active loss 为 `physical_hit_cost_v3`，二方 action 为
`recovery_cost_v2`，首版却把两者写入同一个 reuse-vs-LRU 预算；ERC-only candidate 还会让无关的 base 预算做
零增量衰减。当前唯一修复是把层级仲裁拆成三条同语义 paired 预算：reuse-vs-LRU 使用 v2（含三方 action 的
v2 shadow），ERC-vs-LRU 和 ERC-vs-reuse 使用 v3；先选 base，再只用 ERC 相对当前 base 的预算判断接管。
修复后继承 LRU 与新二专家，只重跑三专家；若 ERC 仍未选择而三专家 physical 仍低于新二专家 `65.14%`，停止
并定位第三候选的非选择时序影响，不调 prior、不扩容量轴。

三通道实现及一次独立审计已完成。审计另外发现并闭合两处允许路径缺陷：任意 v3 action 都生成 base-v2 shadow，
所以 two-v3 不会冻结；three-v2 的 ERC pair 使用该 action 自身的 active v2，仍保持同语义比较。sparse subset 只有
pair 两端都实际提交计划时才允许更新，不再把缺席专家的零值当作损失。摘要已直接改名为
`paired_advantage_*` 与 `feedback_tiers`，不保留误导兼容别名。核心反馈、三专家在线规划与应用闭合测试为
`159 passed, 2 warnings`，Ruff、compileall、diff-check、受保护文件和禁用内容扫描通过。下一步提交、同步云端并
仅重跑三专家固定点。

云端等价 commit `e54d6e4` 的三专家固定点完成 800/800 请求，但 runner 因 output qualification 不合格返回
非零，不能进入正式结论。诊断值为：连续物理复用 `405600/625536=64.84%`，已经从跨语义修复前的 `59.84%`
恢复到接近新二专家 `65.14%`；吞吐 `5773.45 token/s`、mean TTFT `3209.1 ms`、mean dispatch lag
`1493.1 ms`。ERC 1,971 次机会中 27 次 eligible、实际选择仍为 0；1,861 次被 source guard 拦截。135 次学习
选择中 13 次 CPU reuse。当前 output 合同声明目标请求 727，但结果实际比较请求 170，且 cold-prime 与 GPU
reference 一致、与 measured target 不一致；先审计测量目标错位，不把该失败静默归因于策略。

跨语义反馈污染已基本闭合，新的唯一性能瓶颈是：第三专家为了最终不可用的 ERC 候选在 scheduler 热路径执行了
近两千次 readiness/fallback/risk 规划，造成显著排队并改变 base 动作时序。下一步并行闭合 output qualification
目标错位和 ERC 热路径调用链，再选择最小结构改革；不重跑当前 commit，不扩容量轴。

output qualification 目标错位已确认为基准测量漏洞：预注册目标 727 未观察到物理复用后，runner 曾静默改测首个
可用目标 170。现在预注册目标未观察到时直接返回 `probe_source_target_not_observed`，不再替换目标；资格汇总还会
独立拒绝 probe run 与合同目标 ID 不一致。未预注册目标的通用探针仍可动态选择。相关 70 项 runner bridge 回归
通过。`e54d6e4` 的输出失败因此仅是无效测量证据，其性能诊断仍不晋级；下一步单独削减 ERC planner 热路径。

ERC planner 热路径已改为优势感知的稀疏影子采样：第三专家尚未具备 paired advantage 接管资格时，按 tier 在首个
及每第 16 个机会运行完整 planner；一旦其严格越过当前 base 的接管阈值，立即恢复逐机会规划。LRU/reuse 的基础
计划、反馈与动作不节流。新增摘要区分真实 planner invocation、shadow sample、takeover deferred 和 eligibility
evaluation。独立审计确认选择阈值、tier、cache/reset 与反馈推进均无实质缺陷，并发现 deferred 曾被误记为
`plan_unavailable`；现已改成独立原因，且不污染已评估计划的 available/strict-new 统计。相关 198 项回归通过。
最终全仓复跑为 `699 passed, 20 warnings`。下一步提交并同步云端，仅重跑同一三专家固定点验证 planner 节点、
dispatch、吞吐与输出资格。

云端等价 commit `ef11403` 的冻结三专家固定点完成。热路径目标达成：完整 planner invocation 为 6，frontier
nodes `199`，较上一版 `3407` 降 `94.2%`；mean dispatch lag 从 `1493.1` 降至 `488.9 ms`，吞吐从
`5773.45` 升至 `5891.36 token/s`。但该候选不晋级：连续物理复用从 `64.84%` 降至 `58.46%`，mean TTFT
仍为 `3050.9 ms`，且预注册目标 727 确实未观察到复用，output qualification 按新合同正确失败。ERC 的 1,862
次机会中 1,774 次 source-guard、82 次 takeover-deferred、6 次实际评估、2 次 eligible、0 次选择。

相对冻结二专家，三专家仍出现基础动作闭合差异：二专家/当前三专家 selection 为 `131/74`，applied 为 `60/47`；
外部 CPU/SSD 恢复块为 `4416/6798` 对 `2926/5668`。因此剩余根因不是 planner 扫描量，而是第三 roster 的稀疏
两计划事务、反馈/应用闭合或并发时序仍影响基础动作。下一步只做该调用链的单变量根因审计，不重复 run、不扩矩阵。

进一步定位显示 physical gap 几乎完全等于 external promotion gap：二专家比当前三专家多完成 2,620 个外部恢复
块，即 41,920 tokens；总 physical 差为 41,792 tokens，GPU-local 反而由三专家多 8 blocks。首次 cached-token
分叉已发生在 warmup request 34，此时客户端 dispatch lag 仍低于 1 ms，说明后期 backlog 是放大结果而非首因。
根因是三专家从 request 0 起在每次 resident publish/refresh/touch 上持续维护第三个 online-recovery heap，仅服务于
最终 6 次 planner 读取；真实 access 还会同时 refresh 与 touch，使万级热路径发生额外 priority 聚合和 heap 更新。

当前 checkout 已删除常驻 online-recovery heap、启用开关和摘要兼容字段。online plan/frontier 仅在稀疏 planner
admission 时按需读取 complete resident groups，保持原 priority、exact units，并严格保持“先取 bounded Q、再 legal
过滤”的动作空间。246 项 resident/online/feedback/manager/metrics 聚焦回归及最终全仓 `700 passed, 20 warnings`
通过。该单变量不修 shadow plan 进入 live transaction 的次级语义泄漏；若冻结点 external gap 不恢复，下一步才
隔离该事务，不同时改两项。

云端等价 commit `e5d73df` 的单变量固定点确认常驻 heap 是主因。连续物理复用从 `58.46%` 恢复至 `64.63%`，
相对冻结二专家 `65.14%` 仅低 `0.79%`；external recovery 从 8,594 恢复至 11,519 blocks，已超过二专家
11,214 blocks；吞吐升至 `6134.20 token/s`，相对二专家高 `0.58%`；mean dispatch lag 从 `488.9` 降至
`24.1 ms`。首次 cached-token 分叉由 warmup request 34 后移至 51，符合可证伪预测。

该候选仍不晋级：mean TTFT `864.6 ms`，相对二专家 `652.3 ms` 高 `32.5%`；外部块分布为 CPU/SSD
`2330/9189`，较二专家 `4416/6798` 明显更深；预注册目标 727 仍未复用，output qualification 正确失败。ERC
1,955 次机会中仅 7 次实际评估、1 次 eligible、0 次选择。下一唯一根因是该 eligible shadow plan 仍进入 live
Regret2 三计划事务并参与 candidate attribution/supersession；先隔离 shadow feedback 与 live base action，再重复
固定点，不再调整 cadence 或 frontier。

当前工作树已实现 ERC shadow/live 双通道：阈值前 live 始终只提交 LRU/reuse 两计划，稀疏三计划样本使用独立
action、candidate index 与 event lane，但共享同一个 exact-applied 动作。shadow clean feedback 只更新
ERC-vs-LRU/ERC-vs-reuse paired budget，不更新 live score、选择计数、base budget 和常规归因统计。主线审计先
补上完整 base-plan 等价校验和 experts-agree shadow-only 闭合；独立审计随后发现两处 P1：provisional shadow event
会整批阻塞同请求的 live feedback，且共享 pending capacity 可让 shadow-only 样本淘汰 live action；另有 shadow
污染 live applied/published/feedback-delay 的 P2。三项均已改为 lane 独立提交、独立有界容量和独立序列/统计；
shadow 容量不足仅丢弃样本。新增 committed-live/provisional-shadow 交错与容量 1 压力回归；独立复核确认三项
缺陷闭合且 live feedback delay 与二专家等价，最终全仓为 `709 passed, 20 warnings`。下一步提交、同步云端，
只重复同一 LongDoc/WSS=576/n800 三专家固定点。

云端等价 commit `7906c39` 的双通道固定点完成并首次通过新 output 合同：800/800 请求成功，目标 727 实际从
SSD promotion 恢复 1,152 tokens，输出与 reference 一致。但性能不晋级：连续物理复用
`396176/625536=63.33%`，吞吐 `6026.10 token/s`，mean TTFT `1623.9 ms`，mean dispatch lag `81.0 ms`；
相对冻结二专家分别为 `-1.81` 个百分点、`-1.19%`、`+149.0%` 和 `+771.9%`。ERC 2,020 次机会中只规划
7 次、2 次 eligible、0 次选择/应用，因此退化不能归因于第三专家接管。

事件时序显示最早真实动作分叉在 request 41、恢复分叉在 request 54、大规模 dispatch backlog 到 request 80
才出现。prefix-closure shadow 是从 request 0 起的最大三专家专属观察路径，因此做了唯一一次正式 arm `shadow→off`
消融；新 manifest 已重新物化并确认 requests/events 与冻结输入逐字一致。云端等价 commit `da09cee` 仍通过
800/800 与目标 727 output 资格，但 physical 降至 `378096/625536=60.44%`，吞吐 `6027.26 token/s`，mean
TTFT `1826.7 ms`，mean dispatch lag `128.2 ms`。虽然 CPU time 从 `311.6s` 降至 `302.6s`、写盘从
`3.709GB` 降至 `3.366GB`，主指标全部未恢复，故该候选已撤回，正式 arm 保持 prefix-closure shadow。

下一根因路径转向 base action 与 promotion/recovery 事务：prefix-off run 的 selection/applied 为 `200/65`，
双通道为 `134/53`，冻结二专家为 `131/60`，而两次三专家均为 ERC `0 selected/0 applied`。先对账最早基础动作、
CPU reserve failure、promotion flight 和 source-slot 闭合，不扩容量矩阵、不调 prior。

对账确认 applied 差不是 token 漏 close，而是 req42 source-slot 先 pin CPU victims，使 req41 的 LRU/reuse
baseline 同时不可构造。为验证“仅一个 baseline 合法时确定性执行”的鲁棒性候选，云端等价 commit `64386be`
运行同一固定点；聚合计数实际只有 CPU `zero=11322、two=109` 和 SSD `two=7`，single-LRU/reuse 均为 0，
证明候选没有命中真实路径。该 run 正式 scored physical 为 `354960/625536=56.74%`，吞吐
`5140.58 token/s`，mean TTFT `5143.7 ms`，mean dispatch lag `10781.8 ms`，目标 727 output qualification
也失败；ERC 仍为 `0 selected/0 applied`。候选已撤回，不保留无实际命中的接口和测试复杂化。

当前结论不是否定在线学习，而是停止继续修补现有 `expected_recovery_cost` 在线第三专家：经过 feedback 语义、
常驻 heap、planner cadence、shadow/live 隔离、prefix-closure 消融和 baseline legality 六条根因路径后，它在该
固定点始终没有实际选择，却持续让三专家 arm 低于冻结二专家。下一阶段以 `regret2_two` 为稳定学习基线，先设计
一个动作可用率高、信号独立、无需重 planner/source maturity 的替换专家；当前 ERC 保留为实验实现但不晋级，
不再围绕它追加 fixed-point 补丁。

替换专家冲刺书面 Go：首个候选为 `scan_lru2`，目标是用倒数第二次真实访问时刻识别并优先淘汰 one-shot 扫描
内容。它只从已成功构造的 LRU/reuse 完整计划并集生成等释放单位的第三计划；GPU 继续服从原生 victim window
和 copied/unique last-copy 分区，CPU/SSD 不新增常驻队列，不依赖 fallback、source maturity 或恢复 planner。
先完成动作合同与 shadow 隔离测试，再在冻结 LongDoc/WSS=576/n800 输入上做一次诊断 run；只有第三计划覆盖
不少于 95% 的二专家可决策 action、strict-new 动作不少于 5%，且 live base 动作在接管前等价，才升级为一次
正式固定点。正式点以冻结二专家 `65.14%` 连续物理复用为 baseline，最小继续收益为 `+1.0` 个百分点，吞吐
退化不超过 3%，mean TTFT 退化不超过 20%，并须通过输出资格；任一动作前提失败即停止该专家，不调参数、不
追加矩阵。固定点通过后才在 8 个业务场景中选择 LongDoc、RAG、Agent 各一个代表点做泛化验证；当前不运行
完整容量轴。

当前 checkout 已完成 `scan_lru2` 代码接入与一次主审。每个 physical member 只新增
`previous_access_step`；CPU/SSD 只排序已生成的两个基础计划并集，GPU 只排序原生 ≤64 victim window 且保持
copied/unique 配额。主审删除了针对架构外可变 group size 的子集和规划，并关闭正式 arm 中与该专家无关的
prefix-closure shadow，避免额外状态分配和 A/B 混杂。聚焦策略、反馈、arm 与 runner 回归为
`210 passed, 2 warnings`，Ruff、compileall、diff-check、受保护文件及禁用内容扫描通过。下一步提交并同步
云端，只运行书面 Go 规定的冻结诊断点。

云端冻结诊断已完成 800/800 请求，但 `scan_lru2` v1 按预注册动作阈值停止：CPU/GPU/SSD 的第三计划总覆盖
`166/166=100%`，strict-new 仅 `1/166=0.60%`，其中 GPU 为 `0/148`，实际选择为 0。根因是第三计划只重排
LRU/reuse 已选计划并集；真实 GPU action 中两个基础计划几乎同集，排序信号没有生成独立 victim set 的空间。
该 run 吞吐 `6003.65 token/s`，mean TTFT `2587.6 ms`，但预注册目标未复用、output qualification 失败，
scored physical 因 selected request 缺失而无效，不能作为收益。可再生的 528 MB SSD slab 已删除，失败结果、
events、requests、资源采样和日志保留。

下一结构候选为 `scan_lru2_frontier`，不是对 v1 调参：GPU 在完整原生 ≤64 victim window 内按 LRU-2 排序；
CPU/SSD 从现有 LRU/value 两个队列各取最多 64 个头部 group，再与两个基础计划合并，不扫描 resident 全表、
不新增常驻队列。仍保持 copied/unique last-copy 分区、精确释放和第三 shadow lane。先只做本地动作测试与同一
冻结诊断；沿用 coverage≥95%、strict-new≥5% 和接管前 base 等价门槛。若动作门槛通过但 output/physical 仍
不合格，停止扫描抗性第三专家，不再继续扩大 frontier，正式主线回到 `regret2_two` 并改查其他专家信号。

当前 checkout 已实现 `scan_lru2_frontier`：CPU/SSD 每次只从两个现有 heap 各读取最多 64 个头节点，GPU 使用
完整原生 victim window；基础计划始终并入 frontier，最终第三计划之外的候选不做 fallback 探测。旧 v1 正式
名称、telemetry 与专属测试已删除。架构子 Agent 完成 `224 passed, 2 warnings` 的相关回归、8 项 frontier
用例复跑及 Ruff/compileall/diff-check；主审确认读取上限、base inclusion、GPU 全窗口、last-copy 分区和惰性
fallback 均符合书面设计。下一步只同步并运行同一冻结诊断。

云端 `scan_lru2_frontier` 冻结诊断已合格完成 800/800 请求，但扫描抗性第三专家按停止条件正式 no-go。
计划覆盖 `164/164=100%`，strict-new 仍仅 `1/164=0.61%`，GPU 为 `0/146`，实际选择为 0；扩大到完整
原生 window 后仍与 LRU/reuse victim set 高度相关，排除了 v1“候选并集过窄”这一最后可修结构根因。
该 run 的 output、event barrier 与 tier pressure 均合格，连续物理复用
`350640/625536=56.05%`、吞吐 `5920.36 token/s`、mean TTFT `2535.0 ms`、外部 KV 加权访问延迟
`949.7 us/block`；相对冻结二专家 physical 明显退化且第三专家从未接管，不能形成收益交换。

当前唯一任务改为删除 `scan_lru2`/`scan_lru2_frontier` 活跃实现、测试、telemetry 和正式 arm，不保留兼容
别名；`expected_recovery_cost` 仍仅作为历史实验代码，不恢复为正式候选。正式学习主线回到
`regret2_two`。清理后先跑受影响 arm/matrix/runner/Regret2 回归并更新稳定文档，再从 8 个业务场景选择
LongDoc、RAG、Agent 各一个固定点比较 LRU 与二专家，定位跨场景共同瓶颈；未来新专家必须使用与
recency/frequency 不同的信号，不能再换一种 LRU-2/TinyLFU/SIEVE 排序继续试。

上述清理已完成：删除失败 scan 专家的活跃实现、resident frontier、telemetry、正式 arm 和专属测试，净减少
约千行；8+2 workload、10 点容量轴、五指标 scorecard 与 ERC 实验实现均保留。正式矩阵现为
`10 scenarios × 10 points × 2 arms = 200 runs`。核心受影响回归 `248 passed, 2 warnings`，ERC/v3 与完整
8+2 workload 补充回归 `134 passed, 2 warnings`，Ruff、compileall、runner help、diff-check 和受保护文件检查
通过。

当前唯一任务是从 LongDoc、RAG、Agent 三类中各选一个相同资源档的代表容量点，仅比较继承 LRU 与当前
`regret2_two`。主要指标为连续物理复用率和跨请求有效前缀闭合，辅助观察吞吐、外部访问延迟和资源；目标不是
立即形成正式矩阵结论，而是找出至少两个场景共同出现的动作或反馈瓶颈。若三个场景没有共同缺陷，则按场景分别
保留证据，不强造统一修复；若出现共同缺陷，只对该单点结构做一次最便宜的候选验证，收益至少 `+1.0` 个命中
百分点、吞吐退化不超过 `3%`，否则停止该方向。

代表点冻结为 LongDoc、multi-turn RAG、tool Agent 的共同
`tier-b16-g160-c192-s224/WSS=576/context=8192/n=800/pressure=1`，两臂共 6 runs。首个 LongDoc/LRU 在当前
云端等价 commit `d97c0a6` 未通过正确性资格，driver 已停止后续矩阵且未自动重试：790/800 成功，10 个 warmup
请求在无首 token 的情况下达到 600s 客户端超时，运行时长 `725.43s`、最大 dispatch lag `597.35s`。800 个
HTTP 请求均到达服务端，最终 transfer、tier pending、primary inflight 和 promotion 状态全部归零，因此不是
持续 transfer deadlock。

根因由事件与调用链共同闭合：CPU/SSD 满载时同一批 best-effort store 失败后不推进 cursor，累计产生
`11,526` 次 `cannot store blocks` 和大量无净进展 deferred backing；waiting 队首 GPU allocation 失败直接
停止扫描，挡住已完成 external load、可运行并释放 GPU 的后续请求；promotion stall timeout 又只在 lookup
检查，使一个 30s 计划实际持有约 600s。当前性能冲刺书面 Go 是一次组合活性修复：store 失败 fail-open 并推进
本批 cursor、删除逐 step warning；waiting allocation 失败时仅将该请求放入本 step skipped queue 并继续；
`on_schedule_end()` 主动执行现有 promotion stall fallback。不得改变 allocator 所有权或 SSD last-copy。
只重跑同一 LongDoc/LRU 固定点；必须达到 800/800、无 600s plateau、promotion plan 最大寿命不超过
`30s + 1 step`、最终五项 quiescence 为零且 SSD-only last-copy 未被普通 store 覆盖。任一条件失败则停止并
审计该失败，不运行二专家或另外两个场景。

组合活性修复已实现并完成主审：锁定 vLLM patch 在 store `None` 时只推进本批 cursor、不创建 job；waiting
allocation 失败将队首移入本 step skipped queue 后继续；manager 在每个 schedule-end 对 promotion plan 副本
执行现有 timeout。主审确认失败 store 没有 allocator slot/ref 需要回滚，skip 不会在同 step 重试，stale plan
只释放自己的 pin、reserved ref 和 consumer，flight reservation 仍由取消完成路径回收。新增三个行为点通过；
manager 生命周期与 core SSD 两个聚焦文件合计 `93 passed`，Ruff、compileall、补丁正反应用检查、diff-check
及受保护文件检查通过。下一步只提交、同步并执行上述唯一 LongDoc/LRU fixed point。

云端等价 commit `a82ff61` 的唯一 LongDoc/LRU fixed point 已正式结束，但只通过活性验证，未取得性能候选
资格：800/800 请求成功，运行时长从 `725.43s` 降至 `152.20s`，最大 dispatch lag 从 `597.35s` 降至
`200.60ms`，`cannot store blocks` 从 `11,526` 次降至 0，最终五项 quiescence 为零；公平 waiting 扫描与
schedule-end promotion timeout 因而保留。与此同时，无条件推进失败 store cursor 使连续物理复用从同点历史
合格 LRU 的 `67.78%` 降至 `379200/625536=60.62%`，固定输出目标 727 也未再次复用，output qualification
无效。该 run 不能作为正确性或收益结论，失败工件继续保留。

当前唯一任务改为收窄 store fail-open：恢复 `prepare_store=None` 的后续 step 重试但不恢复逐 step warning；
SSD last-copy 的 intentional skip 改为消耗现有 `ssd_backing_attempts`，达到既有 `backing_retry_limit=2` 后由
现成的 `retry_exhausted` eviction safety 放行。不得增加新状态、门禁或通用重试器；waiting fairness 与主动
promotion timeout 保持不变。聚焦状态测试通过后只重跑同一冻结 LongDoc/LRU 输入。继续条件为 800/800、无
warning storm/600s plateau、目标 727 恢复可复用且 output qualification 有效、连续物理复用至少 `66.78%`、
吞吐不低于历史 LRU 的 97%；否则停止并只审计剩余单一失败条件，不扩展 RAG、Agent 或二专家。

云端等价 commit `fc9a1b9` 使用上一 run 的冻结输入完成上述 fixed point，native runner 退出 0：800/800、
`152.19s`、`6140.13 token/s`、mean TTFT `147.80ms`、output/tier pressure/event barrier 均有效，warning 为 0；
但连续物理复用进一步降至 `330624/625536=52.85%`，因此 bounded-attempt 候选不保留。事件对账说明这不是
吞吐波动：相对无条件 fail-open，CPU store 从 693 激增至 24,639 blocks，SSD backing submission 从 10,936
降至 1,783 blocks。intentional last-copy skip 是放置仲裁结果，不是瞬态写失败；把它计入失败预算会在两次后
将高复用 CPU 副本变成 `retry_exhausted`，造成 CPU churn 和有效前缀损失。

下一项仍限定为同一根因的最小消融：intentional skip 恢复原语义（不增加 backing attempt），store `None` 保持
静默跨 step 重试；只保留已独立证明有效的 waiting fairness 与 schedule-end promotion timeout。该点用于判断原
790/800 是否主要由队首阻塞和超时计划共同造成，而不是继续设计新重试状态机。聚焦测试后仍只复跑冻结
LongDoc/LRU；资格和停止条件沿用上一段。若再次出现 600s plateau，则停止该实现方向，转为审计 last-copy
放置本身，不继续堆叠 retry/gate。

恢复原始 intentional last-copy 语义后的最终固定点已经闭合：800/800 请求成功，运行时长
`152.19s`，总 token 吞吐 `6140.36 token/s`，mean TTFT `201.67ms`，连续物理复用
`425088/625536=67.96%`，最终五项 quiescence 为零，未再出现 600s plateau。由此确认 waiting 公平扫描、
schedule-end promotion timeout 和原始 last-copy 放置可以共同保留。native runner 的唯一非零退出原因是静态
输出探针继续选择请求 727，而该请求在本次正常成为冷失效；这不是数据面错误，也不能继续靠重跑解决。

当前唯一任务改为先修正式 benchmark：输出探针必须在编译期选择紧邻的、实际具有完整可复用 token 前缀的
scored 请求；八个可复用业务场景逐一验证，No-reuse 不伪造复用探针。同时核实 CPU/SSD 压力点在评分窗口内
真实完成外部恢复，并在 scorecard 输出逐窗口适应轨迹。该修复完成后冻结 LongDoc/WSS=576/n800 输入，只比较
LRU 与 `regret2_two`，开始双专家 action-clock paired-feedback 单变量冲刺。继续条件为反馈结果不再依赖事务批次
形状、连续物理复用不低于当前双专家 0.5 个百分点以上、吞吐不低于 97%；否则只定位该语义修复的确切根因。
第三专家已正式放弃，不再运行三专家固定点；相关实验实现将在双专家候选冻结后统一删除。

benchmark 修复已在本地完成。输出探针目标现在由真实 tokenizer 物化后的相邻完整 token 前缀决定；八个业务场景
和对称护栏的 n800/WSS=576 点均存在合格目标，No-reuse 不生成探针。多文档 RAG 与代码 Agent 的热点连续访问、
混合生产的 12ms fanout 已成为真实请求顺序和到达时间。tier pressure 只接受 scored request 的完整外部恢复，
CPU 点要求 CPU source，SSD/overflow 点要求 SSD promotion；warmup/cooldown 不再替评分窗口满足资格。native
result 与 scorecard 新增逐评分窗口的连续物理复用、总 token 吞吐、mean TTFT 和外部 KV 访问延迟，并从原始请求
和正式事件复算。

相关证据为：场景/物化/注册 workload `48 passed`，n800 静态探针 `10 passed`，burst 与 scored tier pressure
`8 passed`，runner/输出资格 `85 passed`，scorecard `10 passed`；受影响 Ruff、compileall 和 diff-check 通过。
当前唯一任务进入 action-clock paired-feedback：本地实现与 106 项引擎聚焦回归已由实现 Agent 完成，主线先做一次
关键代码审计，再提交 benchmark 检查点并运行冻结 LongDoc 双臂固定点。

action-clock 首版经独立审计发现跨 feedback transaction 仍重复衰减，未提交、未上云。修复后的 action 在现有
有界生命周期内保存 paired clock：首次贡献只产生一次衰减 tick，后续候选贡献直接累加；较老 action 的晚到反馈
通过已摘要的后缀仿射变换插回实际 applied 顺序，不维护独立无界历史。两个红测分别覆盖相同 `second→first`
事件顺序的 batch/split 和同 action 多候选跨请求，修复后预算与更新次数完全一致；live/shadow 交错不改变正式
双专家 base budget。Regret2 三个聚焦文件 `108 passed, 2 warnings`，Ruff 和 diff-check 通过。

当前唯一任务是把 benchmark 与 action-clock 两个检查点同步到云端，重新物化 LongDoc/WSS=576/context=8192/
n800/pressure=1 的同一输入，并依次运行 LRU、`regret2_two`。旧 LRU 输入的 probe prompt 已变化，因此不继承旧
数值。主要指标是 scored continuous physical reuse；继续条件为 action-clock 相对 LRU/旧双专家不出现超过
0.5 个百分点的新增退化、吞吐不低于 LRU 的 97%，且输出、scored SSD promotion、event barrier 与 quiescence
全部有效。若 action 扫描造成热路径退化，先用该 run 的 CPU/dispatch 证据定位，不进入前缀闭包候选。

上述固定点已经闭合。新物化输入上的冻结 LRU 为 `422880/625536=67.60%` 连续物理复用、`6139.98 token/s`、
mean TTFT `199.26ms`；action-clock 双专家为 `406816/625536=65.03%`、`6140.21 token/s`、`409.03ms`，两臂
均为 800/800，输出、scored tier pressure、event barrier 与 quiescence 有效。旧 action 时钟使用同一输入和冻结
LRU 的单次消融只有 `389312/625536=62.24%`、`6137.26 token/s`、`754.43ms`。因此 action-clock 相对旧时钟
确定提高 `2.80` 个百分点并显著降低 TTFT，保留该语义修复；但双专家仍低于 LRU `2.57` 个百分点，不能晋级为
最终策略。

当前唯一任务进入请求级 prefix-closure feedback：复用权威逻辑位置和请求完整前缀长度，把同一 action/expert
造成的最早缺口到前缀末端作为一次闭包损失，保持真实恢复来源、action-time fallback、per-tier budget 和现有两
专家不变，不引入第三专家、常驻 heap 或新模式。先完成聚焦红测和关键代码审计，再只复用上述冻结 LRU 与输入运行
一次 `regret2_two`。继续条件为连续物理复用相对 action-clock 至少提高 1 个百分点、吞吐不低于冻结 LRU 的 97%、
正确性与运行资格有效；若有明确改善但仍未追平 LRU，先按动作与分层来源定位剩余可修根因，不直接宣布 No-Go。

请求级 closure fixed point 已闭合：`411952/625536=65.86%`，相对 action-clock `65.03%` 提高 `0.82` 个百分点，
吞吐 `6136.97 token/s`，800/800、输出与运行资格有效；但仍低冻结 LRU `1.75` 个百分点，mean TTFT 为
`776.10ms`。逐窗口从 w02 的 `62.23%` 上升到 w06 的 `72.45%`，末窗高于同窗 LRU `66.67%`，说明 closure
纠正了后段学习方向，却没有阻止早期 CPU reuse 计划继续破坏完整前缀。该实现保留，不因未达到 1pp 机械撤回。

当前唯一任务改为 closure-aware CPU `reuse_prefix` ranking：保持 LRU、Regret2 仲裁、feedback、GPU 计划和三级
放置不变，只把 resident-index 中完整逻辑位置从末级 tie-break 提升为 reuse 专家的首要前缀生存信号，优先淘汰
更靠后的完整 group，再以 reuse/seen/recency 排序。聚焦测试必须证明 LRU 计划不变、reuse 计划保留更早前缀且
仍按完整 group 释放。之后继续复用冻结 LRU 与同一输入只跑一次双专家；继续条件为物理复用相对 closure 至少
提高 1 个百分点、吞吐不低于冻结 LRU 的 97%，并重点检查 w02 早期退化和 mean TTFT。

closure-aware ranking fixed point 已闭合：`423520/625536=67.71%`，相对 closure feedback `65.86%` 提高
`1.85` 个百分点并略高于冻结 LRU `67.60%`；吞吐 `6137.20 token/s`，800/800、输出和运行资格有效。但该 run
的全部 Regret2 选择仍为 LRU，`reuse_prefix` 接管为零，mean TTFT `1089.71ms`。这证明此前容量退化确由错误
reuse 动作造成，位置优先的 counterfactual 已让预算停止错误接管；同时也证明当前 paired-LRU gate 把修正后的
第二专家完全压制，现状只是带规划开销的 LRU，不能作为最终策略。

当前唯一任务进入同输入 smooth-selection 结构消融：从第三专家引入前的历史实现精确恢复两专家的平滑在线选择
公式，只作用于现有 `lru/reuse_prefix` 仲裁，保持 closure feedback、position-first resident ranking、action-clock、
数据面和固定输入不变，不恢复旧 workload、第三专家或自由参数。先用动作序列测试证明冷启动两专家都有有界暴露、
反馈优势能连续改变份额且无优势时不会永久偏离 LRU；再复用冻结 LRU 只跑一次双专家。继续条件为至少发生真实
reuse 接管、总物理复用高于冻结 LRU 1 个百分点或呈现逐窗口明确增长，吞吐不低于 97%；若命中改善但 TTFT 仍高，
再做已定位的 resident 规划热路径合并。

smooth-selection fixed point 已闭合且不保留为最终候选：真实接管为 CPU `48`、GPU `41`、SSD `7` 次，说明暴露
恢复成功；但 scored physical 仅 `408384/625536=65.29%`，相对冻结 LRU 低 `2.31` 个百分点，吞吐
`6139.28 token/s` 基本持平，mean TTFT `762.03ms`。逐请求对账发现多次从 LRU 的完整 `1152-token` 前缀变为
首块缺口。结构审查进一步确认 CPU/SSD resident-index 已采用 position-first closure 排名，而 GPU
`_regret2_value_priority` 仍先按 reuse/owner 排序，平滑接管重新暴露了这条旧语义。

当前唯一任务为 GPU closure-ranking 单点修复：只把 GPU reuse 计划改为 position-first，再按 reuse、owner、recency
排序，与 CPU/SSD 语义一致；平滑仲裁、反馈、数据面、输入和冻结 LRU 均不变。聚焦测试证明高复用的后缀仍排在低
复用的早前缀之前被驱逐，然后只跑一次同输入双专家。继续条件仍为真实 reuse 接管且 scored physical 相对 LRU
至少提高 1 个百分点或逐窗口出现可信学习增长，吞吐不低于 97%；否则停止该固定点并直接检查第二专家是否需要
按 root 内边际闭包价值重构，而不再调整平滑参数。

GPU global position-first fixed point 证伪并撤回：scored physical 降至 `397344/625536=63.52%`，吞吐
`6119.62 token/s`，mean TTFT `633.99ms`。它减少了位置缺口的恢复延迟，却错误地把所有冷 root 的早块置于热
root 后缀之上；位置不能作为跨 root 的无限优先级。

当前唯一任务改为 expected prefix-closure value：正式双专家启用已有的 bounded committed-prefix index，第二专家
按 `在线复用概率 ×（失去的当前物理块 token + 依赖该块的连续后继 token）` 排序；已有其他 tier 完整副本时当前
块损失为零。索引尚无完整 clean-chain 证据时该次计划与 LRU 一致，证据成熟后才产生不同动作。该结构不增加第三
专家和自由参数，直接对齐跨请求有效上下文目标。聚焦测试后仍只复用同一冻结 LRU 跑一次；继续条件沿用上一固定点。

GPU expected-closure fixed point 方向有效但未最终合格：`419664/625536=67.09%`，比旧 smooth 提高 `1.80` 个
百分点，仍比冻结 LRU 低 `0.51` 个百分点；吞吐 `6105.79 token/s`，mean TTFT `951.66ms`。w02/w03 分别达到
`74.56%/71.85%`，相对 LRU 高 `7.19/2.80` 个百分点，但 w04--w06 转为退化。索引 telemetry 显示 800 次 clean
commit 全部成功、`21636/22340=96.8%` 候选 externality 可用，不是容量耗尽。结构断点是 GPU 已用 expected closure，
CPU/SSD resident 计划仍使用旧 position-first 排名，深层填满后重新制造错误保留。

当前唯一任务把同一 `reuse probability × effective closure tokens` 排名接入 CPU/SSD resident snapshot；任何候选
externality 不完整时该次 value 计划等同 LRU。GPU、平滑仲裁、反馈、arm、输入均不变，只跑一次同输入双专家。

跨层 expected-closure fixed point 首次实现显著主指标收益：`453936/625536=72.57%`，相对冻结 LRU `67.60%`
提高 `4.96` 个百分点；吞吐 `6103.90 token/s`，仅低 `0.59%`，输出、tier pressure 和 barrier 全部有效。但 mean
TTFT `1539.61ms` 明显不可接受。根因不是深层命中变多：external blocks 从 LRU `12174` 降到 `3872`；而是
CPU/SSD helper 在每次 scheduler 规划重试时 `snapshot_legal()` 全表扫描并逐候选查询 closure，重引入已消除的热路径。

当前唯一任务保持 expected-closure 公式不变，把 CPU/SSD 精排候选域缩为已可行的 `LRU plan ∪ legacy value plan`，
最多约两倍动作大小，删除全表扫描。目标是保留相对 LRU 至少 1 个百分点 physical 收益，同时显著收回 TTFT；仍只
跑一次同输入双专家，不调参数。

bounded-union fixed point 保留主收益但热路径仍未合格：`438832/625536=70.15%`，相对 LRU 高 `2.55` 个百分点；
吞吐 `6115.69 token/s`，低 `0.40%`；mean TTFT 从全扫描版 `1539.61ms` 降至 `1269.79ms`，仍明显过高。
dispatch lag 仅 `75.59ms`，主要延迟在 server 内。online prefix 策略已经查询 externality，但 GPU decision shadow
telemetry 又对 `22340` 个候选重复查询并维护直方图，是与动作无关的纯重复热路径。

当前唯一任务在 `prefix_closure_mode=online` 时停止 GPU candidate shadow telemetry；clean-chain 提交、tier readiness、
实际 expected-closure 查询和策略动作完全保留，`shadow` 模式行为不变。复用同一冻结 LRU，只跑一次动作等价候选。

直接关闭 online shadow telemetry 的固定点未保持动作等价：physical 降至 `395136/625536=63.17%`，mean TTFT
降至 `995.93ms`。根因是 `record_gpu_decision()` 除统计外还隐式 drain worker deferred readiness；跳过后 closure
查询使用陈旧 tier 状态。这是状态同步与 telemetry 所有权混杂的真实漏洞。

当前唯一任务拆出轻量 `synchronize_physical_events()`，GPU/CPU/SSD expected-closure 查询前只 drain readiness，继续
跳过 candidate shadow 扫描与直方图。目标是恢复 bounded-union 的动作/命中，同时保留已观察到的约 `274ms` TTFT
下降；仍只运行一次同输入双专家。

query-before-sync fixed point 继续证明时序所有权错误：physical `63.04%`、mean TTFT `851.86ms`。旧
`record_gpu_decision()` 在 victim 选择完成后 drain，影响下一动作；提前到查询前会改变当前动作可见状态。

当前唯一任务把 lightweight sync 精确放回原五个 decision-complete 调用点：shadow 模式仍完整记录，online 模式只在
相同时序 drain，不做候选统计。删除 helper 查询前 sync；目标为恢复 bounded-union 动作并保留 no-shadow 热路径收益。

decision-complete 轻量同步未恢复动作语义：physical `414752/625536=66.30%`、mean TTFT `1118.20ms`，相对
bounded-union 的 `70.15%/1269.79ms` 只是延迟下降、命中丢失。去掉候选扫描改变了真实调度时序，因此 bounded
结果中的一部分命中收益来自策略记账形成的节流，不能作为在线学习收益。

双专家随后恢复严格 paired-advantage 接管：预算严格超过一个完整动作损失才允许 reuse，否则选择 LRU；漂移后
预算回落即可退回。保留 online closure 时固定点达到 `452080/625536=72.27%`，但 mean TTFT `1853.49ms`，且
GPU/CPU/SSD 共 118 次正式学习选择全部为 LRU。该命中提升没有来自 reuse 动作，确认是 closure 记账改变并发时序
的测量假象。正式 `regret2_two` 已关闭 online closure，不删除底层已实现能力。

关闭 closure 后的完整双专家规划为 `431760/625536=69.02%`、`6140.23 token/s`、mean TTFT `1232.79ms`；
只有 11 次 CPU reuse。对尚未达到接管阈值的 CPU/SSD 规划采用每 tier 首次及每第 16 次反事实采样后，结果为
`428592/625536=68.52%`、`6135.73 token/s`、mean TTFT `922.18ms`，相对冻结 LRU 分别为 `+0.91` 个百分点、
`-0.07%` 和 `+362.8%`。GPU 同样稀疏会进一步降至 `66.30%`，已撤回；当前保留 CPU/SSD 稀疏、GPU 完整规划。

已完成且不重做：action-clock、request closure、expected-closure 与 telemetry/sync 消融，以及当前 LongDoc/WSS=576
的采样率方向。当前唯一任务是审计并适配队友 request-preemption 改动；它会改变两臂公共 scheduler 语义，必须在
新输入合同上重跑同点 LRU 与二专家，检查是否能消除当前排队/TTFT 放大。随后转到含冷热、漂移、延迟返回的业务
场景验证真实 reuse 接管；不再用无 reuse 接管的 LongDoc 单点宣称在线学习收益，也不继续微调采样间隔。

队友 SQL request-preemption 已适配当前 vLLM hook：scheduler 保留全部队列、rollback、allocator 与 refcount
副作用，策略只从同一原生 priority cohort 选择已完成 token 最少的可释放请求。首次云端启动暴露参数误传给 primary
manager 的接线错误，现已移到 tiering manager；云端聚焦回归与原生启动通过。由于公共 scheduler 语义变化，已用
逐字相同 requests/events 重跑两臂，不继承旧 LRU。

SQL-LRU 为 `442096/625536=70.67%`、`6140.29 token/s`、mean TTFT `296.84ms`，发生 21 次抢断。完整
Regret2 规划只有 LRU 动作，却产生 85 次抢断并降至 `64.59%/713.18ms`。稀疏机会原先仍显式返回 LRU victims，
导致 SAVER override 与原生 LRU 执行路径不等价；现在 sleeping expert 的非采样机会返回 `None`，真正交还原生 LRU。
native-yield 候选将抢断降至 32 次，吞吐 `6140.31 token/s`，mean TTFT `241.03ms`，但 22 次 CPU reuse 接管使
physical 降至 `394144/625536=63.01%`。LongDoc 同点不再调阈值；当前唯一任务转到含冷热、漂移和延迟返回的正式
业务场景，验证 CPU reuse 的反馈优势是否能转化为真实命中。若仍系统性误判，则冻结/替换该专家，而不是修改 workload
标签或用跨场景平均掩盖 LongDoc 退化。

首个异构代表点选择 `mixed-production`、WSS=576、context=8192、n=800。真实 Qwen tokenizer 物化发现 w04
累计唯一工作集为 586 blocks，提前越过三级总容量 576；原因是 mixed 场景在 w03/w04 额外注入 cold pressure
slot，而编译期权重低估了其真实 token footprint。只取消这两个窗口的额外合成压力，保留真实业务回访以及 w05 起
overflow；首轮仅取消 w04 后实测仍为 580，确认还需移除 w03 的合成残留。聚焦场景语义测试通过。下一步在云端
重新物化并核对各窗口真实容量区间，通过后依次运行该新输入的
SQL-LRU 与 `regret2_two`。停止条件：若同一异构场景中 CPU reuse 仍降低 physical reuse，则停止阈值微调，直接
冻结或替换 reuse 专家；若有明确正收益，再进入 RAG 与 Agent 代表点。

真实 tokenizer 复核确认 w03/w04 取消合成压力后累计工作集为 `544/574`，w05 为 `595`，已准确形成三级内到
overflow 的跃迁。随后暴露出旧合同将注册内容预算 576 强制等同于真实可复用前缀的错误：mixed 增长链和分支会
额外形成可重复历史块，实测为 582。现已把两者分离：注册轴继续控制同 trace 内容预算，manifest 记录 tokenizer
实测可复用 blocks，scorecard 的容量绝对值和倍率使用后者。21 项 workload/matrix/scorecard 聚焦回归通过；
下一步重新物化同一点，通过后运行新输入 SQL-LRU 与双专家，不重复已闭合的 LongDoc。

首个 mixed SQL-LRU formal 800/800 请求和工件均完成，但 output probe 失败，因此尚不进入性能结论。预注册目标
725 只因“最后一个相邻 pair 至少共享一块”被选中，实际 cached tokens 为 0；同一 w06 中 724、726、727 分别
命中 336、1792、720 tokens，证明数据面并非无复用，而是探针选择偏向最晚的最弱 LCP。现改为在全部相邻 scored
pairs 中选择物化 token LCP 最大的目标，仍是编译期固定目标，不做运行时替换。下一步重新物化和重跑 mixed LRU；
输出资格通过前不启动双专家。

最强 LCP 探针将目标固定为 660；旧 LRU 工件证明该请求实际命中 1792/1807 prompt tokens。重跑后 output、tier、
event barrier 均通过，但 physical reducer 暴露 SQL 抢断测量漏洞：6 个请求的 OpenAI `cached_tokens` 含抢断后
请求自身 KV，超过其跨请求 eligible LCP，导致整场 `api_cached_tokens_exceed_eligible_lcp`。现复用 connector 已有
首次 prefill 判定，只在首次抢断恢复时记录原始 GPU prefix，physical reducer 对这些请求恢复首次值；不改变调度、
缓存或请求执行。5 项 lifecycle/metrics/physical 聚焦回归通过。下一步提交同步后重跑 mixed LRU；这是原失败命令
的一次源码修复复跑，通过后才运行双专家。

该复跑已捕获 23 个首次 prefix 快照（27 次抢断），但 reducer 首版只用首次 GPU-local 值替换 API 总 cached，遗漏
同次首次 CPU/SSD external prefix，故转为 `initial_external_position_exceeds_api_cached_tokens`。现已改为首次
GPU-local + 首次 external；post-preemption external 仍严格排除。先直接用已有 LRU raw 工件离线重算验证该公式，
通过后再做最后一次正式 runner 复跑，避免盲跑 GPU。

旧工件离线重算只剩 2 个首次 external batch 缺少绝对 prefix 位置：两者均有 connector 传入的 lookup base，但
`prepare_load` 过去在构造 attribution 前将其丢弃。现仅在没有逐 key、promotion 或 direct-ready 位置时用该 base
还原连续 batch；不完整或冲突的逐 key 证据仍保持 batch-local。5 项 lookup/冲突/抢断 physical 聚焦回归通过。
下一步用旧 raw 在内存中模拟这两个已知 base 后重算；闭合后再执行最后一次 LRU 原生命令。

模拟位置修复后仍有 6 个 API cached 超过 eligible；这些请求没有抢断快照，且增长恰好来自多步 chunked prefill，
证明 OpenAI 最终 `cached_tokens` 同样混入同请求前序 chunk。采集已推广为所有请求首次 scheduler lookup，并合并进
既有 `native_request_terminal` 事件，不增加事件条数；reducer 统一使用首次 GPU-local + 首次 external。7 项终态、
lookup、chunk/preemption physical 聚焦回归通过。旧 raw 不含所有首次值，无法继续离线闭合；下一步执行一次新代码
LRU 原生命令，physical/output/tier/barrier 全通过后立即运行同输入双专家。

新代码 LRU `lru-v4` 已完成 800/800，请求输出、tier pressure、event barrier 与外部访问延迟有效，但 physical
仍被 11 个请求的首次边界拒绝。原始工件精确显示：这些请求的 external full-prefix 位置均为 `60..89`，最终
API cached 为 90 blocks，而 terminal 保存的是 connector 在同次 initial prefill 更早一次 lookup 观察到的
`0` 或 `25` blocks。也就是说外部逻辑位置已经提供了后续发现的权威 GPU prefix base，首观察快照只是陈旧下界。
reducer 现以 initial external 的最小 full-prefix 位置补全该边界；无 external 的请求仍使用 terminal 快照，
terminal 快照可能位于外部恢复之前或之后，因此有 initial external 时不再拿该快照做重叠判断；没有 external 时
仍使用 terminal 快照。下一步在已有 `lru-v4` 原始工件上离线重算；通过后提交同步，并复用该合格 LRU，只运行
同输入 `regret2_two`。

第二次离线重算发现 terminal 快照本身仍有 3 个 warmup 请求高于真实 token LCP；原始事件证明它们没有抢断。
根因是 connector 曾用 `PrefillStats` 是否已经挂载判断 initial prefill：首次 lookup retry 时该对象可能尚未挂载，
于是没有保存真正的首值，后续请求内 KV 已可见时才保存。scheduler 只会在 request computed tokens 为零时调用该
hook，因此现直接以 `num_preemptions == 0` 区分 initial 与抢断恢复。它同时使唯一一条陈旧 promotion scan 从首次
lookup 就获得正确 base。下一步聚焦回归后重跑一次 LRU；旧 `lru-v4` 保留为该测量根因证据，不再离线推断正式值。

`lru-v5` 的 output、tier、barrier、800/800 请求和外部延迟均有效；首次归因只剩 3 个 warmup 请求超过其静态
LCP，560 个 scored 请求无超界。runner 过去让全请求 physical fail-fast，使 warmup 内部重试归因阻断正式窗口。
现改为保留逐请求 invalid 证据，同时由 scored reducer 独立验证正式请求；正式运行资格只要求 scored physical，
不再要求包含 warmup 的诊断汇总也全有效。下一步用 `lru-v5` 原始工件离线重算；若 scored 有效则冻结该 LRU，
不再重跑，直接运行同输入双专家。

首个 mixed 双专家 800 个 terminal 全部完成，但 quiescence 超时。末尾事件精确闭合为同 2 个 urgent CPU blocks
在 SSD 满时被 last-copy admission intentional-skip 后立即重提：20,000 余次提交均 `attempted=0/completed=0`。
放置选择本身正确，缺陷是 intentional-skip 完成路径没有消费该次 urgent 标记。现于 SSD completion 清除这些
标记；后续真实访问仍可重新请求 backing。下一步聚焦回归，并只复跑这条原失败的双专家命令；LRU 继续冻结。

修复后的双专家已排空且 800/800 formal 请求成功，但策略不合格：scored physical 为
`350416/680608=51.49%`，冻结 LRU 为 `391568/680608=57.53%`；吞吐仅 `-0.032%`，mean TTFT
`+11.48%`，外部 KV 访问延迟由 `879.63` 升至 `2239.91 us/block`。后置 output probe 失败，不能晋级。
动作证据显示 CPU 层 reuse/LRU 选择为 `235/78`，因此是 reuse 大量真实接管造成退化，不是影子时序。

Git 定位到近期 `1682012` 将 resident reuse priority 的 `-token_start` 从第三键提升为第一键，使专家无条件全局
suffix-first，复用次数和请求覆盖只在深度相同时生效。当前候选恢复原始 value-first 排序：低复用、低覆盖优先，
深度只作同价值 tie-break。只再运行一次 mixed 双专家；若仍低于冻结 LRU，停止该专家并冻结为 LRU fallback。

value-first `regret2_two-v3` 全部资格通过，但仍不合格：scored physical
`363728/680608=53.44%`，相对冻结 LRU `57.53%` 低 `4.09` 个百分点（相对 `-7.11%`）；总 token 吞吐
`5210.02` vs `5222.60 token/s`（`-0.24%`）；外部 KV 访问延迟 `991.53` vs `879.63 us/block`
（`+12.72%`）；mean TTFT `733.50` vs `510.34 ms`（`+43.73%`）。value-first 将 CPU reuse 接管从
235 次降至 27 次并明显恢复 physical，证明 suffix-first 是近期结构回归；但剩余 27 次接管仍无净收益。
按预注册停止条件，不再调整 reuse 阈值、排序或采样率。当前 reuse expert 停止晋级，下一步冻结其 live takeover，
保留 transactional feedback 与 LRU fallback，再选择新的第二专家；现有 mixed 与 LongDoc 作为替代专家的退化
护栏，不为候选重写场景。

新的第二专家直接替换旧 `reuse_prefix`，不保留旧排序兼容路径。`reuse_recency` 以 Beta 平滑复用概率与
256 请求时效联合排序，解决累计复用信用在热点漂移后永久滞留的问题，同时继续使用增量 resident heap，
不启用高开销 prefix-closure。首次全仓 769 项中 750 项通过：17 项来自已放弃 ERC 第三专家夹具对旧 victim
排序的硬编码，另 2 项直接语义问题已修复；随后正式双专家相关 248 项聚焦测试全部通过。当前双专家固定点不以
废弃 ERC 实验为资格条件。

当前唯一性能任务是 mixed WSS=576 单点：复用冻结 `lru-v5`，主要指标 scored physical 必须至少超过
`57.53%` 一个百分点；guardrail 为总 token 吞吐退化不超过 3%、mean TTFT 退化不超过 15%。不满足
physical 门槛则立即停止该候选，不调衰减常数、不追加矩阵；满足后才进入 LongDoc 护栏。

`reuse_recency` mixed `regret2_two-v5` 全部原生资格通过：scored physical `373072/680608=54.81%`，
相对旧双专家 `53.44%` 提升 `1.37` 个百分点，但仍低于冻结 LRU `57.53%` `2.72` 个百分点；总 token
吞吐 `5219.66 token/s`，相对 LRU `-0.06%`；mean TTFT `683.25 ms`，相对旧双专家改善 `6.85%`，
相对 LRU 仍 `+33.88%`；外部访问 `1238.59 us/block`，相对 LRU `+40.81%`。按停止条件不调排序或
衰减常数，不进入 LongDoc。分窗口动作表明 reuse 只在 warmup 与 w02 接管，w03 起已退回 LRU，但早期动作在
后续 overflow 留下长期 physical 损失。

当前唯一候选改为反馈目标对齐：保持同一 `reuse_recency` 动作空间，将正式双专家 loss 从
`recovery_cost_v2` 切换为 `physical_hit_cost_v3`，优先惩罚物理丢失，再比较恢复成本。固定点、baseline、
收益门槛和 guardrail 继续沿用 mixed WSS=576；不满足 physical 门槛则停止策略层迭代并冻结 LRU-safe 方案。

`physical_hit_cost_v3` mixed `regret2_two-v6` 的 scored physical 为 `382944/680608=56.26%`，比 v5 再提升
`1.45` 个百分点，但仍比冻结 LRU 低 `1.27` 个百分点；总 token 吞吐 `5220.05 token/s`（相对 LRU
`-0.05%`），mean TTFT `619.53 ms`（相对 LRU `+21.40%`），外部访问 `1286.15 us/block`（相对
LRU `+46.22%`）。tier 与 quiescence 通过，但 output probe 因目标请求未观察到复用而不合格。反馈目标对齐
方向有效但不足以晋级；正式结果不可引用为合格收益。

不再调整反馈参数或重复 mixed。剩余结构根因是逐块复用价值没有表达 APC 连续前缀价值；下一步只允许一个轻量
prefix-value 专家候选，禁止启用已证伪的重型 online closure index。若该候选不能同时恢复 mixed physical 与
output 资格，停止 live takeover，冻结 LRU-safe 方案并转入场景矩阵收尾。

轻量 prefix-value `regret2_two-v7` 已证伪并从代码撤回：scored physical `355344/680608=52.21%`，
相对冻结 LRU 低 `5.32` 个百分点；总 token 吞吐 `5217.93 token/s`（`-0.09%`），mean TTFT
`611.67 ms`（`+19.85%`），外部访问 `2737.30 us/block`（`+211.19%`）。output、tier、quiescence
通过，但 CPU prefix-value 接管达 173 次。历史后继长度不知道后继当前是否仍 resident，会过度保护已经失去闭包
价值的旧 anchor，因此不能替代真实 closure。当前代码回到 `reuse_recency + physical_hit_cost_v3` 的 v6 状态；
它仍是未合格实验候选，不得作为正式收益。下一步停止新增排序近似，先收敛 LRU-safe live 行为，再进入场景矩阵。

用户要求先回答当前双专家是否在全部业务情境都弱于 LRU，因此允许一次 8 情境诊断矩阵：固定
`tier-b16-g160-c192-s224 / WSS=576 / context=8192 / n=800 / pressure=1`，逐情境同输入运行
`lru` 与当前 `regret2_two`，不包含两个护栏、不跨情境平均，也不把单点结果写成有效上下文容量倍数。
LongDoc 与 mixed-production 只有在输入、公共调度和数据层逐项相同时才继承冻结 LRU；其余新情境重跑
LRU。每个情境报告该锚点的连续物理复用率、总 token 吞吐、外部 KV 访问延迟、资源占用与运行资格；
跨请求有效上下文只标记该点通过/失败，完整扩展倍数仍须后续 10 点容量轴。某个 arm 不合格时保留原始
工件并继续下一情境，不自动重试。停止条件是 8 个情境各获得一组可解释的 LRU/Regret2 证据，随后据此
决定冻结、替换或保留第二专家，不在本轮调参数或修改 workload。

首次矩阵 LongDoc 暴露正式双专家的跨层 fallback 回归：LRU/Regret2 连续物理复用为
`58.59%/38.42%`，请求抢断为 `25/91`，Regret2 output probe 同时失败。根因不是 reuse 专家大量接管，
而是 sleeping expert 的 `None` 在 coordinator 表示交还 LRU，却被 CPU caller 当成驱逐失败、被 SSD caller
当成槽位预留失败；GPU 原生 LRU 同动作还会丢弃反馈 token，导致学习饥饿。集中调用链审计另外确认正式
GPU 路径错误保留了已撤回的 1/16 稀疏规划，SSD sleeping fallback 也可能使用与 catalog 原生顺序不同的
resident-index LRU。

当前 checkout 已统一修复：CPU `None` 走既有 LRU eviction；SSD 先从当前 catalog 构造公共 LRU victims，
只有专家实际返回计划时覆盖；GPU 同动作保留 token 并由原生 close hook 完成真实反馈；GPU 恢复每次机会
完整规划，CPU/SSD 继续 1/16 稀疏采样。三层行为、GPU hook、反馈 v2/v3 与 arm 合同聚焦回归为
`247 passed, 20 warnings`。下一步提交并同步云端，在全新结果根重跑 LongDoc 两臂；若 Regret2 correctness
合格且不再出现资源失败型回归，再自动继续其余七个业务情境。

修复后全新 LongDoc 虽通过 output/tier 资格，但 LRU/Regret2 连续物理复用仍为 `51.20%/30.21%`，mean
TTFT 为 `294.79/997.35 ms`，抢断为 `43/123`，证明 fallback 正确性修复没有解决策略退化。同期
Multi-doc RAG 的 Regret2 物理复用反而由 `27.89%` 提高到 `29.95%`，抢断 `34/33`，因此 SQL 抢断不是
所有退化的初始根因。源码审计确认两项 P1：GPU duplicate-first last-copy 只在 Regret2 臂、且在学习前直接
改变 victim；SQL 在 scheduler 每轮只能抢一个请求时仍可能优先选择无法覆盖 shortfall 的小 victim。当前唯一
候选把 GPU last-copy victim 顺序移为 LRU/Regret2 共享数据面语义，并让 SQL 优先单 victim 覆盖 shortfall，
否则优先最大即时释放量。先重跑共享数据面下的 LongDoc 双臂；若两臂抢断差距和命中断层没有显著收敛，则撤回
该候选并继续定位 GPU expert override，不恢复剩余场景矩阵。

共享 GPU last-copy 数据面与 SQL 抢断修复后的 LongDoc 固定点仍显示明显退化：LRU/Regret2 连续物理复用为
`58.32%/27.24%`，mean TTFT 为 `168.41/811.21 ms`，抢断为 `9/138`；两臂 output/tier 均正确。Regret2
的 `regret2_plan_selected` 为 138 次，其中 GPU 112 次，`reuse_recency` 接管 60 次。该证据把问题进一步
收敛到 GPU reuse 接管，而非单纯 SQL 抢断：同一套 SQL 修复在 Multi-doc RAG 上没有造成同方向退化。

源码审计发现反馈有效性缺陷：`physical_hit_cost_v3` 动作在 paired advantage 更新时仍按 pair spec 的
`baseline_v2` 通道取损失，导致 reuse 接管门控用旧恢复成本评价，而不是用当前物理命中损失评价。当前未提交候选
已改为按已应用 action 的 `loss_semantics` 选择 paired loss；同步更新 v3 测试契约，聚焦反馈测试为 `108 passed`。
该候选尚未取得云端固定点证据，不能用于正式矩阵。下一步是提交同步后，用全新 LongDoc 固定点验证 GPU reuse
接管、反馈来源、抢断、连续物理复用、吞吐和 TTFT 是否收敛；若仍退化，再只增加一个有证据支持的最小 GPU
接管支持条件，不继续堆叠排序或门禁。

`1637538` 的 paired-loss 修复云端聚焦测试为 `108 passed`，但新 LongDoc 固定点仍未恢复：LRU/Regret2 连续物理
复用为 `48.41%/23.96%`，总 token 吞吐为 `6139.49/6139.22 token/s`，mean TTFT 为
`532.46/1902.55 ms`，P95 TTFT 为 `1913.54/6686.54 ms`，外部 KV 访问为 `629.90/1366.76 us/block`，
抢断为 `68/303`；两臂 output/tier 均正确。该次 LRU 绝对值受云端运行波动影响，不能与旧 LRU 绝对值直接相减，
但同一 trace、同一资源和同一运行中的 Regret2 退化仍明确存在。paired-loss 修复尚不足以解决 GPU reuse 接管。

当前候选进一步收敛为 GPU 语义修复：当 `physical_hit_cost_v3` 且 prefix-closure 未启用时，GPU `reuse_recency`
不再直接接管 victim，GPU 保留共享 native LRU/last-copy 顺序；CPU/SSD 仍继续使用二专家在线学习。原因是 v3 的
物理命中反馈没有连续前缀价值，允许它改变 GPU victim 会把单块反馈优势转成即时 prefix 断裂。该改动已加入 GPU
回归测试，当前本地聚焦测试为 `143 passed, 20 warnings`，尚未取得云端固定点结果。下一步提交同步后，用新结果根
只重跑 LongDoc；若物理复用和抢断接近 LRU，再继续检查 CPU/SSD 学习是否保留收益，否则比较 main 的
`reuse_prefix` 与当前 `reuse_recency`，不恢复第三专家或完整矩阵。

当前结构审计已完成一次历史—现行调用链对账。历史收益调查子Agent的结论已采信：旧 `main` 的优势来自
`reuse_prefix`、旧反馈/动作时序和不同抢断与 runner 合同，不能与当前 `reuse_recency`、physical-hit-v3 和
新测量合同直接做百分比回归。当前仍能由同一固定点证实的根因分为四类：旧第三专家的 fallback/token/常驻
recovery heap 问题已删除或修复；v3 paired loss 通道错配已修复但单独不足；CPU/SSD sleeping fallback 与
SQL 抢断选择已修复且两臂共享；剩余直接造成 LongDoc GPU prefix 断裂的是 `reuse_recency` 对 GPU native
victim 的接管。该接管的反馈目标没有编码连续前缀闭合价值，因而先冻结为 v3 GPU 的 LRU 语义，保留 CPU/SSD
学习动作。只有新固定点证明该差距收敛后，才继续审计 `reuse_recency` 的跨层收益或与历史 `reuse_prefix` 做
同 runner 对照；不再把第三专家或 SQL 作为未经证实的替罪根因。

GPU-LRU 冻结固定点已完成，但它只是根因隔离实验，不是最终架构：同一 LongDoc 锚点上 LRU/当前 Regret2 的连续
物理复用为 `60.7735%/31.8370%`，总 token 吞吐为 `6140.04/6110.83 token/s`，外部 KV 加权访问为
`579.12/1018.04 us/block`，抢断为 `4/99`；800/800 请求完成，但 Regret2 的固定 target 未观察到应有复用，
输出资格为 `target_output_mismatch`。GPU 接管冻结后退化仍在，说明 CPU/SSD 的 `reuse_recency` 接管及其引发的
跨层搬运是独立根因；该结果只作诊断，不作正式收益。

当前已撤销未经同条件证明的 `reuse_recency` 替换，正式二专家临时恢复为历史 `lru + reuse_prefix` 排序，并保留
本轮已修复的反馈、fallback、SQL 与 GPU 隔离代码。下一步在相同 runner、同一物化 trace、同一资源和同一冻结 GPU
诊断条件下运行一次 `reuse_prefix` 对照；之后必须恢复 SAVER 的 GPU victim 接管并修正其连续前缀语义，GPU-LRU
冻结不得作为最终版本。

## 2026-08-16 二专家原生基线结构修复

已完成且不重做：CPU、SSD、GPU 三条 victim 路径不再由 resident index 伪造 LRU。CPU 先完成原生
OrderedDict、backing、promotion 和完整 group 选择，SSD 以 catalog victims 为原生顺序，GPU 以两臂共享的
copy-first last-copy 顺序为原生计划；Regret2 只在该计划与复用计划之间仲裁。resident index 只维护
`reuse_prefix` 与 `reuse_recency` 候选。正式双专家取消 1/16 稀疏规划，零 paired advantage 选择 LRU，正值才由
复用专家接管；正式 `regret2_two` 固定为 `LRU + reuse_prefix + recovery_cost_v2`。临时
`regret2_recency` 与其除第二专家价值函数外完全相同，仅用于一次同条件选择，选择后删除落败专家与临时 arm。

本地唯一聚焦验证覆盖 policy、SSD、feedback、resident index、arm 与 native runner，共 `323 passed, 20
warnings`；相关源码 compileall 通过。旧 mixed-production LRU 工件使用过时的 scored physical 合同，不能冻结，
因此本次在固定 WSS=576、n=800、GPU/CPU/SSD=160/192/224 上必须顺序运行一次当前 LRU、reuse-prefix 和
reuse-recency。三臂共享同一物化请求、arrival、模型、资源和 SQL 策略。

当前唯一任务：提交并同步该结构修复，然后执行上述三条 mixed-production 固定点。先要求输出、tier、排空和
scored physical 均有效；专家选择依次比较连续物理复用率、外部 KV 访问延迟、总 token 吞吐和 mean TTFT。
若连续物理复用率相差不足 0.5 个百分点，才使用后续指标裁决；完全相同则保留更简单且有历史证据的
`reuse_prefix`。不追加 seed、rate、容量点或第三专家。选定后删除落败专家与临时 arm，再运行一次 LongDoc
护栏；只有 winner 不合格时才运行 loser 一次。

同条件专家选择已闭合。Mixed-production 的 LRU/reuse-prefix/reuse-recency 连续物理复用率分别为
`55.00%/54.94%/50.99%`，吞吐分别为 `5220.96/5218.52/5214.34 token/s`，mean TTFT 分别为
`601.64/575.67/725.26 ms`。LongDoc 三臂分别为 `61.14%/58.59%/59.84%`，吞吐均约
`6140 token/s`，mean TTFT 为 `197.86/159.91/152.25 ms`。三臂输出、tier、排空和 scored physical
全部有效。`reuse_prefix` 在 Mixed 明显胜出，且跨两场景最坏物理退化小于 recency，因此正式第二专家确定为
`reuse_prefix`；recency 不再参与后续策略实验。

新的唯一任务是修复反馈目标错配，而不是继续换专家或调参数。当前 `recovery_cost_v2` 能减少 LongDoc 外部恢复
块、抢断和 TTFT，却没有直接评价 APC 连续物理前缀，因而不存在相对独立 LRU 轨迹的下界。下一候选只允许复用
现有 action transaction、request position/source 与 tier-local paired state，将连续物理前缀 token 损失作为
主反馈、恢复成本作为确定性次级比较；禁止新常驻 heap、完整 closure index、第三专家和参数矩阵。先完成静态调用
链审计并一次性实现，再只运行 Mixed 与 LongDoc 两个冻结固定点；LRU 数据面、trace、arrival、模型和 geometry
未变时继承本轮合格 LRU，不重复运行。

## 2026-08-16 连续物理前缀反馈实现状态

正式 `regret2_two` 已收敛为 `LRU + reuse_prefix + continuous_prefix_v1`。请求结束时直接从已有权威位置和
历史复用标记计算从位置 0 开始的连续可复用块数；Regret2 对每个 request/action/expert 只取最早 recompute cut，
以连续 token 损失为主分量、`recovery_cost_v2` 为次分量，并按 tier 独立衰减。选择严格按两分量词典序执行，
全零仍选 LRU。该路径不新增常驻索引；临时 `regret2_recency` arm 和 resident-index recency 队列已删除，第三专家、
ERC 与 `physical_hit_cost_v3` 不进入正式 arm。

下一固定点只运行 LongDoc 候选并继承已合格冻结 LRU：连续物理复用率 `61.14%`、总 token 吞吐
`6140.27 token/s`。候选必须同时满足连续物理复用率至少 `59.59%`、吞吐至少冻结 LRU 的 `97%`
（`5956.06 token/s`），且 output、tier、排空、scored physical 等全部资格有效，才继续 Mixed；任一条件失败即在
该固定点停止，不追加参数、seed、rate、容量点或其他反馈 gate。

本轮唯一一次聚焦 pytest 原始结果为 `414 passed, 3 failed, 20 warnings`；正式 `continuous_prefix_v1`、policy、
SSD、resident index、arm/runner 与 expected-recovery 均通过。三项失败只来自 dormant v3/ERC 测试对已取消语义的
固化：二/三专家 base budget 必须同轨、v3 必须按旧 v2 shadow 学习，以及三专家 takeover 必须等同正式二专家。
这些交叉兼容断言已静态删除或收窄为仍有效的反馈分数合同；按要求不运行第二轮 pytest。dormant v3/ERC 实现因
物理删除会扩大本轮范围而保留，但正式 arm、选择热路径和状态更新均不进入这些分支。

## 2026-08-16 连续前缀反馈首轮固定点与根因修复

LongDoc 首轮候选全部资格有效，但未达到主指标停止线：连续物理复用率为 `55.27%`，低于旧二专家的
`58.59%` 与冻结 LRU 的 `61.14%`；总 token 吞吐为 `6140.14 token/s`，mean TTFT 为 `144.45 ms`，
外部恢复为 `8360` blocks，抢断为 `0`。候选进一步减少搬运和等待，却把 GPU reuse 接管增至 `283/468`，
SSD reuse 接管增至 `1035/1038`，证明反馈实现存在 runaway，按停止条件没有运行 Mixed。

两份独立静态审计一致定位到 epoch 归因缺陷：action 保存驱逐 incarnation 的旧 epoch，而真实 recompute 在
反馈前先分配新 epoch，旧 action 因此被 `epoch_mismatch` 删除。被选 reuse 导致的真实前缀损失被系统性抹掉，
未选 LRU 的动作时反事实却仍可能保留，词典序优势随即错误锁存到 reuse。当前最小修复在 request/content 下保存
重算前 epoch，并只把它传给 Regret2 recompute 反馈；普通命中和重新物化后的 resident 继续使用新 epoch，
不放宽 epoch 匹配，不修改损失公式、阈值、专家或 planner。

当前唯一任务：聚焦验证并提交该因果 epoch 修复，然后只重跑相同 LongDoc SAVER 候选，继续继承冻结 LRU。
通过条件仍为连续物理复用率至少 `59.59%`、吞吐至少 `5956.06 token/s` 且全部资格有效；通过后才运行 Mixed，
未通过则停止 `continuous_prefix_v1`，不追加参数矩阵。

因果 epoch 修复后的 LongDoc 与 Mixed 固定点均已通过全部资格。LongDoc 的 LRU/旧二专家/当前二专家连续物理
复用率为 `61.14%/58.59%/61.87%`，总 token 吞吐为 `6140.27/6140.17/6140.00 token/s`，mean TTFT 为
`197.86/159.91/162.90 ms`，外部访问为 `578.84/680.11/641.96 us/block`，抢断为 `14/0/0`。当前实现比
LRU 提高 `0.72` 个物理命中百分点并改善 mean TTFT `17.7%`；比旧二专家提高 `3.28` 个命中百分点，TTFT
小幅退化 `1.9%`。

Mixed 的三臂连续物理复用率为 `55.00%/54.94%/57.34%`，总 token 吞吐为
`5220.96/5218.52/5222.66 token/s`，mean TTFT 为 `601.64/575.67/543.29 ms`，外部访问为
`1129.20/1208.76/1101.64 us/block`，抢断为 `31/31/23`。当前实现比 LRU 提高 `2.34` 个命中百分点，
吞吐提高 `0.03%`，mean TTFT 改善 `9.7%`，外部访问改善 `2.4%`；相对旧二专家也四项同时改善。

当前正式策略候选因此保留 `LRU + reuse_prefix + continuous_prefix_v1`。以上仍是 WSS=576 的固定点命中与性能
证据，不能冒充跨请求有效上下文扩展倍数；下一阶段先盘点其余正式业务场景是否已有同数据面、同 runner 的可继承
LRU 工件，再以最少新增运行完成分场景五指标锚点，并对通过锚点的场景执行容量边界搜索。不得跨场景求平均。

## 2026-08-17 六场景锚点矩阵断点

已完成且不重做：Multi-doc RAG 的同输入、同资源 WSS=576/n800 两臂均通过输出、tier、排空与物理统计资格。
LRU/当前二专家的连续物理复用率为 `30.72%/29.38%`，总 token 吞吐为
`3149.45/3155.16 token/s`，mean TTFT 为 `1189.21/1096.65 ms`，外部访问为
`1172.29/1698.52 us/block`，抢断为 `221/150`。当前策略提高吞吐 `0.18%`、改善 mean TTFT `7.8%`、
减少抢断 `71` 次并降低峰值 RSS `8.9%`，但物理复用下降 `1.35` 个百分点、外部访问延迟增加 `44.9%`；
该场景暂记真实取舍，不在其余场景完成前调参。

Multi-turn RAG 的首条 LRU 并非策略失败：800 个请求全部终态、服务端 Running/Waiting 均为零、SSD store
提交与完成数相等，但最后一个请求完成时异步工作已经排空，scheduler 不再进入下一次 `on_schedule_end()`，因此
缺少最终 `native_run_quiescent` 事件并使 driver 超时。manager 现在会在 request-scoped 清理结束后复用既有
quiescence 判定；有 pending work 时仍由后续 schedule step 发事件，无 pending work 时直接闭合。

修复后的同点运行已证明 quiescence 问题闭合：800/800 请求完成，最终 barrier 有效。该运行随后暴露了独立的
output oracle 缺陷。并发 measured target 与旧 GPU reference 文本发生数值分叉；旧 isolation 虽复现出相同
文本，但 external 与 GPU reference 分别命中 `208/1152` tokens，并非同边界，既不能判定数据面错误也不能作为
正确性豁免。当前 isolation 改为按 measured target 的实际缓存边界执行 external full prompt、独立 salt 的 cold
boundary prime、同 salt 的 full GPU reference；只有两侧缓存边界、prompt/output、文本和 CPU/SSD source
遥测全部一致才可消解原并发 target 的数值分叉。该合同的完整 runner bridge 回归为 `75 passed`。

当前唯一任务：提交并同步上述同边界 output isolation 修复，在新代码绑定的结果根目录只运行尚未完成的 Multi-turn RAG、Long
Chat、Tool Agent、Coding Repository Agent 与 Shared-prefix Fan-out 两臂锚点。已完成 Multi-doc 不重跑；
LongDoc 与 Mixed 继续继承已闭合工件。下一步在八个业务场景锚点齐全后一次性做结构性归因，只对能改变容量边界
结论的策略根因改动，再选择容量轴点。停止条件是任一运行出现真实输出、tier、排空或物理归因失败；此时保留该
failure 并先修根因，不追加参数矩阵。

静态结构审计还确认了 `continuous_prefix_v1` 的请求内重复归因：同一 feedback request 的多个历史 action
分别计算完整 `scope-cut`，会把已经被更早缺口遮蔽的后续后缀再次计入 primary loss。当前实现改为按 tier/expert
只取请求内全局最早 cut，并把两侧 loss 分别归给对应 owner action；恢复成本仍按 action 累加，action clock、
decay、阈值与 `reuse_prefix` 排序不变，也不增加常驻状态。两个独立 feedback request 仍各自计损；原先把一个
请求与两个请求比较的测试已改为同 request 的 staging-order 等价测试。完整 Regret2 v2 文件回归为 `79 passed`。
正在运行的五场景矩阵仍使用修复前候选，只作为该缺陷的跨场景诊断；其 LRU 数据面未变，可冻结复用，去重后的
SAVER 只复测会改变结论的场景。

修复前跨场景诊断已经闭合三个新锚点。Multi-turn RAG 的 LRU/SAVER 连续物理复用率为
`34.15%/38.64%`，吞吐为 `6445.26/6298.72 token/s`，mean TTFT 为 `2217.20/1354.43 ms`，外部访问为
`2369.40/1097.14 us/block`：SAVER 提高 `4.49` 个命中百分点，以吞吐下降 `2.27%` 换取 mean TTFT 改善
`38.9%`、外部访问改善 `53.7%`。Long Chat 的命中和吞吐分别提高 `0.50` 个百分点和 `1.57%`，但 mean
TTFT 与外部访问分别退化 `24.6%/63.4%`，是 prefix-loss 去重修复必须收敛的主要退化点。Tool Agent 的
修复前候选诊断为命中提高 `1.72` 个百分点、吞吐下降 `0.03%`、mean TTFT 退化 `1.13%`、外部访问退化
`10.3%`、抢断减少 `7` 次；800 请求及数据面均完成，但旧 output oracle 因 GPU-local target 命中 192 tokens、
通用 reference 命中 960 tokens 而误拒绝。

output isolation 现已区分两条同边界证明路径：GPU-local target 必须与按实际 target boundary prime 的 GPU
reference 在 cached tokens、prompt/output 和文本上完全一致，且 target/prime/reference 均无外部来源；external
路径仍要求 external row 与 GPU reference 同边界同文本并真实观测 CPU/SSD load。只有 strict external 路径可
消解并发 target 文本分叉，GPU-local 路径只消解旧 reference 的边界不一致。完整 bridge 回归为 `80 passed`。

下一步先同步 prefix-loss 去重与 GPU-local oracle 修复；Coding Repository Agent 和 Shared-prefix Fan-out 只补
冻结 LRU，随后使用各场景已物化的同输入与冻结 LRU reference 顺序运行最终 SAVER。此前 LongDoc、Mixed、
Multi-doc、Multi-turn RAG、Long Chat 和 Tool Agent 的 LRU 不重复。

## 2026-08-17 最终锚点执行与共享内存故障

请求内 prefix-loss 去重后的 Coding Repository Agent 两臂均通过全部资格。LRU/SAVER 的连续物理复用率为
`76.10%/76.59%`，总 token 吞吐均为约 `3204.4 token/s`，mean TTFT 为 `182.22/113.61 ms`，外部访问为
`859.39/821.21 us/block`；SAVER 在最后高压窗口把命中率从 `48.23%` 提高到 `58.83%`，同时降低 RSS、CPU
和写入量。该结果保留为在线学习随压力增长转强的正式锚点证据。

Shared-prefix Fan-out 的冻结 LRU 已通过全部资格：连续物理复用率 `75.74%`，总 token 吞吐
`6616.36 token/s`，mean TTFT `477.53 ms`，外部访问 `1589.06 us/block`。随后 SAVER 在 EngineCore 初始化时
因 worker `SharedOffloadRegion` 的 `MADV_POPULATE_WRITE` 返回 `EFAULT` 而退出，未产生策略结果。静态审计确认
192-block mmap 的地址、长度和页边界正确；真实根因是 `/dev/shm` 中 107 个无进程引用的旧 vLLM mmap 文件占用
约 `48.318 GB`，仅剩 `4 KiB`，不是策略或 allocator 地址错误。

当前实现为锁定 vLLM 的 `SharedOffloadRegion` 增加默认开启的 `populate_write` 参数，只有 SAVER 的 scheduler/
worker region 明确关闭启动期 eager populate；mmap 布局、按需缺页、allocator 和 CPU offload 数据语义不变。
聚焦回归为 `1 passed, 2 warnings`，patch 正反应用、compile/import 与 diff-check 通过。下一步在确认没有进程或
映射引用后逐个删除这 107 个已审计残留文件，更新云端锁定 vLLM，再只重跑失败的 Shared SAVER；通过后由同一个
实验代理继续 Tool、Long Chat、Multi-doc、Multi-turn、LongDoc、Mixed 的最终 SAVER 固定点，冻结 LRU 不重跑。

共享内存修复后的 Shared SAVER 已完成并通过 strict-external、同边界 GPU reference、tier、排空与物理统计资格。
相对冻结 LRU，连续物理复用率下降 `0.38` 个百分点、吞吐持平，但外部访问与 mean TTFT 分别退化
`202.2%/301.1%`；reuse-prefix 在该点接管 370 次。该结果是正式的高 fan-out 深层恢复退化证据，待八场锚点
收齐后与其他场景一次性做结构修复，不在场景之间调参。

Tool Agent 的首个最终候选 800/800 请求成功，tier 与排空有效，但预注册 ordinal 171 在 SAVER 轨迹中没有复用，
使 probe 无缓存边界并连锁产生 `probe_request_failed` 与 `gpu_reference_not_cached`。这不是输出错误：同一 run 中
ordinal 178 起已有多个成功、无抢断且真实完成 initial CPU/SSD load 的 scored 请求。output correctness 是每臂
数据面资格，不要求不同策略恰好保住同一业务请求；跨臂公平性仍由完整同 trace counter 保证。runner 现按 scored
顺序选择最早一个成功且实际完成 initial CPU/SSD physical load 的请求作为 isolation target，记录实际 ID，并删除
预注册 ID 必须被复用/必须跨臂一致的门槛；strict-external 与同边界 GPU reference 要求不变。runner bridge 回归
为 `80 passed`。下一步只重跑 Tool SAVER 闭合 output isolation，通过后继续剩余五场。

Tool v2 的 800 个请求仍全部成功，但旧 GPU reference prime 错误发送完整 target prompt，使 reference 命中 960
tokens 而 measured target 只命中 752；现已改为只 prime measured target 的完整 cached boundary，并用同 salt 的
full prompt 生成 GPU reference。prime 只负责建立边界，输出为诊断；measured target 与 GPU reference 仍严格比较，
已闭合的 strict-external 路径仍可消解 vLLM 默认在线 batching 的 target 数值分叉。

同一 run 还暴露 ordinal-based eligible LCP 不适用于并发 burst：ordinal 95 虽在 manifest 中晚于 ordinal 89，
却因无依赖而更早实际 dispatch、terminal，并合法提供 752-token native GPU prefix。另一个 640-token native 命中
在冻结 LRU 与 SAVER 中来源、输出和 token 数完全一致；新 runner 的离线 ordinal 门槛却只否决候选，造成不对称
资格。当前已删除 `api_cached_tokens_exceed_eligible_lcp` 及其 ordinal cap；GPU-local 继续取 vLLM 首次 native APC
lookup，continuous 指标仍按 eligible token 上限计数，external 仍要求完整 payload、真实 load、KV group、source
与位置全部有效。相关 runner bridge 回归为 `79 passed`。下一步在新结果根完成 Tool 的最后一次资格复验。

## 2026-08-17 八场最终锚点与请求级反馈 owner

修正后的 Tool、Long Chat、Multi-doc RAG、Multi-turn RAG、LongDoc、Mixed 六场均完成 800/800 请求并通过
output、physical、tier、排空和 event barrier；此前 Coding 与 Shared 也已闭合，八个业务场景锚点齐全。相对
冻结 LRU 的连续物理复用差为：Tool `+0.30pp`、Long Chat `-0.42pp`、Multi-doc `-3.80pp`、Multi-turn
`+8.15pp`、LongDoc `-0.12pp`、Mixed `-3.43pp`、Coding `+0.48pp`、Shared `-0.38pp`。六个新点的吞吐
均持平或提高、mean TTFT 均改善；但 Multi-doc 外部访问退化 `83.3%`，Shared 外部访问与 mean TTFT 分别退化
`202.2%/301.1%`。这些是 WSS=576 锚点，不是有效上下文扩展倍数；容量轴尚未运行。

八场事件与源码结构审计确认共同根因：旧 `continuous_prefix_v1` 只在单 tier/request 内去重，同一业务请求的
GPU/CPU/SSD action 仍可各获一次 prefix/recovery credit；Multi-doc 有 191 个请求同时出现多 tier 计划选择。
次级 recovery cost 也按每个 action 累加，使多个 tier 能被同一请求重复授权偏离 LRU。这与 Multi-doc/Mixed 的
命中损失及 Shared 的深层恢复一致；未发现 selected/applied 生命周期不闭合。

当前实现将连续前缀反馈改为全请求唯一 owner transaction：每个 expert 跨全部 tier 只取最早 recompute cut，
同 cut 取最新 applied action；只有两专家 owner 同 tier 且两计划都实际参与时才形成一次 paired update。primary
与 secondary 只使用各自 owner action 的值，合成一次差值并归到较新的 owner clock；跨 tier、缺少任一端或
non-owner action 均不获 credit。同一 feedback request/tier 只衰减一次，两个独立 request 仍分别学习。
`recovery_cost_v2`、`physical_hit_cost_v3`、专家、选择阈值、action clock、last-copy 与三级迁移均未改。
直接反馈回归为 `82 passed, 2 warnings`。

下一步只同步该候选并运行三个固定点：退化场景 Multi-doc、Shared，收益护栏 Multi-turn；三者继续继承冻结 LRU。
停止条件是任一资格失败，Multi-doc 命中仍低于 LRU `0.5pp` 以上，Shared 外部访问仍高于 LRU `25%` 以上，或
Multi-turn 命中优势低于 `+5pp`。通过后才决定是否运行容量轴，不追加参数矩阵。

请求级 owner 的首个 Multi-doc 固定点已完成数据面与物理统计，连续物理复用由旧候选相对 LRU 的 `-3.80pp`
翻转为 `+2.09pp`，吞吐提高 `0.15%`、mean TTFT 改善 `66.0%`、抢断从 221 降到 30；但旧 isolation 无法
重建 measured target 的 928-token 边界，只从 formal run 残留 tier 找到 96 tokens，因而 output qualification
未闭合。该结果证明策略主修复方向有效，但在新 isolation 通过前不作为正式候选结论。

output isolation 现使用独立 salt 的可控五阶段序列：reset 后 prime measured boundary，发送覆盖 GPU 容量的
一组整块对齐 filler 让该边界经正常 victim hook demote，再请求同 salt full target；随后再次 reset，并用另一 salt prime
同边界后生成 GPU reference。strict-external 要求 external load 的 logical positions 精确覆盖整个 boundary、
CPU/SSD source 与 telemetry 有效，其他 prime/filler/reference 均无 external load，且 external 与 GPU reference
的 prompt/output/text 完全一致。该路径不再依赖正式 run 结束时的偶然 tier 残留，runner bridge 回归为
`85 passed`。

第一次重跑发现单个 2560-token filler 超过当前 1439-token `max_model_len`，因此正式 800 个请求虽再次完成并保持
命中 `+1.13pp`、吞吐 `+0.14%`、mean TTFT 改善 `67.0%`，isolation 却在 demotion 前即因 filler HTTP 400
停止，不能计为合格候选。现按每个请求可容纳的完整 block 数拆分 filler；当前 geometry 为 89+71 blocks，合计
压力仍精确等于 160 个 GPU blocks，且不保留旧单 filler 格式。下一步只重跑 Multi-doc 请求级 owner 固定点；
资格通过后继续 Shared 与 Multi-turn。

拆分后的 Multi-doc 重跑全部资格通过，但共同 w02--w06 连续物理复用相对旧冻结 LRU 为 `-2.08pp`；吞吐
`+0.14%`、mean TTFT 改善 `66.7%`，external 平均访问延迟退化 `48.1%`。同一候选三次正式段曾分别为
`+2.09pp/+1.13pp/-2.08pp`，因此按停止条件未启动 Shared 与 Multi-turn，并转入执行语义对账。

对账确认三轮 trace、manifest、events、argv、geometry、模型与 800/800 请求一致，但不是同一源码版本；更关键的
benchmark 缺陷位于 `replay()` 的客户端 semaphore。请求到达 canonical deadline 后仍等待前序请求完成才真正
提交，导致慢臂反向改变后续 arrival 和 batch composition：旧冻结 LRU 最大 dispatch lag 约 26.9 秒，候选约
0.34 秒，实际并发和 terminal 顺序也不同。plan selected/applied 始终成对，1085--1299 次计划波动来自不同执行
轨迹，不是 transaction 丢失。output isolation 在 formal metrics 快照之后运行，不会回写正式命中。

当前已移除客户端 semaphore，请求在 canonical deadline 直接提交；依赖等待、phase barrier 和服务端
`max-num-seqs` 保留。聚焦 runner 回归为 `85 passed`。该修改改变了 LRU 可见执行语义，因此旧冻结 LRU 与三轮
候选仅保留为历史诊断，下一步在同一修复版本、同一输入上只运行一次 LRU 与一次请求级 owner Regret2，再决定
是否继续 Shared 与 Multi-turn。

新语义下的 LRU 首次运行完成 800/800 请求，physical、tier、barrier 与 quiescence 均通过，但 output isolation
未产生 external replay，故按资格停止且未启动 Regret2。静态事件对账确认实际 GPU override 与 runner 均为
160 blocks；问题是 vLLM APC victim hook 的单次窗口最多 64 blocks，而原先 89+71-block filler 都走了大请求的
原生 free-list 路径，绕过 `prepare_native_victims/close_native_victims`。prime 虽被挤出 GPU，却没有经 SAVER
demotion，external replay 因而为 cold；这不是 target payload、salt 或容量不足。

isolation filler 现同时受 `max_model_len` 与 64-block victim window 限制，160-block geometry 拆为
64+64+32 blocks，总压力仍精确不变且每片都进入正常 victim hook。聚焦 runner 回归仍为 `85 passed`。下一步
重新启动同版本 Multi-doc LRU/Regret2 公平 A/B；这次 LRU 故障工件仅用于诊断，不作为冻结基线。

同版本 canonical-arrival Multi-doc 公平 A/B 已全部合格。两臂均为 800/800 请求，正式 output、physical、tier、
barrier、quiescence 与 process identity 通过；普通 GPU reference 已闭合，因此 `output_isolation=null` 是预期
路径。Regret2 相对 LRU 的共同 w02--w06 连续物理复用为 `32.3680% vs 24.4001%`，提升 `+7.9678pp`
（相对 `+32.65%`）；全程为 `+5.1975pp`。吞吐提高 `0.10%`，external KV 平均访问延迟降低 `4.79%`，
mean TTFT 退化 `6.30%`；RSS、CPU、write、GPU 分别降低 `2.61%/5.74%/6.88%/0.84%`，storage 相同，
preemption 均为 38。逐窗口差为 `+12.01/+5.21/+13.44/+12.50/-5.92pp`，最终 w06 仍是后续优化线索。
两臂 dispatch lag mean 仅差 0.221ms、p95 基本相同，旧客户端闭环已消失。下一步在同一版本运行 Shared-prefix
新 LRU/Regret2 A/B；因 arrival 语义已改变，不继承旧 Shared LRU。

Shared-prefix 新 LRU 完成 800/800 请求且 formal physical/tier/barrier/quiescence/process 均通过，但动态目标的
1488-token external 输出与 GPU reference 不同，五阶段 isolation 又未能重建外层来源，故资格失败并停止。
`max_model_len=1535` 来自该场景的 1503 prompt + 32 output，是正确 profile，不应套用 Multi-doc 的 1439。

事件对账发现 93-block isolation prime 触发 deferred store frontier：首 64 blocks accepted，后 29 blocks 以
`outside_store_frontier` 拒绝；单请求 prime 无法完整物化长边界。现为 tiering manager 实现 quiescent external
reset：释放 promotion/load/transfer 引用，关闭并按原配置重建 run-scoped SSD，清空 CPU policy/coordinator 与
请求状态；GPU 仍由 vLLM native reset。runner 在 formal metrics 快照后使用 `reset_external=true`，并将 external
与 reference prime 都改为同 salt 累计增长链；93 blocks 为 64+29，两步分别等待现有 native quiescence barrier。
isolation 工件直接收敛到 prime step 数组，不保留旧单 prime 格式，strict source/boundary/output 资格不放宽。
相关 manager/runner 聚焦回归为 `88 passed, 2 warnings`。下一步只重跑受影响的 Shared LRU；其完整合格后才运行
同版本 Regret2。

Shared LRU 复验确认 external reset、64+29 growth prime 与 quiescence 均实际执行；第二 prime step 命中前
1024 tokens，但 external replay 仍只能恢复 positions 0--63。事件级根因位于 adaptive store frontier：旧实现以
绝对 `token_start < 1024` 判定，已有 64-block GPU prefix 后，新增 suffix 从 token 1024 开始，28/29 blocks 被
`outside_store_frontier` 错误拒绝；仅 1 block CPU store complete，无法形成连续外层前缀。Long Chat 的 19 条
growth edge 中 11 条超过 64 blocks，Multi-turn 的 24 条中 8 条超过，正式 workload 同样受到影响。

当前 frontier 仍保持每次 64-block 上限，但起点平移到该请求已观测的连续 `initial_gpu_prefix_blocks` 之后；cold
大请求仍只接收首 64 blocks，已有 64-block prefix 的 29-block suffix 则接收 positions 64--92。该修复不改变
last-copy、Regret2、专家、迁移或资源上限。策略与 manager 实际 prepare/complete store 链的聚焦验证为
`4 passed, 2 warnings`。下一步再次运行 Shared LRU/Regret2 同版本 A/B；若通过，再验证 Multi-turn 收益护栏。
