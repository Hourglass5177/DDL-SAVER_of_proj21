# DDL-SAVER 当前状态与双专家收尾计划（2026-08-17）

本页是唯一动态状态来源；历史过程由 Git 保存。

## 已完成且不重做

- 8 个业务场景、2 个退化护栏和独立 active-KV 赛道已进入统一生成与原生 runner。
- 正式策略已冻结为 `LRU + reuse_prefix` 双专家 Regret2；第三专家不进入正式 arm。
- last-copy、source-slot、三级迁移、完整 KV group、真实 GPU load、exact-applied 事务和连续物理前缀反馈继续保留。
- 两台 RTX 5090D 云机环境已闭合，原生运行使用 conda 环境中的 CUDA 13.2 compiler。
- 上一批本机完整回归为 `832 passed`；本轮结构重构后必须重新验证，不能直接继承。
- 队友抢占实现已适配当前架构，但不是当前 Shared 结果的根因；只作为后续单变量候选。

## 当前证据与根因

### 最新合格固定点（`492d6a8`，400 requests，WSS 576）

- Shared-prefix：连续物理命中 `80.488% -> 81.251%`（`+0.763pp`），吞吐
  `+0.06%`；mean TTFT `321.1 -> 417.4 ms`（`+29.97%`），外部访问延迟
  `+24.78%`。
- Multi-turn RAG：连续物理命中 `54.366% -> 50.321%`（`-4.045pp`），吞吐
  `-0.26%`；mean TTFT `327.8 -> 323.6 ms`（`-1.30%`），外部访问延迟
  `+26.97%`。
- 两场景均为 clean commit、400/400 请求、280/280 scored、严格 external
  recovery 输出正确；抢占不是退化根因。
- Luna 事件审计显示 GPU reuse_prefix 总接管率为 `66.7% / 65.7%`；Multi-turn
  退化集中在 w03/w04，当时 GPU reuse 份额仍约 `72%--75%`。反馈覆盖 400/400，
  因而问题是仲裁状态迟滞，而不是反馈缺失。
- 当前单 WSS 只能报告固定点命中、吞吐、延迟和资源，不能声称有效上下文扩展倍数。

### 归一化仲裁失败（`e99c812`，已冻结）

- Shared-prefix 连续物理命中 `80.151%`，相对冻结 LRU `-0.337pp`。
- Multi-turn RAG 连续物理命中 `47.414%`，相对冻结 LRU `-6.952pp`，也低于
  `492d6a8` 的 `50.321%`。
- 两臂均 400/400 正确且吞吐稳定，故这是策略退化，不是输出、环境或 runner 失败；
  禁止据此进入 800-request 矩阵。
- `e99c812` 将每次反馈缩放为 `1-decay`，同时每个 clean request 又衰减所有
  tier。稀疏 tier 的有效证据因此被双重削弱；这与历史 `main` 仅在该 tier 收到
  feedback 时衰减的控制律不一致。
- 当前修复恢复 tier-local EWMA：每个 tier 只在收到该 tier 的 clean paired
  feedback 时执行一次衰减与更新。连续前缀归一化目标、恢复成本次级项和 smooth
  WRR 保持不变。
- GPU APC victim 本身不自动创建 CPU demotion 副本；CPU store 是独立完成路径。
  因而 fallback 必须依据动作时已有的 ready GPU/CPU/SSD 副本，不能把未发生的
  hypothetical demotion 当作可恢复副本。

### 本轮静态根因与修复

- `reuse_prefix` 的 suffix-first 次序与历史 `main` 一致，目的是淘汰后缀并保护
  连续前缀，不是排序错误；正式专家继续保留。
- 原仲裁把累计 token 差除以一个 block 后直接 `tanh`，一个小前缀差即可让信号
  饱和；`63/64` 衰减又跨越近一个 workload phase，且只要前缀差非零便完全忽略
  recovery cost。这会把早期优势固化为后续约 73% 的 GPU reuse 接管。
- 新实现将每次前缀差按本请求完整 prefix scope 归一化、按动作数归一化恢复成本，
  使用 `15/16` 衰减，并以“归一化前缀 + 0.2 × 归一化成本”生成平滑 WRR 权重。
  前缀仍是主目标，但成本不再被非零前缀差完全屏蔽。
- quiescence 摘要现在直接包含 Regret2 tier 权重、累计选择和 paired advantage，
  下一轮无需依赖可能缺失的 shutdown event。

### 历史已确认收益

Shared-prefix 的 400-request 诊断结果：

- LRU 连续物理命中：`312064 / 398960 = 78.2194%`
- Regret2 连续物理命中：`327344 / 398960 = 82.0493%`
- Regret2 提升：`+15280 tokens / +3.82996pp`
- 后段窗口提升：`+7.18pp / +8.67pp / +7.69pp`
- 吞吐变化：约 `-0.09%`
- mean TTFT：`227.04 -> 277.50 ms`，退化 `22.2%`
- 平均外部访问延迟：退化 `6.1%`

收益来自真实 CPU/SSD 到 GPU 的完整恢复，不是普通目录或 counter 计数。GPU-local 基本持平，新增收益主要来自 external physical reuse。

历史 `main` 的可复核固定点中，Regret2 相对 LRU 连续物理前缀提升 `7904 tokens / 19.296%`，吞吐为 LRU 的 `100.044%`。该证据说明应恢复历史 `reuse_prefix` 的复用价值语义，而不是放弃双专家。

### 已确认缺陷

1. runner 把理论完整 LCP 强制等同于正式压力轨迹中的实际命中边界。Multi-turn 的理论边界为 72 blocks，LRU 实际命中 64 blocks，因此被错误判为正确性失败；这应是性能结果。
2. formal 请求使用字符串，probe/isolation 使用 token ID，采样参数也没有完全统一，导致输出对照条件不一致。
3. strict isolation 通过后会删除 formal output mismatch，造成 `valid=true` 与 `target_matches_reference=false` 同时出现。
4. 当前 online closure 完全覆盖了历史 `reuse_prefix` 排序，第二专家已经从复用价值专家变成另一套 closure 专家。
5. closure 候选 36735 条中只有 1140 条可用，覆盖率仅 `3.10%`；每内容八 membership 和 sticky taint 使 Shared-prefix 大面积永久失效。
6. closure 在 live policy 与 telemetry 中重复逐候选计算，是明确热路径浪费。
7. promotion 在 CPU 槽不可用且存在其他在途任务时会保留无关请求等待，存在 convoy 风险。
8. LongDoc 缺少真实 section growth、revision/revert；Coding Agent rollback 仍接近线性路径；no-reuse 的十点工作集轴不改变真实 footprint。
9. `context_limit` 同时被误读为 trace 预算、runtime 上限和有效上下文，需要拆清。
10. 第三专家、ERC、reuse_recency、legacy feedback 和旧 runner 兼容路径仍残留大量无效复杂性。
11. continuous-prefix 正式调用把“实际连续物理命中长度”当作反馈 scope；首个缺失事件的位置恰好等于该长度，导致 `scope - cut` 恒为零。主反馈因此没有学习到前缀断裂，只剩恢复成本影响仲裁。这是本轮最关键的策略根因。

抢占不是 Shared 本轮收益或 TTFT 退化的首因：Regret2 的抢断次数反而更少，且两臂使用同一 `sql/fcfs` 路径。

## 当前唯一任务

固定 Luna-max tester 正在两台 5090D 上分别只重跑 Shared-prefix 与 Multi-turn 的 Regret2 arm；
冻结同场景 LRU。主 Agent 已将 `79b8dc6` 部署到两台新的干净实验目录，并纠正输入路径为冻结 LRU
结果内保存的同一 canonical bundle。禁止追加参数扫描或零碎实验。

本机证据：

- tier-local EWMA、Regret2、policy、GPU APC、manager 与 SSD 聚焦回归：
  `197 passed`。
- 本轮只修改仲裁反馈时钟与对应测试；云端复验前不重复全仓测试。

正式矩阵实现已在本地完成收口，尚未在策略固定点通过前启动：

- 系统顺序固定为 `saver → lmcache → native → vllm_apc`；8 个业务场景优先，随后 2 个护栏。
- 每个“场景 × 系统”只运行一条内嵌 progressive scored windows 的长 trace，不再逐 WSS 重启服务。
- 跨请求有效上下文分母固定为 GPU-only vLLM APC；单请求最高有效上下文分母固定为 native GPU-only
  单请求容量，已闭合证据为 `287/159 = 1.805031x`，两种倍率不相乘。
- LMCache 0.4.7 使用官方 `LMCacheConnectorV1` 及 CPU/local-disk 配置；native 关闭 APC，vLLM-APC
  不启用外部存储。四系统各自运行同 prompt 输出探针，不再依赖 native 必须先运行。
- 本轮合并后的完整 `tests/test_saver` 回归已通过，共收集并执行 `496` 项；compileall、两条 CLI help
  和 `git diff --check` 同时通过。

## 实施方案

### A. Runner 与指标语义

- 正式压力请求只记录实际 `cached_tokens` 和 GPU/CPU/SSD 来源，不要求其等于理论完整 LCP。
- 每场景固定一个有业务含义的正确性目标；正确性由独立的同边界 external recovery 与 GPU-resident reference 判定。
- external 与 GPU reference 必须使用相同 token ID、完整 block 边界、输出长度和采样参数，并验证完整 group、位置、来源与真实 GPU load completion。
- 所有执行请求统一使用 token ID；固定 `temperature=0`、`top_p=1`、`top_k=-1`、`seed=0`、`ignore_eos=true`、`add_special_tokens=false`。
- 删除 inherited oracle、fixed-precision-relative、isolation 消除 formal mismatch 等业务兼容路径。
- transport、工件完整性、原生运行资格和 `400/800` reportability 分开记录。
- hit、吞吐、外部访问延迟和资源 headline 使用 scored window；有效上下文按完整容量轴计算。

### B. 正式 Regret2 收缩

正式实现只保留：

- `lru` 与 `reuse_prefix`；
- 每 tier 独立 continuous paired advantage；
- 历史 `main` deterministic smooth WRR；
- exact-applied、clean feedback、逐请求衰减；
- last-copy、source-slot、三级迁移和 chain survival。

`reuse_prefix` 计划固定为：

1. 先执行 copied/unique/backed 与 last-copy 分区。
2. 恢复历史 `main` 的复用价值排序作为基础顺序。
3. 两专家只有在完整合法 group 且释放单位完全相同时才进入仲裁。
4. continuous-prefix 反馈使用“请求完整可评分前缀长度减首个反事实缺口位置”，恢复成本仅作弱次级信号。
5. smooth WRR 保留 LRU 曝光，不允许正优势触发二值全量接管。

直接删除且不保留兼容路径：第三专家、ERC、risk-budget、shadow ledger、reuse_recency、legacy loss、旧反馈模式、二值 takeover，以及对应配置、遥测、测试和废弃源码。

### C. Closure 与恢复热路径

- closure 已改成最近 256 条 clean committed chains 的简单滑动索引；移除旧链时同步移除反向成员。
- 已删除每内容八成员限制和 sticky/global taint。正式 Regret2 不依赖 closure 排序，正式 arm 关闭该诊断 telemetry，避免纯观测热路径影响 TTFT。
- `prepare_load()` 一次生成 recovery batch 描述，completion、SSD recency 和指标直接复用。
- 相同在途块继续加入 shared flight；无相同 flight 且 CPU 无法分配时 fail-open recompute，不因无关 promotion 阻塞整个请求。
- 本轮不做 C++ 重写；先消除已确认的重复计算和调度等待。

### D. Workload、trace 与 scorecard

- LongDoc：加入真实 section growth、revision、旧版本回归和冷热文档竞争。
- Multi-doc RAG：保持真实排列变化，并强化 hot corpus 与冷检索污染。
- Multi-turn RAG：完整历史增长、检索文档增加/替换/重排、暂停返回。
- Long chat：活跃、间歇、休眠会话和共享 system prefix。
- Tool Agent：真实等待时间、失败、重试和 rollback dependency。
- Coding Agent：失败分支从旧父节点继续，不再用线性标签代替 rollback。
- Shared-prefix：固定 old-to-new 过渡和多租户 fan-out。
- Mixed production：八类请求在同一资源池按固定阶段比例混合。
- `context_limit` 改为 `request_context_budget`；native `max_model_len` 从实际最长请求生成并单独记录。
- 跨请求有效上下文只表示 reusable working-set 边界；单请求 active-KV 独立报告。
- 对称护栏保留十点容量轴；no-reuse 只运行一个 overflow 锚点，有效上下文为 `N/A`。
- 场景测试直接检查 tokenized parent、branch、revision、reorder、dependency 和 pause/return，不依赖标签自证。

## 实施工作流

- 主 Agent：Regret2、closure、promotion 热路径与最终集成。
- Luna-max coder A：runner、output qualification、scorecard 和对应测试。
- Luna-max coder B：workload/trace 场景语义、no-reuse 和对应测试。
- 固定 Luna-max tester：主 Agent 冻结 commit、命令和参数后，独占两台云机上的实验
  启动、低频监控、工件读取和关键结果汇总；主 Agent 不重复读取大日志。
- 各 Agent 写入范围不得重叠；主 Agent 对重要交付做一次必要集成检查，不重复全面审计。
- 所有实现合并后统一测试，不在中途启动原生性能实验。

## 验证顺序

### 本机集中验证

1. Regret2 smooth WRR、exact-applied、clean/abort、衰减和 closure fallback。
2. closure 滑动链、前缀破坏排序和缺失信息回退。
3. runner 的实际命中边界与固定正确性边界解耦。
4. 8+2 的真实 token/graph 行为。
5. 完整仓库 pytest、compileall 和 diff 检查各一次。

### 5090D 固定验证

runner 与 workload 语义将变化，因此两场景的 LRU 和 Regret2 均重跑；此后冻结 LRU。

- cloud-1：Shared-prefix，400 requests，WSS 576。
- cloud-2：Multi-turn RAG，400 requests，WSS 576。

`492d6a8` 的两臂已经完成并通过 output isolation、真实 GPU load、输出正确性和
quiescence。当前只替换 Regret2 仲裁状态，因此 LRU 冻结；下一轮仅运行两个 Regret2 arm。

继续条件：

- 两臂零失败，正确性探针、真实 GPU load 和事件排空通过。
- 每场景 Regret2 聚合连续物理命中不低于 LRU 超过 `0.5pp`。
- 两场景后半段学习窗口均高于 LRU，且至少一个场景聚合提升 `2pp`。
- 吞吐不低于 LRU 的 `97%`。
- mean TTFT 与平均外部访问延迟均不超过 LRU 的 `115%`。
- 资源完整报告；除失控增长外不作为当前停止项。

失败后立即冻结，只根据同轮证据完成一次静态根因修复，不做参数扫描。

### 正式矩阵

固定验证通过后再执行：

- 8 个业务场景和对称护栏：十点容量轴；
- no-reuse：一个 overflow 点；
- 每点至少 800 请求；
- 每场景分别报告有效上下文倍数、连续物理命中率、吞吐、平均外部访问延迟和资源占用，并附 mean TTFT；
- 不跨场景平均；
- LMCache 与原生 vLLM APC 留到双专家冻结后的后续矩阵。

抢占候选只在双专家通过后运行一个高抢断固定点；不能改善抢断或主要指标便删除可选 arm，正式策略保持现有 `sql/fcfs`。

## 下一步

1. 完成 tier-local EWMA 聚焦回归并提交推送，同步四台 5090D。
2. 由固定 Luna-max tester 并行复验两个固定点并汇总证据。
3. 若固定点无严重退化，冻结策略并进入正式 8 场景矩阵；若仍失败，按同轮证据只做一次针对性静态修复。
4. 固定点通过后提交并部署四系统 progressive matrix，由固定 Luna tester 分发到四台 5090D；先完成
   8 个业务场景，再运行 2 个护栏。

## 停止条件

- 输出、真实 GPU load、完整 group、事件排空或同边界公平性失败：停止性能解读。
- 连续物理前缀相对 LRU 明显退化：冻结实验并回到策略/closure 静态根因。
- TTFT 或外部访问延迟超过固定 guardrail：先修热路径，不用命中收益掩盖严重延迟。
- 不为无收益候选追加 seed、rate、参数或矩阵。

## 工件与仓库

- 每个方向只保留冻结 LRU、最佳候选和最后失败工件。
- 实验前后检查云端进程、数据盘和工作树；不高频轮询。
- 阶段完成后更新本页与直接相关稳定文档，conventional commit 并推送 `gzy`。
- 任何 Git 或仓库级操作前后检查本地 `AGENTS.md`、`CLAUDE.md` 存在、可读且逐字一致。
