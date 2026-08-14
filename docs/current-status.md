# DDL-SAVER 当前状态（2026-08-14）

## 2026-08-14 业务 workload v3 里程碑

正式 workload 已从机制型“3+1”重构为 8 个真实跨请求业务场景、2 个退化护栏和独立 active-KV 轨道。
LongDoc、单/多轮 RAG、长对话、工具 Agent、Coding Agent、shared-prefix fan-out 与混合生产拓扑都包含
完整请求依赖、冷热污染、暂停返回、热点漂移或恢复成本差异；原三个机制压力已作为正交维度注入多个场景。

硬件 tier profile 与 working-set 容量轴完全分离。每个 profile 有 10 个正式 sweep 点，覆盖三个层级边界的
before/at/after 与 overflow；容量边界只能由原生 runtime 资格从小到大连续验证，anchor 和 manifest 不自报
策略收益。arrival 使用 trace-global offset 与显式 window barrier，禁止 phase rebase；event 生成改为单遍
iterator，1,536,000 events 的验证峰值 RSS 为 16,424 KiB。

主审复跑 35 项 v3/语义测试通过；子任务另完成 5,325/5,325 全轴构建、3,000 请求物化和百万事件压力
验证。正式定义与生成方式见[业务 workload v3](business-workloads.md)。

## 2026-08-14 GPU 有界第三专家里程碑

positive-risk ERC 已从“只影响 CPU/SSD”修复为可进入 vLLM 原生最多 64 个 GPU victim 的动作窗口。
规划器只使用窗口内完整、无重复、已有完整 CPU primary 且恢复成本有限的逻辑组；copied/unique last-copy
分区各自保持 LRU 已确定的释放配额，不能跨分区借 risk budget。合并计划还需精确释放、总风险不超预算、
动作严格不同，并且 expected loss 同时严格优于 LRU 与 reuse-prefix，之后仍由 Regret2 仲裁，不 direct
takeover。

native handle/key/block 映射必须一一对应；blank 保留原物理位置。候选与原生动作等价时返回 native 路径且
丢弃 selection token；selected/applied 不一致、重复或不完整 group 都 fail-closed，不更新 Regret2/ERC。
主审复跑 193 项 expected-recovery/feedback 测试和 10 项新增 GPU 映射门禁通过。完整 GPU hook 套件另有 6 项
既有 prefix-closure 回调测试因本机 conda 内已安装的 vLLM 0.23.0 补丁版本落后而失败；正式本地/云端运行前
必须重新应用仓库锁定补丁并通过 28/28，不能忽略。

该里程碑证明第三专家已进入关键 GPU 动作空间，不等于已经产生性能收益；收益与热路径开销必须由新 8+2
原生矩阵验证。

## 2026-08-14 benchmark evidence 里程碑

已冻结 workload token/APC 身份、三臂注册和 native 结果内容封印的底层合同。正式比较只能按
`lru`、`regret2_two`、`regret2_three` ID 选择完整策略臂，不能通过自由 server 参数伪造同名基线；
trace 身份覆盖精确 token ID、cache domain、全局到达顺序、scored windows 与完整 data plane。结果封印
重新读取 `result.json`、`requests.jsonl`、全部事件、日志和可选 probe/isolation/shadow 工件，拒绝
symlink、特殊文件和观测到的并发修改，并支持结果目录整体搬迁。

64 项主审回归通过。该阶段只冻结证据接口，尚未声称新性能结果；旧 runner 的自由参数、phase 时钟重置和
路径型 run contract 正在由 v3 注册入口替换。完整威胁边界见[正式 benchmark 证据合同](benchmark-evidence.md)。

## 2026-08-14 prefix-closure shadow 里程碑

已接入恢复成本感知完整前缀价值的第一阶段观测桥，但仍保持 **shadow-only、默认关闭**。它从锁定的
vLLM 0.23.0 GPU APC 生命周期、CPU primary 与 SSD catalog 收集权威逻辑位置、完整 KV group 和
ready/not-ready 转换，构建有界的 committed prefix index；当前只输出 successor groups/tokens/bytes
及 censor 原因，不参与 admission、victim 选择或 Regret2 权重更新。

独立审计发现并已修复四项问题：shadow-only GPU 回调曾污染 live policy 状态；重复 GPU 物理 block 的
首个副本逐出曾被误报为内容消失；request metadata overflow 曾静默保留不完整 index；position/capacity
censor 曾未进入汇总。现在 lru、chain、regret2 的 off-vs-shadow 差分测试要求所有非 adapter 状态、动作、
victim、admission 与 takeover 完全一致；overflow 粘性 fail-closed，只有显式 reset/repopulate 才恢复。

该阶段通过 90 项聚焦测试，补丁对 pristine vLLM 0.23.0 的 `git apply --check --whitespace=error-all`
通过。它是后续 bounded GPU 第三专家的可信特征基础，**不是性能收益，也尚未晋级 online**。下一步先完成
8+2 workload 与执行 evidence 的正式接线，再基于 shadow coverage/独立性门槛决定在线接管。

## 2026-08-13 最新固定点（优先于下方历史记录）

本阶段已经完成 feedback-v2 热路径修复、expected-recovery-cost（ERC）第三专家实现、原生多场景验证，以及
CPU source-slot exchange 根因实验。当前可保留的生产基础是：

`last-copy deterministic placement -> global safe promotion -> per-tier Regret2`

- 普通 Regret2 promotion 先使用全局 resident index 查找完整、未引用、未保护且 backing-safe 的精确受害组；
  找不到时才进入原 source-slot exchange。该修复不丢最后副本，也不依赖阈值。
- 实验性 last-copy destructive promotion 默认关闭。即使显式打开，也只允许全交换事件中的完整 cold one-shot
  组，不能由在线专家分歧或固定请求大小直接授权。
- ERC 的 `shadow` 继续使用完整 feedback-v2 clean/abort 事务；生产 `online` 仅在 source maturity/deep-tier
  guard 通过后构造 GPU ERC 计划，并复用已有 physical reuse/seen/age，避免维护完整 shadow ledger 和
  CPU/SSD recovery heap。`online` 仍为显式实验模式，不是默认策略。

当前提交的原生结果如下；各 A/B 均使用同一 Qwen3-4B、FP8/Triton、3 RPS、GPU/CPU/SSD=
`160/192/224 blocks`，480/480 成功且输出资格通过。

| trace / mode | continuous physical | goodput | mean/P95 TTFT |
|---|---:|---:|---:|
| long off | `51,760/95,232` | `2.99854` | `54.93/98.52 ms` |
| long online（轻量、前置门控） | `51,776/95,232` | `2.99886` | `53.46/100.09 ms` |
| stable-RAG off | `51,488/52,224` | `3.00157` | `37.90/55.78 ms` |
| stable-RAG online（旧完整 ledger） | `51,568/52,224` | `3.00164` | `38.35/56.84 ms` |
| scan-drift off | `55,296/58,368` | `2.99995` | `45.59/67.52 ms` |
| scan-drift online（轻量、前置门控） | `55,296/58,368` | `3.00010` | `47.01/66.33 ms` |

关键判定：

- 全局安全 promotion 将 long 两专家基线从此前 `48,672` 提升到 `51,760`，增量 `3,088 tokens / 6.34%`；
  branch 固定点为 `87,440/102,544`，相对 LRU `78,848` 提升 `10.90%`，但 source-slot exchange 仍使
  mean/P95 TTFT 达 `75.94/164.65 ms`，分支尾延迟尚未解决。
- scan-drift shadow 有 705 个 action、649 个 paired action、287 个 strict-new action；ERC loss
  `0.08413`，优于最佳现有专家 `0.10583`，反馈优势 `20.50%`。coverage/censor 为 `92.06%/7.94%`，
  主要来自 `34` 个 epoch mismatch 与 `22` 个 tail censor，因此反馈信号有价值但 shadow gate 尚未全过。
- online 在 long/stable-RAG/scan-drift 分别实际选择 ERC `81/230/84` 次，证明动作独立性；但 physical
  增量仅 `+16/+80/0 tokens`，未达到显著命中晋级门槛。轻量化后延迟已基本非退化，因此保留实验实现，
  不设默认，也不删除 feedback-v2/shadow 基础。
- 固定 missing-block 阈值的 destructive promotion、无约束 Regret2 last-copy 删除和 SSD exchange
  流水化均已证伪。流水化虽把 branch P95 从 `164.65` 降到 `152.43 ms`，却使 physical 降至 `85,472`
  且增加大量并发事务代码，已完整撤回。不得继续扫描阈值或放宽到专家分歧也删除最后副本。

下一阶段只允许两条路线：一是降低 shadow 的 epoch/tail censor，并研究把反馈优势转成有置信度的选择性接管；
二是在不覆盖 SSD source slot 的前提下重构 promotion 数据面。不得再次用固定请求大小阈值、盲目线程化或
direct SSD→GPU 复活已失败方案。

## 已完成且不重做

当前冻结候选为：

`last-copy deterministic placement -> per-tier Regret2 residual learning`

- last-copy 与 source-slot 先处理确定性的三级所有权和迁移事务。
- Regret2 在 GPU、CPU、SSD 分别让 LRU 与 reuse-prefix 两个专家竞争，只选择释放单位相同、完整且
  可立即终结的计划；实际应用后等待 request clean finish 提交反馈，abort 丢弃。
- `lru` 是公平基线，`chain` 是冻结的历史学习对照。二者保持 vLLM 原生 GPU LRU。
- `regret2` 仅在单 KV-group 模式注册有界 GPU APC hook；hybrid 模型保持原生路径。
- active-KV 是独立数据面能力；FP8 是固定表示。两者的收益均不得计入 Regret2 策略增量。

旧 GPU soft-retention、observation-only chain、局部 rank、second-touch、direct SSD→GPU、各类
active-KV 常驻/协同变体及失败的 placement 公式已经退役。原因和精确过程由 Git 保存，不重做旧矩阵，
不靠追加 seed、rate、阈值或同一动作空间内的微调复活。

## 冻结证据

正式固定点为 Qwen3-4B、FP8/Triton、3 RPS、32 output tokens、16-token block、GPU/CPU/SSD=
`160/192/224` blocks。`regret2-long-480` 含 64 个会话、10 个连续 48 请求窗口；前 2 个 warmup，
后 8 个评分，累计完整逻辑工作集为 `768/832/1088/1344/1344 blocks`。

| run | 评分窗口 continuous physical | 全 trace continuous physical | request throughput | mean/P95 TTFT |
|---|---:|---:|---:|---:|
| LRU | `40,960/89,088` | `44,032/95,232` | `2.997461 req/s` | `53.010/102.615 ms` |
| frozen chain | `36,864/89,088` | `39,936/95,232` | `3.000501 req/s` | `40.295/55.346 ms` |
| regret2 | `48,896/89,088` | `52,064/95,232` | `2.998284 req/s` | `58.564/101.962 ms` |
| regret2 repeat | `48,864/89,088` | `52,032/95,232` | `2.998776 req/s` | `56.826/97.263 ms` |

- repeat 相对 LRU 为 `+7,904 tokens / +19.296%`，相对 frozen chain 为
  `+12,000 tokens / +32.552%`；全 trace 相对 LRU 为 `+18.169%`。
- repeat 吞吐为 LRU 的 `100.044%`，mean/P95 TTFT 为 `107.198%/94.784%`，通过
  `95%/110%/120%` guardrail。
- 四个 run 均 `480/480` 成功，physical 与 tier 资格有效。chain 与两次 Regret2 的动态
  `any_external` 探针证明真实 CPU/SSD 完整 load 的 192-token 边界与同服务 GPU reference 一致。
- 首轮 Regret2 有 563 次专家分歧选择并全部应用；GPU/CPU 都实际选择过两种专家，反馈均来自 clean finish。
- 最终 Release 为 `277 passed`，compileall 与 `git diff --check` 通过。

原始工件保留在云端 `/root/autodl-tmp/regret2-formal-20260812` 的 `bundle/`、`runs/` 和 `release/`；
它们未镜像到本 checkout。每个可交接 run 目录包含 `result.json`、`requests.jsonl`、`events/`、
`server.log` 和必要的输出探针。

## 其他已闭合能力

- last-copy pairwise 192 点把全 trace 连续物理 prefix 从 `16,896` 提高到 `24,576`（`+45.45%`）；
  这是确定性放置收益，不是在线学习收益。
- service-qualified working-set lower bound 为 `>=378/132=2.863636x`；C576 的
  `>=4.363636x` 未通过绝对 goodput，不得写成服务能力。
- active-KV 在固定 footprint 下把完整 parent-chain 请求从 159 页扩到 287 页，得到
  `>=1.805031x` lower bound；GPU oracle 的额外资源不计入候选，也不与策略收益相乘。
- 旧 chain 六场景矩阵已有五个正确性合格点正收益或非退化；突发多租户点因输出 oracle 失败为 N/A。

命中率只用物理 token counter；TTFT/E2E 是服务延迟，不冒充 KV 访问延迟。多模型、多硬件、统一官方
benchmark 与任意最大上下文尚无证据。

## 历史阶段：feedback-v2 与第三专家进入前的停止条件

feedback-v2 的反馈正确性和原生非退化资格已经闭合，不再重跑旧消融。当前唯一任务切换为
**expected-recovery-cost 第三专家 shadow 评估**：先证明它相对 LRU/reuse-prefix 具有动作独立性和更低的
归一化反馈损失，再决定是否进入在线选择；shadow 不改变现有两专家动作和原生数据面。

- 固定点：现有 `regret2-long-480`，Qwen3-4B、FP8/Triton、3 RPS、32 output tokens、16-token block、
  GPU/CPU/SSD=`160/192/224` blocks；前 2 个窗口 warmup，后 8 个窗口评分。
- 两专家 feedback-v2 新 baseline：评分/full continuous physical `48,672/51,744`，GPU-local/external
  来源 `224/48,448`；公平冻结 LRU 评分为 `40,960`。后续第三专家在线增量只与该修复后 baseline 比较。
- 已完成离线语义资格：两个开发 trace 的 cost attribution coverage 为 `99.774%/100%`，censor rate
  `0.226%/0%`；v2/v1 评分 physical 均持平。它证明反馈基础可信，不是性能 No-Go。
- feedback-v2 的首次原生实现虽保持 scored physical `48,672`，但 mean/P95 TTFT 为
  `63.53/107.32 ms`，因此当时不能视为合格。request×tier 聚合修复将反馈更新从每 content event
  收敛为每 clean request、每 tier 一次，并保留事务、反事实成本与 abort rearm，mean TTFT 恢复到
  `61.24 ms`，但仍未通过冻结 LRU guardrail。
- 根因消融确认最初的 `legacy_v1` shadow 并未复现冻结 v1：它把 selection loss 按 content event
  衰减，冻结 v1 则按每个 clean request、每 tier 聚合并衰减一次。修复 request-grain 与 clean-order
  后，`legacy_only` 原生 scored physical 为 `48,848`，相对冻结 v1 仅 `-16 tokens`；mean/P95 TTFT
  为 `61.97/101.16 ms`，较错误消融的 `64.83/109.43 ms` 明显恢复，但 mean 仍未通过 LRU guardrail。
- 修复消融与冻结 v1 的 CPU/SSD 恢复为 `27,264/24,288` 对 `28,704/22,912 tokens`，仍有约
  `1,376 tokens` 下沉到 SSD；GPU 专家选择为 LRU/reuse-prefix `170/234`，冻结 v1 为 `77/371`。
  因此剩余根因优先定位事务 candidate 生命周期和 supersession 语义，不再把 v2 成本计时视为唯一热路径根因。
- 独立 exact-v1 ledger 进一步闭合了该偏差：只在消融模式复现 v1 的 clean 后发布、多 candidate ref、
  无 same-tier supersession 与 request/tier 更新时钟。原生 scored/full physical 恢复为
  `48,864/52,032`，GPU 选择 `77/371`、CPU 选择 `18/89`，均与冻结 v1 完全一致；CPU/SSD 来源仅差
  `32 tokens`，goodput 为 `2.99840 req/s`。mean/P95 TTFT 仍为 `61.28/100.08 ms`，相对冻结 v1
  `+7.84%/+2.89%`。该消融当时已排除策略动作和层级位置；后续 diagnostic-only 计时进一步把剩余延迟
  定位为 resident-index 的重复破坏式遍历，并已由下述等价快路修复。
- 原生非退化门槛保持：代表性输出正确且真实完成 CPU/SSD load；评分 continuous physical
  `>=48,376`；请求/Token 吞吐均 `>=95%` LRU；mean/P95 TTFT 分别 `<=110%/120%` 冻结 LRU。
- expected-recovery-cost shadow 必须在两个开发 trace
  上具备足够分歧与覆盖且归一化损失比最佳现有单专家低 `>=5%`，才进入在线固定点。在线增量还需
  相对修复后的两专家 feedback-v2 `>=3%` 且 `>=1,024 tokens`，否则删除在线路径。
- 最终候选才逐步运行四个独立 480 请求长场景；至少 3/4 相对各自 LRU 同时提升 `>=5%` 且
  `>=1,024 tokens`，第四个不低于 `-1%`，并继续满足吞吐与 TTFT guardrail。主固定点只重复一次，
  两次候选结果差异 `<=1%` 且均达标。若中途已经不可能满足 3/4，立即停止剩余矩阵。

实现结果：

- feedback-v2 已将 exact applied action 立即登记为 provisional ledger；action/feedback request 分别执行
  clean/abort，feedback abort 会 rearm；同请求动作不自反馈；chosen、counterfactual 和 overlap 分别按
  事实或动作时 fallback 成本归因；空请求不衰减，缺失/失配显式 censor。
- source cost 使用 complete access 路径的 CPU transfer、SSD worker EWMA 与 recompute EWMA，并按
  recompute cost 归一化；逻辑重计算世代跨三级迁移保持不变，不依赖物理 block ID。
- 按 request×tier 聚合反馈后，原生 scored/full physical 为 `48,672/51,744`，相对冻结 v1 仅
  `-0.393%/-0.554%`；来源固定为 GPU-local/external `224/48,448`，后续热路径优化未改变任何动作或来源。
- diagnostic-only 分段计时定位到真实根因：CPU resident-index 规划被调用 `5,998` 次，累计
  `39.25 s`，但只有 `74` 次进入专家选择。旧 `plan()` 通过破坏/恢复可变堆读取候选，并且 LRU 已失败时
  仍完整扫描 value 堆。非破坏式 heap frontier 保持 pop 顺序、heap、positions、版本和策略时钟不变；
  LRU impossible fast-fail 再跳过不可能改变结论的第二次扫描。
- 最终原生 fixed point 为 `480/480` 成功，输出与 tier 资格有效；scored/full physical
  `48,672/51,744`，吞吐/goodput `2.99877 req/s`，mean/P95 TTFT `55.33/95.80 ms`，mean/P95 E2E
  `341.15/385.59 ms`。相对冻结 LRU，physical `+18.83%`、吞吐 `100.04%`、mean/P95 TTFT
  `104.37%/93.35%`，全部通过门槛；相对修复前 v2，mean/P95 TTFT 改善 `9.66%/3.74%`。
- 单 KV-group GPU selector 快路经动作等价验证后原生无可信收益，已撤回；此前跳过二次 observe 和批量
  resident touch 均改变策略时钟并显著恶化，保持撤回，不再复活。
- 唯一一次根因修复后，同一离线 `2x2` 复跑中：`regret2-long-480` v2/v1 评分 physical 为
  `64,832/64,832`，`regret2-scan-drift-480` 为 `50,560/50,560`，两者增量均为 `0% < 3%`。
  long 的 coverage/censor 为 `99.774%/0.226%`，scan-drift 为 `100%/0%`；capacity censor 均为 0，
  epoch mismatch 从 `1,436/87` 降至 `19/0`。反馈质量门槛通过；命中率持平符合漏洞修复预期。
- 三个新 480 请求长场景及活跃语义测试已经保留，供未来新的结构性策略使用；它们不构成本轮
  performance qualification。

下一步实现 expected-recovery-cost 第三专家 shadow，复用现有 action-time fallback source/cost 与在线复用
信号，不改变当前两专家选择。先做两个开发 trace 的离线 shadow；达到 `>=5%` 反馈优势才进入原生在线候选。
四场景在线矩阵、heldout、容量搜索、800 请求扩展、额外 seed/rate、`M_working-set` 与 goodput 边界
仍不运行。冻结 v1 与修复后 v2 的正式性能证据继续有效。
