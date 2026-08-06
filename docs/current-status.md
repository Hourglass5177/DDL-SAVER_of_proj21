# DDL-SAVER 当前状态

> 最后核对：2026-08-06。本文是唯一动态状态入口，只保存继续工作必需的事实。实际Git身份以
> `git status --short --branch`和`git rev-parse HEAD`为准；稳定架构见`docs/`，详细证据见
> `docs/analysis/`，历史执行过程由Git保存。

## 1. 快速恢复

### 已完成且不重做

- vLLM公开Offloading接口上的唯一主数据面、CPU primary、SSD次层、promotion、MLT、策略适配和
  物理遥测已经收敛；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU三级恢复、persistence、shared-flight、partial-prefix、MLT off/auto/on、
  same-boundary正确性及online/LRU最小配对已有提交与工件。未触及相应状态机时不重跑。
- 策略回放Stage 0/1、连续prefix与成本评估、native snapshot/reference入口和
  `arc-lru-window.v2`合同已经完成。
- canonical LRU、ARC-LRU v2 bounded/full和bounded Belady校准已经闭合。v2 bounded只比LRU多
  `640`个连续prefix tokens，但估算净节省低LRU `6.682%`，冻结为No-Go。
- Ghost-PACE v1–v12渐进改革已经终止。v12连续prefix与LRU相同且逻辑净代理更差，不做v13式
  参数或局部公式修补。
- 生存ranker、window-local SIEVE、incoming admission、causal leaf、transition、cache-class、
  multi-tier和旧canonical full-oracle路线均已用廉价Signal或上界审计停止；失败经验见
  [v1–v12复盘](analysis/2026-08-05-ghost-pace-v1-v12-retrospective.md)和
  [结构改革审计](analysis/2026-08-05-policy-structural-reform-audit-and-plan.md)。
- `policy-workload.v1`已形成独立parent-chain IR、lookup-hash/canonical同源物化、8点固定适应性
  suite、manifest/quality合同和64物理块prefix future control。旧“等待sql交付workload”路线结束。
- 无证据门控的`ghost-chain-survival.v1`在7个非校准点合计显著为正，但增长对话
  `-2,512 tokens / -2.303404 pp`，按单点guardrail冻结为Fast No-Go。
- 独立修复候选`ghost-chain-survival-evidence-gated-takeover.v1`已通过8点逻辑Fast，当前结论为
  **Candidate Go**。已有8点LRU、trace、quality、候选signal和calibration成本工件不再重跑。
- 该候选现已提取为production共享核心并接入唯一公开`chain`模式；canonical workload CLI、原生
  runner和`saver.physical-prefix-reuse.v1`请求级物理指标桥已完成。共享核心/production/replay、
  workload和reducer聚焦测试已闭合，不再重复实现或重做同一审计。
- 锁定Qwen3-4B云端Fast原生点已完成，但该点应判为**CPU replacement压力不足、对chain不可判定**，
  不是算法Native No-Go：chain与LRU物理连续prefix均为`168,160 / 187,392 tokens`，chain的3 RPS
  request goodput和total-token throughput均低LRU `0.803101%`；然而727-block GPU APC已能同时容纳
  每阶段约`240 x 2 = 480`个共享prefix blocks，89.737%物理连续复用主要由GPU-local APC完成，
  不能用该结果否证455-block CPU replacement上的逻辑预测。
- 同几何加权两层固定点现已完成有效原生A/B，并把本路线判为**Native Fast No-Go**：LRU与chain
  物理连续prefix都为`128,960 / 187,392 = 68.818306%`。chain虽把request goodput和total-token
  throughput提高`0.331405%`，但物理复用严格增益为0，命中预登记停止条件；不重复、不调阈值、
  不追加rate/capacity/seed或新trace。
- 最小可表达的store-time联合planner已通过本地production-shaped Fast，但保持默认休眠、尚未形成
  公开策略：baseline接纳25个incoming并逐出高价值A的25块；TierJoint接纳leading 20、drop尾5并
  精确逐出20个低价值resident，selected=applied，下一次A连续prefix由0增至25。Luna-max独立验证
  7项聚焦测试、oldest64有界扫描、完整group/token gap/ref/protected/equal-priority、默认未arming、
  module boundary与compile/import均通过。该结果只是本地Signal，不是native或吞吐结论。
- lookup-stream两层TierJoint replay的首次固定结果表面为`+8,640`连续prefix tokens，但审计发现它把
  GPU逐出的旧keys在每个miss-run内重新编号为`0..n-1`，人为制造了production不存在的连续incoming
  prefix。production使用key既有`token_start`排序并验证连续性；lookup stream又不包含authoritative
  store callback/binding，无法可靠重建。该结果判为**测量无效/No-Go**，两份analysis/test草稿已删除，
  不进入资格、不修公式、不重跑weighted点。
- `tier-joint-chain-survival.v1`唯一一次云端原生Fast已经完成并判为**Native Fast No-Go**。candidate
  物理连续prefix为`129,360 / 187,392`，相对只读LRU `128,960 / 187,392`增加`400 tokens /
  0.213456 pp`；request goodput为`2.933394`，提高`0.329886%`，total-token throughput为
  `11,545.838970`，提高`0.329872%`。48个请求全部完成且输出与LRU逐项一致，arrival有效；8次
  non-LRU动作真实应用，drop 193个incoming groups并闭合32个victims。但62次store callback中有1次
  `unsafe_planner_geometry` fallback，命中预先固定的停止条件。该点不重跑、不调参数、不追加矩阵。
- `tiered-second-touch-exchange.v1`已经完成production接线与固定SSD原生Fast。它在
  `chain + SSD + adaptive + deferred`下把CPU内容分为probation/protected，复用现有urgent backing、
  SSD完整块写入和promotion路径；本地独立聚焦验证为`9 passed`，云端同步后为`13 passed`。
  固定Qwen点上LRU与candidate物理连续prefix分别为`117,760 / 187,392 = 62.841530%`与
  `126,176 / 187,392 = 67.332650%`，candidate增加`8,416 tokens / 4.491120 pp`；request goodput
  提高`4.463120%`，total-token throughput提高`0.110490%`。两侧均48/48完成、输出逐请求完全一致、
  arrival有效且fallback/I/O error为0。candidate的63次exchange callback全部成功，真实提交292个
  CPU→SSD backing blocks、应用290个demote/reclaim groups，并完成34个SSD promotion→GPU blocks。

### 当前唯一任务

`tiered-second-touch-exchange.v1`实现与固定SSD原生A/B已经完成。当前唯一任务是把本轮完整改动提交到
`gzy`并合并`develop`；完成后立即开始已授权的vLLM GPU APC admission/victim hook适配。

### 下一步

检查完整diff并运行最小提交前检查，提交`gzy`、合并`develop`。随后确定仓库内承载vLLM改动的最短
可追踪路径，先增加GPU APC victim/admission hook与SAVER adapter，不扩新策略公式或参数矩阵。

### 停止条件

- production/replay选择或状态摘要不同、abort发布状态、未实际应用的eviction登记Ghost、非完整KV
  group被评分，或聚焦测试失败：停止原生run，只允许修复一次同义实现并重跑原失败命令。
- native batch multi-victim在最旧64物理候选内无法用完整逻辑groups累计释放所需blocks，或修复后
  production/replay短事件流不同义：停止，不启动新固定点。
- 两层预审不能预先证明新固定点具有足够replacement与反馈密度，或LRU baseline不能保持有效arrival、
  request/token吞吐与SLO测量：停止，不启动chain，不用rate/capacity扫描补救。
- 加权固定点的两类service-demand proxy不能在3 RPS上保留正headroom，或只通过减少工作集到GPU/CPU
  合计容量以内才成立：停止，不物化canonical、不启动云端。proxy不能替代原生arrival/queue硬门。
- 新原生固定点输出正确性失败、fallback非0、物理连续prefix不严格增加、3 RPS request goodput或
  total-token throughput低于LRU、或decision wall P95超过LRU `3x`：立即停止，不调阈值、不追加
  seed/rate/capacity。
- 不得用逻辑回放、成本代理、diagnostic或策略事件冒充原生上下文、吞吐、goodput或物理命中。
- 联合planner若仍接纳全部incoming、仍选择LRU前25项、只能增加scatter/普通hit、需要读取未来/phase/
  request identity、扫描resident全集、修改vLLM/GPU victim/refcount，或exact plan未被消费：立即No-Go，
  不换分数、不加参数、不启动云端。
- 两层action replay若joint non-LRU tier action为0、incoming drop为0、victim closure失败、连续prefix
  delta≤0，或把推导GPU eviction/Ghost/logical hit写成native physical证据：立即No-Go，不接生产。
- lookup stream缺少authoritative incoming token positions、却通过重编号或分段制造leading prefix：测量
  无效，删除结果，不允许“修数值”或重跑同一fixed point。
- 新candidate原生run若authoritative funnel无non-LRU tier action、incoming drop为0、plan/closure不完整、
  fallback非0、arrival/输出/物理reducer无效、物理连续prefix不严格高于carry-forward LRU、request
  goodput或total-token throughput低于LRU、或decision P95超过LRU 3x：立即停止，不重跑、不调参数。

### 加权两层固定点证据（Native Fast No-Go）

`native-tier-weighted-recall`保持GPU 727、CPU 455、48×3904 input/32 output、3 RPS、SSD 0、store
`all`及全部chain参数，只把每阶段访问固定为`A A B B A A C C A A D D E E B B`。两层预审为
1,826次pre-recall CPU eviction、480次Ghost recall、30/48 GPU-local请求；Qwen canonical的trace
SHA为`61a35a...11d5`。本地与云端聚焦测试均为19 passed，运行绑定clean
`47c8d9f1b5daad0315ae30fdd9e9216b1cfe5853`。

| 指标 | LRU | chain | chain相对LRU |
|---|---:|---:|---:|
| 完成/失败 | 48 / 0 | 48 / 0 | 相同 |
| 物理连续prefix tokens | 128,960 | 128,960 | **0** |
| 物理连续prefix rate | 68.818306% | 68.818306% | **0 pp** |
| 真实CPU恢复tokens | 13,760 | 13,760 | 0 |
| request goodput | 2.923749 RPS | 2.933439 RPS | +0.331405% |
| total-token throughput | 11,507.877679 tok/s | 11,546.015368 tok/s | +0.331405% |
| SLO success | 100% | 100% | 相同 |

两点`measurement_valid=true`且arrival replay全部通过。LRU/chain dispatch p95/p99分别为
`1.911/1.971 ms`与`1.341/1.896 ms`；semaphore queue p95/p99分别为`0.011/0.015 ms`与
`0.013/0.059 ms`。离线应用当前diagnostic funnel到chain原始事件得到7次真实eviction decision：
前2次因证据不足硬LRU，后5次产生chain proposal但全部与LRU前n项相同；non-LRU proposal、实际
takeover均为0，7次selected→applied terminal closure都成功。原生n依次为`37,29,25,25,25,25,25`，
均落在64-window内。因此失败不是arrival过载、fallback或窗口容量不足，而是两层原生状态中chain
排序没有产生不同物理victim。工件根为
`/root/autodl-tmp/ghost-chain-native-tier-weighted-47c8d9f-20260806/`；runner/server已退出，GPU空闲。

### 已有原生点证据（压力模型不具区分力）

云端为RTX 4090 24 GiB、Qwen3-4B revision
`1cfa9a7208912126459214e8b04321603b3df60c`、48×3904 input/32 output、3 RPS、1 GiB CPU、
SSD 0、store=`all`、MLT off、727 GPU KV blocks。有效LRU运行绑定clean `d5e5d2f`；随后只增加
chain selector白名单与chain-only GPU-local stage修复，LRU路径未变，因此按carry-forward合同保持只读；
有效chain运行绑定clean `9441ba2`。

| 指标 | LRU | chain | chain相对LRU |
|---|---:|---:|---:|
| 完成/失败 | 48 / 0 | 48 / 0 | 相同 |
| 物理连续prefix tokens | 168,160 | 168,160 | 0 |
| 物理连续prefix rate | 89.737022% | 89.737022% | 0 pp |
| request goodput | 2.936938 RPS | 2.913352 RPS | -0.803101% |
| total-token throughput | 11,559.789270 tok/s | 11,466.952478 tok/s | -0.803101% |
| fallback | 0 | 0 | 相同 |

原始工件根为`/root/autodl-tmp/ghost-chain-native-fast-18dbd2b-20260806/`；有效点是`lru-r3`和
`chain-r3`。早期dirty资格失败、物理reducer字段错配、旧runner白名单以及GPU-local未stage的失败
目录均保留为失败证据；它们不计入A/B数值。逐请求证据为：0000--0001冷启动，0002--0015每请求
3,840 GPU-local prefix tokens，0016--0017切换到C/D冷启动，0018--0031再次主要GPU-local，
0032--0033 recall A/B时各从CPU恢复3,440 tokens，0034后又回到3,840 GPU-local。该序列证明
parent-chain、arrival、长度和GPU blocks均已同步；真正未同步的是replay单层455 blocks与原生
GPU 727 + CPU 455的缓存压力模型。

### 新两层压力固定点证据（Fast停止）

native-only `native-tier-pressure-recall`不改变冻结8点suite：learn五prefix → shift五个新prefix →
recall原五prefix，每个prefix 240 blocks，每条请求另有4个suffix blocks。云端Qwen tokenizer物化为
48×3904 input/32 output、3840 prefix、3 RPS，三阶段各16请求；运行绑定clean
`f2886f67ea5d9eb3114136221129d8977d185001`。首个`lru`目录仅为缺少
`--throughput-baseline saver-offload`的启动前CLI失败；修复一次后的有效尝试为`lru-r2`。

`lru-r2`全部48请求完成、0错误，trace integrity与物理prefix reducer有效；连续/普通物理复用均为
`40,688 / 187,392 tokens = 21.712773%`，CPU→GPU成功load为2,543 blocks且错误为0，说明GPU未再
吸收主要工作集、CPU replacement压力真实存在。但3 RPS arrival不可持续：request throughput
`1.850911 RPS`、request goodput `0.154243 RPS`、SLO success `8.333333%`；dispatch lag p95/p99为
`2051.789 / 2520.526 ms`，semaphore queue造成arrival重放门禁失败，`measurement_valid=false`。
因此没有可比较的LRU性能baseline，chain未运行。工件根为
`/root/autodl-tmp/ghost-chain-native-tier-pressure-f2886f6-20260806/`；runner/server均已退出，隔离
worktree保持clean detached `f2886f6`。

## 2. 当前Candidate证据

代码checkpoint为`c1238231fa4832b6388f227f3b6cd56024911d16`。候选保留v1的chain heat、cohort
快慢EWMA、64物理块LRU候选窗口、有界content/Ghost状态和`O(window)`选择；新增只消费成功且事务
提交的历史反馈，以完成链的Ghost recalled physical blocks / evicted physical blocks快慢EWMA
作为接管证据。阈值固定为`1/64`：证据不足或低pressure时硬LRU，证据形成后才允许chain heat接管。
abort不发布证据，不读取phase/scenario/tenant、request ID或未来信息。

在clean代码checkpoint、WSL2、CPU0、`PYTHONHASHSEED=0`上，8点按固定顺序各重跑一次
LRU/headroom，再用相同输入各运行候选一次，无自动重试：

| 固定点 | LRU连续prefix | 候选相对LRU | 结果 |
|---|---:|---:|---|
| low-stable-long-prefix | 95,232 / 94.897959% | 0 / 0 pp | 低压LRU guardrail |
| high-stable-hot-cold | 42,240 / 18.943743% | +39,312 / +17.630597 pp | 保留v1 97.08% |
| multi-tenant-abrupt-recall | 0 / 0% | +38,304 / +20.440574 pp | calibration通过 |
| gradual-drift | 0 / 0% | +54,432 / +14.523566 pp | 保留v1 96.43% |
| rag-long-doc | 43,008 / 24.561404% | +25,200 / +14.391447 pp | 保留v1 92.59% |
| conversation-growing-prefix | 95,040 / 87.147887% | 0 / 0 pp | 旧负点完全修复 |
| agent-tool-branch | 194,304 / 93.472906% | +2,496 / +1.200739 pp | 正增益 |
| agent-model-switch | 140,160 / 77.991453% | +2,016 / +1.121795 pp | 正增益 |
| **合计** | **609,984 / 39.170639%** | **+161,760 / +10.387555 pp** | **Candidate Go** |

7个旧适应性点的trace SHA、LRU完整状态和指标逐字段复现；calibration也复现LRU连续prefix为0。
增长对话421次decision全部因证据不足退回LRU；高压稳定、calibration、渐变和RAG分别有
`6,109 / 5,344 / 14,678 / 2,440`次接管，候选没有坍缩成LRU。fallback总数为0，状态表均有界；
RAG的57次Ghost capacity eviction是达到1,024上限后的正常有界替换。

calibration使用冻结外部成本画像SHA `84ea511e...a83c`，连续prefix增加`38,304 tokens`，毛价值代理
`2.360836 s`，增量selector墙钟`0.241654 s`，相对LRU逻辑净增`2.119182 s`。候选/同窗口LRU
comparable decision P95为`1.030199 / 0.957393 ms = 1.076046x`。这里的decision时间是
`time.perf_counter_ns`墙钟elapsed，不是进程CPU时间；成本仍是外部逻辑代理，不是原生性能。

完整证据见
[Ghost证据门控接管Candidate Fast](analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

## 3. Workload与策略协作边界

当前固定suite不是只有多租户漂移，而是覆盖：低压稳定、高压热点/冷扫描、多租户突变与recall、
渐变漂移、RAG长文档、增长对话、Agent工具分支、同对话模型切换。只有
`multi-tenant-abrupt-recall`具有calibration角色；其余用于guardrail和适应性。

workload侧拥有内容IR、请求顺序、资源池、模型namespace、可见元数据和质量门；policy侧只拥有
候选窗口内选择、因果在线状态、事务反馈和成本。phase/scenario/tenant只用于事后切片，不能进入
策略。lookup-hash结果只作analysis；正式原生结论仍须由真实tokenizer、KV geometry、物理恢复和
same-boundary正确性重新闭合。稳定接口见[Workload / Policy接口](workload-policy-interface.md)。

## 4. 固定工作流

优先级为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

- **Fast**：一个瓶颈、一个主要指标、一个固定点、一个baseline、一个guardrail；先单次最便宜证伪。
- **Candidate**：Fast超过阈值后，才做独立输入或重复A/B及受影响状态机测试。
- **Release**：最终候选或合并检查点执行完整本地检查与实际触及的原生资格。
- LRU实现、可见语义和输入未变时继承基线；本轮8点LRU因用户明确要求已经各重跑一次，后续不重复。
- 不因候选commit变化重跑SSD、restart、MLT、fault或数据面矩阵；只按修改面验证。
- 不通过追加seed、rate、8192或恢复旧路径绕过失败。

五项硬底线保持：代表性输出正确；正命中必须有完整payload并完成GPU load；A/B固定同一输入与资源；
结果绑定commit/dirty、环境、argv和工件；Git、凭证、进程终止与破坏性操作安全。

## 5. Git与工件

- 当前策略实现链：`6be7c10` workload suite → `7d812a0` chain signal → `45440d0` net gate →
  `c123823` Ghost证据门控候选。
- 本轮8点最小工件目录：
  `experiments/results/ghost-chain-survival-evidence-gated-c123823/`，约6.9 MiB。
- Material Passport SHA：`59bcfd3a...e7d863`；calibration net SHA：`3cc6351e...832a`。
- 工件包含每点trace、manifest、quality、signal、运行次数、固定环境和SHA；没有大decision trace。
- 纯LRU、ARC/Belady、Ghost-PACE v1–v12等已闭合工件只按报告/SHA继承，不因文档、分支合并或
  对话切换重跑。

## 6. 证据边界

仍未完成：

- 新Candidate的独立heldout；
- 新Candidate在有效arrival/SLO固定点上的原生物理命中、有效上下文扩展倍数和吞吐A/B；
- 正式TTFT/E2E、SLO goodput和CPU/RSS/GPU/SSD开销；
- 容量边界、完整消融、多模型、多KV group和多GPU/TP/PP矩阵；
- 在线压缩及真实crash-phase/orphan reconciliation。

因此当前可以公开表述“8点analysis-only逻辑Fast Candidate Go”，不能表述“已证明原生全面优于
LRU”或“已提升比赛四项指标”。生产在线策略仍准确称为“Ghost引导的负熵正则乘法权重更新”；历史
FTRL类名不能被夸大为完整FTRL-Proximal。

## 7. 恢复入口

1. 本地`AGENTS.md`或`CLAUDE.md`；
2. 本文；
3. 受影响模块源码、测试和直接合同；
4. 策略任务读[策略合同](policy-contract.md)、[回放合同](policy-replay-contract.md)和
   [Workload / Policy接口](workload-policy-interface.md)；
5. 准备运行时读[复现](reproduction.md)与[实验指南](../experiments/EXPERIMENT_GUIDE.md)；
6. 历史证据从[analysis索引](analysis/README.md)、[progress索引](progress/README.md)和
   [canonical handoff](../handoff/gzy/README.md)按需进入。
