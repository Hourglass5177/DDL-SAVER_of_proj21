# 在线自适应负载、Benchmark与系统开销审计

## 1. 结论

DDL-SAVER已经具备物理命中、三级迁移、分阶段迁移延迟、有效工作集边界和SLO约束
goodput的基础证据链，但当前正式benchmark还不能证明“在线策略能够在多种真实工程负载
下快速适应，并以合理系统开销取得综合收益”。主要阻塞不是再增加一个合成workload，而是
缺少统一、版本化、可回放的trace合同，以及把请求阶段、策略反馈、性能结果和资源开销关联
起来的正式编排器。

本轮整改遵循以下原则：

1. `multi_round`保留为串行功能与Ghost/FTRL闭环门禁，不再作为唯一正式性能负载。
2. 正式负载覆盖RAG、多轮长对话、Agent工具调用、代码/长文档分析、多租户和混合流量。
3. 在线学习从冷状态开始，报告学习、分布变化、适应和新稳态各阶段，不隐藏学习成本。
4. 所有模式回放同一份已物化trace；失败、N/A和负向结果全部保留。
5. 不用单一指标或单一总分宣布系统更优。分别报告收益、成本、正确性和适用区间，并展示
   Pareto关系。
6. GPU工作集容得下时，APC更快属于合理结果；工作集超过GPU时，再评价SAVER以多少CPU、
   内存、SSD I/O和迁移延迟换取多少额外命中、容量和goodput。
7. 系统开销不仅需要监控，还必须进入持续优化闭环：定位最大开销、单项整改、同trace复验，
   只有收益改善且guardrail未退化的修改才保留。

## 2. 阅读和审计范围

本次审计阅读了本地`AGENTS.md`/`CLAUDE.md`、`README.md`、
`docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`、
`docs/contest/比赛摘要.md`、`docs/advanced_plan.md`、`docs/policy-contract.md`、
`docs/progress/015-competition-metrics-contract.md`、最新analysis/progress/handoff、
`experiments/EXPERIMENT_GUIDE.md`和`experiments/BENCHMARK_PITFALLS.md`。

源码重点检查：

- `experiments/run_competition_metrics.py`正式goodput和有效工作集编排；
- `src/runtime/saver_bench.py`请求、正确性和进程树资源采样；
- `src/integration/vllm/saver_workload.py`串行workload及phase合同；
- `src/integration/vllm/metrics.py`比赛指标汇总；
- `src/integration/vllm/offloading/metrics.py`物理迁移、SSD阶段和策略遥测；
- `src/integration/vllm/offloading/policy.py`策略信号、请求身份和反馈；
- `tests/test_saver/`中的competition、metrics integrity、policy和workload测试。

历史模拟器和trace生成器仅作为设计参考。它们已位于`archive/legacy/`，不能直接作为真实
vLLM性能或在线策略收益证据。

## 3. 当前有效能力

### 3.1 四项比赛核心指标

- SAVER external hit、vLLM APC cached token和LMCache physical retrieve已经分开。
- cold/reference/recovery TTFT和E2E保持独立角色，不能从延迟反推命中。
- GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU成功任务已有count、bytes和延迟分布。
- 正式吞吐使用固定prefix trace、Poisson到达、TTFT/E2E SLO和最大可持续goodput搜索。
- 有效上下文定义为固定单请求长度下整个可复用前缀工作集的物理命中边界，并使用APC作为
  GPU-only基线。

### 3.2 在线策略合同

- `PolicySignals`区分真实0和不可观测`None`。
- store、backing、load和eviction通过稳定决策对象请求，策略不直接修改数据面状态。
- Ghost只在物理逐出后真实ready重访问时训练；lookup miss不训练。
- policy decision、feedback、weight update、fallback和feature availability已有run-scoped
  遥测。
- 请求级重算成本、SSD store/load成本、sticky升级和前后台I/O预算已接入主路径。

### 3.3 系统开销基础

`saver_bench.py`能够按自有服务进程树采集CPU RSS、CPU time、进程I/O和GPU进程显存，
并记录服务启动时间、SAVER逻辑SSD读写量及分层迁移延迟。采样对象受PID和进程树约束，
不扫描或干扰共享主机上的其他任务。

## 4. 问题清单

### P0-1 正式goodput缺少同窗口资源采样

`run_competition_metrics.py::_run_goodput_point`直接启动服务并同步执行`vllm bench serve`，
没有启动`_SystemMetricsSampler`。因此正式吞吐结果没有同一workload窗口的CPU、RSS、GPU
显存和进程I/O。串行功能门禁中的资源指标来自不同请求集合，不能与goodput拼接比较。

影响：比赛20%系统开销缺少正式横向证据，也无法判断性能差是CPU、I/O还是GPU排队造成。

### P0-2 正式goodput缺少逐请求正确性门禁

当前goodput point检查完成数、错误、SLO、跟随到达率和物理恢复，但没有把相同请求在
GPU驻留reference或配对baseline上的输出逐请求比较。相同commit上的功能资格只能证明另
一个workload正确，不能替代当前性能点正确性。

影响：潜在的恢复内容错误、请求错配或采样差异可能进入正式性能聚合。

### P0-3 没有版本化正式trace

`experiments/traces/`当前只有`.gitkeep`。正式goodput由vLLM客户端在每个mode运行时根据
seed临时生成`prefix_repetition`。虽然参数和seed相同，但仓库没有可审核的逐请求内容、
arrival offset、session、phase、prefix group、tokenizer identity和trace SHA256。

影响：不能强证明跨模式回放完全一致，也不能冻结最终测试集或复盘某个请求的策略行为。

### P0-4 没有在线适应性指标

当前只统计Ghost hit、FTRL update和最终feature summary。权重变化只证明闭环执行，没有
衡量热集变化后的适应滞后、切换期损失、旧热点残留、扫描污染或新稳态收益。

影响：无法把在线学习与静态LRU、无学习策略或oracle上界区分。

### P0-5 workload与策略事件缺少稳定关联

当前`WorkloadPhase`只有name、prompts、expected hits、delay和output validation。它不能表达
arrival time、并发、session、tenant、prefix group、分布阶段和未来复用ground truth。
正式goodput中的policy事件也没有稳定的trace phase汇总。

影响：无法解释“哪个场景触发了什么策略变化，以及变化是否改善了之后的请求”。

### P1-1 真实工程场景覆盖不足

现有正式在线负载只有固定长度`prefix_repetition`；串行workload主要使用手写技术filler。
已有`prefix_fork`、`recency_trap`、`hot_prefix_then_noise`等结构可用于功能门禁，但尚未形成
RAG、对话、Agent和混合线上请求的统一在线trace。

### P1-2 资源遥测粒度不足

- CPU只保存窗口平均使用率，缺少p50/p95、core-seconds/request和饱和时间占比；
- CPU百分比是进程树累计core占用，没有同时输出按有效CPU配额归一后的占比；
- GPU主要记录进程显存，缺少GPU utilization时间序列和可靠性来源；
- process I/O与SAVER逻辑迁移量没有计算读写放大率；
- CPU payload、staging、metadata/index和临时prefix reservation未分项；
- 没有量化策略决策和遥测自身开销。

### P1-3 公平性需要分层而不是单一排名

APC只使用GPU，LMCache-cpu使用GPU+CPU，SAVER使用GPU+CPU+SSD。只比较TTFT会天然偏向
APC，只比较容量会天然偏向SAVER。两者都不完整。必须同时报告共同GPU/CPU预算、SAVER
新增SSD资源、实际资源消耗和取得的容量/命中收益。

### P1-4 统计与测试集治理不足

单seed、固定执行顺序和开发过程中反复观察同一trace容易产生偶然波动与测试集过拟合。
当前缺少development/locked-final分离、运行顺序随机化、重复次数和边界不稳定回退规范。

## 5. 真实场景与适应模式

| 场景 | 工程请求结构 | 分布变化 | 主要验证 |
|---|---|---|---|
| RAG/文档问答 | 同一长文档对应多个不同query tail | 热门文档切换、Zipf热度渐变 | 文档prefix准入、热集迁移、SSD复用 |
| 多轮长对话 | session prefix逐轮增长，多session交替返回 | 会话暂停/恢复、活跃session切换 | 嵌套prefix、recency和长期保留 |
| Agent工具调用 | system/tool schema固定，工具结果追加并分支 | 工具阶段切换、失败重试、短时burst | 分支共享、预取和突发适应 |
| 代码/长文档分析 | 同一仓库/文档被多次查询，夹杂一次性扫描 | 热仓库切换、scan pollution | admission、热点保护、控制SSD写 |
| 多租户服务 | 公共system prefix与租户私有prefix并存 | 租户热点和并发竞争变化 | namespace隔离、共享度、有界owner |
| 混合线上流量 | 上述请求按固定比例混合 | 场景比例、长度和到达率渐变 | 跨场景稳健性和总体goodput |

每类trace至少覆盖以下适应模式：

1. stationary：稳定热点，测稳态命中和开销；
2. abrupt shift：A热集突然切换为B；
3. gradual drift：热点概率逐步变化；
4. cyclic return：A→B→A，测Ghost对旧热点回归的帮助；
5. scan pollution：大量一次性前缀冲刷少数热点；
6. burst/idle：到达率突发后进入空闲，测前后台I/O治理。

## 6. Trace合同

正式trace采用版本化JSONL。每个请求至少包含：

- `request_id`、`scenario`、`phase`、`arrival_offset_ms`；
- `tenant_id`、`session_id`、`turn_index`；
- `prefix_group`、`prefix_tokens`、`suffix_tokens`、`output_tokens`；
- 确定性prompt文本或引用、sampling参数和正确性reference身份；
- `expected_reuse_class`，只用于离线审计，不泄漏给在线策略。

manifest至少包含schema版本、生成器commit、seed、tokenizer/model identity、请求数、phase
边界、长度/复用/到达分布、内容来源与许可证、JSONL SHA256和生成命令。正式运行先物化
一次，再让全部connector mode回放同一文件；不得在每个mode内重新采样请求或到达时间。

## 7. 指标框架

### 7.1 比赛主指标

- KV命中：GPU APC、CPU external和SSD external分别报告physical hit tokens/rate；
- 延迟：TTFT/E2E按phase和context分层输出mean/p50/p95/p99；
- 有效上下文：固定请求长度下可循环物理复用的最大工作集tokens/APC同口径；
- 吞吐：满足零错误、正确性和TTFT/E2E SLO的最大可持续request goodput。

### 7.2 在线适应指标

- `adaptation_lag_requests/time`：shift后达到新稳态阈值需要的请求数/时间；
- `transition_excess_misses`：切换窗口相对配对静态baseline的额外miss；
- `transition_slo_failures`和`transition_recompute_tokens`；
- `old_hotset_retention`和`pollution_recovery_lag`；
- phase级decision/reason、feature availability、Ghost和weight update；
- 与offline oracle的regret只作理论上界，不能作为同等级在线baseline。

### 7.3 系统开销指标

- CPU：core-seconds、raw/normalized utilization、RSS idle/peak/delta；
- GPU：进程显存idle/peak/delta、utilization及采样来源；
- SSD：逻辑/进程/设备读写bytes、IOPS、queue wait和实际占用；
- 迁移：每级count/bytes/mean/p50/p95/p99、成功率；
- 放大：`physical_migration_bytes / useful_external_hit_bytes`；
- backing有效性：后续实际恢复的SSD bytes / SSD written bytes；
- 单位成本：CPU core-seconds/request、I/O bytes/request、I/O bytes/useful hit token；
- 启动、metadata、staging和遥测开销。

### 7.4 正确性与工程guardrail

- 所有请求完成、零错误、逐请求输出与同缓存边界reference一致；
- run ID、commit、dirty、trace SHA256和环境身份一致；
- external hit必须来自真实payload恢复，metadata或APC命中不能替代；
- 无样本写`N/A`，失败点保留，不从聚合中静默删除。

## 8. 公平对照与结论方法

所有模式运行所有公开场景和资源区间，不根据结果选择性跳格。至少提供：

1. 同GPU、同CPU预算：native、APC、LMCache-cpu、SAVER；
2. 同SAVER数据面：静态LRU、关闭Ghost/FTRL、关闭admission、完整在线策略；
3. SAVER SSD-off/CPU-only与SSD-on，分离SSD容量收益和代价；
4. GPU-fit、CPU-fit和必须使用SSD三个容量区间；
5. 低、中、高到达率和短、中、长context分层。

不生成单一“总冠军”分数。每个结果同时展示收益向量和成本向量：

```text
收益 = {physical hit, TTFT/E2E, SLO goodput, reusable working set, adaptation lag}
成本 = {CPU core-seconds, RSS, GPU memory, SSD I/O, migration latency, queue wait}
```

当一个方案在全部guardrail不差且至少一个主指标更好时，才称Pareto改进；否则明确报告
“以X成本换取Y收益”。GPU-fit区间允许APC领先，SAVER的目标是有界退化；容量超出GPU时
再评价SAVER是否提供值得付费的命中、容量和goodput。

## 9. 系统开销优化方向

按正式采样结果排序，不预设单一根因。当前优先候选为：

1. 减少无未来复用的CPU store和SSD backing；
2. 降低SSD写入/外部命中的放大率，提高backing有效性；
3. 通过前台读优先、批量迁移和有界并发降低queue wait；
4. 减少snapshot、checksum、pack/unpack和Python逐块循环CPU成本；
5. 限制重复payload、staging、metadata和prefix reservation内存；
6. 将策略动作提升到request/prefix粒度，保持Ghost和feature状态有界；
7. 使用summary telemetry作为正式默认，diagnostic只用于定点问题复盘。

每次优化必须使用同trace复验，并同时检查performance、correctness、resource和adaptation
四组指标。只降低CPU但增加SLO失败，或只提高容量但产生不可接受SSD写放大，均不能称修复。

## 10. 实施与验收计划

### P0-A 固化指标和trace合同

- 新增稳定trace schema、validation、manifest和SHA256；
- 物化trace后跨mode固定回放；
- 为schema、唯一request ID、phase单调时间和token范围添加单元测试。

验收：任意模式的point结果记录完全相同的trace SHA256、请求数和phase分布。

### P0-B 正式资源与正确性采集

- 把进程树资源采样提取为可复用模块，goodput/capacity正式窗口均启用；
- 记录CPU core-seconds、RSS、GPU显存、process I/O和采样质量；
- 为正式point增加同prompt重复输出及跨mode semantic digest门禁；payload恢复正确性继续由
  同缓存边界GPU reference功能门禁负责，不能由并发trace替代。

验收：正式point缺资源或正确性数据时失败而不是写0或继续聚合。

### P0-C 场景与phase关联

- 实现RAG、conversation、agent、scan pollution和mixed场景生成器；
- 每个请求携带phase/session/tenant/prefix group；
- 运行结果按phase汇总请求指标，并将同时间窗策略事件关联到phase。

验收：至少一个小规模trace能清楚展示learn→shift→adapt三个阶段的请求、物理命中、策略
反馈和系统开销。

### P1-A 在线适应指标与消融

- 计算适应滞后、切换期miss/SLO损失和污染恢复；
- 同数据面对照静态LRU、无学习和完整SAVER；
- 开发trace和locked final trace分离，正式参数在最终运行前冻结。

验收：不能只凭权重变化宣布收益，必须有配对phase结果和资源guardrail。

### P1-B 开销归因与优化

- 增加逻辑/进程I/O对账、放大率、单位请求CPU和backing有效性；
- 用少量高信息量测点定位最大成本；
- 每次只修改一个可归因机制并复验。

验收：形成至少一项可重复Pareto改进，或明确负向结果和保留旧实现的原因。

### P2 最终矩阵

- 每个代表场景至少3个seed；最终边界点重复确认；
- 模式执行顺序随机化或轮换，记录温度、GPU时钟和后台干扰；
- 完整报告全部cell、失败、N/A、置信区间/范围和证据路径。

在P0全部通过前，不运行昂贵的完整策略、压缩、多模型或多GPU矩阵。

## 11. 证据边界

本报告是基于当前提交`23124f0`的只读源码与文档审计，没有新增原生Linux实验。报告中的
问题状态只有在代码、聚焦测试和要求的原生环境证据全部通过后才能关闭。真实内容数据集的
选取还需单独核对许可证、隐私和再分发要求；不能把外部benchmark内容直接提交进仓库而不
披露来源。

## 12. 本轮实施状态

截至本地工作树，本报告的P0整改已落地到代码和聚焦测试：

- 新增`src/runtime/adaptive_trace.py`和`experiments/generate_adaptive_trace.py`，支持六类场景、
  四阶段、tokenizer实测长度、manifest和SHA256；
- 正式goodput改为固定custom trace回放，默认零warmup，并加入同prompt及跨mode输出digest；
- goodput和capacity都要求同窗口进程树资源有效，补充CPU分布/配额、RSS、GPU显存/可选
  NVML进程利用率、process I/O、采样器duty和单位请求成本；
- 请求完成后为LMCache等遥测发布而发生的settle已移出请求性能和资源窗口；
- phase级TTFT/E2E/SLO恢复、可归属策略事件、迁移放大、窗口SSD backing key复用及
  Pareto关系进入结构化结果；
- 默认用独立seed打乱mode执行顺序，final trace可通过`--trace-path`冻结。

本地`python -m pytest tests/test_saver -q`为`357 passed`。另用本地Qwen tokenizer生成
64请求mixed trace，并由当前vLLM 0.23 custom dataset加载器验证固定顺序、request ID、
output长度和512-token边界；同时补充其缺失的`pandas`依赖。本轮没有运行原生Linux vLLM
服务或性能实验，因此不能宣布任何性能提升或Pareto改进。P0-C只完成了可归属事件；当前物理
external miss和recompute token仍不能逐请求归因，相关phase指标保持N/A。P1的三seed场景
矩阵、静态/在线消融和真实数据许可证接入仍待功能定点复验后进行。

另尝试本地WSL `saver-offload`短smoke，但指定的本地ModelScope目录只有tokenizer、没有模型
权重，vLLM在模型加载阶段报`Cannot find any model weights`，没有进入SAVER数据面。失败工件
保留在`tmp/adaptive-wsl-smoke/`；该失败既不算代码回归，也不能替代后续原生Linux验证。

并发trace的digest只验证用户可见的确定性语义一致，不证明两次请求具有相同缓存边界，也不
用于单独归因payload损坏。正式运行仍必须先提供各模式功能资格结果；SAVER恢复正确性的权威
证据仍是同边界GPU驻留reference与物理外部恢复门禁。
