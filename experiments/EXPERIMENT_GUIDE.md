# DDL-SAVER 实验指南

本文规定实验顺序、资格、指标和报告方式。当前状态见
[`docs/current-status.md`](../docs/current-status.md)，排障见
[`BENCHMARK_PITFALLS.md`](BENCHMARK_PITFALLS.md)。

## 1. 工作流与动态Go

本文只维护稳定实验合同，不维护“当前解冻到哪一步”。实际唯一任务、已完成不重做、性能
冲刺Go和停止条件只看[`docs/current-status.md`](../docs/current-status.md)。

实验工作按三级推进：

| 级别 | 目标 | 默认工件与验证 |
|---|---|---|
| Fast | 最便宜地证伪一个性能假设 | 单次固定点、summary、最小正确性/身份 |
| Candidate | 确认超过预设阈值的候选 | 重复A/B、guardrail、受影响状态机门禁、关键raw |
| Release | 形成最终候选或对外结论 | 全套本地检查、相关原生资格、完整raw/资源/审计 |

每个性能冲刺必须预先写明一个瓶颈、主要指标、固定点、baseline、最小值得继续的收益和
guardrail。Fast点无明显改善即停止，不追加seed、rate或矩阵；达到阈值才升级Candidate。
冲刺级Go允许在已冻结固定点内迭代，不等于heldout、goodput、容量搜索、完整消融或最终矩阵
Go。已有同commit、环境和配置证据不得因切换对话重复运行。

## 2. 模式与能力

| 模式 | 作用 | 命中来源 |
|---|---|---|
| `saver-offload` | 当前主路径，vLLM canonical CPU + SAVER SSD/promotion/策略 | SAVER physical external token |
| `lmcache-cpu` | 成熟CPU外部缓存基线 | LMCache physical retrieved token |
| `apc` | vLLM GPU-only prefix基线 | API cached token |
| `native` | 无复用吞吐基线，必须显式关闭APC | 必须为0 |

旧`saver`、`saver-v2`或legacy路径不是当前主线，不得恢复或进入正式图表。

## 3. 常用入口

```bash
python src/runtime/saver_bench.py --help
python experiments/run_native_data_gates.py --help
python experiments/generate_adaptive_trace.py --help
python experiments/replay_adaptive_trace.py --help
python experiments/run_competition_metrics.py --help
python -m experiments.workload_generation --help
python -m experiments.policy_replay --help
```

CLI以当前`--help`为准。不要从旧报告手抄已经删除的参数。

## 4. 分级执行路线

### 4.1 环境和仓库

记录Git、GPU/driver/CUDA、CPU/cgroup、RAM、SSD/文件系统、内核、Python/PyTorch/vLLM/
LMCache、模型revision和关键环境。发现未知脏工作树停止，不覆盖。

### 4.2 单元与静态检查

Fast只运行受影响测试、validator或最小语法/CLI检查；Candidate运行相关更广测试。以下完整
集合只在Release、合并检查点或修改范围广到无法可靠选择测试时执行：

```bash
python -m pytest tests/test_saver -q
python scripts/check_module_boundaries.py
python scripts/check_repository_hygiene.py
python -m compileall -q src experiments scripts tests/test_saver
git diff --check
```

源码修复在Candidate阶段重跑原失败命令一次。不要每改一行跑全套，也不要为不相关的策略、
SSD、MLT、trace或runner模块互相追加资格。

### 4.2.1 策略Stage0离线合同

先准备经过人工核对的geometry JSON；它必须同时记录逻辑父链算法和native namespace/hash，
不能把离线logical ID冒充vLLM `OffloadKey`。随后：

```bash
python -m experiments.policy_replay materialize \
  --trace /path/trace.jsonl \
  --trace-manifest /path/trace.manifest.json \
  --model-path /path/model/snapshot \
  --geometry-json /path/reviewed-geometry.json \
  --output-dir /path/policy-replay

python -m experiments.policy_replay replay \
  --access /path/policy-replay/access-stream.jsonl \
  --access-manifest /path/policy-replay/access-stream.manifest.json \
  --capacity-bytes 1073479680 \
  --mode logical_production_bounded \
  --policy lru \
  --cost-profile /path/cost-profile.json \
  --run-id <unique-run-id> \
  --trace-role calibration \
  --output-dir /path/policy-replay/lru

python -m experiments.policy_replay analyze \
  --access /path/policy-replay/access-stream.jsonl \
  --access-manifest /path/policy-replay/access-stream.manifest.json \
  --decision-trace /path/policy-replay/lru/decision-trace.jsonl \
  --run-manifest /path/policy-replay/lru/run-manifest.json \
  --cost-profile /path/cost-profile.json \
  --cost-samples /path/cost-samples.jsonl \
  --output /path/policy-replay/lru/evaluation.json
```

ARC候选使用稳定ID`arc-lru-window.v2`（`--policy arc`只是该ID的短别名）。历史
`arc-byte-aware.v1`保留原有full/bounded回放兼容性用于复核旧工件，但不得再作为新实验的
bounded候选。需要解释
同一策略的窗口影响时，先分别生成并分析full/bounded run，再流式生成只读诊断：

```bash
python -m experiments.policy_replay compare-windows \
  --access /path/access-stream.jsonl \
  --access-manifest /path/access-stream.manifest.json \
  --bounded-decision-trace /path/arc-bounded/decision-trace.jsonl \
  --bounded-run-manifest /path/arc-bounded/run-manifest.json \
  --bounded-evaluation /path/arc-bounded/evaluation.json \
  --full-decision-trace /path/arc-full/decision-trace.jsonl \
  --full-run-manifest /path/arc-full/run-manifest.json \
  --full-evaluation /path/arc-full/evaluation.json \
  --output-dir /path/arc-window-diagnostic
```

该命令从access和decision原始工件重建两侧resident、普通命中和连续前缀命中，并校验模型、
geometry、容量、commit、adapter source/config及文件SHA；evaluation汇总必须与重算完全一致。
命令没有raw cost samples输入，因此成本资格固定为false；输出永远是跨mode诊断，不能把
`native_claim_eligible=false`改成正式资格。

Belady必须显式提供独立oracle文件；普通policy对象拿不到oracle或analysis metadata。
`current-saver`仍不能从logical stream滚动重建；原生重现只走
`materialize-snapshot --raw-events`和`reference-replay`。物理对账只能使用
`reconcile --raw-events`，它先复用现有raw source aggregator，再映射
request/position/group；CLI不接受可手写绕过authority的normalized事件。任何
跨run、dirty/commit/model身份、prepared-only、组不完整、source/flight冲突或unknown
logical映射都会使门禁失败。

固定校准顺序为LRU、bounded Belady、SIEVE、ARC-LRU-window v2、value-density v2及prefix-density v3的
alpha `{1,2,3}`。alpha只用canonical calibration选择：

```bash
python -m experiments.policy_replay select-alpha \
  --trace /path/calibration/requests.jsonl \
  --trace-manifest /path/calibration/manifest.json \
  --model-path /path/Qwen3-4B/snapshot \
  --access /path/calibration/access-stream.jsonl \
  --access-manifest /path/calibration/access-stream.manifest.json \
  --cost-profile /path/cost-profile.json \
  --cost-samples /path/cost-samples.jsonl \
  --alpha-1-decision-trace /path/alpha-1/decision-trace.jsonl \
  --alpha-1-run-manifest /path/alpha-1/run-manifest.json \
  --alpha-2-decision-trace /path/alpha-2/decision-trace.jsonl \
  --alpha-2-run-manifest /path/alpha-2/run-manifest.json \
  --alpha-3-decision-trace /path/alpha-3/decision-trace.jsonl \
  --alpha-3-run-manifest /path/alpha-3/run-manifest.json \
  --output /path/alpha-selection.json
```

随后只在固定heldout运行预注册策略，不允许重新调参。三方门禁：

```bash
python -m experiments.policy_replay compare \
  --trace /path/policy-heldout-v1/requests.jsonl \
  --trace-manifest /path/policy-heldout-v1/manifest.json \
  --model-path /path/Qwen3-4B/snapshot \
  --access /path/heldout/access-stream.jsonl \
  --access-manifest /path/heldout/access-stream.manifest.json \
  --cost-profile /path/cost-profile.json \
  --cost-samples /path/cost-samples.jsonl \
  --alpha-selection /path/calibration/alpha-selection.json \
  --calibration-winner-run-manifest /path/calibration/winner/run-manifest.json \
  --baseline-decision-trace /path/heldout/lru/decision-trace.jsonl \
  --baseline-run-manifest /path/heldout/lru/run-manifest.json \
  --candidate-decision-trace /path/heldout/candidate/decision-trace.jsonl \
  --candidate-run-manifest /path/heldout/candidate/run-manifest.json \
  --bounded-belady-decision-trace /path/heldout/belady/decision-trace.jsonl \
  --bounded-belady-run-manifest /path/heldout/belady/run-manifest.json \
  --output /path/heldout/comparison.json
```

`native_ab_qualified=true`要求heldout角色、精确capacity/mode、clean identity、semantic
稳定、fallback 0、重算与CPU→GPU load成本有效、连续prefix严格高于LRU、net严格为正且
不超过bounded Belady
普通命中上界。标准Belady自身的continuous-prefix并非该目标的上界；这里只使用其最大化
普通block命中的结果，因为任意连续prefix命中必然是普通命中的子集。
phase/scenario回退超过5%只生成warning，不绕过上述硬门禁。

`compare`和`select-alpha`不会信任已有evaluation中的自报资格字段；它们必须从上游
trace/manifest/model重新生成冻结heldout或calibration内容，再从共同
access/cost以及每个策略的原始decision trace和run manifest重新运行分析。access、manifest
和cost文件必须是canonical编码。cost-profile v2绑定raw samples SHA；analyze/compare/
select-alpha会从JSONL样本重聚合并逐字核对profile。cost commit/model/context及可选
revision/tokenizer/geometry必须与run一致。heldout还会用冻结tokenizer、固定Synthetic
adapter及全部冻结参数重新
生成上游trace，逐字比对后再物化access，并要求
candidate与calibration冻结winner的commit、adapter source、完整config和alpha一致。
“预注册发生在heldout运行之前”仍须由先前commit、签名或外部只读工件记录时间顺序；单个
本地可编辑文件不能独立证明时间先后。

固定heldout trace命令必须显式使用：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /path/Qwen3-4B/snapshot \
  --output-dir /path/policy-heldout-v1 \
  --trace-version v3 \
  --layout-variant policy-heldout-v1 \
  --num-prompts 480 \
  --context-len 4096 \
  --suffix-len 128 \
  --output-len 32 \
  --arrival-profile high_burst \
  --request-rate 2 \
  --seed 20260731
```

对应geometry revision必须是
`1cfa9a7208912126459214e8b04321603b3df60c`。任一参数、layout rotation或固定
`ddl-saver-policy-heldout-v1` salt不一致时生成/加载都会拒绝。

### 4.2.2 Policy-workload结构Fast

结构策略先使用`policy-workload.v1`做低成本辨识，不启动vLLM。每个固定点生成命令会同时产出
trace、manifest和quality/headroom；quality中的LRU就是该输入的baseline：

```bash
python -m experiments.workload_generation \
  --output-dir /path/policy-workload-v1 \
  --point multi-tenant-abrupt-recall

python -m experiments.policy_replay chain-survival-signal-lmcache \
  --trace /path/policy-workload-v1/multi-tenant-abrupt-recall/requests.lookup-hash.jsonl \
  --capacity-blocks 455 \
  --baseline-headroom /path/policy-workload-v1/multi-tenant-abrupt-recall/quality.json \
  --output /path/policy-workload-v1/multi-tenant-abrupt-recall/signal.json \
  --policy-id ghost-chain-survival-evidence-gated-takeover.v1
```

固定8点及顺序见[Workload / Policy接口](../docs/workload-policy-interface.md)。同一trace、LRU语义和
容量未变时，后续候选直接继承quality，不重复生成或回放LRU。只有calibration Signal通过后才可用
冻结成本画像运行一次`chain-survival-net-fast`；该结果是外部逻辑代理，不是原生性能。达到Fast门
只形成Candidate方向，heldout和原生A/B仍需单独Go。

### 4.3 短smoke

```bash
python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot
```

smoke不能证明三级恢复。

### 4.4 三级与MLT

- `tier_stress + --require-offload-roundtrip`证明native-copy完整三级闭环。
- 同配置运行MLT `off`、`auto`、`on`。
- 固定性能诊断显式传`off`；`auto/on`用于MLT专项资格，不依赖CLI默认值。
- `auto/on`需要双向证据时加`--require-mlt-roundtrip`。
- 记录requested/effective、guard、D2H/H2D、fallback和物理因果key。

`SAVER_LOAD_VERIFY=1`只是功能标签，不会强制外部恢复。WSL safe-copy不是原生MLT证据。

### 4.5 Restart、故障、并发和partial

在显式restart root做三运行复用和corruption；只用已有安全hook测试short-write与queue
saturation。shared-flight、partial-prefix和promotion必须检查consumer、引用、reservation、
job和终态归零。当前候选缺同提交合并资格时先补这些，不开始性能矩阵。

### 4.6 Trace连通性与策略校准

v2只作为历史结构/连通性候选。v3是当前场景特有开发候选；必须先用实际Qwen3-4B tokenizer
物化并重算exact/family/parent LCP、eligible reuse来源和分段arrival，再做低压力connectivity。
身份、正确性、资源和归属未闭合时不搜索RPS或容量。

当前候选通过原生功能资格后，用相同SAVER数据面运行少量online/LRU校准：

```text
--saver-policy-pair
--connectivity-only
--phase throughput
--modes saver-offload
```

connectivity `passed`不是正式资格；还要审计SLO、两点物理恢复、LRU零学习和物理结果分叉。

### 4.7 Benchmark-first固定诊断

测量链或结构候选开发期只运行显式固定点：

```text
--diagnostic
--phase throughput
--throughput-diagnostic-rates <rps1,rps2,...>
--throughput-diagnostic-confirmations 1
--mode-order-policy given
```

该入口固定`search_performed=false`，首个point门禁失败立即停止，不生成正式scorecard。
原始工件同时报告全trace和steady-state的request/input/output/total-token吞吐；exact replay
v3要求完整SSE、正文SHA、无right-censor及严格arrival分位门禁。

有效上下文固定资格使用`working_set_reuse + --capacity-boundary-diagnostic`，工作集必须
来自真实tokenizer与served-model geometry。block=16时2048/4096/8192 prompt的可缓存边界
分别是2032/4080/8176；`workload_contract`缺失、最小KV payload超过SSD容量、final
materialize manifest未被本run store terminal完整覆盖，均在recovery或结果claim前停止。
固定资格不能产生容量边界或扩展倍数。

## 5. Workload

### 5.1 功能workload

| Workload | 作用 | 能否形成性能结论 |
|---|---|---|
| `smoke` | 启动和基本输出 | 否 |
| `tier_stress` | 三级roundtrip | 否 |
| `multi_round` | 多轮学习链和物理恢复 | 仅功能/诊断 |
| `prefix_fork` | 共享前缀分叉 | 仅校准前诊断 |
| `recency_trap` | 检验online能否保护复用块 | 不能预设优于LRU |
| `hot_prefix_then_noise` | 热点、噪声与回访 | 仅校准前诊断 |
| `working_set_reuse` | 有效工作集容量边界 | 开发就绪后正式运行 |

### 5.2 正式场景

v3分别表达RAG文档、对话turn链、Agent工具分支、代码目录层级、多租户公私prefix和冷热迁移
的不同机制，而不是只换文本模板。具体合同见[`traces/README.md`](traces/README.md)。

### 5.3 压力原则

- 以当次`num_gpu_blocks`和真实KV geometry校准。
- 跨connector固定同一`--workload-gpu-blocks`。
- 同时有低压力guardrail和受控高压力点。
- 不靠vLLM启动失败、极端小池或无收益SSD写制造优势。
- 输出长度和上下文按目标场景分层；诊断不等于正式矩阵。

## 6. 四项比赛指标

统一入口为`run_competition_metrics.py`，最终scorecard为每种模式直接给出value、unit、source、
valid和N/A原因。

### 6.1 KV缓存命中率

物理命中token / eligible prompt token：

- SAVER：CPU→GPU成功的external token，按CPU/SSD reuse tier细分；
- LMCache：physical retrieved token；
- APC：API cached token；
- native：0，且APC显式关闭。

禁止从TTFT、文件数、catalog或策略事件反推。counter非有限、负数、超过eligible或rate不一致
时资格失败。

### 6.2 平均访问延迟

同时报告：

- cold/recovery TTFT、E2E；
- GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU成功任务的
  count/mean/p50/p95/p99。

没有样本为`N/A`，不是0。策略成本EWMA只用于决策，不能冒充比赛迁移延迟。

### 6.3 有效上下文扩展

固定单请求长度、模型和资源，循环回放整个唯一prefix工作集。每个prefix建立真实APC
reference，再验证recovery物理覆盖和同边界正确性。按prefix数量指数扩张、二分和边缘重复。
上限仍通过只报告下界。禁止不断增大`max_model_len`直到OOM。

### 6.4 吞吐增幅

使用版本化JSONL/manifest、Poisson或已物化arrival、显式TTFT/E2E SLO。搜索零错误、正确性
和资源证据均通过的最大可持续goodput，再与同配置baseline配对。单配置只报告绝对吞吐，
没有配对边界时增幅为`N/A`。

## 7. 系统开销

每个正式point记录：

- 进程树CPU core-seconds、配额利用率、RSS；
- GPU显存和可用的进程utilization；
- process I/O、SSD physical bytes、迁移放大；
- 四段迁移及队列尾延迟；
- 采样器duty和开销。

采样窗口只覆盖请求；post-request settle不计入。缺失来源写`N/A`，不能拼接其他run。

## 8. Trace和回放

物化trace必须固定：

- JSONL与manifest SHA；
- tokenizer identity和逐group token-ID LCP；
- request、phase、session、tenant、prefix和角色；
- arrival profile及完整offset SHA；
- 内容来源、sampling和生成commit。

回放按物化offset，只允许整体缩放；不能重新采样。请求头/响应头ID、实际dispatch offset和
最大lag进入硬门禁。

现有v2 480请求工件只证明结构和连通性合同可物化。v3本地合同也不能替代真实tokenizer、
runtime geometry、物理恢复和策略分叉证据。

## 9. SSD模式

| 模式 | 使用场景 | 禁止误用 |
|---|---|---|
| `run` | 默认性能路径 | 不宣称跨重启 |
| `restart` | 复用、corruption、持久性专项 | 不静默当默认性能 |

资格压力与正式性能配置不得混为横向对照。

## 10. 策略实验

- `policy_mode=saver`：Ghost引导的负熵正则乘法权重。
- `policy_mode=lru`：相同数据面和准入/backing合同，不构造学习链。
- 历史`no_ghost_ftrl`参数是LRU兼容映射；公开材料使用准确算法名称。
- online/LRU必须固定trace、资源、数据面、arrival、SLO和顺序。
- 正式运行使用顺序平衡、多seed并保留所有失败/N/A。
- 只有权重更新而物理结果相同，不算收益。

策略相对LRU的结论至少报告物理命中/淘汰、goodput、TTFT/E2E、CPU/RSS/GPU/SSD开销和
phase恢复，而不是只报告Ghost hit。

## 11. 压缩实验

当前没有服务级压缩入口。不得恢复legacy压缩路径或用离线误差/压缩比冒充在线收益。

未来codec接入后同时测：

- exact/允许的质量指标；
- 物理压缩比和有效工作集；
- encode/decode和四段迁移；
- CPU、RSS、SSD、TTFT和goodput；
- 不兼容/损坏时整块重算。

## 12. 失败分类

修改前分类：

1. 环境/依赖；
2. 模型/tokenizer；
3. vLLM启动容量；
4. workload压力；
5. SAVER lookup/promotion；
6. SSD事务；
7. GPU transfer/MLT；
8. 输出正确性；
9. telemetry；
10. runner/reporting。

所有模式都失败时先跑窄native；MLT失败先比较`off`。不改前提的同一失败最多重跑两次。

## 13. 工件与报告

Fast默认保留summary入口：commit/dirty、核心环境、完整argv、trace/arrival身份、结果、正确性
和限制；raw日志可在`tmp/`短期保留。Candidate增加关键raw shard或SHA、资源和重复A/B；
Release保留完整raw、summary、资源、正确性、cleanup和`MANIFEST.sha256`。

每个性能方向长期保留baseline、best candidate和last useful failure。Fast/Candidate中其余可再生
raw在summary、SHA、可重建来源和精确删除清单闭合后可清理；Release用于正式结论的失败、
N/A、raw和审计索引必须完整保留。所有级别的结论至少记录：

- commit/dirty和环境；
- 完整argv、模型、mode、workload、资源和重复次数；
- trace/arrival身份；
- 原始工件和`MANIFEST.sha256`；
- 绝对指标、错误、正确性和资源；
- 不成立的结论和下一步。

Git只提交影响决策的简洁报告；普通Fast迭代不更新handoff。长时间中断、云端连续run、重大
实现、Release或明确设定的提交/推送检查点才更新canonical handoff。不提交模型、缓存、凭证
或生成结果。

## 14. Release与正式性能Go/No-Go

实际Go/No-Go只由`docs/current-status.md`声明。解冻最终矩阵前必须：

- `db87c70`的单GPU最小功能资格、场景特有v3和一次可解释物理分叉校准已经完成，不重复；
- `c947811`已在clean原生环境闭合两个固定pair的GPU-resident reference、SSD→GPU promotion、
  输出一致性及稳定原始工件；该资格不覆盖普通480 replay或性能；
- 通过后再完成顺序平衡、多seed和SLO边界策略配对；
- 代表性定点没有未解释结构性退化；
- 指标、资源、正确性和公平合同稳定。

### 14.1 SAVER same-boundary diagnostic

该入口只生成正确性证据，不是正式point，也不得用于吞吐或策略收益claim。命令模板：

```bash
python src/runtime/saver_bench.py \
  --config <config.yaml> \
  --connector-mode saver-offload \
  --trace-pair-diagnostic \
  --trace-pair-diagnostic-mode saver-same-boundary \
  --diagnostic-trace-path <trace.jsonl> \
  --diagnostic-request-ids <first-a> <repeat-a> <first-b> <repeat-b> \
  --model <model-id> \
  --model-path <local-snapshot> \
  --saver-ssd-gb <positive-capacity> \
  --output-dir <new-empty-run-directory>
```

运行要求：

- 使用完整v2/v3 trace bundle；真实local tokenizer预检必须在server启动前通过；
- 输出目录必须显式指定且为空，SSD容量必须为正；
- runner强制eager backing、all admission和diagnostic metrics；
- 请求结束后必须先终止并等待runner-owned server，再读取run-scoped raw JSONL；
- 结果schema为`saver.same-boundary-correctness-probe.v1`，且
  `performance_claim_eligible=false`；
- 任一trace/manifest漂移、SSE重解析、process identity、cache block、promotion归属或
  输出一致性检查失败，保留失败工件并停止。

### 14.2 Ghost-clock source-attribution pair

该入口只验证历史34个CPU/非SSD恢复差异是否主要来自Ghost年龄时钟，不是新策略、正式point
或吞吐测试：

```bash
python experiments/run_competition_metrics.py \
  --diagnostic --connectivity-only --phase throughput \
  --modes saver-offload --saver-ghost-clock-pair \
  <固定模型、v3 trace、资源、recompute profile和输出参数>
```

- runner强制低压力1 RPS、A=`scheduler`后B=`local_access`；不能与
  `--saver-policy-pair`同用，也不能单独启动B；
- 除run ID、端口和隔离目录外，两点必须共享commit、trace/arrival、资源和recompute
  profile；B只切换成功eviction observation和recall age；
- A的clean commit、point/command identity、connectivity、完整promotion funnel、
  `external_gpu_load_prepared/completed`逐request/source归属或physical/logical双账任一
  无效，B必须记录`not_run`；
- `prepared`不算GPU完成；缺失、重复、来源不一致、计数不闭合或malformed aggregate
  event令整点无效；
- 两点始终`performance_claim_eligible=false`。不得追加第三时钟、rate、seed、阈值、
  8192或正式矩阵。
