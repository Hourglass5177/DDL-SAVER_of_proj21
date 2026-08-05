# DDL-SAVER 复现说明

本文说明环境、功能门禁、trace、指标和工件合同。动态状态与当前唯一任务见
[current-status.md](current-status.md)。命令必须先用`--help`与当前CLI核对；本文不硬编码
某台云电脑、GPU型号、驱动、模型绝对路径或凭证。

## 1. 环境

### 1.1 能力要求

- Python、PyTorch、vLLM和LMCache版本以当前依赖文件及run artifact为准。
- 原生云环境能力下限：GPU性能不低于RTX 4090级别，显存不少于24 GiB，有效内存不少于
  90 GiB。实际可能是5090或其他设备。
- WSL只用于开发smoke和回归；原生Linux是功能和性能证据权威环境。
- 模型优先使用实际存在的本地snapshot，不猜路径、不在benchmark中静默下载。

每个原生会话必须记录：

```text
时间、hostname、commit/dirty、分支
GPU型号/UUID/总显存、driver、CUDA/ROCm
CPU、affinity/cgroup配额、有效RAM
SSD设备、文件系统、挂载和余量
内核、Python、PyTorch、vLLM、LMCache
模型路径/revision、tokenizer身份、关键环境变量
```

环境变化后重新做容量预检，不能沿用历史`num_gpu_blocks`、KV geometry或速查表。

### 1.2 安装

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
python src/runtime/saver_bench.py --help
```

这是`requirements-inference.txt`注释中记录的已验证安装路径。不要先手工安装PyTorch，
让vLLM的`--torch-backend=auto`选择匹配构建；也不要主动升级vLLM、PyTorch、CUDA、
LMCache或驱动。依赖缺失时先记录，再做最小安装。

## 2. 本地验证

验证按修改风险分级，不再把以下完整集合当作每次修改的前置动作。

### Fast（默认）

- 文档：目标链接/路径和`git diff --check`；改CLI、仓库布局或模块边界时补对应help、hygiene或
  boundary检查；
- policy replay/adapter：对应策略测试、validator或CLI help；
- runner/trace/metrics：对应单测、CLI help及最小工件validator；
- 数据面：受影响模块的聚焦测试和最小语法/导入检查。

具体路径到验证升级的映射见[仓库目录说明](repository-layout.md#按修改面验证)。跨多个受保护
模块或影响面无法可靠界定时，不猜测最小集合，直接升级Release。

### Candidate

固定点达到预设收益后，重复同配置A/B，并补受影响状态机的相关更广测试。源码修复要重跑原
失败命令一次；restart、fault、concurrency、partial和MLT只在修改面涉及它们时执行。

### Release

最终候选、合并检查点或对外结论执行完整集合：

```bash
python -m pytest tests/test_saver -q
python scripts/check_module_boundaries.py
python scripts/check_repository_hygiene.py
python -m compileall -q src experiments scripts tests/test_saver
git diff --check
```

完整测试数量随代码变化；报告必须写实际执行的命令和输出，不能把Fast检查写成Release资格。
单元测试只说明局部合同，不证明真实vLLM恢复、持久化或性能收益。

WSL smoke：

```bash
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl \
  --model Qwen/Qwen3-1.7B
```

WSL effective engine可能是`wsl-safe-copy`，不能作为原生MLT证据。

## 3. 原生Linux按修改面验证

首次进入新环境先完成3.1身份记录。普通Fast/Candidate性能迭代只运行能验证当前瓶颈的固定点；
触及GPU/CPU恢复才执行三级和MLT，触及SSD格式/持久化才执行restart/corruption，触及owner、
flight、reservation或取消才执行故障、并发和partial。Release阶段再把最终候选实际触及的
资格串联。任何级别正确性失败后都不继续收益测试。

### 3.1 仓库与环境

```bash
pwd
git status --short --branch
git rev-parse HEAD
git branch -vv
git log -5 --oneline
nvidia-smi
free -h
df -hT
findmnt
uname -a
python src/runtime/saver_bench.py --help
```

未知脏修改不得reset、stash、clean或覆盖。需要隔离时使用detached clean worktree。

### 3.2 单元与短smoke

```bash
python -m pytest tests/test_saver -q

python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot
```

smoke只证明服务启动、请求和基本输出。

### 3.3 三级roundtrip

使用能真实制造CPU/SSD压力、但仍满足vLLM单请求启动容量的`tier_stress`，并添加：

```text
--require-offload-roundtrip
```

成功必须同时有：

- 零请求错误和`exact_match=true`；
- `demote_count>0`、`promote_count>0`；
- SSD physical read/write bytes均大于0；
- SAVER physical external-hit tokens大于0；
- 同物理key按时间形成store→load→GPU completed链；
- run ID、commit和dirty与实际一致；
- 最终引用、flight、reservation和job无泄漏。

APC `cached_tokens`、catalog命中或独立非零总量不能替代这些条件。

### 3.4 MLT off/auto/on

相同单GPU、模型、GPU/CPU/SSD预算下依次运行：

- `off`：native handler + `--require-offload-roundtrip`；
- `auto`：能力、正确性和相对native门禁，三级/双向目标使用`--require-mlt-roundtrip`；
- `on`：严格MLT功能，资格不满足必须启动失败，不能fallback冒充MLT。

固定性能诊断必须显式传`--mlt-mode off`，避免默认值变化污染A/B；专项资格仍按
`off/auto/on`三种模式分别运行。

记录requested/effective engine、fallback reason、逻辑dtype、quant mode、page geometry、
D2H/H2D完成事件和相对性能测量。canonical二维`torch.int8`可能只是字节页视图，不是FP8
量化证据。native handler fallback不等于多GPU/TP/PP已支持。

### 3.5 Restart与corruption

使用显式固定`--saver-ssd-root`和`restart`模式：

1. run1写入并正常退出；
2. run2必须在首次新store前从run1物理恢复；
3. 定点损坏一个已知key；
4. run3必须checksum拒绝、quarantine、fail-open重算并保持exact；
5. 对账事件、索引、文件和quarantine。

跨服务复用前必须固定`PYTHONHASHSEED`并把hash身份写入namespace。随机Python hash只能用于
run-scoped目录。`db87c70`已完成同提交restart/corruption三运行及事件/index/文件对账；
后续候选若改变相关状态机或runner合同，仍须重新取得同提交资格，不能引用更早工件代替。

### 3.6 故障、并发与partial

只运行已有安全hook：

- ENOSPC before-write必须fail-open并按合同记录resource-skipped；
- after-publish必须证明rename后、catalog发布前的故障不会成为live resident；跨重启孤儿
  reconciliation仍属于独立持久化门禁；
- load-cancel必须在staged read后、CPU commit前取消，不产生部分CPU发布，并验证后续重试；
- short-write必须产生正字节部分写，但不发布resident/store/hit；
- queue saturation必须有界跳过并记录resource-skipped；
- shared-flight必须证明重叠consumer共享物理read且终态归零；
- partial-prefix必须按真实KV geometry构造可达的SSD前置条件；
- 没有runner-owned phase hook的真实crash/reconciliation写`unsupported/N/A`，不得伪造。

代码变更先跑最窄回归；Candidate再跑相关更广测试并重跑原失败命令；Release才跑完整测试。
同一失败在前提不变时最多重跑两次。

## 4. Trace

workload trace v2保留为历史结构/连通性候选；场景特有开发候选为trace v3。这里的版本号与
`arc-lru-window.v2`策略ID无关。两者都不是最终正式性能trace。
合同详见
[`experiments/traces/README.md`](../experiments/traces/README.md)。

生成示例：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /actual/model/snapshot \
  --output-dir tmp/scenario-adaptive-trace-v3 \
  --trace-version v3 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile high_burst --seed 42
```

全部connector必须复用同一JSONL、manifest、tokenizer/LCP、request顺序和arrival offsets。
相同seed不能代替trace SHA。runner会重新tokenize全部prompt和group LCP；任何identity、
SHA、coverage或请求数不一致即失败。

trace v3会重算exact group、family/parent lineage和每条请求的eligible token-LCP来源，并验证分段
arrival identity。生成必须使用当次运行相同的实际模型tokenizer；Git LFS指针、不同模型
tokenizer或旧dirty工件不能替代。当前只做低压力connectivity或小诊断，不搜索RPS/容量，
不进入比赛图表。

## 5. 在线策略/LRU配对

connectivity入口：

```text
--saver-policy-pair
--connectivity-only
--phase throughput
--modes saver-offload
```

在线策略和LRU必须共享同一OffloadingSpec、CPU/SSD数据面、trace、资源、arrival和SLO，只
允许selector不同。LRU不得构造Ghost/在线权重、训练或累计详细feature。

当前入口`passed`只证明配对合同；正式资格还必须硬检查：

- 两点零错误、正确性和SLO通过；
- 两点均有物理外部恢复；
- LRU学习事件为0；
- 请求/phase事件归属完整；
- clean且相同commit；
- 策略动作和物理结果出现可解释差异。

第一次低压力配对的物理结果完全相同，不能宣称在线策略收益。仍只有权重变化时返回trace/
策略设计，不增加seed或启动正式矩阵。

ghost时钟机制只允许通过专用入口运行：

```bash
python experiments/run_competition_metrics.py \
  --diagnostic --connectivity-only --phase throughput \
  --modes saver-offload --saver-ghost-clock-pair \
  <其余固定模型、trace、资源和输出参数>
```

runner固定A=`scheduler`，A全部通过后才运行B=`local_access`；两点均为online、
低压力1 RPS，并共享commit、trace、arrival、资源和recompute profile。B只改变Ghost
eviction observation及recall age，不改变victim scoring、recency或探索。A的身份、
完整promotion funnel、逐request/source attribution或physical/logical双账任一失败，
B必须为`not_run`。该pair始终`performance_claim_eligible=false`，不得单独运行B，也不得
追加第三时钟、rate、seed或阈值。

### 5.1 策略Stage 1离线闭环

Stage 1先在CPU逻辑访问流上评价策略，不启动vLLM：

```bash
python -m experiments.policy_replay replay --help
python -m experiments.policy_replay analyze --help
python -m experiments.policy_replay compare-windows --help
python -m experiments.policy_replay select-alpha --help
python -m experiments.policy_replay compare --help
python -m experiments.policy_replay materialize-snapshot --help
python -m experiments.policy_replay reference-replay --help
```

正式顺序是canonical calibration选择alpha 1/2/3、固定heldout比较，再补齐native
revision/content authority后做LRU/current原生snapshot逐decision重现。所有正式资格run必须
绑定相同access/cost/model/geometry/capacity/mode；`compare-windows`是明确标记且永不产生
原生资格的跨mode窗口诊断例外，
heldout禁止调参。普通hit只作诊断；主门禁使用从token 0开始的continuous usable prefix和
扣除CPU→GPU load与策略选择区间墙钟elapsed后的净节省；对应工件历史字段名为
`decision_cpu_ns`，并非进程CPU time。snapshot只接受raw native事件，不能用手写
normalized事件；当前位置联结没有token-derived native hash证明，固定不具原生A/B资格。
当前已在clean `02831a5`和canonical calibration上生成成本画像并完成LRU、ARC-LRU v2
bounded/full及bounded Belady逻辑工件；结果为v2净节省低于LRU、calibration No-Go。仍未
生成heldout或完整current-SAVER native reference工件，也没有原生策略A/B。身份和SHA见
[最新策略校准报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

### 5.2 Policy-workload结构Candidate复现

当前结构候选使用独立8点suite做analysis-only筛选。单点生成同时得到LRU/headroom：

```bash
PYTHONHASHSEED=0 taskset -c 0 python -m experiments.workload_generation \
  --output-dir /path/policy-workload-v1 \
  --point multi-tenant-abrupt-recall

PYTHONHASHSEED=0 taskset -c 0 python -m experiments.policy_replay \
  chain-survival-signal-lmcache \
  --trace /path/policy-workload-v1/multi-tenant-abrupt-recall/requests.lookup-hash.jsonl \
  --capacity-blocks 455 \
  --baseline-headroom /path/policy-workload-v1/multi-tenant-abrupt-recall/quality.json \
  --output /path/policy-workload-v1/multi-tenant-abrupt-recall/signal.json \
  --policy-id ghost-chain-survival-evidence-gated-takeover.v1
```

固定顺序、容量和质量门见[Workload / Policy接口](workload-policy-interface.md)。相同输入和LRU语义
未变时直接继承已闭合quality；不要为候选commit变化重复LRU。`chain-survival-net-fast`只能把
calibration signal与冻结外部成本画像组合为逻辑净值代理，不能声称原生吞吐或上下文扩展。

`c1238231`的8点Fast中，LRU连续prefix为`609,984 / 1,557,248`，Ghost证据门控候选增加
`161,760 tokens / +10.387555 pp`，八点无退化，达到Candidate Go。复现身份、每点SHA和运行次数见
[Candidate Fast报告](analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

## 6. 比赛四项指标

统一入口：

```bash
python experiments/run_competition_metrics.py --help
```

正式运行前，四个模式分别提供当前clean commit的功能资格结果。资格workload可以按存储语义
不同，不能横向比较；正式point必须统一模型、资源、trace、arrival和SLO。

| 指标 | 定义 | 关键门禁 |
|---|---|---|
| KV命中率 | 物理命中tokens / eligible prompt tokens | SAVER/LMCache/APC分源；不从TTFT推断 |
| 平均访问延迟 | TTFT/E2E及四段迁移分布 | 无样本`N/A`，成功任务才计 |
| 有效上下文扩展 | 可循环物理命中的最大唯一prefix工作集 / APC边界 | 固定请求长度、完整集合、指数+二分+重复 |
| 吞吐增幅 | SAVER最大SLO goodput相对同配置基线 | 固定物化trace、Poisson到达、零错误和正确性 |

### 6.1 KV命中

- SAVER只使用run-scoped physical external-hit token；
- LMCache使用physical retrieved token；
- APC使用逐请求API cached token；
- native显式关闭APC且所有命中为0；
- hit、eligible和rate必须有限、非负、一致，`hit<=eligible`。

### 6.2 平均访问延迟

保留cold/recovery TTFT与E2E，以及GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU的
count/mean/p50/p95/p99。策略EWMA不能替代迁移延迟。

### 6.3 有效上下文扩展

固定单请求长度和资源，循环cold/reference/recovery整个唯一prefix集合。GPU reference必须
真实命中APC，recovery必须达到物理覆盖和同边界正确性。按prefix数量指数扩张、二分边界并
重复确认；上限仍通过只报告下界。禁止逐级拉长单请求直到OOM。

### 6.4 SLO Goodput

物化固定trace及arrival，统一缩放完整offset序列；按请求验证ID、dispatch lag、错误、长度、
正确性和资源窗口。在显式TTFT/E2E SLO下搜索最大可持续goodput。单点只报告绝对吞吐，
没有配对基线时增幅为`N/A`。

## 7. 系统开销

正式point同步采集：

- 进程树CPU core-seconds、配额利用率和p50/p95；
- 进程树RSS、GPU显存和可用的进程SM utilization；
- process I/O、SSD物理bytes和迁移放大；
- 四段迁移尾延迟、队列、staging和后台backing；
- 采样器duty/overhead。

只统计请求窗口；请求结束后的metrics settle不计入性能/资源。缺进程树、GPU归属、资源或
正确性证据时point失败，不能写0或拼接别的run。

## 8. SSD模式

| 模式 | 用途 | 语义 |
|---|---|---|
| `run` | 默认性能点 | slab、CRC32、进程内catalog；服务内可重建 |
| `restart` | 持久化/corruption专项 | BLAKE2b-128、data/dir sync、原子rename和索引 |

两种模式均保留完整块、身份、checksum和staged load，但性能不可混为一组。`run`结果不能
宣称跨重启复用，`restart`强事务成本也不能静默代表默认性能。

## 9. 工件和证据

工件按验证级别保留，默认入口是summary而不是raw日志：

- Fast：保存command/argv、核心环境、result/summary和trace/manifest身份；raw日志只在`tmp/`
  短期保留，明显无收益的run登记摘要后即可清理。
- Candidate：保留summary/evaluation、关键raw shard或其SHA、资源与正确性证据、cleanup和
  manifest。
- Release：保留完整raw日志/metrics、summary、资源、正确性、cleanup及`MANIFEST.sha256`，
  形成不可变审计入口。

每个性能方向长期只保留一个baseline、一个best candidate和一个仍需定位的last failure。
其余可再生raw/decision trace只有在摘要、SHA、可重建来源和精确删除清单闭合后才删除。

Git只提交代码、测试和会影响决策的简洁报告；普通Fast迭代不更新handoff。任何性能结论仍须
写commit、环境、命令、模型、connector、workload、重复次数、工件位置和限制。

## 10. 进程与安全

- 只终止runner登记且PID、创建时间、端口、命令和仓库所有权匹配的进程组。
- 禁止`pkill -f vllm`、`killall`、`fuser -k /dev/nvidia*`和通配符清空`/dev/shm`。
- shared mmap只按本run进程树和日志归属，退出后写`shared_mmap_cleanup.json`。
- 凭证不进入源码、命令历史、handoff或commit。

## 11. 当前限制

- 主路径当前资格主要是单GPU、单模型、单KV group。
- `auto`是否选择MLT取决于当次能力和性能；最近资格环境选择native。
- `db87c70`已在当前SSD/codec/promotion语义上重新闭合restart/corruption三运行和最小合并
  资格；这不覆盖真实crash-phase或多拓扑。
- ENOSPC、after-publish、load-cancel、short-write和queue saturation已有安全hook；真实
  crash-phase及after-publish orphan的跨重启reconciliation仍没有runner-owned hook。普通
  三运行中的事件/索引/文件账本对账只是accounting reconciliation，不能替代前述故障注入。
- trace v2场景机制只保留历史兼容；trace v3已用真实Qwen3-4B tokenizer/KV geometry完成单GPU最小
  原生资格和一次物理分叉校准；`c947811`另闭合两个固定pair的per-request same-boundary
  correctness。普通480 replay仍缺逐请求同边界oracle，也缺顺序平衡、多seed和SLO边界。
- `db4ba68`的ghost-clock runner只保留为历史诊断合同；它没有云端A/B或性能结论，也不是
  当前策略路线。
- analysis-only Ghost证据门控候选已在8点逻辑Fast优于LRU，但尚未接生产adapter或证明原生四项
  指标；生产在线策略仍无goodput胜出结论。压缩尚未在线接入。
- 最终性能、容量、四项指标和系统开销矩阵继续冻结。

最新准确状态见[current-status.md](current-status.md)，排障见
[`BENCHMARK_PITFALLS.md`](../experiments/BENCHMARK_PITFALLS.md)。
