# 2026-07-24 仓库收尾交接

## Scope

- 目标分支：`gzy`
- 2026-08-03四策略校准文档修改前：本地`gzy=origin/gzy=
  40964acb62c71fdaf5a24d2bc15e28bde5fd7722`且clean；云端实验worktree为detached clean
  `02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
  本地`develop=358f48a7a8491d576b3b39ddbd6b4721243edb7f`，
  `origin/develop=dd09edc65b96f32c912a24ce4ecd0a157541c84e`
- 当前代码检查点：ARC-LRU有界窗口v2实现`10abfc6`，状态、资格修复和README收口最终为
  `02831a5`；确定性复验文档检查点为`40964ac`，均已推送；本文当前修改收口四策略校准
- 当前唯一任务：冻结工件并等待明确新任务；v2 bounded因净节省低LRU `6.682%`已停止
- 当前性能状态：严格No-Go；只闭合逻辑回放和原生动作成本代理，没有heldout/native A/B
- 本轮文档整理前HEAD：`0aa8f6bee705b2f534d232ab06a4a1d6a71fb141`
- 数据面基础资格：`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`
- promotion修复：`a30b155428d9459b7079d3c581e7cb80f4db13ae`
- promotion原生复验：`7b2dcd3804bb0b796c3706af52d0b40865e080c3`
- 策略配对runner与原生配对：`c0c57cecb258e56d646e275c235133315e4af5ac`
- 动态状态：[`docs/current-status.md`](../../docs/current-status.md)
- 状态：正式性能No-Go；最终矩阵、goodput、容量和完整消融冻结
- 首次文档收敛提交：`0aa8f6b`；后续代码与运行证据由下列分层检查点分别绑定
- 场景trace v3本地代码候选：`15e6b3b`；正式性能仍No-Go
- 本轮persistence gate修复前本地/远端HEAD：
  `43df7d46eb9ee692655bc3ade3170bc82656b0d1`
- 本轮same-boundary fail-closed修复前本地/远端HEAD：
  `923f6687aaa3a6fecb06fec57d59ddb0552f66df`
- 当前实验代码检查点：`02831a5`
- 当前文档检查点：本文件所在提交
- 2026-07-25本轮开始时`gzy`和`origin/gzy`均为`ab6c3dd`，`develop`和
  `origin/develop`均为`21c2246`；旧“四引用同步”表述已失效，当前仍在`gzy`

## 已完成且禁止重复

1. 旧connector、payload、catalog/movement和独立storage第二套主数据面已经退休。
2. 模块边界、repository hygiene、identity codec、prefix级准入、容量预留、shared flight、
   有界owner、SSD写预算和安全故障hook已落地。
3. `f5c3ea7`已完成原生short-write、queue saturation、native-copy三级恢复和MLT分类：
   `auto`当次MLT/native=1.527，正确回退native；`on`严格双向功能通过。
4. 30秒promotion固定等待已在原失败trace闭合，不重跑同配置：
   480/480、最大dispatch lag 2.392 ms、queue p95 1.198 ms、demote/promote 342/561、
   physical external-hit 9680 tokens、57/57 reservation释放。
5. `c0c57ce`在线策略/LRU同数据面配对已完成：
   两点均480/480、零错误、SLO 1.0；物理迁移和命中相同；online有281次学习更新，LRU为0。
   这不证明online优于LRU。
6. 本地与原生Linux完整测试在`c0c57ce`均为`720 passed`。纯文档变化不重跑该全套。
7. 文档已收敛为一个动态状态页、四份阶段报告、一份历史证据索引和一个canonical handoff；
   被吸收的27份progress、19份analysis和33份旧handoff已从活跃树删除，逐字内容仍在Git历史。
8. 本地`AGENTS.md`/`CLAUDE.md`保持完全一致并由`.gitignore`排除，不会进入提交。

## 文档整理验证

```text
Markdown相对链接：118 files（含本地AGENTS/CLAUDE），0 broken
python scripts/check_module_boundaries.py：passed
python scripts/check_repository_hygiene.py：passed
README列出的5个主要runner `--help`：passed
git diff --check：passed
```

本轮只有文档、索引和历史副本清理，没有修改源码或测试，因此没有重复运行已经在`c0c57ce`
通过的720项全量测试。

## 当前真实限制

- `db87c70`已在同提交闭合Qwen3-4B v3物化、persistence三运行/账本、shared-flight、
  partial-prefix和MLT off/auto/on最小原生资格；这些仍只是单GPU功能资格。
- 真实crash-phase及after-publish orphan跨重启reconciliation缺runner-owned hook，继续
  报告`unsupported/N/A`。
- v2只保留历史兼容；v3已完成真实tokenizer与一次物理分叉校准，但尚不是顺序平衡、多seed、
  SLO边界或正式性能trace。
- 当前480 replay没有per-request same-boundary payload oracle；`ec027e9`只保证正式point
  对该证据缺失/失败立即停止，没有伪造证据生产能力。
- 一次固定顺序online/LRU校准出现6个state cell物理恢复分叉，其中5个为`recall_probe`，
  但aggregate external token相同，不能证明online稳定优于LRU或有goodput收益。
- eviction victim没有稳定request ID归属；4096+尾延迟仍需定点归因。
- 没有正式四项指标、系统开销、容量、在线压缩、多模型或多拓扑结论。

## 原生工件

promotion与策略配对：

```text
/root/autodl-tmp/proj21-evidence/promotion-rerun-7b2dcd3-20260724-144316/
MANIFEST.sha256：47项
manifest文件SHA256：
3c8c7fb194ae88036de9a541614548f9fd14a98b2d06c5898f860359f57628a6
```

`f5c3ea7`资格工件与SHA见
[`docs/analysis/2026-07-24-native-closeout-qualification.md`](../../docs/analysis/2026-07-24-native-closeout-qualification.md)。
云端原工作树曾存在未知脏修改；历史原生运行使用detached clean worktree，禁止覆盖原工作树。

## 场景trace v3本地检查点

实现范围：

- `src/runtime/adaptive_trace.py`：v1/v2兼容不变，新增v3 schema和generator v7；
- 六场景分别建模文档迁移、严格增长会话turn、工具分支/重试、repository目录层级、
  public-parent/private-member多租户以及分段到达的冷热迁移；
- 逐请求保存state、reuse intent、family/parent、session/tenant、pressure/arrival，以及与
  此前同family内容的最大token-ID LCP、来源request ID和SHA；
- manifest保存prefix lineage、state machine、working-set逻辑单位和arrival segments；
- `adaptive_metrics.py`新增scenario/state/reuse intent汇总；成功
  `promotion_gpu_load_completed`按真实`tokens`计入独立物理完成归属，不再冒充策略action。
- 独立审计的六项阻断已修复：catalog文本/SHA/prompt绑定、state/pressure fail-closed、
  conversation父先子后、Agent failed→retry严格扩展、去标签拓扑去同构以及promotion
  物理/策略门禁分离。

验证：

```text
python -m pytest \
  tests/test_saver/test_adaptive_trace.py \
  tests/test_saver/test_competition_metrics.py \
  tests/test_saver/test_competition_connectivity.py \
  tests/test_saver/test_exact_trace_replay.py \
  tests/test_saver/test_trace_replay_dispatch.py \
  tests/test_saver/test_trace_pair_diagnostic.py -q
175 passed

python -m pytest tests/test_saver -q
740 passed

python scripts/check_module_boundaries.py
module boundaries: passed

python scripts/check_repository_hygiene.py
repository hygiene: passed

python -m compileall -q src experiments scripts tests/test_saver
passed

generate_adaptive_trace.py / run_competition_metrics.py --help
passed

Markdown相对链接：118 files，81 links，0 broken
git diff --check：passed
```

兼容性定点复核继续成功加载现有480请求v2 bundle（trace SHA
`47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`）及两份80请求v1
bundle；v3没有改写历史schema语义。

本地尝试用Qwen3-1.7B缓存只加载tokenizer物化4096-token v3时，发现`tokenizer.json`为Git LFS
指针并由`AutoTokenizer(local_files_only=True)`拒绝；没有生成或采信bundle。该模型不是云端
资格模型，后续必须使用云端实际Qwen3-4B snapshot。

## 提交与外部访问检查点

- 本地代码候选`15e6b3b`与文档检查点`9c17d50`均已推送；在本轮文档修改前，本地和
  `refs/heads/gzy`精确相同且工作树干净。
- 云端只读盘点确认RTX 4090 24GB、driver 595.58.03；`/root/autodl-tmp`约剩7.9GB，
  root overlay约剩8.1GB。
- 实际Qwen3-4B snapshot位于
  `/root/autodl-tmp/proj21/.hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/`
  `1cfa9a7208912126459214e8b04321603b3df60c/`；Python环境为
  `/root/miniconda3/envs/proj21-vllm`。
- 云端原工作树`/root/autodl-tmp/proj21`在`5a1727a`且有未知源码/测试修改；只执行了
  `origin/gzy` fetch，绝不能reset、clean、stash或覆盖。目标clean worktree
  `/root/proj21-trace-v3-9c17d50`尚未创建。
- 盘点时没有活动的vLLM、SAVER benchmark或原生门禁进程；没有启动Qwen3-4B trace物化、
  restart/corruption三运行、原生资格或online/LRU校准。SSH控制连接已关闭。
- 凭证只由主Agent通过进程级输入使用，不进入本文、源码、日志、remote URL或提交。

## Persistence gate正确性补强

本轮实现范围只修改`experiments/run_persistence_gate.py`和
`tests/test_saver/test_persistence_gate.py`；另同步更新动态状态与本交接，未修改SSD/codec
状态机：

- run1/run2在账本回放前拒绝任意`ssd_load_rejected`；run3仍保留目标checksum rejection、
  quarantine和可选有效重发布的既有语义；
- run3以未损坏key的权威SSD load→GPU completed因果token总量作为
  `external_hit_tokens`下界，并把`unaffected_causal_tokens`写入报告；
- aggregate external counter当前没有key级归属，因此该下界只能证明总量覆盖已闭合的未损坏
  因果链，不能表述为aggregate token已逐key拆分。

独立tester复核：

```text
python -m pytest tests/test_saver/test_persistence_gate.py -q
23 passed in 0.03s

python -m pytest tests/test_saver/test_offloading_ssd_tier.py -q \
  -k 'restart or corruption or checksum or orphan or event or publication'
26 passed, 32 deselected in 10.62s

git diff --check
passed
```

主Agent随后复核：

```text
python scripts/check_module_boundaries.py
module boundaries: passed

python scripts/check_repository_hygiene.py
repository hygiene: passed

python -m compileall -q src experiments scripts tests/test_saver
passed

python experiments/run_persistence_gate.py --help
passed

git diff --check
passed
```

最终独立auditor审阅完整四文件diff后结论为无阻断；确认未修改SSD/codec状态机，并保留两项
遥测限制：aggregate external token没有key级来源，load/promotion因果关系依赖timestamp和
物理key交集而没有唯一flight/event ID。混合causal/non-causal key事件整体不计token，可能
安全地产生假阴性，不会制造假阳性。没有重复运行`15e6b3b`已有的175项trace聚焦和740项全量。

## `db87c70`原生资格检查点

- 修复提交：`db87c70e164732e63475b555e5fe1cda516d82ac`，已推送并在云端建立detached
  clean worktree`/root/proj21-persistence-db87c70`；原`5a1727a`脏工作树未改动。
- 环境：RTX 4090 24 GiB、driver 595.58.03、12 CPU cgroup、90 GiB memory cgroup；
  Qwen3-4B revision`1cfa9a...`、36层、8 KV heads、head_dim 128、BF16。
- v3 high-burst：480请求，trace SHA`90323fa7...`、manifest SHA`46f45bf...`、
  arrival offsets SHA`8cf9a279...`；真实tokenizer重算的token-LCP、eligible reuse和lineage
  均verified，manifest在验证期间未变化。
- persistence：三次exact；run1 1466 key/1466文件、0 rejection；run2首次store前复用1466
  key、23584 external tokens；run3目标checksum rejection/quarantine后有效重发布，93个未损坏
  causal key、1376 causal tokens、1504 aggregate external tokens。
- 独立账本：run2/run3均1466个SQLite唯一key与1466个`.saver`文件，无missing/unindexed；
  gate MANIFEST 1509项全部通过。
- shared-flight：passed；两个consumer、一个flight/job、8个key各一次物理read，终态全零，
  MANIFEST 509项通过。
- partial-prefix：passed；127个请求逻辑块只选位置0的一个完整块，GPU完成16 tokens，尾部
  重算，终态全零，MANIFEST 448项通过。
- MLT统一4 GiB：`off/native`、`auto/native fallback`、`on/mlt`均完成8个GPU completed
  blocks和128 external tokens；auto启动比值1.469，on严格D2H/H2D为1167/8 blocks。
- 首次3 GiB off因当前固定工作集物化1474块、容量LRU淘汰目标而失败；保留11项SHA通过的失败
  工件，按完整块字节计算后仅以4 GiB重试一次并通过，没有做容量搜索。

主要工件：

```text
/root/autodl-tmp/proj21-evidence/persistence-v3-db87c70-20260724-184259/
  native-gates/qualification-summary.json
  SHA256: 8bc47cb5ad689936ec843ea637636ec9e5f36b380e2078ea492459c33eaf4f57
/root/proj21-native-db87c70-shared/
/root/proj21-native-db87c70-partial/
/root/proj21-mlt-db87c70/
```

证据边界：全部为单GPU功能资格，不是性能、goodput或容量结论；aggregate external token仍无
key级来源，真实crash-phase与after-publish orphan跨重启继续为`unsupported/N/A`。每个MLT
run的可再生run-mode slab在对应MANIFEST验证后按精确runner-owned路径删除；命令、环境、日志、
metrics、result和SHA工件保留。资格结束时没有活动vLLM/SAVER进程，数据盘约余1.4 GiB，
root overlay约余6.1 GiB。

## v3最小online/LRU校准检查点

- 配对runner只接受`low_pressure` connectivity bundle。使用同一Qwen3-4B tokenizer、
  seed 42、4096 token和480条场景内容物化
  `/root/proj21-v3-low-pressure-db87c70/`：trace SHA`30295e86...`、manifest SHA
  `4dd8fe0c...`、arrival offsets SHA`0838dce8...`。真实tokenizer复核token-LCP、
  eligible reuse、lineage、状态机和arrival均通过；除`arrival_offset_ms`外与high-burst
  bundle逐请求相同。
- 唯一固定顺序配对位于`/root/proj21-policy-pair-v3-db87c70/`，online与controlled LRU共享
  clean `db87c70`、trace、1 RPS arrival、4 GiB SSD、MLT off、资源和SLO。两点均480/480、
  零错误、SLO fraction 1.0、exact arrival和有效进程树资源。
- online/LRU均有16064 aggregate external tokens和198个SSD→GPU completed keys；按
  `scenario|state|reuse_intent`归属的promotion分别为48/47个事件、714/693 blocks和
  11424/11088 tokens。300个state cell中6个恢复key/position/token集合不同，其中5个为
  `recall_probe`。
- LRU的Ghost、FTRL和weight update均为0；online有898次学习更新。两点I/O、事件和parse
  failure为0，reservation/release为48/48与47/47，无duplicate terminal、30秒stall或遗留
  run slab。
- 本次serving point的identity、输入/输出长度和请求错误门禁通过，但per-request
  `same_boundary_correctness`不可用。online/LRU均在30个跨cold/full-prefill与
  cache/open-tail数值路径的diagnostic pair中出现相同2个mismatch：
  `trace-00033`、`trace-00337`；两个策略run另有20个跨run digest差异。两项均没有等价
  per-request cache/numerical boundary，只能作为diagnostic，不能新增本次480请求的权威
  payload correctness结论。同提交shared/partial/MLT/persistence专项资格的exact证据只
  支持接受本次物理分叉校准，不能替代正式pair的per-request same-boundary证明。
- eviction victim事件没有稳定request ID，按scenario/state/probe的victim归属为`N/A`；
  本轮判据使用请求归属的成功`promotion_gpu_load_completed`物理分叉。aggregate external
  token相同，单次固定顺序结果不证明online更优、goodput收益或稳定性。
- `calibration-audit.json` SHA为
  `42f85a5324e97481996bb2b08e883dde612f8706b430da48fa7996ebf7c1cb12`；
  原文件保持不变；`calibration-output-boundary-audit.json`附加审计SHA为
  `8c401f4815419d4e09b39f7fac58007a184e5d7fdcae436a0f84cae0e1f16fc6`。29项MANIFEST
  SHA全部通过，MANIFEST SHA为
  `661e6e2b1b65758cb759fd3dd898d397d5b9a4def28fe9c7832b2329ee023175`。

## 本地Agent工作流检查点

- 个人级`~/.codex/agents/spark-helper.toml`已创建：`spark_helper`使用
  `gpt-5.3-codex-spark/high`和`read-only`，仅处理简单、重复、低风险和大输出摘要。
- Spark模型已用独立ephemeral CLI实测可用；新Codex进程成功按名称装载并调用
  `spark_helper`。已运行主会话不能热刷新Agent类型，新对话应自动装载。
- tester、coder、reader、architect和auditor均完成只读健康检查；配置分别使用
  luna-high、terra-xhigh和sol-xhigh。子Agent继承父会话实时sandbox，任务仍须显式限制
  写边界并由主Agent复核。
- 本轮实际使用`Spark`机械盘点same-boundary符号、数据流、测试和规则落点；高能力reader
  独立复核正确性边界，coder实现局部门禁，tester复核测试。各环境本地忽略的
  `AGENTS.md`/`CLAUDE.md`已同步写入原则：Spark优先承担机械搜索、大日志筛选、重复计数及
  路径/SHA/JSON盘点，但保持只读、禁止云端/凭证/进程和高风险判断，结果必须由高能力Agent
  复核。两文件完全一致、未跟踪且继续由`.gitignore`排除。

## 正式point same-boundary fail-closed修复

简单审计确认的重要边界是：普通480 replay的`same_boundary_correctness.available=false`
属于正确的证据缺失表达，但此前正式`_run_goodput_point`的`passed`条件没有消费它，rate
search可能把缺少权威payload correctness的point当作普通性能失败继续搜索。

本轮只修改`experiments/run_competition_metrics.py`和
`tests/test_saver/test_competition_metrics.py`：

- 正式point要求evidence为字典，且`available is True`、`passed is True`；
- unavailable、failed、malformed、缺失或错误标为非必需都会fail closed；point先保存
  `same_boundary_correctness_gate`，随后立即中止rate search；
- connectivity-only和显式diagnostic不要求该证据，但保留原始不可用结论且不能形成性能claim；
- 没有把cold/full-prefill与cache/open-tail、跨run digest、专项资格或aggregate external
  tokens冒充same-boundary oracle；没有修改vLLM、SSD或codec状态机。

验证：

```text
coder选择集：10 passed, 120 deselected
独立tester最终复核：test_competition_metrics.py 132 passed
独立tester：test_trace_pair_diagnostic.py 8 passed
主Agent补强缺失gate异常路径后：12 passed, 120 deselected
git diff --check：passed
```

没有重复运行已有175项trace聚焦或740项全量测试。真正的SAVER same-boundary probe仍需在
书面Go后显式建立primer、GPU-resident reference、可审计压力/驱逐和带request/key/position/
token归属的physical promotion candidate；证据不可用时正式runner现在会直接停止。
最终独立auditor无提交阻断；其唯一低风险建议是未来为完整编排补“失败point已落盘且只执行
一个probe”及broad-except/connectivity/diagnostic gate保留的集成回归。当前helper正反例、
完整相关测试文件和只读调用链审计已确认现实现行为正确。

## `ec027e9`分支同步检查点

- 同步前`gzy`/`origin/gzy`为`ec027e9`，`develop`/`origin/develop`为`7b2dcd3`；
- `git rev-list --left-right --count develop...gzy`为`0 9`，且
  `git merge-base --is-ancestor develop gzy`成功，因此没有分叉或冲突；
- 在`develop`执行`git merge --ff-only gzy`，只把分支指针快进到`ec027e9`，没有生成merge
  commit或改写历史；
- `origin/develop`推送成功，随后切回`gzy`；
- 最终`develop`、`origin/develop`、`gzy`、`origin/gzy`均为
  `ec027e959da878b3bbb514e134671cdb71eb7f7d`，当前工作树干净；
- 合并没有产生新代码状态，故不重复132+8、175或740项测试，也没有启动云端实验。

## 当前唯一任务

`db87c70`的v3物化、persistence三运行/账本、shared-flight、partial-prefix和MLT off/auto/on
最小原生资格及一次固定顺序online/LRU校准已闭合，并观察到5个`recall_probe`加1个其他
state cell的物理恢复分叉；正式point的same-boundary fail-closed runner合同也已补齐。
`ec027e9`代码检查点已无冲突快进合并并推送到`develop`；本次文档提交后四个本地/远端
分支引用继续同步为本文件所在提交，当前切回`gzy`且工作树干净。当前唯一任务是冻结证据并
等待书面Go或明确的新开发任务；未经Go不实现/运行新的same-boundary云端probe，也不运行
顺序平衡、多seed、SLO边界、正式goodput、容量搜索、完整消融或跨connector矩阵。正式pair
或性能点仍必须先取得per-request same-boundary payload correctness；证据不可用、失败或
缺失会立即停止。

## 后续顺序

1. 维持No-Go并保留当前clean分支检查点，不重复现有资格或校准。
2. 只有书面Go后，先实现并补per-request same-boundary payload correctness，再运行顺序平衡、
   多seed和SLO边界正式pair；前者不可用或失败立即停止。
3. 新的书面Go/No-Go通过后，才解冻四项指标、系统开销、容量和跨connector矩阵。

## 停止条件

- 请求身份、trace SHA、arrival、tokenizer/LCP、输出正确性、资源或pair合同失败；
- persistence run identity/commit/dirty、物理因果链、fail-closed断言或
  ledger/index/file reconciliation失败；
- 30秒stall复发、引用/预留未释放或资源无界；
- 两策略数据面或资源不一致；
- LRU出现学习事件；
- 没有物理恢复却被计为SAVER性能点；
- 没有可解释物理分叉。

本交接不包含凭证和大日志，也不是性能结论。

## 书面Go与same-boundary probe行动检查点

2026-07-24用户书面Go只解冻可审计的per-request same-boundary correctness probe实现与聚焦
验证。当前起点为`21c2246a91fafc1f56b243a487534118fa1327ec`，行动前`gzy`、
`origin/gzy`、`develop`和`origin/develop`四引用一致，工作树干净。

本轮唯一任务是建立并验证primer、GPU-resident reference、可审计压力/驱逐和candidate物理
promotion的同边界证据，绑定request/key/position/token、真实GPU恢复与输出payload。probe
证据不可用、失败或归属不完整时立即停止，不以跨边界digest、跨run digest、专项功能资格或
aggregate external token替代。正式goodput、容量搜索、完整消融、最终矩阵、顺序平衡、
多seed和SLO边界仍冻结。

## Same-boundary probe本地代码检查点

代码检查点为`4f0d647`。新增`saver-same-boundary` diagnostic producer，每个pair执行
primer、GPU-resident reference、有界且内容隔离的tier-stress pressure及candidate。门禁只
接受当前run原始JSONL中归属candidate的成功`promotion_gpu_load_completed`，并核对受限
request envelope、key、logical position、token和完整block边界；primer/reference不得出现
promotion。

payload证据由保存的原始SSE严格重解析，全文、usage、SHA和UTF-8长度必须与记录一致；
primer/reference/candidate还绑定同一prompt、runtime token count和token-ID SHA。完整trace
在server前用真实local tokenizer重算token-LCP、eligible reuse和v3 lineage；服务终止并等待
后才读取metrics，最终落盘前再次核对trace/manifest完整身份。所有`process_start`必须字段
完整、clean且commit/model一致。

首轮auditor实际构造出六类false-accept：非完整block、伪造output但保留原SSE、primer漂移、
活跃metrics TOCTOU、manifest TOCTOU和缺字段process identity。全部修复并补负例后，二审
确认无剩余代码级提交阻断。最终本地验证：

- `python -m pytest tests/test_saver/test_trace_pair_diagnostic.py -q`：
  62 passed；
- `python -m pytest tests/test_saver/test_saver_bench_model_args.py -q
  -k 'trace_pair or service_gate'`：16 passed、90 deselected；
- `compileall`、module boundaries、repository hygiene和`git diff --check`通过。

本轮适当使用Spark完成机械符号盘点，结果由高能力reader复核；coder负责局部实现，tester
独立复测，auditor完成两轮只读审计。未修改vLLM、SSD或codec状态机，未启动真实服务、GPU、
云端或正式实验。

当前唯一任务是推送该候选，并在clean原生worktree运行一次最小Qwen3-4B probe。真实
GPU-resident reference、SSD→GPU promotion、终止后shard静默和最终工件哈希未闭合前，
producer只能记为“本地候选”，不能接入正式performance consumer；goodput、容量搜索、
完整消融、最终矩阵、顺序平衡、多seed和SLO边界继续冻结。

## 首次原生same-boundary probe失败

`581a7b8`已推送，clean worktree为`/root/proj21-same-boundary-581a7b8`。原工作树保持
`5a1727a`及全部未知修改。原生先复核专项测试62 passed，然后运行一次Qwen3-4B diagnostic；
门禁失败后立即停止，没有增加probe、pair或seed。

失败工件：`/root/same-boundary-probe-581a7b8`。run共24个请求；两组reference均成功并报告
4096 prompt tokens、4080 cached tokens，但primer、每组首个pressure及candidate被strict
SSE parser以`SSE usage counters must be nonnegative integers`拒绝。原始SSE证明vLLM对
uncached请求省略整个`prompt_tokens_details`，既有sender本来将其解释为
`cached_tokens=0`；strict parser与真实协议不一致。

本次还错误使用`CPU=0.25 GB`，小于一个4096-token Qwen3-4B KV前缀。server log持续出现
`cannot store blocks`，raw telemetry只有admission/lookup/snapshot而没有SSD publication或
candidate promotion。因此该run既暴露runner协议缺口，也不满足物理资源前提；不是payload、
promotion或性能结论。

runner已终止owned server，SSH已关闭，无活动vLLM/SAVER进程。下一步只允许：

1. strict parser在整个`prompt_tokens_details`缺失时严格记`cached_tokens=0`；字段存在时仍
   要求dict及非负整数`cached_tokens`，并补真实帧正反例；
2. 本地聚焦测试和独立审计通过后提交、推送；
3. 使用至少可容纳一个完整4096-token KV前缀的CPU容量及有界SSD容量，重跑同一两个pair；
4. 任一请求、物理publication/promotion、输出或工件合同失败再次停止。

本地最小修复已经完成：整个details字段缺失时记0；字段存在但为空、非object或计数错型时
仍fail-closed，负数和布尔值也有显式反例。trace-pair为68 passed，相关CLI为
16 passed/90 deselected；`compileall`、
module boundaries、repository hygiene和`git diff --check`通过。修复范围仅runner解析器和
正反例，不触及SSD/codec/manager/policy。下一次原生run固定使用同一两个pair，并将资源纠正
为`CPU=1.5 GB`、`SSD=4.0 GB`；不得通过增加pair、probe或seed掩盖失败。

正式goodput、容量搜索、完整消融、最终矩阵、顺序平衡、多seed和SLO边界继续冻结。

## 修正资源后的same-boundary probe停止点

SSE兼容修复提交`1b2af61`已推送。新clean worktree为
`/root/proj21-same-boundary-1b2af61`，原脏树仍为`5a1727a`且全部未知修改原样保留。云端在
正确工作目录复核trace-pair 68 passed；一次最小原生run只调整为`CPU=1.5 GB`、
`SSD=4.0 GB`，继续使用原两个pair、Qwen3-4B、4096 context、32 output、MLT off和固定顺序。

门禁结果为failed并已停止：

- pair 0（RAG）完整通过：reference/candidate均4096 cached tokens；candidate恰有一次成功
  promotion，165 blocks/2640 tokens，request/key/position/token和输出payload全部闭合；
- pair 1（code-scan）reference为4080 cached tokens，但candidate为0，无promotion，输出与
  cold primer相同而非reference相同；
- pair 1 candidate telemetry出现`cpu_pressure_no_ssd_budget`；SSD目录约3.9 GiB，表明当前
  串行两-pair pressure/容量合同不能保证第二组仍有SSD-resident目标；
- raw JSONL无解析错误，run identity、clean commit、模型和tokenizer检查均通过；失败不是
  SSE parser回归，也不能归结为payload恢复错误，因为第二组根本没有物理恢复。

工件：`/root/same-boundary-probe-1b2af61`。`MANIFEST.sha256`九项均通过；SHA：

- `trace_pair_diagnostic.json`：
  `4b65f7446f62bf8251a3bdbd4604ed4f214fdfbd71bfa5620a1d0e395f17fd5c`
- `MANIFEST.sha256`：
  `0dea63dbe87bf7c578df6035ed26c8888ffe93ef77e4175f06c2aa8f94295c17`
- `server.log`：
  `022a8626f1375775ff774e67d3677e0e39decf9782e1e684f87e09df94981a9f`
- `run_status.json`：
  `281f4b2f946cb105dd94adb21d91dbd5d7ba8d90abea63e503d92ae714b978fd`

runner已终止owned server，无活动vLLM/SAVER进程；root overlay约余2.2 GiB，数据盘约余
1.4 GiB。按立即停止合同不重跑、不增加容量/pair/seed。若获得新的书面继续任务，只能先
重做pair-isolated或budget-aware pressure合同，并要求candidate前显式证明目标已发布、已
离开GPU且仍在SSD；否则仍为No-Go。

## 云端磁盘深度清理

门禁停止并固定report后，跨两个分区盘点到三类主要可再生占用：

1. root上的uv下载/构建缓存约10.5 GB，以及本轮same-boundary SSD scratch约4.1 GB；
2. clean旧worktree`/root/autodl-tmp/proj21-adaptive-diag-656c50e`内四个2026-07-18
   run-scoped runtime/SSD目录约13.3 GB；
3. 已被`db87c70`资格替代的P6 fault/persistence/shared/partial历史工件中的SSD payload
   约16 GB。

上述缓存和payload已删除；旧worktree代码、小型JSON/日志/MANIFEST/artifacts仍保留。被
裁剪的旧P6 evidence不再视为自包含可回放工件，不得重新提升为权威证据。以下保护项确认
未删除：

- Qwen3-4B snapshot及`proj21-vllm`环境；
- 原`/root/autodl-tmp/proj21`脏树（仍为`5a1727a`及相同未知修改）；
- `/root/proj21-same-boundary-1b2af61`和两次same-boundary失败report；
- `persistence-v3-db87c70-20260724-184259`、`db87c70` shared/partial结果及
  `saver-persistence-db87c70`。

清理前后可用字节：

| 分区 | 清理前 | 清理后 | 使用率 |
|---|---:|---:|---:|
| root overlay | 2,315,239,424 | 16,907,194,368 | 93%→48% |
| `/root/autodl-tmp` | 1,469,247,488 | 31,290,335,232 | 98%→42% |

合计释放约44,413,042,688 bytes。清理后vLLM 0.23.0可正常import，最新clean worktree仍为
detached clean `1b2af61`，无活动vLLM/SAVER/competition runner。

2026-07-25再次只读复盘：root overlay约余16 GiB，数据盘约余30 GiB，无活动runner。另确认
旧Qwen3-1.7B Hugging Face缓存约3.8 GiB已被当前same-boundary的Qwen3-4B资格取代且无
进程引用，因此删除精确目录
`/root/autodl-tmp/proj21/.hf_cache/hub/models--Qwen--Qwen3-1.7B`；数据盘约余33 GiB，
使用率42%→35%。Qwen3-4B、`proj21-vllm`环境、当前权威证据、所有工作树和失败report均
保留。其余大目录要么是当前模型/环境，要么是仍被current-status引用的资格证据，未继续
删除。

## 2026-07-25继续任务的same-boundary前置合同阻断

按用户要求先复核记录，再继续中断任务。机械盘点由Spark完成后经高能力reader复核，受保护
架构由architect只读审计；三者结论一致：

- 当前单server runner对两个pair重复按空SSD/单pair容量计算的完整tier pressure，且只做
  prompt前缀隔离，没有SSD预算或生命周期隔离；这是第二pair
  `cpu_pressure_no_ssd_budget`的直接原因；
- pair isolation能消除该跨pair容量污染，但不能满足“HTTP candidate发送前证明GPU
  absence”；vLLM权威`num_computed_tokens`未进入`ReqContext`/SAVER manager，现有
  store/SSD事件也不能同时绑定request、target keys、GPU本地边界和当前SSD resident；
- `promotion_gpu_load_completed`提供的request/key/position/token因果证据发生在candidate
  GPU恢复后，不能升级为前置门禁；catalog、策略状态、目录大小和aggregate counter同样不
  可接受。

因此本轮按fail-closed停止，没有修改runner、manager、SSD/codec或vLLM，也没有运行新的
本地测试或云端probe。当前需要新的书面合同选择：

1. 保持“HTTP提交前”字面门禁：能力明确为`blocked/unavailable`，不发送candidate；
2. 把门禁时点定义为“candidate进入scheduler后、SSD load/GPU transfer前”：再实现
   diagnostic-only外部connector adapter、同锁带generation的SSD resident/read-lease
   receipt及pair-isolated server/run/SSD root，并补严格正反例和独立审计。

未经选择不得把第二条路径视为已授权，也不得重跑现有失败、增加SSD容量、pair或seed。

## 2026-07-26 scheduler内前置门禁书面Go

用户已明确允许把门禁时点定义为“candidate进入scheduler后、SSD load/GPU transfer尚未
开始”，并继续实现、聚焦测试和独立审计。本次Go的唯一实现范围是：

- diagnostic-only公开connector adapter取得vLLM直接GPU本地命中边界；
- 将run/pair nonce、stable request ID、target key和logical position绑定到manager；
- SSD在同一锁临界区验证当前catalog generation并取得read lease，门禁事件必须先于物理
  SSD读取和GPU传输；
- 两个pair分别使用独立server、run ID、metrics shards和run-scoped SSD root，最终合并为
  一个不可形成性能claim的正确性报告；
- 缺失、错型、nonce/key/position/generation不一致、GPU仍命中、SSD不resident、lease失败、
  事件顺序错误或输出不一致全部fail closed。

不修改vLLM源码，不增加容量、pair或seed；正式goodput、容量搜索、完整消融、最终矩阵、
顺序平衡、多seed和SLO边界继续冻结。本轮实现前`gzy`/`origin/gzy`为`0f4cfa4`，
`develop`/`origin/develop`为`21c2246`，工作树除本次两份状态文档外无未知修改。

## 2026-07-26 本地前置门禁实现与独立审计闭合

代码/测试检查点为`d0ec06d`（`feat(runtime): 增加 same-boundary 前置正确性门禁`）。
该提交完成：

1. 新增公开边界
   `src.integration.vllm.offloading.diagnostic_connector.
   SaverSameBoundaryOffloadingConnector`。只有candidate携带严格
   `saver.same-boundary-preload.v1`合同时，才在上游lookup前把scheduler直接GPU-local
   tokens绑定到SAVER manager；普通请求原样委托上游connector。
2. Manager在SSD executor submit前要求GPU-local tokens为0、primary无ready/pending、
   无shared flight且完整prefix只来自同一SSD tier；通过事件显式绑定request、nonce、
   receipt、物理key和`key_position_pairs`。
3. SSD catalog增加不持久化的进程内generation。resident receipt在同锁内快照
   generation/locator/checksum/slot并取得现有active-key read lease，提交时单次复核并把
   同一lease转交给真实load job；不改SQLite/file schema、codec或allocator身份。
4. Diagnostic queue-full及pre-enqueue `MemoryError`/`ValueError`会即时释放receipt lease、
   回退pending read bytes且不留下orphan job；manager同时释放CPU reservation、promotion
   ref和transfer job。普通submit路径语义不变。
5. 两个trace pair严格按`start → replay → stop → raw validate`分别运行，各自使用独立
   server、run ID、runtime、metrics和run-scoped SSD root；pair 0失败不启动pair 1。
6. Raw oracle按run/request envelope、probe/pair nonce、receipt/digest、物理key、
   transfer job、logical position和严格事件顺序串联完整SSD→GPU链；伪造
   `key_position_pairs`、错nonce/receipt/job、lease/enqueue失败以及同身份
   `diagnostic_preload_gate_failed`冲突terminal均fail closed。

稳定工作树验证：

```text
python -m pytest tests/test_saver/test_diagnostic_connector.py \
  tests/test_saver/test_offloading_policy.py \
  tests/test_saver/test_offloading_ssd_tier.py \
  tests/test_saver/test_trace_pair_diagnostic.py \
  tests/test_saver/test_saver_bench_model_args.py -q
346 passed

python scripts/check_module_boundaries.py
module boundaries: passed
python scripts/check_repository_hygiene.py
repository hygiene: passed
python -m compileall -q src experiments scripts tests/test_saver
git diff --check
```

独立tester最初发现queue-full即时释放与key-position物理集合绑定缺口；独立auditor随后发现
非`RuntimeError` pre-enqueue异常泄漏和冲突gate-failed raw false-accept。四项均已加入
run/restart或raw伪造反例并闭合；auditor最终结论为无剩余代码级阻断。

本地证据不能替代真实服务验证。尚未运行真实Qwen3-4B/GPU diagnostic，也未验证新adapter
在原生服务中的GPU-local absence、真实SSD→GPU链和停服后raw shard；当前不得形成真实服务
正确性或性能claim。提交/推送文档检查点后等待明确云端执行指令；若继续，只能从新tip建立
clean detached worktree并运行一次两pair隔离的最小原生diagnostic。正式goodput、容量搜索、
完整消融、最终矩阵、顺序平衡、多seed和SLO边界继续冻结。

## `d22b2a1`原生same-boundary门禁失败与停止

用户于2026-07-26明确要求开始云端原生验证。本轮先确认本地
`gzy`/`origin/gzy`/`develop`/`origin/develop`均为
`d22b2a1551056c035ebdea86c00704e85e8ea52e`且工作树干净。云端原
`/root/autodl-tmp/proj21`仍为`5a1727a`并保留全部未知修改；只fetch当前提交并新建
detached clean worktree`/root/proj21-same-boundary-d22b2a1`，没有reset、clean、stash或
覆盖原树。进程级Git credential cache在fetch后立即退出并删除。

原生环境和输入身份：

- RTX 4090 24 GiB，driver 595.58.03；CPU cgroup为12 cores，memory cgroup为90 GiB；
- Python 3.12.13、PyTorch 2.11.0+cu130、vLLM 0.23.0、LMCache 0.4.7、
  Transformers 5.12.1；
- Qwen3-4B snapshot revision`1cfa9a7208912126459214e8b04321603b3df60c`，
  runtime tokenizer为`Qwen2Tokenizer`；
- v3 low-pressure trace为480请求，trace SHA
  `30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`，
  manifest SHA
  `4dd8fe0c3fe2970aee340df694c0d5c4bde465b1a926c5c7394cb3a479298978`；
- 固定pair为RAG`trace-00000/trace-00001`和code-scan
  `trace-00336/trace-00337`，两组prompt均由真实tokenizer复核为4096 tokens；
- 云端同提交组合聚焦回归为`346 passed in 19.54s`，没有重复740项全量。

唯一一次运行继续使用context 4096、output 32、CPU 1.5 GiB、SSD 4.0 GiB、MLT off和
固定pair/seed。新runner拒绝持久`--saver-ssd-root`，因此本次每pair使用独立server、run ID、
metrics和run-mode SSD root。pair 0失败后立即停止，pair 1没有启动，也没有通过加容量、
pressure、pair或seed重跑。

pair 0的原始事实：

- primer/reference/candidate都成功返回32 output tokens；cached tokens分别为0/4096/0；
  三者output SHA均为
  `f56e56bdc962dcf505d3f326fc65aead692fae1910d986815f54465d3b14b294`，
  SSE重解析、长度和输出一致性检查通过；
- `1785043392251634830 ns`的`diagnostic_adapter_attested`成功绑定当前run、request、
  probe/pair nonce并记录`gpu_local_tokens=0`；
- `1785043392265185072 ns`的`diagnostic_preload_gate_failed`以
  `failure_code=not_ssd_only_same_boundary`在SSD executor submit和GPU transfer前拒绝
  candidate，绑定256个target key；
- 门禁前这256个target key均已成功`ssd_store_complete`，没有resource/policy-skipped，
  但从256条candidate lookup重建可见91个块仍为CPU primary ready，其余165个落在
  SSD/missing侧；当前合并failure code没有直接拆出二者，也不能证明165个在门禁时仍全部
  resident。当前pressure没有建立“完整prefix只在SSD”的物理前提；
- 没有`diagnostic_ssd_receipt_acquired`、`diagnostic_preload_gate_passed`、
  `ssd_load_complete`或`promotion_gpu_load_completed`，candidate为全量重算，不能形成
  same-boundary SSD→GPU证据；
- 后续同request scheduler callback因已有failed binding记录一次
  `adapter_ValueError`，它发生在上述manager gate失败之后，不是第一根因；
- request_finished终态snapshot中active plan/waiter/flight/transfer job/reserved ref、
  secondary active ref和pending read bytes均为0；shared mmap精确删除且无错误；runner结束
  后无活动vLLM/SAVER进程。server shutdown日志同时记录一次强制终止剩余owned进程及一个
  由`resource_tracker`清理的semaphore警告，因此只能确认SAVER内部状态无泄漏，不能声称
  OS级关机绝对无残留。

报告还暴露一个独立的fail-closed缺陷：
`_finalize_saver_same_boundary_diagnostic`真实返回值缺顶层`pair_index`，而
`_run_saver_same_boundary_pair_isolated_diagnostic`按该字段计算完成pair和逐pair检查。现有
隔离测试用fake finalizer人为返回`pair_index`，没有覆盖真实组合。因此本次顶层只显示
`two_pairs_completed`和`pair_runs_independent`失败、nested pair index为`null`，真实
`not_ssd_only_same_boundary`根因只能在嵌套检查和raw事件中看到；即使未来两个pair物理通过，
当前顶层汇总仍会产生假阴性。该问题不会把失败误报为通过，但下次运行前必须修复并补真实
finalizer→isolated orchestrator集成回归；`run_status`也必须保留结构化首个失败pair和内层
failure code，不能继续只暴露隔离层检查。

失败工件：

```text
/root/same-boundary-probe-d22b2a1/
trace_pair_diagnostic.json SHA256:
6f70d18da25e7a3dfc1f05e2caa2ad10109d2810b50aa1a93727af91e3f6e1ef
MANIFEST.sha256 SHA256:
afb4cbf02835d3c654da392c9b85ddbe19e51730e763860964e59ffbadf89269
run_status.json SHA256:
65f19e8db96ffe3935f920aa39613bcdafc7efe0375a4b0afb7998538302322b
```

`MANIFEST.sha256`共15项并已完整`sha256sum -c`通过。为保持失败工件自包含，pair 0的
run-mode slab没有删除；结束时root overlay约余12 GiB、数据盘约余33 GiB。

当前唯一任务是冻结该停止点并等待明确的局部修复指令。若继续，先在本地：

1. 给真实finalizer结果补权威`pair_index`，增加不使用fake finalizer的组合正反例；
2. 把`not_ssd_only_same_boundary`遥测拆分为CPU ready、pending、shared-flight、
   secondary missing等可审计计数；
3. 在不增加容量、pair或seed的前提下修正pressure/生命周期，使完整目标prefix在candidate
   scheduler lookup前已离开CPU但仍完整resident于SSD。

完成聚焦测试和独立审计后仍不得自动重跑云端。正式goodput、容量搜索、完整消融、最终矩阵、
顺序平衡、多seed和SLO边界继续冻结。

## 2026-07-26 same-boundary本地根因修复

用户随后要求全面检修、联网学习相关论文/工程实现并彻底修复本地问题。本轮修复起点为
`ef16fc0562284862121242fd4e9a17314068a5aa`；`develop`与`origin/develop`仍为
`d22b2a1551056c035ebdea86c00704e85e8ea52e`。本轮没有SSH或云端运行，没有修改云端
`5a1727a`脏树或`d22b2a1`clean worktree，也没有运行正式goodput、容量搜索、完整消融、
最终矩阵、顺序平衡、多seed或SLO边界。

外部资料复核包括vLLM公开Offloading Connector/多层tiering设计、LMCache、IMPRESS、
Mooncake、HiFC、KVDrive、Bidaw和Strata。可采纳的共同边界是：GPU-local、external
lookup-ready、receipt/resident和真实transfer必须分开；异步分层搬运需要显式、可归属且有界
的生命周期。没有把direct GPU-SSD或近似/部分KV方案移入当前CPU-primary公开connector架构。

本地修复：

1. `saver-same-boundary`是payload correctness probe而非策略收益测试，仅该模式强制
   `policy_mode=lru`。runner使用真实tokenizer、服务端`_discovered_num_gpu_blocks`和解析后
   KV geometry，按`P >= G + C + F`选择content-distinct displacement的最短请求前缀；
   同时要求`T + C + 2F`保守SSD预算和实际selected backed upper bound均不超容量。该模式
   拒绝`--workload-gpu-blocks`及`--ablation`，不增加容量、pair或seed。
2. manager在任何wait/I/O前完成gate-time全prefix分类：GPU-local tokens、
   `scan.terminated`/terminal key、CPU ready、pending、shared-flight、
   `secondary_lookup_ready`和absent。只有单一secondary覆盖完整prefix且SSD receipt在同锁
   临界区证明完整key/generation/locator/checksum/slot并取得read lease后才通过；
   receipt覆盖不全立即释放并以`receipt_coverage_mismatch`失败。
3. 相同终态scheduler callback幂等短路，不再进入上游lookup或制造
   `adapter_ValueError`；身份漂移记录独立`diagnostic_candidate_binding_conflict`并保留首因。
4. 真实finalizer要求单一pair index与pair isolation一致并返回顶层`pair_index`；orchestrator
   和`run_status`保留首个失败pair、内层failure code、failed checks及pair runtime路径。
5. runner关停验证整个owned process group，记录SIGTERM、SIGKILL升级、return code、
   stdout drain join和group absent。强杀或未收敛会使pair失败并阻止pair 1；没有修改vLLM
   multiprocessing、手工删除semaphore或通配符清`/dev/shm`。
6. owned-server registry的register/unregister使用跨进程事务锁和唯一临时文件；cleanup在
   锁内取snapshot、锁外严格验证/终止、再按exact identity事务删除。损坏JSON、非list、
   权限失败、身份不明、信号失败、root leader消失但PGID仍存活都保留登记并fail closed。
7. scheduler在preload gate前对CPU-ready/missing diagnostic lookup返回`None`，
   `prepare_load`另有硬拒绝；只有完整reclassification、唯一secondary和receipt exact-key
   覆盖后才允许load。失败adapter/gate/binding conflict按同一可信envelope和时间戳保留首因；
   connector只在合同完整验证后传递identity，错误合同不能伪造归属。

本轮使用Spark只做机械符号/路径/测试盘点，结果由reader/tester、architect及主Agent复核；
局部manager/adapter实现交给coder，最终代码与证据交给auditor独立只读审计。当前验证：

```text
owned-server registry/cleanup专项：20 passed，110 deselected
connector + trace diagnostic：87 passed
五文件组合聚焦（含SSD tier）：385 passed
python -m pytest tests/test_saver -q：881 passed
module boundaries：passed
repository hygiene：passed
compileall：passed
git diff --check：passed
```

本地代码检查点为`2c50190`。独立auditor最终结论为`NO-BLOCK`，没有剩余代码级安全性或
正确性阻断。上述结果仍只是本地合同回归，不是新的Qwen3-4B原生正例。
`d22b2a1`失败工件继续作为唯一原生事实。代码检查点`2c50190`与初版handoff检查点
`a97f243`已推送；本文所在tip只闭合推送后状态。当前唯一任务是冻结本地证据并等待用户新的
明确原生Linux/GPU执行指令；获得指令后才可从新tip建立clean detached worktree，运行一次
两pair隔离的最小原生diagnostic。

## 2026-07-26 `c947811`原生diagnostic启动检查点

用户已明确要求开始远端测试和诊断。本次只运行一次Qwen3-4B两pair隔离的same-boundary
diagnostic；正式goodput、容量搜索、完整消融、最终矩阵、顺序平衡、多seed和SLO边界仍冻结。

- 云端旧`/root/autodl-tmp/proj21`仍为`5a1727a`且有原未知修改，未reset、clean、stash或
  覆盖；新建detached clean worktree`/root/proj21-same-boundary-c947811`；
- GPU为RTX 4090 24 GiB、driver 595.58.03且run前空闲；root约余12 GiB、数据盘约余33 GiB，
  工件改放`/root/autodl-tmp/same-boundary-probe-c947811`；
- 云端新worktree五文件组合聚焦回归为385 passed；
- trace/manifest SHA分别精确匹配`30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`
  和`4dd8fe0c3fe2970aee340df694c0d5c4bde465b1a926c5c7394cb3a479298978`；
  真实`Qwen2Tokenizer`复核`trace-00000/00001/00336/00337`均为4096 tokens；
- 固定资源沿用旧run：GPU utilization 0.4、context 4096、max model length 4608、
  output 32、max seqs 4、CPU 1.5 GiB、SSD 4 GiB、MLT off、port 19561。

本检查点之后只允许启动这一次run。pair 0失败不启动pair 1；任何trace/tokenizer/request、
SSD-only receipt、真实SSD→GPU链、输出、资源、30秒stall或process-group shutdown门禁失败
都保留工件并停止，不自动重试。

## 2026-07-26 `c947811`原生same-boundary正例

上述唯一一次run已完成且没有重试。工件位于
`/root/autodl-tmp/same-boundary-probe-c947811`，顶层schema为
`saver.same-boundary-correctness-probe.v1`，`available=true`、`passed=true`、
`failed_checks=[]`，`run_status.status=passed`。

- pair 0/1的run ID分别为
  `1785056948744412554-p10491-port19561`和
  `1785057002233930057-p10491-port19561`，server/runtime/metrics/SSD root相互隔离；
- 两pair均为primer cached tokens 0、reference/candidate cached tokens 4096、
  prompt 4096、completion 32；reference与candidate输出SHA逐pair一致；
- 每pair的adapter attestation、receipt、preload gate、receipt transfer、
  `ssd_load_complete`和`promotion_gpu_load_completed`各有唯一严格递增链；
- receipt/gate/transfer/load/promotion覆盖的256个key完全相等，logical position为
  `0..255`，完成256 blocks/4096 tokens；generation、job、request、run、pair nonce一致；
- 两pair的24项链检查全部通过；raw JSON解析错误、foreign run、binding conflict、失败或
  冲突terminal均为0；所有请求HTTP 200、SSE parse error为0；
- 外层runner shutdown均为`forced_kill=false`、`group_absent=true`、
  `root_returncode=0`、stdout drain joined和clean；结束后registry为`[]`，无活动
  vLLM/SAVER或GPU compute进程，`/dev/shm`无残留；
- 远端27项`MANIFEST.sha256`完整校验通过。MANIFEST、trace diagnostic和run status的SHA
  分别为`971a8c9e0631499738a8890d79d63d9f86cde7207929dbbbed8be9396fb8ab27`、
  `0b03e9a3ab3359e4273f1e01bbc755d8c3ad5ce054238e2bf866c5e516d2688f`和
  `8484f8092d15f1e85ac9c226a0d5a3d210f800545c0c179bdbcab6c6bb4607be`。

独立tester逐行复核raw JSONL，独立auditor最终结论为
`SAME-BOUNDARY EVIDENCE ACCEPTABLE / NO RAW-CHAIN BLOCKER`。两次server shutdown日志均有
vLLM内部`force killing remaining processes count=1`及Python `resource_tracker`回收一个
semaphore的警告；外层runner-owned clean和无残留可采信，但不得声称vLLM内部绝对无强杀或
无泄漏。独立tester的本地精简副本只含14个MANIFEST条目；完整27项校验由主Agent在远端完成。

该正例只闭合两个固定pair的per-request same-boundary payload正确性与真实SSD→GPU因果链，
不是性能结论，也不覆盖真实crash/after-publish orphan跨重启reconciliation。正式goodput、
容量搜索、完整消融、最终矩阵、顺序平衡、多seed和SLO边界继续冻结。当前唯一任务是冻结
证据并等待用户新的明确任务或书面Go。

## 2026-07-26 分支同步检查点

用户要求更新项目内文档并把`gzy`合并到`develop`。同步前工作树干净，
`gzy == origin/gzy == fbec2f362f3d2d0cbc1ffcd07667704fca1189c7`，
`develop == origin/develop == d22b2a1551056c035ebdea86c00704e85e8ea52e`；`develop`是
`gzy`的祖先，因此只允许fast-forward，不创建额外merge commit，也不改写历史。

本文所在tip只记录原生same-boundary正例、关停caveat、正式性能冻结边界和本次分支同步，
没有代码或工件变化。提交后执行：

1. 推送`gzy`文档tip；
2. 将`develop`以`--ff-only`快进到同一tip并推送；
3. 切回`gzy`，核对`gzy`、`origin/gzy`、`develop`与`origin/develop`完全一致且工作树干净。

同步完成不构成新的实验Go。当前唯一任务仍是冻结证据并等待用户新的明确任务；正式goodput、
容量搜索、完整消融、最终矩阵、顺序平衡、多seed和SLO边界继续冻结。

## 2026-07-26 赛题对齐与测试精简检查点

用户要求以proj21赛题为唯一目标复盘项目、Codex开发方式和881项测试。行动前
`gzy`、`origin/gzy`、`develop`、`origin/develop`均为`5576991`，工作树干净；本轮没有修改
生产代码、云端工作树或实验工件。

结论：

- 项目没有偏离GPU/CPU/SSD三级KV管理、透明vLLM集成和自适应策略方向；
- 数据正确性和工程质量证据强，但性能30%、系统开销20%、通用性20%仍缺正式比赛证据；
- 当前只资格化Qwen3-4B、4096 tokens、单NVIDIA GPU、单KV group；8192+、多模型/硬件、
  online优于LRU和默认快传输均未证明；
- same-boundary之后继续扩大proof runner、失败枚举和动态文档的边际收益已经过低，应冻结；
- 详细报告为
  [`docs/analysis/2026-07-26-contest-alignment-and-test-audit.md`](../../docs/analysis/2026-07-26-contest-alignment-and-test-audit.md)。

测试精简范围只涉及低风险样例和runner纯转发：

```text
原集合：881项
新集合：786项（-95，-10.8%）
受影响八文件：145 passed in 22.35s
完整新集合：786 passed in 43.47s
```

未删除SSD事务、promotion/shared-flight/partial-prefix、persistence、native fault、
same-boundary物理链或正式指标fail-closed核心测试。独立审计发现并纠正了精简过头的
runner/检查器合同：以8项聚焦回归保留基线禁用APC、request ID、LMCache指标、
service-gate隔离、策略标注、同盘工件移动及边界/hygiene规则族；没有生产代码变化。
最终独立只读审计为`NO-BLOCK`，独立collect-only确认786项和受影响八文件145项。当前唯一
任务恢复为
冻结证据并等待新的书面性能Go。获得Go后先做固定trace/资源/SLO的最小4096/8192性能和系统
开销定点；不直接启动正式goodput搜索、容量搜索、完整消融或最终矩阵。

## 2026-07-26 单元测试从零重建检查点

用户明确否决786项精简结果，要求删除全部旧单元测试，并指定由
`gpt-5.6-terra/medium`从生产合同重写且最终不得超过200项。行动基线为`d74f69b`，
`gzy`相对`origin/gzy`ahead 1，工作树干净。

实际变更只在`tests/test_saver/`及本检查点文档：

- 删除旧29个测试文件、786个收集项、20250行测试源码，历史仍可由Git恢复；
- terra-medium新建8个文件、72个收集项、1248行，没有机械搬运旧测试；
- 未修改生产代码、实验runner、脚本、配置或云端工件。

核心覆盖包括SSD完整块/restart/corruption/capacity/cancel、有界executor、真实promotion
完整/partial/shared-flight状态机、persistence rejected-load与逐key causal token、物理
external-hit、策略/LRU、same-boundary完整raw链及正式消费/真实pair-isolated停止控制、
runner基线、artifact、boundary和hygiene。真实vLLM/GPU、MLT、跨进程crash/orphan、完整
trace replay和正式矩阵继续由原生集成资格承担。

验证：

```text
python -m pytest tests/test_saver -q
72 passed in 7.31s

python -m pytest tests/test_saver --collect-only -q
72 tests collected

module boundaries: passed
repository hygiene: passed
compileall、saver_bench --help、run_competition_metrics --help、git diff --check：passed
```

terra-medium初稿27项；主Agent两轮退回正例、因果归属和状态机缺口。独立auditor两次
`BLOCK`后，补齐真实async pair-isolated停止、partial多KV-group截断和确定性executor同步；
最终独立只读审计为`NO-BLOCK`。当前唯一任务恢复为冻结本地证据并等待用户后续指令；本次
重建不构成云端或正式性能Go。

## 2026-07-26 测试重建分支同步检查点

用户要求推送`gzy`并合并到`develop`。同步前工作树干净，`gzy=2eb8d81`，
`develop=origin/gzy=origin/develop=5576991`，且`develop`是`gzy`的祖先。本文所在tip仅记录
同步边界，不修改生产代码或测试；提交后推送`gzy`，以`--ff-only`将`develop`快进到同一tip
并推送，最后切回`gzy`核对本地/远端四个引用一致。此次同步不重复已经在相同代码和环境通过
的72项测试，也不构成云端或正式性能Go。

## 2026-07-26 数据层性能优化启动检查点

用户在系统性审计后选择并要求实施性能优先整治方案。行动前
`gzy`、`origin/gzy`、`develop`和`origin/develop`均为
`7922c4465e470a4c1e85f2f812bcd09f6c1e20d5`，工作树干净；当前生产代码仍绑定
`2c50190`，72项核心测试绑定`2eb8d81`。既有v3、persistence、promotion/shared-flight/
partial、same-boundary原生正确性和MLT资格不重做。

本轮唯一任务是降低CPU-primary公开connector主线的数据搬运、promotion控制、SSD读写争用、
无效写回和遥测开销。用户选择：

- 受控比较vLLM 0.23.0与0.26.0，只有公开API兼容、正确性通过、低压力退化不超过5%且
  SSD复用指标改善至少5%才升级；
- 主线保持CPU-primary，direct GPU-SSD仅在主线未达15%目标且画像证明CPU为主要瓶颈时进入
  隔离research spike；
- 无复用/低压力退化上限为5%，SSD真实复用点至少一项核心指标改善15%，否则回退。

允许修改范围为`src/integration/vllm/offloading/`、必要的runner配置、少量核心测试以及
动态状态/交接/稳定设计文档。禁止修改vLLM源码、在线压缩、部分层/头语义、restart文件/
SQLite事务格式或恢复第二套数据面。namespace/key/checksum、完整块原子发布、vLLM CPU/GPU
所有权、真实GPU完成计数和所有资源硬上限不得放宽。

以上段落是行动启动时的历史事实，当时尚无代码、测试、原生运行或性能收益结论。

## 2026-07-26 数据层性能本地候选完成检查点

行动基线为`7922c4465e470a4c1e85f2f812bcd09f6c1e20d5`；本地代码候选已提交为
`5052004f2face83283472c79d6ee084009234c37`，未上云。
vLLM 0.26审计确认spec/config、lookup enum、worker和生命周期均为断裂式变化，本轮升级
`No-Go`，保持0.23.0。已实现：

- run-slab直接恢复到primary预留但unready rows，完整job校验和最终取消门禁后才ready；
  restart继续独立staging；
- foreground read worker保留、write有界公平、queued cancel立即释放队列容量；
- reserve前SSD batch residency revalidation，保留三态、coordinator副作用和多tier短路；
- MLT性能默认`off`，`auto/on`仍用于显式资格；
- summary按request维度聚合policy decision/feedback并保持phase/state和总量可展开。

独立审计推动修复了request ID丢失、feedback计数、LRU summary线性增长、run/restart
pre-enqueue异常的active/read-budget泄漏和executor取消后假性queue-full。最新本地验证：

```text
python -m pytest tests/test_saver -q
90 passed
module boundaries、repository hygiene、compileall、两个关键CLI help、git diff --check：passed
```

最终独立只读审计结论为`NO-BLOCK`。

未运行原生Linux/GPU或Qwen3-4B固定点，没有性能收益claim。提交并推送新候选后，当前唯一
任务是从该提交建立detached clean worktree，只跑相同trace/资源/arrival的4096/8192固定
A/B：正确性或资源合同失败立即停止；低压力退化超过5%回退对应改动；SSD真实复用点若没有
至少一项核心指标改善15%，不进入direct GPU-SSD，也不扩大实验。正式goodput、容量搜索、
完整消融、最终矩阵、顺序平衡和多seed继续冻结。

## 2026-07-26 4096固定A/B失败与回退检查点

本地候选推送后，云端从clean detached worktree运行基线`7922c446`和候选文档tip
`3cb4e436`。两点使用同一Qwen3-4B snapshot、v3低压力4096 trace
`30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`、
1 RPS arrival、CPU 0.25 GiB、SSD 4 GiB、显式MLT off及相同并发/几何/SLO。两点均
480/480完成、0失败，commit/dirty、trace/arrival/request/response/token-LCP、资源和
SSD物理往返门禁通过。

候选相对基线的TTFT p50改善0.10%、p95回退1.47%，E2E p50/p95回退2.29%/3.08%，固定
吞吐只改善0.026%。SSD load mean/p95分别改善23.75%/37.35%，但这是内部阶段指标，不能
替代书面Go指定的端到端p95 TTFT或固定吞吐至少改善15%。external-hit tokens从16064降到
14784。按门槛判定候选`No-Go`，没有启动8192服务点、goodput搜索、容量搜索、完整消融或
最终矩阵。

进一步对账表明，两点promotion完成的唯一SSD key集合均为198且完全相同；恢复归属为48个
请求对46个请求，7个请求的恢复块数不同，SSD promotion tokens为11424对10032。
跨run有32/480个输出SHA不同，但与这7个请求无交集，且双方自身请求身份、输出长度和完整性
通过；因此只记录为数值路径diagnostic，不宣称payload损坏，也不宣称same-boundary已由
480 replay闭合。

权威工件：

- 基线：`/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/base/`，
  `competition_metrics.json` SHA256
  `58a19b32aabf0ea7e75f155a0da7a2368ecbd22d81f5ad496f8f00df108b1962`；
- 候选：`/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/candidate/`，
  `competition_metrics.json` SHA256
  `4030f6505e47cfb7ef03427199afef2e01f82b53d911701d77b1ed5a0d9f3696`；
- 已物化但未运行的8192 bundle：
  `/root/autodl-tmp/proj21-perf-ab-3cb4e43/trace-8192/`，trace SHA
  `a14bd4c01111c45f0c51a370072fe2dd70217ff184f4098fec3fabb2661e8b81`。

云端runner/vLLM进程均已退出，两个worktree保持clean，SSD payload已由runner清理，
`/root/autodl-tmp`约余26 GiB，SSH控制连接已关闭。云端原有脏工作树未触碰。

选择性回退已完成且没有机械revert整个`5052004f`：正常路径恢复job staging、全worker
全局load优先、逐key/逐tier revalidation、逐事件策略producer和MLT `auto`默认；只保留
queued cancel立即释放deque容量、run/restart任意pre-enqueue异常资源回滚，以及历史
batched工件的`event_count` consumer兼容。42项聚焦、77项全套与collect-only、module
boundaries、repository hygiene、compileall、两个关键CLI help和`git diff --check`均通过。
当前唯一任务是提交推送后只执行一次同4096 trace的rollback确认；8192及所有搜索/矩阵继续
冻结。

## 2026-07-26 rollback原生确认完成检查点

选择性回退提交为`24d6f513b659d21000a8663f85f4146eb8670a05`，已推送到`origin/gzy`。
云端建立detached clean worktree`/root/proj21-rollback-24d6f51`；原生77项测试、
module boundaries、repository hygiene和diff check通过后，只运行一次与前两点完全相同的
4096 rollback connectivity点，没有启动8192。

该点480/480完成、0失败，commit/dirty、trace/arrival、request/response、token-LCP、资源、
SSD物理往返均通过，load/parse error为0。相对首个基线，TTFT p50/p95改善5.69%/0.94%，
E2E p50/p95改善9.40%/6.84%，固定吞吐回退0.025%，没有触发低压力5%退化护栏。

198个唯一SSD恢复key与基线集合完全相同，但逐请求/逐token归属没有完全复现：rollback为
46个promotion请求、10016 promotion tokens、14784 external-hit tokens；基线为
48/11424/16064，候选为46/10032/14784。rollback与基线另有24/480输出SHA不同；双方自身
身份、长度和完整性通过。以上只能写为跨run调度/数值路径diagnostic，不能声称逐请求归属
baseline-equivalent、不能把延迟变化归因于保留修复，也没有证据升级为payload损坏。

rollback工件为
`/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/rollback-24d6f51/`，
`competition_metrics.json` SHA256为
`b3cee76b56d5ceee751af75fabd77c9c5529fb461e8f7ec9b09130b3dcd41440`。
结束后runner/vLLM/GPU进程为0，SSD payload已清理，worktree clean，数据盘约余26 GiB，
SSH控制连接已关闭；云端原脏工作树仍未触碰。

独立审计结论为`NO-BLOCK`：rollback功能/安全确认通过并终止本轮，但不形成性能收益或
逐请求物理归属等价claim。当前唯一任务是冻结证据并等待新的明确任务；不重跑4096、不运行
8192，也不启动goodput、容量、消融或矩阵。

## 2026-07-27 结构性数据路径候选与供给上界检查点

用户已书面解冻新的结构性数据路径审计和极少量固定性能诊断，并把指标优先级明确为：
有效上下文扩展、吞吐和真实缓存命中率最高，平均访问延迟其次，系统资源消耗再次。正式
goodput边界搜索、容量搜索、完整消融、最终矩阵、顺序平衡和多seed仍冻结。

源码审计确认旧候选优化的是SSD load内部copy，却没有改变可恢复前缀供给。当前4096
rollback中，promotion请求平均只恢复约238 token，几乎贴住旧256-token probation；
因此新候选改为：

1. canonical owner store frontier在`run + adaptive + deferred`路径按factor 4几何增长，
   其他路径未显式覆盖时保留旧线性factor 1；
2. admission后若仍超过CPU primary容量，只保留logical `[0,K)`的完整KV-group；
3. run slab load按slot排序，把连续slot的header/payload组成有界`preadv`，系统调用由
   每块2次降为每个连续段1次；restart文件路径和SSD/codec状态机不改。

在提交候选前，先用旧稳定clean worktree
`/root/proj21-rollback-24d6f51`运行了只改变
`--saver-store-probation-tokens 1024`的供给上界探针。它与rollback使用同一Qwen3-4B
snapshot、4096 v3 trace SHA
`30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`、
1 RPS arrival、CPU 0.25 GiB、SSD 4 GiB、MLT off和480请求：

- 480/480完成、0失败，门禁通过；
- external-hit tokens `14784→38544`（+160.71%）；
- SSD→GPU完成key `198→596`；
- TTFT p50 `161.79→162.61 ms`（回退0.50%）；
- TTFT p95 `360.55→457.50 ms`（回退26.89%）；
- CPU core-seconds +4.72%，峰值RSS -2.11%；
- 1 RPS受arrival限制，吞吐变化0.002%没有解释力。

探针工件：
`/root/autodl-tmp/proj21-structural-probes/probation1024-24d6f51/`，
`competition_metrics.json` SHA256
`7092378a27dde638c1110ddeedc0555492f5b4d3983199e5898d91c8f4199e31`。
它只证明供给路线值得继续，不能作为最终收益或1024参数claim。当前唯一任务是固化本地
候选后建立clean云端worktree，只运行一次相同4096候选点和一个固定饱和吞吐诊断；若真实
命中增幅没有保留、吞吐不改善或请求/资源/物理命中合同失败，停止并返回恢复前沿设计。
候选达标后才一次性补核心正确性、安全回归和独立只读审计。

第一版clean候选已提交并推送为
`950506cc07d1259b0f51ffcafab3134c3705c257`，云端detached worktree
`/root/proj21-structural-950506c`保持clean。相同4096固定点480/480完成、0失败且门禁
通过；相对rollback：

- external-hit tokens `14784→17040`（+15.26%）；
- SSD→GPU key `198→253`；
- TTFT p50/p95回退3.23%/7.58%；
- SSD load p95 `97.73→72.85 ms`，连续slot `preadv`内部收益成立；
- 1 RPS吞吐仍受arrival限制。

工件：
`/root/autodl-tmp/proj21-structural-probes/candidate-950506c-4096/`，
`competition_metrics.json` SHA256
`ecdfc9fabd194eccd9b157dc551a14c35ae8b8f613f8758accecc0f63cb680fd`。

该中间候选证明向量读取应保留，但owner 1仍为旧256-token frontier，使几何增长只在后续
owner生效，明显没有兑现1024上界探针。因此第二批本地修改仅在未显式配置且为
`run + adaptive + deferred`性能路径时把首轮默认改为64 logical blocks（Qwen为1024
tokens）；restart/eager/非性能路径仍为旧16 blocks，显式值覆盖。下一步提交第二批clean
候选并只重跑同一4096点；未保留显著命中增幅就停止，不运行饱和点。

## 2026-07-27 第二版候选原生固定点与停止检查点

第二版提交并推送为`e1345eb9349c09e004327915f509313bb371bbc7`，云端clean detached
worktree为`/root/proj21-structural-e1345eb`。4096/1 RPS固定点480/480、0失败，全部
connectivity门禁通过；相对rollback，external-hit tokens `14784→37456`
（+153.35%），SSD→GPU key `198→635`（+220.71%），TTFT p50/p95回退1.82%/26.66%，
CPU core-seconds增加3.49%，RSS基本不变。用户明确接受以部分TTFT换取更大的上下文供给
和吞吐潜力，因此该点按真实命中收益保留候选；但不把1 RPS写成吞吐收益。

1 RPS候选工件：
`/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-4096/`，
SHA256 `74c0bed210ee7f0e4474bf5f155c9763a09ab550e73834a30587c191df3f0b23`。

随后只做固定2 RPS配对，双方使用同一冷重算标尺
`300147.5427299738 us / 4096 tokens`。rollback与候选均480/480、0失败、精确arrival
通过并跟上输入；实际吞吐1.9873/1.9861 RPS，候选-0.06%，所以该点没有吞吐改善或伤害
证据。候选external-hit tokens/SSD→GPU key为16832/575，对照13264/199；TTFT p95回退
43.39%，SLO-goodput回退4.30%。工件：

- rollback：
  `/root/autodl-tmp/proj21-structural-probes/rollback-24d6f51-rps2/`，
  SHA256 `47b73b613732e7e53a2bdb4e0a9b1c1ca715cd9223a8514930856eb32502b72a`；
- candidate：
  `/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-rps2/`，
  SHA256 `3bf2519ebc49bc8c9a5b7ddc416a8c2cf9032ec8404d559d5a905a5f9f8ab9b2`。

为确认2 RPS是否仍受arrival限制，透明追加单个4 RPS候选诊断。该点480/480、0失败，但
dispatch lag超过250 ms，精确arrival replay门禁失败；表面3.6627 RPS及其他指标均作废。
按停止条件未运行4 RPS rollback、8192或其他速率。作废工件：
`/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-rps4/`，
SHA256 `f93a96dc2509c6b4a1d176e6f92dc4c4304012595e2724699d56220283c3334a`。

云端runner/vLLM/GPU进程已退出，SSD payload由runner清理，数据盘约余26 GiB，原脏工作树
未触碰。当前唯一任务是本地集中回归、独立只读审计和文档提交；正式goodput、有效上下文
扩展倍数、容量、8192、完整消融和最终矩阵继续冻结。

独立审计随后指出：第一版capacity clamp无条件生效，会改变restart/eager/linear及关闭
admission路径对oversized store的旧有原子失败语义。收尾修复把clamp严格限制为
`admission_enabled && store_frontier_mode == geometric`；性能路径仍按已验证逻辑选择
leading完整KV-group，其他路径继续把oversized输入交给上游并保持原失败行为。新增直接
回归覆盖geometric完整group、两个旧路径负例、性能/非性能默认值，以及run-slab连续
`preadv`、`IOV_MAX`分批、cancel/checksum/short-read fail-closed和引用归零。

本地集中验证（同一工作树）：

- `python -m pytest -q tests/test_saver/test_core_manager_lifecycle.py
  tests/test_saver/test_core_metrics_and_runner.py tests/test_saver/test_core_ssd.py`：
  `36 passed`；
- `python -m pytest tests/test_saver -q`：`87 passed`；
- module boundaries、repository hygiene、compileall及`git diff --check`全部通过。

该修复只隔离非性能路径，未改变`e1345eb`原生点使用的geometric性能路径；不以换窗口或
审计收尾为由重跑云端。下一步仅剩独立复审、提交和推送。

## 2026-07-27 有效上下文/arrival测量链本地候选

行动基线为`04a8ea43a447beb7091da81b25c2ec31e52e0158`，开始时
`gzy == origin/gzy`且工作树clean。用户按`docs/current-status.md` §1.6只解冻测量链修复
和极少量固定诊断；正式goodput、容量搜索、完整消融、最终矩阵、顺序平衡和多seed继续冻结。

本地候选完成：

1. exact trace replay schema升级为`saver.exact-trace-replay.v2`，保留总dispatch lag硬门禁，
   新增逐请求时钟链并复算deadline wakeup、client semaphore queue和semaphore→HTTP
   start三段分布及总lag；旧v1、缺失/NaN/负值、长度/时序冲突和汇总篡改fail-closed；
2. working-set workload使用真实tokenizer精确token ID，保证每个prefix严格等长，并在首个
   KV block内高熵去重；
3. `saver.capacity-boundary.v1`通过专用diagnostic connector绑定稳定request ID、run nonce、
   prefix/role、prompt token数和token SHA；manager记录scheduler GPU-local边界、prepare时
   冻结CPU/SSD key与绝对逻辑位置、complete时只接受完整KV group；
4. runner逐请求对账GPU+CPU/SSD逻辑位置完整覆盖；SSD来源逐key要求
   `ssd_load_complete ≤ 同request promotion_gpu_load_completed ≤ capacity complete`，
   并与aggregate token和completed request集合精确一致；
5. raw parse/foreign/失败或未知capacity事件、身份/位置/键冲突和聚合噪声一律fail-closed；
   全GPU零external是合法正例；
6. 固定diagnostic参数没有泄漏到冻结中的正式capacity命令，artifact明确
   `performance_claim_eligible=false`。

架构复核确认：现有scheduler/prepared/completed三事件只能证明完整覆盖，不能把短缺判为
`capacity_exhausted`。策略拒绝、资源回退、等待超时或未排空后台任务都可能产生相同形态；
部分external prefix命中后尾缺又可能有prepare/complete。当前任何短缺只判
`invalid_measurement`、`boundary_eligible_failure=false`。真正的容量边界还需逐请求最终
lookup终态、external token数、首个缺口、明确`all_tiers_source_absent`、reference完整物化
和恢复前静默期；若要声称物理容量因果，还需key级淘汰lineage。

只读吞吐审计提出MLT双重host copy，但主Agent复核既有性能点为MLT off，CPU→GPU实际走
vLLM native handler，不执行MLT `gather_cpu/host_pack`；该假设不能采信，也不恢复历史
No-Go的direct-primary路线。

当前已验证：

```text
python -m pytest -q \
  tests/test_saver/test_core_metrics_and_runner.py \
  tests/test_saver/test_core_manager_lifecycle.py
32 passed

python -m pytest -q tests/test_saver
98 passed

module boundaries: passed
repository hygiene: passed
compileall: passed
关键CLI help: passed
git diff --check: passed
独立审计: PASS / NO BLOCK
```

独立审计曾阻断正式working-set无nonce误入probe、arrival汇总不可复算及正式schema/threshold
污染，均已修复并补正反例。尚未上云，未运行capacity/search或新吞吐点。当前唯一任务是
提交推送，以新commit建立clean原生worktree，只运行一个固定
working-set diagnostic。该点任何身份、输出、资源、raw/aggregate或物理因果门禁失败立即
停止；通过后才考虑一个arrival-v2固定压力诊断。

### 原生fixed-fill8首次失败与ID envelope修复

本地候选提交并推送为`978c12472cbfcc5ecc07cf51d93eae2ef243f2e1`；云端从原脏工作树只
执行fetch，建立detached clean worktree`/root/proj21-capacity-978c124`。环境为RTX 4090
24 GiB、driver 595.58.03、12 CPU quota、vLLM 0.23.0、torch 2.11.0+cu130、
transformers 5.12.1、Qwen3-4B snapshot
`1cfa9a7208912126459214e8b04321603b3df60c`和`Qwen2Tokenizer`（151669）。原脏工作树
`/root/autodl-tmp/proj21`仍在`5a1727a`且未知修改未触碰。clean worktree原生32项聚焦、
module boundaries和repository hygiene通过。

只运行一个8×4096-token、MLT off、0.25 GiB CPU、4 GiB SSD固定诊断。16/16请求的client/
response ID、token/output、资源和commit/dirty通过，但逐请求capacity oracle失败：
16个scheduler事件全部foreign，逐请求scheduler_valid均为false，point严格落为
`invalid_measurement`。没有external hit、demote、promote或SSD→GPU完成；按停止条件未运行
其他fillers或吞吐点。

只读原始JSONL确认事件身份为
`cmpl-saver-capacity:{run_nonce}:pXXXXXX:{role}-0-{8hex}`，客户端稳定ID为内部子串
`saver-capacity:{run_nonce}:pXXXXXX:{role}`。根因是capacity oracle只做逐字相等，而已有
same-boundary路径用`_trace_request_match`唯一接受direct、`cmpl_exact`或上述有界
`cmpl_envelope`，不会做任意substring匹配。

当前局部候选复用同一解析器归一capacity事件、request-bound promotion事件及aggregate
completed request ID，保留manager原ID和resolution计数；unmatched/ambiguous继续作为
foreign fail-closed。独立复审进一步要求本run全部promotion也预解析：额外foreign、
ambiguous或`success != true`均阻断，SSD因果链只消费唯一归属到同一稳定request ID的
promotion。新增`cmpl_envelope`完整SSD因果正例及“合法promotion旁混入foreign事件”反例；
最终32项聚焦、相关22项、静态门禁通过，独立审计结论为`PASS / NO BLOCK`。原失败工件：

- `/root/autodl-tmp/proj21-capacity-fixed-978c124-f8/`
- `competition_metrics.json` SHA256
  `375a54976dc5321601ba242991e3d9cc529b373cbec6a6b09df34f467f6f3017`
- `capacity_point.json` SHA256
  `16adc8947a2bc84f4c363600ab5fb8e59993dca3356ad7913b62ba609c9bef6b`
- `single_result.json` SHA256
  `811760d330987596921fc8d08508fb564f67e3e17ddb610519da4eb75b12dc28`

当前唯一任务是提交推送，只用相同fixed-fill8配置复验一次；若仍有身份、raw/aggregate、
输出、资源或物理因果失败，立即停止。由于该配置首次没有外部恢复，即使复验通过也只构成
全GPU固定点事件资格，不是SSD因果、容量边界或context factor。

### 同配置复验与资格准入根因

ID修复提交并推送为`3c177b2b2a3831a19e16c9020f2b1bc31588dbbc`。云端从原脏工作树仅
fetch，建立detached clean worktree`/root/proj21-capacity-3c177b2`；原生32项聚焦、
module boundaries、repository hygiene和clean status通过。只复验相同8×4096、
MLT off、0.25 GiB CPU、4 GiB SSD点，没有改变fillers或启动其他实验。

请求身份缺口已经闭合：16个capacity事件均唯一解析为`cmpl_envelope`，foreign、parse、
unexpected、capacity/promotion failure均为0，aggregate对账通过。point仍按物理门禁落为
`invalid_measurement`：8个reference各有4080 GPU-local tokens，8个recovery的GPU-local、
CPU、SSD tokens均为0。worker有24次`gpu_to_cpu_complete`，但scheduler的24次
`backing_admission`全部为`accepted=false, reason=backing_cost_unavailable`；
40次`store_prefix_admission`的`requested_backing_blocks=0`，没有SSD store、publish、
load或promotion。

根因是capacity-boundary资格诊断沿用了`adaptive + deferred`性能默认；fresh run尚无
store/load/recompute成本样本，故数据只短暂进入CPU而没有建立SSD backing。这不是SSD容量
不足、load慢或事件漏记。按停止条件没有继续吞吐、更多fillers或搜索。复验工件：

- `/root/autodl-tmp/proj21-capacity-fixed-3c177b2-f8/`
- `competition_metrics.json` SHA256
  `695305270f7c83711da493e9f3b91fc90bd06dcb586581767dec8955e951d0eb`
- `capacity_point.json` SHA256
  `1e2000c9b05fda29205b392fb5b6fd97c3741a9f63d3748c43292d6c72f674d6`
- `single_result.json` SHA256
  `e5ca3f46cd970ef4064a80f0378b1100c26126513137f9d916509098f659b5d2`

当前唯一任务是只在capacity-boundary诊断内强制`all + eager`，同时把caller请求值和实际
生效值写入工件，并用正反例证明正式capacity/throughput仍保持`adaptive + deferred`。
生产admission、SSD、codec和promotion状态机不改；聚焦测试和独立审计闭合前不上云。

### 2026-07-27 暂停与未提交工作树

暂停时本地`gzy`、`origin/gzy`和HEAD均为
`3c177b2b2a3831a19e16c9020f2b1bc31588dbbc`，工作树保留六个明确修改文件：

- `experiments/run_competition_metrics.py`
- `src/runtime/saver_bench.py`
- `tests/test_saver/test_core_metrics_and_runner.py`
- 本handoff、`docs/current-status.md`和修复报告

第一阶段代码候选保存requested配置后强制capacity diagnostic effective
`eager + all + diagnostic`，把server contract写入single-result，并在point聚合时重新
fail-closed核验；正式capacity/throughput和restart自动eager语义保持不变。其局部验证为
`test_core_metrics_and_runner.py` 22 passed，module boundaries、repository hygiene、
compileall、两项CLI help和`git diff --check`通过，tester对这一合同层结论为`NO-BLOCK`。
这些修改尚未提交或推送。

架构/reader复核随后发现更深阻断，因此第一阶段候选不得单独提交或上云：

- Qwen3-4B 4096-token KV约0.5625 GiB，原0.25 GiB CPU primary无法容纳完整prefix；
  `all`模式不走geometric clamp，超限会被上游原子拒绝；
- `all`不等于强制SSD backing，`eager`也只控制提交时机；正常CPU decision仍可能被
  `should_persist`过滤；
- 当前raw oracle只证明`load→promotion→complete`，尚未要求同run成功store先于load。

下一步唯一实现边界已由architect确定：capacity诊断专属CPU geometry auto-bump并记录
requested/effective/minimum；仅在
`capacity-boundary-v1 + run + eager + all + diagnostic + SSD>0`组合启用
`diagnostic_force_ssd_backing`；对实际SSD恢复key要求
`ssd_store_complete < ssd_load_complete < 同request promotion ≤ capacity complete`。
不改变全局`all`、formal adaptive/deferred、restart、same-boundary或底层有界队列。
完整reference store manifest尚未实现，因此即使最小链通过也不能声称完整工作集全部
backed。暂停后未继续测试、提交、推送或云端运行。

### 2026-07-27 继续工作：本地资格合同闭合

HEAD与`origin/gzy`仍为`3c177b2b2a3831a19e16c9020f2b1bc31588dbbc`；本轮在原六个明确
修改文件上增加`spec.py`、`policy.py`及两项核心测试文件，未覆盖未知修改。已完成：

- capacity诊断专属CPU geometry auto-bump：只信任本地HuggingFace config，最低容量覆盖
  完整reference prefix加`max(8 blocks, 10%)`，requested/effective/minimum和geometry同时
  写入server contract、single-result并由point consumer复算；
- `diagnostic_force_ssd_backing`仅在
  `capacity-boundary-v1 + run + eager + all + diagnostic + SSD>0`有效；普通`all`、
  formal、restart和same-boundary保持不变，原decision写入审计metadata；
- 异步SSD store/load继续不带request ID。oracle从当前run原始事件读取物理key，再用认证
  capacity completion建立唯一恢复request归属；每key要求唯一严格
  `store < load < 同request promotion ≤ capacity complete`。缺失、迟到、重复、失败、
  load rejected、foreign promotion和跨请求key全部fail-closed。

验证证据：

- coder：三个受影响测试文件`46 passed`，module boundaries、repository hygiene、
  compileall及`git diff --check`通过；
- tester独立复跑同三个文件：`46 passed in 9.66s`，并复核compileall与diff检查；
- auditor最终独立只读审计：`NO-BLOCK`。

本候选尚未进行原生vLLM/GPU复验，完整reference backing manifest仍未实现，所以不能声称
完整工作集均已backed、容量边界、有效上下文倍数或性能收益。当前唯一任务是形成提交/推送
检查点；之后若继续，只复验一次相同fixed-fill8 clean原生点，任一身份、输出、资源、
server contract或逐key物理因果失败立即停止。正式goodput、容量搜索、8192、完整消融和
最终矩阵继续冻结。

本地代码与证据检查点已提交为`61d79c4`（
`fix(experiments): 闭合容量诊断物理资格合同`）。提交前后的工作树只包含上述预期文件，
没有混入未知修改；提交后的纯文档closeout只记录该检查点和推送状态。下一步先推送
`gzy`，再按同一停止条件决定是否执行一次fixed-fill8原生资格复验。

`61d79c4`及文档closeout `2c8b697`已经推送，`gzy`与`origin/gzy`对齐。当前唯一任务收敛为
在新的detached clean原生worktree只复验一次相同fixed-fill8；不得增加fillers、probe、
seed或转入吞吐/容量搜索。原生run开始前仍须记录commit/dirty、GPU、CPU/cgroup、RAM、
SSD、依赖与模型/tokenizer身份；任一server contract、逐key
`store < load < promotion ≤ complete`、身份、输出或资源门禁失败立即停止。

### `5f4e1bf`原生fixed-fill8失败关闭

远端从GitLab fetch后建立新的detached clean worktree
`/root/proj21-capacity-5f4e1bf`，没有触碰仍在`5a1727a`且有未知修改的原工作树。环境为
RTX 4090 24 GiB、driver 595.58.03、12 CPU quota、90 GiB memory cgroup、vLLM 0.23.0、
torch 2.11.0+cu130和既有Qwen3-4B snapshot。三个受影响测试文件原生`46 passed`，
module boundaries、repository hygiene及clean status通过。

只运行一次同8×4096、CPU requested 0.25 GiB、SSD 4 GiB、MLT off、seed 42 fixed点。
server contract全部通过：CPU effective/minimum 0.61962890625 GiB，local HF bfloat16
geometry 147456 B/token，256 reference/282 reserved blocks，effective
eager/all/diagnostic/force-SSD。请求/响应身份、prompt/output SHA、资源和commit/dirty通过。

point仍正确为`invalid_measurement`并立即停止：

- recovery 0/1 external为0；recovery 2–7各4096 SSD tokens并通过唯一严格逐key
  `store < load < 同request promotion ≤ capacity complete`；
- reference 0另有CPU 16 tokens，故aggregate external
  `24592 = 16 + 6×4096`，没有被误当8/8覆盖；
- raw账本为18个成功store terminal、2276 completed blocks、5,369,757,696 B；6个成功
  load、1536 blocks、3,623,878,656 B；456个成功eviction、1,075,866,336 B。
  SSD读写指标分别与store/load completed payload和一致；按key事件重放终态为1820
  records，即4,294,027,920 B，低于4 GiB 939,376 B；
- recovery 0 boundary早于最后三个store terminal，recovery 1 boundary仍早于最后两个；
  workload只有固定0.5秒等待，没有expected-key store quiescence。该事实只证明恢复与
  全局后台发布重叠；晚事件可能包含miss后的重新store，缺少逐key归属时不能把前两个miss
  确定归因于发布竞态或容量；
- 8个4096-token Qwen3-4B prefix payload约4.5 GiB，4 GiB不能同时完整resident；
- vLLM正常把4096 prompt的APC上限按`num_tokens-1`及16-token block对齐为4080。
  reference 0尾部CPU 16触发现有`external_load_on_reference`；后续必须先明确reference
  cacheable边界/隔离语义，不能直接删门禁。

runner按`retain=false`删除run-mode SSD payload，导致manifest中的5个SQLite/namespace/
run-slab条目事后不可读取；文件账本为`N/A`，不得声称完整reconciliation。owned shared
mmap记录删除成功，远端无活动vLLM/SAVER进程；server log的vLLM内部force-kill和一个
semaphore `resource_tracker`警告单列为cleanup caveat。SSH已关闭。

工件与SHA：

- `/root/autodl-tmp/proj21-capacity-fixed-5f4e1bf-f8/`
- `competition_metrics.json`
  `56e8cf85f3229f90b7e6946822c55d763c42f8d0605e7efc9b6a6972223054c1`
- `capacity_point.json`
  `97bf5e456641e0ad6882da3d095578fa374ef78b1957fc709e5d4896d5b59ba0`
- `single_result.json`
  `ca6d85f61969dd9e376304cae02677965938d3cf4623b77187d3f8c46a2e6e71`
- scheduler raw JSONL
  `2aa456fc03436865ef76c61fec0633d16345dcfe1af182ddf5563032806e06b0`
- request samples
  `585fb239166871c70439dad9a8aa3e55d1713eda5e394a80740c2b909869fc3c`

当前唯一任务是冻结该失败证据并等待新的明确设计/实现指令。若继续，先本地闭合完整
expected-key store barrier、与vLLM 4080正常APC边界一致的reference合同，以及SSD可容纳的
资格几何；三者未闭合前不得再次上云。正式goodput、容量搜索、8192、完整消融和最终矩阵
继续冻结。

### 2026-07-27 benchmark-first实施检查点

用户已明确要求实施经赛题、源码和前沿工程审计后的benchmark-first计划。开始时
`gzy`、`origin/gzy`与HEAD均为
`82b132c2136d5dfd7c1d7c58f4b7b698a98b21fd`，工作树干净。已完成且不重做的事实仍是：
`e1345eb`只证明命中供给增加，没有证明吞吐或有效上下文；旧4 RPS点因client dispatch
lag永久作废；fixed-fill8因4080 reference语义、缺expected-key quiescence和4 GiB不足以
容纳8×4096而是`invalid_measurement`。

本轮唯一任务先收敛测量真实性和科学工作负载：

- exact replay必须以完整SSE结束、合法finish reason、权威usage和完整输出为成功条件；
- 吞吐分别报告完成req/s、input/output/total token/s及right-censored，计时窗口不得混入
  首arrival等待或把尾部未完成请求丢弃；
- client semaphore queue p95/p99、deadline wakeup及总dispatch p99使用1/5/5 ms硬门禁；
- 2048/4096/8192工作集由真实tokenizer和AttentionSpec KV bytes生成，分别绑定
  2032/4080/8176正常可缓存边界；
- 详细output oracle和物理账本移到计时外，性能热路径只保留真实性与资源有界内核。

聚焦实现和独立复核闭合前不上云。之后也只允许一次校准和预先锁定的少量固定点；正式
goodput/容量搜索、完整矩阵、多seed、顺序平衡和完整消融继续冻结。结构优化的进入门槛为：
两个相邻合法压力点raw request或total token吞吐均至少提升10%，或有效上下文至少提升一个
几何档且不低于APC 1.25倍，同时SLO-goodput不得低于基线95%。内部I/O指标改善但端到端
吞吐不足5%立即停止对应路线。

### 2026-07-27 benchmark-first本地实现收口

当前工作树在`82b132c`之上保留未提交实现，尚未推送、未上云。已完成：

- exact replay v3的完整SSE/usage/正文SHA/right-censor和实际dispatch吞吐窗口；
- 固定RPS诊断（无搜索、首失败停止）及严格arrival分位门禁；
- 2032/4080/8176 cacheable geometry、KV byte/SSD preflight和fail-closed working-set汇总；
- capacity materialize认证、requested/primary-selected分账manifest、store-first barrier，
  以及reference只使用正常GPU APC边界。

最终核心集合为`120 passed`；module boundaries、repository hygiene、compileall、两个关键
CLI help和`git diff --check`通过。tester推动修复4096/4080 off-by-one、有效上下文误用完整
prompt、timeout误计failed和正文工件缺失。auditor又定位两个直接回归缺口：APC/LMCache不应
继承SAVER SSD fit preflight，固定RPS不得配合`phase=all`越级进入容量搜索；实现和真实
`lmcache-cpu`/非法CLI组合回归补齐后最终总评`PASS`。

下一步更新commit/dirty后提交推送；随后clean原生环境先跑一个SSD可容纳的固定working-set
资格。失败立即停止，成功才进入预锁定的少量固定RPS点。正式goodput/容量搜索、完整矩阵、
顺序平衡、多seed和完整消融继续冻结。当前没有新的原生吞吐提升或有效上下文倍数结论。

### `d32dd7d` fixed-fill6原生失败与局部修复

本地检查点已提交推送为`d32dd7da623b9082781a2d06fb1e045f76a3779a`；HEAD、`gzy`和
`origin/gzy`当时对齐且工作树干净。云端从origin fetch后建立detached clean worktree
`/root/proj21-bench-d32dd7d`，没有触碰`5a1727a`脏原树。环境仍为RTX 4090 24 GiB、
driver 595.58.03、12 CPU quota、90 GiB memory cgroup、vLLM 0.23.0、torch
2.11.0+cu130及既有Qwen3-4B snapshot；同commit 120项核心测试和静态门禁通过。

只运行一个6×4096、SSD 4 GiB固定capacity-boundary资格，没有搜索。它在recovery前因
`incomplete_store_manifest`失败并停止：materialize store完整边界是256 blocks，旧代码却
误用APC/recovery的255 blocks；prefix 1–5第二批primary `None`又被过早视为conflict。
raw账本已有11×128成功SSD store，完整requested目标为6×256，停止时恰缺最后128-key异步
terminal；没有任何recovery或吞吐点。

当前未提交局部修复分别累计scheduler requested与primary-selected，final按
`prompt_tokens//block×KV groups`验完整requested，barrier只用当前run SSD
`completed_key_ids`覆盖requested全集后放行。primary `None`不会假阳性：未被后续成功store
覆盖的key仍等待至超时失败。APC/recovery继续使用4080，SSD/codec/promotion状态机未改。
两份受影响测试53项、完整核心集合122项及全部静态门禁通过，独立auditor最终`PASS`。下一步
只提交推送后复验一次相同6×4096固定资格；若仍失败立即停止，不运行吞吐。正式goodput/
容量搜索、完整矩阵、多seed和完整消融继续冻结。

失败工件与SHA见
[`2026-07-27-structural-data-path-fix-report.md`](../../docs/analysis/2026-07-27-structural-data-path-fix-report.md#11-d32dd7d原生fixed-fill6失败与物化分账修复)。

### `be43a51` fixed-fill6复验停止点

三层物化分账修复已提交推送为`be43a51aab540f23be3541f55fbfd506b944daa1`；该代码检查点
本地HEAD、`gzy`和`origin/gzy`曾核对一致且干净。云端新建
`/root/proj21-bench-be43a51`，53项受影响测试和静态门禁通过。相同6×4096资格只复验一次，
未运行搜索或吞吐。

旧oracle问题已闭合：6个prefix均final requested=256；prefix 0 primary-selected=256，
prefix 1–5各128。新barrier等待到deadline仍正确拒绝：总requested 1536，当前run成功SSD
completion 1408；prefix 0–4各256/256，prefix 5仅128/256，缺失后半128从未提交成功store。
没有recovery或external hit，point为`invalid_measurement`。run-mode SSD payload已清理，
无活动vLLM/SAVER进程；一个semaphore `resource_tracker`警告单列，SSH已关闭。

当前物理短板是capacity诊断CPU staging：auto-bump只有281 blocks，而完整materialize是256
store blocks；前一128-block cascade仍持有引用时，下一完整prefix需要至少384 blocks。
下一步只能先本地设计“完整store prefix + 最大在途store批次”的诊断专属几何，或隔离
materialize/reference的CPU驻留，不得降低1536-key覆盖门禁。相同物理失败已连续两次，当前
唯一任务是冻结工件并等待明确指令；不再复验、不运行吞吐，正式goodput/容量搜索/矩阵继续
冻结。完整SHA见同一analysis报告。

### 2026-07-27 capacity staging本地候选

用户书面Go已记录在`docs/current-status.md` §1.8。reader/architect复核否定了把本次
128-block观测硬编码为in-flight上界：当前vLLM运行参数没有给出可审计最大store批次。
候选采用逐prefix SSD drain，每个`capacity_warmup_i`之后等待累计到`i+1`个final requested
manifest全部由当前run成功`ssd_store_complete`覆盖，再进入`reference_i`和下一prefix；
recovery前全工作集barrier保留。任一请求失败、raw/foreign/conflict/rejected/store失败或
timeout都会阻止后续请求。

诊断专属CPU pool改为一个完整materialization prefix：
`ceil(context_len / block_tokens)`；4096/16为256 blocks。旧255-block APC reference边界
不再用于store geometry，也不再添加未绑定的10%/128-block经验余量。server contract与
consumer同步记录`materialization_blocks`、`pool_blocks`和
`per-prefix-ssd-store-manifest-v1`。正式性能CPU预算以及SSD/codec/promotion/vLLM均未改。

本地验证：

- coder：8项聚焦和受影响文件`41 passed`；
- tester：`41 + 14 + 9`项独立相关回归，module boundaries、repository hygiene、
  compileall和diff检查通过；
- 完整核心：`124 passed in 6.82s`；
- auditor：额外5项聚焦负例通过，总评`PASS`。两项低风险建议仅增强人工篡改工件防护，
  当前真实producer和独立物理门禁无假接受路径，本轮不增加防御代码。

当前工作树包含该未提交代码、测试和文档候选；尚未推送、未原生验证、没有性能结论。
下一步提交推送，并在新detached clean worktree只运行一个相同6×4096资格。1536 requested
store或任一recovery物理因果、身份、输出、资源门禁失败立即停止；成功才允许预锁定的
极少量固定RPS诊断。正式goodput、容量搜索、完整消融和最终矩阵仍冻结。

### `eced25b`原生逐prefix barrier失败

capacity staging候选已提交推送为`eced25b9913b510cfbcada8c358c3e8982b06150`。云端新建
`/root/proj21-capacity-eced25b` detached clean worktree，原`5a1727a`脏树及未知修改保持
原样。原生8项故障聚焦和静态门禁通过，环境/模型/tokenizer身份记录在独立preflight工件。

只运行一次相同6×4096 fixed资格。第一prefix完整得到256 requested/selected manifest，
两次128-block GPU→CPU均成功；但runner在materialize后、reference前立即等待逐prefix
barrier时，30秒内SSD completion保持0/256并TimeoutError。没有reference、recovery、
external hit或吞吐。该证据否定SSD cascade可在客户端完全静默时独立推进的假设；需要追踪
后续scheduler/connector进展点，不能延长timeout或继续加CPU。

工件和SHA见analysis报告§13。run-mode payload已清理，远端无活动vLLM/SAVER进程；
force-kill与semaphore warning单列cleanup caveat，SSH已关闭。当前只允许只读调用链追踪和
下一设计评审；新的书面Go前不实现第二候选、不重跑、不进入固定RPS。正式goodput、容量
搜索、完整消融和最终矩阵继续冻结。

### 2026-07-27 scheduler progress本地候选

用户已在`docs/current-status.md` §1.11书面解冻一个scheduler progress候选和一次原失败
复验。reader确认旧runner在materialize结束后只读JSONL/sleep，不能触发vLLM后续
scheduler step，因此GPU→CPU完成后的SSD submit/terminal poll被客户端静默barrier自锁；
architect否决延长timeout、继续加CPU、裸health请求和私调manager，定案为总长度不足一个
KV block的诊断专属progress角色。

当前未提交候选只改capacity connector、tiering manager、runner和两份核心测试：

- progress为1-token prompt、14-token output、`ignore_eos=true`，总长度15小于block 16；
- connector完成run/prefix/token SHA绑定后直接`(0, False)`，自身不进入external lookup；
- manager的scheduler end仍推进已有finished jobs/SSD工作，每个progress只记录一次tick和
  一次complete；空集合回调无副作用，任何真实lookup/store/load均记录失败并拒绝；
- runner在同一30秒immutable deadline内最多串行64次，稳定ID为
  `saver-capacity:{nonce}:p{index:06d}:progress-a{attempt:03d}`，逐次核验HTTP 200、
  request/response ID、权威1/14 usage、cached=0及唯一boundary/tick/complete身份；
- progress只进入单列诊断证据，不进入`all_results`、请求数、TTFT/E2E或吞吐统计；原完整
  requested SSD barrier及`store < load < same-request promotion ≤ GPU complete`门禁未改。

本地最终证据：58项聚焦与127项完整核心通过；module boundaries、repository hygiene、
compileall和`git diff --check`通过；tester与auditor均为`NO-BLOCK`。auditor指出64次耗尽、
完整deadline耗尽及混合SSD因果链没有额外专门单测，判断为非阻断；本轮遵循性能优先，不再
扩展防御测试。当前没有新原生或性能结论。下一步提交推送后只在新detached clean worktree
运行一次相同6×4096资格；失败立即停止，成功才进入预锁定的极少量固定RPS诊断。

### `9602b30` fixed-fill6资格通过

本地候选已提交并推送为`9602b3083526607ab314f43b20ed610f24c17f19`；云端从origin
fetch后建立`/root/proj21-capacity-9602b30` detached clean worktree，原`5a1727a`脏树
未触碰。云端58项聚焦、module boundaries、repository hygiene、compileall和clean检查
通过。只运行一次相同6×4096资格，point为`pass`：

- 每个prefix只需一次1+14-token progress；6个progress身份、权威usage、cached=0及唯一
  boundary/tick/complete全部通过；
- 逐prefix累计requested/completed SSD key均相等：
  `256/512/768/1024/1280/1536`；
- 6个reference各为4080 GPU-local tokens；6个recovery各为0 GPU-local、4096 SSD→GPU
  complete tokens，aggregate 24576 tokens与1536个demote/promote key精确对账；
- 逐key唯一`store < load < same-request promotion ≤ capacity complete`、输出、资源、
  request envelope及commit/dirty全部通过；无parse/foreign/rejected/failure事件。

工件root为`/root/autodl-tmp/proj21-capacity-fixed-9602b30-f6/`；
`competition_metrics.json` SHA为
`a453907151311330a3bf3c76fff2c83f4bcbe57bb88981d4e8538ddf289910c3`，
`capacity_point.json` SHA为
`90b92b80a8d3ae39b0294677b11f8f01c2a60efa5c1330f0b2240be1d94260f3`，
`single_result.json` SHA为
`ab43349896185ab87a3d2b417a5fafed58ad234b7dbf14de53a3d9eaccda6c89`。
server shutdown仍有vLLM内部force-kill和一个semaphore warning，单列cleanup caveat；
无活动runner，run-mode payload已清理。该点只证明资格，不是容量边界或性能claim。

下一步已在实验前锁定为4096-token、80请求、相同seed/资源、`native,saver-offload`、
`2.0,3.0 RPS`、每点一次的fixed throughput diagnostic；2 RPS连接历史，3 RPS取得更高压力
画像。任一点失败立即停止；不运行4 RPS、8192、搜索、额外确认、容量或矩阵。

fixed diagnostic首先完成`native@2 RPS`：80/80、raw 1.9794 RPS、steady 2.0357 RPS、
SLO fraction 1.0、TTFT p50/p95 326.3/774.6 ms，arrival v3全部通过。随后
`native@3 RPS`仍80/80且arrival/输出/资源通过，raw 2.9317 RPS、steady 3.0135 RPS，
但TTFT p50/p95为595.9/1331.0 ms，SLO fraction 0.775、goodput 2.2721 RPS，因此旧
“首个point passed=false即停”语义在写出point后终止，没有运行SAVER。GPU利用率均值从
44.9%升至66.0%、p95从91%到100%，CPU normalized仅4.65%到6.99%，说明这是有效的GPU/SLO
压力观测，不是client arrival失真。

当前书面边界只允许用同一已物化trace、同一2/3 RPS和已通过的
`302689.10340964794 us / 4096 tokens` recompute profile补齐`saver-offload`配对；native
不重跑。candidate SLO失败也可作为合法对比结果，arrival、身份、输出、资源、commit/dirty
或物理复用失败仍立即停止。不新增rate、seed、8192、搜索、容量或矩阵。

### `9602b30` fixed-throughput配对结果与下一瓶颈

SAVER-only配对按同一已物化trace和recompute profile补齐：

- 2 RPS为80/80、raw/steady 1.9823/2.0387 RPS、SLO fraction 1.0；
  相对native raw/steady仅提高0.15%左右，TTFT p50回退0.64%，p95/p99改善
  30.05%/15.56%，属于arrival-limited点；
- 3 RPS为80/80、raw/steady 2.9736/3.0584 RPS、SLO fraction 1.0；
  相对native raw/steady吞吐提高1.43%/1.49%，raw/steady SLO-goodput提高
  30.88%/31.44%，TTFT p50/p95/p99改善42.93%/49.23%/46.80%；
- 两点arrival、身份、输出、资源和真实SSD物理复用全部通过。2/3 RPS分别记录
  4880/3104 external-hit tokens、241/129 SSD→GPU complete keys。

native工件root为
`/root/autodl-tmp/proj21-throughput-fixed-9602b30-r2-r3/`，trace SHA为
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`；
native 2/3 RPS point SHA分别为
`cae85adff659e2336a4ce127051cd31f497860c14d4564a1b10768e2c54c2e9b`和
`def36fff8965571635f062f2b112a88c574262832ddcf36ba65ff6bc5505db09`。
SAVER工件root为
`/root/autodl-tmp/proj21-throughput-fixed-9602b30-saver-r2-r3/`；
SAVER 2/3 RPS point SHA分别为
`f4e8bb5dd864c2edd1ece64105dff1c0f8a47a14a99fcd8a7a7d2a5af582bd2f`和
`382f4cf51edf5766752c5c6d310a9929309ef154f80db25e5a6534ac9ca3c195`，
competition artifact SHA为
`ba16dbb396597a01090fb0ac359c93a2e50d9bf345beaac4448917f6365ae95b`。

这是第一次在开发期固定压力点得到明显SLO-goodput正收益，但不是正式边界：只有一次、
顺序未平衡，且native与SAVER因旧runner停止语义分属两个artifact；SAVER同时启用GPU APC，
不能把全部差异单独归因于SSD层。

物理画像同时暴露结构性低效。2 RPS写/读约1.253/0.720 GB、movement amplification
11.23×；3 RPS写/读约0.722/0.458 GB、amplification 16.26×。store policy又有大量
`first_request_probation_limit`拒绝。`external_ready_tokens`是CPU primary lookup正
命中，不是SSD-ready，不能与external hit直接相减作为SSD损失。当前先
修复fixed diagnostic的“测量有效性与SLO可持续性混淆”，使合法饱和baseline不再阻断后续
候选；正式search逻辑保持不变。随后只读追踪GPU→CPU、SSD admission、ready lookup与实际
promotion损失链，形成一个明确结构候选后才做最小性能验证。正式goodput/容量搜索、8192、
完整消融和最终矩阵仍冻结。

### fixed 3 RPS cohort复核与默认数据面No-Go

直接复核既有3 RPS原始scheduler/worker JSONL，不新增run。2461个GPU→CPU blocks最终有
194个真实CPU→GPU complete，其中129个有SSD promotion归属、65个来自CPU primary；
648个`external_ready` blocks只是CPU lookup正命中，不能算真实恢复。

压力≥0.8时，当前64-block首轮frontier中第16块之后共有1151个唯一接纳块；这些块后续
240个access、131个reuse、144个backing，并贡献48/129=37.2%的实际SSD load。候选把首owner
base缩到16后，第二owner会按factor 4重扩到64；现有aggregate没有owner时序，不能判断这48个
load会丢失、延迟或被重新接纳。因此当前只能判定风险未排除、不能进入实现，不能把关联写成
已证明的命中损失。306个backing块中29个在观测窗内只有
access、没有reuse且0个后续load；即使全部可删，SSD写上界只降9.5%，同时受run结束右删失
影响，不足以证明可带来5%端到端收益。architect据此对立即修改默认热数据面给出No-Go。

另发现并修正文档漂移：真实性能默认是`run + adaptive + deferred`首轮64 logical blocks、
factor 4几何frontier；16-block、factor 1线性是restart/eager及其他非性能旧默认。当前仅
完成fixed-throughput measurement分类修复、合同文档同步和证据冻结；不新增rate或实验。

### fixed-throughput measurement最终闭合

runner现分别记录`measurement_valid`和`slo_sustainable`。合法SLO饱和点继续固定
attempt/rate/mode；arrival、身份/输出、资源、clean commit、物理复用或raw吞吐字段失败
立即停止。full raw的五个throughput/goodput字段必须完整、有限、非负；声明steady-state
后同样检查。非法raw同时阻断正式`passed`和`performance_claim_eligible`，fixed median
另有独立防线。

最终验证为相关文件49 passed、当前`tests/test_saver`全量134 passed、module boundaries、
repository hygiene、compileall和diff-check通过；tester与auditor最终均`NO-BLOCK`。没有
重跑云端点；runner分类修复不改变已经绑定`9602b30`的SAVER数据面或原始性能数值。

### frontier 3.5 RPS固定A/B预锁定

继续阶段的只读审计确认，现有事件无法精确重放base64→16后的动态CPU residency、重算、
第二owner再接纳及后续SSD时序；不实现一个只能输出静态猜测的复杂counterfactual runner。
改用现有CLI在同一clean`0e25171`直接运行真实A/B：

- current：默认1024 tokens/64 blocks；
- candidate：显式`--saver-store-probation-tokens 256`，factor 4不变；
- 两点均为同一Qwen3-4B、4096-token/80-request trace、SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、固定
  3.5 RPS、同资源、同arrival/SLO和`302689.10340964794 us / 4096 tokens`标尺；
- current先行且必须measurement-valid，才允许candidate；每点一次、分离工件。

candidate命中或SSD→GPU tokens低于current即No-Go；命中不降时还须raw/steady吞吐至少
提高5%或SLO-goodput实质改善，并同步降低D2H/SSD写或movement amplification，才进入热路径
实现。禁止新增rate、重跑2/3 RPS、native、搜索、8192、容量、seed、矩阵或消融。

### frontier 3.5 RPS固定A/B结果

两点已各运行一次，均绑定detached clean`0e25171`、同一Qwen3-4B snapshot、trace SHA
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、
`302689.10340964794 us / 4096 tokens`标尺和相同资源/arrival/SLO。除output root、port及
candidate显式probation=256外，配置逐字段一致。两点均80/80、0失败、0右删失，
measurement/SLO/arrival/identity/output/resource/物理门禁通过。
两点80项输出SHA完全一致且20组数值路径配对无差异；same-boundary在该diagnostic中
`required=false/available=false`，所以本点不新增payload边界正确性claim。

current→candidate的核心结果：

- raw/steady throughput与goodput：
  `3.461077→3.458252`（-0.0816%）/
  `3.559156→3.556519` RPS（-0.0741%），SLO fraction均为1.0；
- TTFT mean/p95/p99：
  `360.843/624.823/747.812→349.935/595.521/678.268 ms`
  （-3.02%/-4.69%/-9.30%）；
- external-hit及SSD→GPU complete tokens：
  `1040→1296`（+24.62%）；
- save bytes `6,339,428,352→5,131,468,800`（-19.05%），SSD write
  `568,590,336→530,841,600`（-6.64%），总物理移动
  `7,365,722,112→6,044,516,352`（-17.94%），movement amplification
  `48.0308×→31.6296×`（-34.15%）。

成功completion blocks为65/81，而时间链去重后的different completed keys为64/48；
前者是完成次数，后者是不同物理key集合，同一热key可重复恢复，口径不同，不是账本失败。
candidate虽改善真实恢复、尾延迟和移动效率，但没有吞吐或SLO-goodput实质提升，严格按
预锁定条件判定全压力256-token默认值修改`No-Go`，不进入代码实现或追加实验。

current point/competition SHA256：
`4d2cb9ec4e12c93bd45c1f9a47839909256bda67caba97f5c46b31e7ddb80296`/
`09ad96f43d533e344b185fb973f4155cd1ebda84aef956487ab5cfd9d4706cac`；
candidate：
`0eb7bb9a1b9c4808d9b9c7807acd9b883d5b1ccfddad664e999094c180536bb5`/
`92b295409487cd5efc421e04736cb3eb351e135168d91f49ed3ccd1fafef782d`。
结束后clean worktree仍干净且无活动vLLM/SAVER进程；未知修改的云端原工作树未触碰。
当前唯一任务恢复为冻结该No-Go证据并等待下一条结构候选的书面Go；正式搜索与矩阵继续冻结。

### 压力条件化审计与8 RPS单点Go

`develop`已fast-forward并推送到`dd09edc`，随后切回`gzy`；当时
`gzy/origin-gzy/develop/origin-develop`四引用一致。只读审计发现，CPU 0.25 GiB下
`cpu_pressure>=0.8`不是服务负载信号：既有2/3 RPS scheduler原始事件的store callback分别
117/120和124/127处于高压，只有开头三次为`0、0.566、0.566`。简单条件化实际上只是保护
首次warm填充，此后约97.5%仍使用256；暂不增加request/content锁存热路径。

用户明确要求继续，只解冻一个8.0 RPS固定A/B。8 RPS由3.5 RPS current GPU SM 40.09%
外推到约90%预锁定。新clean commit上保持同一Qwen3-4B、80-request trace SHA
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、资源、arrival、
SLO和重算标尺：先跑默认1024 current一次；只有measurement、arrival、身份/输出、资源及
物理门禁通过，且该点具有饱和信息，才跑显式256 candidate一次。

不得换rate或重跑。candidate必须命中不降、movement至少下降10%，且raw/steady吞吐或
SLO-goodput至少提高5%；否则整条frontier缩窄吞吐路线No-Go。正式goodput搜索、容量、
8192、seed、顺序平衡、消融和最终矩阵继续冻结。

### 8 RPS固定A/B结果

新detached clean worktree`/root/proj21-frontier8-9b1b9bd`的13项最小preflight、module
boundaries和hygiene通过。current/candidate在同一clean`9b1b9bd`各运行一次；配置只差
output root、port和显式probation=256。两点均80/80、measurement/arrival/identity/output/
resource/真实CPU→GPU物理复用门禁有效，GPU SM均值79.91%/80.68%，确实进入压力区。

current→candidate：

- raw/steady throughput`7.462074→7.359432`（-1.38%）/
  `7.656067→7.546469 RPS`（-1.43%）；
- raw/steady SLO-goodput`4.570520→3.955695`（-13.45%）/
  `4.651787→4.012047 RPS`（-13.75%），SLO fraction`61.25%→53.75%`；
- TTFT mean/p95/p99分别恶化10.47%/17.40%/9.93%；
- external-hit tokens`128→528`，SSD→GPU complete`0→16`；
- D2H save下降16.57%，总movement下降12.36%，amplification下降78.75%，但SSD write
  增加25%；
- SSD backing written/later-loaded keys由`128/27`变为`160/16`，utility
  `21.09%→10%`；shift/adapt平均TTFT分别恶化21.16%/14.84%。

current的128 external tokens对应1个真实CPU→GPU完成事件和8个load blocks，但来源为
`cpu_or_ssd_unattributed`，不能归因SSD；candidate只有16 tokens具备明确SSD→GPU完成，
其余512 tokens来源不可细分。SSD promotion在GPU恢复前多数因
`resource_wait_cost_unavailable`回退，不是catalog伪命中。状态切换后的可复用覆盖变窄、
SSD写效用下降及重算/等待只属于与现象一致的解释；utility在工作负载结束时右删失，且没有
逐请求/逐phase物理来源或重算归因，不能写成已测机制。按预锁定门槛，frontier缩窄路线
严格`No-Go`：默认1024保持，不实现占用条件化，不追加rate/seed/阈值。

current point/competition SHA256：
`47d6a816e90810eaff92722e09d70478d56dabe3d4618ba58909a3a8eff8a2f2`/
`de730af05c247d29e4ef03f04642e0c63fedb4ea68a4a9d2e2f7aeba8359d686`；
candidate：
`d6ec8c2e8cd786475cf31f6c702488df5e01efb923fcd1f4df52e690a42a883b`/
`89c0ea816d38244bdd54e95235fd2edfa271366874863fdb98f010e1cff68504`。
结束后clean worktree无修改且无活动vLLM/SAVER进程；云端原脏工作树未触碰。

### 2026-07-28 在线策略执行数据面shadow检查点

- 起点：`gzy/origin-gzy=9578f41`，工作树在写入本检查点前干净；`develop`仍为
  `dd09edc`，本轮未请求合并。
- 已完成且不重做：在线学习策略、既有promotion/shared-flight、8 RPS frontier No-Go、
  same-boundary与persistence原生资格。
- 当前唯一任务：只增加无行为变化的`promotion_execution_funnel.v1`，取得一次8 RPS
  shadow，判断shared join、late bind、producer supersession或completion queue是否存在
  至少5%的steady端点上界。
- 策略边界：FTRL/Ghost及`PolicySignals -> SAVERDecision`保持唯一决策者；本轮不实现
  admission、eviction、load或prefetch规则，也不修改frontier。
- 下一步：局部实现漏斗及聚焦正反例，由tester复核、auditor只读审计；通过后提交推送，
  在新detached clean worktree只运行一次同trace 8 RPS shadow。
- 停止条件：身份/arrival/输出/资源/逐key因果或引用收敛失败；aggregate hit被误作SSD
  命中；四条保守上界全部低于5%。触发后直接No-Go，不实现候选、不追加rate/seed/阈值。
- 正式goodput、容量搜索、8192、完整消融、顺序平衡、多seed和最终矩阵继续冻结。

本地实现检查点：

- 已增加diagnostic-only逐request/key physical funnel；正式summary热路径不采集新增阶段
  时钟、poll统计、source map或producer扫描。
- independent tester最终复核manager 22、SSD 17、metrics/runner 53，共92项通过；
  module boundaries、repository hygiene、compileall和diff check通过。
- auditor在中途阻断并促成修复：伪consumer/坏key归属、shared把SSD时间误算收益、late
  混入非CPU阻塞、poll混入锁等待/terminal工作、submit时钟倒置、停服失败仍清SSD、全run
  分子对steady分母、未锁权威trace SHA、producer按producer而非consumer归属。
- 最新consumer按steady request IDs过滤；producer的多个beneficiary只决定是否纳入，物理
  interval仍只union一次；completion使用自身`init -> shutdown`观测分母。
- 权威trace SHA固定为
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`。
- 尚未提交、推送或上云；尚无性能提升结论。下一步仅在最终auditor复审通过后提交推送并跑
  唯一一次8 RPS shadow。
- 最终独立auditor复审无阻断：允许提交推送与单次locked shadow；仍不构成性能claim。

### 2026-07-28 8 RPS promotion shadow fail-closed暂停点

- funnel实现、92项聚焦回归、静态门禁和最终独立审计已提交推送：
  `gzy/origin-gzy=96e392822dba93737b613e9e391dd5998d6f828e`；`develop`仍为
  `dd09edc65b96f32c912a24ce4ecd0a157541c84e`，本轮未请求合并。
- 云端新建detached clean worktree`/root/proj21-shadow-96e3928`；未知修改的
  `/root/autodl-tmp/proj21`保持原样。模型为既有Qwen3-4B snapshot，trace SHA为
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`。
- 唯一一次80-request/4096-token/8 RPS diagnostic完成80/80、0失败；commit/dirty、
  request/response ID、exact arrival、输出完整性和资源门禁通过。真实逐key因果链为
  2 flights→2 SSD validation→2 CPU commit→1 GPU prepare/complete，覆盖56 keys/896
  tokens；aggregate external hit没有进入该口径。
- 门禁失败原因为`ssd_completion_poll_summary`缺失、poll observation window无效、
  `completion_queue` headroom unresolved。结果为`decision=invalid`、
  `measurement_valid=false`、`performance_claim_eligible=false`；没有重跑、没有选择或
  实现候选，不得引用本点声明性能收益。
- 高可信根因为summary仅在`SSDTier.shutdown()`发出，而vLLM收到SIGTERM后采用abort/0s并
  内部force-kill一个remaining process，tier teardown/metrics flush没有留下summary。
  server log另有一个`resource_tracker` semaphore warning；这只是cleanup caveat，不能
  单凭警告归因为SAVER泄漏。
- runner-owned group已消失，point SSD payload与已知mmap已删除；不能据此声称OS级绝对
  零残留。
- 工件root：`/root/autodl-tmp/proj21-shadow-96e3928-r8/`。SHA256：
  point `5a4abc9970b2ed17cfc736060ded811f74c8be10b66788a862dfaadead802519`；
  cleanup `e6f1a2b6a3be50c4c903b7764973063b2621e1c6662821ff41dac124f816579c`；
  scheduler metrics
  `9508fb817e43480bf04cc0f050eb727819ece4e3a86df9f3ba31dbd6dcc488d4`；
  server log `bbd16e458f01707c611706d946510daba72fe4f1de62436a849abc334aced426`。
- 用户要求暂停。恢复后的唯一任务：只修diagnostic completion-poll累计摘要的生命周期
  可见性，使其在外部停服前可采信且不污染summary/正式热路径；补最小正反例与独立审计。
  门禁不得放宽，缺失不得按0处理；没有新书面Go不得重跑shadow，也不得启动候选A/B、
  goodput、容量、8192、seed、消融或最终矩阵。

### 2026-07-28 completion-poll生命周期本地修复闭合

- 行动起点为clean `gzy/origin-gzy=f7091bf9762776b59b55e8418d8bd4e996bcfb0f`；
  `develop/origin-develop=dd09edc65b96f32c912a24ce4ecd0a157541c84e`，本轮没有合并授权。
- reader确认唯一summary只在`SAVERSSDSecondaryTier.shutdown()`最后发出；正常scheduler
  poll只累计counter。上一云端外部SIGTERM与vLLM abort/force-kill可在tier shutdown/flush
  前结束EngineCore，因此工件缺summary。Spark只做机械符号/测试落点盘点，结论由reader和
  主Agent复核；没有让轻量模型作架构或正确性判断。
- 局部实现只修改SSD diagnostic telemetry、metrics consumer和两份核心测试：
  首次poll、250 ms间隔或terminal回收写累计`ssd_completion_poll_snapshot`，shutdown保留
  唯一final summary；summary/off不增加poll计时或事件。snapshot以tier-local
  `source_id/snapshot_seq`串行写出，metrics I/O不持有SSD主锁。
- consumer按唯一source只消费最新累计值。seq、monotonic窗口、calls、examined/completed、
  poll CPU和elapsed必须完整且单调；仅有pre-shutdown snapshot而没有final合法。缺失保持
  `None`；失败、畸形、重复、倒退、零窗口、legacy混用和多source全部fail-closed，潜力不再
  暴露为可用数值。
- auditor先后实际复现并推动闭合三个阻断：
  1. shutdown回收terminal时非final snapshot与紧随其后的final counter可合法相同；
  2. 两个source各3%不得相加/max-window形成假的6%候选，本次single-tier合同直接拒绝
     多source并报告source IDs；
  3. 单独nonfinal snapshot、final因外部停服缺失的原失败形态必须被consumer和shadow
     selection正例直接保护。
- 最终验证：

```text
python -m pytest \
  tests/test_saver/test_core_ssd.py \
  tests/test_saver/test_core_metrics_and_runner.py -q
80 passed

python -m pytest tests/test_saver --collect-only -q
156 tests collected

module boundaries、repository hygiene、相关compileall、git diff --check：passed
auditor：PASS / NO-BLOCK
```

- 没有连接云端、没有重跑8 RPS shadow、没有选择或实现执行候选，也没有新增性能claim。
  本节代码、测试与文档检查点为本文所在提交；本地提交后工作树clean，尚未推送，
  `origin/gzy`仍为`f7091bf`，`develop/origin-develop`仍为`dd09edc`。
  当前唯一任务是冻结本地修复和既有失败工件，等待用户对同一Qwen3-4B、trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、8 RPS、
  单次diagnostic shadow复验给出新的明确书面Go。获得Go后仍只复验一次；任一摘要/窗口、
  身份、arrival、输出、资源或逐key因果门禁失败立即停止。正式goodput、容量、8192、seed、
  顺序平衡、完整消融和最终矩阵继续冻结。

- 2026-07-28用户随后以“下一步”给出上述单次复验Go。下一动作固定为推送本地检查点、
  建立新detached clean worktree、记录环境，并只运行同一8 RPS shadow一次；不得自动重试、
  换rate或扩展实验范围。

### 2026-07-28 completion-poll原生复验与No-Go收尾

- 本地修复与书面Go已提交推送：`gzy/origin-gzy`均为
  `7a468c4e6caca11e5c1f0aff6b2de917f388ee8c`；`develop/origin-develop`仍为
  `dd09edc65b96f32c912a24ce4ecd0a157541c84e`，本轮没有合并授权。
- 云端新建detached clean worktree`/root/proj21-poll-shadow-7a468c4`，旧
  `/root/autodl-tmp/proj21`脏树未触碰。9项poll专项、module boundaries、hygiene及
  diff-check通过后，只运行一次锁定Qwen3-4B、80请求、4096 tokens、8 RPS、CPU 0.25 GiB、
  SSD 4 GiB、MLT off shadow；没有重试、换rate或增加seed。
- commit/dirty、模型、trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、80/80完成、
  request/response、输出、exact arrival和资源窗口通过。
- 39个`ssd_completion_poll_snapshot`来自唯一source，seq 1..39连续；最新累计98次poll、
  33次job检查、17次完成、298.591 us poll CPU和12,337,142.705 us观测窗口。停服前
  snapshot合法替代缺失的final summary，consumer只使用最新累计值。
- funnel为4 plans -> 3 flights -> 3 SSD validated -> 3 CPU committed -> 0 GPU
  prepared/completed，aggregate external hit明确排除。本点没有可归属SSD→GPU正命中；
  worker另有128 tokens真实CPU→GPU完成，但来源不可细分，只能保留
  `cpu_or_ssd_unattributed`，不得进入SSD因果分子或命中claim。
- 原point正确给出completion queue
  `298.591 / 12,337,142.705 = 2.4202605671326714e-05`（约0.00242%），shared join和
  producer supersession均为0；但consumer用exact字符串比较trace ID和合法vLLM bounded
  envelope，把7个steady late CPU binding事件静默过滤为0。最终auditor据原始工件阻断
  收尾；runner随后复用`_trace_request_match`统一解析shared/producer/late，unmatched、
  ambiguous、畸形和重复trace ID均fail-closed。
- 不修改原工件的离线重消费把late潜力纠正为77,485.98 us、
  `maximum_headroom_fraction=0.007512028216214339`（0.7512%），并记录
  `request_id_resolution.late_cpu_binding.cmpl_envelope=7`；前三个1024-token事件贡献，
  后四个16-token事件的load floor高于recompute ceiling，净贡献为0。
  原point SHA绑定有缺陷的自动consumer输出，纠正值绑定本文所在修复。纠正后
  `measurement_valid=true`、`decision=no_go`、`selected_route=null`方向不变；四路线最大
  仍低于预锁定5%，全部冻结，不实现候选、不追加实验或重跑云端。
- consumer纠正的聚焦shadow集合10 passed、完整受影响runner文件71 passed；当前核心集合
  165项，仍低于200上限。module boundaries、repository hygiene、相关compileall和
  diff-check通过；独立tester复核代码、不可变工件重消费与文档后给出PASS。最终auditor
  再次独立重消费、复跑聚焦和静态门禁，结论为`PASS / NO-BLOCK`。
- SLO fraction为0.60，raw/steady throughput为7.4647/7.6588 RPS；整体
  `passed=false`、`diagnostic_only=true`、`performance_claim_eligible=false`，不得作
  正式goodput或性能提升claim。
- runner-owned group消失，mmap与point SSD payload已删除，无活动vLLM/SAVER进程，clean
  worktree无修改。server log仍有vLLM内部force-kill一个remaining process及一个
  `resource_tracker` semaphore warning；只记cleanup caveat，不声称OS级绝对零残留或
  SAVER泄漏。
- 工件root：`/root/autodl-tmp/proj21-poll-shadow-7a468c4-r8/`。SHA256：point
  `4bceccff3e653ab32f2dd5d5d97feedb01829da8f91ef77a9c48c4cbe7e31a60`；
  competition metrics
  `3756c659d8be713089cde3885af5c74a222310faaedef8d9061531b190dd010a`；
  scheduler/worker metrics
  `0bf14c0ae43c7c3caf9348ef795c06ed2ebd3110d5876aa5cbb83012fb68abf0`/
  `690f7aaacc98e15fbc876b230ec813bd02414f5eec0b720ebc294a59f3a0cd35`；
  server log
  `a113c578dc9c821495317096f73136742fff0deb57bd260a3a540a1611695830`。
- 本检查点提交推送后当前唯一任务：冻结上述No-Go证据，等待新的明确任务。禁止重跑
  shadow、实现四个候选、新增rate/seed或进入正式goodput、容量、8192、顺序平衡、完整
  消融及最终矩阵。

### 2026-07-28 GPU/APC local-prefix supersession候选

- 行动起点为clean `gzy/origin-gzy=50aab30`；`develop/origin-develop=dd09edc`。用户明确
  要求继续下一条结构优化，不再逐次询问许可；正式goodput、容量、8192、seed、顺序平衡、
  完整消融和最终矩阵仍冻结。
- 主Agent只读重消费
  `/root/autodl-tmp/proj21-poll-shadow-7a468c4-r8/`的本地副本并复核vLLM 0.23.0
  scheduler：4个plan均在CPU ready后仍存活，最终全部`request_finished`释放且GPU
  prepared/completed为0。保守可归属的多余owner时间为1.220137秒，占
  `2 × 10.314921 s`窗口的5.9144%；CPU block-slot机会只有0.788%，不得据此声称端点收益。
- architect将判定收窄为：只支持runtime权威单KV group；只接受plan创建时full
  `terminal_key`或partial cutoff/trailing作为after-prefix方向证据；且该key必须是本
  scheduler step对plan的第一个lookup。未知key、多group和正常prefix→terminal保持旧路径。
- coder只修改`src/integration/vllm/offloading/manager.py`与
  `tests/test_saver/test_core_manager_lifecycle.py`。代码候选为
  `56ac237`：命中上述判定时及时释放plan/当前shared consumer；最后consumer才取消flight；
  superseded只在当前step生效，不使用永久bypass，下一step允许重试。
- auditor首轮以`BLOCK`指出“unknown nonprefix→successor同step”会被第一版误判；最终代码
  在任何lookup分类和早退前消费任意首次lookup，精确反例闭合后复审为
  `PASS / NO-BLOCK`。tester只读复核为PASS。
- 验证：完整manager lifecycle `30 passed`；supersession聚焦
  `8 passed, 22 deselected`；核心collect-only `173 tests collected`；module boundaries、
  repository hygiene、相关compileall与`git diff --check`通过。没有运行全套、云端服务或
  性能实验。
- 当前唯一任务：提交推送本文档检查点，在新detached clean worktree记录环境与单KV
  geometry，只运行一次与上一shadow相同的Qwen3-4B、80请求、4096 tokens、8 RPS、
  CPU 0.25 GiB、SSD 4 GiB、MLT off diagnostic。身份、arrival、输出、资源、逐key因果或
  引用收敛失败立即停止；若只有更早释放而没有resource-blocked、可归属GPU complete、
  吞吐或有效上下文改善，路线立即`No-Go`，不追加rate/seed/阈值。

### 2026-07-28 local-prefix supersession云端调用错误与冻结

- 代码候选`56ac237`、云端运行tip
  `d9a33b18a9715a398472edd4bf1acd10152c0eb7`已推送；云端clean detached worktree为
  `/root/proj21-apc-d9a33b1`，旧脏树未触碰。
- 唯一一次云端运行完成80/80、0失败，commit/dirty、模型/tokenizer、trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、
  request/response、输出、arrival和资源窗口通过。
- 该运行不能作为候选shadow：主Agent重建命令时漏传`--saver-promotion-shadow`。
  `command.json`显示runner只有通用`--diagnostic`，server实际为
  `metrics_mode=summary`；`promotion_shadow.required=false/decision=not_requested`。
  因此funnel缺少逐flight字段和poll snapshot并以四类malformed事件
  `valid=false`。顶层通用`measurement_valid=true`不能覆盖该专用门禁。
- 这是调用参数遗漏而非runner缺陷。runner只在显式shadow开关下锁定trace/资源合同、
  启用diagnostic metrics并要求funnel；通用`--diagnostic`不能自动改义。本轮不增加
  防御性CLI分支，也不修改热路径。独立auditor复核后为`PASS / NO-BLOCK`。
- summary raw观测到4 plans、3 SSD loads、4 job completes、3 flight completes；
  `trace-00023`触发唯一一次`promotion_local_prefix_superseded`并提前release，其他3个
  plan仍为`request_finished`。表面raw/steady吞吐约-0.06%、SLO-goodput约+2%、
  TTFT约改善1%--1.4%、CPU core-seconds约下降4%，external-hit tokens仍为128且
  可归属SSD→GPU complete为0；由于专用funnel无效，这些都不能作性能claim或配对结论。
- 工件root：
  `/root/autodl-tmp/proj21-apc-supersession-d9a33b1-r8/`。point/competition/command/
  scheduler SHA256分别为
  `a63c38ea08e3052677f6be4adc0ba1150a9a4f7644ae021b82243afaf1633c2d`、
  `35463b5869fb809dffd4879a1da434c751690172a50def6c37eeeb7755ca3413`、
  `6274c2e2eaa1224f3cef1a7e4112a7e96397d15b62407f002701495bf718603d`、
  `a3cb424425aa02e05e96e8a0a20e46259644da1862f05036e3676a6f90b8d914`。
- runner进程组已消失，point SSD payload和已知mmap已删除，worktree clean。server log
  仍有上游force-kill remaining process和一个`resource_tracker` semaphore warning，
  只记cleanup caveat，不声称OS级绝对零残留或SAVER泄漏。
- 当前唯一任务：按单次运行停止条件冻结该`invalid/no-claim`工件和未取得原生性能资格的
  `56ac237`候选；不得补跑、换rate/seed/阈值或进入正式goodput、容量、8192、顺序平衡、
  完整消融及最终矩阵。等待新的明确数据层任务。

### 2026-07-28 用户授权一次正确shadow补跑

- 用户在收到调用错误说明后明确要求“继续测试”，解除“不得补跑”仅限一次。
- 当前唯一任务：由tester先只读复核完整CLI，然后在新的clean detached worktree显式加入
  `--saver-promotion-shadow`，只运行一次与`7a468c4`有效shadow相同的锁定8 RPS合同。
- 任一专用shadow、diagnostic metrics、funnel、身份、arrival、输出、资源、逐key因果或
  引用收敛失败立即停止；不得第三次运行。正式goodput、容量、8192、seed、顺序平衡、
  完整消融和最终矩阵仍冻结。

### 2026-07-28 正确shadow补跑与local-prefix路线No-Go

- tester先只读复核完整CLI为PASS。新clean detached worktree
  `/root/proj21-apc-shadow-9d3dd59`绑定
  `9d3dd5987a070cbc5939adf39f88477ebb97d546`；旧云端脏树未触碰。
- 实际command同时包含`--diagnostic --saver-promotion-shadow`，server
  `metrics_mode=diagnostic`。80/80完成、0失败，commit/dirty、模型/tokenizer、trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、
  request/response、输出、arrival和资源门禁通过，最大dispatch lag 1.758 ms。
- shadow为`required=true/passed=true/decision=no_go`；funnel
  `valid=true/invalid_reasons=[]`。物理链仍是4 plans -> 3 flights -> 3 SSD validated ->
  3 CPU committed -> 0 GPU prepared/completed；external-hit 128 tokens，可归属
  SSD→GPU为0。
- 唯一supersession为`trace-00023`，权威`plan_elapsed`从旧有效点约0.914秒缩为约0.445秒，
  局部减少约0.469秒；其他3个plan仍`request_finished`。7个late allocation事件没有减少。
- 相对§1.18旧有效点，raw/steady吞吐和SLO-goodput均下降约0.06%，SLO fraction仍0.60；
  TTFT mean/p50/p95/p99回退1.66%/4.15%/2.05%/1.97%，CPU core-seconds增加0.93%。
  completion queue上界0.0020%，late CPU binding 0.7511%，其他两路线为0，最大仍低于5%。
- 结论：`56ac237`机制正确触发但没有转化为吞吐、有效上下文、真实SSD命中、
  resource-blocked或资源收益，严格`No-Go`。不得第三次运行、增加rate/seed/阈值或继续
  微调本路线。独立tester工件复核为PASS，最终auditor为`PASS / NO-BLOCK`。
- 工件root：
  `/root/autodl-tmp/proj21-apc-shadow-9d3dd59-r8/`。point/competition/command/scheduler
  SHA256分别为
  `80dbca475820f6aa2f716dd618f17f407e3b92fad1b59213f4fe8306e0917a31`、
  `09b4a599c9aa107cc319409773538cf9bb896a79ac82f002eff73f088c499245`、
  `2074966971df4608ced8160ca67b33a137571958edfd974bb2fb04220d085771`、
  `632d498ae9f954ff6c470774650439fb9de3a7a6886a4fef3185cb133d7fc1b1`。
- owned shutdown clean、未升级SIGKILL且进程组消失；point SSD payload和已知mmap已删除，
  worktree clean，无活动GPU计算进程。vLLM内部force-kill及一个resource_tracker semaphore
  warning只记cleanup caveat。
- 当前唯一任务：冻结本轮有效No-Go证据，等待新的结构性数据层方向；正式goodput、容量、
  8192、seed、顺序平衡、完整消融和最终矩阵继续冻结。
## 2026-07-28 ljx策略分支历史诊断（未绑定当前合并提交）

Scope为策略层内部学习与实验编排，不修改payload、索引、ref count、异步movement状态或
完整块协议。以下内容是队友分支留下的历史报告：目标分支为`ljx-policy`，起点
`96e3928`；隔离验证提交为`a40e1058`，修复exact-trace profile注入后为`af97e2b`，
两者均未推送，当前仓库也没有这两个commit object。云端原仓库`/root/proj21`及其未知
修改未触碰，验证使用隔离的detached工作树。

实现与契约：

- `GhostTracker`只接收正的有限贡献，top-K按贡献归一化分配blame，并按观测步数以默认
  64步半衰期衰减；一次物理ghost事件的总学习权重不超过1，物理事件计数不随分数权重膨胀。
- `FTRLLearner`接收分数loss，并在每次更新时以默认1%向position group冷启动先验恢复，
  避免旧ghost惩罚永久固化；数值路径增加最小权重和指数边界。
- `PolicyEngine`按分数反馈记录有界content ghost历史；coordinator把
  `ghost_feedback_weight`送入学习并发布telemetry。
- policy-pair connectivity强制先做同上下文native/no-APC重算校准。fixed-trace replay
  新增`--kv-transfer-params-json`，并把同一实际成本profile注入每个Online/LRU请求。
- `docs/policy-contract.md`已同步归一化blame、衰减、先验恢复和实际成本profile要求。

验证：

- 云端聚焦runner/metrics：`81 passed`。
- 云端最终完整命令：
  `/root/miniconda3/envs/proj21-vllm/bin/python -m pytest tests/test_saver -q`，
  结果`167 passed in 11.37s`。
- 本地`compileall`、module boundaries、repository hygiene和`git diff --check`通过；
  本地环境缺少numpy/torch，因此没有用本地pytest替代云端结果。

固定trace工件：

- trace：
  `/root/proj21-v3-low-pressure-db87c70/requests.jsonl`，SHA256
  `30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`；
  480请求、4096 tokens、1 RPS、seed 42。
- 最终工件：
  `/root/autodl-tmp/proj21-policy-pair-recall-af97e2b-r2`；control为
  `/root/autodl-tmp/proj21-policy-pair-recall-af97e2b-control`。
- `competition_metrics.json` SHA256：
  `0152591ffb8494a32ab74549d78266725a8dffe3f4cf212cb299df5b9c8d2511`；
  `sha256sum -c MANIFEST.sha256`通过。
- 实测重算profile为`311078.974977 us / 4096 tokens`，来源
  `native_no_apc_same_context_median`，5个样本。Online/LRU都记录480次
  `recompute_profile_observed`，44次load决策均取得重算成本。

结果与证据边界：

- Online的287次ghost更新权重全部小于1：min `0.0865`、mean `0.2343`、
  p50 `0.2293`、p95 `0.3898`、max `0.4343`，证明归一化与衰减进入真实路径。
- 两点均480/480完成、零错误、measurement/arrival/SLO门禁通过。Online TTFT
  mean/p95/p99为`213.710/371.150/415.227 ms`，LRU为
  `196.594/351.425/388.577 ms`；recall阶段Online仍更差。
- 同一个`learn/recall_probe`请求上，Online物理恢复101块/1616 tokens，LRU恢复
  111块/1776 tokens；Online缺少连续逻辑位置62--71。Online相对LRU的SSD恢复token
  少9.01%，而TTFT mean/p95/p99分别差8.71%/5.61%/6.86%。
- 实际成本门禁已生效：Online load理由为2次`external_kv_beneficial`、41次
  `load_not_cheaper`、1次`load_not_cheaper_after_outcome_penalty`；LRU为2次接受、
  42次`load_not_cheaper`。
- 因此该历史报告对其隔离树的结论是机制与profile plumbing完成、功能门禁通过，但策略
  性能严格`No-Go`。
  本次只有单一运行顺序、connectivity配置且未要求same-boundary payload reference，
  不构成收益、因果归因或正式benchmark claim。

后续只读tree核对已确认`af97e2b`代码与远端`732ab7f`相同，差异仅为handoff文件；
因此上述工件可作为合并前策略实现的历史行为证据，但仍不能自动外推为后续合并提交的
性能资格，也不能替代当前合并提交的原生复验。不得把aggregate external hit或旧run对比
写成当前SSD收益。

## 2026-07-28 ljx策略分支合并审计与当前Go

- 用户称目标分支为`ljx-legacy`，但远端不存在该ref；只读`ls-remote`确认同日最新策略
  分支为`origin/ljx-policy=732ab7f449c0ffb8c777145562a7dbd8af39c64d`，提交说明为
  `feat(policy): calibrate online learning costs`。它与行动起点
  `gzy/origin-gzy=08a92d0f277b06bdd2d4f027ecfba81b8ac36710`的merge-base为
  `96e392822dba93737b613e9e391dd5998d6f828e`；据此把`ljx-policy`作为用户所指策略分支。
- 只读审计确认该提交没有修改payload、SSD格式/index/ref、promotion状态机或vLLM源码；
  在线策略仍只经`PolicySignals -> SAVERDecision`行动。主要改动是ghost blame/年龄衰减、
  FTRL先验恢复、有界key历史、实际store/load结果成本、SSD读写预算和fixed-trace重算成本
  profile注入。
- 合并前审计发现并局部闭合：
  1. eviction年龄原先错误绑定engine access counter，现由选中victim携带真实scheduler
     step，并只在物理eviction成功后发布ghost；
  2. 零权重ghost原先仍完整更新全局动作权重，现零权重不学习、部分权重按比例学习；
  3. 缺失的SSD读写pending/max原先会被伪造成0，现端到端保持`None`且backing
     fail-closed，load不受写预算门禁；
  4. 策略引擎已经构造的成本、confidence和outcome解释原先未进入生产事件，现作为
     `policy_decision.metadata`发布，允许真实工件审计。
- 合同同步明确：低样本使用保守先验；store按物理key、load按原子job统计结果；key历史
  实际绑定content hash + KV group。没有修改这两类物理结果的统计单位，也没有改SSD、
  codec或manager状态机。
- 本地合并态聚焦验证：
  `test_core_learning_and_runner.py + test_core_executor_and_policy.py = 43 passed`；
  两文件分别收集31/12项，最终核心集合`199 passed`，符合不超过200项的项目约束；
  module boundaries、repository hygiene、相关compileall与`git diff --check`通过；
  独立tester为PASS，最终auditor在推动统一scheduler时钟与current-status权威路由闭合后
  给出`PASS / NO-BLOCK`。
- 当前唯一任务：完成剩余汇总门禁、独立tester/auditor复核，提交并推送确切合并commit；
  然后只在新clean detached worktree用既有Qwen3-4B、480×4096、1 RPS低压力v3 trace和
  共同实测recompute profile运行一次online/LRU connectivity诊断。该点不是正式goodput，
  也没有per-request same-boundary payload oracle。
- 停止条件：commit/dirty、trace/tokenizer/arrival/request/response/输出、资源、LRU零
  学习或逐key物理归属任一失败；或者没有可解释online/LRU物理分叉，立即停止。不得自动
  重试、调参、增加rate/seed、做顺序平衡、8192、正式goodput、容量搜索、完整消融或最终
  矩阵。

## 2026-07-28 ljx策略合并与确切提交原生No-Go

Git与恢复：

- 合并commit为`6e23d966e06875aad7009a76e4e6c59862a8189a`，parents为`08a92d0`和
  `732ab7f`，已推送；`HEAD=origin/gzy=6e23d96`。
- 系统中断后发现四个zero-length loose object。逐一验证其SHA和当前tree文件一致后从
  工作树重建，空对象备份在`/tmp/proj21-git-object-repair.CdtsYI/`；恢复后完整fsck没有
  missing/corrupt，工作树干净，仅有历史dangling对象。
- 云端clean detached worktree为`/root/proj21-policy-6e23d96`；原脏工作树
  `/root/autodl-tmp/proj21`仍在`5a1727a`且未被覆盖。云端43项聚焦通过。

唯一授权原生点：

- 工件：`/root/autodl-tmp/proj21-policy-pair-6e23d96-r1/`，总大小约46 MiB；
  `sha256sum -c MANIFEST.sha256`全通过；`competition_metrics.json` SHA256为
  `ab2484c17c0f38dc7ee01095bbee8da8906fe1de16af39fcface40476d48fe6d`。
- Qwen3-4B snapshot
  `1cfa9a7208912126459214e8b04321603b3df60c`；trace SHA
  `30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`；
  480×4096、fixed 1 RPS、seed 42、CPU 0.25 GiB、SSD 4 GiB、MLT off。
- 两侧共享实测`native_no_apc_same_context_median` profile：
  `308708.131313324 us / 4096 tokens`。commit均为`6e23d96`、dirty false；
  request/response identity、输入输出长度、arrival、资源、SLO和配对合同通过。
- online为480完成/0失败/0删失，steady throughput `0.9996736765 req/s`，
  TTFT mean/p50/p95/p99 `215.6834/184.0772/378.1645/403.5261 ms`，
  E2E `1110.8639/1111.6801/1501.6842/1573.2758 ms`；FTRL/ghost/策略权重更新
  均为296。
- LRU为480完成/0失败/0删失，steady throughput `0.9994898795 req/s`，
  TTFT `199.0433/160.9664/353.6324/389.3464 ms`，
  E2E `1075.5562/1041.0739/1405.3642/1463.7602 ms`；FTRL/ghost/权重更新均为0。
- online CPU→GPU总恢复为111 blocks/1776 tokens，其中SSD→GPU为104 keys/1664 tokens、
  CPU-primary为7 blocks/112 tokens；LRU总恢复和SSD→GPU均为111/1776且CPU-primary为0。
  七个SSD差异key是
  `trace-00111`逻辑位置62--68，稳定归属
  `rag:learn:recall:doc-a`/`recall_probe`。online已store这些key但该probe没有load或GPU
  complete；LRU有完整链。online后续在`trace-00386`收到衰减ghost反馈，但eviction事件
  缺稳定request ID，故victim请求归属仍未闭合。
- 两侧`promotion_execution_funnel.valid=false`，共同原因为GPU completion/prepare缺
  per-key source attribution，以及malformed `promotion_job_completed`、成功
  `promotion_flight_completed`和成功`ssd_load_complete`。直接scheduler事件与request
  envelope能够对账上述恢复probe，但不能替代正式funnel的逐key source合同；正式物理
  因果门禁按fail-closed未闭合。
- aggregate external-hit tokens两侧同为1776，但online的SSD→GPU physical-completed
  tokens少112，并由另7个CPU-primary blocks抵消；不能用aggregate总量声明SSD等价，也
  不能误写为online总恢复较少。1 RPS下online约0.0184%的steady throughput差异受arrival
  限制，不是收益；其TTFT/E2E各分位也更差。因此当前策略性能严格No-Go。

## 2026-07-28 历史34个CPU/非SSD命中对账与ghost-clock最小A/B

当前工作从已推送`HEAD=origin/gzy=2239f2c30ac70277403fe193084b1bc980354d06`
开始；本节候选将在本文所在本地阶段性提交闭合但不推送，云端尚未运行。两份下载工件均完成
`sha256sum -c MANIFEST.sha256`，历史/合并态`competition_metrics.json` SHA256分别为：

- `0152591ffb8494a32ab74549d78266725a8dffe3f4cf212cb299df5b9c8d2511`；
- `ab2484c17c0f38dc7ee01095bbee8da8906fe1de16af39fcface40476d48fe6d`。

### 原始事件对账

历史online worker共有4次成功`cpu_to_gpu_complete`，145 blocks/2320 tokens；合并态只有
1次，111/1776。共同事件归属`trace-00111`，历史多出的34 blocks/544 tokens恰为：

| trace | runtime request | state | old worker完成 | 合并态终态 |
|---|---|---|---:|---|
| `00207` | `cmpl-trace-00207-0-a096e573` | `rag:shift:recall:doc-a` | 2/32 | 生命周期时间窗内无request ID的24块ready+pending lookup、有request ID的before-I/O fallback，0 CPU→GPU |
| `00287` | `cmpl-trace-00287-0-ba82ca1d` | `cold_hot_migration:shift:recall:set-a` | 16/256 | 16个候选key已store，0 load/promotion/CPU→GPU |
| `00479` | `cmpl-trace-00479-0-bcd64d46` | `cold_hot_migration:recall:recall:set-b` | 16/256 | 候选key无store/load/promotion/CPU→GPU，完成靠重算 |

三者均为`recall_probe`，reuse source依次为`trace-00111/00191/00272`。旧worker JSONL的
全部426行都没有`request_id`或key字段；`external_lookup`也没有request ID。上述request
归属来自worker timestamp落入唯一scheduler请求生命周期：
`1785225088618557543/1785225168615429029/1785225360616154597`。因此旧schema能直接证明
request+blocks+tokens，不能直接证明那34个物理key。

`trace-00287`与`trace-00479`各自16个候选key来自旧请求的逐key`policy_feedback`，不是
worker source字段。00287候选为：

```text
ba84688af55f, bfacfdd11538, 6d9a1de3fa06, 5c6067ea842f,
d587bbcad031, b8c257c92ff4, 21c456f0f8c5, c949844531d4,
42c275de9a1b, 711c10772203, 2b630ef5a5a4, 4d04ea2c9008,
aeae8116c2c8, d4ad27899cf9, 18eeb1e8f091, 721dd4ed7922
```

00479候选为：

```text
30c60b356c87, 109c933e633a, 7c39e4ec2de5, 8391a8c3f808,
56093e928ea3, 1ca2797f4a5d, 322de73727d4, 9594201b5674,
024b519e08a0, 9d7cb8ea0435, e2b181747780, df04e1166d63,
85ed1e307a46, b30f2d44fb5f, 49bc87f2a144, 4868d12c1757
```

完整key以原始JSONL为准；这里只保留无歧义的12位检索前缀。00207旧请求有51个reuse
候选，合并态其中42个完成SSD→GPU、9个只store；旧worker所搬的确切2个key为`N/A`，
不得把当前位置或候选集合推断冒充直接证据。

### 机制假设与本地候选

`732ab7f -> 6e23d96`的主要相关差异是把ghost observation/recall age从engine-local
access counter切到scheduler step。旧287次ghost weight均值/中位数为`0.234/0.229`，
合并态296次为`0.424/0.528`；后半程长prefix recall批次累计weight约放大三倍，随后
00287/00479两组key在回访前多出eviction。该机制只是待同提交A/B证伪的首要假设。

本地候选增加：

1. diagnostic-only `external_gpu_load_prepared/completed`，逐request记录logical position、
   完整KV-group key、`cpu_primary|ssd_promotion`及SSD job/generation；prepare/complete、
   worker physical-key totals和promotion SSD子集必须双向闭合，logical-position命中量
   独立记账；
2. `position_basis=promotion_plan_prefix|prepare_key_order`；后者只能解释本次load batch，
   不能冒充全prefix位置；
3. 显式`ghost_clock_mode=scheduler|local_access`；默认scheduler不变，local只允许由
   SAVER+diagnostic+connectivity-only的`--saver-ghost-clock-pair`作为第二点启动；
4. runner固定A=`scheduler`→B=`local_access`，锁定throughput phase、低压力1 RPS和共同
   recompute profile；强制整个promotion funnel及external attribution均
   `available=true, valid=true`，A任一门禁失败则B为`not_run`；
5. victim scoring、recency和探索两侧始终使用scheduler step，只有成功eviction的ghost
   observation及`on_access` recall age切换；全部新增双账/group/position/flight构造只在
   diagnostic执行，summary/formal保持旧轻量事件形状。

主流程聚焦验证：

```text
manager lifecycle + metrics/runner + learning/runner：132 passed
核心collect-only：199 tests collected
module boundaries、repository hygiene、compileall、CLI help、git diff --check：passed
```

独立tester复核两份原始工件各37/37 manifest通过并确认旧worker的额外事件为
`2+16+16=34`；最终auditor在修复summary热路径提前构造和pair未锁定1 RPS后给出
`PASS / NO-BLOCK`。同版本`aggregate_metrics`是nested signature的strict producer，
runner只补trace request envelope解析；没有在runner复制第二份完整schema parser。

云端尚未运行。恢复后只允许同commit、同trace、1 RPS arrival、资源和共同recompute
profile的两个online点：A=`scheduler`，A有效后才运行B=`local_access`。如果local只恢复
历史签名但没有端点收益，结论为机制成立/性能No-Go且默认仍为scheduler；如果机制成立，
下一条正式候选是在正确scheduler时钟上按request/recall burst归一化反馈。不得追加第三
时钟、rate、seed、阈值或正式矩阵。

以下仍是上一`6e23d96`配对点的历史正确性与清理caveat，不覆盖本节新任务：

- 两侧各自的30组cold/full-prefill→cache-hit/open-tail诊断都在相同三个请求出现mismatch：
  `trace-00033/00241/00337`；该诊断合同不是payload correctness oracle。
- online与LRU的480个request output digest另有30个不同。现有point没有per-request
  same-boundary payload oracle；只能确认identity/长度/runner完整性，既不能判定KV
  corruption，也不能声明两策略输出等价。
- 两个point结束后无活动vLLM/SAVER，登记mmap和SSD payload均删除，worktree保持clean；
  但两份server log都有vLLM内部force-kill一个remaining process和一个
  `resource_tracker` semaphore warning。只能声明runner生命周期与已知文件清理收敛，
  不能声明OS级绝对零残留，也不能在缺少IPC归属时归因为SAVER泄漏。

上述本地BLOCK、聚焦测试、tester和最终auditor已经全部闭合。用户当时要求创建本地阶段性
提交后暂停，因此该时间点的唯一任务是冻结提交：不推送、不上云。恢复时先核对本地提交、
`origin/gzy`与dirty状态，再决定是否推送并只运行同提交/trace/arrival/资源/recompute
profile的1 RPS scheduler→local_access两个online diagnostic点。任一身份、资源、
promotion funnel或external source attribution失败立即停止，不得手工单跑B；正式goodput、
有效上下文搜索、容量、8192、rate/seed/order、完整消融和最终矩阵继续冻结。

## 2026-07-29 文档收口与本地分支同步

恢复核对确认：

- `HEAD(gzy)=db4ba688e39636b9e8b161c4376d980e37e15039`，工作树clean；
- `origin/gzy=2239f2c30ac70277403fe193084b1bc980354d06`；
- `develop=origin/develop=dd09edc65b96f32c912a24ce4ecd0a157541c84e`；
- `db4ba68`已是实际本地提交，不再使用“待创建阶段性提交”的表述；
- 没有活动云端run，本轮也不消费§1.22的原生A/B执行边界。

本次文档同步覆盖动态状态、README、稳定设计/策略合同、复现/实验/排障/trace说明、
高级计划、analysis索引、AI使用披露和本canonical handoff。历史报告中明确绑定旧提交的
720/740/786等数字原样保留，不能替换成HEAD测试计数；当前`db4ba68`证据只允许写为
132项受影响核心通过、199项完成收集、静态门禁和独立tester/auditor通过。

文档提交后在本地执行`git switch develop && git merge --ff-only gzy && git switch gzy`。
预期本地`gzy`与`develop`同指向本文所在提交且工作树clean；两个远端引用保持原值，因为
用户本轮没有要求推送。该分支同步不产生新代码或运行证据，不重复单元测试或原生实验。

完成后的唯一剩余技术路线仍是未运行的1 RPS
`scheduler -> local_access`两个online diagnostic点，但只有后续明确任务才执行。A的
commit/dirty、trace/tokenizer/arrival、资源、完整promotion funnel、external source
attribution或双账任一失败，B必须`not_run`并停止。正式goodput、有效上下文搜索、容量、
8192、顺序/rate/seed、完整消融和最终矩阵继续冻结。

## 2026-07-29 ljx策略新路线审计与推送检查点

主Agent复核当前策略链、480×4096 online/LRU原始证据，并以reader、Spark机械盘点和最终
auditor交叉审计SIEVE、W-TinyLFU、LHD、LeCaR、CACHEUS与LRB。完整报告写入
`docs/analysis/2026-07-29-ljx-policy-route-audit.md`并加入analysis索引。

稳定结论：

- 实际CPU victim路径是`SAVERAdvisoryCachePolicy -> SAVEREvictionEngine`；另一套
  `SAVERPolicyEngine`负责store/load/backing，不得混为一套学习器；
- online的104个SSD promotion加7个CPU-primary与LRU的111个SSD promotion在聚合
  CPU→GPU恢复上同为111块/1776 tokens，不能把7块来源差异直接写成总恢复丢失；
- completion特征可能过强，但旧日志没有完整候选与反事实排序，只允许`completion=0`
  隔离消融；
- 当前最优先路线是策略无关、连续prefix感知的访问流及离线回放保真度；在LRU/current
  逐决策100%重现前，不实现production策略、不运行原生A/B；
- 第一批基线应为LRU、ARC、当前SAVER、精确SIEVE和明确标注的Belady上界；
  LHD改为按动作成本和连续prefix收益定义的value density；W-TinyLFU独立评估admission；
  expert mixer等待互补regret证据。

该检查点只提交并推送文档，不解冻云端、ghost-clock诊断、正式goodput、有效上下文搜索、
容量、8192、rate/seed/order、完整消融或最终矩阵。推送完成后唯一任务是等待用户明确选择
阶段0实现或其他任务。

## 2026-07-29 策略回放Stage 0实现检查点

### 起点与授权

- 行动起点：`gzy=origin/gzy=200e45361158a6505f315b47032c90ff74b1c2cb`，工作树clean；
- 本地`develop=358f48a`；
- 用户明确要求实施与ljx协作的下一阶段计划；
- 本轮只做本地Stage 0，不上云、不运行新策略原生A/B，也不解冻goodput、容量、完整消融
  或最终矩阵。

### 已完成且不重做

1. 新增`experiments/policy_replay/`：
   - 五类v1合同、canonical JSON/JSONL与SHA；
   - formal v3/tokenizer/geometry核验；
   - domain-separated parent-chain logical content ID，明确非native `OffloadKey`；
   - 独立oracle sidecar，普通policy拿不到analysis metadata、request ID或未来字段；
   - LRU、显式oracle-only Belady、full/bounded CPU replacement回放；
   - current-SAVER逻辑重建fail closed；
   - cost profile、只接受raw authority的native source规范化及物理对账CLI。
2. `policy.py`新增diagnostic-only
   `saver.native-eviction-decision.v1`：
   - resident/candidate顺序与SHA；
   - signals、proposed/selected、fallback、state SHA、decision CPU时间；
   - `decision_id`连接成功`policy_eviction_applied`；SAVER另发学习feedback，LRU零学习；
   - 同一run内cache reset不重置decision序号，reset前后的applied链保持唯一；
   - finished owner最后request/position映射仅在diagnostic有界维护；
   - summary模式不生成或维护大candidate诊断链。
3. 物理source对账复用现有`_external_gpu_source_attribution`作为raw authority，再按
   request/logical position/KV group映射离线logical key。GPU/APC/local demand可以没有
   external事件；但一旦某logical block进入external prepared集合，全部group、source、
   SSD job/generation和completed必须闭合；raw shard还必须是单一run且scheduler/worker
   `process_start`的commit/model一致、工作树clean；SSD completed的flight generation
   必须为正数。
4. access validator把每行token count/alignment、KV groups和logical bytes强制绑定
   manifest geometry；每个request的rows连续不回流、arrival恒定、token位置从0连续；
   future字段递归拒绝，oracle标签由access逆序重算核对。

详细报告：

- `docs/policy-replay-contract.md`
- `docs/analysis/2026-07-29-policy-replay-stage0.md`

### 验证

独立tester最终只读复核：

```text
python -m pytest \
  tests/test_saver/test_core_learning_and_runner.py \
  tests/test_saver/test_core_metrics_and_runner.py -q
103 passed

python -m pytest tests/test_saver --collect-only -q
200 tests collected

python -m pytest tests/test_saver -q
200 passed

compileall：passed
module boundaries：passed
repository hygiene：passed
policy_replay CLI help：passed
git diff --check：passed
tester：NO-BLOCK
auditor：NO-BLOCK
```

测试覆盖parent-chain、确定性、oracle泄漏、policy可见字段、geometry混合反例、LRU、
current fail-closed、cost null、prepared-only、同块缺group、unknown logical mapping、
raw source复用、native decision反馈闭合及summary隔离。当前测试总数已到用户规定上限200，
后续新增覆盖必须合并进现有测试或等量删减。

### 未完成与停止条件

- 未用真实Qwen3-4B tokenizer和production geometry物化正式Stage 0工件；
- 未采集完整native reference snapshot；
- 未完成LRU/current逐decision 100%重现；
- 未实现ARC/SIEVE/value-density，也没有任何原生或性能收益。

最终auditor已完成独立只读审计并给出`NO-BLOCK`。当前唯一任务是提交并推送`gzy`；
完成后等待下一次书面Go；没有
reference snapshot、logical/native mapping、完整KV group或source closure时立即停止，
不得开始策略原生A/B、goodput、容量、完整消融或最终矩阵。

### 提交与推送收口

- Stage 0实现、合同、测试和阶段报告已提交为
  `72a82300d261d863349bc704e3f37a881b08670f`；
- 该提交已推送，核对时`HEAD=origin/gzy=72a8230`；
- 首次无凭证推送在读取密码前失败且未改变远端；随后只使用一次性进程级内存credential
  helper完成推送，并立即reject及退出helper，没有创建密码/askpass文件或修改长期配置；
- 本状态收口不修改代码，不重复已经在同提交、环境和配置通过的200项测试。

当前唯一任务恢复为冻结Stage 0证据并等待下一次明确书面Go。后续首步应是把schema和最小
样例交给ljx实现纯策略adapter；只有获得新Go后才允许用真实Qwen3-4B物化Stage 0工件并
采集一次diagnostic reference snapshot。reference重现或物理对账失败立即停止。

## 2026-07-31 策略Stage 1本地实现检查点

### 基线与边界

- 起点`HEAD=origin/gzy=9ecc76ad1c76b9c318cd9222c9f6201950efb127`且工作树clean；
- 用户明确要求实施下一阶段计划，并要求区分gzy和ljx责任；
- 本轮没有SSH、云端、正式Qwen物化、生产默认策略修改或原生A/B；
- 当前修改均为本轮本地实现，不是未知用户修改；实现检查点`b796456`和状态检查点
  `3713b70`均已推送到`origin/gzy`。

### 实现

1. `contracts.py/evaluation.py/__main__.py`新增run/evaluation/comparison/alpha工件、
   continuous usable prefix、绑定raw samples并含CPU→GPU load成本的净节省、alpha选择
   和硬门禁；
2. `adaptive_trace.py/generate_adaptive_trace.py`新增固定`policy-heldout-v1`，canonical
   默认行为不变；
3. `policies.py`实现bounded-safe SIEVE、事务式ARC、可解释value-density v2和
   prefix-density v3；alpha只允许1/2/3；
4. production diagnostic producer补齐完整resident/signals/native mapping/filter、
   FTRL/RNG前态、state digest及selected→applied闭环；
5. `native_snapshot.py`只接受raw authority，做诊断position联结并独立重现LRU/current；
6. 新覆盖合并进现有测试函数，收集数严格保持200。

独立tester初审复现两项BLOCK：编辑evaluation自报qualification及混用不同cost SHA可以绕过
比较；snapshot脱离raw/access且删去逐key applied仍可能重现。修复后`compare/select-alpha`
只接收source-first artifacts并内部重算；snapshot绑定access/raw SHA，逐key applied的
index/count/time、terminal closure及resident/mapping/candidate/selected集合强制闭合，
reference replay从raw/access重建snapshot后逐字比对。后续审计又补齐heldout固定
Synthetic adapter/tokenizer/参数的calibration与heldout trace重生成、access逐字重物化、
access-derived
candidate context、三方semantic重放、
calibration winner绑定、alpha资格、physical reconciliation身份和scheduler owner。

当前native raw缺resolved revision/config/tokenizer及token-derived native hash/namespace
authority，故snapshot明确`native_ab_eligible=false`，P4为`unsupported/N/A`；不得把
request-position联结写成正式内容身份闭合。

详细设计、首轮ljx结果解释、P2-P5顺序和停止条件见：

- [`docs/analysis/2026-07-31-policy-stage1-implementation.md`](../../docs/analysis/2026-07-31-policy-stage1-implementation.md)
- [`docs/progress/005-policy-replay-stage1.md`](../../docs/progress/005-policy-replay-stage1.md)
- [`docs/policy-replay-contract.md`](../../docs/policy-replay-contract.md)

### 验证

```text
两个受影响测试文件：103 passed
tests/test_saver --collect-only：严格200项
tests/test_saver全集：200 passed
module boundaries、repository hygiene、compileall、policy_replay CLI help、
git diff --check：passed
独立tester：NO-BLOCK
最终独立auditor：NO-BLOCK
```

tester另完成canonical calibration seed42与policy-heldout-v1 seed20260731的480×4096
双生成确定性复核，并确认伪造聚合cost p50会被raw samples重聚合拒绝。

### 分工与下一步

- gzy拥有replay核心、合同、CLI、工件、heldout、native producer/materializer、正式门禁、
  production集成和最终审计；
- ljx只拥有`experiments/policy_replay/policies.py`中的离线adapter算法及其算法说明、
  config/source/semantic SHA；不得改core replay、生产默认策略、SSD、payload、allocator、
  ref count或async状态。

当前唯一任务是冻结Stage 1证据并等待明确指令。实现和状态检查点已推送，用户尚未授权
实验；不上云、不物化正式工件。若后续明确解冻，严格按canonical calibration→固定heldout→LRU/current
先补native revision/content authority，再执行native snapshot 100%重现；全部通过后才
讨论显式非默认production adapter和单固定点
原生A/B。任一身份、cost、semantic、fallback、continuous prefix、Belady普通命中上界、mapping、
state digest或selected→applied失败立即停止。

## 2026-08-02 ARC-LRU有界窗口v2检查点

### 基线与边界

- 起点`HEAD=origin/gzy=e1034f09e6b3c43ef27e4c67616d5a31055d1431`且工作树clean；
- 用户明确要求主线接手2026-08-01窗口审计报告的全部代码改进；
- 实现提交为`10abfc6`，后续状态、资格修复和README收口为`937e9b7`、`bf8f9a4`、
  `02831a5`，四个提交均已推送到`origin/gzy`；
- 本小节记录本地实现阶段；当时没有SSH、云端、正式Qwen物化、生产默认策略修改、原生A/B
  或性能claim。后续云端复验见下一小节。

### 已完成且不重做

1. `arc-lru-window.v2`的bounded路径只读取候选窗口和已提交`p`，窗口外resident/ghost身份、
   顺序和B1/B2比例不改变当前victim；T/B字节、计数和fingerprint由反馈增量维护；
2. full路径保留为全局ARC诊断；旧`arc-byte-aware.v1`保持历史full/bounded行为；
3. projection、fallback和insert按`event_seq`闭合；错误、迟到、重复、partial、eviction成功后
   insert失败及策略异常/非法选择的LRU fallback已有回归；
4. 新增source-first `compare-windows`、两个schema和validator，访问流重建resident/命中，
   decision trace逐行完整验证，run/evaluation/access/trace/layout/geometry/config/SHA闭合；
5. 新覆盖合并进现有大测试，严格保持200项。

验证证据：

```text
两个相关测试文件：103 passed
tests/test_saver --collect-only：200 tests collected
tests/test_saver全集：200 passed
module boundaries、repository hygiene、compileall、compare-windows help、
git diff --check：passed
architect/tester/design：NO-BLOCK
```

最终独立auditor发现并推动关闭一项claim gate：window comparison独立validator现强制
`cost_available=false`，手工把无raw cost输入的诊断改成有成本资格会被拒绝。

### 当前任务和停止条件

旧`e1034f0`的`bounded +5.7064 pp continuous prefix`对应合同不合规旧语义，只保留历史
诊断，不能作为v2成绩。本轮没有重跑数GB工件；source-first工具的access沿用现有完整加载，
两份大decision trace逐行处理。

该实现小节结束时的下一任务曾是canonical bounded v2两次确定性repeat；该任务已由后续
§2026-08-03完成。生产adapter、native snapshot/A-B、goodput、容量、完整消融和最终矩阵
继续冻结。隐藏状态影响当前victim、扫描量越过窗口上界、语义不稳定、source/身份/cost
不闭合或继续引用旧数字时立即停止。

## 2026-08-03 ARC-LRU v2云端确定性复验

### 身份与执行

- 用户明确授权执行上一小节的预锁定下一步；
- 运行worktree：`/root/proj21-arc-v2-02831a5`，detached clean
  `02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
- access SHA `422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`，
  manifest SHA `330274b47f3b3773d4de05fd67f49b7dc350e50cc42f7a9fc1fda09f7dd6fba8`，
  trace SHA `90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- 容量`1,073,479,680 bytes`，逻辑块`2,359,296 bytes`，455块；Qwen3-4B revision
  `1cfa9a7208912126459214e8b04321603b3df60c`；
- 策略`arc-lru-window.v2`，bounded production replay，calibration role，无oracle、无cost；
- 云端Python `3.12.13`，12 CPU cores、约90 GB RAM、RTX 4090；本轮未启动GPU推理。

运行前focused合同测试`1 passed`且access validator通过。两遍replay和两遍analyze均返回0、
stderr为空；两份decision trace也分别通过validator。第2遍显式传入第1遍语义SHA作为
expected，不进行静默重试或自适应调参。

### 结果与复核

两遍共同语义SHA：
`ab6d3bed798261d15ae0c0eab545b6dbfd240281bf2939cfcdc6839b5fe45952`。
两遍均为49,274次决策、fallback 0、普通命中`1,170,416 / 1,966,080 = 59.5304%`、连续
前缀命中`1,169,344 / 1,966,080 = 59.4759%`；overall、五阶段和六场景source重算逐字
一致。r1/r2 evaluation SHA分别为`a3042448...7c68`和`9ccfb7dd...c77e`。

旧v1 bounded与v2有9,162次victim不同（18.59%），首次在第17,632次决策分叉，但两版
overall/phase/scenario命中完全相同。因此没有命中收益。v2两遍离线选择区间总计时平均
`5.616 s`，较旧v1单次`52.261 s`低`89.25%`；这是离线工具开销信号，不是原生vLLM
TTFT/E2E或吞吐。

该跨版本比较固定使用旧工件根
`/root/autodl-tmp/arc-full-vs-bounded-calibration-e1034f0/`；旧bounded decision SHA为
`2c02bc2bbc35b6668fa325e4cacad2bdf447202fee9a799fe87e207840fbb576`，evaluation SHA为
`9de549caddc2d8d8d2ed06dd6619b8e1d18e6c3d7b1c062242469d6df69cd676`。

完整报告：
[`docs/analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md`](../../docs/analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md)。
原始工件：`/root/autodl-tmp/arc-v2-bounded-calibration-02831a5/{r1,r2}/`。结束时没有活动
`policy_replay`或vLLM进程，云盘约余3.9 GB；所有新旧工件均保留。

### 当前唯一任务与停止条件

本次文档、独立审计、提交和推送完成后，当前唯一任务恢复为冻结工件并等待明确新任务。
下一实验先取得与当前commit/trace/geometry绑定的raw cost samples，并准备至少约20 GB
安全余量，再比较LRU、v2 bounded、v2 full诊断和bounded Belady。没有cost profile、
calibration仍无命中/净节省
收益、identity/semantic/source任一不闭合时立即停止，不进入heldout、生产adapter或原生A/B。

## 2026-08-03 LRU、ARC-LRU v2与Belady成本校准

### 身份与完成项

- 用户明确授权继续上一节预锁定实验；云端仍为detached clean
  `/root/proj21-arc-v2-02831a5`，commit `02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
- 沿用access SHA `422ace7f...a688b`、manifest SHA `330274b4...fba8`、trace SHA
  `90323fa7...b978`、geometry SHA `ab377596...0ae4`和455块容量；
- 低压力原生动作校准得到recompute/CPU load/SSD load/SSD store样本数`5/9/2/89`；
  raw samples SHA `91ae76f4...f716`，profile SHA `f2445022...cf3`；
- LRU、v2 bounded、v2 full诊断和bounded Belady各运行两遍，第二遍绑定第一遍语义SHA；
  四组fallback为0且decision/run/evaluation validator和source重算闭合；
- full/bounded另用相同diagnostic role生成source-first窗口分析，两个报告validator通过。

### 结果和停止判定

| 策略 | 普通命中率 | 连续命中率 | 选择elapsed | 净节省代理 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| v2 bounded | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| v2 full诊断 | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU连续命中仅`+640 tokens / +0.0326 pp`，策略选择累计多`4.8325 s`，
估算净节省少`4.7929 s / -6.682%`。因此calibration净收益门禁失败，本候选不进入heldout
或原生A/B。独立auditor复核结论为`NO-BLOCK`，并确认必须写成“离线成本门禁No-Go”，
不能写成“原生A/B失败”。

独立tester对清理后复制的精简工件完成17/17合同验证（1份cost profile、9份run manifest、
5份evaluation和两份窗口报告），并重算105条成本样本、四组净节省
公式及窗口对齐，结论`NO-BLOCK`。精简副本有意不含大decision trace和canonical
access/oracle，故不能在本地再次source-first；逐行校验以云端清理前输出和保留SHA为证。

bounded相对full连续命中`+5.7064 pp`且选择elapsed少约`59.000 s`；48,746个共同决策中
48,195个victim不同。这只说明本次prefix-chain跨模式诊断中bounded的命中和选择elapsed
均优于full。bounded Belady相对v2的continuous观测差为`+1.0734 pp`，不是硬上界；
可证明的ordinary命中上界差为`22,240 tokens / 1.1312 pp`。

成本profile含SSD动作，但当前净节省公式只使用recompute P50、CPU load P50和策略选择区间
elapsed；2个SSD load样本不足以声明稳定SSD性能。本轮没有current-SAVER native snapshot、
heldout、vLLM策略A/B、TTFT/E2E、吞吐、goodput、有效上下文或最终矩阵。

完整报告：
[`docs/analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md`](../../docs/analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。
工件根：`/root/autodl-tmp/arc-policy-calibration-02831a5/`。window analysis/summary SHA为
`0c926113...a0b32`和`43c9ee43...c3bec`。

### 空间收口与当前唯一任务

窗口报告和文件SHA闭合后，精确删除五份可再生decision JSONL及临时成本trace，约释放
`13.97 GB`；保留canonical access/oracle、原生raw成本事件、profile/provenance、run
manifest、evaluation、窗口报告和日志。工件根由约`14 GB`降至`46 MB`，数据盘可用空间由
约`28 GB`升至`41 GB`。结束时没有活动policy replay、vLLM或GPU计算进程。

当前唯一任务恢复为冻结证据并等待明确新任务。v2 bounded不追加seed/rate、heldout或原生
A/B；下一结构候选必须先在相同calibration上同时超过LRU的连续命中和估算净节省。未经新的
明确Go，不改生产默认策略，不运行goodput、容量搜索、完整消融或最终矩阵。
