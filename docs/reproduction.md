# 复现说明

## 环境

```bash
conda activate proj21-vllm
# Python 3.12, vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11/CUDA 13
```

**开发环境**：WSL2, NVIDIA GeForce RTX 4060 Laptop GPU 8GB

**正式验证环境**：AutoDL原生Linux动态实例。能力下限为RTX4090级别、GPU显存不少于24GiB、系统内存不少于90GiB；实际可能使用5090或其他更高配置，不预设GPU型号、SSD、驱动和CUDA版本。每次运行必须把实际环境写入独立工件。

正式运行开始前至少记录：

```bash
uname -a
lscpu
free -h
lsblk -o NAME,MODEL,SIZE,ROTA,TYPE,MOUNTPOINTS
df -hT
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
python -c "import torch, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)"
```

上述输出、LMCache版本、模型ID/revision、Git commit和完整命令必须进入run-scoped目录。benchmark的上下文、并发、`gpu_memory_utilization`和压力点应根据当次实际可用KV容量重新校准。

## 测试

```bash
# 快速主路径：排除冻结legacy和需要原生MLT/CUDA工具链的模块
python -m pytest tests/test_saver -q \
  -m "not offline_algorithm and not native_toolchain and not gpu"

# 完整单元回归（合并前权威集合）
python -m pytest tests/test_saver -q

# 原生工具链准备检查；GPU子集只在匹配的CUDA环境运行
python -m pytest tests/test_saver -q -m "native_toolchain and not gpu"
python -m pytest tests/test_saver -q -m gpu
```

`offline_algorithm`只标注尚未接入服务路径的离线压缩/质量算法，不会从默认完整集合中跳过；
`native_toolchain`标注可选C++/MLT工具链，`gpu`标注实际分配CUDA tensor的测试。分类采用
`tests/conftest.py`中的显式路径表，新文件不会因名称相似被静默归类。若只运行快速集合，
报告必须写明未覆盖legacy、native toolchain和GPU子集，不能宣称完整回归通过。

策略层只能通过`docs/policy-contract.md`定义的接口请求store/load/backing/eviction。`multi_round`用于验证真实信号和在线反馈是否执行，不自动构成收益结论。原生功能运行后检查`single_result.json`的`saver.policy_decisions`、`policy_feedback`、`policy_weight_updates`和`policy_feature_summary`；未知信号应显示为unavailable，而不是伪造0。

SSD提供默认关闭、单次触发的功能故障hook：`--saver-ssd-fault-mode enospc_before_write|error_after_publish|cancel_before_load_commit`。它们分别验证写前容量失败、payload原子发布后索引提交前故障、staged load写入CPU前取消。每种模式必须使用新的run/SSD目录单独运行并检查raw JSONL中的failure code、正命中未增加、目标CPU块未被部分修改及restart reconcile；禁止带入正常性能或正式收益配置。

## WSL2 与 AutoDL 命令差异

```bash
# WSL2 本机开发
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B

# AutoDL / 原生 Ubuntu
nvidia-smi
export HF_ENDPOINT=https://hf-mirror.com
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload --model Qwen/Qwen3-4B
```

旧`SAVER_LOAD_VERIFY=1`曾参与已经退休的legacy scheduler补丁；当前活跃代码不再安装该补丁。
该变量只保留为历史命令兼容和功能配置标签，不能强制主`SAVEROffloadingSpec`发生回填，也
不能证明真实命中。主路径三级功能运行必须添加`--require-offload-roundtrip`，MLT双向功能
运行必须添加`--require-mlt-roundtrip`；runner会在结果落盘后按GPU→CPU、SSD写读、
SSD→CPU、CPU→GPU、external token和exact物理事件失败关门。正式性能矩阵不得使用这两个
硬门禁替代重复实验和基线比较。

恢复正确性使用等价执行路径：`prefix_reuse`、`tier_stress`和`multi_round`
会在冷态warmup后立即增加一次GPU驻留的`reference`重放，再施加压力并与
external recovery逐字比较。冷态完整prefill与“缓存完整块+重算开放tail”可能
因GPU kernel分段产生微小数值差异，长解码后放大为不同文本；这种差异在vLLM
原生`CPUOffloadingSpec`中同样存在，不能单独归因于SAVER payload损坏。结果同时
保留`cold_warmup_hash`、`reference_hash`和`reference_cached_tokens`，功能门禁要求
reference真实命中GPU APC；结果还记录`recovery_cached_tokens`，用于判断非SAVER
诊断基线是外部恢复还是冷态重算。诊断vLLM共享生命周期时使用
`--connector-mode vllm-cpu-offload`，它不是竞品性能基线。

当锁定 trace 的同 prompt 摘要在 APC 或原生 CPU offload 路径出现差异时，可用
`--trace-pair-diagnostic`做最小归因。默认`cross-boundary`模式重放两个按
`first/repeat`顺序给出的 exact pair；它比较完整 cold prefill 与 APC 命中后重算开放 tail，
只能报告数值路径敏感性，不能判定 payload、APC 或 SAVER 正确性。服务会回显并核对
`x-request-id`，同时保存原始 SSE bytes、prompt/output SHA256、输入/输出 token 数和
APC cache 边界。输出目录必须是新的空 run-scoped 目录，诊断发现差异时也会保留
`run_status.json`和`MANIFEST.sha256`：

```bash
python src/runtime/saver_bench.py --trace-pair-diagnostic \
  --connector-mode apc --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot --served-model-name qwen3-4b \
  --diagnostic-trace-path tmp/formal-mixed-80/requests.jsonl \
  --diagnostic-request-ids trace-00020 trace-00021 trace-00052 trace-00053 \
  --context-len 2048 --output-len 32 --max-model-len 2336 \
  --gpu-memory-utilization 0.4 --max-num-seqs 1 --port 19821 \
  --output-dir tmp/apc-trace-pair-$(date +%Y%m%d-%H%M%S)
```

该入口不是吞吐或性能 benchmark，不能代替`functional_evidence_gate`，也不能据此将
APC 现象归因于 SAVER payload；应以相同 pair 的`native`独立服务作为对照。只有
`--trace-pair-diagnostic-mode same-boundary`的`primer -> reference -> candidate`三段重放，
且 reference/candidate 具有相同的正 APC cache 边界并严格输出一致时，才构成 APC
同边界正确性诊断。SAVER 的权威功能正确性仍是 GPU APC reference 与 external recovery
之间的同逻辑边界对照。
只有在架构审查后定位 attention backend 时，才可在两种 connector 的同一 pair 命令都追加
`--diagnostic-attention-backend TRITON_ATTN`，并从`server.log`确认实际 backend。它仅用于
区分数值执行路径，不能设为默认或报告为修复/性能收益。

2026-07-13 证据更正：旧 `audit-remediation-wsl-verified` 工件虽然报告 `--model Qwen/Qwen3-1.7B`，但 WSL wrapper 当时没有收到显式 `--model` 参数，EngineCore 实际加载默认 Qwen3-0.6B。其“1.7B、18/18”标签失效，不得继续作为模型级证据引用。

修复runner并切换到原生OffloadingSpec主路径后，提交`a6ed2eb`的干净WSL三级压力位于`tmp/saver-offload-tier-a6ed2eb/`。实际加载Qwen3-1.7B，40/40请求、`exact_match=true`、429个完整block GPU→CPU并CPU→SSD、8个block SSD→CPU并CPU→GPU、128个external hit tokens；SSD读14,680,064 bytes、写787,218,432 bytes，`metrics_git_dirty=false`。WSL effective transfer engine为`wsl-safe-copy`，不是MLT性能证据；该结果只作为开发功能门禁，正式结果必须在原生Linux重跑。

2026-07-14 clean P0 证据更正：三运行门禁已完成，run2共复用run1的112个key，其中94个在本轮首次新物理store前完成；事件、索引和文件集合一致。run3目标key发生`checksum_mismatch`并进入quarantine，随后正确重算并以有效checksum重新发布，因此安全终态是“隔离旧payload后有效自愈”，不是目标key永久缺席。脚本现会分别记录总复用/首次store前复用，并要求腐化key最终缺席或指向可重新解码、key/geometry/checksum一致的有效文件。

## 真实vLLM测试

Qwen3-4B是正式矩阵的默认候选，8GB显存的WSL开发机使用Qwen3-1.7B功能门禁。模型选择和最大上下文必须以当次AutoDL实例的实际可用KV容量预检为准；历史上更大模型曾因vLLM V1额外开销导致KV cache无法初始化，但该结果不能直接外推到更高配置实例。

模型不是硬编码。`--model`是逻辑模型ID，用于结果记录和OpenAI API请求；`--model-path`是vLLM实际加载位置，可以是HuggingFace模型ID、本地snapshot目录或自定义模型目录。默认不传`--model-path`，此时直接加载`--model`。

```bash
# smoke (快速正确性)
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload --model Qwen/Qwen3-4B

# 将单配置的指标、样本和single_result.json写入指定目录
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload \
  --output-dir tmp/saver_bench/smoke-$(date +%Y%m%d-%H%M%S)

# 使用本地模型目录
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /root/autodl-tmp/models/Qwen3-4B

# LMCache基线
python src/runtime/saver_bench.py --smoke --connector-mode lmcache-cpu --model Qwen/Qwen3-4B

# vLLM原生CPU offload诊断基线（隔离SAVER spec/manager）
python src/runtime/saver_bench.py --connector-mode vllm-cpu-offload \
  --workload tier_stress --output-len 128 --lmcache-cpu-gb 0.25

# 决赛诊断矩阵（不直接产生正式吞吐增幅）
# 正式四项指标入口；最终矩阵在开发就绪评审通过前冻结
python experiments/run_competition_metrics.py --help
```

旧`--expansion-sweep`已退役：逐级增大单请求`max_model_len`主要测到vLLM活跃请求
GPU容量约束，既昂贵，也不代表外部KV工作集扩展。四项比赛核心指标统一由
`experiments/run_competition_metrics.py`生成。

矩阵运行可在`configs/benchmark.yaml`中配置：

```yaml
model: Qwen/Qwen3-4B
# model_path: /root/autodl-tmp/models/Qwen3-4B
# model_paths:
#   "Qwen/Qwen3-4B": /root/autodl-tmp/models/Qwen3-4B
```

本地目录含HuggingFace`config.json`时，benchmark优先使用实际加载revision的
`num_hidden_layers`、`num_key_value_heads`、显式`head_dim`和dtype推导KV几何；
`model_params`和内置表只是不具备本地配置时的估算fallback，不能覆盖实际模型结构。若本地
权重文件大小不可得，可由`model_params.model_mib`补充权重估计，但几何仍以本地配置为准。
无法确定几何时直接失败，不再套用其他模型参数生成看似正常的错误结果。容量型工件应记录
几何和权重大小来源；只有估算值时不能据此形成正式容量结论。

## Qwen3-4B 压力调校

`configs/benchmark.yaml`中的`gpu_memory_utilization`只是候选起点，不能当作跨设备容量表。每次正式运行应先从server启动日志记录`num_gpu_blocks`和maximum concurrency，再用小规模sweep选择压力点：

| 目标 | 接受条件 |
|------|----------|
| 正确性基线 | 服务稳定启动，所有请求完成且`exact_match=true` |
| GPU→CPU | GPU接近目标占用，并且SAVER的CPU save/load物理计数均非零 |
| CPU→SSD | 在显式CPU容量限制下，SSD写入、SSD恢复和最终回填物理计数均非零 |
| GPU-only工作集边界 | 固定单请求长度，以APC为基线搜索仍可物理复用的最大唯一prompt工作集 |

参数调整及其理由必须写入该次run artifact。更换GPU、模型、驱动、vLLM版本或并发后重新预检，不能沿用历史KV token数和上下文上限。

跨connector比较必须给各模式传相同的`--workload-gpu-blocks`。该值取同环境、
同模型、同GPU利用率下SAVER功能门禁记录的`config.num_gpu_blocks`；不能让每个
connector按各自启动后block数生成不同数量的filler。正式编排器缺少该参数时会
拒绝运行。单请求`max_model_len`只保证活跃请求可执行，不再用它计算
context-extension；HTTP 400或启动容量检查失败必须归为配置/活跃容量错误。

## 四项核心指标

### 指标合同

| 指标 | 正式定义 | 无效条件 |
|---|---|---|
| KV缓存命中率 | 物理命中token / 本次测量prompt token；SAVER只取成功CPU→GPU token | TTFT反推、分子大于分母、请求错误、来源不明 |
| 平均访问延迟 | cold/recovery TTFT与E2E；四级迁移成功batch的mean/p50/p95/p99 | 无样本写0、混入pressure请求、只报策略EWMA |
| 有效上下文扩展 | 固定单请求长度下整个循环工作集均可物理复用的最大token / APC同口径上限 | 单请求OOM sweep、只恢复一个热点、重算冒充命中、未确认或右删失边界 |
| 吞吐率提升 | SLO约束下SAVER最大可持续goodput相对配对基线的增幅 | 单次绝对tok/s、不同trace、错误请求、无物理恢复 |

单配置`throughput_ratio`和`context_extension_factor`正常情况下为`null`。前者只有
配对基线才能计算；后者只由容量边界编排器写入。SAVER的run-scoped物理事件无法
可靠归属到某个HTTP请求，因此`cache_hit_rate_warm`为`null`，保留可审计的总体分子、
分母和source。

当前固定的LMCache版本在worker内部Prometheus registry暴露物理`num_hit_tokens`和
retrieve latency，但vLLM主`/metrics`不会自动汇聚。runner通过LMCache公开配置启用
仅监听`127.0.0.1`的内部只读metrics API。scheduler和worker可能共享collector，也可能
分别更新lookup/retrieve字段，因此runner对每个累计字段取两端口最大值后计算workload
前后差值，绝不把两个端口相加；lookup token
和vLLM APC token分别保留，不能冒充物理retrieve。正式LMCache
门禁要求physical hit和retrieve count均非零；可用计数器测得的0%与接口不可用N/A
是两种不同结果。LMCache 0.4.7的Prometheus logger每10秒发布一次，功能runner在
workload后最多轮询12秒，正式LMCache point至少等待11秒；立即抓取的0不能作为结论。

### 正式编排器

先为四个模式各准备当前clean commit的功能资格结果。资格workload和tier容量允许按
系统语义定点校准：SAVER必须通过`functional_evidence_gate`并包含SSD load和
CPU→GPU延迟，LMCache必须有physical retrieve，APC必须有cached token，native必须
显式关闭APC且cached token为0。资格结果的延迟和吞吐不能相互比较；正式公平性由
下述编排器对所有模式统一模型、GPU预算、CPU预算、trace、到达率和SLO保证。决赛正式
长trace使用v2合同，先在目标原生Linux环境物化、冻结并审阅：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /actual/model/snapshot \
  --output-dir tmp/formal-adaptive-v2 \
  --trace-version v2 \
  --context-len 2048 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile poisson --seed 42
```

v2固定480条请求：6场景×5阶段×16角色。确认`manifest.json`使用v2 schema、
`coverage.contract=formal-adaptive-v2`、每个cell角色完整、A→B→A回访、租户隔离、
`arrival_profile`身份和offset SHA256均通过，再运行。manifest的去重`prefix_catalog`必须保留；
正式runner以行级`prefix_sha256`和catalog原文复核共享prefix，而非信任可篡改的group标签：

生成器实现版本6先把每条完整prompt拟合到目标token数，再对同一`prefix_group`的全部最终
prompt token-ID求LCP。每组最终`prefix_tokens`取声明prefix上限与实际LCP长度的较小值，
`suffix_tokens`补足到`prompt_tokens`。prefix catalog必须保存`reported_prefix_tokens`、
`prompt_lcp_tokens`和`prompt_lcp_token_ids_sha256`；禁止分别tokenize prefix/suffix后直接相加，
也不能只靠“prompt字符串以prefix文本开头”证明可共享token前缀。

2026-07-22在WSL使用本地tokenizer完成过一次真实离线物化，命令为：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path Qwen/Qwen3-1.7B \
  --output-dir tmp/formal-adaptive-v2-wsl-20260722 \
  --trace-version v2 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile high_burst --seed 42
```

以上命令在已经激活的`proj21-vllm`环境执行。工件为
`tmp/formal-adaptive-v2-wsl-20260722/requests.jsonl`和同目录`manifest.json`：480请求，每条
4096 prompt tokens，覆盖6场景×5阶段×16角色，`generator_version=6`，
`coverage.contract=formal-adaptive-v2`，trace SHA256为
`47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`，
`arrival_profile.id=high_burst`，`arrival_profile.offsets_sha256`为
`9c293126a9a0681ab164baac81052316488682ebcc2564f4d87804d04659d309`。
其中280条的prefix/suffix为3968/128，200条为3967/129；共144个prefix group，8个边界敏感
group报告3967。使用同一`--model-path`的runtime tokenizer复核结果为`verified=true`，实际
group LCP最小3967、最大4096。
这只证明离线内容、token边界、coverage和身份可物化，不是服务回放、原生Linux或性能证据。
`low_pressure`、`poisson`和`high_burst`必须分别生成独立目录和manifest；一个manifest只绑定
一个profile，不能把三种profile写成同一工件中的运行时选项。

```bash
python experiments/run_competition_metrics.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --served-model-name qwen3-4b \
  --output-root tmp/competition-metrics-$(date +%Y%m%d-%H%M%S) \
  --gate-result saver-offload=/path/saver/single_result.json \
  --gate-result lmcache-cpu=/path/lmcache/single_result.json \
  --gate-result apc=/path/apc/single_result.json \
  --gate-result native=/path/native/single_result.json \
  --workload-scenario mixed \
  --trace-path tmp/formal-adaptive-v2/requests.jsonl \
  --context-len 2048 --output-len 32 \
  --ttft-slo-ms 1000 --e2e-slo-ms 5000
```

提供`--trace-path`时，runner默认从实际JSONL行数推断`--num-prompts`；若仍显式传入，两者不等
立即失败。没有外部trace时才使用兼容默认值80。这样v1/v2或以后冻结的新trace不会因遗留默认
长度被静默截断，也不能通过只回放部分请求绕过coverage。

正式v2入口还会用当次`--model-path`加载runtime tokenizer。tokenizer identity必须与manifest
完全一致；随后重新核对全部prompt token数、每组token-ID LCP、reported prefix上限和catalog
中的LCP长度/SHA，结果写入最终报告`token_lcp_verification`。只有`verified=true`才允许继续；
`coverage.contract`等结构检查通过不能替代runtime tokenizer复核。复核后runner再次读取
manifest并比较完整JSON对象；任何字段变化都停止，不能只凭trace SHA相同继续运行。

吞吐阶段先用本地tokenizer物化版本化JSONL trace和manifest，再由
`experiments/replay_adaptive_trace.py`按已物化arrival offset异步发送请求；RPS搜索只对完整
offset序列做统一缩放，不重新采样到达过程。replayer通过`X-Request-Id`发送和核对请求身份，
保存请求/响应ID、逐请求TTFT/E2E、输出、token usage、实际dispatch offset、scaled-offset
SHA256和最大dispatch lag。正式point缺少`arrival_replay_evidence`、trace SHA、响应ID回显或
offset身份时直接失败。官方`vllm bench serve`仍可用于无版本trace的兼容诊断，但不再承担
正式v2精确回放。

runner会根据manifest rate和本point实际offered RPS独立重算scale及完整offset SHA，并要求
replayer报告的rate/scale/SHA完全一致；实际最大dispatch lag还必须不超过
`--max-dispatch-lag-ms`。字段伪造、rate错配、SHA错配或lag越界均使point失败。

v2覆盖RAG、多轮对话、Agent工具调用、代码扫描、多租户和冷热迁移，阶段为
`cold_start/learn/shift/adapt/recall`；角色覆盖exact repeat、同prefix不同tail、热/温/竞争
prefix、一次性冷噪声和控制请求。每个场景形成A→B→A，`recall`用于观察旧热集回访。
`low_pressure`、`poisson`、`high_burst`三种arrival profile都是被manifest固定的独立正式
负载，不可根据结果选择性只报告某一种。v1的80请求mixed继续用于历史兼容；8至16请求只允许
`--diagnostic`，仅检查loader、数组、资源和策略关联，不产生goodput或性能结论。

在正式策略收益实验前，可以先运行同SAVER数据面的在线策略/LRU配对连通性门禁：

```bash
python experiments/run_competition_metrics.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --served-model-name qwen3-4b \
  --output-root tmp/saver-policy-pair-connectivity \
  --phase throughput \
  --connectivity-only \
  --saver-policy-pair \
  --modes saver-offload \
  --trace-path /path/to/locked-v2-low-pressure/requests.jsonl \
  --context-len 2048 --output-len 32 \
  --num-warmups 0 \
  --max-concurrency 16 --max-dispatch-lag-ms 250
```

该入口固定执行在线策略和`policy_mode=lru`两个隔离point，要求同一clean commit、trace、
资源、arrival、SLO、SAVER数据面和除策略selector外一致的命令合同；到达率来自锁定trace
manifest，不能用未定义的运行时参数覆盖。结果标记为`performance_claim_eligible=false`。
本次原生工件中LRU的Ghost/在线权重更新事件为0且两点都观察到物理恢复，但当前connectivity
入口不把这两项作为`passed`硬门禁；正式配对前必须由结果审计再次拒绝LRU学习事件和无物理
恢复点。该入口不执行RPS边界搜索，不能用于吞吐增幅、策略收益或比赛图表。首点失败时第二点
仍执行并保留工件，便于区分公共数据面失败和策略特有失败。

正式point使用显式TTFT/E2E SLO，先指数扩大RPS再二分搜索，最终边界重复两次。每个point
必须具有完整逐请求result、精确到达回放、锁定trace/request ID绑定、零请求错误、输入输出长度一致和
同窗口进程树资源采样；任一缺失均失败。cold/full-prefill 与 cached/open-tail、以及不同
RPS/动态batch的跨模式摘要差异只记录为`numerical_path_diagnostic`，不否决性能点；相同
缓存边界的严格输出一致性继续由功能和容量门禁负责。最后一个请求完成后立即封口性能和资源窗口，
LMCache等为发布遥测而等待的settle在窗口外执行。跨模式仍按request ID检查集合完整性并保留
摘要差异。SAVER性能点必须出现physical
external-hit token，并同时存在本轮真实GPU→CPU
保存或SSD promotion；restart专项允许复用上一服务已发布的payload，不强制本轮重复保存。
`point_result.json.saver_physical_reuse`进一步记录`reuse_tier`和
`ssd_roundtrip_exercised`。adaptive准入在CPU足以容纳有价值工作集时可以不触发SSD，
这种点只证明CPU外部复用性能，不能写成三级性能；严格三级资格仍由独立
`functional_evidence_gate`证明。若要比较三级goodput，必须另设CPU容量确实不足且
demote/promote均非零的同trace、同资源测点，不能强迫每个中等上下文点为制造SSD事件
承担不必要I/O。容量阶段使用`working_set_reuse`固定单请求长度，对每个唯一前缀依次执行
cold和紧邻的GPU APC reference，随后循环测量整个工作集；每个测量回放请求都必须达到
`--capacity-hit-fraction`（默认95%）的API physical cached-token覆盖率，reference和
recovery的cached-token边界必须逐请求相等，且全部输出逐一exact。SAVER/LMCache另存
external来源证据。探索点只跑一次，最终边界重复三次。若搜索上限仍通过，结果只能作为容量下界，
`effective_context_tokens`和扩展倍数保持N/A，不能把`--max-fillers`当作真实上限。
正式报告在`competition_metrics.json`中同时保存原始门禁、全部point以及顶层`scorecard`。
scorecard按四个mode直接给出`kv_cache_hit_rate`、`average_access_latency`、
`effective_context_extension_factor`、`throughput_improvement`和`system_overhead`；每项都有
`value/unit/source/valid/unavailable_reason`，不能让读者从原始JSON自行推算。缺少配对边界、
物理counter或非右删失容量边界时值保持N/A，不能用0或历史结果补齐。

KV物理命中counter还必须属于该mode的内置source白名单。未知字符串、用户提供的估算值、把
APC cached tokens借给SAVER/LMCache，或多个确认point使用不一致来源时，scorecard必须拒绝并
写N/A。qualification gate只有在runner完成校验并标记`verified=true`后才能作为无正式边界时
的降级证据；source标签本身不是证据。

导入qualification gate时还要逐mode对账统一字段与原始物理counter：SAVER的
`cache_hit_tokens`必须等于`external_cache_hit_tokens`和SAVER聚合的`external_hit_tokens`；
LMCache必须等于external counter和实际retrieved tokens；APC必须等于API cached tokens；
native三者都必须为0。`cache_hit_rate`必须严格等于`cache_hit_tokens / cache_eligible_tokens`。
全部counter必须是有限非负整数，eligible必须为正，hit不得超过eligible；rate和cold/warm
TTFT必须是有限数，rate还必须位于`[0, 1]`。NaN、正负Inf、负数、非整数token、越界hit或
任一token/rate不一致都拒绝整个gate。SAVER的`ssd_load_complete`和`cpu_to_gpu_complete`
latency count、LMCache `retrieve_count`必须是正整数；APC的external hit counter必须为0。
不能只因`cache_hit_valid=true`而接受。

每个正式point还生成reuse ledger：逐请求记录expected reuse class和eligible input tokens。
APC只有在响应返回与request ID严格对齐的`cached_tokens`数组时才能逐请求归属；SAVER和当前
LMCache接口只提供run级物理token时，分子可以作为同trace聚合命中率，但
`per_request_physical_attribution_available=false`。分子、分母、source或请求集合不兼容时
整项判无效，不从TTFT反推。

资源开销与workload使用相同计时窗口。CPU报告core-seconds、raw/配额归一利用率、
p50/p95、饱和比例和RSS；GPU报告进程树显存及NVML可用时的进程级SM utilization；同时
保留process I/O、采样器自身duty、每请求成本、四段物理迁移量和窗口内SSD backing key
复用率。无法采集写`N/A`。backing复用率在workload结束时右删失，只表示“本窗口写后又读”，
不能解释为长期价值。结果按cold_start/learn/shift/adapt分阶段，报告shift后的SLO恢复滞后；
当前connector不能逐请求区分physical external miss/recompute token，因此对应字段保持`N/A`。

默认按`--mode-order-seed`确定性打乱模式执行顺序。至少使用三个不同order seed重复最终场景；
不能靠调整trace内容、connector顺序或只选某个场景制造有利对照。报告只给收益/成本向量和
Pareto关系，不产生单一总冠军分数。

`--diagnostic`只用于调试编排器，会跳过功能资格结果要求，不能产生正式结论。

正式编排器默认使用`--saver-persistence-mode run`，把整个server runtime和SAVER测点SSD root限定在该point目录，避免把逐文件强持久化成本静默混入默认数据面性能，也防止边界搜索向全局`tmp/saver_runtime`累计payload。只有专项测量跨服务持久化代价时才传`--saver-persistence-mode restart`；正式报告必须保留该配置。SAVER point启动前会校验所在文件系统至少能容纳配置的SSD容量和少量工件余量。服务完全退出后删除可重建的
多GiB payload，并写入`ssd_payload_cleanup.json`；`single_result.json`、point摘要、
raw metrics和日志继续保留。只有故障复盘确实需要payload时才显式传
`--retain-point-ssd`，不能让边界搜索把云盘逐点填满。

vLLM shared offload region还会在`/dev/shm`创建多GiB mmap。runner终止服务前从该
进程树打开文件和本run `server.log`的`Created mmap file`记录提取精确路径，进程组
退出后仅删除这些新建对象，并在server runtime写`shared_mmap_cleanup.json`。禁止用
通配符清空`/dev/shm`；marker缺失、存在errors或free space持续下降时不得继续矩阵。

`saver_bench.py`的run-scoped路径默认使用`--saver-backing-mode deferred`、`--saver-store-admission-mode adaptive`和`--metrics-mode summary`。adaptive首轮只接纳16个逻辑block的probation窗口，之后每增加一个真实owner只扩展一个等长窗口；SSD backing还需要真实CPU reuse或正的请求级成本收益。可用`--saver-store-probation-tokens`覆盖每个owner的增长窗口，用`--saver-backing-max-active-requests`和`--saver-backing-max-inflight-jobs`控制后台预算。显式`--saver-ssd-root`默认切换为`eager/all/diagnostic`；`--require-offload-roundtrip`或`--require-mlt-roundtrip`也强制`all`，确保功能门禁不会因少写而失真。正式报告必须保留实际模式和预算；`metrics-mode=off`没有物理事件，不能用于功能门禁或比赛指标。

长prefix中由probation位置预算确定的重复拒绝会压缩为带`decision_count`的批量
`policy_decision`和`admission`事件。检查策略动作、接受/拒绝数和phase统计时使用聚合后的逻辑
计数；评估telemetry开销时同时报告原始事件行数/字节数，不能混淆两种口径。

run-scoped SSD使用预分配定长slot slab、内存catalog和CRC32降低逐block文件/索引事务及
大块KV双向校验的CPU开销；restart模式继续使用独立不可变文件、SQLite索引和BLAKE2b-128。
两者的算法和物理语义写入namespace，不能混用；两种模式的corruption
门禁都必须验证损坏块被拒绝、目标CPU块不发生部分修改，不能因为run模式较快而跳过
checksum或staged load。

不要把store和load笼统写成同一种job原子性。run store只有全部条带成功后才发布该job的
catalog；restart store按完整key独立原子发布，一个批次允许部分key失败，且
`completed_key_ids`只能包含已经完成rename/index/catalog发布的key。run和restart load则都在
job级staging中完成校验，任一key失败都不修改CPU目标。普通观测链可以保留部分store批次中
已真实发布key的后续load/GPU complete因果，但严格功能资格要求SSD store/load failure count
都为0，不能拿部分成功批次通过门禁。

并发store门禁必须覆盖同一批次同时含existing、其他job的pending和new key：pending不得重复
物理写，new仍应完成；背压只影响new，不能覆盖pending owner的inflight/resident终态。run还
要注入staging分配失败并核对read bytes、job和active refs归零；在活动load期间移除catalog项
时，slot必须retire到最后一个引用释放后才能复用。restart取消应保留仍有效payload且
`quarantined=false`，真实checksum/身份故障才进入quarantine。

冷层容量也必须按当次工作集校准。2026-07-15的Qwen3-4B长输出门禁中，1 GiB SSD
在约1.14 GB写入后淘汰目标并使恢复门禁失败，2 GiB在相同参数下完成三级恢复；这
只是该次配置的上下界证据，不是可硬编码到其他模型或设备的容量表。

并发恢复还必须检查CPU primary容量。若多个请求待恢复prefix的总block数超过CPU池，
vLLM tiering可能在prefix ready前反复promotion/eviction。当前SAVER在scheduler step末尾对
待恢复prefix做联合CPU预留：已有ready块先临时pin，SSD缺失块一次批量分配。相同key的并发
请求加入同一promotion flight，不重复物理读取；请求取消只撤销自己的consumer，最后一个
consumer离开才取消底层job，迟到完成不得重新发布。多个owner只有在owner数、SSD read job
和活跃prefix联合CPU block并集三项预算同时满足时才可并行；长期等不到额度或进展时
fail-open重算。单group、`block_size_factor=1`时，超出联合预留的长prefix可只恢复从起点
开始的最大完整逻辑前缀并重算尾部；其他几何仍整请求fail-open。

reserve前必须对完整选中prefix按`primary → active promotion flight → secondary tier`重新分类，
不能继续使用scan早期快照。测试应覆盖同一step中前一owner使后一个请求的ready key被驱逐：
该key必须重新进入secondary load。任何key重分类后为真miss时，整个请求以
`source_missing_after_revalidation` fail-open，不能只恢复其余块。

相关配置为`--promotion-max-owners`、`--promotion-reserve-ratio`、
`--promotion-queue-hard-timeout-s`、`--promotion-queue-safety-factor`和
`--promotion-max-waiters`，默认分别为2、1.0、1.0秒、2.0和64。后三项queue控制必须
显式进入runner命令、服务`extra_config`和结果config；不得用
`promotion_stall_timeout_s`代替reserve前等待预算，后者只用于已reserve后的I/O无进展
watchdog。
报告应保存`store_prefix_admission`、`promotion_queue_entered`、`promotion_plan_reserved/released`、
`promotion_assembly_unpinned`、`promotion_reservation_wait`和`promotion_fallback`原因分布，并核对每个计划的request ID、prefix、missing、
pinned、owner/CPU reserve limit、成本估计、预算、queue位置和queue/plan耗时。wait reason
transition只用于诊断；queue latency分布每个请求只能由首次`reserved`或reserve前
`fallback`终态贡献一次，已reserve后的I/O fallback须单独统计，不能重复加权queue p95。
`ssd_store_complete`/`ssd_load_complete`只用
`origin`区分前台store、deferred backing与promotion load，不能把异步完成强行归到HTTP请求。
若SSD promotion显著多于CPU→GPU blocks，或物理恢复为0，
仍应按组装抖动/纯重算测点判为无效，不能把runner完成冒充三级收益。

`--require-offload-roundtrip`还必须通过`ssd_gpu_load_completed_blocks>0`和
`same_key_three_tier_roundtrip>0`。聚合器按timestamp排序完成事件，并以物理key求交：同run
资格必须存在`ssd_store_complete → ssd_load_complete → promotion_gpu_load_completed`；跨重启
复用至少要有`ssd_load_complete → promotion_gpu_load_completed`。`promotion_gpu_load_prepared`
只用于诊断引用准备，不能替代成功`complete_load`。缺完成事件或same-key链路都不能宣称
GPU→CPU→SSD→CPU→GPU因果闭环；性能/容量报告只能写
`reuse_tier=cpu_or_ssd_unattributed`。

严格门禁还要求`ssd_store_failures=0`和`ssd_load_failures=0`。普通键级血缘允许从失败批次的
`completed_key_ids`中识别真实已发布key，但这只用于诊断/观测，不能降低功能资格的零失败要求。

run duplicate门禁还应在另一个写job占满队列时重提已resident key：结果必须成功、列入
`skipped_existing_key_ids`，且`failure_code`为空、`resource_skipped_key_ids`为空。若出现
`write_backpressure`，说明无I/O的duplicate被错误耦合到无关队列状态。

比较策略层时，`--ablation lru`必须显示`policy_mode=lru`。该模式与SAVER共享相同数据层、
准入和deferred/urgent backing合同，但不运行Ghost/FTRL或详细feature训练；若LRU仍出现学习
feedback、权重更新，或提前逐出未完成backing的块，该point不具备公平性。不能通过关闭SSD、
改变CPU池或切换持久性模式来制造“纯LRU”优势。`policy_mode=arc`当前只能配eager backing；
`arc + deferred`应在启动时明确失败，不能用于对照。

`saver_bench.py`会从首阶段`cached_tokens=0`的真实cold请求计算TTFT/token中位数，并通过
`kv_transfer_params`把`cost_us + token_count + source`传给同一功能workload的后续请求；
该画像只服务本次门禁，不能因为命令行`context_len`相同就外推。`tier_stress`的target可能
远短于压力filler，例如4096配置实际只有139-token target，绝不能把它当成4096重算成本。

正式goodput由`run_competition_metrics.py`先启动隔离的`native`服务，显式关闭APC，使用与
正式trace相同的prefix/suffix长度，以单并发、低到达率顺序执行默认5个cold prefill；只有
全部完成、实际input tokens覆盖待复用prefix且commit/dirty满足正式门禁时，才取TTFT/token
中位数并生成`native_no_apc_same_context_median`画像。最少样本数为3；诊断可显式传既有
实测值，但正式运行拒绝手填成本。scheduler按实际候选prefix tokens缩放recompute成本，
SSD store/load成本只采成功job并归一为每物理block EWMA，再按本次全部KV group物理块
数在请求级聚合比较。缺画像或首次成功I/O前保持`None`；成本未知只允许已有真实CPU reuse
的有界backing探索，不得填0或因第二次lookup就全量写SSD。

## Workload类型

| workload | 说明 |
|----------|------|
| prefix_reuse | 基础正确性（warmup→GPU reference→fill→recovery） |
| working_set_reuse | 容量边界（唯一前缀集合冷填充→预热回放→全量测量回放） |
| tier_stress | 三级全链路（warmup→GPU reference→三级压力→recovery） |
| multi_round | GPU reference后进行5轮学习（Ghost+FTRL累积反馈） |
| prefix_fork | 分叉模式（保护共享前缀） |
| recency_trap | LRU陷阱（Ghost+FTRL碾压LRU） |
| hot_prefix_then_noise | 热点+噪声混合 |
| anchor_loop | 重复热点锚定 |
| prefix_bomb | 大量不同前缀轰炸 |

## 环境注意事项

- **AutoDL 网络限制**：`AutoTokenizer.from_pretrained`必须加`local_files_only=True`，否则可能因访问huggingface.co阻塞。`saver_workload.py`已加本地优先、超时和fallback。
- **HF_ENDPOINT**：`_start_server` 已自动设置 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像），server 子进程可正常访问。
- **进程清理**：runner 只终止自己登记的PID/创建时间/进程组，不再全局扫描`vllm.entrypoints`或`/dev/nvidia*`。启动失败时先检查`tmp/saver_owned_servers.json`和端口，不要在共享机器直接`fuser -k /dev/nvidia*`。
- **run隔离**：每次服务使用独立runtime目录、metrics路径和`run_id`；进程分片JSONL只追加本run事件，汇总器拒绝读取其他run的数据，最终结果和manifest仍原子发布。
- **LMCache 验证**：LMCache 0.4.7 在 CUDA 13.0 + driver 580 上 **完全正常**。`lmcache-cpu` smoke (22/22) + multi_round (106/106) 均通过。
- **主路径**：`saver-offload`使用vLLM canonical `SharedOffloadRegion`和SAVER完整块SSD后端。
  旧connector数据面和CLI已退休；量化与质量算法模块保留，待以完整块主SSD codec接入并
  通过独立门禁后再定义服务级压缩实验。
- **MLT策略**：新路径默认`--mlt-mode auto`，只有布局/拓扑/锁页内存门禁、真实CUDA正确性自检和相对native roundtrip性能门禁全部通过才启用双向MLT；启动时使用最多4个block交替测量三次双向roundtrip中位数，MLT慢于native的1.25倍时记录`effective=native`和原因。`on`要求能力与自检成功但允许显式越过慢速阈值，`off`明确使用native handler。WSL的`auto`使用`wsl-safe-copy`。`--enable-mlt`是兼容别名，等价于`on`。
- **MLT canonical ABI**：vLLM canonical tensor的二维`torch.int8`是字节页，不是FP8证据。逻辑dtype、量化模式和page geometry取自`AttentionSpec`；当前真实量化、padding、非对称KV和复杂拓扑会fail-fast。
- **MLT主机页快路径**：`--native-cpu-ops auto|on|off`控制C++ pack/unpack，默认`auto`；`--mlt-staging-pool-mb`控制有界页锁定staging池，默认64 MiB。正式功能门禁可用`on`证明没有回退，通用运行应保留`auto`。预构建和独立微基准如下；微基准只比较host pack/unpack，不能直接推导服务吞吐收益。

```bash
python scripts/build_native_cpu_ops.py
python experiments/bench_native_cpu_ops.py \
  --layers 36 --dtype bfloat16 --layout HND \
  --blocks 1,8,32 --pin-memory --output tmp/native-cpu-ops.json
```
- **SSD持久目录**：默认每个run隔离并使用`run`模式，不保证服务重启复用。跨服务复用时显式传`--saver-ssd-root`进入严格`restart`模式，runner会在server启动前固定`PYTHONHASHSEED`并把seed/hash算法写入namespace；外部自定义启动也必须满足这一点。可变本地权重目录同时传`--saver-model-fingerprint`。
- **SSD调度**：run-scoped默认deferred backing；跨服务root默认eager backing。线程数默认按进程CPU affinity自动定容；所有worker全局优先load，但连续load突发有界，避免write永久饥饿。非紧急backing受pressure episode信用、SSD容量、完整KV group单步字节预算及前台请求预算共同约束，不能把某台机器的线程数或压力阈值硬编码成通用最优值。`--metrics-mode summary|diagnostic|off`分别用于常规测量、故障审计和非证据型局部诊断。
- **工件**：单配置无论成功或启动/运行失败，都应在`--output-dir`得到`run_status.json`、command、environment、server log、raw metrics和`MANIFEST.sha256`。失败后先保存该目录再修改或重试。

## 原生Linux服务级最小门禁

当前提交新增统一的`run_native_data_gates.py`，只编排故障、并发、部分prefix和锁定trace连通性，不生成吞吐、容量或比赛收益结论。先单独执行已经有安全hook的预期SSD故障：

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root /root/proj21/tmp/native-faults-$(date +%Y%m%d-%H%M%S) \
  --gates expected-ssd-fault \
  --fault-cases enospc,after-publish,load-cancel,short-write,queue-saturation \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --cpu-gb 0.25 --ssd-gb 4
```

runner会保留普通`--require-offload-roundtrip`。`enospc`、`after-publish`、`load-cancel`和`short-write`要求预期故障被观察，因此进程可按合同非零退出，但只允许相应故障谓词失败；其余完整物理往返、exact和run identity必须成立。`queue-saturation`验证的是可重算写在资源饱和时被`resource_skipped`且CPU父任务继续、读取仍可前进，因此其runner应零退出并通过普通物理门禁，不能把资源跳过伪装成I/O失败。restart store批次允许部分成功，失败事件中已完成的`completed_key_ids`仍可构成故障发生后未受影响的物理链，真正failed/resource-skipped key不得冒充成功。load是staged all-or-nothing；`load-cancel`使用专用两轮压力，第一次取消后必须exact fail-open，第二轮重放同一有界压力工作集再次逐出同一target，并要求整组被取消key随后以同一job/consumer血缘和相同集合完成successful SSD load→GPU completion。故障key还要证明在合法重试前未被发布为resident/store/external hit。故障注入和该专用workload都强制标记为diagnostic-only，并禁止与smoke、trace-pair、消融或非专用workload组合；不能只看到注入异常、全局external token或最终一次exact就写成门禁通过或性能结论。

`shared-flight`要求同边界并发请求、唯一物理读、每个consumer完成同一flight，并至少有一个
consumer在flight后把完整shared key集合真实恢复到GPU；其他consumer可复用刚恢复的GPU/APC
块，但必须在该恢复后正常结束，且不得另算一次external transfer/hit。最后一个正常
`request_finished`后promotion/staging必须归零。严格partial-prefix使用真实token-ID prompt，
执行“一块primer、同边界GPU reference、三级压力、同full prompt恢复”。为隔离数据面资格而
不是依赖在线策略主动驱逐一个已复用热块，该门禁固定使用
`--ablation no_ghost_ftrl`的受控LRU profile；runner按模型真实KV geometry只为该诊断补足可
容纳完整reference的CPU池。结果必须显式记录requested/effective/minimum CPU GiB、
`effective_policy_mode=lru`，并把同一selected key的SSD publication/complete→load→job→
flight→GPU以及manager lookup位置与GPU完成位置逐项对账。通过只证明主`saver-offload`
数据面在受控LRU下具备partial SSD恢复能力，不证明默认SAVER策略会驱逐该热prefix，也不是
性能结论。统一入口如下：

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root /root/proj21/tmp/native-shared-partial-$(date +%Y%m%d-%H%M%S) \
  --gates shared-flight,partial-prefix \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --cpu-gb 0.25 --ssd-gb 4
```

内部`--service-gate-evidence`只能与`saver-offload`、diagnostic metrics、显式output目录和
`--require-offload-roundtrip`组合，不是普通benchmark入口；两个专用workload脱离该标志
会在启动前失败。客户端证据使用schema v2唯一请求账本，reference/recovery/primer只能由
精确ID和phase回查。判定器会从请求ID回显、token-ID前缀摘要、prompt/output SHA、SSD
job/key、flight消费者、GPU完成位置和正常生命周期终态重新计算；raw result还必须声明
`diagnostic_only=true`、`performance_claim_eligible=false`。缺任一字段即失败，不能拿
单元测试、总`external_hit_tokens`、手写snapshot或API `cached_tokens`补齐。SSD后台write
引用单独报告，不会被误判为promotion read泄漏。

全部数据门禁通过后，才允许对已评审的`low_pressure` v2 trace执行一个连通点：

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root /root/proj21/tmp/trace-connectivity-$(date +%Y%m%d-%H%M%S) \
  --gates trace-connectivity \
  --trace-path /reviewed/trace/requests.jsonl
```

该模式按manifest原始到达offset回放一次，验证trace SHA、token-LCP、request/response ID、prompt/output digest、phase/session/tenant、资源归属和clean commit。报告中的`actual_reuse_tier`允许为`none_observed`；这只说明编排链路连通，不是三级或性能证据。

## 跨服务持久化与定点corruption门禁

输出目录和SSD目录必须是两个全新且互不包含的路径；脚本拒绝覆盖非空目录。原生Linux不要传`--wsl`：

```bash
python experiments/run_persistence_gate.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root /root/proj21/tmp/persistence-$(date +%Y%m%d-%H%M%S) \
  --ssd-root /root/autodl-tmp/saver-persistent-$(date +%Y%m%d-%H%M%S) \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --cpu-gb 0.25 --ssd-gb 4
```

脚本连续执行populate、restart reuse、targeted corruption三次服务，但三阶段使用不同的物理合同。run1启用`--require-offload-roundtrip`，要求本服务内同一key完成store→SSD load→GPU load及完整GPU→CPU→SSD→CPU→GPU闭环。run2不要求重新写入已存在的payload；它必须证明至少一个run1 key在本轮第一笔新物理store前完成SSD read→GPU load，且物理read bytes、GPU完成块和external token均非零。run3要求精确目标产生`checksum_mismatch`和quarantine；该key只有在rejection后完成新的physical publication/store并通过最终文件校验后，才允许后续SSD/GPU恢复，同时至少一个未损坏run1 key仍须完成SSD→GPU恢复。三阶段都要求零请求错误、exact、clean且互不相同的run identity和相同commit；completed/skipped/evicted/rejected事件按时间重放后必须与最终索引和物理文件集合一致。run3目标最终要么从索引缺席，要么在rejection后已重算并发布为key/geometry/checksum均有效的新文件。文件总数可以因首次持久化其他逻辑key而增长；只比较文件数、promote数量、quarantine或exact都不算通过。

## 已知限制

- 主路径不依赖进程内tensor payload单例；MLT当前只验收到`world_size=1`，多GPU/TP/PP会
  回退native handler，尚未做正式功能矩阵。
- clean原生Linux单卡、单KV group、BF16逻辑布局中，`on`已观察到双向MLT和exact external recovery；旧`auto`只有MLT D2H而无CPU→GPU完成事件，不能列为通过。commit `c4316ec`随后使用`--require-mlt-roundtrip`重新确认`auto`双向MLT、128 external tokens和exact recovery；这些仍是单次功能证据，不是性能收益证据。
- 性能门禁提交`8e4f354`的原生4096诊断中，启动门禁测得MLT/native roundtrip比值1.565，`auto`因此正确选择`effective=native`；同trace生产任务中，强制MLT的D2H/H2D约为111.7/26.2 ms，native约为2.7/1.7 ms。旧commit上的`auto effective=mlt`只保留为当时的功能证据，不能外推为当前默认引擎或性能收益；需要验证MLT功能时显式使用`on`和`--require-mlt-roundtrip`。
- 外部offload不能绕过vLLM启动时至少容纳一个`max_model_len`请求的GPU KV容量检查，也不等于活跃请求attention级分页。
- SSD文件和索引支持进程重启重建；clean原生三运行门禁已验证跨服务真实模型复用与定点
  corruption。后续clean提交还完成了已有安全故障hook、重叠shared-flight和受控LRU下
  partial-prefix的服务级资格。short-write和queue saturation已在`f5c3ea7`的clean原生
  Linux环境通过service-safe门禁；模型权重变更隔离、真实进程crash及原生
  NVMe长压仍待按
  `docs/analysis/2026-07-24-repository-closeout-execution-plan.md`执行。
- **GPU 必须饱和才能触发驱逐**：`max_model_len` 设为 `clen+olen+64`（非 `+512`），`max_num_seqs` 动态计算（目标 GPU≥85%），filler 数量根据实际容量自适应。否则 vLLM 永不驱逐 → SAVER save 不触发 → catalog 空。
- **结果口径**：最终性能和上下文扩展数据必须有当前commit、环境、命令和原始输出目录。APC-first历史矩阵不能单独证明SAVER外部回填；当前风险和验证顺序见`docs/analysis/finals-readiness.md`。
- **指标口径**：cache hit只取API/connector的物理token计数；没有物理计数时填N/A，不再用TTFT反推。单配置`context_extension_factor`为N/A；正式倍数只由固定单请求长度、物理复用门禁通过的工作集边界搜索计算，并以APC为GPU-only基线。该值不表示活跃请求`max_model_len`被扩展。WSL无法提供NVIDIA按进程显存时明确标为unavailable，不把0MB解释为真实峰值。
