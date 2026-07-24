# DDL-SAVER 测试指南

> 本文档给接手人员使用，确保在任何环境下都能正确、高效地完成benchmark测试。

## 一、项目概述

DDL-SAVER是一个面向AI推理负载的异构KV Cache存储管理系统。在GPU显存、CPU内存、SSD外存之间管理KV Cache，通过Ghost+FTRL在线学习驱逐策略优化缓存复用。

核心代码路径：
- `src/saver/` — 三级存储系统（coordinator、catalog、eviction engine、GPU copy adapters）
- `src/integration/vllm/` — vLLM Connector适配层
- `src/runtime/saver_bench.py` — benchmark入口
- `tests/test_saver/` — 主线单元和聚焦集成测试

## 二、比赛评分指标（必须全部采集）

每次benchmark必须采集以下5个维度的指标：

| 维度（权重） | 指标 | 说明 |
|-------------|------|------|
| **性能(30%)** | 冷TTFT(ms)、温TTFT(ms)、吞吐(tok/s)、缓存命中率、上下文扩展倍数 | 使用绝对指标，禁止TTFT比值 |
| **系统开销(20%)** | CPU RSS峰值(MB)、GPU显存增量(MB)、SSD读写量、服务器启动时间 | — |
| **通用性(20%)** | 按context长度分层、按GPU利用率分层、多模式对比 | 不能只看总体平均 |
| **创新性(15%)** | Ghost命中数、FTRL更新次数、驱逐次数、准入拒绝数 | SAVER特有指标 |
| **工程质量(15%)** | exact_match率、错误数 | 输出正确性 |

**禁止使用TTFT比(warm/cold)**——不同系统的冷TTFT baseline不同，比值会制造统计幻觉。

## 三、测试命令

### 3.1 环境准备

```bash
conda activate proj21-vllm
cd /path/to/proj21
export PYTHONPATH=.:$PYTHONPATH

# 验证环境
python -m pytest tests/test_saver -q
nvidia-smi                              # AutoDL原生Linux检查GPU
# 或
/usr/lib/wsl/lib/nvidia-smi             # WSL2下检查GPU

# 只检查，不全局强杀。runner会清理tmp/saver_owned_servers.json中
# PID、创建时间和仓库均匹配的自有服务进程组。
pgrep -af 'saver_bench.py|_vllm_serve_wsl|VLLM::EngineCore'

# ⚠️ AutoDL 离线环境额外检查
# benchmark 客户端进程需要加载 tokenizer 但无法访问 huggingface.co
# saver_workload.py 必须使用 local_files_only=True（已修复）
# 如遇到只有 "." 无进展的 hang，检查 saver_workload.py 的 _tokens_for_text()
```

### 3.2 命令入口

```bash
python src/runtime/saver_bench.py [options]
```

### 3.3 全部CLI参数

#### 核心参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | `Qwen/Qwen3-4B` | 逻辑模型ID，用于结果记录和OpenAI API请求 |
| `--model-path` | str | 同`--model` | vLLM实际加载位置，可为HF模型ID、本地snapshot或模型目录 |
| `--served-model-name` | str | `--model`最后一段 | vLLM对外暴露的OpenAI API模型名，通常无需手动指定 |
| `--context-len` | int | — | 上下文长度（tokens） |
| `--gpu-memory-utilization` / `--gpu` | float | — | GPU显存利用率 |
| `--output-len` | int | — | 输出长度（tokens） |
| `--connector-mode` | str | `saver-offload` | 连接器模式：`saver-offload`/`vllm-cpu-offload`/`lmcache-cpu`/`apc`/`native`；全部旧SAVER connector别名已移除 |
| `--max-num-seqs` | int | — | 最大并发序列数 |
| `--max-model-len` | int | — | 最大模型上下文长度 |
| `--lmcache-cpu-gb` | float | `configs/benchmark.yaml` | CPU缓存池大小(GB)，当前基准配置为1.5GB |
| `--saver-ssd-gb` | float | CPU pool的2倍 | `saver-offload` SSD物理容量(GB) |
| `--saver-ssd-root` | path | run独立目录 | 持久SSD根目录；跨服务复用时显式指定 |
| `--saver-model-fingerprint` | str | 自动 | 可变本地权重目录的不可变内容身份 |
| `--port` | int | 18910 | vLLM服务端口 |
| `--seed` | int | — | 随机种子 |

#### 运行模式

| 参数 | 说明 |
|------|------|
| `--smoke` | 快速smoke测试（ctx=1024, gpu=0.65, out=16） |
| `--output-dir <path>` | 单配置结果工件目录，会写`single_result.json`及指标样本。未指定时按`experiments/results/<model>_<ctx>_<gpu>/`归档；每次需要独立证据时显式指定新的 run-scoped 目录。 |

`saver_bench.py`只执行单配置功能、恢复和诊断运行。多连接器正式矩阵、四项指标、goodput 与有效工作集容量统一由`experiments/run_competition_metrics.py`编排；旧`--matrix`、`--final-matrix`、`--compression-matrix`、`--quick`和`--tag`入口已删除，避免两套口径和不可比的独立批量运行。

#### Workload参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--workload` | `multi_round` | workload类型（见3.4节） |
| `--cpu-pressure` | — | 启用CPU溢出压力（tier_stress用） |

#### 压缩状态

运行时压缩入口已退休：`saver_bench.py`不再提供`--compression`或`--compression-config`，也不接受将旧预设作为主路径或legacy回归的运行参数。`src/saver/compression/`仍保留量化与质量评估算法模块，供离线codec研发和聚焦微基准使用；待它以完整块、可校验的主SSD codec形式接入并通过质量、物理I/O与恢复门禁后，才重新设计正式运行入口与对照方法。

#### 消融参数

| 参数 | 说明 |
|------|------|
| `--ablation no_ghost_ftrl` | 关闭Ghost记录和FTRL更新 |
| `--ablation no_admission` | 将准入门控改为全部接受 |
| `--ablation no_force_eviction` | 关闭周期性强制驱逐 |
| `--ablation no_mlt` | 主路径等价于`--mlt-mode off`，明确使用vLLM native双向传输 |

#### 环境参数

| 参数 | 说明 |
|------|------|
| `--wsl` | WSL2环境适配（自动检测） |
| `--enable-prefix-caching` | 显式启用vLLM APC；`apc`模式自动启用，`native`模式自动显式关闭 |
| `--mlt-mode auto|on|off` | 新路径MLT策略：默认能力门禁、强制要求、明确关闭 |
| `--enable-mlt` | 兼容别名；新路径等价于`--mlt-mode on` |

#### 模型替换说明

默认配置仍使用Qwen3-4B。替换模型时，优先保留`--model`作为稳定的逻辑ID，把本地路径写到`--model-path`：

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /root/autodl-tmp/models/Qwen3-4B
```

矩阵测试可在`configs/benchmark.yaml`中使用`model_path`或`model_paths`。存在本地
HuggingFace配置时，runner优先使用实际加载revision的KV几何；YAML/内置表只作缺少本地配置
时的fallback，不能覆盖实际`head_dim`。`model_mib`可在无法统计本地权重文件时补充容量估计，
但必须记录来源。几何未知时runner直接失败，不能静默借用其他模型参数。

### 3.4 Workload类型

| workload | 描述 | 阶段 | 适用场景 |
|----------|------|------|---------|
| `prefix_reuse` | 基础前缀复用 | warmup→GPU reference→pressure→recovery | 快速正确性验证，所有模式兼容 |
| `tier_stress` | 三级全链路压力 | warmup→GPU reference→gpu_fill→cpu_fill→ssd_fill→recovery | GPU→CPU→SSD全链路验证 |
| `prefix_bomb` | 极端前缀复用 | warmup→burst→recovery | 32 prompts，90%共享前缀 |
| `anchor_loop` | 锚点重访 | full_doc→filler→recover_A→recover_B→recover_C | 长文档选择性恢复 |
| `multi_round` | 多轮学习压力 | warmup→GPU reference→[gpu_fill→cpu_fill→ssd_fill→recovery]×5轮 | Ghost+FTRL累积反馈和消融 |
| `prefix_fork` | 共享前缀分叉（对抗） | shared×4→noise→recover_A | 测试多分支共享前缀的驱逐保护 |
| `recency_trap` | Recency陷阱（对抗） | hot×3→noise×8→recovery | 测试Ghost+FTRL是否比LRU更保护高频块 |
| `hot_prefix_then_noise` | 热前缀+一次性噪声（对抗） | hot_prefix×3→one_shot_noise→recovery | 测试一次性噪声是否错误驱逐热前缀 |

三种对抗模式借鉴自参考设计。所有workload使用**15段手写技术filler**（KV Cache、GPU显存、vLLM、操作系统、分布式共识、数据库、机器学习、网络协议、NLP、编译器、安全加密、存储、编程语言、AI训练、硬件），配合**Qwen3 tokenizer精确计量token数**（精简式），fallback字符÷4估算。

### 3.5 压缩算法模块（未接入运行时）

运行时压缩入口已退休。`src/saver/compression/`保留KV量化、反量化和质量评估算法，不能把它们的离线结果或历史预设写成`SAVEROffloadingSpec`冷层收益，更不能通过旧命令行开关启用。未来接入主SSD codec时，必须以完整逻辑block为单位，补齐codec身份/版本、checksum、压缩比、质量、CPU成本和恢复正确性门禁，再由统一正式编排器生成对照。

### 3.6 连接器模式

| 模式 | 说明 |
|------|------|
| `saver-offload` | 当前默认主路径：vLLM canonical CPU + SAVER完整块SSD/MLT/telemetry |
| `vllm-cpu-offload` | vLLM原生OffloadingConnector+CPUOffloadingSpec诊断基线 |
| `lmcache-cpu` | LMCache CPU offload（直接竞品基线） |
| `apc` | vLLM内置前缀缓存（GPU内基线） |
| `native` | 纯vLLM无任何KV复用（零基线） |

## 四、推荐测试流程

### 4.1 第一步：环境验证

```bash
# 1. 测试通过
python -m pytest tests/test_saver -q

# 2. 快速smoke（1个配置，约3分钟）
# AutoDL原生Linux:
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py --smoke --connector-mode saver-offload
# WSL2开发环境（8GB显存使用已缓存的1.7B功能模型）:
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py --smoke \
  --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B

# 检查: exact_match=true、metrics_run_id匹配、错误数为0，且SSD物理事件与connector模式一致。
# smoke不强制外部恢复，不能用load/promote或SAVER_LOAD_VERIFY单项宣称三级闭环。
```

### 4.2 第二步：单配压力验证

```bash
# 验证三级全链路和驱逐
python src/runtime/saver_bench.py \
    --model Qwen/Qwen3-4B \
    --context-len 2048 \
    --gpu-memory-utilization 0.40 \
    --output-len 128 \
    --connector-mode saver-offload \
    --workload tier_stress \
    --require-offload-roundtrip

# 检查: reference_cached_tokens>0、exact_match=true。仅在报告实际观测到demote/promote/ghost
# 计数后，才能宣称三级链路或在线学习已被本次运行覆盖。
```

### 4.3 第三步：多轮功能验证（非收益消融）

```bash
python src/runtime/saver_bench.py \
    --model Qwen/Qwen3-4B \
    --context-len 2048 \
    --gpu-memory-utilization 0.40 \
    --output-len 16 \
    --connector-mode saver-offload \
    --workload multi_round

# 当前只检查exact_match和物理tier事件。系统稳定前不运行或解释正式策略消融。
```

### 4.4 第四步：服务级定点门禁

当前只运行有安全hook和明确证据合同的最小门禁。`run_native_data_gates.py`复用统一runner并写run-scoped报告；预期故障中的普通roundtrip门禁应只因被注入的失败谓词拒绝，其余物理谓词仍须通过。

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root tmp/native-data-gates-$(date +%Y%m%d-%H%M%S) \
  --gates expected-ssd-fault \
  --fault-cases enospc,after-publish,load-cancel,short-write,queue-saturation \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --cpu-gb 0.25 --ssd-gb 4
```

`short-write`和`queue-saturation`使用service-safe诊断hook：前者先在run slot或restart临时文件产生正字节部分写，再证明失败清理且未产生resident/index；后者必须证明写回压被标记为resource-skipped、CPU父任务继续且读取仍可前进。两者已在`f5c3ea7`的clean原生Linux环境通过，工件和证据边界见`docs/analysis/2026-07-24-native-closeout-qualification.md`。`crash-reconciliation`仍没有安全hook，必须报告`unsupported/N/A`。`shared-flight`和严格partial-prefix由同一脚本通过诊断专用
`--service-gate-evidence`入口生产：前者先创建两个同prompt请求再由barrier同时释放，后者
使用一块token-ID primer建立同缓存边界。两项都必须具备schema v2唯一请求账本、精确phase、
请求ID/digest客户端事实和manager原始物理事件；partial还要对账primer与reference/recovery
前缀token摘要。缺证据直接失败，不能用单元测试、手写snapshot或APC `cached_tokens`代替。
shared-flight允许一次物理SSD read和至少一次完整CPU→GPU恢复服务多个consumer；未重复H2D的
consumer必须有同job completion、同边界exact/cached证据并在恢复后正常结束，只归类为
GPU-resident reuse，不得另计SAVER external transfer/hit。
partial-prefix固定使用`--ablation no_ghost_ftrl`的受控LRU驱逐profile，并按实际模型KV
geometry提升该诊断的CPU池，使完整reference先能被发布、随后可确定性形成SSD-only前缀。
必须记录有效策略与requested/effective/minimum CPU预算，并证明同一selected key在恢复前已
完成SSD publication/complete，之后沿SSD load→job→flight→GPU完成；这只隔离验证主数据面，
不能作为默认SAVER策略的驱逐、适应性或性能证据。

故障判定按方向区分事务粒度：restart store失败批次中已发布的`completed_key_ids`仍是有效
物理完成子集，load失败批次则必须保持0 completed block/byte/key。`load-cancel`不能只跑一次
recovery后因exact重算而通过；统一runner会重放同一有界pressure工作集，分别验证取消后的
fail-open输出和再次逐出后的完整失败key集合SSD load→GPU retry，两次都必须与GPU reference
同边界exact。retry证据必须由相同job ID的SSD load与promotion flight、flight consumer和GPU
request串成完整血缘；store fault的未受影响链必须从fault时间点开始。所有故障注入结果均为
diagnostic-only，不得进入性能结论。

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root tmp/native-concurrency-partial-$(date +%Y%m%d-%H%M%S) \
  --gates shared-flight,partial-prefix \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --cpu-gb 0.25 --ssd-gb 4
```

这是功能资格诊断，raw result必须标记不可用于性能结论，正式容量加载器也会拒绝它。默认
partial reserve ratio只允许一块完整prefix；修改该参数后，若primer、reference、recovery
边界不再一致，门禁应失败。

### 4.5 第五步：锁定v2 trace低压力连通性

前述门禁通过后，只运行一个已评审、预先物化的`low_pressure` v2 trace点。它固定manifest到达率，不做RPS搜索、跨模式比较、容量结论或性能claim：

```bash
python experiments/run_native_data_gates.py \
  --model Qwen/Qwen3-4B \
  --model-path /actual/model/snapshot \
  --output-root tmp/trace-connectivity-$(date +%Y%m%d-%H%M%S) \
  --gates trace-connectivity \
  --trace-path /reviewed/trace/requests.jsonl
```

快速矩阵、完整矩阵、正式goodput搜索和容量边界在开发就绪评审通过前全部冻结。解冻后必须先从同环境资格工件取得统一`workload_gpu_blocks`，全部connector复用同一trace和压力计划。

### 4.6 第六步：压缩（运行时入口退休）

当前没有可运行的服务级压缩对比命令。算法模块保留，但必须等待主SSD codec接入、完整块正确性与资源开销门禁完成后，才由统一编排器定义基线、工作负载和指标；不得恢复旧`legacy`压缩路径或用离线量化结果替代服务级证据。

### 4.7 正式长trace准备（最终矩阵暂缓）

数据层开发就绪门槛满足前，只物化和静态审查trace，不启动昂贵矩阵：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /actual/model/snapshot \
  --output-dir tmp/formal-adaptive-v2 \
  --trace-version v2 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile poisson --seed 42
```

必须核对480请求、6场景、5阶段、16角色、A→B→A、tenant隔离、prefix catalog、trace SHA和
arrival offset SHA。生成器版本6对同group全部最终prompt token-ID求LCP，reported prefix取
声明上限与LCP较小值，suffix补足到完整prompt；catalog必须含reported/LCP token数和LCP
token-ID SHA。`low_pressure`、`poisson`、`high_burst`分别
物化为独立目录和manifest；每个manifest只固定一个profile及其
`arrival_profile.offsets_sha256`，不能在同一工件内事后切换。只有已知
P0/P1数据层错误关闭、队列/内存/取消有界、聚焦原生资格通过后，才把锁定trace交给
`run_competition_metrics.py`；不要用生成成功替代服务级exact replay或性能证据。

当前已物化的WSL离线开发工件使用：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path Qwen/Qwen3-1.7B \
  --output-dir tmp/formal-adaptive-v2-wsl-20260722 \
  --trace-version v2 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile high_burst --seed 42
```

该命令在已激活的`proj21-vllm`环境执行。`requests.jsonl`含480条且每条均为4096 prompt
tokens，覆盖6场景×5阶段×16角色；280条prefix/suffix为3968/128，200条为3967/129。
manifest含144个prefix group，其中8个边界敏感group报告3967；
`coverage.contract=formal-adaptive-v2`，trace SHA为
`47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`，
`arrival_profile.id=high_burst`，`arrival_profile.offsets_sha256`为
`9c293126a9a0681ab164baac81052316488682ebcc2564f4d87804d04659d309`。该工件只通过离线
物化/静态校验，不代表正式服务回放、原生Linux或性能结论。

正式competition入口会用当次`--model-path`重新加载tokenizer，要求其identity与manifest
完全一致，再重新tokenize全部prompt并核对每组LCP长度/SHA和reported上限。上述工件的runtime
复核为`token_lcp_verification.verified=true`，实际group LCP最小3967、最大4096。结构coverage
通过不能替代这项运行时复核；复核后runner会再次读取并比较完整manifest对象，任一字段变化
都拒绝，避免verification与实际回放工件脱钩。

exact replay聚合器从manifest和point实际offered RPS独立重算scale及scaled-offset SHA，并以
`--max-dispatch-lag-ms`限制最大调度迟到。rate/scale/SHA错配或lag越界都必须使point失败；
不能只检查字段存在和非负。

在线策略/LRU首次配对先使用`--saver-policy-pair`连通性入口。它必须同时指定
`--connectivity-only --phase throughput --modes saver-offload`和锁定v2 low-pressure
trace；runner顺序运行在线策略与`policy_mode=lru`，冻结并核对commit、point/command策略
身份、trace、资源、arrival和SLO合同。两点使用相同SAVER CPU/SSD数据面，只允许策略selector
不同。结果固定为`performance_claim_eligible=false`，不能进入goodput、四项指标、消融或
比赛图表。只有该门禁通过且开发trace已经制造可解释的策略动作与物理结果差异，才进入顺序
平衡、多seed和RPS边界的正式配对；低压力下两者命中完全相同时不得靠重复运行制造结论。

## 五、测试原则

### 5.1 核心原则

1. **大负载**：workload必须有足够多的请求才能触发驱逐。multi_round 5轮×25 filler=125+请求
2. **受控资源**：显式记录CPU pool和GPU利用率；用多个压力点而非单一小池制造驱逐。
3. **绝对指标**：主表使用冷TTFT(ms)、温TTFT(ms)、吞吐(tok/s)；TTFT ratio只作辅助，不替代绝对值
4. **分层报告**：按context长度分层展示，不能只看总体geomean
5. **全部维度**：每次测试报告全部5个比赛维度
6. **公平对比**：SAVER和LMCache在相同GPU/CPU预算下对比
7. **物理证据**：cache hit只使用API或connector的物理token计数；TTFT差异不得反推命中率。completion token优先使用API usage。单配置上下文扩展填N/A，只由固定请求长度、物理复用成功的工作集边界搜索计算。GPU/CPU/SSD采样必须携带source和run ID，采样不可用时填N/A而不是解释0值。

### 5.4 四项比赛核心指标

正式入口为`experiments/run_competition_metrics.py`，不要再运行旧
`saver_bench.py --expansion-sweep`。

1. 四模式先按各自缓存语义生成当前clean commit的资格`single_result.json`；资格配置
   只证明功能，不能比较性能。SAVER必须通过完整物理三级门禁。
2. KV命中率读取明确source的物理token分子和prompt-token分母。SAVER的run级事件
   不强行归属到单个warm请求，因此warm-only字段可以为N/A。gate拒绝NaN/Inf、负数、非整数
   token、`hit > eligible`、rate不一致及SAVER/LMCache/APC/native原始counter不一致；SAVER
   latency count和LMCache retrieve count必须为正整数，APC external counter必须为0。
3. 平均访问延迟同时检查cold/recovery TTFT/E2E和四段tier latency分布；count=0时
   mean/p50/p95/p99必须为N/A。
4. 吞吐先物化带SHA256 manifest的JSONL trace，再由
   `experiments/replay_adaptive_trace.py`按物化offset精确回放；RPS搜索只能整体缩放offset，
   不能重新采样。决赛trace v2固定480条（6场景×5阶段×16角色），覆盖RAG、对话、Agent、
   代码扫描、多租户、冷热迁移以及A→B→A回访，并分别冻结`low_pressure`、`poisson`、
   `high_burst` arrival profile。请求/响应ID、trace SHA、scaled-offset SHA、dispatch lag、错误、
   输入输出长度和同窗口资源都是point硬门禁。v1的80条mixed只作兼容；小trace只能
   `--diagnostic`。cold完整prefill与cached/open-tail、或不同RPS跨模式的output digest差异只作
   数值路径诊断；同缓存边界reference/recovery的严格一致性仍是功能和容量硬门禁。指数扩大
   RPS建立成功/失败区间，再二分定位最大可持续goodput；
5. 有效上下文使用`working_set_reuse`循环回放整个唯一前缀集合。每个前缀先cold后
   立即生成GPU APC reference，再统一恢复整个工作集；reference/recovery的cached-token
   边界必须逐请求相等。容量点要求每个恢复请求的physical cached-token覆盖率达到固定阈值且逐请求输出exact；只验证一个热点
   前缀的保留距离不算工作集容量。固定单请求长度，按唯一前缀数量指数建区间并二分，
   以APC GPU-only工作集为1.0x；探索点单次、边界三次。搜索上限仍通过时只能报告
   下界，不能计算扩展倍数，也不逐级拉长单请求直到OOM。
6. 正式编排器要求各模式都有当前clean commit的功能资格门禁；资格压力可因存储层语义不同而不同，不能比较其性能。正式point由编排器统一资源、trace和SLO；`--diagnostic`结果不可进比赛图表。
7. 正式point默认使用run-scoped SSD：保留完整块、checksum和原子可见性，但不执行逐文件/目录强同步。跨服务复用、corruption和重启对账必须另用restart模式；两种结果不能混在同一性能分组。
8. CPU记录core-seconds、配额归一利用率、RSS和p50/p95，GPU显存按进程树归属，SM
   utilization优先使用NVML进程样本；process I/O、采样器duty、迁移放大和窗口backing
   有效性同时保存。采样不可用为N/A，不能以0通过正式point。
9. online trace v2按cold_start/learn/shift/adapt/recall输出phase延迟、SLO恢复滞后和可归属策略事件。
   物理miss/recompute无法逐请求归属时明确N/A，不能从TTFT反推。
10. 最终`competition_metrics.json.scorecard`必须直接列出四模式的KV物理命中率、平均访问
    延迟、有效上下文扩展倍数、吞吐增幅和系统开销；每项带value/unit/source/valid/N/A原因。
    每个point的reuse ledger要记录eligible tokens和counter来源；SAVER/LMCache只有run级物理
    counter时不得伪造逐请求归属。
11. `policy_mode=lru`与SAVER使用相同CPU/SSD、准入、backing和失败合同，但不得执行
    Ghost/FTRL、权重更新或详细feature训练。出现学习事件的LRU结果判为不公平。
12. 三级权威因果使用按timestamp排序、同物理key的`ssd_load_complete` →
    `promotion_gpu_load_completed`；同run资格再要求此前有`ssd_store_complete`。
    `promotion_gpu_load_prepared`只作诊断，缺completed链路时`reuse_tier`必须为
    `cpu_or_ssd_unattributed`。
13. run store按job的全部stripe完成后发布；restart store按完整key原子发布，批次允许部分失败，
    `completed_key_ids`只含已真实发布key。两种load均为staged all-or-nothing。普通键级链可保留
    部分批次的真实成功key，但严格功能门禁要求SSD store/load failure均为0。

### 5.2 Workload设计原则

1. **可控压力**：filler计数基于实际GPU/CPU容量计算，确保每级溢出
2. **确定性**：先生成一次trace并固定manifest、arrival profile和offset SHA256；相同seed只是生成条件，不能代替工件一致性
3. **对抗性**：prefix_fork（共享前缀分叉→噪声→恢复）、recency_trap（热块→长噪声→重访）、hot_prefix_then_noise（热前缀→一次性噪声→恢复）设计专门的对抗模式测试驱逐策略
4. **多轮累积**：multi_round重复fill+recover以累积ghost反馈
5. **真实感文本**：15段手写技术段落（~200词/段），覆盖KV Cache、GPU、vLLM、分布式、ML等领域，比机械重复更接近真实场景
6. **精确计量**：使用Qwen3 tokenizer实际编码计算token数，而非字符÷4估算

### 5.3 Benchmark配置原则

1. GPU利用率应该覆盖低/中/高压力（当前4B配置建议0.35/0.40/0.45/0.50，并随模型容量重算）
2. 上下文长度应该覆盖小/中/大，并按实际模型和显存容量调整
3. 输出长度应该短（16，放大预填充差异）和长（128，模拟真实解码）
4. 必须包含外部基线（lmcache-cpu, apc, native）
5. 单个配置间必须终止本runner登记的服务进程组；禁止默认全局清理同机GPU任务
6. 正式模式顺序按独立order seed打乱或轮换；最终场景至少三个seed，保留全部失败/N/A

## 六、开发环境(WSL2) vs 正式验证环境(AutoDL) 差异

| 项目 | WSL2（开发） | AutoDL原生Linux（正式验证） |
|------|-------------|---------------------------|
| GPU | RTX 4060 Laptop 8GB | 动态实例；不低于RTX4090级别且显存不少于24GiB，实际型号逐次记录 |
| RAM | 16GB | 不少于90GiB，实际容量逐次记录 |
| SSD | 本地NVMe | 型号、容量、文件系统和挂载方式逐次记录 |
| GPU驱动 | WDDM（半虚拟化） | 原生驱动；具体版本、CUDA/ROCm逐次记录 |
| multi_layer_kv_transfer | `auto`选择`wsl-safe-copy` | `auto`通过启动门禁后MLT，否则native handler；`on`强制要求 |
| GPU清理 | runner登记PID/创建时间/进程组 | 同左；全局fuser仅能由机器所有者显式执行 |
| 模型加载 | 较慢 | 较快 |
| nvidia-smi | `/usr/lib/wsl/lib/nvidia-smi` | `nvidia-smi` |
| `--wsl` flag | 需要 | 不需要（自动检测） |
| 环境变量 | 需要`VLLM_HOST_IP=127.0.0.1`等 | 不需要特殊env vars |
| 进程拓扑 | WSL wrapper使用单进程 | 新主路径不强制legacy单进程变量；实际拓扑逐run记录并验证 |
| 最大context | 受8GB显存限制（约4096） | 不预设；由当次模型、KV blocks和exact-match sweep确定 |
| 主路径压缩 | 未接入，明确拒绝 | 未接入，等待sql完成冷层codec门禁 |
| Ghost+FTRL | 可用 | 可用（通过低gpu_util制造等效高压） |

正式测试不得直接套用历史容量表。每个run必须保存GPU/CPU/RAM/SSD/驱动/软件栈探测输出，并根据实际`num_gpu_blocks`、maximum concurrency和模型KV几何重新选择上下文、并发与压力点。

### 6.1 WSL2特有步骤

```bash
# WSL2下每次测试前必须确认没有本项目残留服务。
# runner只会处理登记在tmp/saver_owned_servers.json中的自有进程组。
pgrep -af 'saver_bench.py|_vllm_serve_wsl|VLLM::EngineCore'
# 使用 --wsl flag
python src/runtime/saver_bench.py ... --wsl
```

### 6.2 AutoDL原生Linux步骤

```bash
# AutoDL原生Linux下不需要--wsl
# 原生Linux分别跑auto/on/off功能门禁，不加--wsl。
python src/runtime/saver_bench.py ... --connector-mode saver-offload --mlt-mode auto
python src/runtime/saver_bench.py ... --connector-mode saver-offload --mlt-mode on
python src/runtime/saver_bench.py ... --connector-mode saver-offload --mlt-mode off
# 只让runner按登记信息清理；共享实例禁止全局pkill/fuser
```

## 七、常见错误与处理

### 7.1 服务器启动失败

**症状**: `Server exited rc=1 after 30s. Last output:`

**原因**: 
1. GPU显存残留（最常见）
2. 端口冲突
3. legacy V2直接启动时未满足其单进程限制（新`saver-offload`不使用该诊断）

**处理**:
```bash
# 先检查进程和runner登记文件，不默认杀其他任务。
pgrep -af 'saver_bench.py|_vllm_serve_wsl|VLLM::EngineCore'
cat tmp/saver_owned_servers.json
# 确认GPU干净
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv
# 换端口重试
python ... --port 18999
```

### 7.2 benchmark卡住不动

**症状**: 服务器打印"HTTP ready"后无进展

**原因**: 
1. WSL2上`multi_layer_kv_transfer` CUDA hang（WDDM驱动限制）
2. LMCache-CPU模式在multi_round/tier_stress下崩溃

**处理**:
- WSL2不作为原生MLT证据，`auto`会按能力门禁选择`wsl-safe-copy`或native。不要强制把WSL结果写成MLT收益；需要双向native对照时在原生Linux使用`--mlt-mode off`或等价的`--ablation no_mlt`。
- LMCache-CPU崩→改用prefix_reuse workload
- 终止本runner登记的服务进程组；共享环境不得直接`fuser -k /dev/nvidia*`

### 7.3 exact_match=false

**原因**:
1. 数据层恢复或数值路径错误
2. 强制驱逐误删了warmup块（冷启动未训练时可能）

**处理**:
- 先在不含压缩的当前主路径复现并保留工件
- 检查完整块、恢复边界和驱逐状态，而不是尝试已退休的压缩参数
- 未来主SSD codec接入后，质量误差只能通过独立codec门禁诊断，不能掩盖服务恢复错误

### 7.4 第二个配置总是server_start_failed

**原因**: GPU清理不彻底，上轮vLLM子进程残留

**处理**: runner现在只按`tmp/saver_owned_servers.json`中的PID、创建时间、owner和进程组清理自有服务。若仍失败，检查登记文件、端口和进程命令行；共享机器不得直接全局`fuser/pkill`，需要机器所有者处理未知残留。

### 7.5 ghost_hits/eviction始终为0

**原因**: 
1. workload不够大（请求太少）
2. CPU pool太大（驱逐阈值达不到）

**处理**:
- 使用`multi_round` workload（更多轮次）
- 确保CPU pool为32MB（`--lmcache-cpu-gb 0.032`）
- 检查catalog是否有足够block: coordinator需要≥10 CPU block才触发压力驱逐

### 7.6 主线单元测试失败

**症状**: `python -m pytest -q`有失败

**处理**:
```bash
# 查看具体失败
python -m pytest -q --tb=short
# 确认conda环境
conda activate proj21-vllm
python -m pip show vllm lmcache torch
# 确认PYTHONPATH
echo $PYTHONPATH
```

## 八、结果分析

旧`saver_analyse.py`会把撤销矩阵、旧`saver-v2`别名、TTFT比值和缺失资源字段直接聚合为比赛结论，已删除。正式结果只能读取`run_competition_metrics.py`生成的统一scorecard和逐点工件；在开发就绪评审通过前，本节不提供最终矩阵命令。

定点诊断只检查对应runner已经直接输出的绝对指标、正确性和物理事件，不再用独立脚本二次推算命中率、上下文扩展或吞吐增幅。
