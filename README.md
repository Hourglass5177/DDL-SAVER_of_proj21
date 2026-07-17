# DDL-SAVER：面向AI推理负载的异构KVCache存储管理系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading & **R**eduction
—— 数据驱动的异构层级化情境自适应KVCache驱逐、加载与压缩策略

本项目面向2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`：面向AI推理负载的异构存储管理系统优化。

当前代码能力、已关闭问题和原生Linux留项以[决赛高级计划](docs/advanced_plan.md)、[系统审计](docs/analysis/2026-07-13-system-audit.md)、[原生策略/故障门禁](docs/analysis/2026-07-14-native-policy-and-fault-gates.md)、[数据路径性能整改](docs/analysis/2026-07-16-data-path-performance-remediation.md)和[MLT主机页快路径](docs/analysis/2026-07-17-native-cpu-fast-path.md)为准。三级、MLT和故障门禁已有真实物理证据，但这些仍不构成正式性能收益、多模型或多拓扑证据。

**队伍名：** MustSaveDDL，华中科技大学

**成员名单：** 高致远，沈茜琳，李金轩

**演示视频资料：**

```
通过网盘分享的文件：OS赛-功能赛-Proj21-MustSaveDDL-demo展示资料
链接: https://pan.baidu.com/s/1458Wuj552X5El_OrmthtLw?pwd=j6yt 提取码: j6yt
```

DDL-SAVER的目标是在不修改vLLM源码的前提下，为大模型推理过程中的KVCache构建GPU-CPU-SSD三级异构存储管理系统。系统通过可解释的SAVER策略引擎、Ghost+FTRL在线学习驱逐、准入门控、批量GPU传输和KVCache压缩，在显存受限场景下提升长上下文和共享前缀负载的可复用能力。

## 1.目标描述与项目概述

现代LLM推理的KVCache随上下文长度线性增长。在agent、工具调用、长文档问答和多轮对话场景中，KVCache可能成为比模型权重更紧张的显存资源。赛题要求系统能够理解KVCache访问模式，基于模型结构和输入特征自适应迁移，并以透明方式接入主流推理框架。

DDL-SAVER围绕这个要求实现了四个核心能力：

- 透明集成：使用vLLM内置`OffloadingConnector`加载out-of-tree `SAVEROffloadingSpec`，不修改vLLM源码。
- 三级存储：在GPU显存、CPU页锁定内存和SSD之间跟踪、迁移和回填KVblock。
- 策略引擎：使用8维可解释特征、Ghost队列和FTRL**在线学习**决定准入、保护、驱逐和降级。
- 数据面优化：复用vLLM canonical shared offload region，以能力门禁接入LMCache-derived MLT，并用独立C++主机页pack/unpack与有界staging池降低Python热循环开销；不满足门禁时使用可观测的安全fallback。

当前主线是`src/integration/vllm/offloading/`中的`SAVEROffloadingSpec`，runner模式为`saver-offload`。它复用vLLM公开的canonical CPU offload和tiering生命周期，自研完整块SSD后端、命名空间、准入/替换适配和run-scoped telemetry，并以LMCache的`multi_layer_kv_transfer`作为门禁优化。旧`SAVERConnectorV2`保留为`saver-v2-legacy`历史兼容和压缩实验路径，不再承接新的数据面功能。

## 2.赛题分析和相关资料调研

赛题明确给出五个评价维度：性能提升、系统开销、通用性、创新性和工程质量。我们据此将系统目标拆成以下可验证问题：

- 性能提升：在相同GPU和CPU预算下，比较SAVER、LMCache-cpu、vLLM APC和native vLLM。APC是有效上下文工作集的GPU-only基线，native是无复用吞吐基线。
- 系统开销：记录CPU内存池、SSD迁移、GPU显存压力、迁移延迟和服务启动成本。
- 通用性：覆盖不同上下文长度、GPU利用率、输出长度、workload类型和压缩预设。
- 创新性：验证Ghost命中、FTRL更新、准入拒绝、分级保护和对抗workload中的策略行为。
- 工程质量：保证单元测试、真实Qwen+vLLMsmoke、矩阵benchmark和复现文档可执行。

调研和对比对象包括：

- LMCache：成熟的CPU/SSDoffload和GPU传输实现，是本项目主要工程基线，也是底层数据面改造的重要来源。
- vLLMAPC：作为vLLM内部机制和设计背景理解，不纳入最终正式对比。APC只管理GPU内前缀缓存，和本项目的外部CPU/SSD回填目标不同。
- SGLangHiRadixTree等前缀缓存系统：强调prefix共享结构，对本项目workload设计有参考价值。
- KVCache压缩相关工作：支撑per_tensor、per_channel、per_token和KIVI风格量化实现。

第三方边界说明：

- vLLM遵循Apache-2.0，本项目只通过公开Connector接口集成。
- LMCache遵循Apache-2.0，本项目在`src/saver/dataplane/lmcache_derived/`保留衍生适配边界，并在源码中标注来源。该部分属于底层数据面改造，不等同于直接使用原版LMCacheConnector。
- 项目源码按仓库`LICENSE`开源，文档和比赛材料按比赛要求遵循CC-BY-SA4.0口径整理。

## 3.系统框架设计

整体链路如下：

```text
vLLM0.23.0
  Scheduler / Worker / PagedAttention
        |
        | KVConnectorBase_V1
        v
src/integration/vllm/offloading/
  SAVEROffloadingSpec + built-in OffloadingConnector
    save: GPU canonical block -> SharedOffloadRegion -> persistent SSD block
    load: checksum SSD block -> SharedOffloadRegion -> qualified MLT/safe copy -> GPU
    gating: vLLM ref/protected rules + complete-block promotion + physical metrics
        |
        v
src/saver/
  runtime/catalog       统一KV对象状态机
  runtime/policy_engine 准入和加载决策
  engine/coordinator    驱逐、降级和保护协调
  engine/eviction       Ghost+FTRL驱逐引擎
  scoring/              8维特征、GhostTracker、FTRLLearner
  dataplane/            CPU payload store、GPU copy adapter、MLT适配
  compression/          KVCache量化压缩
  telemetry/            运行指标采集
```

### 3.1控制面

新主线复用vLLM scheduler拥有的`TieringOffloadingManager`和ref/protected规则。SAVER在该边界增加logical block级sticky admission和advisory replacement；策略只选择候选，不直接篡改共享区、SSD索引或vLLM block状态。旧catalog/coordinator继续服务legacy路径。

### 3.2数据面

CPU主层使用vLLM `SharedOffloadRegion`的canonical完整block表示；SSD次层以不可变完整block文件、checksum、SQLite WAL索引和原子发布实现持久化。run-scoped路径按CPU压力延迟backing，跨服务路径保持eager持久化；SSD按完整块并行读写，但load始终在同一job全部校验成功后才提交CPU目标，再通过MLT或安全fallback回填GPU。MLT主机侧重排可由不依赖PyTorch C++ ABI的窄C++共享库执行，状态机、SSD和CUDA生命周期仍由原实现管理。详细事务和失败行为见`docs/design.md`。

### 3.3策略面

现有SAVER驱逐评分保留8维候选接口：

| 维度 | 含义 |
|------|------|
| shared | 共享前缀和引用程度 |
| complete | 请求是否结束 |
| chain | 依赖链和prefix保护 |
| recency | 最近访问间隔 |
| frequency | 访问频率 |
| cost | 重算代价 |
| phase | prefix/body/decode阶段 |
| size | KV块大小 |

GhostTracker记录真实逐出后的块，并把重访问反馈给分位置组权重。当前`complete`是死特征，其他若干维度也缺少稳定动态来源；正式材料不得把维度数量本身写成已证明创新收益。该部分由ljx在数据门禁之后重构和消融。

### 3.4压缩面

压缩模块位于`src/saver/compression/`，但尚未接入新SSD主路径。`saver-offload`当前明确拒绝压缩配置，requested/effective codec均保持`none`，避免把legacy路径的静默fallback误写为冷层压缩。SSD在线压缩由sql后续实现并单独做质量与物理压缩比门禁。

## 4.开发计划

项目开发按“先真实链路、再策略优化、最后矩阵评估”的顺序推进：

1. 环境和基线：跑通Qwen+vLLM、LMCache-cpu和nativevLLM基础smoke，建立可复现benchmark入口。
2. Connector原型：实现vLLMConnector、BlockKey、payload store和基础命中回填路径。
3. 三级存储：接入GPU/CPU/SSDtier、catalog、movement queue和CPU到SSD降级。
4. v2数据面：引入进程内memory store、packed payload、PinMemoryAllocator和GPUcopy adapter。
5. 策略闭环：完成GhostTracker、FTRLLearner、8维评分、分级保护和准入门控。
6. 压缩接入：将量化压缩纳入save/load管线，提供多种preset和质量测试。
7. Benchmark矩阵：构建8种workload、LMCache/native对比、消融开关、上下文扩展和压缩矩阵。
8. 文档和材料：整理开发记录、踩坑记录、复现文档、AI使用披露和最终报告。

## 5.比赛过程中的重要进展

开发过程中经历了从模拟器到真实vLLM系统的多次重构，重要阶段如下：

- 阶段一：构建基础模拟器和策略雏形，明确KVblock、tier、eviction和workload抽象。
- 阶段二：验证vLLM、LMCache和Qwen模型环境，确认Connector是透明集成的合适切入点。
- 阶段三：实现SAVERConnectorv1，打通文件payload、内容hashBlockKey和正命中判断。
- 阶段四：实现SAVERConnectorV2，使用进程内memory store替代热路径`.pt`文件，减少序列化开销。
- 阶段五：引入packed payload和MLT/GPUcopy adapter，解决per-layer传输过多的问题。
- 阶段六：修复catalog双账本、scheduler/worker实例隔离、Ghost+FTRL断链等控制面问题。
- 阶段七：加入准入门控、分级保护、低GPU确定性LRU和压缩模块，提升稳定性和可解释性。
- 阶段八：重构benchmark矩阵，覆盖多workload、LMCache/native基线、消融实验和上下文扩展。

关键问题和修复详见`experiments/BENCHMARK_PITFALLS.md`。该文档记录了从AutoDL网络、GPU僵尸进程、MLT兼容性、packed层序、catalog状态机到warmTTFT异常的完整排查过程。

## 6.系统测试情况

### 6.1单元测试

当前主线测试集中在`tests/test_saver/`：

```bash
python -m pytest tests/test_saver -q
# 2026-07-17，本地WSL单元回归：357 passed；原生Linux性能仍需按最新trace合同复验。
```

测试覆盖：

- block规划和内容hash key生成
- CPU/SSD存储和payload序列化
- Runtime catalog、movement和policy控制面
- Memory payload store、packed payload和LRU
- GPUcopy adapter和MLT roundtrip
- Connector save/load、正命中语义和越界防护
- 压缩量化、反量化、误差和压缩比

### 6.2真实系统测试

真实测试默认使用Qwen3-4B和vLLM0.23.0，在WSL2开发机和当时可用的AutoDL原生Linux实例上运行。正式云环境只规定GPU性能不低于RTX4090级别、显存不少于24GiB、系统内存不少于90GiB，不固定实际GPU型号；每次测试以run artifact实时记录的硬件为准。模型也不是硬编码：`--model`表示报告和OpenAI API请求中的逻辑模型ID，`--model-path`表示vLLM实际加载的HuggingFace ID或本地模型目录。不传`--model-path`时默认直接加载`--model`。

```bash
# WSL2开发环境
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py --smoke \
  --connector-mode saver-offload --wsl \
  --model Qwen/Qwen3-1.7B

# 原生Linux
export HF_ENDPOINT=https://hf-mirror.com
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload

# 使用本地模型目录，逻辑模型名仍写入结果和请求
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /root/autodl-tmp/models/Qwen3-4B

# 核心矩阵
python src/runtime/saver_bench.py --matrix --quick

# 最终矩阵
python src/runtime/saver_bench.py --final-matrix

# 四项比赛核心指标：物理命中、访问延迟、有效工作集扩展、SLO约束goodput增幅
python experiments/run_competition_metrics.py --help
```

正式goodput不再临时生成prefix-repetition请求。runner先用本地tokenizer物化带manifest和
SHA256的RAG/对话/Agent/代码扫描/多租户trace，全部connector固定回放，并把逐请求输出
digest、phase指标、CPU/RSS/GPU/进程I/O与SLO边界共同作为证据。该编排器代码已通过本地
单元回归；截至当前提交尚无最新原生Linux结果，不据此宣称性能提升。

上述 smoke 只检查启动和输出正确性。主 `saver-offload` 的真实三级恢复必须使用能触发驱逐的 workload，并添加 `--require-offload-roundtrip`；MLT 双向恢复使用 `--require-mlt-roundtrip`。`SAVER_LOAD_VERIFY=1` 本身不会强制主路径恢复。

### 6.3最终测试结果

2026-07-16原生Linux定点诊断中，在同机、同trace、2048 context、Poisson 2 RPS下，
SAVER从整改前的1.055 RPS提升至1.864 RPS，最近同配置LMCache-cpu为1.942 RPS；
SAVER平均/p95 TTFT为616/1647 ms，goodput为1.515 RPS，仍低于LMCache-cpu的
1.942 RPS。该结果为一次痛点诊断，不是正式重复矩阵：只能说明吞吐短板大幅收敛，
不能宣称goodput、尾延迟或整体性能已经追平。配置、版本演进和原始工件见
`docs/analysis/2026-07-16-data-path-performance-remediation.md`。

历史测试数据来自一次AutoDL原生Ubuntu运行，实际硬件只能以对应原始工件中的环境记录为准，不作为后续实例的固定配置。该轮模型为Qwen/Qwen3-4B，软件栈为vLLM0.23.0和LMCache0.4.7；主矩阵采用`multi_round`workload、`gpu_memory_utilization=0.40`、`output_len=16`，覆盖1024到10240tokens上下文长度，比较`DDL-SAVER`、`LMCache-cpu`和`nativevLLM`三种模式。原始数据和分析结果保存在`experiments/final_result/`，核心汇总来自`experiments/final_result/final_report.json`和`experiments/final_result/final_analysis.json`。

历史矩阵曾记录SAVER相对LMCache-cpu的冷TTFT和吞吐差异，以及经冷热TTFT推算的
estimated reuse。**2026-07-15审计已撤销这组性能、命中率和上下文结论**：不同模式
实际执行了不同数量的请求，命中率不是物理计数，旧扩展扫描又受错误`max_model_len`
限制。下表和图片只保留为历史问题记录，禁止进入决赛图表或结论。

**证据边界（2026-07-13）**：`final_analysis.json`中该轮SAVER的`save_count`、`load_count`和`promote_count`均为0，原因是APC-first调度未触发SAVER外部load路径。因此历史性能数据只能表述为该端到端配置下的观测值，不能单独证明CPU/SSD回填、MLT H2D或SSD提升收益。当前主路径已在原生Linux通过CPU→SSD→CPU→GPU和MLT功能门禁，但正式引用性能、扩展或相对收益前，仍须在最终提交上运行统一重复矩阵。

| 指标 | DDL-SAVER | LMCache-cpu | nativevLLM | 结论 |
|------|-----------|-------------|------------|------|
| 平均冷TTFT | 309ms | 362ms | 287ms | SAVER比LMCache优化14.6%，native基线因为不做KV缓存管理所以最低 |
| 平均温TTFT | 66ms | 61ms | 57ms | SAVER温路径与其他基线稳定持平 |
| 平均吞吐 | 4605tok/s | 4294tok/s | 4765tok/s | SAVER比LMCache高7.2% |
| TTFT推算复用率（历史诊断） | 98% | 99% | — | 不是物理cache hit；不得作为正式命中率引用 |
| 最大完成上下文 | 10240tokens | 10240tokens | 10240tokens | 12288tokens三者均受vLLM`max_model_len`整段GPU block分配限制而OOM，有待后续改良测试管线后重测 |
| 正确性 | 全部exact_match=true | 全部exact_match=true | 全部exact_match=true | 未出现错误回填或输出漂移 |
| 热路径文件payload | `.pt`增量0 | `.pt`增量0 | — | SAVER最终走内存packed payload路径，不依赖旧文件回退 |

![Cold TTFT by context](experiments/final_result/figures/cold_ttft_by_context.png)

![Throughput by context](experiments/final_result/figures/throughput_by_context.png)

![Historical TTFT-estimated reuse rate](experiments/final_result/figures/cache_hit_rate_by_context.png)

![SAVER gain over LMCache](experiments/final_result/figures/saver_gain_vs_lmcache.png)

#### 压缩矩阵结果

以下为修复4-bit位打包前的历史矩阵；压缩比和性能结论需在当前代码上重新验证后再作为正式材料引用。

在80配置压缩矩阵中（5种压缩预设×多上下文×多round），全部配置在准确性未受到影响、TTFT波动幅度不大的情况下，提升了吞吐量。

| 压缩预设 | 冷TTFT | 温TTFT | 吞吐 | 说明 |
|----------|--------|--------|------|------|
| none（无压缩） | 228ms | 75ms | 3477 tok/s | 基线 |
| kivi（默认） | 224ms | 75ms | 3481 tok/s | KIVI非对称8-bit |
| per_tensor | 225ms | 80ms | **3544 tok/s** | 最高吞吐 |
| aggressive | 224ms | 79ms | 3534 tok/s | KIVI 4-bit+残差 |
| fast | 225ms | 77ms | 3492 tok/s | per_tensor 4-bit |

![Compression Analysis](experiments/final_result/figures/compression_analysis.png)

压缩开销极小（冷TTFT ±4ms，吞吐变化 <2%），在几乎不损失性能的前提下实现2-4×存储压缩。

当前正式方法不再逐级拉长单请求直到OOM。吞吐采用固定trace、Poisson到达和显式
TTFT/E2E SLO，搜索最大可持续goodput；有效上下文采用固定单请求长度，循环回放整个
唯一前缀工作集并逐请求验证物理命中覆盖率与正确性，搜索仍能
物理复用的最大KV工作集token，并以APC GPU-only容量为基线。实现和完整口径见
`docs/reproduction.md`。当前原生Linux单卡基线中，SAVER、LMCache和APC的稳定工作集
均为11038 tokens（1.0x）；SAVER在固定SLO下尚无可报告的正goodput边界。完整证据和
限制见`docs/analysis/2026-07-15-native-metrics-calibration.md`。

## 7.遇到的主要问题和解决方法

项目中最重要的问题不是单点bug，而是系统链路上的状态不一致。典型问题包括：

- AutoDL无代理导致HuggingFace访问阻塞：为客户端tokenizer设置`local_files_only=True`、`HF_ENDPOINT`和超时fallback。
- vLLM子进程残留占用GPU：benchmark为自己启动的服务保存PID、创建时间和进程组，只清理登记对象；不再全局`pgrep/fuser`强杀同机任务。
- catalog和payload store双账本：以`SAVERCatalog`作为控制面真相源，但命中前必须与payload store交叉验证。
- scheduler/worker实例隔离：GhostTracker、FTRLLearner、catalog和payload store改为进程级共享状态。
- packed payload层序错位：save和load统一使用`sorted(layer_names)`建立层索引。
- warmTTFT异常放大：跳过已存储block的重复保存，避免warm recovery请求在前向过程中再次触发大量`.cpu()`同步。
- Ghost+FTRL无反馈：修复驱逐候选过滤、catalog miss路径ghost检测和workload重访设计。
- 低GPU压力下在线学习不稳定：加入分级保护和确定性LRU退化策略，先保证正确性。
- MLT和CUDAstream风险：保留同步默认和多级fallback，防止未真实回填就返回正命中。

这些问题对应的工程记录见`experiments/BENCHMARK_PITFALLS.md`和`docs/progress/README.md`。

## 8.分工和协作

项目采用三人协作开发：

| 成员 | 主要职责 |
|------|----------|
| 高致远 | 三级数据面、vLLM集成、稳定策略合同、架构决策、主线审计和最终claim审核 |
| 李金轩 | 准入、驱逐、加载、预取、tier placement、Ghost/FTRL及确定性策略基线 |
| 沈茜琳 | 冷层KVCache在线压缩/稀疏化、压缩runner、工作负载与实验分析 |

比赛设计、演示、视频、AI披露、第三方归因和最终交付材料由三人共同完成，不由单一成员独自承担。

协作原则：

- 不修改vLLM源码，所有集成通过Connector和外部适配层完成。
- 真实收益必须标注环境、命令、commit和指标来源。
- 单元测试通过不等同于真实Qwen端到端收益，报告中区分清楚。
- 对LMCache-derived代码、AI辅助过程和第三方资料来源单独披露。

## 9.提交仓库目录和文件描述

| 路径 | 说明 |
|------|------|
| `src/integration/vllm/` | vLLMConnector、scheduler patch、payload store、workload构造 |
| `src/saver/runtime/` | catalog、movement、admission和policy control plane |
| `src/saver/engine/` | coordinator和Ghost+FTRL eviction engine |
| `src/saver/scoring/` | 8维评分特征、GhostTracker、FTRLLearner |
| `src/saver/dataplane/` | CPU memory store、GPUcopy adapter、LMCache-derived MLT适配及可选C++主机页快路径 |
| `src/saver/storage/` | GPU/CPU/SSDtier和TieredStorageManager |
| `src/saver/compression/` | KVCache量化压缩实现和质量工具 |
| `src/saver/telemetry/` | SAVERMetrics指标采集 |
| `src/runtime/` | benchmark、分析脚本、GPU清理和WSL启动适配 |
| `tests/test_saver/` | 当前主线单元测试 |
| `configs/` | benchmark和消融配置 |
| `experiments/` | 测试指南、踩坑记录和实验脚本 |
| `docs/contest/` | 比赛题目、评分标准和提交要求资料 |
| `docs/progress/` | 压缩后的阶段性进展记录 |
| `docs/analysis/` | 当前技术评估、风险和决赛准备优先级 |
| `docs/references/` | 参考论文和资料 |
| `third_party/` | 第三方逐文件清单和许可证副本，不存放未审查源码镜像 |
| `docs/repository-layout.md` | 活跃代码、文档、归档和生成物的维护边界 |
| `handoff/` | 已提交的高频交接记录，供队友和编码代理共同使用 |
| `archive/legacy/` | 早期模拟器、旧策略、旧脚本和历史文档归档 |

不提交内容：

- 本地模型、数据集、临时benchmark结果、`tmp/`、缓存目录和`.pt`权重文件。
- 本地个人工具配置、凭据、临时运行文件和未清洗的大型原始输出。
- 各执行环境本地维护的`AGENTS.md`和`CLAUDE.md`；二者由`.gitignore`排除，云端需要更新时通过SSH直接维护。

## 10.复现入口

### 10.1环境说明

项目分为两类运行环境：

| 环境 | 用途 | 依赖文件 |
|------|------|----------|
| 轻量开发/文档/单元测试 | 运行`tests/test_saver`中不依赖真实vLLM服务的测试，做配置解析和结果分析 | `requirements.txt` |
| 真实推理/benchmark | 启动vLLM0.23.0、LMCache0.4.7和可配置HF模型，运行smoke、matrix和上下文扩展测试 | `requirements-inference.txt`+`requirements.txt` |

已验证的主力环境：

- Python3.12
- vLLM0.23.0
- LMCache0.4.7
- PyTorch2.11.0+CUDA13.0（由vLLM安装时自动选择）
- 开发机：WSL2，RTX4060Laptop8GB
- 正式测试机：AutoDL原生Linux动态实例；能力下限为RTX4090级别、24GiB显存和90GiB系统内存，实际型号与完整配置在每次运行时记录

### 10.2轻量依赖安装

只运行单元测试、脚本解析和图表分析时，可安装公共依赖：

```bash
conda create -n proj21-dev python=3.12 -y
conda activate proj21-dev
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pytest tests/test_saver -q
```

`requirements.txt`当前包含：

- `pytest==9.1.0`
- `numpy==2.2.6`
- `PyYAML==6.0.3`
- `matplotlib>=3.7,<4`

### 10.3推理依赖安装

真实vLLM推理栈建议单独建环境。不要手动先装torch，优先让vLLM根据平台选择匹配的PyTorch/CUDA后端：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y

python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

`requirements-inference.txt`记录了推理栈固定版本。实际安装时建议按上面的分步命令执行，先安装`vllm==0.23.0`并让`uv`选择合适的torch backend，再安装`lmcache==0.4.7`和公共依赖。

安装后做基础检查：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import vllm, lmcache; print('vllm/lmcache ok')"
python -m pytest tests/test_saver -q
```

### 10.4运行命令

基础检查：

```bash
conda activate proj21-vllm
python -m pytest tests/test_saver -q
```

WSL2：

```bash
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl
```

原生Linux：

```bash
nvidia-smi
export HF_ENDPOINT=https://hf-mirror.com
python src/runtime/saver_bench.py --smoke --connector-mode saver-offload

# 四项指标正式编排器需要四模式同配置功能结果，完整参数见docs/reproduction.md
python experiments/run_competition_metrics.py --help
```

模型选择：

```bash
# 默认：逻辑模型ID和加载位置相同
python src/runtime/saver_bench.py --smoke --model Qwen/Qwen3-4B

# 本地snapshot或自定义目录：--model用于报告/API，--model-path用于vLLM加载
python src/runtime/saver_bench.py --smoke \
  --model Qwen/Qwen3-4B \
  --model-path /root/autodl-tmp/models/Qwen3-4B

# 非Qwen模型建议在configs/benchmark.yaml的model_params中补充KV几何和权重大小，
# 否则程序会尝试从本地HuggingFace config推断KV尺寸，并提示容量估算风险。
```

更多复现说明见`docs/reproduction.md`，完整benchmark操作见`experiments/EXPERIMENT_GUIDE.md`。

## 11.应用场景与主要优势

DDL-SAVER面向在有限显存下运行长上下文大语言模型推理的场景。典型应用包括：

- **企业知识库问答**：用户上传大量文档，模型需要处理数万tokens的上下文，KVCache远超单GPU显存容量。DDL-SAVER探索通过CPU/SSD分级存储提升长上下文可复用能力，具体可支持上下文必须按当前模型、硬件和验证结果报告。
- **多轮Agent对话**：智能体在工具调用过程中反复访问历史KVCache，不同工具路径产生不同的复用模式。SAVER的Ghost+FTRL在线学习能够从实际访问模式中学习哪些KVCache块值得保护。
- **代码审查与长文档分析**：一次加载完整代码库或长PDF，多次查询不同段落。KVCache压缩和选择性恢复减少存储和传输开销。
- **边缘设备推理**：单GPU笔记本或工作站需要最大化吞吐，DDL-SAVER的压缩和三级缓存帮助在有限硬件上服务更长的上下文。

主要优势：

| 维度 | 说明 |
|------|------|
| 透明集成 | 基于vLLM KVConnectorBase_V1，零源码修改，与现有vLLM生态兼容 |
| 可解释策略 | 8维可解释评分→Ghost追踪→FTRL在线学习，每个驱逐决策可追溯 |
| 三级控制面 | 实现GPU、CPU、SSD的目录、迁移和驱逐路径；SSD压力、故障和恢复验证仍是当前重点 |
| 数据面优化 | canonical shared region、multi_layer_kv_transfer、窄C++主机页pack/unpack、有界页锁定staging池和安全fallback |
| KVCache压缩 | 提供KIVI与per-tensor量化实现；压缩比、正确性和性能需在当前提交上重新验证 |
| 对抗workload | 提供prefix分叉、recency陷阱和一次性噪声等工作负载，用于后续策略消融而非预设收益结论 |

## 12.不足之处与可改进点

### 当前不足

1. **性能仍未达标**：当前实现已改为完整prefix原子CPU预留、联合容量/SSD队列约束的有界多owner，并用native/no-APC同context cold prefill接入真实重算成本。本地319项单测通过，Qwen3-4B原生4096功能门禁完成真实三级恢复；但clean提交`b1eaaa7`的4096固定2 RPS诊断只有1.299 RPS吞吐、0.081 RPS goodput和6.25% SLO率。真实成本门禁拒绝了31次不如重算的SSD load，剩余短板已转为store/backing写放大与前后台I/O争用；不能宣称性能达标。详见`docs/analysis/2026-07-17-prefix-reservation-and-recompute-cost.md`。
2. **SSD故障覆盖仍不完整**：clean原生Linux已通过跨服务复用、定点checksum corruption、ENOSPC、publish窗口错误和load取消门禁，但仍缺真实short-write、进程crash、queue saturation和NVMe长压证据。
3. **进程拓扑待验收**：新主路径使用vLLM shared offload region，不再依赖legacy tensor单例；多进程、多GPU、TP/PP和多KV group仍缺正式矩阵。
4. **状态与遥测一致性风险**：catalog、payload、movement和指标是独立状态面，需要继续覆盖部分写入、重复回调、并发和错误路径。
5. **多模型和硬件覆盖有限**：当前功能证据集中在Qwen与NVIDIA环境，未能证明通用平台支持。
6. **策略消融未完成**：Ghost/FTRL、准入和强制驱逐已有开关，但缺少同条件原生Linux矩阵来量化组件贡献。
7. **MLT环境与ABI差异**：MLT默认`auto`并要求能力门禁和启动自检；canonical二维`torch.int8`只是字节页，不等于FP8。WSL effective engine为`wsl-safe-copy`；clean原生Linux单卡BF16的`auto/on`已分别由双向物理事件通过，但性能、多布局和多拓扑不能外推。
8. **跨服务持久化**：显式SSD root必须配合server启动前固定`PYTHONHASHSEED`和namespace身份。run2允许在复用旧key后继续持久化其他逻辑块；门禁按completed/skipped/evicted/rejected事件重放集合并核对索引与文件，corruption后还必须证明目标key缺席或已被有效重发布，不能用文件数、exact或quarantine单项代替。

### 可改进方向

1. **先完成状态机和SSD验证**：在扩展策略前完成迁移、恢复、错误和重启契约的测试。
2. **执行可复现消融**：锁定模型、压力、seed和重复次数，比较完整策略、各开关和基线。
3. **补齐多模型与硬件证据**：先明确支持范围，再逐步验证其他模型架构和平台。
4. **固化结果工件**：为指标增加环境元数据、版本和错误分类，形成可审阅的最终图表数据源。
5. **再评估预取、动态压缩和多GPU**：这些是后续优化方向，不应掩盖当前正确性边界。

## 13.比赛收获

本项目的主要收获是把操作系统中的分级存储、缓存替换、缺页回填、后台迁移和可观测性思想落到LLM推理系统中。KVCache管理不是单纯的模型优化问题，而是一个跨框架接口、GPU/CPU/SSD数据移动、异步状态机和策略学习共同作用的系统问题。

开发过程中，团队逐步建立了几个工程判断：

- 先跑通真实系统，再讨论算法收益。
- 正命中必须以真实payload可回填为准，不能只看catalog或vLLM内部`cached_tokens`指标。
- 高性能路径必须有保守fallback，否则很难在CUDA、WSL2和云端Linux之间稳定复现。
- Benchmark本身是系统的一部分，workload设计、GPU压力、网络环境和进程清理都会直接影响结论。
- 文档和问题记录不是附属材料，而是比赛评审理解系统演进和工程质量的重要依据。

DDL-SAVER最终形成了一套可运行、可解释、可复现的异构KVCache管理原型，为显存受限条件下的长上下文推理提供了一个面向操作系统赛题要求的实现路径。
