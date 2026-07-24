# DDL-SAVER：面向AI推理负载的异构KVCache存储管理系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading & **R**eduction
—— 数据驱动的异构层级化情境自适应KVCache驱逐、加载与压缩策略

本项目面向2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`：面向AI推理负载的异构存储管理系统优化。

当前代码能力、证据边界和后续原生门禁以[仓库收尾执行计划](docs/analysis/2026-07-24-repository-closeout-execution-plan.md)、[决赛高级计划](docs/advanced_plan.md)和[复现说明](docs/reproduction.md)为准。提交`8c01b26`及其前置提交已完成新一轮原生Linux故障、并发恢复、部分prefix和锁定v2 trace最小资格；这些功能证据不构成正式性能收益、多模型或多拓扑证据，最终矩阵仍被冻结。

**队伍名：** MustSaveDDL，华中科技大学

**成员名单：** 高致远，沈茜琳，李金轩

**演示视频资料：**

```
通过网盘分享的文件：OS赛-功能赛-Proj21-MustSaveDDL-demo展示资料
链接: https://pan.baidu.com/s/1458Wuj552X5El_OrmthtLw?pwd=j6yt 提取码: j6yt
```

DDL-SAVER的目标是在不修改vLLM源码的前提下，为大模型推理过程中的KVCache构建GPU-CPU-SSD三级异构存储管理系统。当前主路径通过可解释的SAVER策略接口、准入门控、完整块迁移和能力门禁的GPU传输，探索显存受限场景下长上下文与共享前缀负载的可复用能力；压缩算法仍在离线研发，但当前没有服务级压缩入口或收益结论。

## 1.目标描述与项目概述

现代LLM推理的KVCache随上下文长度线性增长。在agent、工具调用、长文档问答和多轮对话场景中，KVCache可能成为比模型权重更紧张的显存资源。赛题要求系统能够理解KVCache访问模式，基于模型结构和输入特征自适应迁移，并以透明方式接入主流推理框架。

DDL-SAVER围绕这个要求实现了四个核心能力：

- 透明集成：使用vLLM内置`OffloadingConnector`加载out-of-tree `SAVEROffloadingSpec`，不修改vLLM源码。
- 三级存储：在GPU显存、CPU页锁定内存和SSD之间跟踪、迁移和回填KVblock。
- 策略接口：通过`PolicySignals`/`SAVERDecision`请求准入、保护、驱逐和降级；策略收益尚未形成正式结论。
- 数据面优化：复用vLLM canonical shared offload region，以能力门禁接入已安装LMCache提供的`multi_layer_kv_transfer`，并使用有界staging池与安全fallback。

当前唯一主线是`src/integration/vllm/offloading/`中的`SAVEROffloadingSpec`，runner模式为
`saver-offload`。它复用vLLM公开的canonical CPU offload和tiering生命周期，自研完整块SSD
后端、命名空间、准入/替换适配和run-scoped telemetry，并以LMCache的
`multi_layer_kv_transfer`作为能力门禁优化。旧`SAVERConnector`/`SAVERConnectorV2`数据面
已从活跃源码和CLI退休；历史实现、测试结论与归属保留在Git和阶段报告中。

## 2.赛题分析和相关资料调研

赛题明确给出五个评价维度：性能提升、系统开销、通用性、创新性和工程质量。我们据此将系统目标拆成以下可验证问题：

- 性能提升：最终将在相同trace、资源和SLO下比较SAVER、LMCache-cpu、vLLM APC和native vLLM；APC是GPU-only工作集基线，native是无复用吞吐基线。当前最终矩阵仍冻结。
- 系统开销：统一记录进程树CPU、RSS、GPU显存归属、SSD/进程I/O、分段迁移延迟、启动和采样开销；缺失值写`N/A`而不是0。
- 通用性：先验收单卡Qwen主线，再按不同模型、KV geometry、GPU能力和拓扑逐级扩展；尚未运行的组合不算已支持。
- 创新性：Ghost/FTRL、准入、保护和对抗workload已有实现与可观测合同，但相对LRU的稳定收益仍待数据门禁通过后验证。
- 工程质量：以完整单元回归、真实vLLM最小门禁、run-scoped工件和一致文档为基础；不再维护会直接生成比赛结论的旧矩阵捷径。

调研和对比对象包括：

- LMCache：成熟的CPU/SSDoffload和GPU传输实现，是本项目主要工程基线，也是底层数据面改造的重要来源。
- vLLMAPC：既是vLLM内部GPU前缀缓存机制，也是正式GPU-only工作集容量基线；它不提供CPU/SSD外部层，因此速度、容量和资源开销必须分项解释，不能只比较单一TTFT。
- SGLangHiRadixTree等前缀缓存系统：强调prefix共享结构，对本项目workload设计有参考价值。
- KVCache压缩相关工作：支撑per_tensor、per_channel、per_token和KIVI风格量化实现。

第三方边界说明：

- vLLM遵循Apache-2.0，本项目只通过公开Connector接口集成。
- LMCache遵循Apache-2.0；主路径在`src/integration/vllm/offloading/mlt_handler.py`调用已安装包的公开`multi_layer_kv_transfer`能力。当前复用边界与已退休适配代码的历史来源说明见`docs/lmcache-integration-boundary.md`和`third_party/README.md`，不等同于直接使用原版LMCacheConnector。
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
src/saver/ shared-policy
  runtime/policy_engine 准入和加载建议
  engine/eviction       Ghost+FTRL候选评分
  scoring/              可观测信号、GhostTracker、FTRLLearner

offline algorithms
  compression量化与质量评估（尚无服务入口）
```

### 3.1控制面

主线复用vLLM scheduler拥有的`TieringOffloadingManager`和ref/protected规则。SAVER在该边界增加logical block级sticky admission和advisory replacement；策略只选择候选，不直接篡改共享区、SSD索引或vLLM block状态。

### 3.2数据面

CPU主层使用vLLM `SharedOffloadRegion`的canonical完整block表示；SSD次层以不可变完整block文件、checksum、SQLite WAL索引和原子发布实现持久化。run-scoped路径按CPU压力延迟backing，跨服务路径保持eager持久化；SSD按完整块并行读写，但load始终在同一job全部校验成功后才提交CPU目标，再通过MLT或安全fallback回填GPU。MLT主机侧重排可由不依赖PyTorch C++ ABI的窄C++共享库执行，状态机、SSD和CUDA生命周期仍由原实现管理。详细事务和失败行为见`docs/design.md`。

### 3.3策略面

现有策略通过`PolicySignals`接收只读、可溯源的scheduler信号，并通过
`SAVERDecision`请求CPU准入、SSD backing或promotion；它不能直接修改payload、索引、
ref count或异步任务状态。信号包含canonical位置与大小、真实访问/复用、活跃和已完成
owner、共享度与依赖范围、CPU/SSD驻留和压力、后台队列，以及有样本时的实测store、load、
recompute成本。观测不到的字段保持`None`，不得伪装为0。

GhostTracker只记录真实逐出，并在同一canonical内容再次ready时产生反馈。`is_complete`、
共享度、recency、访问次数和依赖范围已有真实来源，不再把`complete`描述成死特征；但
APC同请求覆盖仍不可用，在线策略相对LRU的稳定收益也尚未验收。正式材料不得把特征数量
本身写成创新收益。完整字段、来源和失败语义见`docs/policy-contract.md`，该部分由ljx在
数据门禁之后继续优化和消融。

### 3.4压缩面

压缩模块位于`src/saver/compression/`，但尚未作为在线压缩算法接入SSD主路径。
`saver-offload`当前只提供identity codec，避免把离线算法误写为冷层压缩收益。在线压缩由sql
后续在主路径完整块codec边界实现，并单独做质量、物理压缩比、恢复和资源门禁。

## 4.开发计划

当前按“数据层错误与结构性提优→服务级门禁→策略/压缩→兼容性→最终矩阵”的顺序推进：

1. 收敛唯一`saver-offload`主路径、legacy/diagnostic/generated边界和仓库入口。
2. 闭合restart、故障、shared-flight并发、部分prefix、资源预算和物理指标证据。
3. 用少量同配置定点继续消除TTFT、goodput、SLO和SSD写放大的结构性短板。
4. 数据合同稳定后并行优化在线策略，并把压缩迁入主SSD完整块codec边界。
5. 补多模型、GPU能力和拓扑fallback，再解冻四项指标、系统开销和适应性正式矩阵。

详细完成条件、分工和停止规则见`docs/advanced_plan.md`。

## 5.比赛过程中的重要进展

开发过程中经历了从模拟器到真实vLLM系统的多次重构，重要阶段如下：

- 阶段一：构建基础模拟器和策略雏形，明确KVblock、tier、eviction和workload抽象。
- 阶段二：验证vLLM、LMCache和Qwen模型环境，确认Connector是透明集成的合适切入点。
- 阶段三：实现SAVERConnectorv1，打通文件payload、内容hashBlockKey和正命中判断。
- 阶段四：实现SAVERConnectorV2，使用进程内memory store替代热路径`.pt`文件，减少序列化开销。
- 阶段五：引入packed payload和MLT/GPUcopy adapter，解决per-layer传输过多的问题。
- 阶段六：修复catalog双账本、scheduler/worker实例隔离、Ghost+FTRL断链等控制面问题。
- 阶段七：加入准入门控、分级保护、低GPU确定性LRU和压缩模块，提升稳定性和可解释性。
- 阶段八：重构benchmark和指标合同；旧矩阵结果随后因工作集、物理命中和资源证据不充分而撤销，当前统一入口为`run_competition_metrics.py`。

关键问题和修复详见`experiments/BENCHMARK_PITFALLS.md`。该文档记录了从AutoDL网络、GPU僵尸进程、MLT兼容性、packed层序、catalog状态机到warmTTFT异常的完整排查过程。

## 6.系统测试情况

### 6.1单元测试

当前主线测试集中在`tests/test_saver/`：

```bash
python -m pytest tests/test_saver -q
```

测试数量和结果以当前提交的命令输出为准；单元测试不能替代原生Linux的三级恢复、持久化或性能证据。

测试覆盖：

- block规划和内容hash key生成
- 完整块CPU/SSD事务、codec、restart和corruption
- prefix准入、promotion、shared-flight、部分恢复和策略合同
- MLT/native能力、fallback和双向传输合同
- OffloadingSpec save/load、正命中语义和越界防护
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

# 四项比赛核心指标编排器（当前只用于审阅参数与工件合同）
python experiments/run_competition_metrics.py --help
```

正式goodput不再临时生成prefix-repetition请求。runner先用本地tokenizer物化带manifest和
SHA256的RAG/对话/Agent/代码扫描/多租户trace，全部connector固定回放，并把逐请求输出
digest、phase指标、CPU/RSS/GPU/进程I/O与SLO边界共同作为证据。当前阶段冻结最终矩阵、
goodput与容量搜索；截至当前提交尚无新一轮原生Linux结果，不据此宣称性能提升。

上述 smoke 只检查启动和输出正确性。主 `saver-offload` 的真实三级恢复必须使用能触发驱逐的 workload，并添加 `--require-offload-roundtrip`；MLT 双向恢复使用 `--require-mlt-roundtrip`。`SAVER_LOAD_VERIFY=1` 本身不会强制主路径恢复。

### 6.3 证据边界与最终测试状态

历史`experiments/final_result/`工件及其性能、命中率、上下文和压缩结论已撤销并移除：
旧比较没有固定相同请求集合，命中率不是物理计数，且上下文扫描受错误`max_model_len`约束；
其中APC-first运行也没有证明SAVER外部恢复。撤销原因、删除范围和重新开始正式测试的门槛
保留在[仓库收敛与门禁计划](docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md)。

当前只保留有完整工件边界的功能事实：指定历史clean提交已完成单卡Qwen的完整块三级恢复、
restart/corruption与MLT定点门禁；当前工作树仍须按同一合同重跑原生Linux资格。没有固定
trace、配对baseline、物理外部恢复、正确性和资源归属的结果不得用于KV命中率、访问延迟、
有效上下文扩展、goodput或系统开销结论。

## 7.历史问题与当前边界

项目中最重要的问题不是单点bug，而是系统链路上的状态不一致。以下前半部分是legacy
connector阶段的排障历史，不能直接解释当前`SAVEROffloadingSpec`主路径；当前路径的事实
以`docs/design.md`和最新analysis/progress为准。

- AutoDL无代理导致HuggingFace访问阻塞：为客户端tokenizer设置`local_files_only=True`、`HF_ENDPOINT`和超时fallback。
- vLLM子进程残留占用GPU：benchmark为自己启动的服务保存PID、创建时间和进程组，只清理登记对象；不再全局`pgrep/fuser`强杀同机任务。
- legacy catalog和payload store双账本：历史实现要求命中前交叉验证；当前主路径改由vLLM primary状态、SSD catalog和movement事件对账。
- legacy scheduler/worker实例隔离与packed层序错位：曾通过进程级共享状态和稳定layer顺序修复；这些不是当前shared region的所有权模型。
- legacy warmTTFT放大：曾由重复`.cpu()`和重复保存引发；当前路径改用canonical shared region、prefix级准入和有界后台backing，仍须原生定点提优。
- Ghost+FTRL反馈断链：已补真实owner/access/eviction来源和确定性LRU回退，但策略相对收益尚未验收。
- MLT和CUDA stream风险：当前由能力、正确性和相对native启动性能三重门禁选择effective engine；fallback不能被报告为MLT收益。
- restart与并发恢复：当前使用完整块事务、checksum、run/restart分离、prefix预留和shared flight；short-write与queue saturation已在clean原生Linux通过service-safe门禁；真实进程crash仍是缺口。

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
| `src/integration/vllm/offloading/` | 当前`SAVEROffloadingSpec`主路径、CPU/SSD tier、MLT handler和指标 |
| `src/integration/vllm/`其余文件 | legacy Connector、workload构造和兼容工具；不新增主数据面能力 |
| `src/saver/runtime/` | 主路径共享policy engine，以及冻结的legacy catalog/movement组件 |
| `src/saver/engine/` | Ghost/FTRL eviction engine和legacy coordinator |
| `src/saver/scoring/` | 可观测策略特征、GhostTracker、FTRLLearner |
| `src/saver/dataplane/` | 主路径可选C++主机页快路径和LMCache-derived原语，以及legacy内存/GPUcopy组件 |
| `src/saver/storage/` | legacy GPU/CPU/SSD存储实现；新增tier能力不得进入此处 |
| `src/saver/compression/` | 尚未接入主SSD路径的KVCache量化算法和质量工具 |
| `src/saver/telemetry/` | SAVERMetrics指标采集 |
| `src/runtime/` | 维护中的benchmark、分析和WSL启动适配；`saver_bench.py`是主要功能runner |
| `tests/test_saver/` | 当前主线单元测试 |
| `configs/` | benchmark和消融配置 |
| `experiments/` | 测试指南、trace/正式指标编排脚本，以及被忽略的run-scoped生成输出 |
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
| 真实推理/benchmark | 启动vLLM0.23.0、LMCache0.4.7和可配置HF模型，先运行smoke与原生数据门禁；就绪后才运行正式矩阵 | `requirements-inference.txt`+`requirements.txt` |

已验证的主力环境：

- Python3.12
- vLLM0.23.0
- LMCache0.4.7
- PyTorch2.11.0+CUDA13.0（由vLLM安装时自动选择）
- 开发环境：WSL2，仅用于规定参数下的smoke和回归；实际设备随执行环境记录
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
- **多轮Agent对话**：智能体在工具调用过程中反复访问历史KVCache，不同工具路径产生不同的复用模式；SAVER用这类trace验证Ghost/FTRL能否形成可归属反馈，收益仍待正式对照。
- **代码审查与长文档分析**：一次加载完整代码库或长PDF并多次查询不同段落，适合验证选择性恢复；在线压缩接入主路径前不宣称压缩收益。
- **显存受限的单GPU服务**：CPU/SSD层可能扩大可复用工作集，但是否改善上下文能力或goodput必须按具体硬件和资源开销报告，不能从功能闭环外推。

主要优势：

| 维度 | 说明 |
|------|------|
| 透明集成 | 基于vLLM公开OffloadingConnector/OffloadingSpec接口，零源码修改，与现有vLLM生态兼容 |
| 可解释策略 | 真实`PolicySignals`→Ghost追踪→FTRL在线学习，决策、反馈和不可用信号可追溯；收益待验收 |
| 三级控制面 | 实现GPU、CPU、SSD的目录、迁移和驱逐路径；SSD压力、故障和恢复验证仍是当前重点 |
| 数据面优化 | canonical shared region、multi_layer_kv_transfer、窄C++主机页pack/unpack、有界页锁定staging池和安全fallback |
| KVCache压缩 | 保留KIVI与per-tensor候选算法；尚未进入主SSD codec边界，不能作为当前数据面能力 |
| 对抗workload | 提供prefix分叉、recency陷阱和一次性噪声等工作负载，用于后续策略消融而非预设收益结论 |

## 12.不足之处与可改进点

### 当前不足

1. **性能尚无正式结论**：P0-P7整改与功能资格已经完成；当前提交的2048/4096短diagnostic没有数量级退化，但锁定v2低压trace复验暴露promotion竞争路径固定等待约30秒才fail-open，learn/shift/recall尾延迟严重。当前候选已将reserve前等待改为成本/竞争感知的有界FIFO fail-open，并与active-I/O watchdog分离；它仍需最小原生回归确认。C8保持No-Go，现有connectivity不能证明goodput、容量、策略收益或比赛四项指标达标，正式矩阵、goodput、容量搜索和消融继续冻结。
2. **SSD故障覆盖仍不完整**：clean原生Linux证据已覆盖跨服务复用、定点checksum corruption、ENOSPC、publish窗口错误、load取消、partial short-write和queue saturation；真实进程crash和NVMe长压仍未完成。
3. **进程拓扑待验收**：新主路径使用vLLM shared offload region，不再依赖legacy tensor单例；多进程、多GPU、TP/PP和多KV group仍缺正式矩阵。
4. **状态与遥测一致性风险**：catalog、payload、movement和指标是独立状态面，需要继续覆盖部分写入、重复回调、并发和错误路径。
5. **多模型和硬件覆盖有限**：当前功能证据集中在Qwen与NVIDIA环境，未能证明通用平台支持。
6. **策略消融未完成**：Ghost/FTRL、准入和强制驱逐已有开关，但缺少同条件原生Linux矩阵来量化组件贡献。
7. **MLT环境与ABI差异**：MLT默认`auto`并要求能力门禁和启动自检；canonical二维`torch.int8`只是字节页，不等于FP8。WSL effective engine为`wsl-safe-copy`。历史clean提交曾取得`auto/on`双向物理事件；当前候选在同一原生Linux单卡BF16环境中，`on`完成双向三级roundtrip，而`auto`因MLT/native启动比值1.527高于1.25阈值正确回退native。功能资格不能外推为性能、多布局或多拓扑收益。
8. **跨服务持久化**：显式SSD root必须配合server启动前固定`PYTHONHASHSEED`和namespace身份。populate要求同服务完整三级闭环；restart reuse允许零新写入，但必须证明run1 key的物理SSD read→GPU load；corruption还要证明目标被拒绝、未损坏key继续恢复，损坏key只有完成有效重发布后才能再次命中。门禁按completed/skipped/evicted/rejected事件重放集合并核对索引与文件，不能用文件数、aggregate promote、exact或quarantine单项代替。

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
