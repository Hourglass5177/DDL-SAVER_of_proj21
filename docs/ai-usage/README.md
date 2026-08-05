# AI辅助使用说明

本项目开发过程中合理使用了AI辅助工具。AI主要承担代码阅读、方案草拟、局部实现、测试补充、问题定位和文档整理等辅助工作；项目方向、架构取舍、代码合并、实验结论和比赛材料口径均由团队成员人工决定并复核。

更细的历史记录已归档到`archive/legacy/docs/ai-usage/`。本文件是面向比赛提交材料的汇总版，保留关键阶段、使用方式和人工复核原则。

## 使用工具

| 工具类型 | 使用方式 |
|----------|----------|
| ChatGPT/Codex类编程辅助工具 | 阅读代码、生成局部补丁、补充测试、整理README和复现说明 |
| Claude Code类本地代码辅助工具 | 多文件重构、模块迁移、并行审计、历史阶段文档整理 |
| 资料整理类大模型工具 | 辅助归纳赛题要求、参考资料和文档结构 |

AI工具均作为开发辅助使用。只有在团队成员明确授权任务范围后，工具才可执行提交或推送；架构取舍、正式实验采信、比赛结论和对外材料仍由团队成员复核。

## 协作分层

为控制不同模型的可靠性差异，项目将架构、跨进程状态、数据持久性、指标定义、benchmark方法和最终结论交由高可信代码审查与团队成员复核；Claude/DeepSeek类工具主要承担有明确验收条件的局部实现、测试、配置和文档维护。所有涉及受保护架构边界的修改均需人工或高可信审查后合并。具体长期规则由各执行环境本地且不纳入Git的`AGENTS.md`和`CLAUDE.md`维护；团队可共享的稳定规则必须另行沉淀到设计、复现或handoff规范中。

## 阶段性使用概况

| 阶段 | 人工工作 | AI辅助内容 | 复核方式 |
|------|----------|------------|----------|
| 仓库初始化 | 确定目录结构、Git协作方式、比赛材料组织 | 生成README、LICENSE、design、reproduction等初稿，搭建早期三级LRU模拟器骨架 | 人工确认比赛理解和目录结构，未引入第三方代码 |
| 模拟器和策略实验 | 设计core/memory/policy/workload/metrics模块和prefill/decode访问模型 | 按人工设计生成模拟器模块、策略接口和初始测试 | 人工审阅模块边界，跑通早期单元测试 |
| 加载/预取/压缩策略 | 设计LoadingPolicy、PrefetchPolicy、CompressionPolicy接口和消融矩阵 | 实现多种加载、预取、压缩策略，补充注册表、CLI和测试 | 队员审查策略公式、参数和消融口径，测试通过后合并 |
| 真实vLLM迁移 | 决定以vLLMConnector为透明集成边界，不修改vLLM源码 | 辅助适配BaseCachePolicy、Connector生命周期、payload store和真实smoke脚本 | 使用Qwen+vLLMsmoke验证，不把模拟器结论直接写成真实收益 |
| SAVER-v2控制面 | 确定catalog为唯一逻辑真相源，解决scheduler/worker实例隔离 | 辅助实现`SAVERCatalog`、movement、policy engine、class-level共享状态和回归测试 | 人工核查状态机语义，确保正命中必须有真实payload支撑 |
| SAVER-v2数据面 | 决定采用LMCache-derived数据面适配+SAVER控制面策略引擎 | 辅助实现`CpuTensorPayloadStore`、packed`KV_2LTD`、PinMemoryAllocator、GPUcopy adapter和MLT边界 | 通过`tests/test_saver`、MLT roundtrip和真实smoke验证，保留fallback |
| Benchmark与调试 | 确定以满足能力下限的AutoDL原生Linux动态实例作为正式环境，设计多workload和baseline | 辅助排查HF网络阻塞、GPU残留进程、矩阵缩进、packed层序、warmTTFT异常、Ghost反馈断链等问题 | 每条结论实时记录实际硬件、软件、命令、commit和输出目录，关键问题写入`BENCHMARK_PITFALLS.md` |
| 文档和比赛材料 | 决定报告结构、最终对比口径和数据占位策略 | 辅助压缩历史进展、重写README、整理复现说明、AI使用披露和目录说明 | 人工校对比赛要求、第三方来源、结果边界和语言风格 |
| 2026-07-13系统审计整改 | 要求先提交完整审计，再自动完成本地可修复项，AutoDL留项延后 | Codex类工具逐文件审计状态机、payload、SSD、在线学习和benchmark，补故障测试，执行WSL烟测并根据失败结果继续定位key与逻辑位置缺陷 | 首版审计单独提交；本地全量测试和真实Qwen烟测门禁；正式性能、PPT和最终披露留团队复核 |
| 2026-07-14原生offload主路径 | 人工确定数据层优先、MLT不能因故障长期关闭，并要求全面修复 | Codex类工具审计vLLM 0.23 Offloading API，实现完整块SSD、MLT门禁/自检、sticky admission、物理指标和故障测试，并反复运行WSL三级压力 | 干净提交40/40 exact recovery；任何CUDA/指标异常均修复后重跑；原生性能、策略和压缩留团队/AutoDL复核 |
| 2026-07-22数据面与仓库收敛 | 人工确定先完成数据层错误、结构性提优和服务级门禁，暂缓最终矩阵 | Codex主代理调度reader/tester/coder/architect审计主路径、legacy、测试、文档和原生门禁，形成执行计划并实施可复核的收敛 | 团队/Codex复核删除前置条件、受保护边界、完整单元回归和原生最小门禁；未运行的性能结论明确留空 |
| 2026-07-24主路径收尾 | 人工要求批量完成仓库简化、数据面补强和最终测试准入，不用频繁烟测驱动零碎修改 | Codex主代理调度architect/coder/tester/auditor完成依赖审计、runner职责拆分、identity codec、旧数据面退休和安全故障hook | 每批聚焦验证后统一回归；旧实现只在Git历史保留；最终性能矩阵继续由书面Go/No-Go门槛控制 |
| 2026-07-24文档收敛 | 人工要求完整更新、压缩和删除过时文档，并为新对话建立可靠入口 | Codex调度reader、architect和独立auditor核对代码、Git与证据，建立`current-status`，压缩progress/analysis/handoff并重写实验指南 | 链接、模块边界、仓库卫生、CLI帮助和diff检查通过；纯文档变化不重复全量系统测试，旧原文由Git保留 |
| 2026-07-26核心测试重建 | 人工否决旧测试精简结果，要求从生产合同重写不超过200项的核心集合 | Codex按人工指定使用Terra medium重建测试，再由主Agent和独立auditor补正缺失正例、真实异步停止、partial multi-KV-group和executor同步 | 最终核心集合保持低于200项；旧786项只留Git历史，测试计数按提交绑定，不冒充原生资格 |
| 2026-07-26至28数据层性能诊断 | 人工把吞吐和有效上下文置于首位，要求先测量再做结构优化，并禁止频繁全量安全回归 | Codex调度reader/coder/tester/architect/auditor实现容量/吞吐诊断、force-SSD/store-first门禁、数据链候选和固定A/B，按预锁定阈值淘汰无收益路线 | 多条候选改善物理移动或命中但没有吞吐收益，均保留No-Go；没有用表面指标越级启动最终矩阵 |
| 2026-07-28至29策略合并与原始事件对账 | 人工要求审计并合入`ljx-policy`、复核其原始结果，再追踪历史多出的34个CPU/非SSD块 | Codex审计策略合同和合并树，下载并对账两份scheduler/worker工件，补逐request/source双账和专用ghost-clock A/B runner；Spark只做机械只读文档漂移扫描 | 高能力reader/tester/auditor复核Spark与工件结论；`db4ba68`本地132项聚焦、199项收集及静态门禁通过，云端A/B未运行且无性能claim |
| 2026-08-05至06策略结构改革 | 人工将有效上下文和吞吐置于最高指标，要求保留在线适应性、停止Ghost-PACE微调，并独立改革workload/trace | Codex辅助审计v1–v12与前沿论文，实施`policy-workload.v1`八点suite、headroom v2、Ghost chain Signal和事务Ghost证据门控候选，按固定顺序运行逻辑Fast并整理Material Passport | 团队预先批准固定门与停止条件；LRU和候选各点单次顺序运行，增长对话负点修复后八点无退化；结果明确限制为analysis-only Candidate，不冒充原生四项指标 |

后续新增记录至少包含日期、使用工具/模型类别、人工任务、AI产出文件或提交、人工复核者、验证命令和未采信内容。阶段表只作公开摘要；含运行细节的证据进入`handoff/`或`docs/progress/`，不得记录凭证和隐藏推理。

## 典型AI辅助案例

### 1. 从模拟器到真实系统

早期AI辅助生成了三级缓存模拟器骨架和策略接口，但真实系统迁移由团队重新划定边界：以vLLMConnector接入，不修改vLLM源码。AI随后辅助检查模拟器代码和真实vLLM生命周期之间的差异，例如request状态、block id映射、payload保存时机和命中回填入口。

人工复核重点是避免把模拟器策略收益直接写成真实系统收益。只有真实Qwen+vLLMsmoke和benchmark验证过的结论，才进入项目主报告。

### 2. 控制面状态一致性修复

旧connector探索中多次出现catalog、payload store、tier ledger三套状态不一致的问题。AI辅助梳理调用链，定位`request_finished()`误标EVICTED、catalog缺少class-level共享、SSD movement混用逻辑key和layer key、payload完整性判断过早等问题。

该阶段曾以`SAVERCatalog`作为逻辑真相源并交叉检查payload。此实现已经退休；当前替代为
vLLM `SharedOffloadRegion`/tier manager拥有CPU primary状态，SAVER SSD catalog只描述
完整物理backing，正命中仍要求真实GPU load完成。

### 3. packed payload与LMCache-derived数据面

为了减少per-layer小拷贝，早期AI辅助实现了direct packed payload、`KV_2LTD`布局、MLT
H2D/D2H适配和C++批量copy fallback。实现过程中暴露过MLT默认打开后exact_match不稳定、
层序错位和CUDA stream同步风险。

direct packed、packed unpack和`BatchedCppCopyAdapter`已经随旧数据面退休。当前人工决策是
保留`SAVEROffloadingSpec`/canonical shared region，并只在`mlt_handler.py`通过显式能力、
正确性和相对性能门禁调用LMCache公开MLT；否则回退vLLM native handler。任何路径仍不能在
未真实回填前返回正命中。

### 4. Benchmark问题定位

AutoDL环境中曾出现网络阻塞、vLLM子进程残留、GPU显存僵尸进程、矩阵跳过、所有模式同时hang等问题。AI辅助整理排查路径和补丁，尤其是区分服务器子进程和benchmark客户端进程的环境变量差异，发现tokenizer在客户端侧访问huggingface.co会阻塞。

人工复核要求所有benchmark问题先用native或LMCache-cpu做隔离，再判断是否属于SAVER路径；最终记录到`experiments/BENCHMARK_PITFALLS.md`。

### 5. 文档整理和材料收敛

AI辅助将大量阶段性记录压缩成当前README、`docs/progress/README.md`和`docs/reproduction.md`。团队人工决定最终文档口径：正式对比覆盖DDL-SAVER、LMCache-cpu、vLLM APC和无APC native。APC既是GPU-only前缀缓存基线，也是有效工作集扩展的分母；native是无复用吞吐基线。最终数据只能来自同一最终提交、同一物化trace和统一资源/SLO合同，不能沿用旧矩阵清洗值。

### 6. 2026-07-13审计与失败驱动修复交互摘要

团队成员要求Codex类高可信代码工具先生成完整审计报告并独立提交，再按报告自动修复本地可完成项，跳过必须在AutoDL验证的性能工作。AI完成源码、测试、实验指南和比赛口径审计；首版报告的历史位置与状态见`docs/analysis/historical-evidence-index.md`，对应提交为`a35b55e`。

整改阶段由AI生成并审查补丁、补充故障测试并运行WSL烟测。首次运行虽然18/18请求成功但`exact_match=false`；AI没有采信表面成功，而是继续追踪到跨请求last-token fallback误加载KV，随后修复scheduler/worker key和逻辑位置问题。后续审计又发现这些旧WSL工件只在报告层标记Qwen3-1.7B，EngineCore实际加载默认Qwen3-0.6B，因此主动撤销模型级结论。修复runner和三级链路后才取得实际模型的开发证据。该历史已压缩到`docs/progress/001-foundation-and-legacy-evolution.md`；它不能覆盖当前主路径。

该摘要不包含凭据、原始私密对话或模型内部推理。团队仍需在最终设计文档和答辩PPT中按比赛格式列出AI工具/模型名称、使用场景、代表性成果、人工复核方式和对应提交。

## 人工决策边界

以下内容由团队人工确定：

- 赛题理解和系统目标：GPU-CPU-SSD三级异构KVCache管理。
- 集成原则：不修改vLLM源码，通过Connector透明接入。
- 架构路线：vLLM原生Offloading生命周期+SAVER自研策略/三级事务，并通过显式adapter复用LMCache-derived MLT与页锁定原语。
- 策略核心：Ghost引导的负熵正则乘法权重、可观测信号、准入门控、分级保护和确定性LRU fallback。
- 测试口径：真实Qwen+vLLM结果优先，单元测试只说明代码正确性，不单独代表系统收益。
- 比赛材料：正式对比对象、数据呈现方式、第三方来源披露和最终报告语言。

## 复核和验证原则

- AI生成或辅助修改的代码必须经过人工审查后提交。
- 所有关键修改至少运行相关单元测试；涉及真实推理的修改必须跑smoke或记录未跑原因。
- benchmark结论必须记录环境、命令、commit和输出目录。
- 不把LMCache策略路径收益写成SAVER收益。
- 不把vLLM内部`cached_tokens`直接当作SAVER命中率。
- 对LMCache-derived代码、论文资料和第三方实现保留来源说明。
- 失败尝试也需要记录，避免后续重复踩坑。

当前主线验证：

```bash
python -m pytest tests/test_saver -q
```

具体一次运行的提交、环境、命令和结果工件应记录在`handoff/`或阶段报告，避免本披露文档中的测试计数随提交漂移。

## 归档记录索引

详细历史记录保存在`archive/legacy/docs/ai-usage/`，其中较有代表性的记录包括：

- `2026-06-01-init-repo.md`：仓库初始化、文档骨架和早期模拟器。
- `2026-06-15-simulator-implementation.md`：三层KVCache模拟器实现。
- `2026-06-21-loading-policy.md`：加载策略接口、在线学习加载策略和消融框架。
- `2026-06-23-compression-real-system.md`：压缩策略真实系统移植和LMCacheSerde调研。
- `2026-06-23-comprehensive-audit-and-docs.md`：多轨代码审计和文档批量整理。
- `2026-06-24-saver-real-system.md`：SAVER真实系统迁移、WSL2修复和审计修复。
- `2026-06-25-saver-v2-correctness-repair.md`：SAVER-v2正确性和数据面修复。
- `2026-06-26-saver-direct-packed-payload.md`：direct packed payload和MLT尝试记录。

这些归档记录用于证明AI辅助过程的连续性和可追溯性；当前提交材料以本汇总文档为主。
