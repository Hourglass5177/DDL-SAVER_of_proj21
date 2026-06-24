# proj21开发总规划

## 0. 文档定位

本文是proj21后续开发的总规划文档，面向当前团队内部协作使用。主要内容为赛题分析、技术路线、模块边界、分工、工作流、模拟与测试方式和学习材料等。

**2026-06-24状态覆盖说明**：本文保留总体规划和模块背景，但当前工程主线已从“vLLM+LMCache扩展优先”升级为“自有GPU/CPU/SSD三级存储系统+vLLM `KVConnectorBase_V1`集成”。最新状态以`docs/handoff/current.md`、`docs/handoff/model-handoff.md`、`docs/progress/025-saver-payload-pipeline.md`和`docs/progress/026-saver-file-payload-hit.md`为准。当前已完成单元测试机制闭环，尚未完成真实Qwen/vLLM端到端收益验证。

我们的主要任务不仅是部署和复现现有工程方案，而是在现有方案基础上进行以下改进：

1. 驱逐算法：管理KV Cache应该留在GPU、降到CPU，还是落到外存。
2. 加载算法：决定什么时候加载、加载多少、如何减少带宽瓶颈。
3. 稀疏化/压缩：减少KV Cache占用量和传输量。

三条线都值得尝试，但不能平均用力。当前工程优先级是：**先跑通vLLM+LMCache和动态Connector；加载/传输作为第一条可落地优化主线，驱逐/放置作为并行策略主线，稀疏化/压缩先调研和模拟。**

## 1. 赛题分析

### 1.1 我们到底要解决什么问题

LLM推理时，模型会把历史token对应的Key和Value保存下来，后续生成新token时直接复用，这部分数据叫KV Cache。它的好处是避免每一步都重新计算完整历史上下文；坏处是上下文越长，KV Cache越大。

在普通短对话里，这个问题不明显。但在下面这些场景里，KV Cache会迅速变成显存瓶颈：

- 多轮对话：历史消息越来越长，很多prefix会反复参与后续生成。
- RAG长文档问答：多个问题共享同一篇长文档prefix。
- agent/tool workflow：系统prompt、工具说明、检索结果、执行历史会反复出现在上下文里。
- 长上下文任务：8192、32768甚至更长的上下文会让KV Cache线性增长。

所以本项目的目标不是训练模型，也不是从零写一个LLM。我们要做的是：**在GPU显存、CPU内存、外存之间管理KV Cache，让有限显存尽可能服务更长上下文和更多请求。**

### 1.2 为什么现有方案还不够

现有推理框架已经有很多基础能力，比如vLLM的PagedAttention和Automatic Prefix Caching，SGLang的RadixAttention，LMCache的多后端KV Cache卸载。但这不意味着赛题已经没有空间。

已有系统常见不足包括：

- LRU类策略只看最近访问，不理解prefix共享、agent流程和未来复用。
- 固定粒度加载可能一次搬太少，导致频繁传输；也可能一次搬太多，浪费带宽和GPU空间。
- CPU/外存offload可以降低显存压力，但迁移延迟和PCIe/存储带宽可能成为新瓶颈。
- 只做缓存复用不能减少KV Cache本身体积，长上下文下仍然会被容量限制卡住。
- 真实推理系统里，计算、传输、调度、batching互相影响，单点优化不一定直接带来端到端收益。

因此，我们的比赛工作要分成两部分：

- 用已有系统建立基线：知道vLLM、LMCache、SGLang能做到什么。
- 针对缺陷提出改进：驱逐、加载、稀疏化/压缩，最后做组合和消融实验。

### 1.3 评分项如何对应到项目任务

比赛评分不是只看能不能跑，而是看系统是否有清楚的目标、实现、对比和演进过程。

| 评分项 | 我们需要体现的内容 |
| --- | --- |
| 性能提升 | 相比LRU、vLLM APC、LMCache默认策略，在命中率、TTFT、吞吐、延迟上有可解释提升 |
| 系统开销 | 记录迁移次数、迁移字节数、CPU内存、GPU显存、策略计算开销 |
| 通用性 | 模拟器支持多工作负载；真实验证优先选vLLM+LMCache，SGLang作为对比 |
| 创新性 | 自研驱逐、加载、稀疏化/压缩组合，而不是简单复现已有工具 |
| 工程质量 | 代码结构清楚、脚本可复现、文档持续更新、提交记录真实 |

## 2. 总体技术路线

### 2.1 四层路线

第一层：模拟评估平台。

先用轻量模拟器做策略比较。模拟器不跑真实模型，只模拟KV block访问、三级存储、驱逐、加载、预取和压缩率。它的价值是开发快、变量可控、便于解释策略为什么有效。

第二层：真实系统基线。

跑通vLLM Automatic Prefix Caching、vLLM KV offloading、LMCache CPU/file offload。它们是对照组，不是最终创新点。我们要知道强基线在哪里，后面才知道自研策略有没有意义。

第三层：策略改进。

围绕学长建议做三条策略线：

- 驱逐策略：决定谁留在GPU，谁降级。
- 加载策略：决定何时加载、加载多少、是否预取。
- 稀疏化/压缩：决定是否减少KV Cache大小和传输量。

每条线都先在模拟器里验证，再选择收益明确、实现风险可控的部分接入真实评测。

第四层：组合与消融实验。

最后不是把功能简单堆在一起，而是比较以下组合：

- baseline；
- 仅驱逐；
- 仅加载；
- 仅稀疏化/压缩；
- 驱逐+加载；
- 驱逐+加载+稀疏化/压缩。

组合效果不好也要记录。系统优化本来就有权衡，失败实验可以说明我们不是只挑好看的数字。

### 2.2 当前默认路线

当前默认主路线是：

```text
vLLM PagedAttention/APC真实基线
  -> vLLM+LMCache CPU/file offload真实基线
  -> 固定vLLM、LMCache和模型版本
  -> 采集KV Cache事件与真实请求指标
  -> 将模拟器对齐vLLM KV事件和Connector生命周期
  -> LRU/LFU/FIFO/Random与LMCache默认策略基线
  -> 自研驱逐、加载和预取策略
  -> 通过动态KV Connector或LMCache扩展接入真实系统
  -> 压缩/稀疏化对照
  -> 组合实验和答辩主线
```

路线调整后的原则是：**不重写PagedAttention，不从零实现完整LMCache，也不让模拟器成为最终系统。** vLLM负责模型推理、调度和GPU内PagedAttention；LMCache作为成熟的多级KV Cache基线和数据移动参考；本队主要在Connector边界、策略层和评测层增加可验证的改进。

模拟器继续保留，但定位改为“策略试验台”。它必须复用真实系统的事件语义和关键参数，先快速筛选策略，再把收益明确的策略接入真实系统。当前自定义的`prefill/decode/finish + block_ids`格式可以保留为兼容输入，但不再作为最终接口标准。

## 3. 系统模块拆分

### 模块A：访问轨迹与工作负载模块

负责人建议：沈茜琳主负责，李金轩复核。

这个模块同时服务真实benchmark和模拟器。工作负载首先是可发送给vLLM的请求序列；trace是vLLM/LMCache运行后产生或由同一规则合成的KV Cache事件流。不能先随意定义一套与vLLM无关的block id，再把它称为真实trace。

任务：

- 设计可直接发送给vLLM的多轮对话、RAG文档问答、agent工具调用、长上下文和Zipf压力工作负载。
- 使用与目标模型一致的tokenizer，显式控制prefix长度、共享比例、请求到达时间和输出长度。
- 优先对齐vLLM的`BlockStored`、`BlockRemoved`、`AllBlocksCleared`事件，包括block hash、parent hash、token ids、block size、medium和group信息。
- 额外记录Connector决策所需的lookup、matched tokens、load、store、finish和传输结果；这些扩展事件必须与真实API调用点一一对应。
- 合成trace与真实trace使用同一个schema；合成数据只负责扩大场景和控制变量，真实事件负责校准。
- 记录每种工作负载的参数、含义、对应真实场景和评测目的。

产出：

- 工作负载生成和发送说明；
- KV事件schema及小型示例trace；
- vLLM/LMCache事件采集脚本或操作说明；
- 工作负载对比表；
- 每种trace对应的评测目的；
- 后续用于报告和PPT的场景图。

验收：

- 每种trace都能说明“对应什么LLM推理场景”；
- 至少有一个trace能稳定暴露LRU不足；
- trace参数可配置，不需要改代码才能换规模；
- 同一份事件流能被记录器、模拟器和分析脚本读取；
- 至少采集一份来自真实vLLM+LMCache运行的事件trace。

### 模块B：多级存储模拟器模块

负责人建议：高致远主负责，李金轩辅助架构。

这个模块是策略试验台，不是vLLM或LMCache替代品。它不运行模型、不模拟attention kernel，只重放与Connector对齐的事件，比较多级缓存策略。

任务：

- 将当前请求私有`block_id`模型扩展为内容可识别的block/chunk模型，支持hash、parent hash、token范围、共享引用和所在medium。
- 区分vLLM page/block粒度与LMCache传输chunk粒度；默认参考vLLM每block 16 tokens、LMCache每chunk 256 tokens，但均可配置。
- 支持读取vLLM KV事件和本队扩展Connector事件，同时保留旧trace兼容层。
- 支持GPU显存、CPU内存、外存三级容量。
- 加入访问延迟、带宽、迁移字节数、block大小、加载批量大小等参数。
- 支持不同策略以插件形式切换。
- 统一输出JSON或CSV结果，便于后续绘图和写报告。
- 区分冷启动miss、GPU hit、CPU hit、storage hit。
- 记录迁移方向，例如GPU->CPU、CPU->storage、storage->GPU。
- 标记模拟器限制，避免把模拟结果直接等同于真实模型结果。

产出：

- 可配置模拟器；
- baseline实验脚本；
- 策略对比结果；
- 模拟器限制说明；
- 第一批实验图表的数据源。

验收：

- 能复现实有LRU结果；
- 能重放真实vLLM/LMCache KV事件；
- 能一条命令切换策略和trace；
- 能输出统一格式指标；
- 能支撑至少三种策略对比。

### 模块C：驱逐策略模块

负责人建议：李金轩主负责，高致远实现对比实验。

这是并行策略主线之一。驱逐策略回答的问题是：GPU或低层缓存空间不够时，应该赶走谁或把谁降级？

基础对照策略：

- LRU：最近最少使用。
- LFU：访问频次最低。
- FIFO：最早进入缓存。
- Random：随机驱逐。
- Static priority：按层、prefix类型或任务类型给固定优先级。

自研方向：

- prefix共享优先：共享prefix越多，越不应该被赶出GPU。
- 复用距离估计：预计很快会再次访问的块优先保留。
- 层级感知：从GPU降到CPU和从CPU降到外存的代价不同。
- 迁移代价感知：大块、远层、慢介质的迁移惩罚更高。
- 任务场景感知：RAG、agent、多轮对话的访问模式不同，策略参数应能调整。

注意：开发计划文档不写死具体公式。后续实现时可以用可配置打分函数承载这些因素，例如复用价值、共享度、迁移代价和块大小，但具体权重需要实验确定。

产出：

- 基础策略对比；
- 自研驱逐策略原型；
- 驱逐策略消融实验；
- “为什么LRU不够”的实验例子。

验收：

- 至少在RAG或agent trace中显著优于LRU；
- 能解释收益来自prefix共享、复用估计还是迁移代价；
- 在随机trace中不能比基础策略差太多；
- 报告中能讲清楚策略动机，而不是只报数字。

### 模块D：加载与预取模块

负责人建议：高致远主负责，沈茜琳负责资料整理。

这是第一条可落地优化主线。LMCache论文已经证明小page传输会严重浪费带宽，因此加载策略直接回答：发现KV Cache在CPU或外存时，是否值得加载、什么时候加载、聚合成多大的chunk？

任务：

- 比较固定粒度加载和自适应加载。
- 支持单KV block加载。
- 支持prefix段批量加载。
- 支持预测窗口加载。
- 支持带宽受限下的分批加载。
- 加入预取模拟：预计下一段会被访问时，提前从低层存储拉回高层。
- 统计预取命中率和预取浪费率。
- 观察预取占用GPU空间后是否挤掉更有价值的cache。
- 和驱逐策略组合，观察二者是互相增强还是互相干扰。

产出：

- 加载粒度实验；
- 预取命中率和浪费率；
- 带宽压力下的吞吐/延迟模拟；
- 驱逐+加载组合结果。

验收：

- 至少证明一种场景下自适应加载优于固定加载；
- 能说明带宽不足时为什么不能盲目多加载；
- 能说明预取什么时候有用、什么时候有害；
- 形成“驱逐+加载”的组合策略候选。

### 模块E：稀疏化/压缩探索模块

负责人建议：沈茜琳主负责调研，李金轩决定是否进入真实系统。

这是高风险加分主线。稀疏化/压缩回答的问题是：能不能让KV Cache本身更小？

任务：

- 调研KV Cache compression、quantization、token dropping、稀疏attention相关方案。
- 将学长提到的HiSparse先作为调研关键词保留；正式写入报告前，需要核实是否有公开论文、代码、许可证和可复现实验。
- 先在模拟器中抽象成压缩率参数：
  - block大小缩小；
  - 传输字节数减少；
  - 命中收益保持不变或加入轻微质量惩罚；
  - 观察不同压缩率对显存、带宽、延迟的影响。
- 真实验证优先考虑框架已有能力，例如vLLM Quantized KV Cache或LMCache compression相关功能。
- 暂不承诺从零实现复杂稀疏attention，避免超出团队基础和时间。

产出：

- KV Cache压缩/稀疏化调研笔记；
- 模拟压缩率实验；
- 如果时间允许，真实框架量化KV Cache对比实验；
- 是否进入最终主方案的判断依据。

验收：

- 至少有模拟层面的压缩收益分析；
- 能说明压缩率、质量风险和迁移收益之间的关系；
- 如果真实框架接入成本过高，文档中明确说明原因；
- 最终作为主方案加分项或未来工作，而不是强行承诺。

### 模块F：真实框架验证模块

负责人建议：李金轩负责路线，高致远负责环境和脚本。

这个模块前置为当前第一工程重点。它不仅负责最终验证，也负责给模拟器提供真实接口、事件、带宽和延迟依据。真实验证不需要训练模型，只做推理。

任务：

- 在WSL2或实验室Ubuntu跑通Transformers小模型推理。
- 固定并记录一组兼容的vLLM、LMCache、CUDA、PyTorch和模型版本。
- 跑通vLLM服务、PagedAttention和Automatic Prefix Caching基线。
- 跑通vLLM原生KV offloading或相关KV Connector基线。
- 跑通`vLLM + LMCacheConnectorV1`的CPU/file offload。
- 启用KV Cache Events，采集`BlockStored`、`BlockRemoved`和`AllBlocksCleared`事件。
- 跑通一次out-of-tree动态Connector加载的最小示例，确认不修改vLLM源码也能接入自定义Connector。
- 设计共享prefix、RAG、agent风格benchmark。
- 采集TTFT、TPOT/ITL、端到端延迟、tokens/s、requests/s、GPU显存、CPU内存等指标。

默认模型：

- Qwen3-0.6B：用于本地或WSL2跑通流程。
- Qwen3-1.7B：用于实验室16GB GPU正式测试。
- 更大模型或量化模型：只作为冲刺选项，不放在第一阶段。

产出：

- 环境搭建文档；
- baseline运行脚本；
- 小模型真实推理结果；
- vLLM/LMCache对照数据；
- KV事件样例和Connector接口版本说明；
- 模拟结果和真实实验之间的对应解释。

验收：

- 至少有一个真实小模型推理baseline；
- 至少有一个prefix共享或offload对照实验；
- 至少能用Qwen3-0.6B产生并订阅一批KV Cache事件；
- 至少完成一次动态Connector加载smoke test；
- 能说明模拟结论和真实结果哪里一致、哪里不一致；
- 所有大模型权重、日志、原始trace不提交到Git仓库。

### 模块G：Connector适配与策略运行时模块

负责人建议：李金轩负责接口和策略边界，高致远负责Linux环境与真实运行，沈茜琳负责事件schema和工作负载对应关系。

该模块是自研策略进入真实系统的落点。优先使用vLLM的动态KV Connector机制实现out-of-tree原型，避免直接修改vLLM PagedAttention和CUDA kernel。第一版可以复用LMCache的数据移动与存储后端，只替换或扩展策略决策；只有确认现有接口无法承载某项改进后，才考虑维护LMCache fork。

任务：

- 对齐`KVConnectorBase_V1`的scheduler侧和worker侧生命周期。
- scheduler侧处理prefix lookup、matched tokens、block分配后的状态和Connector metadata。
- worker侧处理异步load/store、逐层同步、完成通知和错误回退。
- 将驱逐、加载/预取、压缩决策放入独立策略接口，不和vLLM page table或CUDA拷贝代码混写。
- 第一版数据面优先复用LMCache或vLLM提供的搬运能力，先验证策略收益。
- 为Connector加入失败回退：加载失败时回到正常prefill，缓存故障不能破坏生成正确性。
- 记录目标vLLM版本；上游Connector API仍是实验接口，升级前必须跑兼容测试。

产出：

- Connector接口契约和版本矩阵；
- 最小动态Connector骨架；
- 策略接口与模拟器适配层；
- 真实load/store smoke test；
- 与LMCache默认策略的对照结果。

验收：

- 不修改vLLM PagedAttention/CUDA kernel即可加载自定义Connector；
- 模拟器中的候选策略能映射到明确的Connector调用点；
- Connector异常时可以回退到重新prefill；
- 本队代码与第三方代码边界、许可证和增量贡献说明清楚。

### 模块H：文档、实验记录与答辩材料模块

负责人建议：李金轩总负责，高致远负责实验复现记录，三人都要提交阶段记录。

任务：

- 每个阶段补进度文档。
- 每次AI辅助后精简记录AI使用。
- 维护参考资料和第三方内容说明。
- 把实验结果整理成表格和图。
- 为答辩准备“问题-方案-实验-结论”的叙事线。
- 保持提交记录真实、分阶段、可解释。

产出：

- 开发计划；
- 进度记录；
- 实验分析；
- 参考资料记录；
- AI使用记录；
- PPT素材。

验收：

- README能指向关键文档；
- 每个重要功能都有进度记录；
- 参考资料不混入未经审查的第三方代码；
- AI使用记录简洁但足够披露。

## 4. 分阶段工作流

### 阶段0：补基础，不空学

目标：让三个人能理解项目里每个词是什么意思。

任务：

- 跑通当前模拟器。
- 学会基本概念：KV Cache、prefill、decode、prefix cache、offload、LRU。
- 阅读vLLM APC、LMCache offload、SGLang RadixAttention官方材料。
- 不要求先系统学完整LLM和OS理论，学习必须服务于当前开发任务。

验收：

- 每人能用自己的话解释KV Cache为什么吃显存。
- 每人能说明LRU为什么可能不适合agent/RAG场景。
- 当前baseline模拟器能复现。

### 阶段1：真实基线与版本冻结

目标：先建立可以运行、可以测量、后续可以接入策略的`vLLM + LMCache`基线。

任务：

- 在Linux环境跑通Qwen3-0.6B的vLLM服务。
- 分别跑通vLLM APC、vLLM原生offloading和LMCache CPU/file offload。
- 固定兼容的vLLM、LMCache、PyTorch、CUDA和模型版本。
- 用共享prefix请求记录TTFT、ITL、吞吐、显存和CPU内存。
- 启用并订阅KV Cache Events。

验收：

- 有可复现的启动脚本和版本矩阵。
- 能观察第一次请求store、第二次请求命中和load。
- 能收到至少一批真实`BlockStored`/`BlockRemoved`事件。
- 能说明vLLM page、LMCache chunk和存储medium的区别。

### 阶段2：Connector接口与trace对齐

目标：让工作负载、真实事件、模拟器和未来自研Connector使用同一套语义。

任务：

- 梳理`KVConnectorBase_V1`的scheduler侧和worker侧接口。
- 定义本队KV事件schema，并兼容vLLM KV Events。
- 把当前`prefill/decode/finish` trace转换为兼容层，不再作为最终标准。
- 为chat、RAG、agent工作负载生成真实请求，并采集事件trace。
- 在模拟器中加入block hash、parent hash、medium、共享引用和chunk粒度。

验收：

- 同一份真实事件trace能被记录、重放和分析。
- 合成trace与真实trace使用同一schema。
- 模拟器不再为共享prefix请求创建完全无关的私有block。
- 能把每个模拟决策对应到具体Connector调用点。

### 阶段3：策略试验台与双主线筛选 ✅ 已完成

目标：先完成LMCache内部接口接入（让自定义Connector真正控制LMCache行为），再在模拟器和真实系统中筛选驱逐和加载候选策略。

**状态：已完成（2026-06-23）。** 详细报告见 docs/progress/019-stage3-complete.md, docs/progress/020-tag-pipeline-fix.md, docs/progress/021-hybrid-tuning-loading.md。

#### Phase 1（高致远）：LMCache决策点接入

交付物：能控制LMCache行为的Proj21Connector（不再是no-op pass-through）。

LMCache有三层可介入的决策点：

| 层级 | 决策内容 | 介入方式 |
|------|---------|---------|
| 连接器层 | 是否lookup、是否store、加载多少token | 在Proj21Connector中覆写scheduler方法 |
| 引擎层 | store/retrieve的chunk筛选 | 通过mask控制、或子类化 |
| 存储层 | CPU内存驱逐策略 | `config.cache_policy`（LRU/LFU/FIFO/MRU） |

具体步骤：
1. 让Proj21Connector包装LMCacheConnectorV1，在关键决策点插入本队逻辑
2. 通过`kv_connector_extra_config`传递策略参数
3. 验证不同配置下LMCache行为差异可观测
4. 输出策略接口文档给队友

#### Phase 2（并行）：策略实现

**驱逐策略线（高致远）：** 在模拟器中实现SharedAwareEviction（基于ref_count）、CompletionAwareEviction（基于请求phase）、PrefixChainEviction（基于parent_chunk_hash）、HybridEviction（综合打分）。各策略在5种trace场景下对比LRU基线，选出最优候选后接入Proj21Connector。

**加载策略线（李金轩）：** 新增LoadingPolicy接口，实现FixedChunkLoading、AdaptiveChunkLoading、LoadOrRecompute策略。在模拟器中与驱逐策略组合验证。

**工作负载与对比（沈茜琳）：** 为阶段3对照实验设计trace参数（GPU压力、共享比例、到达率等维度），整理指标对比表格和图表。

#### Phase 3（共同）：对照实验与消融

- 模拟器：5种trace × 5种驱逐 × 3种加载 = 75组实验
- 真实系统：proj21_connector + vllm serve benchmark
- 消融：baseline vs 仅驱逐 vs 仅加载 vs 组合

验收：

- 至少在RAG或agent trace中有一个候选稳定优于LMCache/vLLM对应基线。
- 有消融实验说明收益来源。
- 策略只依赖真实系统可获得的元数据，不使用”上帝视角”。
- 真实系统中自定义Connector的TTFT/ITL不劣于LMCache默认。

### 阶段4：加载、预取与真实Connector原型 ✅ 已完成

**状态：已完成（2026-06-23）。** 真实系统加载策略7种（AlwaysLoad/ThresholdLoad/CompletionAwareLoad/CostAwareLoad/AdaptiveLoad/EvictionAwareLoading/HybridLoading），预取策略4种。Proj21Connector完整接入vLLM+LMCache管道。

目标：解决”何时加载、加载多少”，并把候选策略接入真实运行路径。

任务：

- 比较vLLM page粒度与LMCache chunk粒度加载。
- 实现固定chunk、自适应chunk、排队期预取和带宽受限加载。
- 使用动态Connector机制加载本队out-of-tree原型。
- 第一版复用LMCache的数据移动和存储后端，优先验证策略而不是重写CUDA传输。
- 对比模拟预测和真实TTFT、带宽与命中结果。

验收：

- 至少证明一种场景下自适应加载优于固定加载。
- 自定义Connector可被vLLM动态加载。
- 加载失败可以安全回退到正常prefill。
- 形成“驱逐+加载”的真实原型候选。

### 阶段5：稀疏化/压缩探索

目标：尝试减少KV Cache体积和迁移量，但不破坏主线进度。

任务：

- 调研KV Cache compression、quantization和block-aware稀疏化。
- 先比较vLLM Quantized KV Cache和LMCache已有compression能力。
- 在模拟器中加入压缩率、解压开销和质量风险参数。
- 只有当Connector接口足以承载时，才尝试真实压缩策略接入。

验收：

- 至少有模拟层面的容量、带宽和延迟收益分析。
- 真实实验必须附带基本输出质量检查。
- 如果token dropping需要修改attention内部状态，则明确列为高风险或未来工作。

### 阶段6：组合实验与最终主线收敛

目标：决定最终答辩讲什么。

任务：

- 比较baseline、仅驱逐、仅加载、仅稀疏化、驱逐+加载、驱逐+加载+稀疏化。
- 选出最稳、最容易解释、最符合评分标准的方案。
- 把失败尝试也写成探索过程，体现真实开发。

验收：

- 最终有一条主线方案。
- 有清楚对照组。
- 有消融实验。
- 有工程实现和文档闭环。

## 5. 模拟怎么做

### 5.1 模拟对象

模拟器不直接保存真实KV tensor，而是把KV Cache抽象成block。每个block有：

- block id；
- 所属请求或prefix；
- 大小；
- 所在层级：GPU、CPU、storage或uncached；
- 访问时间；
- 访问次数；
- 是否属于共享prefix；
- 是否被压缩；
- 预计复用信息。

这样做的原因是：真实KV tensor太大，不适合第一阶段快速开发；block级模拟足以验证驱逐、加载、预取、压缩这些策略是否有方向性收益。

### 5.2 模拟工作负载

| 工作负载 | 模拟场景 | 主要观察点 |
| --- | --- | --- |
| chat trace | 多轮对话历史反复出现 | prefix复用、历史块热度变化 |
| rag trace | 多个问题共享长文档 | 长prefix共享、加载粒度 |
| agent trace | 系统prompt和工具历史反复复用 | LRU是否误驱逐即将复用的块 |
| sliding trace | 长上下文滑动访问 | 冷热变化、容量边界 |
| zipf trace | 非均匀随机访问 | 策略鲁棒性 |

### 5.3 模拟指标

必须记录：

- GPU命中率；
- CPU命中率；
- storage命中率；
- cold miss比例；
- 平均访问延迟；
- p95访问延迟；
- 迁移次数；
- 迁移字节数；
- GPU驻留利用率；
- 预取命中率；
- 预取浪费率；
- 压缩后有效容量提升；
- 相比LRU的提升比例。

可选记录：

- 每个策略的决策耗时；
- 每个层级的写入次数；
- 每个工作负载的最优参数范围；
- 不同block大小对结果的影响。

## 6. 真实测试怎么做

### 6.1 为什么必须做真实测试

模拟器可以证明策略思路，但不能替代真实推理。真实推理系统里有CUDA kernel、batching、tokenizer、调度、PCIe传输、CPU线程和框架内部缓存管理。比赛最终需要源代码执行展示和测试结果分析，所以至少要跑通一个真实模型。

### 6.2 默认模型

| 模型 | 用途 | 原因 |
| --- | --- | --- |
| Qwen3-0.6B | 本地/WSL2跑通 | 小，支持Transformers、vLLM、SGLang，适合新手验证流程 |
| Qwen3-1.7B | 实验室正式测试 | 规模更有说服力，16GB显存更适合 |
| 更大或量化模型 | 冲刺阶段 | 用于展示更长上下文或更强显存压力 |

### 6.3 真实测试对照组

最少要有：

- Transformers普通推理；
- vLLM普通推理；
- vLLM Automatic Prefix Caching；
- LMCache CPU offload；
- LMCache file/local storage offload；
- 自研策略对应的模拟结果或原型结果。

如果后续接入真实框架成功，再加入：

- 自研驱逐策略接入；
- 自研加载/预取策略接入；
- KV Cache压缩或量化对照。

### 6.4 真实测试指标

必须记录：

- TTFT：首token延迟；
- TPOT或ITL：生成阶段每token延迟；
- end-to-end latency：端到端延迟；
- tokens/s；
- requests/s；
- GPU显存峰值；
- CPU内存峰值；
- benchmark总耗时；
- 是否命中prefix cache；
- 是否发生offload和reload。

可选记录：

- GPU利用率；
- CPU利用率；
- PCIe传输量；
- 文件系统读写量；
- 输出质量基本检查。

## 7. 三条策略线是否都做

结论：可以都做，但不能平均用力。

当前第一工程任务不是立刻选出最终算法，而是跑通真实Connector并取得可测量基线。在此基础上，加载/传输和驱逐/放置组成两条并行主线。

加载算法优先落地。LMCache论文给出了清楚的现有缺陷：vLLM page很小，逐page传输难以吃满带宽；而且低带宽或短上下文下，加载可能比重新prefill更慢。我们优先尝试自适应chunk、排队期预取和“加载还是重算”的决策。

驱逐算法继续保留为核心策略。它决定哪些prefix/chunk留在CPU、磁盘或远端层，适合研究prefix共享、复用距离、层级和迁移代价，但必须使用真实系统可获得的元数据。

稀疏化/压缩是加分模块。它有潜力，但理论和实现风险更高。第一阶段先用压缩率模拟做方向判断，后续再决定是否接vLLM Quantized KV Cache或LMCache compression。

最终组合不是为了堆功能，而是为了回答：

- 驱逐负责“谁留下”；
- 加载负责“何时搬、搬多少”；
- 稀疏化/压缩负责“搬得更小、存得更多”；
- 消融实验负责判断每个模块是否真的有贡献。

## 8. 团队分工

### 高致远

主要职责：

- 模拟器实现与升级；
- Linux环境、脚本和实验运行；
- vLLM/LMCache基线部署与接口接入；
- **驱逐策略设计与实现**；
- KV Cache Events采集；
- 性能数据采集和复现记录。

近期任务：

- 完成Proj21Connector从no-op到包装LMCacheConnectorV1的升级。
- 验证自定义Connector能通过配置控制LMCache的store/retrieve/evict行为。
- 在模拟器中实现SharedAwareEviction、CompletionAwareEviction、PrefixChainEviction、HybridEviction。
- 在5种trace场景下完成驱逐策略对照实验。

### 沈茜琳

主要职责：

- 工作负载和资料调研；
- SGLang/RadixAttention、LMCache、KV Cache压缩方向整理；
- KV Cache压缩/稀疏化算法调研与实现；
- 实验结果表格和图表初稿；
- 阶段3对照实验的trace参数设计。

近期任务：

- 为驱逐和加载策略对照设计trace参数矩阵（GPU压力、共享比例、到达率）。
- 整理阶段3实验的指标对比表格和图表模板。
- 调研KV Cache compression、quantization、token dropping方案，在模拟器中先用压缩率参数做方向判断。

### 李金轩

主要职责：

- 总体技术路线；
- 设计文档和答辩叙事；
- **加载策略设计与LoadingPolicy接口**；
- Connector接口与策略边界；
- 代码架构把关；
- 最终实验结论整合。

近期任务：

- 设计LoadingPolicy抽象接口（FixedChunk/AdaptiveChunk/LoadOrRecompute）。
- 设计消融实验矩阵（baseline vs 仅驱逐 vs 仅加载 vs 组合）。
- 维护README、design、progress和最终报告主线。

### 三人共同任务

- 每人都要能解释本项目主线，不能只知道自己负责的局部。
- 每个阶段至少产出一次可展示材料：代码、表格、图、文档或运行截图。
- 每次使用AI工具后，精简记录在`docs/ai-usage/`。
- 任何第三方代码引入前，先记录来源、许可证、用途和本队增量贡献。

## 9. 学习路线

团队目前LLM和OS基础都比较薄弱，所以学习方式不能是“先学完一本书再开发”。我们采用实践主导：每个阶段只补完成任务所需的理论。

### 第一级：必须马上理解

- token是什么；
- attention在做什么；
- KV Cache为什么能加速decode；
- prefill和decode有什么区别；
- prefix cache为什么能复用；
- LRU/LFU/FIFO是什么；
- GPU显存、CPU内存、外存的延迟差别；
- 为什么PCIe/存储带宽会成为瓶颈。

### 第二级：模拟器阶段需要理解

- 缓存命中率；
- 平均延迟和p95延迟；
- 访问局部性；
- 复用距离；
- Zipf分布；
- block/page抽象；
- 消融实验。

### 第三级：真实框架阶段需要理解

- vLLM PagedAttention；
- vLLM Automatic Prefix Caching；
- vLLM KV offloading；
- LMCache storage backend；
- LMCache caching policy；
- SGLang RadixAttention；
- benchmark中的TTFT、TPOT、throughput。

### 第四级：加分方向

- KV Cache quantization；
- KV Cache compression；
- token dropping；
- sparse attention；
- 异步I/O；
- prefetch；
- compute和I/O重叠。

## 10. 阅读清单

### 工程项目

- [vLLM](https://github.com/vllm-project/vllm)：重点看PagedAttention、Automatic Prefix Caching、KV offloading、benchmark。
- [LMCache](https://github.com/LMCache/LMCache)：重点看CPU offload、filesystem backend、benchmark、controller、compression。
- [SGLang](https://github.com/sgl-project/sglang)：重点看RadixAttention、prefix cache、agent/RAG场景。

### 官方文档

- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [vLLM KV Offloading Usage Guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
- [vLLM Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)
- [LMCache CPU Offloading Example](https://docs.lmcache.ai/getting_started/quickstart/offload_kv_cache.html)
- [LMCache Benchmarking](https://docs.lmcache.ai/getting_started/benchmarking.html)
- [LMCache Caching Policies](https://docs.lmcache.ai/kv_cache/caching_policies.html)
- [LMCache Compression](https://docs.lmcache.ai/kv_cache/optimizations/compression.html)
- [SGLang RadixAttention Blog](https://www.lmsys.org/blog/2024-01-17-sglang/)
- [Qwen3-0.6B模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen3-1.7B模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)

### 论文和技术报告

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665)
- [vDNN: Virtualized Deep Neural Networks for Scalable, Memory-Efficient Neural Network Design](https://arxiv.org/abs/1602.08124)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- KV Cache compression、quantization、sparse attention相关综述和近期论文。

### 阅读方式

不要一开始逐字啃完论文。建议顺序：

1. 先看摘要、图和实验结论。
2. 再看系统架构图。
3. 找和我们三条策略线相关的部分：驱逐、加载、压缩。
4. 把能用到的点写进`docs/references/README.md`。
5. 不复制代码，不确定许可证的内容只做文字调研记录。

## 11. 文档和提交规则

- 比赛原始材料在`docs/contest/`，不要随意修改。
- 阶段进展写入`docs/progress/`。
- AI辅助记录写入`docs/ai-usage/`，保持简洁。
- 参考资料和第三方内容写入`docs/references/README.md`。
- 大模型权重、数据集、大日志、原始trace、大结果文件不要提交。
- commit message使用英文前缀，例如`docs`、`feat`、`fix`、`test`、`chore`。
- 每次提交只包含一个清晰主题。

## 12. 当前最小可执行下一步

如果从今天开始推进，建议顺序如下：

1. 李金轩在WSL2或实验室Ubuntu固定一组兼容版本，跑通Qwen3-0.6B的vLLM服务和APC基线。
2. 在同一环境接入`LMCacheConnectorV1`，跑通CPU offload，并验证共享prefix第二次请求产生cache hit。
3. 启用vLLM和LMCache KV Cache Events，订阅并保存一小份`BlockStored`、`BlockRemoved`事件样例。
4. 沈茜琳把chat、RAG、agent场景改写成可直接发送给vLLM的请求工作负载，不先手写虚构block id。
5. 高致远整理`KVConnectorBase_V1`接口契约，明确scheduler侧、worker侧、策略层和数据移动层的边界。
6. 三人共同修改当前trace schema和模拟器block模型，使其兼容真实KV事件、prefix hash、medium和LMCache chunk。
7. 完成动态Connector最小smoke test后，再开始实现自研驱逐和加载策略。

近期不要修改PagedAttention或CUDA attention kernel，也不要直接复制LMCache Connector代码作为本队实现。先通过官方`LMCacheConnectorV1`建立基线，再使用vLLM支持的out-of-tree动态Connector机制做最小自研原型。模拟器与真实系统并行推进，但真实接口和真实事件优先定义边界。

---

## 13. 当前开发状态（2026-06-24更新）

### 阶段完成情况

| 阶段 | 状态 | 完成日期 |
|------|------|---------|
| 阶段0：补基础 | ✅ | 2026-06-15 |
| 阶段1：真实基线与版本冻结 | ✅ | 2026-06-19 |
| 阶段2：Connector接口与trace对齐 | ✅ | 2026-06-20 |
| 阶段3：策略试验台与双主线筛选 | ✅ | 2026-06-22 |
| 阶段4：加载、预取与真实Connector原型 | ✅ | 2026-06-23 |
| 阶段5：稀疏化/压缩探索 | ⏳ 部分完成 | 2026-06-21（模拟器层面） |
| 阶段6：组合实验与最终主线收敛 | 🔴 进行中 | 待外部基线+最终batch |

### 当前关键指标

- 模拟器：驱逐21种/加载12种/预取12种，324测试通过
- 真实系统：驱逐17种/加载7种/预取4种，全部接入LMCache
- Benchmark：180组数据（Batch1 72组+Batch2 108组），8项比赛指标
- 比赛准备度：约57/100（审计评估），需提升至75+

### 2026-06-24进展：三级存储系统重构

**重大方向性调整**：经8支同题队伍调研发现，所有成功队伍都在构建自有三级存储系统（GPU/CPU/SSD），而非在LMCache上写策略插件。这是系统能力大赛，不是算法大赛。

**新增模块**（`src/saver/` + `src/integration/`）：
- 三级存储层：GPU/CPU/SSD tiers + 迁移账本
- SAVER评分引擎：8维特征+幽灵追踪+FTRL
- vLLM集成：SAVERConnector（KVConnectorBase_V1）
- 三级存储状态机、bytes payload、文件tensor payload、正命中安全门和worker KV回填已通过单元测试
- 当前全量回归：428 passed，75 warnings

**当前瓶颈**：机制闭环已打通，但尚未用真实Qwen/vLLM完整引擎路径验证`SAVERConnector`的layer name、block id布局、metadata生命周期和端到端性能收益。

### 最紧急待办

1. **真实Qwen/vLLM重复prefix smoke**：验证第一轮保存KV block、第二轮SAVER正命中、metadata传给worker、worker实际回填KV cache
2. 跑外部基线 + SAVER全链路对比
3. 系统开销分析文档
4. 最终比赛材料（PPT+视频）
