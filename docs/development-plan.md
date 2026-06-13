# proj21开发总规划

## 0. 文档定位

本文是proj21后续开发的总规划文档，面向当前团队内部协作使用。主要内容为赛题分析、技术路线、模块边界、分工、工作流、模拟与测试方式和学习材料等。

我们的主要任务不仅是部署和复现现有工程方案，而是在现有方案基础上进行以下改进：

1. 驱逐算法：管理KV Cache应该留在GPU、降到CPU，还是落到外存。
2. 加载算法：决定什么时候加载、加载多少、如何减少带宽瓶颈。
3. 稀疏化/压缩：减少KV Cache占用量和传输量。

三条线都值得尝试，但不能平均用力。当前优先级是：**驱逐算法做深，加载算法做成组合模块，稀疏化/压缩先调研和模拟，后期视时间接入真实框架。**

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
现有LRU模拟器
  -> 可配置多级存储模拟器
  -> 多工作负载trace
  -> LRU/LFU/FIFO/Random基线
  -> 自研驱逐策略
  -> 自适应加载和预取
  -> 压缩率/稀疏化模拟
  -> vLLM+LMCache真实验证
  -> 组合实验和答辩主线
```

这条路线的好处是对初学团队比较稳：先做能掌控的模拟器，再逐步接触真实推理系统。不会一开始就陷入CUDA、vLLM内部实现和大模型环境问题。

## 3. 系统模块拆分

### 模块A：访问轨迹与工作负载模块

负责人建议：沈茜琳主负责，高致远复核。

这个模块决定模拟器“像不像真实场景”。如果trace只是一串随机访问，策略结果再好也很难说服评委。

任务：

- 设计多轮对话trace：模拟聊天历史不断增长，旧prefix被反复复用。
- 设计RAG长文档trace：多个请求共享同一篇长文档prefix，但问题部分不同。
- 设计agent工具调用trace：系统prompt、工具说明、执行历史反复出现。
- 设计长上下文滑动窗口trace：旧内容逐渐变冷，局部片段可能重新变热。
- 设计随机/Zipf压力测试trace：检查策略在非理想访问模式下是否退化严重。
- 记录每种trace的参数、含义、对应真实场景和评测目的。
- 后期从vLLM或LMCache benchmark日志中提取真实访问特征，反哺模拟器。

产出：

- trace生成说明；
- 小型示例trace；
- 工作负载对比表；
- 每种trace对应的评测目的；
- 后续用于报告和PPT的场景图。

验收：

- 每种trace都能说明“对应什么LLM推理场景”；
- 至少有一个trace能稳定暴露LRU不足；
- trace参数可配置，不需要改代码才能换规模。

### 模块B：多级存储模拟器模块

负责人建议：李金轩主负责，高致远辅助架构。

这个模块是第一阶段工程核心。它不追求完全复刻真实框架，但要把策略比较需要的关键因素放进去。

任务：

- 扩展当前三级LRU模拟器，支持GPU显存、CPU内存、外存三级容量。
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
- 能一条命令切换策略和trace；
- 能输出统一格式指标；
- 能支撑至少三种策略对比。

### 模块C：驱逐策略模块

负责人建议：高致远主负责，李金轩实现对比实验。

这是第一主线。驱逐策略回答的问题是：GPU空间不够时，应该赶走谁？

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

负责人建议：李金轩主负责，沈茜琳负责资料整理。

这是第二主线。加载策略回答的问题是：发现KV Cache在CPU或外存时，应该加载多少、什么时候加载？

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

负责人建议：沈茜琳主负责调研，高致远决定是否进入真实系统。

这是第三主线。稀疏化/压缩回答的问题是：能不能让KV Cache本身更小？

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

负责人建议：高致远负责路线，李金轩负责环境和脚本。

这个模块负责证明项目不是只做模拟。真实验证不需要训练模型，只做推理。

任务：

- 在WSL2或实验室Ubuntu跑通Transformers小模型推理。
- 跑通vLLM服务。
- 跑通vLLM Automatic Prefix Caching。
- 跑通vLLM KV offloading或相关KV connector能力。
- 跑通LMCache CPU/file offload。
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
- 模拟结果和真实实验之间的对应解释。

验收：

- 至少有一个真实小模型推理baseline；
- 至少有一个prefix共享或offload对照实验；
- 能说明模拟结论和真实结果哪里一致、哪里不一致；
- 所有大模型权重、日志、原始trace不提交到Git仓库。

### 模块G：文档、实验记录与答辩材料模块

负责人建议：高致远总负责，三人都要提交阶段记录。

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

### 阶段1：模拟平台成型

目标：先有可控、可解释、可重复的实验平台。

任务：

- 完成工作负载生成。
- 完成多策略切换。
- 完成多级存储参数配置。
- 完成统一指标输出。
- 完成LRU/LFU/FIFO/Random对照实验。

验收：

- 能跑出多种trace下的策略对比表。
- 能解释不同trace为什么结果不同。
- 能支撑设计文档中的第一批图表。

### 阶段2：驱逐策略改进

目标：形成第一条真正自研路线。

任务：

- 实现prefix共享感知驱逐。
- 实现复用距离估计驱逐。
- 实现迁移代价感知驱逐。
- 和LRU/LFU/FIFO比较。
- 挑出最稳定的一种作为主策略候选。

验收：

- 至少在RAG或agent trace中显著优于LRU。
- 有消融实验说明改进来自哪里。
- 文档能讲清楚策略动机，不只报数字。

### 阶段3：加载与预取改进

目标：解决“什么时候加载、加载多少”的问题。

任务：

- 实现固定粒度加载对照。
- 实现prefix段批量加载。
- 实现预测窗口预取。
- 统计预取命中和浪费。
- 和阶段2驱逐策略组合。

验收：

- 至少证明一种场景下自适应加载优于固定加载。
- 说明带宽不足时为什么不能盲目多加载。
- 形成“驱逐+加载”的组合策略候选。

### 阶段4：稀疏化/压缩探索

目标：尝试减少KV Cache体积和迁移量。

任务：

- 调研HiSparse相关方向以及KV Cache compression/quantization。
- 在模拟器中加入压缩率参数。
- 比较不同压缩率对显存、迁移字节、延迟的影响。
- 如果环境允许，跑vLLM Quantized KV Cache作为真实对照。

验收：

- 至少有模拟层面的压缩收益分析。
- 如果真实框架接入成本过高，文档中明确说明原因。
- 作为最终方案的加分模块或未来工作。

### 阶段5：真实系统验证

目标：证明我们不是只做模拟。

任务：

- 跑通Qwen3-0.6B或Qwen3-1.7B推理。
- 跑通vLLM APC。
- 跑通LMCache offload。
- 设计共享prefix/RAG/agent风格benchmark。
- 收集TTFT、吞吐、显存、CPU内存等指标。

验收：

- 有真实推理baseline。
- 有vLLM/LMCache对照数据。
- 有模拟结论和真实实验之间的对应解释。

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

驱逐算法是主方案。它最贴合赛题要求，也最适合当前仓库从模拟器开始推进。我们要把它做成能讲清楚、能对比、能消融的核心贡献。

加载算法是组合模块。只有驱逐还不够，因为KV Cache被放到CPU或外存后，真正影响延迟的是怎么搬回来。加载策略要和驱逐策略一起验证。

稀疏化/压缩是加分模块。它有潜力，但理论和实现风险更高。第一阶段先用压缩率模拟做方向判断，后续再决定是否接vLLM Quantized KV Cache或LMCache compression。

最终组合不是为了堆功能，而是为了回答：

- 驱逐负责“谁留下”；
- 加载负责“何时搬、搬多少”；
- 稀疏化/压缩负责“搬得更小、存得更多”；
- 消融实验负责判断每个模块是否真的有贡献。

## 8. 团队分工

### 高致远

主要职责：

- 总体技术路线；
- 设计文档和答辩叙事；
- 驱逐策略方向；
- 代码架构把关；
- 最终实验结论整合。

近期任务：

- 把现有模拟器拆成可扩展架构的实现计划。
- 设计驱逐策略的对照组和消融实验。
- 维护README、design、progress和最终报告主线。

### 沈茜琳

主要职责：

- 工作负载和资料调研；
- LLM基础概念笔记；
- SGLang/RadixAttention、LMCache、KV Cache压缩方向整理；
- 实验结果表格和图表初稿。

近期任务：

- 整理多轮对话、RAG、agent三类trace设计。
- 阅读vLLM APC、LMCache offload、SGLang RadixAttention官方材料。
- 建立“术语表+参考资料表”，方便团队统一表达。

### 李金轩

主要职责：

- 模拟器实现；
- 脚本和实验运行；
- WSL2/实验室Ubuntu环境；
- 性能数据采集。

近期任务：

- 跑通当前baseline模拟器。
- 扩展实验脚本和结果输出。
- 准备Qwen3-0.6B、vLLM、LMCache的Linux实验环境。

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

1. 三个人各自跑通当前baseline模拟器。
2. 沈茜琳整理三类trace：chat、RAG、agent。
3. 李金轩把模拟器输出整理为统一JSON/CSV格式的计划。
4. 高致远设计基础策略对照表和驱逐策略实验目标。
5. 更新`docs/progress/002-development-plan.md`或类似进度记录。
6. 开始实现阶段1：模拟平台成型。

第一周不要急着改vLLM源码。先把模拟器和文档主线打牢。等我们能稳定讲清楚LRU为什么不够，再进入真实框架验证。
