# DDL-SAVER 答辩视频讲解参考稿

本文对应 `DDL-SAVER-答辩PPT1.0.pptx`。录制时以页面图表为主，每页讲清一个结论。

## 01｜封面

我们是华中科技大学 MustSaveDDL 队。DDL-SAVER 面向 AI 推理负载，在 vLLM 上实现 GPU、CPU、
SSD 三级 KV Cache，并用在线学习优化跨请求前缀保留与恢复。

## 02｜目录

汇报分为问题与创新、系统架构、工程实现、实验验证四部分。

## 03｜核心结果先看

先给出最重要的结果：在同样的低资源、高压力配置下，SAVER 在8个主场景中有6个等效跨请求
可复用工作集高于GPU-only vLLM APC。Coding Agent达到5.55倍，Multi-doc RAG达到2.40倍，
LongDoc达到2.02倍，Tool Agent达到1.76倍；其余两个场景最坏退化低于8%。

## 04｜Agent工作负载的独特潜力

Agent同时包含长文档、检索、长对话、工具等待、日志污染和分支回退，正好位于SAVER的优势区间。
除Coding Agent和Tool Agent的容量收益外，集合抢占还把专项实验总重算量降低17.5%。

## 05｜问题背景与项目创新

首先说明 GPU KV 容量压力、固定 LRU 和原生抢占的边界，以及我们的改进依据。

## 06｜KV Cache 容量压力

KV Cache 随上下文和并发增长。LongDoc、RAG、多轮对话和 Agent 会让有限显存快速饱和，关键
前缀淘汰后只能重算。

## 07｜固定 LRU 的边界

LRU 只表达最近访问，无法直接表达连续前缀价值、延迟返回和热点漂移。在冷扫描和阶段切换时，
最近访问不一定等于未来价值。

## 08｜为什么在线学习

不同业务阶段的合适驱逐规则不同。SAVER 不读取未来标签，而是依据真实动作反馈在线调整 LRU 与
reuse-prefix 的份额；无明显优势时保持 LRU 曝光。

## 09｜原生尾部抢占

队尾请求不一定是重算代价最低的 victim。我们按可释放块集合、真实缺口和 CPU 已有副本规划抢占。

## 10｜项目创新

创新不是简单多加一层缓存，而是把自研三级数据层、last-copy、在线策略、集合抢占和真实物理评测
连接成闭环。

## 11｜三级异构存储

GPU 提供最低延迟，CPU 承担主要外部恢复，SSD 扩大长期可恢复工作集。完整 KV group 在三层间
迁移，目录存在不算命中。

## 12｜目标与边界

首要目标是跨请求有效上下文，其次是连续命中和吞吐，并控制 TTFT 与资源代价。当前证据来自单卡
5090D、Qwen3-4B 和固定 geometry。

## 13｜系统架构与关键机制

下面将系统明确拆成数据层、策略层和两者之间的反馈接口。

## 14｜数据层、策略层与反馈接口

数据层回答 KV 在哪里、如何迁移和恢复；策略层只在数据层给出的完整合法动作中选择 victim。
`PolicySignals → SAVERDecision → exact-applied feedback` 构成闭环，策略不拥有 slot 或引用计数。

## 15｜整体架构与 vLLM 接入

vLLM 保持 GPU allocator、ref count 和物理生命周期所有权。SAVER 用窄 hook 接收有界候选，管理
CPU、SSD、promotion 和策略状态，没有复制调度器。

## 16｜组件所有权

vLLM 管物理槽，SAVER 管逻辑内容、外部位置和事务；逻辑键不依赖物理 block ID。

## 17｜数据写入

GPU KV 异步复制到 CPU，再按容量和 last-copy 需要进入 SSD fixed-slot slab。队列、reservation 和
pending bytes 都有上限。

## 18｜数据恢复

SSD 命中先 promotion 到 CPU primary，再由 vLLM 真正 load 到 GPU。只有完整 payload 完成 GPU load
才计物理命中。

## 19｜last-copy

last-copy 是策略之前的确定性规则，保护唯一可恢复副本。学习器只处理剩余完整、合法、可执行候选。

## 20｜双专家 Regret2

正式策略是 LRU 与 reuse-prefix。Regret2 平滑调整份额并保留 LRU 曝光，避免旧优势导致百分之百接管。

## 21｜事务反馈

反馈覆盖 planned、applied、后续访问与终结，记录连续前缀损失、真实恢复来源和成本；只有真实执行
且来源可信的配对样本更新对应 tier。

## 22｜请求级抢占

显存不足时比较候选请求可释放的完整块集合和重算代价，不再机械抢占队尾请求。

## 23｜抢占与 Offload

抢占前尽量收口已有异步备份，CPU 中已有 KV 会降低恢复代价。策略不越过 vLLM 引用计数所有权。

## 24｜正确性闭环

恢复请求与同边界 GPU reference 比较输出，并检查完整 group、真实 load、事件排空和资源上限。

## 25｜工程实现与工作负载

下面介绍代码组织、active-KV 和 8+2 workload。

## 26｜代码结构

策略、vLLM 集成、数据层、runner 和 workload 生成器分离；上游只保留锁定版本的窄补丁。

## 27｜单请求 active-KV

active-KV 用 CPU↔GPU 传输换容量，原生边界从 159 blocks 提升到 287 blocks，即 1.805 倍。它是
独立数据层能力，不归因于 Regret2。

## 28｜8+2 Workload

八个业务场景覆盖 LongDoc、两类 RAG、长对话、工具 Agent、Coding Agent、共享前缀和混合负载；
另有对称与无复用护栏。

## 29｜实验验证与总结

最后给出四系统同条件原生结果、压力曲线和抢占专项数据。

## 30｜评价指标

逐场报告跨请求有效上下文、连续物理命中、吞吐、mean TTFT 和资源，不跨场景平均。外部 retrieval
延迟因只有 SAVER 具有同口径数据，只作内部诊断，不做跨系统图。

## 31｜实验设置

四台同配置5090D 32GB、24 vCPU、90GB可分配内存分担场景，每台内部串行。模型为Qwen3-4B，
vLLM 0.23.0，CUDA compiler 13.2；GPU/CPU/SSD为160/192/224 blocks，CPU/SSD约453/528MiB。
每场800请求、560个scored、并发32，四系统共享trace、arrival和采样；失败与N/A原样保留。

## 32｜LMCache低资源边界

LMCache 基线是官方 0.4.7 加公开最小 local-disk 竞态补丁，不是 SAVER 数据层。本次 CPU 约453 MiB、
SSD约528 MiB、并发32，而单个256-token chunk约37.7 MiB，属于极严苛低资源压力。失败只代表该
geometry；Long Chat 已单独补跑，但因37.7 MiB块持续无法分配且无可驱逐 candidate 失败，保留 N/A。

## 33｜命中与跨请求有效上下文

左图是连续物理命中；右图倍率为 `max(WSS × 连续物理复用率)` 除以同场景 GPU-only vLLM APC。
吞吐和 TTFT 不再混入该主指标。

## 34｜吞吐与 TTFT

吞吐只统计成功请求；TTFT 越低越好。三级恢复允许有限时间换空间，但不能隐藏失控延迟。

## 35｜资源占用

这里分别展示 CPU、RSS、GPU 显存和 SSD footprint。Native 若某项全为 N/A 就不绘制；不同资源不压成
一个综合分数。

## 36｜压力增长与在线适应

每条800-request trace内嵌渐进工作集，观察低压力、热点漂移和overflow。曲线颜色与图例已经区分
SAVER、LMCache、vLLM APC和Native。

## 37｜退化护栏

对称护栏检查无信息差时是否接近基线；no-reuse 没有可复用 token，只报告吞吐、TTFT 和资源。

## 38｜抢占专项结果

集合规划把总重算量从 native 的7811降到6445 tokens，降低17.5%；抢占次数从旧策略7次降到5次。
Agent从4460降到2149 tokens。

## 39｜两个有效上下文指标

跨请求倍率相对同场景GPU-only vLLM APC；单请求最高倍率是287/159=1.805倍。服务合格容量另行报告，
不能用门槛把真实扩展改写成N/A。

## 40｜借鉴边界与本队增量

我们参考vLLM/PagedAttention、LMCache、LongBench及相关benchmark。初赛数据面是LMCache-derived；
当前已换成自研SAVER connector、CPU primary、SSD tier和promotion，并新增Regret2、last-copy、集合
抢占、8+2 workload及物理指标。

## 41｜AI辅助使用

AI辅助数据清理、局部代码、论文与官方资料筛选、批量测试、实验监控、制图和排版。架构选择、参数
冻结、结果采信、代码合并和最终提交由队员复核；没有真实工件的建议不写成性能结论。

## 42｜总结

DDL-SAVER在保留vLLM物理所有权的前提下，形成自研三级数据层与在线策略层闭环，并通过8+2长trace
公开报告容量收益、性能代价、借鉴边界和AI使用范围。

## 附｜实机演示 CLI 参数

功能演示在云电脑执行，WSL 只做 `list`、`plan` 和编译烟测。进入云电脑后激活 `proj21-vllm`，运行
`python -m experiments.demo_cli list` 查看系统和场景；使用 `plan` 展示固定参数，使用 `cloud` 直接采用
标准模型、CUDA 和输出目录运行 160-request smoke trace。正式 800-request 矩阵仍直接使用
`run_business_benchmark`，不能把演示结果当成正式性能数据。
