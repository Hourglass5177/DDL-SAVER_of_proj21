# DDL-SAVER：面向AI推理负载的异构KVCache存储管理系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile
**E**viction, **R**eloading
—— 数据驱动的异构层级化情境自适应KVCache驱逐与加载策略

本项目面向2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`：
面向AI推理负载的异构存储管理系统优化。

**队伍名：** MustSaveDDL，华中科技大学

**成员名单：** 高致远，沈茜琳，李金轩

DDL-SAVER 是一个面向真实 vLLM 服务的 GPU、CPU、SSD 三级 KV Cache 管理系统。系统把
allocator、ref count 与物理页生命周期继续交给 vLLM，只在完整 KV group 的放置、驱逐、外部
恢复与 GPU APC victim hook 上扩展能力；在此基础上，以 last-copy 确定性放置守住可恢复性，
再由双专家 Regret2 在线学习器持续比较 LRU 与 reuse-prefix 动作。

项目的主要目标不是让所有请求一开始就快于 GPU-only 服务，而是在显存有限、上下文持续增长、
复用间隔不规则的生产负载中，用更大的可恢复工作集换取更高的跨请求有效上下文，并让策略随 trace
推进逐步适应；在没有信息差或没有复用的场景中，则尽量退回接近 LRU 的行为。

## 核心结果先看

在 GPU/CPU/SSD=`160/192/224` blocks、800-request 渐进压力 trace 下，SAVER 的等效跨请求可复用
工作集在 8 个主场景中有 6 个高于 GPU-only vLLM APC。优势集中在最符合系统定位的低资源、
高压力、长上下文和 Agent 工作负载：

| 场景 | 相对 GPU-only vLLM APC | 观察到的系统潜力 |
|---|---:|---|
| Coding Agent | **5.55×** | 仓库文件回访、编译日志污染与分支回退同时存在时，三级长期保留价值最高 |
| Multi-doc RAG | **2.40×** | 热 corpus 与一次性冷检索竞争时，减少 GPU APC 污染 |
| LongDoc | **2.02×** | 长文档反复问答、摘要与版本回访中保留更大有效工作集 |
| Tool Agent | **1.76×** | 工具等待、长输出、失败重试期间维持可恢复前缀 |
| Shared-prefix / Mixed | **1.04× / 1.11×** | 在共享前缀和混合生产流量中保持小幅收益 |
| Multi-turn RAG / Long Chat | **0.92× / 0.93×** | 未体现容量优势，但相对退化控制在 8% 以内 |

这组结果显示，SAVER 在当前热门的 Agentic Coding 与 Tool Agent 场景具有独特潜力：Agent 同时包含
长文档、RAG、长对话、工具等待、日志污染和 delayed return，恰好能利用三级数据层与在线策略的
组合优势。吞吐、TTFT 和资源仍在后文逐场并列报告，不用容量倍率掩盖代价。

![跨请求有效上下文扩展倍数](figures/final-matrix/effective-context-factor.png)

## 1. 目标描述与项目概述

大模型推理中的 KV Cache 随上下文长度近似线性增长。LongDoc、RAG、多轮对话、工具 Agent 和
代码 Agent 会不断产生长前缀、分支、暂停返回与跨请求复用；仅依靠 GPU APC 时，一旦关键前缀块
被淘汰，其后仍驻留的块也无法形成连续有效前缀。

DDL-SAVER 围绕这一问题实现了五项核心能力：

- **三级异构存储：** 在 GPU APC、CPU primary 与 SSD fixed-slot slab 之间保存和恢复完整 KV group。
- **last-copy 放置：** 在学习器行动前保护唯一可恢复副本，避免在线探索破坏数据面可恢复性。
- **在线自适应驱逐：** 双专家 Regret2 在每个 tier 内比较原生 LRU 与 reuse-prefix，只依据在线可见反馈调整份额。
- **真实物理命中：** 命中必须具有完整 payload、明确来源，并实际完成 CPU/SSD 到 GPU 的 load；目录和策略事件不算命中。
- **场景化评价：** 用 8 个业务场景、2 个退化护栏和独立 active-KV 赛道，同时测量容量、命中、吞吐、延迟与资源。

系统由数据层和策略层组成。数据层负责“完整 KV 在哪里、如何迁移和恢复”，策略层负责“在数据层
给出的合法动作中淘汰谁”；两层只通过在线信号、动作计划和 exact-applied 反馈通信，策略不直接
拥有物理 slot 或引用计数。

## 2. 赛题分析与相关工作

### 2.1 vLLM APC

[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
在 GPU block pool 内复用相同连续前缀，具有低开销和成熟的 allocator
生命周期，是本项目跨请求有效上下文的基础分母。但 GPU-only APC 的容量受显存约束，无法独立保存
超过 GPU 工作集的长期前缀。

DDL-SAVER 没有复制 vLLM allocator，而是对锁定的 vLLM 0.23.0 应用一组窄 hook：vLLM 提供当前
合法 victim window，SAVER 只返回候选位置，最终 applied victim、物理 slot、ref count 与 free queue
仍由 vLLM 决定。

### 2.2 LMCache

[LMCache](https://docs.lmcache.ai/) 是 CPU/本地磁盘 KV offload 的工程基线。正式矩阵使用 LMCache 0.4.7、
`LMCacheConnectorV1`、官方默认 256-token chunk、CPU 与 local-disk LRU，容量字节预算与 SAVER
保持一致。LMCache 的 external store/retrieve 计数与 SSD footprint 被纳入同一结果合同。

正式长 trace 复现了 LMCache 0.4.7 local-disk 中 resident key 重复异步写入和容量拒绝残留
put-task 导致的淘汰竞态。仓库在 [`patches/lmcache/`](patches/lmcache/) 保存公开、最小且透明的
锁定版本补丁；它不改变 LMCache 的容量、LRU、chunk size 或命中定义。

架构来源需要区分两个阶段：初赛原型曾基于 LMCache 的 pinned-memory、内存对象和多层 KV 传输
机制进行派生适配；当前正式版本已经替换为 SAVER 自研的 connector、CPU primary、SSD fixed-slot
tier、promotion、事务遥测与物理指标，活跃 SAVER 路径不依赖 LMCache 包或源码。实验表中的
LMCache 是独立安装的官方 0.4.7 wheel 加上述透明补丁，不是 SAVER 数据层。

### 2.3 SAVER 的差异

LMCache 和 GPU APC 主要提供确定性缓存机制；SAVER 进一步关心：哪些完整前缀在未来更值得存活、
当前 tier 的恢复代价是什么、热点漂移后何时应该降低 reuse 专家的份额，以及如何在不破坏 last-copy
的前提下探索不同 victim。在线学习只负责残余选择，不替代确定性数据面规则。

## 3. 系统架构

### 3.1 数据层、策略层与闭环接口

| 层次 | 负责内容 | 不负责内容 |
|---|---|---|
| 数据层 | GPU/CPU/SSD resident 状态、完整 group store/load、SSD slot、promotion、last-copy、真实物理事件 | 不预测未来访问，不决定专家份额 |
| 策略层 | 按 tier 比较 LRU 与 reuse-prefix、维护 paired advantage、选择合法 victim plan | 不分配物理 slot，不修改 ref count，不伪造 demotion 结果 |
| 闭环接口 | `PolicySignals → SAVERDecision → exact-applied feedback`，反馈连续前缀损失、真实恢复来源和成本 | phase/tenant 标签和未来 trace 不进入策略输入 |

数据层先将当前完整、可执行的候选及其恢复来源交给策略层；策略层只返回计划；vLLM/数据层完成
真实动作后再回传 applied 或 abort。这样既能让策略在线适应，也避免学习器越过 allocator 和
last-copy 的确定性边界。

```mermaid
flowchart TB
    W[8+2 canonical workload] --> R[native runner / progressive windows]
    R --> V[vLLM 0.23.0 Scheduler + PagedAttention]
    V --> G[GPU APC<br/>vLLM-owned allocator]
    V --> C[CPU primary<br/>SharedOffloadRegion]
    C --> S[SSD fixed-slot slab<br/>complete KV groups]
    S --> C
    C --> V
    G -. bounded victim window .-> P[last-copy + Regret2]
    C -. tier-local replacement .-> P
    S -. tier-local replacement .-> P
    P --> F[exact-applied feedback<br/>continuous prefix + recovery cost]
    F --> P
```

### 3.2 三层所有权

| 层级 | 当前实现 | 所有权与职责 |
|---|---|---|
| GPU | vLLM GPU APC / block pool | vLLM 拥有 allocator、ref count、slot 与真实 load 生命周期；SAVER 只在有界 hook 内排序合法候选。 |
| CPU | vLLM `SharedOffloadRegion` | 保存完整 CPU primary block，承担 SSD promotion 的提交目标和 GPU load 来源。 |
| SSD | `SAVERSSDSecondaryTier` | run-scoped 固定槽 slab，只发布完整逻辑 block/group，提供 last-copy backing。 |

外部恢复链固定为：

```text
SSD slot -> bounded staging -> CPU primary -> vLLM GPU load -> physical event
```

它不是 SSD direct-to-GPU，也不会另造 GPU allocator。SSD 读取只有在完整 group 校验和 CPU 提交完成后
才成为 resident；resource-skipped、目录存在或未完成 flight 都不能产生物理命中。

### 3.3 有界异步数据面

SSD 采用固定大小 slot、显式 reservation、pending bytes 与后台 job 上限。promotion 先预留完整前缀，
相同内容共享 flight；最后一个 consumer 退出后才释放相应状态。在线服务当前使用
`IdentityCodec(identity-v1)`，保持完整字节页，不宣称量化或压缩收益。

## 4. SAVER 在线学习策略

**All you need is Regret.**

三级数据层解决“缓存放在哪里、怎样完整恢复”，Regret2 解决“资源不足时应该淘汰谁”。SAVER 不预先
假定 LRU 或复用策略永远占优，而是把两者作为长期在线专家：每次只比较同一 tier、释放容量相同的
合法计划，根据动作真正执行后造成的连续前缀损失更新相对优势，再把优势平滑地转化为后续选择份额。
因此策略可以在规则短周期、长文档回访、热点漂移和深层恢复成本不同的阶段之间持续调整，而不需要
workload 标签、未来请求或离线训练。

### 4.1 last-copy：学习前的确定性基础

last-copy 先解决“这一动作会不会丢失最后一个可恢复副本”这个有确定答案的问题：

1. 按 complete group 划分 backed 与 unique 内容；
2. 优先保留唯一的下层恢复来源；
3. promotion 需要换出 source slot 时执行显式 source-slot transaction；
4. 只有剩余的完整、合法、可立即终结动作进入专家仲裁。

因此在线学习不能直接覆盖 last-copy，也不能把 hypothetical demotion 当作已经存在的副本。

### 4.2 双专家 Regret2

正式策略只保留两个专家：

- `lru`：遵循 vLLM/当前 tier 的原生最近最少使用次序；
- `reuse_prefix`：依据在线观察到的前缀复用价值形成 prefix-closure 计划，优先驱逐低价值后缀，避免
  淘汰前驱后留下暂时无法利用的后继碎片。

候选首先经过动作等价约束：两个计划必须 group 完整、立即合法、释放单位相同，而且实际 victim 集合
确实存在分歧。这样 Regret2 比较的是“同样释放这些空间，哪种淘汰对象更好”，而不是让某个专家通过
少释放容量获得虚假优势。GPU 仍受 vLLM 原生有界 victim window 约束；CPU/SSD 可以利用增量 resident
index 形成完整 group，但策略始终不拥有物理 slot 或 ref count。

### 4.3 从遗憾到选择份额

每个 tier 分别维护 reuse-prefix 相对 LRU 的 paired advantage（配对优势），避免 CPU 的廉价恢复收益
授权 GPU 做破坏关键前缀的动作。正式主损失是 `continuous_prefix_v1`：若淘汰某块导致连续可复用
前缀在位置 `p` 截断，其后失效的完整 prefix tokens 都计入损失；这比普通“缓存里还剩多少块”更贴近
vLLM APC 必须从开头连续命中的真实语义。恢复成本只作为次级信号，不能用少搬几个块掩盖关键前缀
被截断。

一次 clean feedback 的更新过程为：

```text
prefix advantage = normalized(loss_LRU - loss_reuse)
cost advantage   = normalized(cost_LRU - cost_reuse)
online signal    = prefix advantage + 0.2 × cost advantage
expert weight    = exp(± η × signal), η = 0.5
```

优势采用 `15/16` 的指数衰减，只在本 tier 收到可信反馈时老化。热点改变后，旧阶段积累的优势会逐步
退出；稳定热点下，新证据又会持续提高有效专家的份额。最终仲裁使用 deterministic smooth weighted
rotation（确定性平滑加权轮转），而不是“优势为正就 100% 接管”的二值开关，因此 LRU 与 reuse-prefix
始终保留与在线证据相称的曝光机会。

### 4.4 事务反馈闭环

缓存替换会改变后续系统状态，只有“计划被提出”远远不足以成为学习样本。SAVER 把一次动作拆成
选择、真实应用和后续访问三个阶段：

1. 两个专家生成计划，Regret2 选择其一；未应用的选择直接丢弃；
2. manager 回传 exact-applied group 后建立 provisional action；动作所属请求 clean 才正式发布，
   abort/rollback 则删除；
3. 后续请求真正访问相关内容时，记录事实恢复和动作时可用的 fallback 反事实；反馈请求 clean 后提交，
   abort 时重新等待下一次可信访问。

反馈记录：

- 动作截断的连续物理前缀 token；
- chosen 与 counterfactual 动作的恢复来源；
- CPU、SSD load 或 recompute 的实际成本；
- overlap、逻辑世代失配和未发生动作。

只有 exact-applied 且来源可信的事务进入 paired advantage；缺失信息被 censor，而不是写成零损失。
每个 tier 只在收到本 tier 的 clean feedback 时更新一次 EWMA，从而避免全局请求时钟把稀疏证据双重衰减。

### 4.5 在线适应而非静态接管

Regret2 优化的是不断变化的完整运行轨迹，不宣称任何单次 reuse 动作都优于 LRU，也不把内部 advantage
直接冒充端到端收益。它的预期行为是：低压力和证据不足时接近 LRU；稳定复用形成后逐步增加
reuse-prefix 份额；热点漂移时通过新反馈与衰减降低旧优势；在高压力、长复用间隔下利用 CPU/SSD
保留的前缀扩大有效工作集。

为检验这种行为，正式 trace 同时包含 warmup、逐级容量压力、热点变化和 delayed return，并额外保留
对称 LRU-friendly 与 no-reuse 两个护栏。README 报告的收益全部来自相同 trace 上的真实物理结果，
不使用策略内部 loss 或离线回放替代缓存命中、吞吐和延迟。

## 5. Workload 与 Trace 设计

正式测试不是为单个指标分别造场景，而是在每个业务场景中同时测量全部指标。旧的
scan-drift-return、reuse-probability-cost、tenant-burst-delayed-branch 被作为正交压力注入多个业务
拓扑。

| 场景 | 真实复用形态与压力 |
|---|---|
| LongDoc 重复问答与摘要 | 热/冷长文档、section growth、revision、旧版本回归与冷扫描污染 |
| 多文档 RAG | 热 corpus、冷检索、文档组合变化与排列变化 |
| Multi-turn RAG | 完整历史增长、检索结果增加/替换/重排、暂停后返回 |
| 长对话与会话恢复 | 活跃、间歇、休眠会话，共享 system prefix 与私有历史 |
| Agent 工具调用 | 工具等待、长输出、failure/retry、branch rollback |
| Agentic Coding | 仓库文件回访、编译日志污染、失败分支与旧约束回归 |
| Shared-prefix Fan-out | system prompt、few-shot、tool schema 的高 fan-out 与版本切换 |
| 多租户混合生产负载 | LongDoc、RAG、chat、Agent、短请求、burst 与热点漂移共池竞争 |

场景分类参考了 [LMCache serving benchmark](https://docs.lmcache.ai/cli/bench.html)、
[LongBench](https://github.com/THUDM/LongBench) 与
[vLLM multi-turn benchmark](https://github.com/vllm-project/vllm-bench) 的业务拓扑；所有 trace 均由
本仓库生成器物化，并使用同一原生 runner 执行。

另外保留：

- `guardrail-symmetric`：信息对称、对 LRU 友好，检查 SAVER 能否自然退让；
- `guardrail-seeded-no-reuse`：无跨请求复用，测量纯管理开销；
- active-KV 独立赛道：测量单请求最高有效上下文，不与跨请求倍率相乘。

### 5.1 Progressive capacity trace

每个“场景 × 系统”只启动一次长运行。800-request trace 内含 warmup 与五个 scored windows，工作集
从 GPU 内逐步增长到 GPU+CPU、三级容量和 overflow，同时保留热点漂移与 delayed return：

```text
warmup -> w02 -> w03 -> w04 -> w05 -> w06
          low pressure         high pressure / overflow
```

这比为每个 WSS 独立重启一次服务更高效，也能直接观察 SAVER 从低压力接近基线到高压力逐步适应的过程。

## 6. 评价指标与实验合同

正式系统固定为：`saver`、`lmcache`、`vllm_apc`、`native`。四者共享相同 Qwen3-4B 模型、
RTX 5090D、arrival、trace、GPU blocks、输出长度和采样配置。

| 系统 | 缓存边界 |
|---|---|
| native | GPU-only，显式关闭 APC 与外部 KV 存储 |
| vLLM APC | GPU-only，显式开启原生 Automatic Prefix Caching |
| LMCache | GPU APC + CPU/local-disk offload |
| DDL-SAVER | GPU APC + CPU/SSD 三级数据面 + 双专家 Regret2 |

每个场景分别输出以下指标，禁止跨场景平均掩盖退化：

1. **跨请求有效上下文扩展倍数：** 每个窗口以 reusable WSS × 连续物理前缀复用率得到等效可复用
   工作集，取最大值并除以同场景 GPU-only vLLM APC 的最大等效值；
2. **连续物理缓存命中率：** 在第一个物理缺口处停止计数；
3. **总 token 吞吐量：** 只统计成功请求；
4. **mean TTFT：** 从请求到首 token 的端到端等待；
5. **资源占用：** CPU、RSS、进程 I/O、GPU memory 与 SSD allocated footprint。

另行保留“服务合格容量”：只有连续物理命中率、吞吐 guardrail 和 mean TTFT guardrail 同时通过的
窗口才进入该边界。它不替代跨请求有效上下文主指标。外部 KV retrieval 延迟仅作为 SAVER 内部诊断，
因其他系统缺少同口径遥测，不再制作跨系统对比图。单请求 active-KV 采用独立分母。

## 7. 正式实验结果

实验环境：4 台同配置 RTX 5090D 32GB、24 vCPU、90GB 可分配内存，Qwen3-4B、vLLM 0.23.0、
LMCache 0.4.7、CUDA compiler 13.2、16-token vLLM block；固定逻辑容量为 GPU/CPU/SSD =
`160/192/224` blocks，CPU/SSD字节预算约为453/528 MiB。每场800 requests，其中560个scored
requests，并发32；同场景四系统共享trace、arrival、输出长度和采样参数，单机内部串行执行。

当前已获得29/32条主场景结果：SAVER、native与vLLM-APC的8个主场景全部闭合；LMCache的
LongDoc、Multi-doc RAG、Tool Agent、Coding Agent与Shared-prefix Fan-out合格，Multi-turn RAG和
Mixed Production因进程生命周期失败记为N/A。Long Chat 已实际独立补跑，但在当前极严苛低资源配置下
持续出现37.7 MiB内存块分配失败且无可驱逐 candidate，未产出合格 result，因此记为N/A。另有4个对称护栏结果合格、4个no-reuse护栏结果完成开销测量；后者按定义没有
reusable token，因此命中率和容量倍率为N/A。

跨请求倍率的分母是同场景 GPU-only vLLM APC 最大等效可复用工作集；`1.000×` 是 APC 自身。
吞吐与 TTFT 不进入该倍率，而是在同一场景并列报告。没有真实运行结果或没有可复用 token 时才显示
`N/A`。

| 场景 | 系统 | 跨请求倍率 | 连续物理命中 | 吞吐 tok/s | mean TTFT ms | CPU cores | RSS GiB | GPU GiB | SSD MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LongDoc | saver | 2.024× | 74.70% | 5355.0 | 59.8 | 1.64 | 4.40 | 8.92 | 504.0 |
| LongDoc | lmcache | 1.000× | 32.39% | 5354.9 | 58.2 | 1.38 | 3.91 | 8.99 | 552.0 |
| LongDoc | vllm_apc | 1.000× | 28.38% | 5354.9 | 45.1 | 1.13 | 3.47 | 8.90 | 0.0 |
| LongDoc | native | N/A | 0.00% | 5354.7 | 61.0 | 1.12 | 3.45 | 8.90 | 0.0 |
| Multi-doc RAG | saver | 2.398× | 30.33% | 4005.6 | 298.1 | 0.78 | 4.61 | 9.08 | 504.0 |
| Multi-doc RAG | lmcache | 1.525× | 19.18% | 4005.5 | 370.2 | 0.89 | 3.91 | 9.11 | 536.0 |
| Multi-doc RAG | vllm_apc | 1.000× | 15.51% | 4005.4 | 285.9 | 0.57 | 3.47 | 9.07 | 0.0 |
| Multi-doc RAG | native | N/A | 0.00% | 4005.5 | 359.4 | 0.69 | 3.46 | 9.07 | 0.0 |
| Multi-turn RAG | saver | 0.925× | 45.42% | 8117.9 | 813.0 | 1.14 | 4.54 | 9.10 | 504.0 |
| Multi-turn RAG | lmcache | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Multi-turn RAG | vllm_apc | 1.000× | 39.76% | 8165.5 | 525.4 | 1.05 | 3.47 | 9.17 | 0.0 |
| Multi-turn RAG | native | N/A | 0.00% | 6210.6 | 4196.4 | 1.09 | 3.46 | 9.17 | 0.0 |
| Long chat | saver | 0.932× | 44.36% | 8011.1 | 8177.0 | 1.08 | 4.42 | 9.05 | 504.0 |
| Long chat | lmcache | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Long chat | vllm_apc | 1.000× | 59.19% | 9704.7 | 587.0 | 0.98 | 3.46 | 9.16 | 0.0 |
| Long chat | native | N/A | 0.00% | 7102.8 | 10814.7 | 1.11 | 3.56 | 9.12 | 0.0 |
| Tool Agent | saver | 1.761× | 51.19% | 6055.6 | 283.1 | 1.34 | 4.99 | 9.05 | 504.0 |
| Tool Agent | lmcache | 1.000× | 34.29% | 6055.0 | 243.8 | 1.29 | 3.94 | 9.14 | 532.0 |
| Tool Agent | vllm_apc | 1.000× | 32.30% | 6055.2 | 181.8 | 0.90 | 3.45 | 9.02 | 0.0 |
| Tool Agent | native | N/A | 0.00% | 5507.8 | 5270.6 | 1.01 | 3.45 | 9.02 | 0.0 |
| Coding Agent | saver | 5.553× | 67.45% | 3462.2 | 53.9 | 1.31 | 4.41 | 8.93 | 504.0 |
| Coding Agent | lmcache | 1.345× | 13.29% | 3462.2 | 58.6 | 1.26 | 3.89 | 9.02 | 520.0 |
| Coding Agent | vllm_apc | 1.000× | 10.70% | 3462.1 | 38.6 | 0.97 | 3.45 | 9.01 | 0.0 |
| Coding Agent | native | N/A | 0.00% | 3462.2 | 40.9 | 0.98 | 3.47 | 9.01 | 0.0 |
| Shared prefix | saver | 1.038× | 78.87% | 7090.0 | 4825.8 | 1.07 | 4.93 | 9.02 | 504.0 |
| Shared prefix | lmcache | 1.216× | 85.71% | 9476.5 | 634.3 | 1.08 | 3.96 | 9.04 | 552.0 |
| Shared prefix | vllm_apc | 1.000× | 72.96% | 9475.8 | 563.8 | 0.89 | 3.55 | 9.02 | 0.0 |
| Shared prefix | native | N/A | 0.00% | 7557.1 | 10584.0 | 1.10 | 3.46 | 9.08 | 0.0 |
| Mixed | saver | 1.106× | 48.73% | 6249.1 | 370.4 | 0.91 | 4.51 | 9.17 | 504.0 |
| Mixed | lmcache | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Mixed | vllm_apc | 1.000× | 44.12% | 6249.5 | 343.6 | 0.67 | 3.55 | 9.10 | 0.0 |
| Mixed | native | N/A | 0.00% | 6143.7 | 1324.0 | 0.99 | 3.45 | 9.10 | 0.0 |
### 7.1 分场景图表

![跨请求有效上下文扩展倍数](figures/final-matrix/effective-context-factor.png)

![连续物理命中率](figures/final-matrix/cache-hit-rate.png)

![吞吐量](figures/final-matrix/throughput.png)

![Mean TTFT](figures/final-matrix/mean-ttft.png)

![资源占用](figures/final-matrix/resource-usage.png)

### 7.2 压力增长与在线适应

![Progressive pressure curves](figures/final-matrix/progressive-pressure.png)

![SAVER相对收益热图](figures/final-matrix/saver-relative-gain.png)

### 7.3 退化护栏与纯管理开销

对称护栏用于检查信息差消失时策略是否仍接近原生基线；no-reuse 护栏没有跨请求复用，只报告正常请求路径的
吞吐、mean TTFT 和资源开销，不把零样本写成 0% 命中。对称护栏中 SAVER 的吞吐为 `4381.7 tok/s`，
与 vLLM APC 的 `4381.6 tok/s` 基本一致；no-reuse 中四系统吞吐均约 `252.1 tok/s`。

| 护栏 | 系统 | 连续物理命中 | 吞吐 tok/s | mean TTFT ms | CPU cores | RSS GiB |
|---|---|---:|---:|---:|---:|---:|
| Symmetric | saver | 24.66% | 4381.7 | 315.8 | 0.77 | 4.53 |
| Symmetric | LMCache | 25.69% | 4381.7 | 401.7 | 0.94 | 3.98 |
| Symmetric | vLLM APC | 25.03% | 4381.6 | 287.1 | 0.56 | 3.55 |
| Symmetric | native | 0.00% | 4381.6 | 440.9 | 0.72 | 3.56 |
| No reuse | saver | N/A | 252.1 | 14.6 | 0.85 | 3.98 |
| No reuse | LMCache | N/A | 252.1 | 13.8 | 0.85 | 4.00 |
| No reuse | vLLM APC | N/A | 252.1 | 14.5 | 0.85 | 3.55 |
| No reuse | native | N/A | 252.1 | 13.0 | 0.85 | 3.56 |

![退化护栏](figures/final-matrix/guardrail-overhead.png)

### 7.4 单请求最高有效上下文

独立 active-KV 原生实验已闭合的容量边界为：

| 系统 | 单请求最高有效上下文 |
|---|---:|
| native GPU-only | 159 blocks |
| SAVER active-KV | 287 blocks |
| 扩展倍数 | **1.805×** |

该结果属于单请求数据面能力，不归因于 Regret2，也不与跨请求有效上下文倍率相乘。

### 7.5 LMCache 对照的低资源边界

四系统按相同字节预算比较：LMCache 的 CPU 层约 453 MiB、local-disk 层约 528 MiB，并发为 32；
其默认 256-token chunk 在当前模型上单块约 37.7 MiB，因此 CPU 层只能容纳约十余个 chunk。这个配置
用于检验极低资源下的缓存能力，明显严于 LMCache 常见的数 GiB CPU 配置。Multi-turn RAG 和 Mixed
Production 在该压力下暴露 pin/eviction 生命周期失败，保留为 N/A；失败请求不计入吞吐或命中。
Long Chat 已改为单场独立补跑，仍因持续内存块分配失败与无可驱逐 candidate 未完成。以上现象只说明本次
固定 geometry 下的结果，不泛化为 LMCache 在常规配置下不可用。

### 7.6 请求抢占专项实验

队友完成的抢占压力实验比较 native、旧策略与集合规划。集合规划在会话分支、RAG 和 Agent 三类
请求中统一考虑可释放块集合与 CPU 中已有 KV，最终将总重算量从 native 的 `7811` tokens 降至
`6445` tokens（`-17.5%`）；抢占次数由旧策略的 `7` 次降为 `5` 次，与 native 相同。此前退化最
明显的 Agent 场景从旧策略的 `4460` tokens、`4` 次抢占，收敛到 `2149` tokens、`2` 次抢占，
同时优于 native 的 `2394` tokens。

![请求抢占集合规划](figures/final-matrix/preemption-strategy.png)

## 8. 借鉴边界与本队增量

本项目参考了 vLLM/PagedAttention 的 GPU KV 生命周期和 APC、LMCache 的分层 KV 数据移动经验，
并参考 LongBench、LMCache serving benchmark 与 vLLM multi-turn benchmark 设计业务拓扑。初赛
LMCache-derived 数据面、上游许可证、论文和项目链接均在
[`docs/references/`](docs/references/) 与 [`third_party/`](third_party/) 中公开记录。

本队增量包括：在不接管 vLLM allocator/ref count 的前提下实现窄 victim hook；自研 CPU primary、
SSD fixed-slot tier、promotion、last-copy 与事务遥测；实现分 tier 双专家 Regret2 和连续前缀反馈；
实现请求集合抢占；构建 8+2 progressive workload、物理命中归并和统一原生 runner。当前 SAVER
并非 LMCache 的策略插件或数据面分支。

## 9. AI 辅助使用

项目使用 ChatGPT/Codex、Claude Code 辅助数据清理、代码阅读与局部实现、论文和官方资料筛选、
批量测试与实验监控、结果整理、制图及文档排版。赛题理解、架构决策、参数冻结、异常采信、代码
合并和最终材料均由队员复核。完整说明见 [`docs/ai-usage/README.md`](docs/ai-usage/README.md)。

## 10. 开发历程与关键演进

项目经历了从初赛原型到当前正式系统的多轮重构：

1. **Connector 原型：** 打通 vLLM、CPU offload 与基础 KV 回填，建立真实 GPU load 语义；
2. **三级数据面：** 引入完整 group、SSD fixed-slot、reservation、shared flight 与 promotion；
3. **物理所有权收敛：** 删除平行 allocator 设想，让 vLLM 始终拥有 slot、ref count 与 free queue；
4. **last-copy 事务：** 将唯一副本、source-slot 与普通 replacement 分离；
5. **在线策略演进：** 从早期 Ghost/FTRL 与多专家探索，收敛为 LRU + reuse-prefix 双专家 Regret2；
6. **反馈质量修复：** 建立 exact-applied、chosen/counterfactual、真实 tier 来源和 continuous-prefix 反馈；
7. **热路径优化：** 引入 resident index、不可行计划短路、tier-local EWMA，去除重复 resident 扫描；
8. **Workload v3：** 从机制型小 trace 重构为 8+2 业务场景与 progressive capacity 长 trace；
9. **正式矩阵：** 在四台同配置 RTX 5090D 上比较 SAVER、LMCache、native 与 vLLM APC。

初赛 README 中的 Ghost+FTRL 八维评分、packed MLT、压缩矩阵和纯 out-of-tree connector 是历史探索，
不代表当前正式路径。历史由 Git 保留，当前架构以 [`docs/design.md`](docs/design.md) 为准。

## 11. 仓库结构

| 路径 | 内容 |
|---|---|
| [`src/saver/`](src/saver/) | Regret2、resident index、事务反馈与策略信号 |
| [`src/integration/vllm/`](src/integration/vllm/) | SAVER offloading spec/connector、SSD tier、promotion 与 active-KV |
| [`src/runtime/`](src/runtime/) | 正式 runner、物理指标、资源采样与 scorecard |
| [`experiments/workload_generation/`](experiments/workload_generation/) | 8+2 workload IR、graph、compiler 与物化入口 |
| [`experiments/run_business_benchmark.py`](experiments/run_business_benchmark.py) | 四系统 progressive matrix driver |
| [`patches/vllm/`](patches/vllm/) | 锁定 vLLM 0.23.0 的窄 GPU APC/active-KV patch |
| [`patches/lmcache/`](patches/lmcache/) | LMCache 0.4.7 local-disk 最小竞态补丁 |
| [`tests/test_saver/`](tests/test_saver/) | 策略、数据面、runner、workload 与指标测试 |
| [`docs/`](docs/) | 设计、策略合同、证据语义、复现和动态状态 |

## 12. 快速复现

### 12.1 实机演示前端

录制功能演示可使用薄前端查看系统、场景和固定参数；它复用正式 `run_business_benchmark`，不另造一套
数据路径：

```bash
python -m experiments.demo_cli list
python -m experiments.demo_cli plan --catalog longdoc --arm saver \
  --model-path /path/to/Qwen3-4B --output-root /tmp/ddl-saver-demo
python -m experiments.demo_cli run --catalog longdoc --arm saver \
  --model-path /path/to/Qwen3-4B --output-root /tmp/ddl-saver-demo-saver
```

演示用 `160` 请求 smoke trace，正式性能结论仍使用 `800+` 请求 progressive trace。运行
`python -m experiments.demo_cli --help` 或对应子命令的 `--help` 可查看参数；`--model-path` 指本地模型，
`--output-root` 必须放在仓库外，`--catalog` 选择场景，`--arm` 选择系统，其他参数固定运行 geometry。

完整环境和命令见 [`docs/reproduction.md`](docs/reproduction.md) 与
[`experiments/EXPERIMENT_GUIDE.md`](experiments/EXPERIMENT_GUIDE.md)。正式入口示例：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/Qwen3-4B \
  --output-root /data/ddl-saver-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 2359296
```

单系统或单场景可重复指定 `--arm` 与 `--catalog`。结果目录必须位于仓库外；runner 会保存完整 argv、
环境摘要、请求结果、物理事件、资源采样与失败诊断。

## 13. 测试与证据边界

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

项目只把以下证据称为正命中：完整 payload、真实 CPU/SSD 来源、成功 GPU load completion、连续前缀
计数和代表性输出正确。策略选择、catalog resident、SSD 文件数和普通 API counter 都不能替代物理证据。

正式结果仍受单模型、单卡 5090D、固定 tier geometry 和 800-request trace 限制；N/A 与失败场景不会
被跨场景平均隐藏。最新动态资格与工件位置见 [`docs/current-status.md`](docs/current-status.md)。

## 14. 第三方边界

- vLLM 与 LMCache 均遵循 Apache-2.0；仓库只保存锁定版本的最小补丁，不复制完整上游源码。
- GPU allocator、ref count 与 slot 生命周期由 vLLM 保持所有权。
- 当前在线 SSD codec 为 identity，不宣称压缩收益。
- AI 使用范围与人工复核边界见 [`docs/ai-usage/README.md`](docs/ai-usage/README.md)。
