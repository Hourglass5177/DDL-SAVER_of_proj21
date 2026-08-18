# DDL-SAVER：面向AI推理负载的异构KVCache存储管理系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile
**E**viction and **R**eloading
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

| 场景                         | 相对 GPU-only vLLM APC | 观察到的系统潜力                           |
| -------------------------- | --------------------:| ---------------------------------- |
| Coding Agent               | **5.55×**            | 仓库文件回访、编译日志污染与分支回退同时存在时，三级长期保留价值最高 |
| Multi-doc RAG              | **2.40×**            | 热 corpus 与一次性冷检索竞争时，减少 GPU APC 污染  |
| LongDoc                    | **2.02×**            | 长文档反复问答、摘要与版本回访中保留更大有效工作集          |
| Tool Agent                 | **1.76×**            | 工具等待、长输出、失败重试期间维持可恢复前缀             |
| Shared-prefix / Mixed      | **1.04× / 1.11×**    | 在共享前缀和混合生产流量中保持小幅收益                |
| Multi-turn RAG / Long Chat | **0.92× / 0.93×**    | 未体现容量优势，但相对退化控制在 8% 以内             |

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

| 层次   | 负责内容                                                                            | 不负责内容                                    |
| ---- | ------------------------------------------------------------------------------- | ---------------------------------------- |
| 数据层  | GPU/CPU/SSD resident 状态、完整 group store/load、SSD slot、promotion、last-copy、真实物理事件 | 不预测未来访问，不决定专家份额                          |
| 策略层  | 按 tier 比较 LRU 与 reuse-prefix、维护 paired advantage、选择合法 victim plan               | 不分配物理 slot，不修改 ref count，不伪造 demotion 结果 |
| 闭环接口 | `PolicySignals → SAVERDecision → exact-applied feedback`，反馈连续前缀损失、真实恢复来源和成本     | phase/tenant 标签和未来 trace 不进入策略输入         |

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

| 层级  | 当前实现                       | 所有权与职责                                                                  |
| --- | -------------------------- | ----------------------------------------------------------------------- |
| GPU | vLLM GPU APC / block pool  | vLLM 拥有 allocator、ref count、slot 与真实 load 生命周期；SAVER 只在有界 hook 内排序合法候选。 |
| CPU | vLLM `SharedOffloadRegion` | 保存完整 CPU primary block，承担 SSD promotion 的提交目标和 GPU load 来源。             |
| SSD | `SAVERSSDSecondaryTier`    | run-scoped 固定槽 slab，只发布完整逻辑 block/group，提供 last-copy backing。           |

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

| 场景                    | 真实复用形态与压力                                           |
| --------------------- | --------------------------------------------------- |
| LongDoc 重复问答与摘要       | 热/冷长文档、section growth、revision、旧版本回归与冷扫描污染          |
| 多文档 RAG               | 热 corpus、冷检索、文档组合变化与排列变化                            |
| Multi-turn RAG        | 完整历史增长、检索结果增加/替换/重排、暂停后返回                           |
| 长对话与会话恢复              | 活跃、间歇、休眠会话，共享 system prefix 与私有历史                   |
| Agent 工具调用            | 工具等待、长输出、failure/retry、branch rollback              |
| Agentic Coding        | 仓库文件回访、编译日志污染、失败分支与旧约束回归                            |
| Shared-prefix Fan-out | system prompt、few-shot、tool schema 的高 fan-out 与版本切换 |
| 多租户混合生产负载             | LongDoc、RAG、chat、Agent、短请求、burst 与热点漂移共池竞争          |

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

| 系统        | 缓存边界                                     |
| --------- | ---------------------------------------- |
| native    | GPU-only，显式关闭 APC 与外部 KV 存储              |
| vLLM APC  | GPU-only，显式开启原生 Automatic Prefix Caching |
| LMCache   | GPU APC + CPU/local-disk offload         |
| DDL-SAVER | GPU APC + CPU/SSD 三级数据面 + 双专家 Regret2    |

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
`160/192/224` blocks，CPU/SSD 字节预算约为 453/528 MB（432/504 MiB）。每场800 requests，其中560个scored
requests，并发32；同场景四系统共享trace、arrival、输出长度和采样参数，单机内部串行执行。

当前已获得29/32条主场景结果：SAVER、native与vLLM-APC的8个主场景全部闭合；LMCache的
LongDoc、Multi-doc RAG、Tool Agent、Coding Agent与Shared-prefix Fan-out合格，Multi-turn RAG和
Mixed Production因进程生命周期失败记为N/A。Long Chat 已实际独立补跑，但在当前极严苛低资源配置下
持续出现37.7 MiB内存块分配失败且无可驱逐 candidate，未产出合格 result，因此记为N/A。另有4个对称护栏结果合格、4个no-reuse护栏结果完成开销测量；后者按定义没有
reusable token，因此命中率和容量倍率为N/A。

跨请求倍率的分母是同场景 GPU-only vLLM APC 最大等效可复用工作集；`1.000×` 是 APC 自身。
吞吐与 TTFT 不进入该倍率，而是在同一场景并列报告。没有真实运行结果或没有可复用 token 时才显示
`N/A`。

| 场景             | 系统       | 跨请求倍率  | 连续物理命中 | 吞吐 tok/s | mean TTFT ms | CPU cores | RSS GiB | GPU GiB | SSD MiB |
| -------------- | -------- | ------:| ------:| --------:| ------------:| ---------:| -------:| -------:| -------:|
| LongDoc        | saver    | 2.024× | 74.70% | 5355.0   | 59.8         | 1.64      | 4.40    | 8.92    | 504.0   |
| LongDoc        | lmcache  | 1.000× | 32.39% | 5354.9   | 58.2         | 1.38      | 3.91    | 8.99    | 552.0   |
| LongDoc        | vllm_apc | 1.000× | 28.38% | 5354.9   | 45.1         | 1.13      | 3.47    | 8.90    | 0.0     |
| LongDoc        | native   | N/A    | 0.00%  | 5354.7   | 61.0         | 1.12      | 3.45    | 8.90    | 0.0     |
| Multi-doc RAG  | saver    | 2.398× | 30.33% | 4005.6   | 298.1        | 0.78      | 4.61    | 9.08    | 504.0   |
| Multi-doc RAG  | lmcache  | 1.525× | 19.18% | 4005.5   | 370.2        | 0.89      | 3.91    | 9.11    | 536.0   |
| Multi-doc RAG  | vllm_apc | 1.000× | 15.51% | 4005.4   | 285.9        | 0.57      | 3.47    | 9.07    | 0.0     |
| Multi-doc RAG  | native   | N/A    | 0.00%  | 4005.5   | 359.4        | 0.69      | 3.46    | 9.07    | 0.0     |
| Multi-turn RAG | saver    | 0.925× | 45.42% | 8117.9   | 813.0        | 1.14      | 4.54    | 9.10    | 504.0   |
| Multi-turn RAG | lmcache  | N/A    | N/A    | N/A      | N/A          | N/A       | N/A     | N/A     | N/A     |
| Multi-turn RAG | vllm_apc | 1.000× | 39.76% | 8165.5   | 525.4        | 1.05      | 3.47    | 9.17    | 0.0     |
| Multi-turn RAG | native   | N/A    | 0.00%  | 6210.6   | 4196.4       | 1.09      | 3.46    | 9.17    | 0.0     |
| Long chat      | saver    | 0.932× | 44.36% | 8011.1   | 8177.0       | 1.08      | 4.42    | 9.05    | 504.0   |
| Long chat      | lmcache  | N/A    | N/A    | N/A      | N/A          | N/A       | N/A     | N/A     | N/A     |
| Long chat      | vllm_apc | 1.000× | 59.19% | 9704.7   | 587.0        | 0.98      | 3.46    | 9.16    | 0.0     |
| Long chat      | native   | N/A    | 0.00%  | 7102.8   | 10814.7      | 1.11      | 3.56    | 9.12    | 0.0     |
| Tool Agent     | saver    | 1.761× | 51.19% | 6055.6   | 283.1        | 1.34      | 4.99    | 9.05    | 504.0   |
| Tool Agent     | lmcache  | 1.000× | 34.29% | 6055.0   | 243.8        | 1.29      | 3.94    | 9.14    | 532.0   |
| Tool Agent     | vllm_apc | 1.000× | 32.30% | 6055.2   | 181.8        | 0.90      | 3.45    | 9.02    | 0.0     |
| Tool Agent     | native   | N/A    | 0.00%  | 5507.8   | 5270.6       | 1.01      | 3.45    | 9.02    | 0.0     |
| Coding Agent   | saver    | 5.553× | 67.45% | 3462.2   | 53.9         | 1.31      | 4.41    | 8.93    | 504.0   |
| Coding Agent   | lmcache  | 1.345× | 13.29% | 3462.2   | 58.6         | 1.26      | 3.89    | 9.02    | 520.0   |
| Coding Agent   | vllm_apc | 1.000× | 10.70% | 3462.1   | 38.6         | 0.97      | 3.45    | 9.01    | 0.0     |
| Coding Agent   | native   | N/A    | 0.00%  | 3462.2   | 40.9         | 0.98      | 3.47    | 9.01    | 0.0     |
| Shared prefix  | saver    | 1.038× | 78.87% | 7090.0   | 4825.8       | 1.07      | 4.93    | 9.02    | 504.0   |
| Shared prefix  | lmcache  | 1.216× | 85.71% | 9476.5   | 634.3        | 1.08      | 3.96    | 9.04    | 552.0   |
| Shared prefix  | vllm_apc | 1.000× | 72.96% | 9475.8   | 563.8        | 0.89      | 3.55    | 9.02    | 0.0     |
| Shared prefix  | native   | N/A    | 0.00%  | 7557.1   | 10584.0      | 1.10      | 3.46    | 9.08    | 0.0     |
| Mixed          | saver    | 1.106× | 48.73% | 6249.1   | 370.4        | 0.91      | 4.51    | 9.17    | 504.0   |
| Mixed          | lmcache  | N/A    | N/A    | N/A      | N/A          | N/A       | N/A     | N/A     | N/A     |
| Mixed          | vllm_apc | 1.000× | 44.12% | 6249.5   | 343.6        | 0.67      | 3.55    | 9.10    | 0.0     |
| Mixed          | native   | N/A    | 0.00%  | 6143.7   | 1324.0       | 0.99      | 3.45    | 9.10    | 0.0     |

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

| 护栏        | 系统       | 连续物理命中 | 吞吐 tok/s | mean TTFT ms | CPU cores | RSS GiB |
| --------- | -------- | ------:| --------:| ------------:| ---------:| -------:|
| Symmetric | saver    | 24.66% | 4381.7   | 315.8        | 0.77      | 4.53    |
| Symmetric | LMCache  | 25.69% | 4381.7   | 401.7        | 0.94      | 3.98    |
| Symmetric | vLLM APC | 25.03% | 4381.6   | 287.1        | 0.56      | 3.55    |
| Symmetric | native   | 0.00%  | 4381.6   | 440.9        | 0.72      | 3.56    |
| No reuse  | saver    | N/A    | 252.1    | 14.6         | 0.85      | 3.98    |
| No reuse  | LMCache  | N/A    | 252.1    | 13.8         | 0.85      | 4.00    |
| No reuse  | vLLM APC | N/A    | 252.1    | 14.5         | 0.85      | 3.55    |
| No reuse  | native   | N/A    | 252.1    | 13.0         | 0.85      | 3.56    |

![退化护栏](figures/final-matrix/guardrail-overhead.png)

### 7.4 单请求最高有效上下文

独立 active-KV 原生实验已闭合的容量边界为：

| 系统              | 单请求最高有效上下文 |
| --------------- | ----------:|
| native GPU-only | 159 blocks |
| SAVER active-KV | 287 blocks |
| 扩展倍数            | **1.805×** |

该结果属于单请求数据面能力，不归因于 Regret2，也不与跨请求有效上下文倍率相乘。

### 7.5 LMCache 对照的低资源边界

四系统按相同字节预算比较：LMCache 的 CPU 层约 453 MB（432 MiB）、local-disk 层约 528 MB
（504 MiB），并发为 32；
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

## 10. 开发历史、历程与关键演进

### 10.1 从初赛原型到正式系统

项目没有沿着最初方案简单堆叠功能，而是围绕真实 vLLM 数据路径、在线策略和评测口径持续重构：

| 阶段              | 主要工作                                                             | 形成的认识与结果                            |
| --------------- | ---------------------------------------------------------------- | ----------------------------------- |
| 1. Connector 原型 | 打通 vLLM、CPU offload 与基础 KV 回填                                    | 首先证明外部 KV 能真实回到 GPU，建立后续工作的物理数据面基础  |
| 2. 三级数据层        | 加入 SSD fixed-slot、完整 group、reservation、shared flight 与 promotion | 从“保存一份文件”升级为有容量、生命周期和并发边界的三级缓存      |
| 3. 所有权收敛        | 放弃平行 allocator，让 vLLM 始终拥有 slot、ref count 与 free queue           | 避免两套物理状态失配，SAVER 只管理逻辑内容、SSD 和决策    |
| 4. last-copy 事务 | 区分 backed/unique，增加 source-slot exchange                         | 在线探索之前先保证最后完整副本不会被普通替换破坏            |
| 5. 在线策略探索       | 先后尝试 Ghost/FTRL、多专家、reuse-recency 与恢复成本专家                        | 认识到专家更多不等于收益更好，最终收敛为可解释的两专家 Regret2 |
| 6. 反馈与目标对齐      | 建立 exact-applied、clean/abort、事实/反事实来源和连续前缀损失                     | 学习目标从零散块和代理成本转向真实 APC 连续前缀价值        |
| 7. 热路径优化        | 增量 resident index、不可行计划短路、tier-local EWMA                        | 去除重复 resident 扫描和无收益的候选复杂化          |
| 8. Workload v3  | 从机制型小 trace 重构为 8+2 业务场景和 progressive-capacity 长 trace           | 在同一场景同时测容量、命中、吞吐、延迟和资源，并观察在线适应过程    |
| 9. 请求抢占         | 从队尾选择扩展到低重算单请求与 CPU-backed 集合规划                                  | 将块级驱逐之外的请求级显存释放纳入系统优化               |
| 10. 正式矩阵与交付     | 四台同配置 RTX 5090D，完成四系统 8+2 原生矩阵、图表和复现链                            | 用真实请求、物理事件和资源采样形成可审核结论              |

初赛 README 中的 Ghost+FTRL 八维评分、packed MLT、压缩矩阵和纯 out-of-tree connector 是历史探索，
不代表当前正式路径。历史由 Git 保留，当前架构以 [`docs/design.md`](docs/design.md) 为准。

### 10.2 遇到的主要问题与解决方法

#### 问题一：逻辑命中不等于真实复用

早期实现容易把 catalog 存在、lookup positive 或策略事件当成命中，但这些状态并不能证明 payload
完整，更不能证明数据已经加载到 GPU。为此我们建立了 CPU-primary/SSD-promotion 的物理来源事件，
只有完整 group 真正完成 GPU load 才计入命中；连续前缀在第一个物理缺口处停止，scorecard 再从 raw
requests、events 与资源采样重算。这解决了“指标很好看，但数据面并未真实受益”的测量问题。

#### 问题二：复制 vLLM 物理状态会导致所有权混乱

如果 SAVER 自己维护另一套 allocator、ref count 或物理 block ID，状态会在异步 store/load、释放和
取消时失配。最终设计让 vLLM 始终拥有 GPU/CPU 物理生命周期，SAVER 只把 OffloadKey 当作不透明逻辑
身份，通过锁定版本的窄 hook 在原生合法候选中选择。这一重构减少了侵入范围，也使策略与物理执行闭合。

#### 问题三：promotion 可能为了恢复新数据而覆盖唯一副本

CPU 满载时，从 SSD 恢复前缀需要腾出 CPU 槽；若只按普通 LRU 处理，可能覆盖尚无其他 backing 的内容，
造成 last-copy 丢失或 source-slot 循环依赖。我们把唯一副本保护从学习器中剥离，先执行 backing-safe
完整组选择和 source-slot exchange，无法安全预留时回退重算，不让在线权重越过可恢复性底线。

#### 问题四：反馈记账更完整，却没有转化为有效上下文

只优化单块恢复成本会偏好“搬运更少”的动作，但一次靠前的缺口可能让大量后继块失去连续复用价值；
动作时的 hypothetical fallback 若忽略实际 demotion，也会高估反事实损失。我们将正式反馈改为
`continuous_prefix_v1`，以连续物理前缀截断为主损失、真实恢复成本为次级信号，并使用 residency epoch、
exact-applied 与 clean/abort 事务排除未发生动作和错误世代。

#### 问题五：在线仲裁一度从平滑学习退化为二值接管

“优势为正就几乎全部选择 reuse 专家”会在热点切换后保留过时优势，造成长时间错误接管。我们恢复
deterministic smooth weighted rotation，按 tier 维护 paired advantage，以 `15/16` 衰减和持续曝光
让新阶段证据能够纠偏；同时从实验性的 reuse-recency 回到历史证据更充分的 reuse-prefix。

#### 问题六：策略热路径和重复规划抬高 TTFT

调度器重试会反复访问相同 resident 集合，完整扫描和无条件构造第二专家计划带来不必要开销。我们引入
增量 resident index，在 LRU 计划已经不可行时直接短路，并按 tier 聚合反馈；没有可见收益的复杂 GPU
快路则从最终版本撤回，避免用代码复杂度换不可重复的小波动。

#### 问题七：小而对称的 trace 无法代表真实业务

固定循环、等大对象和相同频率让 recency 几乎成为最优信号，也无法体现 Agent、RAG 和 delayed return。
我们将其降为 LRU-friendly 护栏，重新构建 8 个业务场景；冷扫描、热点漂移、成本差异和 burst 作为
正交压力注入多个场景。每条长 trace 内逐步增大工作集，一次运行得到完整压力曲线。

#### 问题八：Blackwell 环境与基线实现存在现实故障

RTX 5090D 上系统 CUDA 12.8 无法完成 FlashInfer SM120 JIT，我们显式选择 conda 环境中的 CUDA 13.2
compiler；LMCache 0.4.7 local-disk 在正式压力下出现重复异步写入竞态，则只应用公开、最小、透明的
锁定版本补丁。环境、补丁和完整命令现统一记录在 [`docs/reproduction.md`](docs/reproduction.md)。

#### 问题九：原生请求抢占可能产生较多重算或超额释放

队尾请求不一定是恢复代价最低的请求，释放整个请求也可能远超当前显存缺口。正式 SAVER arm 使用轻量
preemption 单请求选择；进一步实现的 opt-in `preemption_set` 集合规划按 shortfall 寻找 victim 组合，并考虑 CPU-ready 前缀、
重复抢占、已计算 Token 和超额释放。专项实验将总重算量从 7811 降到 6445 Token。

## 11. 应用前景与主要优势

### 11.1 应用前景

- **代码与工具 Agent：** 仓库文件、编译日志、工具输出、失败分支和旧约束反复进入上下文，复用间隔长且
  热点不断变化；这是当前结果中最明显的优势区间，Coding Agent 有效工作集达到 APC 的 5.55 倍。
- **企业知识库与多文档 RAG：** 少量热文档与大量一次性检索结果竞争 GPU，三级存储可降低冷检索污染，
  并为跨请求文档回访提供更长保留时间。
- **长文档分析与多轮助手：** 合同、论文、日志和会话历史超过显存工作集后，可用 CPU/SSD 保存阶段性
  不活跃前缀，在用户延迟返回时恢复。
- **低资源私有化部署：** 单卡工作站、边缘节点和受限云实例无法无限增加显存，SAVER 提供以普通内存和
  本地 SSD 换取有效上下文的工程路径。
- **多租户推理服务：** 不同租户的活跃度、上下文长度和返回间隔变化明显，在线策略比永久固定一种驱逐
  规则更有适应潜力。
- **系统研究与评测平台：** 8+2 workload、原生 runner、物理前缀 reducer 和 raw scorecard 可继续用于
  比较新的驱逐、预取、压缩和异构内存方案。

### 11.2 主要优势

1. **容量、策略与证据形成闭环。** 不只提出一个评分公式，而是完成 GPU/CPU/SSD 的真实存取、在线选择、
   请求抢占和物理指标重算。
2. **KV Cache 语义感知。** 完整 group、连续 prefix、last-copy 和恢复来源直接进入数据层与反馈，不把它
   当作普通文件缓存。
3. **在线而非场景硬编码。** Regret2 不读取业务标签和未来 trace，在不同 tier 根据真实 clean feedback
   调整 LRU/reuse-prefix 份额。
4. **保留成熟系统所有权。** vLLM 继续管理 allocator、ref count 和 slot；SAVER 通过窄接口扩展，降低重写
   调度器和内存管理器的风险。
5. **细粒度与低资源适应。** 正式 Qwen3-4B 使用 16-token 逻辑 block，相比 LMCache 默认 256-token chunk
   更适合本次约 453/528 MB（432/504 MiB）的极低 CPU/SSD 预算。
6. **收益和退化同时公开。** 逐场景报告容量、命中、吞吐、TTFT 和资源，保留 N/A、对称护栏和 no-reuse
   开销，不用跨场景平均掩盖失败。
7. **Agent 场景潜力突出。** Coding Agent、Tool Agent、Multi-doc RAG 和 LongDoc 分别达到 5.55×、
   1.76×、2.40× 和 2.02× 的跨请求等效工作集。
8. **可复现、可追溯。** 环境、依赖、补丁、模型几何、CLI、原始工件与第三方边界均在仓库中明确记录。

这些优势对应赛题关注的 KV Cache 感知、自适应迁移、性能提升、系统开销、创新性和工程质量；同时，
当前支持范围尚未完全覆盖赛题提出的多模型、多框架和多种 CPU/GPU 硬件，这些差距在下一节明确说明。

## 12. 不足之处与可改进点

| 当前不足                                       | 影响                                      | 后续改进方向                                              |
| ------------------------------------------ | --------------------------------------- | --------------------------------------------------- |
| 单模型、单卡 RTX 5090D、固定 tier geometry          | 结论不能直接泛化到其他模型、显卡和容量比例                   | 增加不同 KV head/layer 结构、A/H 系列 GPU、CPU/SSD 配比和多卡实验    |
| 依赖锁定版本 vLLM 补丁                             | 尚未达到“完全无需修改框架”的理想透明集成，也有版本迁移成本          | 推动 hook 上游化，收敛为稳定插件接口并增加版本适配层                       |
| 当前只验证 NVIDIA + Intel CPU 环境                | 尚未覆盖赛题期望的 AMD GPU/CPU、国产硬件或 NVLink/HCCS | 抽象传输后端，适配 ROCm、国产异构运行时和高速互联                         |
| Multi-turn RAG 与 Long Chat 为 0.925×/0.932× | 两类增长会话尚未把额外驻留稳定转化为连续前缀收益                | 改进增长链价值传播、会话恢复调度和热点切换后的衰减速度                         |
| Long Chat 等深层恢复 TTFT 较高                    | CPU/SSD 命中增加了 staging、预留和传输等待           | 做 I/O 与计算 overlap、批量 promotion、异步预取和 C++/CUDA 热路径下沉 |
| 在线路径仍包含 Python 调度与事务记账                     | 高并发下可能成为 scheduler 热路径开销                | 将 resident plan、批量反馈和关键索引下沉到更低开销实现                  |
| SSD 为 run-scoped identity codec            | 不支持跨服务重启复用，也未利用压缩减少容量和带宽                | 增加稳定 namespace/restart 恢复，并从完整块 codec 边界接入可验证压缩     |
| active-KV 只有独立冻结边界                         | 尚未形成与 8+2 同等级的一键容量搜索和多模型矩阵              | 注册单请求容量轴、输出 oracle 与自动边界搜索，独立报告吞吐/延迟代价              |
| CPU-backed 集合抢占只完成专项实验                     | 17.5% 重算收益尚未进入正式 8+2 arm                | 在相同 commit 和 trace 下重跑正式矩阵，测量规划开销与 SSD-ready 成本     |
| workload 主要由生成器构造                          | 业务结构可控，但与真实生产日志仍有分布差距                   | 在合规脱敏前提下加入公开会话、RAG 和 Agent trace 回放                 |
| LMCache 对照使用极低容量                           | 能体现受限资源边界，但不能代表其常规大内存配置                 | 增加常规数 GiB geometry，分别报告低资源与常规部署结果                   |

## 13. 比赛收获

### 13.1 对系统问题的理解

我们从“给 KV Cache 增加一层存储”逐步认识到，真正困难的是所有权、异步生命周期和可复核收益：数据
必须完整发布，最后副本必须受保护，策略计划必须闭合到真实 applied，后台任务必须排空，命中还必须
落实为 GPU load。这个过程加深了我们对 vLLM Scheduler、PagedAttention、APC、CPU offloading 和
异构存储协同的理解。

### 13.2 对算法落地的理解

在线学习理论只有与正确反馈目标结合才能产生系统收益。我们经历了多专家、恢复成本和 reuse-recency
等探索，也经历了“反馈覆盖更完整但端到端指标反而退化”。最终学会先检查动作空间、状态所有权和测量
合同，再调整算法；也认识到简单、可解释、能够获得持续反馈的两专家系统往往优于未经验证的复杂模型。

### 13.3 对性能实验的理解

逻辑回放、目录命中和小规模 micro test 都不能代替原生 GPU 实验。我们学会固定模型、trace、arrival、
geometry 和资源，区分跨请求容量与单请求 active-KV，保留失败与 N/A，并从 raw artifacts 重算指标。
8+2 progressive workload 的重构也让“测试是否真的覆盖目标场景”成为与代码实现同等重要的问题。

### 13.4 对工程协作与开源规范的理解

项目需要多人并行处理策略、数据层、抢占、实验和答辩材料。我们通过明确模块所有权、Git 分阶段提交、
环境复现文档和结果合同减少协作冲突；同时区分 vLLM、LMCache、公开论文带来的启发与本队增量，保留
许可证和补丁，正面回应比赛对独立完成度、创新性和可重现性的要求。

### 13.5 对取舍与诚实表达的理解

比赛不仅是追求一个最好看的数字。我们学会撤回没有稳定收益的复杂候选，公开两个退化场景、LMCache
的 N/A 和当前硬件边界，也不把 active-KV、集合抢占专项或压缩设想混入 Regret2 主收益。对收益、代价、
局限和借鉴边界的准确表达，本身也是系统研究与工程交付的重要组成部分。

### 13.6 AI 辅助下的团队能力提升

AI 帮助我们进行代码检索、局部实现、批量测试、论文筛选、实验监控和制图，但最终的赛题理解、架构
决策、参数冻结、异常采信和提交仍由队员完成。团队由此积累了如何验证 AI 产出、如何用真实证据纠正
错误建议、以及如何在时间受限的系统项目中组织自动化工具的经验。

## 14. 仓库结构

| 路径                                                                               | 内容                                                             |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| [`src/saver/`](src/saver/)                                                       | Regret2、resident index、事务反馈与策略信号                               |
| [`src/integration/vllm/`](src/integration/vllm/)                                 | SAVER offloading spec/connector、SSD tier、promotion 与 active-KV |
| [`src/runtime/`](src/runtime/)                                                   | 正式 runner、物理指标、资源采样与 scorecard                                 |
| [`experiments/workload_generation/`](experiments/workload_generation/)           | 8+2 workload IR、graph、compiler 与物化入口                           |
| [`experiments/run_business_benchmark.py`](experiments/run_business_benchmark.py) | 四系统 progressive matrix driver                                  |
| [`patches/vllm/`](patches/vllm/)                                                 | 锁定 vLLM 0.23.0 的窄 GPU APC/active-KV patch                      |
| [`patches/lmcache/`](patches/lmcache/)                                           | LMCache 0.4.7 local-disk 最小竞态补丁                                |
| [`tests/test_saver/`](tests/test_saver/)                                         | 策略、数据面、runner、workload 与指标测试                                   |
| [`docs/`](docs/)                                                                 | 设计、策略合同、证据语义、复现和动态状态                                           |

## 15. 快速复现

### 15.1 实机演示前端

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

## 16. 测试与证据边界

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

项目只把以下证据称为正命中：完整 payload、真实 CPU/SSD 来源、成功 GPU load completion、连续前缀
计数和代表性输出正确。策略选择、catalog resident、SSD 文件数和普通 API counter 都不能替代物理证据。

正式结果仍受单模型、单卡 5090D、固定 tier geometry 和 800-request trace 限制；N/A 与失败场景不会
被跨场景平均隐藏。最新动态资格与工件位置见 [`docs/current-status.md`](docs/current-status.md)。

## 17. 第三方边界

- vLLM 与 LMCache 均遵循 Apache-2.0；仓库只保存锁定版本的最小补丁，不复制完整上游源码。
- GPU allocator、ref count 与 slot 生命周期由 vLLM 保持所有权。
- 当前在线 SSD codec 为 identity，不宣称压缩收益。
- AI 使用范围与人工复核边界见 [`docs/ai-usage/README.md`](docs/ai-usage/README.md)。
