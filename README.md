# **D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading & **R**eduction
—— 数据驱动的异构层级化情境自适应KVCache驱逐、加载与压缩策略

本项目面向2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`：面向AI推理负载的异构存储管理系统优化。

**队伍名：** MustSaveDDL，华中科技大学

**成员名单：** 高致远，沈茜琳，李金轩

答辩PPT与视频正在制作中。正式实验矩阵正在测试中。

DDL-SAVER 是一个面向真实 vLLM 服务的 GPU/CPU/SSD 三级 KV Cache 管理原型。它把
KV Cache 的物理所有权留给 vLLM，只在明确的 offloading、SSD backing、promotion 与可选 GPU
APC hook 边界上提供数据面和策略面能力。本文以 2026-08-12 的工作树和
[当前状态](docs/current-status.md)为准；初赛 README 中的旧 connector、Ghost+FTRL、八维评分、
压缩矩阵和 packed MLT 叙事不代表当前主线。

## 1. 项目定位

长上下文、多轮对话、Agent 分支和 RAG 请求会持续扩大 KV Cache 工作集。当 GPU APC 无法保留完整
前缀时，系统需要在不破坏 vLLM 分配器不变量的前提下，把可恢复的 KV group 放到 CPU 或 SSD，
并在再次访问时完成真实的 GPU load。对本项目而言，“命中”不是目录里有一条记录，也不是策略
事件或 API counter 增加，而是 payload 完整、层级来源明确、GPU load 实际完成并通过结果资格检查。

当前主线的核心问题可以概括为：

- 如何在 GPU、CPU、SSD 三级之间保持可恢复的完整 KV group，并限制异步读写的生命周期；
- 如何把 last-copy 这类有确定答案的放置事务与在线学习动作分开，避免学习器破坏数据安全；
- 如何只使用当前可见事实，让 Regret2 在每个 tier 中比较可执行的 LRU 与 reuse-prefix 计划；
- 如何用 canonical workload 和物理连续 prefix 指标，把策略收益、数据面收益和 active-KV 收益分别归因。

## 2. 当前系统总览

正式运行链只有一条：

```text
canonical workload
        |
        v
native_runner -> vLLM 0.23.0 + 锁定的窄 GPU APC patch
                         |
                         v
                  SAVEROffloadingConnector
                         |
              +----------+----------+
              |                     |
       vLLM GPU APC             CPU primary
       (vLLM owned)        SharedOffloadRegion
              |                     |
              |             complete KV group backing
              |                     v
              +------------> run-scoped SSD slab
                                IdentityCodec(identity-v1)
```

三层的责任边界如下：

| 层级 | 当前实现 | 责任边界 |
|---|---|---|
| GPU | vLLM GPU APC / block pool | vLLM 拥有 allocator、ref count、free queue、物理 slot 和真实 GPU 生命周期；`lru` 与 `chain` 使用原生 GPU LRU，`regret2` 仅在允许的 hook 窗口内排序候选。 |
| CPU | vLLM `SharedOffloadRegion` | 作为 CPU primary 保存完整 offloaded block；SAVER 通过 `SAVEROffloadingSpec`、manager 和 policy adapter 参与 replacement、lookup 与 promotion。 |
| SSD | `SAVERSSDSecondaryTier` 的 run-scoped 固定槽 slab | 只发布完整逻辑 block/group；读入 job staging 后完成 key、group、长度和完整性校验，再一次提交 CPU，之后由 vLLM 完成 GPU load。 |

因此当前的外部恢复链是 `SSD -> CPU primary -> vLLM GPU load`，不是 direct SSD-to-GPU。CPU-ready
数据也必须经过 vLLM 的正常 GPU load 生命周期。正在读取或写入的槽、完整 group、pending job 和
backpressure 都由数据面状态机管理；SAVER 不另造一套 GPU allocator 或 ref-count 账本。

### 2.1 vLLM hook 的边界

仓库通过 [锁定的 vLLM APC patch](patches/vllm/v0.23.0-gpu-apc-hook.patch) 增加可选的窄接口，
不把整份 vLLM 源码复制进项目。hook 只接收当前请求可见的、不透明的 vLLM key、有限候选窗口和
容量需求，可返回 admission mask 或 victim 窗口位置；vLLM 随后回报实际 admitted/bypassed keys
与实际 applied victims。

- 未注册 hook、一次申请超过窗口边界、候选不足以完整释放容量时，保持 vLLM 原生行为。
- `lru` 和 `chain` 向 GPU block pool 传入 `None`；只有 `regret2` 且 `expected_kv_groups == 1`
  时注册有界 admission/victim hook。
- hybrid 或多 KV-group 模型保持 vLLM 原生 GPU 路径；策略不能直接修改 ref count、物理 slot
  或 allocator 状态。
- active-KV 使用同一个锁定 patch 中的独立 scheduler/worker 扩展，但它不是 Regret2 的 victim
  策略，也不应把 active-KV 的收益归到在线学习。

### 2.2 数据面读写

CPU replacement 时，SAVER 先按完整逻辑 group 规划可执行动作，再调用 vLLM 的 CPU offloading
生命周期。SSD backing 只接受完整 group，按固定槽发布；promotion 时先预留完整 prefix，SSD
读取必须全部通过校验，最后一个 consumer 离开后才释放未完成 flight。GPU load 完成后记录一次
request-level 物理事件，供 [物理 prefix reducer](src/runtime/prefix_reuse_metrics.py) 使用。

## 3. 当前实现的关键机制

### 3.1 last-copy：确定性放置基础

`--ssd-last-copy-admission` 开启当前冻结结果所用的确定性基础规则。它先处理“某个 tier 上是否
还存在唯一可恢复副本”这一有确定答案的问题：

1. SSD replacement 规划时优先保留下层唯一副本，避免为填充新槽而同时丢失恢复来源；
2. promotion 需要换出 source slot 时，先完成显式的 source-slot 事务，再让 vLLM 继续 promotion；
3. 只有不属于确定性 last-copy/source-slot 处理的、完整且可立即终结的 group，才进入 Regret2
   的候选动作空间。

last-copy、source-slot 和 Regret2 必须在 A/B 两侧保持一致；否则确定性放置差异会被错误归因给
在线策略。Regret2 的普通 eviction 本身不创建 GPU→CPU 副本，不能把它描述成隐式 demotion。

### 3.2 Regret2：每层在线残差学习

公开策略模式为 `lru`、`chain` 和 `regret2`：

- `lru` 是同一数据面的公平基线；
- `chain` 是冻结的历史学习对照，不是当前新的性能候选；
- `regret2` 在 GPU、CPU、SSD 三个 tier 分别让两个专家竞争：原生 LRU 专家与 reuse-prefix
  专家。

Regret2 只在两个专家都能形成完整、可立即终结且释放单位相同的 group 计划时仲裁。它维护的
resident index 只记录逻辑内容、完整 group、tier 和价值/LRU 顺序，不拥有物理 slot 或 block ID。
策略输入只来自当前可见事实：不透明 key、完整 group、LRU 顺序、ref/protected 状态、tier
residency、已观测的 store/load 成本和缓存压力；不读取未来访问、phase、tenant 或 allocator
resident 全表。

当前代码的 `feedback-v2` 是事务性在线反馈实现：exact applied 后登记 provisional action；action
request 和 feedback request 分别在 clean 时提交、abort 时丢弃或 rearm；chosen、counterfactual
和 overlap 依据可观测的恢复来源计入反馈，缺失成本、缺失来源和逻辑重计算世代失配会被 censor，
不会被写成零损失。`expected_recovery_cost` 第三专家已提供 `shadow/plan_only/online/direct` 显式模式：
shadow 保留完整事务用于可信评估；online 只在 source maturity 与 deep-tier guard 通过后参与 GPU
候选选择，并使用已有 physical reuse/seen/age 降低热路径成本。online 默认关闭，当前不作为正式默认策略。

普通 CPU promotion 会先从全局 resident index 选择完整、即时合法且 backing-safe 的组；找不到时才进入
source-slot exchange。实验性 destructive promotion 默认关闭，即使显式启用也只能删除 cold one-shot
完整组，不能由请求大小阈值或在线专家分歧直接授权。

### 3.3 Identity codec 与 MLT 边界

当前 SSD codec 位于 [`codec.py`](src/integration/vllm/offloading/codec.py)，实现为
`IdentityCodec(name="identity-v1")`：encode 不改变完整 KV block 的字节，decode 只接受与逻辑
block size 一致的 payload。它是固定大小、字节保持的完整性边界，不是压缩算法；因此当前主线
不宣称 SSD 压缩收益。

初赛版本曾包含 packed payload 和 LMCache-derived MLT 快路径。当前收敛后的工作树已将这条旧
MLT 数据面移出活跃路径，不能把它写成当前默认实现或性能来源。当前 active-KV 的 layer-chunk
H2D 传输是锁定 vLLM patch 中的独立路径，不能与历史 MLT 结果混写。

### 3.4 active-KV：独立的数据面能力

`--active-kv-streaming` 用于把长 parent-chain 的一部分 KV 保留在 CPU primary，并按 layer chunk
流式搬运到 GPU。它使用 allocator-owned scratch pages，当前合同固定为 64 个 scratch blocks；
请求在 active 状态下跳过普通 prefix-cache 读路径，调度器使用外部已计算 token 和 null block 语义，
每个 layer 的传输完成后才释放相应工作区。

active-KV 默认关闭，必须通过显式 workload 和同边界 GPU oracle 验证。它的单请求最高有效上下文 lower bound
是数据面结果，不是在线策略收益；active source、额外 oracle GPU 页、FP8 表示和 Regret2 的提升
不能相乘。

## 4. Workload 与评价方法

本文默认所称的**有效上下文扩展倍数**，是容量合同下可跨请求保留并再次物理复用的最大工作集边界，
即候选策略最高通过 blocks 除以同资源 LRU 最高通过 blocks。active-KV 所测的单个在途请求可承载的
最长 active KV 边界，统一称为**单请求最高有效上下文扩展倍数**。两者分母、生命周期和数据路径不同，
必须分别报告，不能相乘。

`experiments/workload_generation/` 生成 canonical v2 `requests.jsonl` 和 `manifest.json`。物化时
使用目标 tokenizer 检查增长 edge 的完整块 LCP，独立 root 的首个完整块隔离；parent/dependency
请求等待父请求终态，phase 之间有完成 barrier，同 phase 的独立 session 保持并发。这样策略 A/B
可以共享同一 trace、arrival 和服务参数。

`python -m experiments.workload_generation --list` 当前列出 22 个点：默认 `--point all` 物化 10
个 native 场景，5 个 active-KV 点和 7 个 Regret2 点必须显式选择。

默认 native suite：

| workload | 设计语义 |
|---|---|
| `tier-growing-recall` | 增长链依次跨越 GPU、CPU、SSD 压力并回访 |
| `conversation-growing-recall` | 两个会话交错增长，暂停后从 parent 继续 |
| `agent-branching-recall` | 共享计划分支、失败与工具噪声后的 retry |
| `low-stable-long-prefix` | 低压固定长 prefix 的回退 guardrail |
| `hot-cold-scan` | 增长热点与一次性冷扫描交错 |
| `gradual-drift` | 多会话热点比例渐进迁移并回访 |
| `high-stable-hot-cold` | 高压冷流量中保持固定长热点 |
| `rag-long-doc` | 长文档扫描后再次复用 |
| `multi-tenant-abrupt-recall` | A/B、C/D、A/B 的突发切换 |
| `agent-model-switch` | 基础模型与真实兼容 LoRA 的路由切换 |

显式 active-KV 点为 `active-kv-long`、`active-kv-boundary`、`active-kv-capacity`、
`active-kv-shared-branch`、`active-kv-tier-growing`；显式 Regret2 点为
`regret2-mechanism-16`、`regret2-smoke-64`、`regret2-long-480`、`regret2-scan-drift-480`、
`regret2-branch-tier-480`、`regret2-stable-rag-480`、`regret2-extension-800`。

正式指标由 [native runner](src/runtime/native_runner.py) 和
[competition metrics](src/runtime/competition_metrics.py) 生成：

- 记录 request/output/total-token throughput、goodput、TTFT/E2E、资源采样和 raw tier events；
- 物理连续 prefix 只合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，在第一个缺口停止；
  scatter hit 单独报告；
- 没有物理完成事件时，不从 catalog、策略事件、文件数量或 API counter 推断命中；
- A/B 必须共用模型、trace、arrival、GPU blocks、CPU/SSD 容量、block size、输出长度和服务参数，
  `--ssd-last-copy-admission` 也必须两侧一致；
- active-KV、last-copy、FP8 和在线学习分别归因，不相乘、不混写。

## 5. 已验证结果与结果边界

以下数字来自 [当前状态](docs/current-status.md) 记录的固定点证据，更新时间为 2026-08-13。它们
不是 heldout、多模型、多硬件或任意最大上下文的结论；原始 run 工件未镜像到当前 checkout，
复现所需的 workload、命令和资格定义保留在 [复现说明](docs/reproduction.md) 与
[实验指南](experiments/EXPERIMENT_GUIDE.md)。

### 5.1 Regret2 冻结固定点

固定条件：Qwen3-4B、FP8/Triton、3 RPS、32 output tokens、16-token block、GPU/CPU/SSD =
`160/192/224` blocks；`regret2-long-480` 含 64 个 session、10 个连续 48-request window，
前 2 个 warmup、后 8 个评分。

| run | 评分窗口 continuous physical | 全 trace continuous physical | request throughput | mean/P95 TTFT |
|---|---:|---:|---:|---:|
| LRU | `40,960/89,088` | `44,032/95,232` | `2.997461 req/s` | `53.010/102.615 ms` |
| frozen chain | `36,864/89,088` | `39,936/95,232` | `3.000501 req/s` | `40.295/55.346 ms` |
| Regret2 v1 | `48,896/89,088` | `52,064/95,232` | `2.998284 req/s` | `58.564/101.962 ms` |
| Regret2 v1 repeat | `48,864/89,088` | `52,032/95,232` | `2.998776 req/s` | `56.826/97.263 ms` |

相对同 trace LRU，Regret2 v1 repeat 的评分窗口连续物理 prefix 增加 `7,904 tokens`，即
`+19.296%`；request throughput 为 LRU 的 `100.044%`，mean/P95 TTFT 为 LRU 的
`107.198%/94.784%`。四个 run 均为 `480/480` 成功并通过 physical/tier 资格；chain 与两次
Regret2 的 `any_external` probe 证明真实 CPU/SSD 完整 load 的 192-token 边界与同服务 GPU
reference 输出一致。

这组结果证明的是“在一个固定长 trace 上，last-copy 基础加 Regret2 v1 的历史冻结组合通过了
该固定点的正确性、吞吐和延迟护栏”。它不是 v2 的性能结果，也不是 heldout 或容量扩展结论。

### 5.2 独立数据面与反馈证据

| 能力 | 已记录结果 | 正确归因 |
|---|---|---|
| last-copy pairwise | 192 点全 trace continuous physical 从 `16,896` 提高到 `24,576`，`+45.45%` | 确定性放置收益，不是 Regret2 增量 |
| service-qualified working set | lower bound `>=378/132 = 2.863636x` | 已通过服务 goodput 的下界；更大的 C576 `>=4.363636x` 未通过绝对 goodput，不能写成服务能力 |
| active-KV | 固定 footprint 下完整 parent-chain 从 159 页扩到 287 页，lower bound `>=1.805031x` | active-KV 数据面下界；GPU oracle 的额外资源不计入候选，也不与策略收益相乘 |
| feedback-v2 离线语义 | 两个开发 trace 的 attribution coverage 为 `99.774%/100%`，censor 为 `0.226%/0%`；v2/v1 physical 主指标均持平 | 反馈闭环质量证据，不是在线性能提升 |
| 全局安全 promotion | long 两专家 physical 从 `48,672` 提高到 `51,760`，`+6.34%` | backing-safe 全局候选收益，不是第三专家增量 |
| ERC scan-drift shadow | paired loss `0.08413`，比最佳现有专家 `0.10583` 低 `20.50%`；287 个 strict-new action | 第三专家反馈优势；coverage/censor 尚为 `92.06%/7.94%` |
| 轻量 ERC online | long `+16 tokens`，scan-drift `+0 tokens`；两者吞吐/TTFT 护栏通过 | 已基本非退化但无显著 physical 晋级，保持显式实验模式 |

当前状态页记录的最近 Release 复核为 `446 passed`，并通过 `git diff --check`。
这条记录来自绑定环境的 Release，不代表缺少 vLLM/CUDA 依赖的轻量开发环境可以直接运行真实服务。

### 5.3 不能从当前结果推出的结论

当前没有证据支持以下表述：

- ERC online 已产生显著命中提升，或已经成为默认策略；
- active-KV、FP8、last-copy 与 Regret2 可以合并成一个倍率；
- 多模型、多 GPU/TP/PP、多 KV group、统一官方 benchmark 或任意最大上下文已经验证；
- 初赛版本的 Ghost+FTRL、旧八维评分、旧压缩预设或 packed/LMCache-derived MLT 仍是当前默认路径；
- heldout、容量搜索、四场景在线矩阵、800 请求扩展、额外 rate/seed 已经构成正式性能结论。

## 6. 复现入口

### 6.1 环境与 patch

轻量 workload、replay 和单元测试使用仓库公共依赖；真实推理只在 Linux/CUDA 环境验证，需要
vLLM 0.23.0、本地 Qwen3-4B snapshot，以及对 vLLM 0.23.0 源码应用仓库内的窄 patch：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-inference.txt

# 在 vLLM 0.23.0 源码根目录执行
git apply /path/to/proj21/patches/vllm/v0.23.0-gpu-apc-hook.patch
python -m pip install -e .
```

每个真实 run 都应保留 `result.json`、`requests.jsonl`、`events/`、`server.log`，以及使用 output
probe 时的 `output-probe.json`。runner 会把完整 argv、run contract、环境摘要和物理连续 prefix
写入结果。

### 6.2 复现 Regret2 固定点

先物化同一份长 trace：

```bash
python -m experiments.workload_generation \
  --point regret2-long-480 \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir tmp/regret2-bundle
```

固定证据使用同一 trace、`160/192/224` geometry、`max-model-len=2048`、FP8/Triton 和
`--ssd-last-copy-admission`。LRU 先运行：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/regret2-bundle/regret2-long-480/requests.jsonl \
  --manifest tmp/regret2-bundle/regret2-long-480/manifest.json \
  --output-dir tmp/regret2-runs/lru \
  --policy lru \
  --gpu-blocks 160 \
  --cpu-gb 0.2109375 \
  --ssd-gb 0.24610626697540283 \
  --request-rate 3 \
  --max-model-len 2048 \
  --ssd-last-copy-admission \
  --server-arg=--kv-cache-dtype=fp8 \
  --server-arg=--attention-backend=TRITON_ATTN
```

历史冻结 v1 的候选只改变 policy、selection semantics、输出目录和 reference：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/regret2-bundle/regret2-long-480/requests.jsonl \
  --manifest tmp/regret2-bundle/regret2-long-480/manifest.json \
  --output-dir tmp/regret2-runs/regret2-v1 \
  --policy regret2 \
  --regret2-selection-semantics legacy_v1 \
  --reference-result tmp/regret2-runs/lru \
  --output-probe-source any_external \
  --gpu-blocks 160 \
  --cpu-gb 0.2109375 \
  --ssd-gb 0.24610626697540283 \
  --request-rate 3 \
  --max-model-len 2048 \
  --ssd-last-copy-admission \
  --server-arg=--kv-cache-dtype=fp8 \
  --server-arg=--attention-backend=TRITON_ATTN
```

在锁定的 vLLM 0.23.0 + Triton + CPU/SSD KV transfer 组合下，`fp8_per_token_head` 已由原生运行证实会静默破坏外部恢复输出；标准 `fp8` 已通过 544-request output qualification。该结论不外推到其他 vLLM 版本。

当前默认的 `regret2` semantics 是 `v2`；第三专家仍需显式 `--expected-recovery-mode online` 才会
接管，默认 `off`。它不能与上表历史 v1 数字直接混比。`chain` 可用同样的资源合同运行，但仅作为冻结历史对照。promotion 的真实命中必须由
完整 payload 和物理 GPU load 证明，策略事件、目录和文件数量不足以通过资格。

### 6.3 active-KV 固定点

先物化 `active-kv-capacity`，在同一模型、trace、CPU/SSD 和采样条件下用 GPU 288 blocks 生成
output oracle，再用 GPU 160 blocks 运行候选：

```bash
python -m experiments.workload_generation \
  --point active-kv-capacity \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir tmp/active-kv-bundle

# 候选增加以下参数；其余 run contract 与 oracle 保持一致
--active-kv-streaming --active-kv-scratch-blocks 64
```

active-KV 的 GPU oracle 只负责同边界输出正确性，额外 GPU 页不计入候选资源；单请求最高有效上下文倍率
也不能与 Regret2 或 last-copy 的结果相乘。完整场景和模型切换命令见
[实验指南](experiments/EXPERIMENT_GUIDE.md)。

### 6.4 测试与 replay

不启动真实 vLLM 时，可先检查 workload 和策略指标：

```bash
python -m experiments.workload_generation --list
python -m src.runtime.native_runner --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
```

`experiments.run_competition_metrics` 的 `ab`、`throughput` 和 `capacity` 当前只编排 LRU/chain；
原生 Regret2 必须直接使用 `native_runner --policy regret2`。容量、持续 RPS、heldout 和扩展场景
应以 [当前状态](docs/current-status.md) 的书面结论为准。

## 7. 仓库入口

| 路径 | 用途 |
|---|---|
| [`src/integration/vllm/offloading/`](src/integration/vllm/offloading/) | `OffloadingSpec`、CPU/SSD manager、策略 adapter、I/O、identity codec 与物理事件 |
| [`src/integration/vllm/offloading/connector.py`](src/integration/vllm/offloading/connector.py) | 将 SAVER manager 绑定到 vLLM block pool 和 active-KV 生命周期 |
| [`src/integration/vllm/offloading/ssd_tier.py`](src/integration/vllm/offloading/ssd_tier.py) | SSD 固定槽、完整 group 发布、promotion、last-copy/source-slot 事务 |
| [`src/saver/engine/`](src/saver/engine/) | chain survival、Regret2 在线专家、逻辑 resident index 与 tier exchange |
| [`src/runtime/native_runner.py`](src/runtime/native_runner.py) | 唯一原生服务 runner、arrival replay、结果和资格输出 |
| [`src/runtime/prefix_reuse_metrics.py`](src/runtime/prefix_reuse_metrics.py) | GPU/CPU/SSD 物理来源合并与 continuous prefix reducer |
| [`src/runtime/competition_metrics.py`](src/runtime/competition_metrics.py) | goodput、容量/RPS 边界和比赛 scorecard |
| [`experiments/workload_generation/`](experiments/workload_generation/) | canonical parent-chain IR、tokenizer 物化与 22 个 workload 点 |
| [`patches/vllm/`](patches/vllm/) | 锁定 vLLM 版本的最窄 GPU APC/active-KV patch 边界 |
| [`tests/test_saver/`](tests/test_saver/) | 当前状态机、策略、物理指标和 workload 的聚焦测试 |
| [`docs/contest/`](docs/contest/) | 比赛题目、评分标准和提交要求资料 |

## 8. 文档与边界说明

- [设计](docs/design.md)：所有权、三级数据路径、策略和 GPU hook 合同；
- [策略合同](docs/policy-contract.md)：公开模式、可见输入、完整 group 动作与事务反馈；
- [复现说明](docs/reproduction.md)：锁定 patch、固定 trace、run contract 和 Release 检查；
- [当前状态](docs/current-status.md)：冻结证据、当前未晋级项和可运行范围；
- [实验指南](experiments/EXPERIMENT_GUIDE.md)：workload 覆盖、A/B 参数和指标判读；
- [AI 使用披露](docs/ai-usage/README.md)与[参考资料](docs/references/README.md)：工具辅助和第三方资料边界。

项目不在活跃工作树中保存模型、临时日志、可再生实验结果或旧方案的第二套 runner；历史方案和
失败候选由 Git 历史保留。任何面向比赛评审的性能数字都应同时给出固定环境、同边界 workload、
物理来源和限制，不能把单元测试通过写成端到端性能收益。
