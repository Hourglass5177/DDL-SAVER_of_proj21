# **D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading & **R**eduction
—— 数据驱动的异构层级化情境自适应KVCache驱逐、加载与压缩策略

本项目面向2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`：面向AI推理负载的异构存储管理系统优化。

**队伍名：** MustSaveDDL，华中科技大学

**成员名单：** 高致远，沈茜琳，李金轩

答辩PPT与视频正在制作中。正式实验矩阵正在测试中。

DDL-SAVER 是一个面向真实 vLLM 服务的 GPU/CPU/SSD 三级 KV Cache 管理原型。它把
KV Cache 的物理所有权留给 vLLM，只在明确的 offloading、SSD backing、promotion 与可选 GPU
APC hook 边界上提供数据面和策略面能力。本文以 2026-08-14 的工作树和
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
| GPU | vLLM GPU APC / block pool | vLLM 拥有 allocator、ref count、free queue、物理 slot 和真实 GPU 生命周期；共同 LRU 使用原生顺序，Regret2 仅在允许的有界 hook 窗口内排序候选。 |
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
- `lru` 向 GPU block pool 传入 `None`；只有 `regret2` 且 `expected_kv_groups == 1`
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

正式业务矩阵只接受代码注册的三个 arm，不能用自由参数拼出同名策略：

- `lru`：共同 last-copy 数据面上的原生 LRU；
- `regret2_two`：LRU 与 reuse-prefix 两专家的原 Regret2 基线；
- `regret2_three`：在同一 Regret2 仲裁中加入 `expected_recovery_cost`，使用
  `physical_hit_cost_v3`、有界 risk budget 与 greedy planner。

Regret2 只在专家都能形成完整、可立即终结且释放单位相同的 group 计划时仲裁。resident index
只记录逻辑内容、完整 group、tier 和价值/LRU 顺序，不拥有物理 slot 或 block ID。策略输入只来自
当前可见事实：不透明 key、完整 group、LRU 顺序、ref/protected 状态、tier residency、已观测的
store/load/recompute 成本和缓存压力；不读取未来访问、phase、tenant 或 allocator resident 全表。

事务反馈在 applied action、clean/abort、chosen/counterfactual/overlap 和实际恢复来源之间建立闭环；
缺失成本、缺失来源和世代失配会被 censor，不会被写成零损失。第三专家估计“未来复用概率 ×
失去后的恢复代价”，只有 source maturity、deep-tier guard、完整 group 与 bounded risk-budget 均通过
时才参与。GPU 路径被限制在 vLLM 给出的 victim window 内，并保留 last-copy 分区配额；它不能
直接接管 allocator。当前 `regret2_three` 同时以 shadow 方式采集 prefix-closure 证据，尚未把
prefix-closure 作为在线动作来源。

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

`experiments/workload_generation/` 生成注册式 business-workload v3：精确的
`requests.jsonl`、`manifest.json` 与全局时间线 `events.jsonl`。目标 tokenizer 在执行前重新生成并
核对 token/block 身份；parent/dependency 只约束真实依赖，不把各窗口重新归零。三个策略 arm
共享同一份 trace、arrival、模型、三级容量和服务参数。

正式跨请求测试冻结为“8+2”，旧机制 trace 只作为压力维度注入业务拓扑：

| 类型 | 注册场景 |
|---|---|
| 8 个业务场景 | `longdoc`、`multi-doc-rag`、`multi-turn-rag`、`long-chat`、`tool-agent`、`coding-repository-agent`、`shared-prefix-fanout`、`mixed-production` |
| 2 个退化护栏 | `guardrail-symmetric`、`guardrail-seeded-no-reuse` |
| 独立 +1 赛道 | 单请求 active-KV 扩展；不进入跨请求 scorecard |

每个场景使用相同的注册实验轴：10 个 working-set 点跨越 GPU、GPU+CPU、三级总容量和 overflow；
trace 长度为 `160/800/1600/2400/3000`，其中 160 仅用于 smoke，至少 800 个请求才可进入正式报告；
另有 context limit 与 pressure intensity 轴。`scan-drift-return`、`reuse-probability-cost` 和
`tenant-burst-delayed-branch` 是可复用的正交压力，不是为了单个指标另造的 headline 场景。

每个场景、每个容量点同时输出五类指标，并分别给出绝对值、相对 LRU、相对二专家；禁止跨场景
求平均来掩盖退化：

1. 跨请求有效上下文边界与扩展倍数；
2. 评分窗口连续物理 prefix 命中率；
3. 全 trace total-token throughput；
4. 评分窗口外部 KV 恢复的平均访问延迟（每个 physical key block）；
5. CPU/RSS/I/O、GPU 显存和 SSD allocated footprint。

正式结果只接受 [business matrix](src/runtime/business_matrix.py) 编排的 native run，并由
[scenario scorecard](src/runtime/scenario_scorecard.py) 从原始 request、event 与资源采样重新计算。
物理 prefix 只合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，在第一个缺口停止；没有完成事件
时绝不从目录、策略选择或 API counter 推断命中。完整定义见
[业务 workload v3](docs/business-workloads.md)与[证据合同](docs/benchmark-evidence.md)。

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

上述冻结结果所在的历史 Release 曾记录 `446 passed`。当前 business-workload v3、三 arm 注册、
事件屏障和 raw scorecard 使用新的测试基线，实时通过数以[当前状态](docs/current-status.md)和本次
提交 CI 为准；单元测试通过仍不等于真实服务性能收益。

### 5.3 不能从当前结果推出的结论

当前没有证据支持以下表述：

- ERC online 已产生显著命中提升，或已经成为默认策略；
- active-KV、FP8、last-copy 与 Regret2 可以合并成一个倍率；
- 多模型、多 GPU/TP/PP、多 KV group、统一官方 benchmark 或任意最大上下文已经验证；
- 初赛版本的 Ghost+FTRL、旧八维评分、旧压缩预设或 packed/LMCache-derived MLT 仍是当前默认路径；
- 新 8+2 矩阵代码已经实现，就能推断其云端 native 五指标已经完成或第三专家已经显著胜出。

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
probe 时的 `output-probe.json`。当前 runner 还会持久化执行前读入的三份输入 bytes、正式事件切片、
事件完成屏障、git/argv/环境记录和资源采样。`runtime-events/` 中的后续
probe 事件不会进入正式五指标。

### 6.2 生成注册 workload

以下命令生成一个 160-request 的 LongDoc smoke 点；正式报告把 `--trace-request-count` 提高到至少
800，并使用矩阵固定的全部 10 个 working-set 点：

```bash
python -m experiments.workload_generation \
  --catalog longdoc \
  --tier-profile tier-b16-g160-c192-s224 \
  --working-set-blocks 576 \
  --context-limit 8192 \
  --trace-request-count 160 \
  --pressure-intensity 1.0 \
  --model-path /path/to/model \
  --output-dir /path/outside/repo/bundles
```

### 6.3 执行可续跑矩阵

先生成并核对不可变计划，不启动 vLLM：

```bash
export SAVER_LOGICAL_BLOCK_BYTES=...  # 完整 logical KV block 的实测字节数
python -m experiments.run_business_benchmark \
  --model-path /path/to/model \
  --output-root /path/outside/repo/business-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1.0 \
  --logical-block-bytes "${SAVER_LOGICAL_BLOCK_BYTES}" \
  --plan-only
```

移除 `--plan-only` 后按 `LRU -> regret2_two -> regret2_three` 执行。运行要求源码工作树干净、结果根
位于仓库之外并保留至少 8 GiB 安全余量。中断后重复同一命令会根据明确的场景、容量点、arm 与
结果状态续跑；缺失工件、失败结果或直接字段不一致会立即失败，
不会被当成“尚未完成”。调试时可加 `--catalog longdoc --arm lru --max-runs 1`，但子集和 160-request
结果不能进入完整 scorecard。

单独调试 native runner 时也只能选择注册 arm，例如：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/model \
  --trace /path/to/bundle/requests.jsonl \
  --manifest /path/to/bundle/manifest.json \
  --events /path/to/bundle/events.jsonl \
  --output-dir /path/outside/repo/native-lru \
  --arm lru \
  --logical-block-bytes "${SAVER_LOGICAL_BLOCK_BYTES}"
```

候选 arm 另加指向同一点 LRU `result.json` 的 `--reference-result`。旧 `--policy`、容量、request-rate
和任意 `--server-arg` 已从正式入口移除，避免同名 arm 实际使用不同合同。

### 6.4 测试

不启动真实 vLLM 时，可检查 workload、证据合同和策略状态机：

```bash
python -m experiments.workload_generation --list
python -m src.runtime.native_runner --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
```

active-KV 仍是独立的单请求 +1 赛道，不由上述跨请求矩阵编排；其 oracle、资源分母和倍率必须单列。

## 7. 仓库入口

| 路径 | 用途 |
|---|---|
| [`src/integration/vllm/offloading/`](src/integration/vllm/offloading/) | `OffloadingSpec`、CPU/SSD manager、策略 adapter、I/O、identity codec 与物理事件 |
| [`src/integration/vllm/offloading/connector.py`](src/integration/vllm/offloading/connector.py) | 将 SAVER manager 绑定到 vLLM block pool 和 active-KV 生命周期 |
| [`src/integration/vllm/offloading/ssd_tier.py`](src/integration/vllm/offloading/ssd_tier.py) | SSD 固定槽、完整 group 发布、promotion、last-copy/source-slot 事务 |
| [`src/saver/engine/`](src/saver/engine/) | chain survival、Regret2 在线专家、逻辑 resident index 与 tier exchange |
| [`src/runtime/native_runner.py`](src/runtime/native_runner.py) | 注册式原生服务 runner、全局 arrival replay、事件屏障与资格输出 |
| [`src/runtime/prefix_reuse_metrics.py`](src/runtime/prefix_reuse_metrics.py) | GPU/CPU/SSD 物理来源合并与 continuous prefix reducer |
| [`src/runtime/business_matrix.py`](src/runtime/business_matrix.py) | 8+2 × 10 容量点 × 3 arm 的注册计划与直接字段 resume |
| [`src/runtime/scenario_scorecard.py`](src/runtime/scenario_scorecard.py) | 从 raw artifacts 重算分场景五指标和连续容量边界 |
| [`experiments/run_business_benchmark.py`](experiments/run_business_benchmark.py) | 正式矩阵的磁盘预检、顺序执行、清理、续跑与最终汇总 |
| [`experiments/workload_generation/`](experiments/workload_generation/) | business-workload v3 IR、8+2 拓扑、压力注入、全局时间线与 tokenizer 物化 |
| [`patches/vllm/`](patches/vllm/) | 锁定 vLLM 版本的最窄 GPU APC/active-KV patch 边界 |
| [`tests/test_saver/`](tests/test_saver/) | 当前状态机、策略、物理指标和 workload 的聚焦测试 |
| [`docs/contest/`](docs/contest/) | 比赛题目、评分标准和提交要求资料 |

## 8. 文档与边界说明

- [设计](docs/design.md)：所有权、三级数据路径、策略和 GPU hook 合同；
- [策略合同](docs/policy-contract.md)：正式 arm、可见输入、完整 group 动作与事务反馈；
- [复现说明](docs/reproduction.md)：锁定 patch、固定 trace、run contract 和 Release 检查；
- [当前状态](docs/current-status.md)：冻结证据、当前未晋级项和可运行范围；
- [实验指南](experiments/EXPERIMENT_GUIDE.md)：workload 覆盖、A/B 参数和指标判读；
- [AI 使用披露](docs/ai-usage/README.md)与[参考资料](docs/references/README.md)：工具辅助和第三方资料边界。

项目不在活跃工作树中保存模型、临时日志、可再生实验结果或旧方案的第二套 runner；历史方案和
失败候选由 Git 历史保留。任何面向比赛评审的性能数字都应同时给出固定环境、同边界 workload、
物理来源和限制，不能把单元测试通过写成端到端性能收益。
