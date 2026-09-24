# DDL-SAVER：数据驱动的多层级自适应大模型上下文扩展与缓存优化系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile
**E**viction and **R**eloading
—— 数据驱动的异构层级化情境自适应KVCache驱逐与加载策略

有限显存下，缓存应该保留哪些上下文？文档回访、检索、多轮会话和 Agent 分支的复用形态不同，热点还会随时间变化。
DDL-SAVER 在 GPU、CPU、SSD 三级存储上，用 **Regret2 在线学习**在 LRU 与 reuse-prefix 两种淘汰计划之间调整选择份额，让实际访问反馈决定后续选择。

项目面向2026年全国大学生计算机系统能力大赛 OS 功能挑战赛道 `proj21`。
队伍 **MustSaveDDL**，华中科技大学；成员：高致远、沈茜琳、李金轩。

## 当前结果

固定 Qwen3-4B、单卡 RTX 5090D、GPU/CPU/SSD=`160/192/224` blocks、800-request渐进压力trace下，
SAVER的跨请求有效上下文在8个业务场景中的6个高于GPU-only vLLM APC。优势最明显的是：

- **Coding Agent：5.553×**，仓库前缀回访、日志污染和分支返回。
- **Multi-doc RAG：2.398×**，热文档与冷检索竞争。
- **LongDoc：2.024×**，长文档反复问答与版本回访。
- **Tool Agent：1.761×**，工具等待、失败重试和回滚。

这些是**完整 SAVER 系统的测量结果**。现有四系统矩阵没有隔离 Regret2 相对同数据面 LRU 的独立贡献，不能把全部倍率归因于在线学习。
Multi-turn RAG和Long Chat容量略降；Long Chat与Shared Prefix还存在明显的延迟、吞吐代价，见下表。

![跨请求有效上下文](figures/final-matrix/effective-context-factor.png)

## 算法特色：用连续前缀反馈选择淘汰计划

vLLM复用的是从起点连续命中的前缀。淘汰一个前驱块可能使后续仍驻留的块暂时无法利用，因此仅统计剩余块数不足以衡量一次淘汰的影响。

SAVER的两个专家使用同一tier、相同释放量的完整合法计划：

- **LRU**：按当前可逐出顺序释放空间。
- **reuse-prefix**：使用已观察到的复用次数、请求次数、前缀位置和最近访问排序，优先淘汰低复用价值块；价值相同时优先更深的位置。

GPU、CPU、SSD各自维护Regret2状态。实际应用淘汰后，后续正常完成的请求提供反馈：
连续前缀在何处被截断，以及内容从CPU、SSD还是重算恢复。前缀优势与较小权重的恢复成本优势通过指数衰减更新，
再由确定性平滑加权轮转决定专家选择。策略不读取未来请求、业务标签或文本语义。

这一机制提供了随在线证据调整选择的能力；它是否改善具体场景，仍以端到端测量判断。
正式版本只有两个专家，不含历史Ghost/chain策略、第三专家或离线训练。

## 能力基础：三级存储与真实恢复

CPU和SSD使超过GPU容量的上下文仍有机会在后续请求中复用。当前SAVER使用自研connector、CPU primary、
SSD fixed-slot和promotion；LMCache是独立实验对照，当前SAVER运行路径不依赖LMCache包。

```text
请求 → vLLM调度与GPU APC
            ↕ GPU/CPU传输
         CPU primary
            ↕ backing / promotion
         SSD fixed-slot

每层需要释放空间 → 合法计划 → Regret2选择 → 真实应用 → 在线反馈
```

vLLM拥有GPU/CPU allocator、引用计数和物理槽。SAVER提供逻辑决策并管理SSD和promotion。
SSD恢复经staging进入CPU，再由vLLM加载到GPU。完整块校验、last-copy放置和source-slot交换支撑这条迁移链；
它们属于数据面实现机制。在线codec为identity，不宣称压缩收益。

实现细节与所有权见[设计](docs/design.md)。

## 怎样测量

正式场景为LongDoc、Multi-doc RAG、Multi-turn RAG、Long Chat、Tool Agent、Coding Agent、Shared Prefix、Mixed Production，
另加symmetric和seeded-no-reuse两个护栏。workload是确定性的业务访问拓扑合成，使用模型tokenizer物化前缀、增长链、分支、复用间隔与压力。
它不等于生产语料随机采样，也不模拟由在线生成结果驱动的真实Agent。

每个场景、每个系统运行一条800请求trace：170条warmup、560条score、70条cooldown。
四系统使用相同输入、arrival、模型和资源配置：

| 系统 | 执行路径 |
|---|---|
| SAVER | GPU APC + 自研CPU/SSD + Regret2 |
| LMCache | GPU APC + LMCache 0.4.7 CPU/local-disk LRU |
| vLLM APC | GPU-only，开启APC；跨请求倍率分母 |
| native | GPU-only，显式关闭APC |

跨请求倍率为每个系统 `max窗口(可复用WSS × 连续物理前缀复用率)` 相对同场景APC的比值。
吞吐和TTFT单独报告，不作为主倍率门槛。要求80%命中、85%吞吐和150% TTFT的服务合格容量是另一指标。
物理命中必须有完整payload及真实GPU load，不能用目录、策略事件或文件数代替。

场景与指标定义见[业务负载](docs/business-workloads.md)。

## 正式矩阵摘要

正式环境：vLLM 0.23.0、PyTorch 2.11.0+cu130、CUDA compiler 13.2、BF16 KV、16-token block，
每个逻辑块2,359,296 bytes；CPU/SSD预算为432/504MiB，服务最大并发32。
完整逐系统结果保存在[汇总JSON](experiments/final-matrix-summary.json)。下表每对数值按SAVER / vLLM APC排列：

| 场景 | SAVER跨请求倍率 | 连续物理命中 | 吞吐 tok/s | mean TTFT ms |
|---|---:|---:|---:|---:|
| LongDoc | 2.024× | 74.70% / 28.38% | 5355.0 / 5354.9 | 59.8 / 45.1 |
| Multi-doc RAG | 2.398× | 30.33% / 15.51% | 4005.6 / 4005.4 | 298.1 / 285.9 |
| Multi-turn RAG | 0.925× | 45.42% / 39.76% | 8117.9 / 8165.5 | 813.0 / 525.4 |
| Long chat | 0.932× | 44.36% / 59.19% | 8011.1 / 9704.7 | 8177.0 / 587.0 |
| Tool Agent | 1.761× | 51.19% / 32.30% | 6055.6 / 6055.2 | 283.1 / 181.8 |
| Coding Agent | 5.553× | 67.45% / 10.70% | 3462.2 / 3462.1 | 53.9 / 38.6 |
| Shared prefix | 1.038× | 78.87% / 72.96% | 7090.0 / 9475.8 | 4825.8 / 563.8 |
| Mixed | 1.106× | 48.73% / 44.12% | 6249.1 / 6249.5 | 370.4 / 343.6 |

命中和吞吐取560条评分请求；mean TTFT取800条正式成功请求，从实际请求发出计时，dispatch lag另记。
这些是单模型、固定geometry的结果，不跨场景求平均，也不把容量改善描述为吞吐或延迟必然改善。

主场景共有29/32条合格结果：SAVER、native、APC各8条，LMCache有5条。LMCache在Multi-turn RAG、Mixed Production中发生生命周期失败；
Long Chat独立补跑后仍持续出现内存块分配失败且无可逐出candidate，未产出合格结果，三者均记N/A。
LMCache使用官方默认256-token chunk，在此预算下CPU仅能容纳十余个chunk；失败结论只适用于本次低资源配置。
仓库提供公开的local-disk竞态补丁，不改变其LRU、chunk大小或容量预算。

两个护栏中，对称场景SAVER/APC吞吐为4381.7/4381.6 tok/s；no-reuse四系统均约252.1 tok/s，
SAVER/native mean TTFT为14.57/13.04ms。no-reuse没有可复用样本，命中和容量为N/A。
总计33条容量/对称护栏合格结果、37条可报告结果、3条LMCache N/A。

| 其他结果 | 边界 |
|---|---|
| active-KV单请求容量287/159＝1.805× | 独立数据面赛道，不归因于Regret2，不与跨请求倍率相乘 |
| 集合抢占总重算7811→6445 tokens（降低17.5%） | 独立抢占专项；正式业务arm使用单victim `preemption` |

![连续物理命中率](figures/final-matrix/cache-hit-rate.png)

![吞吐量](figures/final-matrix/throughput.png)

![Mean TTFT](figures/final-matrix/mean-ttft.png)

![资源占用](figures/final-matrix/resource-usage.png)

![渐进压力曲线](figures/final-matrix/progressive-pressure.png)

![SAVER相对收益](figures/final-matrix/saver-relative-gain.png)

![退化护栏](figures/final-matrix/guardrail-overhead.png)

![请求抢占集合规划](figures/final-matrix/preemption-strategy.png)

## 代码和使用入口

| 入口 | 内容 |
|---|---|
| `src/saver/engine/` | Regret2与逻辑resident/prefix索引 |
| `src/integration/vllm/` | vLLM接入、三级数据面与请求抢占 |
| `src/runtime/` | 四系统运行、物理指标与scorecard |
| `experiments/workload_generation/` | 注册场景、图拓扑和token物化 |
| `experiments/run_business_benchmark.py` | 矩阵规划、运行与恢复 |
| `experiments/demo_cli.py` | 演示入口与中文运行摘要 |
| `tests/test_saver/` | 策略、数据面、workload和测量测试 |

环境、命令、工件读取和结果格式见[复现](docs/reproduction.md)；已完成工作和当前问题见[当前状态](docs/current-status.md)。
无需为了解项目重新运行矩阵。

## 来源与交付

初赛数据面曾基于LMCache机制进行派生适配，正式版本已经替换为自研实现。vLLM提供推理、APC和allocator，
本仓库的锁定版本补丁增加GPU hook、抢占及active-KV支持。上游来源、许可证和本队增量见[第三方清单](third_party/README.md)、
[参考资料](docs/references/README.md)。AI辅助范围与人工复核见[使用说明](docs/ai-usage/README.md)。

比赛原始资料位于 `docs/contest/`；已冻结答辩材料为[答辩PPT](docs/DDL-SAVER答辩PPT.pptx)。
