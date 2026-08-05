# DDL-SAVER 当前状态

> 最后核对：2026-08-06。本文是唯一动态状态入口，只保存继续工作必需的事实。实际Git身份以
> `git status --short --branch`和`git rev-parse HEAD`为准；稳定架构见`docs/`，详细证据见
> `docs/analysis/`，历史执行过程由Git保存。

## 1. 快速恢复

### 已完成且不重做

- vLLM公开Offloading接口上的唯一主数据面、CPU primary、SSD次层、promotion、MLT、策略适配和
  物理遥测已经收敛；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU三级恢复、persistence、shared-flight、partial-prefix、MLT off/auto/on、
  same-boundary正确性及online/LRU最小配对已有提交与工件。未触及相应状态机时不重跑。
- 策略回放Stage 0/1、连续prefix与成本评估、native snapshot/reference入口和
  `arc-lru-window.v2`合同已经完成。
- canonical LRU、ARC-LRU v2 bounded/full和bounded Belady校准已经闭合。v2 bounded只比LRU多
  `640`个连续prefix tokens，但估算净节省低LRU `6.682%`，冻结为No-Go。
- Ghost-PACE v1–v12渐进改革已经终止。v12连续prefix与LRU相同且逻辑净代理更差，不做v13式
  参数或局部公式修补。
- 生存ranker、window-local SIEVE、incoming admission、causal leaf、transition、cache-class、
  multi-tier和旧canonical full-oracle路线均已用廉价Signal或上界审计停止；失败经验见
  [v1–v12复盘](analysis/2026-08-05-ghost-pace-v1-v12-retrospective.md)和
  [结构改革审计](analysis/2026-08-05-policy-structural-reform-audit-and-plan.md)。
- `policy-workload.v1`已形成独立parent-chain IR、lookup-hash/canonical同源物化、8点固定适应性
  suite、manifest/quality合同和64物理块prefix future control。旧“等待sql交付workload”路线结束。
- 无证据门控的`ghost-chain-survival.v1`在7个非校准点合计显著为正，但增长对话
  `-2,512 tokens / -2.303404 pp`，按单点guardrail冻结为Fast No-Go。
- 独立修复候选`ghost-chain-survival-evidence-gated-takeover.v1`已通过8点逻辑Fast，当前结论为
  **Candidate Go**。已有8点LRU、trace、quality、候选signal和calibration成本工件不再重跑。

### 当前唯一任务

当前没有已授权的性能run。下一策略任务须由用户书面Go后，在以下两条最短路径中只选一条：

1. 独立heldout适应性suite，检查Ghost证据门控是否泛化；或
2. 公平原生高压力固定点，优先测有效上下文扩展倍数和吞吐，再看物理命中与延迟/资源。

已有固定suite、LRU基线和成本画像保持只读继承。没有新Go前不运行heldout、原生A/B、goodput、
容量搜索、参数矩阵或完整消融。

### 下一步

若选择heldout：先冻结与8点suite解耦的输入、容量和门禁，再各运行一次LRU与候选；不根据heldout
结果调阈值。若选择原生：先把逻辑suite的资源池、模型namespace、arrival和物理KV geometry映射成
同一固定点，并先闭合代表性输出与物理external-hit来源，再运行一次配对。

### 停止条件

- heldout任一点低于LRU `-0.25 pp`、汇总连续prefix不为正、两个Agent类场景不再为正，或
  fallback/状态边界失败：立即停止候选，不扫参数。
- 原生固定点输出正确性失败、物理连续prefix不增、有效上下文扩展或吞吐没有正收益：立即停止。
- 不得用逻辑回放、成本代理、diagnostic或策略事件冒充原生上下文、吞吐、goodput或物理命中。

## 2. 当前Candidate证据

代码checkpoint为`c1238231fa4832b6388f227f3b6cd56024911d16`。候选保留v1的chain heat、cohort
快慢EWMA、64物理块LRU候选窗口、有界content/Ghost状态和`O(window)`选择；新增只消费成功且事务
提交的历史反馈，以完成链的Ghost recalled physical blocks / evicted physical blocks快慢EWMA
作为接管证据。阈值固定为`1/64`：证据不足或低pressure时硬LRU，证据形成后才允许chain heat接管。
abort不发布证据，不读取phase/scenario/tenant、request ID或未来信息。

在clean代码checkpoint、WSL2、CPU0、`PYTHONHASHSEED=0`上，8点按固定顺序各重跑一次
LRU/headroom，再用相同输入各运行候选一次，无自动重试：

| 固定点 | LRU连续prefix | 候选相对LRU | 结果 |
|---|---:|---:|---|
| low-stable-long-prefix | 95,232 / 94.897959% | 0 / 0 pp | 低压LRU guardrail |
| high-stable-hot-cold | 42,240 / 18.943743% | +39,312 / +17.630597 pp | 保留v1 97.08% |
| multi-tenant-abrupt-recall | 0 / 0% | +38,304 / +20.440574 pp | calibration通过 |
| gradual-drift | 0 / 0% | +54,432 / +14.523566 pp | 保留v1 96.43% |
| rag-long-doc | 43,008 / 24.561404% | +25,200 / +14.391447 pp | 保留v1 92.59% |
| conversation-growing-prefix | 95,040 / 87.147887% | 0 / 0 pp | 旧负点完全修复 |
| agent-tool-branch | 194,304 / 93.472906% | +2,496 / +1.200739 pp | 正增益 |
| agent-model-switch | 140,160 / 77.991453% | +2,016 / +1.121795 pp | 正增益 |
| **合计** | **609,984 / 39.170639%** | **+161,760 / +10.387555 pp** | **Candidate Go** |

7个旧适应性点的trace SHA、LRU完整状态和指标逐字段复现；calibration也复现LRU连续prefix为0。
增长对话421次decision全部因证据不足退回LRU；高压稳定、calibration、渐变和RAG分别有
`6,109 / 5,344 / 14,678 / 2,440`次接管，候选没有坍缩成LRU。fallback总数为0，状态表均有界；
RAG的57次Ghost capacity eviction是达到1,024上限后的正常有界替换。

calibration使用冻结外部成本画像SHA `84ea511e...a83c`，连续prefix增加`38,304 tokens`，毛价值代理
`2.360836 s`，增量selector墙钟`0.241654 s`，相对LRU逻辑净增`2.119182 s`。候选/同窗口LRU
comparable decision P95为`1.030199 / 0.957393 ms = 1.076046x`。这里的decision时间是
`time.perf_counter_ns`墙钟elapsed，不是进程CPU时间；成本仍是外部逻辑代理，不是原生性能。

完整证据见
[Ghost证据门控接管Candidate Fast](analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

## 3. Workload与策略协作边界

当前固定suite不是只有多租户漂移，而是覆盖：低压稳定、高压热点/冷扫描、多租户突变与recall、
渐变漂移、RAG长文档、增长对话、Agent工具分支、同对话模型切换。只有
`multi-tenant-abrupt-recall`具有calibration角色；其余用于guardrail和适应性。

workload侧拥有内容IR、请求顺序、资源池、模型namespace、可见元数据和质量门；policy侧只拥有
候选窗口内选择、因果在线状态、事务反馈和成本。phase/scenario/tenant只用于事后切片，不能进入
策略。lookup-hash结果只作analysis；正式原生结论仍须由真实tokenizer、KV geometry、物理恢复和
same-boundary正确性重新闭合。稳定接口见[Workload / Policy接口](workload-policy-interface.md)。

## 4. 固定工作流

优先级为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

- **Fast**：一个瓶颈、一个主要指标、一个固定点、一个baseline、一个guardrail；先单次最便宜证伪。
- **Candidate**：Fast超过阈值后，才做独立输入或重复A/B及受影响状态机测试。
- **Release**：最终候选或合并检查点执行完整本地检查与实际触及的原生资格。
- LRU实现、可见语义和输入未变时继承基线；本轮8点LRU因用户明确要求已经各重跑一次，后续不重复。
- 不因候选commit变化重跑SSD、restart、MLT、fault或数据面矩阵；只按修改面验证。
- 不通过追加seed、rate、8192或恢复旧路径绕过失败。

五项硬底线保持：代表性输出正确；正命中必须有完整payload并完成GPU load；A/B固定同一输入与资源；
结果绑定commit/dirty、环境、argv和工件；Git、凭证、进程终止与破坏性操作安全。

## 5. Git与工件

- 当前策略实现链：`6be7c10` workload suite → `7d812a0` chain signal → `45440d0` net gate →
  `c123823` Ghost证据门控候选。
- 本轮8点最小工件目录：
  `experiments/results/ghost-chain-survival-evidence-gated-c123823/`，约6.9 MiB。
- Material Passport SHA：`59bcfd3a...e7d863`；calibration net SHA：`3cc6351e...832a`。
- 工件包含每点trace、manifest、quality、signal、运行次数、固定环境和SHA；没有大decision trace。
- 纯LRU、ARC/Belady、Ghost-PACE v1–v12等已闭合工件只按报告/SHA继承，不因文档、分支合并或
  对话切换重跑。

## 6. 证据边界

仍未完成：

- 新Candidate的独立heldout；
- 新Candidate的生产adapter接线与production/replay同义资格；
- 新Candidate原生物理命中、有效上下文扩展倍数和吞吐A/B；
- 正式TTFT/E2E、SLO goodput和CPU/RSS/GPU/SSD开销；
- 容量边界、完整消融、多模型、多KV group和多GPU/TP/PP矩阵；
- 在线压缩及真实crash-phase/orphan reconciliation。

因此当前可以公开表述“8点analysis-only逻辑Fast Candidate Go”，不能表述“已证明原生全面优于
LRU”或“已提升比赛四项指标”。生产在线策略仍准确称为“Ghost引导的负熵正则乘法权重更新”；历史
FTRL类名不能被夸大为完整FTRL-Proximal。

## 7. 恢复入口

1. 本地`AGENTS.md`或`CLAUDE.md`；
2. 本文；
3. 受影响模块源码、测试和直接合同；
4. 策略任务读[策略合同](policy-contract.md)、[回放合同](policy-replay-contract.md)和
   [Workload / Policy接口](workload-policy-interface.md)；
5. 准备运行时读[复现](reproduction.md)与[实验指南](../experiments/EXPERIMENT_GUIDE.md)；
6. 历史证据从[analysis索引](analysis/README.md)、[progress索引](progress/README.md)和
   [canonical handoff](../handoff/gzy/README.md)按需进入。
