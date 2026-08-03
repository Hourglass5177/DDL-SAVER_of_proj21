# DDL-SAVER 当前状态

> 最后核对：2026-08-03。本文是唯一动态状态入口，只保存继续工作必需的事实。稳定架构见
> `docs/`，详细证据见`docs/analysis/`，历史执行过程由Git保存。

## 1. 当前路由

### 已完成且不重做

- vLLM公开Offloading接口上的唯一主数据面、SSD次层、promotion、MLT、策略适配和物理遥测
  已收敛；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU三级恢复、persistence、shared-flight、partial-prefix、MLT off/auto/on、
  same-boundary正确性及online/LRU最小配对已有提交和工件。
- 策略回放Stage 0/1、`arc-lru-window.v2`实现及合同已经完成；核心严格`200 passed`、相关
  两文件`103 passed`和静态审计证据不因工作流调整重跑。
- 同一canonical calibration上的LRU、v2 bounded/full和bounded Belady各两遍回放已完成；
  可再生的大decision trace在摘要与SHA闭合后已经清理。

### 当前唯一任务

AI Agent工作流v2文档已经收口；当前冻结既有证据并等待用户指定第一个性能冲刺。在收到冲刺
定义前不修改系统源码、不运行测试或实验。

### 下一步

新的冲刺必须先写明瓶颈、固定点、baseline、主要指标、最小值得继续的收益和guardrail；冲刺
范围内允许Fast固定点迭代，但heldout、原生策略A/B、goodput、容量搜索、完整消融和最终矩阵
仍需分别书面Go。

### 立即停止条件

- 本轮出现源码、测试或实验工件修改；
- 未指定性能冲刺就运行原生A/B或任何性能搜索；
- 把逻辑回放、成本代理、connectivity或diagnostic写成原生GPU/TTFT/E2E/goodput收益；
- 删除未完成摘要/SHA闭合或仍是唯一权威的工件；
- 身份、trace、tokenizer、geometry、容量、成本或公平A/B条件不一致。

## 2. Git与实验基线

- 工作流v2修改起点：`gzy=develop=origin/gzy=origin/develop=`
  `394fcdff171cae5cf182476964def540ace60c24`，起点工作树clean；
- 最新实验代码状态仍为`02831a5c4eb45b0588a2a0d785e651bfc40ad353`；其后的提交只更新证据
  和文档，没有改变回放或生产代码；
- ARC-LRU v2实现为`10abfc6`，Stage 1为`b796456`，Stage 0为`72a8230`；
- 本地`AGENTS.md`和`CLAUDE.md`必须逐字一致并由`.gitignore`排除。

实际状态始终以`git status --short --branch`和`git rev-parse HEAD`为准，本文不预写尚未发生的
提交或推送。

## 3. 工作流v2

优先级改为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

日常上下文只强制读取本地协作规范、本文和受影响模块直接合同；设计、回放、复现、progress、
analysis、handoff和排障手册全部按任务需要进入，不再每次完整读取。

验证分为：

| 级别 | 触发 | 范围 |
|---|---|---|
| Fast | 默认开发与首轮性能证伪 | 受影响测试/最小检查；文档只做目标链接与diff |
| Candidate | 固定点超过预设收益阈值 | 重复A/B、guardrail、受影响状态机正确性与失败路径 |
| Release | 最终候选、合并检查点或对外结论 | 全套单测/静态检查及最终候选实际触及的原生资格 |

五项硬门禁不降级：代表性输出正确、真实GPU完成才算命中、公平A/B身份一致、结果绑定最小
provenance、Git/凭证/进程/破坏性操作安全。restart、fault、concurrency、partial、MLT三模式、
完整审计和全量测试只在修改面或Release阶段需要。

遥测默认`summary`；每个性能方向只长期保留baseline、best candidate、last useful failure以及
命令、环境摘要、manifest和结果JSON。其他可再生raw日志或decision trace只有在摘要、SHA和
删除目标精确闭合后才清理。analysis只保存影响决策的证据，progress只保存稳定里程碑，普通
Fast迭代不更新canonical handoff。Release正式结论的全部失败/N/A、raw和审计索引仍完整保留。

多Agent默认不使用Spark：只读、日志、测试和数值复核优先`Luna-max`；边界明确的实现型Coder
优先`Sol-high`或更高强度。平台未暴露对应模型时不静默降到Spark，由主Agent处理或明确记录
实际可用模型回退。

## 4. 当前策略校准结论

固定身份为Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`、480请求、
`1,966,080` eligible prefix tokens、16 tokens/block和455块容量。完整SHA及成本来源见
[最新校准报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

| 策略 | 普通命中率 | 连续前缀命中率 | 选择elapsed | 估算净节省 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| ARC-LRU v2 bounded（64） | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| ARC-LRU v2 full（诊断） | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU只多`640`个连续命中tokens，选择elapsed多`4.8325 s`，估算净节省低
`4.7929 s / 6.682%`，因此calibration No-Go，不进入heldout或原生A/B。历史字段
`decision_cpu_ns`实际是`perf_counter_ns`测得的选择区间墙钟elapsed，不是进程CPU时间。

## 5. 当前证据边界

仍未完成：

- current-SAVER native reference snapshot及逐decision 100%重现；
- 新候选同时在calibration和固定heldout超过LRU；
- 新策略原生A/B；
- 正式KV物理命中、平均访问延迟、有效上下文、SLO goodput和系统开销；
- 容量、完整消融、多模型、多KV group和多GPU/TP/PP矩阵；
- 在线压缩及真实crash-phase/orphan reconciliation。

因此正式性能仍为No-Go。工作流v2减少的是无关验证和重复留证，不改变上述事实，也不允许用
更少证据提高claim等级。

## 6. 恢复入口

1. 本文；
2. 受影响模块源码、测试和直接合同；
3. 架构任务看[设计](design.md)，策略任务看[策略合同](policy-contract.md)与
   [回放合同](policy-replay-contract.md)；
4. 准备运行时看[复现](reproduction.md)和[实验指南](../experiments/EXPERIMENT_GUIDE.md)；
5. 历史证据按[analysis索引](analysis/README.md)、[progress索引](progress/README.md)和
   [canonical handoff](../handoff/gzy/README.md)按需进入。
