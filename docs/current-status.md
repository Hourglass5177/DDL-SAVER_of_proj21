# DDL-SAVER 当前状态

> 最后核对：2026-08-03。动态事实只维护在本文；详细实验进入`docs/analysis/`，稳定阶段进入
> `docs/progress/`，执行细节进入canonical handoff。历史逐字记录由Git保存，不再把已经完成的
> 每轮任务连续堆叠到本文。

## 1. 当前结论、唯一任务和停止条件

### 已完成且不重做

- vLLM公开Offloading接口上的GPU/CPU主生命周期、SAVER SSD次层、promotion、MLT、策略适配
  和物理遥测已经收敛为唯一主数据面；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU上的三级恢复、persistence三运行、shared-flight、partial-prefix、
  MLT off/auto/on、same-boundary正确性及在线策略/LRU最小配对已有对应提交和原始工件。
- 策略回放Stage 0/1已完成访问流、oracle隔离、成本画像、连续前缀、heldout布局、离线策略
  adapter、native snapshot/reference合同和source-first对账。
- `arc-lru-window.v2`已修复旧bounded ARC读取窗口外逐对象状态和反馈事务问题；本地核心
  `200 passed`，相关两文件`103 passed`，静态门禁及独立审计通过。
- 同一canonical calibration上的LRU、v2 bounded、v2 full诊断和bounded Belady各两遍回放
  已完成；大decision trace在报告与SHA闭合后清理，不重复生成。

### 当前唯一任务

本轮只做文档与分支收口：压缩动态状态和交接、删除已被稳定报告吸收的旧执行计划、修正
README/计划/索引的落后表述，以本文所在提交同步`gzy`和`develop`。完成后恢复为冻结证据并
等待新的明确任务。

### 下一步建议

若用户重新书面Go，下一条策略候选应保留64块全局LRU候选窗口，但使用更便宜、更能预测未来
复用的在线评分。候选必须先在相同calibration上同时严格超过LRU的连续前缀命中和估算净节省，
才允许进入固定heldout；heldout通过后仍需current-SAVER native reference逐decision重现，
才讨论显式非默认production adapter和单固定点原生A/B。

### 立即停止条件

- identity、commit、trace、tokenizer、geometry、容量或成本样本不一致；
- fallback非零、语义SHA不稳定、source重算不闭合或突破Belady普通命中上界；
- calibration净节省不高于LRU；
- 把逻辑回放、跨模式窗口诊断或成本代理冒充原生GPU、TTFT/E2E、吞吐或有效上下文收益；
- 未经书面Go启动heldout、原生策略A/B、goodput、容量搜索、完整消融或最终矩阵。

## 2. Git与代码基线

- 本轮整理起点：本地`gzy=b846b213e467b09ee3fc4d8cb3174a679b84fd80`且clean，
  `origin/gzy=40964acb62c71fdaf5a24d2bc15e28bde5fd7722`；
- `develop=358f48a7a8491d576b3b39ddbd6b4721243edb7f`，
  `origin/develop=dd09edc65b96f32c912a24ce4ecd0a157541c84e`；两者都是`gzy`祖先，允许以
  fast-forward同步，不需要改写历史；
- 最新实验代码仍为`02831a5c4eb45b0588a2a0d785e651bfc40ad353`；之后的`40964ac`和
  `b846b21`都是证据文档提交，没有改变回放或生产代码；
- ARC-LRU v2实现为`10abfc6`，其状态/资格/README收口为`937e9b7`、`bf8f9a4`和`02831a5`；
- Stage 1实现为`b796456`，Stage 0实现为`72a8230`；
- 本地`AGENTS.md`和`CLAUDE.md`内容相同、由`.gitignore`排除，禁止提交或上传。

Git最终引用以实际`git rev-parse`为准。本文不把“计划推送”提前写成“已经推送”。

## 3. 当前架构与不变量

```text
vLLM Scheduler / OffloadingConnector
        |
        v
SAVEROffloadingSpec
  ├─ SharedOffloadRegion：canonical完整KV block的CPU primary
  ├─ SAVERSSDSecondaryTier：完整块SSD backing、checksum、索引与恢复
  ├─ PromotionManager：prefix预留、shared flight、有界等待与fail-open
  ├─ MLTHandler：能力/正确性/相对性能门禁后的GPU传输
  ├─ PolicyAdapter：PolicySignals -> SAVERDecision
  └─ run-scoped telemetry：物理命中、迁移、资源和失败归属
```

- 不修改vLLM源码；GPU和CPU主生命周期由vLLM拥有，SAVER管理SSD、promotion、策略适配和
  遥测。
- 正命中必须有完整payload并真实恢复到GPU；catalog、APC counter和策略事件不算命中。
- 逻辑内容/位置与allocator slot分离；策略不依赖物理block ID，不碰payload/index/ref/async。
- SSD按完整逻辑块事务发布，`run`与`restart`语义分离；队列、bytes、owner、reservation和
  后台任务有界。
- promotion使用prefix容量预留和shared flight；resource-skipped不产生SSD resident或物理命中。
- MLT必须报告requested/effective和fallback；WSL safe-copy不是MLT。
- 在线服务当前只有identity codec；离线压缩工具没有在线收益资格。

长期架构见[系统设计](design.md)、[策略合同](policy-contract.md)和
[策略回放合同](policy-replay-contract.md)。

## 4. 最新策略校准结论

### 固定身份

- 云端worktree：`/root/proj21-arc-v2-02831a5`，detached clean `02831a5`；
- Qwen3-4B revision：`1cfa9a7208912126459214e8b04321603b3df60c`；
- access SHA：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- trace SHA：`90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- geometry SHA：`ab37759674aba08564e8cf404c63e755c95b14d9fa7f0695c082b31c85c50ae4`；
- 480个请求、`1,966,080`个eligible prefix tokens、16 tokens/block、455块容量；
- cost profile SHA：`f24450220054d26ed7dc18da601a459efc969e278835ec5021b62959b655ecf3`。

成本样本为recompute/CPU load/SSD load/SSD store=`5/9/2/89`。当前净节省公式只使用
recompute P50、CPU→GPU P50和`select_victims`外层`perf_counter_ns` elapsed；SSD样本不进入
该公式，2个SSD load样本也不足以声明稳定SSD时延。

### 四组结果

| 策略 | 普通命中率 | 连续前缀命中率 | 选择elapsed | 估算净节省 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| ARC-LRU v2 bounded（64） | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| ARC-LRU v2 full（455，诊断） | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU只多`1,712`个普通命中和`640`个连续命中tokens，选择elapsed多
`4.8325 s`，估算净节省少`4.7929 s / 6.682%`。因此它在calibration成本门禁No-Go，不进入
heldout或原生A/B。

本次prefix-chain跨模式诊断中，bounded相对full连续命中高`5.7064 pp`且选择elapsed少约
`59.000 s`；这只说明本trace中64候选模式优于full，不能外推为一般或原生性能结论。
bounded Belady相对v2的continuous观测差为`+1.0734 pp`，不是硬上界；合同可证明的
Belady ordinary上界差为`22,240 tokens / 1.1312 pp`。

完整解释和SHA见
[LRU、ARC-LRU v2与Belady校准对比](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

## 5. 工件、清理与可复核边界

云端保留根目录：

```text
/root/autodl-tmp/arc-policy-calibration-02831a5/
├── cost-native/          # 原生动作事件和runner结果
├── cost-profile/         # samples、provenance、identity和profile
├── replay/               # manifest、summary、evaluation和driver日志
└── window-comparison/    # source-first窗口分析与比较摘要
```

窗口报告SHA：

- `window-analysis.json`：`0c9261130ab8bc0c525b3a9f16a1ec2521cfecce9091c5f2f221f750ccda0b32`；
- `comparison-summary.json`：`43c9ee43861376c34bdfc78d841a963648bc42a92a52e0c717a3c70d54fc3bec`。

在decision validator、source-first窗口报告和SHA闭合后，已删除五份可再生decision JSONL及
临时成本trace，共约`13.97 GB`。它们不能直接恢复，但可从保留的canonical access/oracle、
固定代码和manifest重新生成；原SHA仍在evaluation/window report中。没有删除原生raw成本、
profile/provenance、manifest、evaluation或窗口报告。工件根由约`14 GB`降至`46 MB`，
数据盘可用空间由约`28 GB`升至`41 GB`；结束时没有活动policy replay、vLLM或GPU进程。

独立tester对精简副本完成17/17合同校验，并重算105条成本样本、四组净节省和窗口对齐；
精简副本不含已删除decision trace，也未复制canonical access/oracle，所以不能在本地再次
source-first。逐行校验以云端清理前命令输出、保留报告和SHA为证。

## 6. 当前证据分层

| 能力 | 绑定提交/报告 | 当前边界 |
|---|---|---|
| 三级恢复、故障和MLT资格 | `f5c3ea7`、`db87c70` | 单GPU功能资格，不是正式性能 |
| promotion等待修复 | `7b2dcd3` / `a30b155` | 原失败点闭合，不重复 |
| same-boundary正确性 | `c947811` | 两个固定pair通过，不覆盖普通正式point |
| online/LRU原生配对 | `6e23d96` | 物理总恢复相同，online端点更差；No-Go |
| Stage 0 | `72a8230` / [报告](analysis/2026-07-29-policy-replay-stage0.md) | 离线合同和工具闭合 |
| Stage 1 | `b796456` / [报告](analysis/2026-07-31-policy-stage1-implementation.md) | 评估/资格工具闭合，无正式收益 |
| ARC-LRU v2 | `10abfc6` / [报告](analysis/2026-08-02-arc-lru-window-v2.md) | 合同合规实现 |
| v2确定性复验 | `02831a5` / [报告](analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md) | 两遍语义稳定、fallback 0 |
| 四策略成本校准 | [最新报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md) | v2净节省低LRU；calibration No-Go |

事实优先级始终为：当前代码与可复核原始工件 > 本文 > 当前analysis > progress > handoff >
历史文档。历史提交证据不能自动覆盖后续状态机改动。

## 7. 尚未完成与不能成立的结论

仍缺少：

- 完整current-SAVER native reference snapshot及LRU/current逐decision 100%原生重现；
- 新候选在calibration和固定heldout同时超过LRU的证据；
- 新策略原生A/B；
- 正式KV物理命中率、平均访问延迟、有效上下文扩展和SLO goodput；
- 最终系统开销、容量、完整消融、多模型、多GPU/TP/PP/多KV group矩阵；
- 在线压缩的质量、容量和性能联合收益；
- 真实crash-phase及after-publish orphan跨重启reconciliation runner hook。

因此项目正式性能仍为No-Go。现有逻辑回放不能证明SAVER在线Ghost+乘法权重、ARC、SIEVE或
其他策略在原生服务上优于LRU。

## 8. 验证状态

最新代码检查点已有：

```text
两个策略相关测试文件：103 passed
tests/test_saver全集：严格200 passed
module boundaries、repository hygiene、compileall、CLI help、git diff --check：passed
独立architect/tester/design/auditor：NO-BLOCK
```

本轮只有文档整理和索引删除，不修改源码、测试或实验工件，因此不重复上述全量测试。文档
收口已通过44份活跃Markdown/102条相对链接检查、module boundaries、repository hygiene、
相关CLI help、`git diff --check`、敏感信息扫描及独立最终审计。

## 9. 当前入口

恢复顺序：

1. 本文；
2. [README](../README.md)、[设计](design.md)、[策略合同](policy-contract.md)和
   [回放合同](policy-replay-contract.md)；
3. [复现说明](reproduction.md)、[高级计划](advanced_plan.md)和
   [仓库布局](repository-layout.md)；
4. [阶段索引](progress/README.md)及最新阶段006；
5. [analysis索引](analysis/README.md)及最新校准报告；
6. [canonical handoff](../handoff/gzy/README.md)；
7. 当前Git状态与实际工件。

完成本文所在提交的`gzy`/`develop`同步后，当前唯一任务即为冻结证据并等待明确新任务。
