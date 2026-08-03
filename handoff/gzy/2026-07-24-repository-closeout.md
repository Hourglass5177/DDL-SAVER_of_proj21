# DDL-SAVER gzy当前执行交接

> 文件名保留首次建立日期；正文已在2026-08-03压缩为当前canonical handoff。此前约170KB的
> 逐轮执行记录已由`docs/progress/`、`docs/analysis/`和Git历史承接，不再在交接中重复。

## 1. Scope与Git基线

- 目标分支：`gzy`，完成文档收口后同步到`develop`；
- 整理起点：本地`gzy=b846b213e467b09ee3fc4d8cb3174a679b84fd80`且clean，领先
  `origin/gzy=40964acb62c71fdaf5a24d2bc15e28bde5fd7722`一个文档提交；
- 整理起点的本地/远端develop为`358f48a`/`dd09edc`，两者均为`gzy`祖先，可fast-forward；
- 最新实验代码：`02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
- 本轮范围：只更新、压缩、合并和删除文档，执行静态审计并同步分支；不改源码、不跑实验；
- 最终目标：`gzy`与`develop`共同指向本文所在提交，工作树clean，随后冻结证据。

`AGENTS.md`与`CLAUDE.md`是本地忽略文件，内容必须一致，不进入提交或上传。凭证不得写入
源码、文档、handoff、remote URL、命令历史或长期配置。

## 2. 已完成且禁止重复

1. 唯一主数据面已经收敛到vLLM公开Offloading接口、CPU primary、SAVER SSD secondary、
   promotion、MLT和run-scoped telemetry；旧connector及第二套storage数据面已退休。
2. `f5c3ea7`、`7b2dcd3`、`db87c70`和`c947811`分别保存三级恢复/MLT、promotion等待、
   persistence/shared/partial以及same-boundary正确性资格；不因文档压缩重跑。
3. 合并态online/LRU原生低压力诊断绑定`6e23d96`：两侧总恢复相同，online端点更差，No-Go。
4. 策略回放Stage 0/1分别绑定`72a8230`和`b796456`；访问流、oracle、成本、连续prefix、
   heldout布局、adapter、native snapshot/reference及物理source合同已实现。
5. ARC-LRU v2实现绑定`10abfc6`，后续状态和资格收口至`02831a5`；核心严格200项、相关
   103项和静态门禁通过。
6. `02831a5`上的bounded v2两遍确定性复验已完成，semantic SHA稳定、fallback 0、
   source重算闭合；旧v1与v2内部victim不同但当时聚合命中相同。
7. LRU、v2 bounded/full和bounded Belady成本校准已完成；v2 bounded因净节省低于LRU
   `6.682%`在calibration停止。

## 3. 最新策略校准交接

### 身份

- clean worktree：`/root/proj21-arc-v2-02831a5`；
- access SHA：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- trace SHA：`90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- geometry SHA：`ab37759674aba08564e8cf404c63e755c95b14d9fa7f0695c082b31c85c50ae4`；
- cost profile SHA：`f24450220054d26ed7dc18da601a459efc969e278835ec5021b62959b655ecf3`；
- 480 requests、`1,966,080` eligible prefix tokens、455 blocks；
- raw cost sample counts：recompute/CPU load/SSD load/SSD store=`5/9/2/89`。

### 结果

| 策略 | 普通命中率 | 连续命中率 | 选择elapsed | 净节省代理 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| v2 bounded | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| v2 full诊断 | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU连续命中只多`640 tokens / 0.0326 pp`，选择elapsed多`4.8325 s`，净
节省代理少`4.7929 s / 6.682%`。当前路线不进入heldout或原生A/B。

本次prefix-chain跨模式诊断中，bounded相对full连续命中`+5.7064 pp`且选择elapsed少约
`59.000 s`；不能外推为一般或原生收益。Belady continuous差`+1.0734 pp`只作诊断；硬门禁
使用ordinary上界，v2 continuous距其`22,240 tokens / 1.1312 pp`。

完整报告：
[LRU、ARC-LRU v2与Belady校准对比](../../docs/analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

## 4. 云端工件和空间

保留根：`/root/autodl-tmp/arc-policy-calibration-02831a5/`。

保留：

- canonical access/oracle原始权威；
- `cost-native/`原生事件和runner结果；
- `cost-profile/`的samples、provenance、identity及profile；
- replay manifest、summary、evaluation和driver日志；
- window analysis与comparison summary。

关键窗口SHA：

- `0c9261130ab8bc0c525b3a9f16a1ec2521cfecce9091c5f2f221f750ccda0b32`；
- `43c9ee43861376c34bdfc78d841a963648bc42a92a52e0c717a3c70d54fc3bec`。

已删除五份可再生decision JSONL和临时成本trace，释放约`13.97 GB`。工件根约`46 MB`，
数据盘约余`41 GB`。删除目标不可直接恢复，但可由保留权威和固定代码重建；原SHA已保存在
evaluation/window report。结束时无活动policy replay、vLLM或GPU计算进程。

## 5. 本轮文档收口

本轮执行原则：动态状态只留当前事实；稳定结论由progress概括；细节由analysis保存；完成的
执行过程只在Git历史追溯。

主要动作：

- 重写`docs/current-status.md`和本文，移除数百KB重复历史任务流水；
- 修正README中“Stage 1未提交”和过期ghost-clock当前任务；
- 更新高级计划、仓库布局、analysis/progress/handoff索引；
- 删除已完成的旧仓库收尾执行计划：progress 004/current-status承载结论，Git历史保留执行
  流水，design只承载稳定架构；检索方式进入历史索引；
- 保留所有仍含独立原生证据、合同设计或当前策略结果的analysis报告；
- 不改`archive/legacy/`逐字归档，不删除Git历史。

## 6. 验证与审计

最新代码检查点已有且不重跑：

```text
两个相关测试文件：103 passed
tests/test_saver：严格200 passed
module boundaries、repository hygiene、compileall、CLI help、git diff --check：passed
独立architect/tester/design/auditor：NO-BLOCK
```

本轮纯文档收口已执行并通过：

```text
AGENTS.md / CLAUDE.md一致性
44份活跃Markdown / 102条相对链接（0坏链、0重复标题文件）
python scripts/check_module_boundaries.py
python scripts/check_repository_hygiene.py
python -m experiments.policy_replay compare-windows --help
git diff --check
完整staged diff与分支祖先关系审计
敏感信息扫描与独立最终auditor：NO-BLOCK
```

纯文档变更不重复200项测试或云端回放。

当前保留的本地精简副本已核对`17/17`，105条成本样本可重算；它不含decision/access/oracle，
且云端decision大文件已清理，所以本地不能再次执行完整source-first复核。云端仍保留canonical
access/oracle；必须遵守最新校准报告中的证据边界。

## 7. 当前限制

- 正式四项性能和系统开销仍为No-Go；
- current-SAVER native reference snapshot及逐decision 100%重现未完成；
- 当前v2没有通过calibration净收益门禁；
- 没有新候选heldout或原生A/B；
- 没有在线压缩、多模型、多KV group或多GPU/TP/PP资格；
- 真实crash-phase和after-publish orphan跨重启reconciliation仍为`unsupported/N/A`。

不能声称online、ARC、SIEVE、value-density或其他策略原生优于LRU，也不能把逻辑回放和成本
代理表述为TTFT/E2E、吞吐、有效上下文或GPU收益。

## 8. 当前唯一任务与停止条件

本文所在提交完成`gzy`和`develop`同步后，当前唯一任务是冻结证据并等待明确新任务。

若书面Go新候选：先在64块LRU候选窗口内优化低成本在线评分；同一calibration同时超过LRU的
连续命中和净节省后才进入heldout；再闭合native reference才讨论非默认原生A/B。

identity/source/cost/semantic/fallback/Belady门禁任一失败立即停止。未经Go不运行原生A/B、
goodput、容量搜索、完整消融或最终矩阵，不修改生产默认策略。
