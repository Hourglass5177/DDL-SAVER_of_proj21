# DDL-SAVER gzy当前执行交接

> 文件名保留首次建立日期；正文于2026-08-06更新到policy-workload与Ghost证据门控Candidate
> 检查点。动态任务只看`docs/current-status.md`，实际分支和远端状态只信Git命令。

## 1. Scope与稳定checkpoint

- 目标开发分支：`gzy`；集成分支：`develop`。
- 当前结构候选代码checkpoint：`c1238231fa4832b6388f227f3b6cd56024911d16`。
- Candidate Fast报告checkpoint：`9f2e2f3b6b6729011f8fd55735ded003fd6f0d53`。
- 本地`AGENTS.md`与`CLAUDE.md`逐字一致、由`.gitignore`排除，禁止提交。
- 凭证不在remote URL、配置、文档、commit或shell命令中；HTTPS推送只在交互提示一次性输入。

文档checkpoint之后的最终HEAD、`gzy/develop`关系和push结果必须重新运行：

```bash
git status --short --branch
git rev-parse HEAD
git branch -vv
git log --oneline --decorate -8
```

## 2. 已完成且禁止重复

1. 唯一vLLM Offloading主数据面、SSD次层、promotion、MLT、策略适配和物理遥测已收敛；旧数据面
   退休。
2. 单GPU三级恢复、restart/corruption、shared-flight、partial-prefix、MLT及same-boundary已有
   对应提交和工件，未触及状态机时不重跑。
3. 策略回放Stage 0/1、`arc-lru-window.v2`和LRU/ARC/Belady校准已闭合；v2 bounded净节省低LRU
   `6.682%`，不重做。
4. Ghost-PACE v1–v12及其后生存ranker、SIEVE、admission、leaf、transition、cache-class和
   multi-tier入口已停止；不做v13或参数矩阵。
5. `policy-workload.v1`的8点suite、headroom v2、mixed-bytes analysis runner和稳定workload-policy
   接口已实现。
6. 无门控chain v1因增长对话`-2.303404 pp`冻结；Ghost证据门控候选已修复该负点并通过8点Fast。

## 3. 当前Candidate

`ghost-chain-survival-evidence-gated-takeover.v1`保留chain heat、cohort快慢EWMA、64物理块窗口和
有界Ghost；只有已完成事务的成功Ghost recall / eviction证据达到`1/64`时才接管，否则硬LRU。
abort不发布证据，不读取未来、phase/scenario/tenant或request ID。

8点固定结果：LRU连续prefix `609,984 / 1,557,248`，候选增加`161,760 tokens /
+10.387555 pp`；全部点非负，两个Agent点为正，fallback为0。calibration外部逻辑净代理相对
LRU增加`2.119182 s`，decision P95比`1.076046x`。结论是analysis-only **Candidate Go**，不是
原生性能结论。

详细报告：

- [Ghost chain Fast与适应性套件](../../docs/analysis/2026-08-06-ghost-chain-survival-fast-and-adaptability.md)
- [Ghost证据门控Candidate Fast](../../docs/analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)
- [稳定阶段007](../../docs/progress/007-policy-workload-and-evidence-gated-candidate.md)

## 4. 工件

- 本地最小目录：`experiments/results/ghost-chain-survival-evidence-gated-c123823/`，约6.9 MiB。
- Material Passport SHA：`59bcfd3a...e7d863`。
- calibration net SHA：`3cc6351e...832a`。
- 冻结成本画像SHA：`84ea511e...a83c`，来自旧`abf2d7c`，只作外部逻辑代理。
- 无大decision trace；8点trace/manifest/quality/signal按Passport闭合。
- 云端旧主工作树曾脏且存在SSH标准输出卡顿；不要覆盖。XFS/RAID核查没有坏盘证据。

## 5. 下一入口与停止条件

当前没有活动性能授权。用户书面Go后只选一个：独立heldout适应性suite，或公平原生高压固定点。
已有8点LRU、trace、quality和成本画像继续继承。

- heldout任一点低于LRU `-0.25 pp`、汇总不正或Agent类场景不正即停止；
- 原生输出错误、物理连续prefix不增、有效上下文或吞吐无正收益即停止；
- 不追加seed/rate/capacity，不提前运行另一条路线、goodput或完整矩阵；
- 不把逻辑Signal或成本代理写成原生四项指标。

## 6. 恢复顺序

1. 本地`AGENTS.md`或`CLAUDE.md`；
2. [`docs/current-status.md`](../../docs/current-status.md)；
3. `git status`、HEAD、分支和实际工件；
4. 受影响源码、测试及直接合同；
5. 本交接引用的最新analysis/progress。

不得因对话压缩、分支合并或候选commit变化重复同输入LRU及已闭合重型测试。
