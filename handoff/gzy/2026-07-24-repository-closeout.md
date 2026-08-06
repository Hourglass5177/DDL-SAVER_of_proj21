# DDL-SAVER gzy当前执行交接

## 2026-08-06 SSD-backed staging完成

`tiered-second-touch-exchange.v1`已在`chain + SSD + adaptive + deferred`接入production：first-touch
满载drop，second-touch替换probation或已backed protected，仅剩未backed protected时走现有urgent
backing，完成后下一次真实`prepare_store`精确回收CPU victim。Luna-max独立验证9项通过；云端同步
后的聚焦集合13项通过。

唯一云端固定SSD A/B使用同一Qwen3-4B、48×3904/32、3 RPS、GPU 727 blocks、CPU 1 GiB、
SSD 1 GiB、`adaptive + deferred`。candidate相对LRU增加`8,416`物理连续prefix tokens与
`4.491120 pp`，request goodput提高`4.463120%`，total-token throughput提高`0.110490%`；两侧
48/48完成且输出逐请求完全一致。candidate的63次exchange callback全部成功，真实完成292 blocks
CPU→SSD backing、290 groups demote/reclaim和34 blocks SSD promotion→GPU。工件根为
`/root/autodl-tmp/ssd-staging-native-20260806/`，有效目录为`lru-r2`与`chain`；首次`lru`只记录云端
同步后dirty工作树导致的测量前停止。runner/server已退出且GPU空闲。

当前下一步：提交`gzy`并合并`develop`，然后开始已授权的vLLM GPU APC admission/victim hook适配。

## 2026-08-06 TierJoint原生Fast结论

`tier-joint-chain-survival.v1`唯一一次云端固定点已完成并停止：物理连续prefix比只读LRU多`400`
tokens，request goodput和total-token throughput均约提高`0.33%`，48个输出与LRU逐项一致；但62次
store callback中出现1次`unsafe_planner_geometry` fallback，因此按预定条件判为Native Fast No-Go。
不重跑、不调参、不追加矩阵；下一步若继续，应另立tier-aware keep/demote/drop结构方案。

> 文件名保留首次建立日期；正文于2026-08-06更新到Ghost证据门控production实现、原生漏斗审计
> 与两层压力固定点Fast停止。动态任务只看`docs/current-status.md`，实际分支和远端状态只信Git命令。

## 1. Scope与稳定checkpoint

- 目标开发分支：`gzy`；集成分支：`develop`。
- 本地起点为`18dbd2b6359c6778470e186a2a123dd34c1a9f8c`，实现仍在本地dirty工作树，未提交或推送。
- 云端独立detached worktree为`/root/autodl-tmp/proj21-chain-native-18dbd2b`；最终clean运行
  checkpoint为`f2886f67ea5d9eb3114136221129d8977d185001`，未改远端`gzy`分支或旧dirty主工作树。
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
7. Ghost证据门控候选已提取为共享production核心、接入公开`chain`模式；canonical workload CLI、
   3 RPS arrival、runner参数和请求级物理prefix reducer已实现。replay calibration继续精确复现
   `+38,304 tokens / +20.440574 pp`，conversation相对LRU为0。
8. 第一Qwen3-4B原生点已证明trace/arrival/geometry同步，但每阶段480 blocks被727-block GPU APC
   吸收，对CPU replacement不具区分力。其diagnostic raw进一步证明30次decision全部回退LRU：
   16次证据不足、14次native batch multi-victim无法累计；后者现已修复并通过聚焦测试。
9. 唯一两层压力点`native-tier-pressure-recall`已物化并运行一次LRU；压力成立但3 RPS arrival/SLO
   无效，因此没有启动chain，不进入Candidate repeat或heldout。
10. 后续只解冻一个同几何加权点`native-tier-weighted-recall`：每阶段固定
    `A A B B A A C C A A D D E E B B`，不改GPU/CPU容量、3 RPS、3904/32、SSD或策略参数。
    两层预审为1,826次pre-recall CPU eviction、480次Ghost recall和30/48 GPU-local请求；旧原生
    TTFT两类proxy约0.300 s/request，仅作云前筛选。聚焦门闭合后只运行一次LRU，arrival/queue无效
    即停止；有效才运行一次chain。该A/B现已完成：两点均有效，但物理连续prefix完全相同，路线按
    Native Fast No-Go终止。
11. 停止后完成最小TierJoint store-time联合planner：默认休眠、无CLI/config、oldest64有界，一次性
    plan走真实vLLM manager→policy.evict闭环；微点baseline连续prefix 0、TierJoint 25，本地Fast Go。
    随后的lookup-stream两层replay因重编号旧GPU eviction keys、伪造连续incoming prefix而判测量无效，
    草稿已删除且不重跑；TierJoint尚无production/native资格。

## 3. 当前Candidate

`ghost-chain-survival-evidence-gated-takeover.v1`保留chain heat、cohort快慢EWMA、64物理块窗口和
有界Ghost；只有已完成事务的成功Ghost recall / eviction证据达到`1/64`时才接管，否则硬LRU。
abort不发布证据，不读取未来、phase/scenario/tenant或request ID。

8点固定结果：LRU连续prefix `609,984 / 1,557,248`，候选增加`161,760 tokens /
+10.387555 pp`；全部点非负，两个Agent点为正，fallback为0。calibration外部逻辑净代理相对
LRU增加`2.119182 s`，decision P95比`1.076046x`。该逻辑结论仍成立。第一原生点LRU与chain物理
连续prefix都为`168,160 / 187,392 tokens`（89.737022%），但raw证明chain从未takeover，且每阶段
480-block活跃prefix被727-block GPU APC吸收，因此不能作为算法Native No-Go。修复native batch
multi-victim后，五prefix两层压力点的LRU连续prefix降到`40,688 / 187,392 tokens`，证明压力真实；
但3 RPS下request throughput仅`1.850911 RPS`、SLO success `8.333333%`，arrival重放无效，故chain
按停止条件未运行。当前没有有效原生A/B收益结论。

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
- 本轮云端根：`/root/autodl-tmp/ghost-chain-native-fast-18dbd2b-20260806/`。有效A/B目录为
  `lru-r3`和`chain-r3`；其余目录是dirty门禁、旧物理字段桥、旧chain白名单或GPU-local stage失败，
  保留为失败证据但不计入A/B。
- 两层压力固定点根：`/root/autodl-tmp/ghost-chain-native-tier-pressure-f2886f6-20260806/`。workload
  为`native-tier-pressure-recall`；`lru`是启动前CLI参数失败，`lru-r2`为48/0完成但arrival/SLO无效的
  last useful failure；没有chain目录。runner/server均已退出，GPU空闲。
- 锁定环境：RTX 4090 24 GiB、Qwen3-4B revision `1cfa9a...f60c`、48×3904 input/32 output、
  3 RPS、1 GiB CPU、SSD 0、store all、MLT off、727 GPU KV blocks。

## 5. 下一入口

SSD-backed staging已经完成并取得原生正收益，不追加rate、capacity、seed或参数微调。提交与合并后，
下一条结构路线直接进入vLLM GPU APC：增加最小victim/admission hook，使SAVER能够在GPU eviction前
表达keep/demote/drop，并把实际selected→applied结果回传现有三级迁移层。先固定同一个主指标与固定点，
不再恢复旧Ghost/TierJoint公式迭代。

## 6. 恢复顺序

1. 本地`AGENTS.md`或`CLAUDE.md`；
2. [`docs/current-status.md`](../../docs/current-status.md)；
3. `git status`、HEAD、分支和实际工件；
4. 受影响源码、测试及直接合同；
5. 本交接引用的最新analysis/progress。

不得因对话压缩、分支合并或候选commit变化重复同输入LRU及已闭合重型测试。
