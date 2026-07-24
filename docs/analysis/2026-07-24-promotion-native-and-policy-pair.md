# Promotion原生复验与在线策略/LRU配对

日期：2026-07-24

## 1. 目的与证据边界

本轮只回答两个问题：

1. 提交`a30b155`对promotion reserve前固定约30秒等待的结构性修复，能否在原失败trace、
   相同资源和压力配置下通过原生Linux复验。
2. 在不改变SAVER数据面的前提下，在线策略与受控LRU能否用同一锁定trace完成严格配对，
   并如实记录策略活动、延迟和系统开销。

本轮没有执行RPS边界搜索、容量边界、跨connector矩阵或完整消融。策略配对由runner明确
标记`performance_claim_eligible=false`，其数值只能用于连通性、合同和后续实验设计诊断，
不能作为比赛性能或“在线策略优于LRU”的结论。

## 2. 运行身份与工件

原生Linux运行使用当次实际探测到的单GPU环境、约90 GiB有效内存和XFS工件盘；具体GPU、
驱动、CUDA、CPU、cgroup、文件系统、Python、PyTorch、vLLM、LMCache和模型身份均保存在
工件的`environment.txt`及各point环境文件中，不能外推为后续固定配置。

| 项目 | 值 |
|---|---|
| promotion修复复验提交 | `7b2dcd3804bb0b796c3706af52d0b40865e080c3`，包含`a30b155` |
| 配对runner提交 | `c0c57cecb258e56d646e275c235133315e4af5ac` |
| trace SHA256 | `b7fad1ee1d5989ce0394183b6a701fda6b3f5d9cdce64a22ddd3411c84b0314b` |
| trace合同 | 锁定v2 `low_pressure`，480请求 |
| 外层工件目录 | `/root/autodl-tmp/proj21-evidence/promotion-rerun-7b2dcd3-20260724-144316/` |
| 外层manifest文件SHA256 | `3c8c7fb194ae88036de9a541614548f9fd14a98b2d06c5898f860359f57628a6` |

外层manifest共47项并通过`sha256sum -c`。两个运行均在detached clean worktree执行；云端
原仓库的未知未提交内容没有被覆盖、stash、reset或删除。运行结束后没有本轮残留服务，
shared mmap和run-scoped SSD payload均由runner按归属清理。

## 3. 30秒问题的同场景复验

复验保持原失败点的480请求、1 RPS、最大并发16、2048上下文、32输出token、GPU利用率
0.4、CPU池0.25 GiB、SSD池4 GiB、最大owner 2和run持久性。新增队列合同为1秒硬上限、
安全因子2和最多64个waiter；原30秒参数只保留为reserve后的active-I/O无进展watchdog。

| 检查 | 结果 |
|---|---:|
| 完成/失败请求 | 480 / 0 |
| exact arrival replay | 通过 |
| 最大dispatch lag | 2.392 ms，门限250 ms |
| 总体SLO成功率 | 1.0 |
| demote / promote | 342 / 561 |
| physical external-hit tokens | 9680 |
| SSD→GPU completed tokens | 8976 |
| SSD load count / error | 605 / 0 |
| promotion queue mean / p95 / p99 / max | 0.732 / 1.198 / 1.901 / 1.996 ms |
| reserve前fail-open | 3，均为`resource_wait_cost_unavailable` |
| reserve后I/O stall fallback | 0 |
| duplicate terminal event | 0 |
| plan reserved / released | 57 / 57 |

全部phase的TTFT p95低于231 ms。与旧提交同trace下约30.004秒queue p95、13次固定30秒
fallback和最大8.34秒dispatch lag相比，新的reserve前等待不再被30秒watchdog支配。
fail-open保留正确性和物理外部恢复，且没有通过关闭SSD、降低到不触发promotion或放宽
arrival门禁取得通过。

因此，**该30秒结构性缺陷已在原复现场景闭合**。这一结论只覆盖当前单模型、单GPU、
当前资源合同；不能外推到多GPU/TP/PP、真实crash或正式goodput边界。

## 4. 配对runner合同

提交`c0c57ce`新增`--saver-policy-pair`。它只允许与
`--connectivity-only --phase throughput --modes saver-offload`组合，顺序执行两个隔离点：

- `saver`：在线策略；
- `lru`：`no_ghost_ftrl`消融映射到`policy_mode=lru`。

两点共享同一SAVER OffloadingSpec、CPU/SSD数据面、trace、资源、到达过程和SLO；只允许
策略selector不同。runner冻结并核对pair合同、实际point/command策略身份、clean且相同
commit、隔离目录和非性能声明。第一个点失败时第二个点仍执行并保留证据。顶层schema为
`saver.saver-policy-pair-connectivity.v1`，嵌套运行schema为
`saver.saver-policy-pair-connectivity-run.v1`，避免消费者混淆。

该connectivity入口的`passed`不以SLO、物理恢复或LRU零学习事件为硬门禁。本轮报告中的
SLO 1.0、两点物理恢复和LRU零学习事件来自对实际工件的额外审计；正式性能配对必须继续
把这些条件作为资格检查，不能仅继承connectivity布尔值。

本地完整`tests/test_saver`为`720 passed`；云端同提交完整集合也为
`720 passed in 29.45s`。

## 5. 在线策略与LRU结果

两个点均为480/480完成、零请求错误、SLO成功率1.0、exact arrival与请求身份通过，
commit为`c0c57ce`且`dirty=false`。pair合同SHA256为
`f635e61f6e15587bd9e80dc66384544c0e7b8db045baa3e360531c38d05cba08`，
全部配对检查通过。

| 指标 | 在线策略 | LRU |
|---|---:|---:|
| request goodput | 0.99855 req/s | 0.99864 req/s |
| 最大dispatch lag | 2.550 ms | 2.452 ms |
| demote / promote | 342 / 561 | 342 / 561 |
| physical external-hit tokens | 9680 | 9680 |
| SSD→GPU completed tokens | 8976 | 8976 |
| Ghost hit / 在线权重更新 | 281 / 281 | 0 / 0 |
| promotion queue p95 | 1.908 ms | 1.329 ms |
| CPU core-seconds/request | 0.8804 | 0.8597 |
| physical movement/request | 23.91 MB | 23.66 MB |
| movement amplification | 8.041 | 7.957 |
| peak RSS | 4133 MiB | 4205 MiB |
| GPU memory peak | 10146 MiB | 10146 MiB |

在线策略的phase权重更新为`learn=141`、`shift=2`、`adapt=78`、`recall=60`，证明在线反馈
链真实活动；LRU对应计数为0。两者的物理迁移与命中总量却完全相同，总体SLO和goodput也
基本相同。在线策略在cold阶段部分尾延迟较低，但learn/shift/adapt/recall多数延迟和CPU、
迁移开销略高。单次固定顺序、低压力、非性能run不能把这些差值解释为稳定回归或收益。

## 6. 决策

1. promotion的30秒固定等待问题完成同场景原生闭环，C8不再被该错误阻塞。
2. 在线策略/LRU的同数据面配对入口和证据合同已经可用。
3. 当前低压力trace没有让两种策略形成不同的物理淘汰/恢复结果，因而不能证明在线学习
   优于LRU；继续重复该点信息价值很低。
4. 正式性能准入仍为No-Go：下一步先改进开发trace的场景机制和受控缓存压力，使策略选择
   确实可能分叉，再做少量压力校准。通过后才运行带重复、顺序平衡和SLO边界的正式配对。
5. 最终跨connector矩阵、四项指标、容量边界和完整消融继续冻结，不能用本报告数字替代。

## 7. 下一步最小工作

1. 将六类场景从同构A→B→A模板扩展为场景特有的可解释复用机制，包括RAG热文档迁移、
   多轮会话回访、Agent工具分支、代码仓库层级扫描、多租户干扰和冷热集合切换。
2. 在开发trace中增加足以触发选择差异、但不靠极端小池或无收益SSD I/O制造优势的受控
   working-set压力；同时保留低压力guardrail。
3. 补齐请求/phase可归属的物理命中、淘汰和重算反馈；不可归属字段继续写`N/A`。
4. 只跑少量校准点确认在线策略与LRU出现可解释的动作和物理结果差异；若仍完全相同，
   返回策略/trace设计，不启动正式矩阵。
5. 校准通过后，使用相同trace、资源、SLO和数据面执行顺序平衡、多seed的正式配对，
   同时报告命中、延迟、goodput和CPU/RSS/GPU/SSD开销。
