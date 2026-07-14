# 策略数据合同阶段

## 阶段结论

本阶段把 `saver-offload` 中原先分散的 admission、CPU replacement、SSD load/store 和 Ghost/FTRL 状态收敛到 scheduler 侧单一 `SAVERPolicyCoordinator`。策略层现在通过 `PolicySignals` / `SAVERDecision` 请求动作，数据层继续独占 vLLM ref count、完整块 payload、SSD 原子发布和物理指标。

真实接入的信号包括 canonical key/position、访问与复用、recency、request complete、active/shared/dependency、CPU ref/residency/pressure、SSD residency/backing/pressure/pending jobs 和 load latency。未知的 APC/recompute cost 保持 `None`，不再以 0 冒充测量值。此前结构性为零的 complete 维已经接入 request-finished 生命周期；lookup miss 不再产生正反馈。

store decision 能真实控制 CPU admission 和 SSD backing，load decision 能拒绝本次 SSD promotion；CPU 驱逐只从 ref count 为 0 且未受保护的候选中选择。物理逐出保存当次维度贡献，之后真实 ready 的 ghost hit 会消费一次归因事件并更新分位置组权重。异常 action、抛错和非法候选集合保持 fail-safe/LRU fallback。

run-scoped 指标新增策略 decision/reason/backing、feedback、weight update、fallback 和 feature availability 汇总，并进入 benchmark 的 `saver` 结果段。SSD 事件区分物理 completed、existing、policy-skipped 三类 key。

## 验证与边界

提交前本地运行 `python -m pytest tests/test_saver -q`，结果为 232 项通过。新增契约测试覆盖真实位置/共享/完成/ref信号、scheduler recency时钟、未知成本、miss不训练、Ghost权重更新、异常决策fallback、SSD backing跳过和load拒绝，以及发布后故障reconcile和load取消不部分写入。

clean提交`847745d`的WSL smoke完成4/4 exact、109个GPU->CPU完整块和54个SSD物理发布。随后clean原生提交`60426bc`完成`auto` MLT strict三级闭环：17/17 exact、202个GPU->CPU、8个CPU->GPU、202/8个SSD demote/promote、128 external tokens，双向effective engine均为MLT。

同提交的`multi_round`完成84/84 exact、2132次物理驱逐、712次Ghost命中和712次FTRL更新；access/reuse/complete/recency/dependency/tier信号均有非零原生样本，策略fallback为0。shared仍因顺序workload为0，ref为0是合法驱逐候选前置条件，APC/recompute保持unavailable。三种SSD故障hook也在原生服务中完成定点验证，详见`docs/analysis/2026-07-14-native-policy-and-fault-gates.md`。

这证明单卡Qwen3-4B/BF16下的接口、物理动作和在线反馈合同，不证明策略或MLT性能收益。正式LRU/ARC/GDSF/策略收益消融仍需先补并发共享与成本信号，再在关闭功能验证配置后执行重复矩阵。

完整接口见 `docs/policy-contract.md`。
