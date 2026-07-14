# 策略数据合同阶段

## 阶段结论

本阶段把 `saver-offload` 中原先分散的 admission、CPU replacement、SSD load/store 和 Ghost/FTRL 状态收敛到 scheduler 侧单一 `SAVERPolicyCoordinator`。策略层现在通过 `PolicySignals` / `SAVERDecision` 请求动作，数据层继续独占 vLLM ref count、完整块 payload、SSD 原子发布和物理指标。

真实接入的信号包括 canonical key/position、访问与复用、recency、request complete、active/shared/dependency、CPU ref/residency/pressure、SSD residency/backing/pressure/pending jobs 和 load latency。未知的 APC/recompute cost 保持 `None`，不再以 0 冒充测量值。此前结构性为零的 complete 维已经接入 request-finished 生命周期；lookup miss 不再产生正反馈。

store decision 能真实控制 CPU admission 和 SSD backing，load decision 能拒绝本次 SSD promotion；CPU 驱逐只从 ref count 为 0 且未受保护的候选中选择。物理逐出保存当次维度贡献，之后真实 ready 的 ghost hit 会消费一次归因事件并更新分位置组权重。异常 action、抛错和非法候选集合保持 fail-safe/LRU fallback。

run-scoped 指标新增策略 decision/reason/backing、feedback、weight update、fallback 和 feature availability 汇总，并进入 benchmark 的 `saver` 结果段。SSD 事件区分物理 completed、existing、policy-skipped 三类 key。

## 验证与边界

提交前本地运行 `python -m pytest tests/test_saver -q`，结果为 232 项通过。新增契约测试覆盖真实位置/共享/完成/ref信号、scheduler recency时钟、未知成本、miss不训练、Ghost权重更新、异常决策fallback、SSD backing跳过和load拒绝，以及发布后故障reconcile和load取消不部分写入。

clean提交`847745d`在WSL、Qwen3-1.7B、prefix_reuse smoke下完成4/4 exact、109个GPU→CPU完整块和54个SSD物理发布，策略无fallback；`is_complete`和`recency_steps`分别有117/226和120/226次非零采样。该workload没有external recovery，reuse/shared/ghost也未覆盖，只证明真实服务初始化、store/backing动作和特征发布。

这证明接口和局部动作合同，不证明原生服务回归或策略性能收益。下一门禁是在clean原生Linux上运行 off/auto 三级 strict gate 和 `multi_round` 策略功能工件，确认 exact、物理链路、特征非零、decision/feedback/weight事件同时成立。正式 LRU/ARC/策略收益消融仍在系统稳定和成本信号校准之后执行。

完整接口见 `docs/policy-contract.md`。
