# 策略接口

公开模式只有 `lru` 与 `chain`。

策略输入只包含当前可见事实：vLLM 不透明内容键、完整 KV group、逻辑 prefix 位置、LRU 顺序、
ref/protected 状态、tier residency、真实 store/load 成本和缓存压力。未观测值为 `None`。

CPU/SSD策略输出是有序的完整 group 动作：

- `keep`：保留当前 tier；
- `demote`：CPU→SSD；
- `drop`：允许重算；
- `promote`：已有完整 backing 时请求提升。

allocator 和 manager 执行动作。只有 applied closure 才改变策略状态：未应用的选择不登记 eviction；
完整 ready/load 后才反馈 recall；clean request finish 提交事务，abort/rollback 丢弃。

`chain` 在CPU replacement只检查最旧 64 个物理候选，先合并完整 group，再对逻辑 content 评分。候选窗口不足以完整
释放容量时使用现有 LRU 结果且不训练。低压力或证据不足时也保持硬 LRU。

策略不得使用 phase、scenario、tenant、未来访问、物理 slot ID 或 resident 全表扫描；不得直接修改
payload、SSD catalog、ref count 或异步任务状态。

GPU APC admission/victim patch 不属于当前公开策略动作面：production connector 默认不注册 hook，
GPU replacement 使用 vLLM 原生 LRU。历史研究事件只作诊断，不能冒充 active `keep/demote/drop`。

## 请求级抢占

请求级抢占与上述 block/tier 策略是独立入口。配置
`request_preemption_policy=native|min_recompute`：

- `native`（默认）通过观测 wrapper 保持 vLLM FCFS 队尾或 priority 原生选择；
- `min_recompute` 只读取 running 请求的顺序、优先级、到达时间、已计算/剩余 token、
  已分配物理 block、当前 free blocks 和历史抢占次数。它估算 running set 完成生成前的
  projected capacity shortfall，并在同一 priority 边界内求解覆盖缺口的 victim 集合。
  集合目标依次为最小化丢弃的已计算 token、victim 数量和超额释放 block；不再在无单一
  victim 足够时逐个按 token/projected-relief 贪心选择。

策略规划完整 victim 集合，但 hook 每轮只返回集合中的第一个请求 ID。vLLM 校验选择后负责本轮
token/encoder/spec 状态回滚、请求状态转换和 KV
释放；Connector、CPU/SSD store、promotion 与 GPU load 不受策略控制。策略异常、空结果或非法请求 ID
均回退到原生 victim 选择。每次决策写入 `request_preemption_decision`，包含候选快照、策略选择、
规划集合及其总 token/relief、Scheduler 最终采用的 victim、projected shortfall/relief、选择原因、策略延迟和
回退原因；指标回传不参与 KV 生命周期。
