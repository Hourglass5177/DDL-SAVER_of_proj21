# 策略接口

公开模式只有 `lru` 与 `chain`。

策略输入只包含当前可见事实：vLLM 不透明内容键、完整 KV group、逻辑 prefix 位置、LRU 顺序、
ref/protected 状态、tier residency、真实 store/load 成本和缓存压力。未观测值为 `None`。

CPU/SSD策略输出是有序的完整 group 动作：

- `keep`：保留当前 tier；
- `demote`：CPU→SSD；
- `drop`：允许重算；
- `promote`：已有完整 backing 时请求提升。

allocator 和 manager 执行动作。只有候选已从policy map移除后才改变策略状态：未应用的选择不登记 eviction；
完整 ready/load 后才反馈 recall；clean request finish 提交事务，abort/rollback 丢弃。

当前vLLM CPU allocator随后把该`BlockStatus`追加到free list；这条追加路径不失败。上述闭环描述的是策略
所有权边界，不把它夸大为独立的物理allocator成功回执。

`chain` 在CPU replacement只检查最旧 64 个物理候选，先合并完整 group，再对逻辑 content 评分。候选窗口不足以完整
释放容量时使用现有 LRU 结果且不训练。低压力或证据不足时也保持硬 LRU。

策略不得使用 phase、scenario、tenant、未来访问、物理 slot ID 或 resident 全表扫描；不得直接修改
payload、SSD catalog、ref count 或异步任务状态。

GPU APC admission/victim patch 不属于当前公开策略动作面：production connector 默认不注册 hook，
GPU replacement 使用 vLLM 原生 LRU。历史研究事件只作诊断，不能冒充 active `keep/demote/drop`。
