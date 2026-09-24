# 设计：在线策略与三级 KV 数据面

SAVER的算法特色是Regret2：针对不断变化的复用形态，在LRU与reuse-prefix之间在线调整选择。
GPU/CPU/SSD三级存储提供跨请求保留空间。last-copy、promotion和完整块事务负责将选择落实为可恢复的数据移动。
当前结果证明整套系统的业务收益，尚未单独隔离Regret2相对同数据面LRU的贡献。

## 在线学习

正式 `saver` arm固定 `policy=regret2`、专家 `lru/reuse_prefix`；内部保留LRU用于基线与聚焦测试。
历史Ghost-evidence chain引擎已移除。策略不读取未来、场景或租户标签，也不解析prompt语义。

输入是当前可见的不透明内容键、完整KV group、逻辑前缀位置、访问统计、LRU顺序、驻留状态与恢复成本。
GPU只能在vLLM提供的最旧64项候选窗口内选择；CPU/SSD通过增量resident index构造合法完整group。
策略不拥有allocator slot或ref count。

LRU计划保持当前物理层的可逐出顺序。CPU/SSD的reuse-prefix按以下元组升序取候选，直到恰好达到所需释放量：

```text
(reuse_count, request_seen_count, -token_start, last_access_step, lru_event)
```

较少复用、较少请求使用的内容先淘汰；只有前两项相同时，位置更深的内容先淘汰。
这是在线统计与深度排序，不等于对整棵prefix图执行严格闭包求解。GPU使用当前有界窗口内的对应价值排序。
两个计划须完整、合法、释放单位相同且victim不同，才进入专家仲裁；计划相同或没有合法替代时使用基础计划。

### 前缀损失与分层状态

`continuous_prefix_v1`以淘汰后首次需要重算的位置为截断点，计算到本次已观测完整前缀末尾的损失。
相对优势为LRU损失减reuse-prefix损失，前缀差值按scope tokens归一化，恢复成本差值按动作数归一化；各自限制在[-1,1]。
GPU、CPU、SSD分别维护两个优势，收到本tier可信反馈时以15/16衰减更新。

```text
signal = clip(prefix_advantage + 0.2 × cost_advantage, -1, 1)
weights = (exp(-0.5 × signal), exp(0.5 × signal))
```

恢复成本持续作为较小权重的辅助项参与，并非仅在前缀损失相等时参与。
确定性平滑加权轮转将权重转换成选择次数；轮转累积值平局时选择LRU，等权长期运行则两者交替，不能描述为无证据时始终LRU。

### 反馈生命周期

```text
在线观察 → 两个合法计划 → 选择 → manager实际应用
         → exact-applied登记 → 动作请求clean提交
         → 后续物理访问 → 反馈请求clean提交 → 更新本tier优势
```

未应用的选择不登记动作。abort/rollback删除未提交动作；反馈请求失败时重新等待可信访问。
反馈结合事实恢复来源和动作时记录的fallback来源、逻辑世代与位置，避免用未发生的demotion作为已有副本。
`regret2_plan_selected/applied`记录选择和应用，`regret2_clean_feedback`记录提交，quiescent事件的
`regret2_policy.tiers`保存权重、选择次数、`normalized_prefix`和`normalized_recovery_cost`。

`prefix_closure.py`与adapter是保留的可选诊断：记录clean连续请求和各tier就绪状态，分析前驱被逐出后的后继影响。
正式arm设置 `prefix_closure_mode=off`，Regret2反馈与resident排序不依赖启用该诊断。

## 数据流与所有权

```text
vLLM请求调度 → SAVEROffloadingConnector → SAVEROffloadingSpec
                                         ↓
                               CPU primary / tiering manager
                                         ↕
                                    SSD fixed-slot
```

GPU/CPU allocator、ref count、free queue和物理槽由vLLM管理。SAVER通过窄hook返回候选位置，
管理SSD、promotion和逻辑策略状态；不复制scheduler或allocator。逻辑内容直接使用vLLM键，不从物理block ID构造身份。

GPU产生的KV先store到 `SharedOffloadRegion` CPU primary，再由deferred backing写入SSD。
SSD采用run-scoped固定槽slab，槽包含原生key、group、payload length与CRC32，完整写入后发布。
线上仅有 `IdentityCodec(identity-v1)`，字节页不代表量化。

恢复链为：`SSD → bounded staging → CPU primary → vLLM GPU load`。
读完并校验所有stripe后提交CPU；CPU ready以后才能参与GPU load。只有load完成回调才发布
`external_gpu_load_completed`，事件保留逻辑位置、完整group和CPU/SSD来源。

promotion按完整前缀预留CPU，相同内容共享flight；owner、队列、pending bytes与staging有资源上限。
没有资源或等待无进展时回退重算。取消不提前复用仍被I/O持有的slot。
last-copy放置优先保护唯一可恢复副本，必要时通过source-slot exchange交换来源槽；允许丢弃的路径显式回到重算。
这些机制服务于迁移和恢复，不作为独立学习算法介绍。

## 请求级能力

正式业务arm使用轻量单victim `preemption`：在可释放足够块的请求中优先选择已完成计算少的请求。
`preemption_set`保留集合规划和CPU-backed前缀支持，属于独立抢占专项。
active-KV为单个超大请求保留scratch并流式使用外部KV；业务矩阵关闭它，单请求容量使用独立trace和输出资格。

## 模块边界

- `saver/engine`：Regret2、resident候选与可选prefix诊断；不移动payload。
- `integration/vllm/offloading`：connector/spec装配、策略适配、manager、SSD、I/O与物理遥测。
- `integration/vllm/preemption.py`：请求抢占选择及应用结果记录。
- `runtime`：输入、四系统配置、原生回放、输出探针和指标重算。

正式系统、场景与指标见[业务负载](business-workloads.md)，环境与工件见[复现](reproduction.md)。
