# 设计

## 所有权

vLLM 拥有 GPU 与 CPU allocator、ref count、free queue、物理槽和真实 load/store。SAVER 不复制
这些状态，只在两个活跃边界参与：

1. CPU replacement 时选择完整 KV group，并把可复用块写入 run-scoped SSD；
2. CPU/SSD lookup 命中时预留完整 prefix，再由 vLLM 完成 GPU load。

GPU APC 在`lru`与`chain`保持 vLLM 原生 LRU；`regret2`通过仓库保留的admission/victim窄patch
注册动作hook。

逻辑内容键使用 vLLM 已生成的 `OffloadKey`，SAVER 把它当作不透明值，不再派生新键。

## 数据路径

```text
GPU APC --independent cached copy
CPU primary --backing/store--> SSD slab
   ^                 ^             |
   |                 +--promotion--+
   +----------- vLLM GPU load
```

CPU primary 是 `SharedOffloadRegion`。SSD 只支持当前服务内的固定槽 slab：每槽记录原生 key、
group、payload length 和 CRC32。store 以完整批次发布，load 先读入 job staging，全部块校验通过后
一次提交 CPU。正在读取的槽不能复用；pending jobs、bytes 与后台写都有固定上限。

promotion 只保留实际需要的机制：CPU-ready 块直接 pin；SSD 缺失块在完整 prefix 可预留时进入
共享 flight；资源不足立即 miss/recompute；最后 consumer 离开时取消尚未完成的 flight。GPU load
完成后发布一次 request-level 物理事件。

Regret2 的普通 CPU promotion 会先查询全局增量 resident index，且只接受完整、即时合法、
`can_evict_without_backing` 的安全组；全局安全计划不存在时才构造 source-slot offer。实验性 destructive
promotion 默认关闭，显式启用时也只允许完整 cold one-shot 组，不能让在线权重直接授权最后副本丢失。

## 策略

稳定接口以[策略合同](policy-contract.md)为准；实际启用的候选、固定点和停止条件以
[current-status](current-status.md)为准。失败方案与阶段性路线只保留在 Git 历史中。

- `lru`：按 vLLM 的可逐出顺序选择，作为公平基线。
- `last-copy`：三级放置的确定性基础规则。SSD replacement 先保留唯一的下层副本，promotion需要换槽时
  先完成现有source-slot事务；这些已经有确定答案的位置不交给学习器改写。
- `chain`：冻结的历史学习对照，只处理last-copy没有确定答案的剩余CPU动作空间。CPU候选只看最旧
  64个物理项，按完整KV group合并后对逻辑内容评分；policy map完成选中项移除后才登记逐出，真实recall
  后才形成反馈；request clean finish提交，abort丢弃。学习器不能反转last-copy intentional skip或未完成
  的迁移事务。
- `regret2`：在每个tier让LRU与reuse-prefix专家竞争。它只评价完整、释放单位相同且可立即终结的计划。
  当前代码使用事务性 cost-aware feedback-v2：exact applied 后即可观察其他请求的完整 access，动作与反馈请求分别
  clean/abort；chosen 使用事实恢复成本，未选计划使用动作时 fallback counterfactual。
- `expected_recovery_cost`：第三专家按未来复用概率、恢复代价与年龄排序。`shadow` 使用完整事务 ledger 生成
  可审计的 paired loss；`online` 仅在 source maturity 与 deep-tier guard 通过后参与 GPU 有界候选选择，
  并使用已有 physical reuse/seen/age，避免把 shadow 评估成本带入每个在线请求。当前 online 是显式实验模式。

策略不扫描allocator resident全集，不修改ref count，不读取未来、phase或tenant标签；request identity只用于
把同一请求内的选择、实际应用和clean反馈闭合。

### 冻结的生产组合

冻结 v1 性能证据对应`last-copy deterministic base -> per-tier regret2 residual learning`：确定性规则先保护最后副本并完成
source-slot事务；regret2在GPU/CPU/SSD分别让LRU与reuse-prefix专家竞争，只对完整、可立即终结且释放单位相同的
计划学习。增量resident index保存逻辑group与tier优先级，不拥有物理slot。选择必须闭合到实际应用group，随后由
反馈。普通 promotion 的安全受害组可由全局 resident index 选择，但 last-copy 丢失不属于普通专家动作。
feedback-v2 与第三专家均已实现；最新资格和原生结果见 `current-status.md`。

原生证据分开解释：480请求长trace两次证明regret2相对同trace LRU增加约18.2%全trace连续物理prefix，
评分窗口增加约19.3%，吞吐与TTFT guardrail通过；旧chain只作新增学习收益对照。容量搜索得到的跨请求
可复用工作集边界称为“有效上下文扩展倍数”；active-KV 的单个在途请求边界称为“单请求最高有效上下文
扩展倍数”。两类能力不能相乘。heldout、容量搜索和新矩阵仍需`current-status`另行Go。

## GPU hook（模式有界）

vLLM 补丁只增加窄接口，不替换 scheduler/cache manager。free queue 先保证候选可逐出；研究 hook 收到
最旧 64 项内的不透明 key、临时窗口位置和容量需求，返回 admission mask 或 victim 窗口位置，随后
接收实际 admitted/bypassed keys 与 applied victims。默认无注册 hook、单次申请超过 64 blocks 或
无法在窗口内完整释放时保持 vLLM 原行为。首版只为单一 KV group 注册 hook；hybrid 模型仍走原生路径。

`lru`与`chain` connector传入`None`；`regret2`传入有界adapter，GPU已计算的完整块仍由原生APC分配和释放。

三专家 online 且 risk budget 为正时，ERC 只能在该 ≤64 窗口内做 bounded greedy swap。它不扫描全局
resident index、不缓存 scheduler legality，只接纳已有完整 CPU primary 的候选。duplicate-first 先固定
last-copy 分区和配额；每个分区及合并结果都独立复核 risk budget，第三计划还必须 strict-new 且 expected
loss 严格优于两个基线。符合条件也只作为 Regret2 第三臂参与；任何映射、不完整组、source maturity、成本
或 exact-applied 失败都退回两专家/native 路径。

## 指标

原生 runner 记录 request/output/total-token throughput、goodput、TTFT/E2E、系统资源和 raw tier
events。连续 prefix reducer 合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，并在首个缺口停止；
scatter hit 单独报告。没有物理完成事件时不能从 catalog、策略或文件数量推断命中。
