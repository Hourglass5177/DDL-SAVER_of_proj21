# 设计

## 所有权

vLLM 拥有 GPU 与 CPU allocator、ref count、free queue、物理槽和真实 load/store。SAVER 不复制
这些状态，只在两个活跃边界参与：

1. CPU replacement 时选择完整 KV group，并把可复用块写入 run-scoped SSD；
2. CPU/SSD lookup 命中时预留完整 prefix，再由 vLLM 完成 GPU load。

GPU APC 在 `lru` 保持 vLLM 原生 LRU；`regret2_two` 通过仓库保留的
admission/victim 窄 patch 注册动作 hook。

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

正式 arm 只有 `lru`、`regret2_two`。旧 `chain`、offline replay 与 competition runner
已废弃并从活跃实现删除；需要追溯时只查 Git 历史，不作为当前运行入口。

- `lru`：按 vLLM 的可逐出顺序选择，作为公平基线。
- `last-copy`：三级放置的确定性基础规则。SSD replacement 先保留唯一的下层副本，promotion需要换槽时
  先完成现有source-slot事务；这些已经有确定答案的位置不交给学习器改写。
- `regret2_two`：在每个 tier 让 LRU 与 reuse-recency 专家竞争，只评价完整、释放单位相同且可立即终结的计划。
  当前代码使用事务性 cost-aware feedback-v2：exact applied 后即可观察其他请求的完整 access，动作与反馈请求分别
  clean/abort；chosen 使用事实恢复成本，未选计划使用动作时 fallback counterfactual。

策略不扫描allocator resident全集，不修改ref count，不读取未来、phase或tenant标签；request identity只用于
把同一请求内的选择、实际应用和clean反馈闭合。

### 当前正式组合

当前组合是 `last-copy deterministic base -> per-tier Regret2 residual learning`：确定性规则先保护最后副本并完成
source-slot 事务；两个 Regret2 arm 在 GPU/CPU/SSD 只选择完整、可立即终结且释放单位相同的计划。增量 resident
index 保存逻辑 group 与 tier 优先级，不拥有物理 slot；选择必须闭合到实际应用 group，随后由反馈。普通 promotion
的安全受害组可由全局 resident index 选择，但 last-copy 丢失不属于普通专家动作。

实验性的 `expected_recovery_cost` 实现不属于正式 registry arm。跨请求工作集边界与 active-KV 的
单请求边界仍须分开报告，不能相乘。

## Streaming（单请求容量扩展）

Streaming 只是一条按需的 single-request KV capacity extension 路径。全局配置默认关闭，可由 native runner 的
`--enable-streaming` 显式开启；该开关仅表示允许使用，新请求仍默认走原生 vLLM。Scheduler 准备接纳 waiting
request 时，只有 `active_request_count == 1` 且
`ceil((prompt_tokens + max_tokens) / block_tokens)` 严格大于未预留 staging 时的完整 GPU KV block 容量，才为该
请求启用 Streaming。容量内请求以及已有其他 running request 的情况均不启用。

启用后才预留固定 GPU staging blocks；历史完整 KV 保存在 CPU，attention 每层按 chunk 将历史 KV 搬入 staging，
并以分段归并保证完整历史参与计算。Streaming 请求独占当步 token budget，其他请求保持 waiting，直到它结束并归还
staging blocks。其目标是让 GPU KV 单独容纳不了的超长请求可以完成，不承诺比纯 GPU attention 更快；上下文越长，
每个 decode token 的 CPU→GPU 重读和 PCIe 开销越大。

## GPU hook（模式有界）

vLLM 补丁只增加窄接口，不替换 scheduler/cache manager。free queue 先保证候选可逐出；研究 hook 收到
最旧 64 项内的不透明 key、临时窗口位置和容量需求，返回 admission mask 或 victim 窗口位置，随后
接收实际 admitted/bypassed keys 与 applied victims。默认无注册 hook、单次申请超过 64 blocks 或
无法在窗口内完整释放时保持 vLLM 原行为。首版只为单一 KV group 注册 hook；hybrid 模型仍走原生路径。

`lru` connector 传入 `None`；`regret2_two` 传入有界 adapter，GPU 已计算的完整块仍由原生
APC 分配和释放。

实验性的 ERC online 模式在 risk budget 为正时只能在该 ≤64 窗口内做 bounded greedy swap。它不扫描全局
resident index、不缓存 scheduler legality，只接纳已有完整 CPU primary 的候选。duplicate-first 先固定
last-copy 分区和配额；每个分区及合并结果都独立复核 risk budget，实验计划还必须 strict-new 且 expected
loss 严格优于两个基线。它不属于正式 arm；任何映射、不完整组、source maturity、成本或 exact-applied
失败都退回两专家/native 路径。

## 指标

原生 runner 记录 request/output/total-token throughput、goodput、TTFT/E2E、系统资源和 raw tier
events，并封存必需的 `resource-samples.jsonl`。scorecard 从输入 requests、输出 requests、formal events
和 resource samples 重算 throughput、physical、external latency 与 resources。连续 prefix reducer 合并
GPU-local APC 与真实完成的 CPU/SSD→GPU load，并在首个缺口停止；scatter hit 单独报告。没有物理完成事件时不能
从 catalog、策略或文件数量推断命中。
