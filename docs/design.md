# 设计

## 所有权

vLLM 拥有 GPU 与 CPU allocator、ref count、free queue、物理槽和真实 load/store。SAVER 不复制
这些状态，只在两个活跃边界参与：

1. CPU replacement 时选择完整 KV group，并把可复用块写入 run-scoped SSD；
2. CPU/SSD lookup 命中时预留完整 prefix，再由 vLLM 完成 GPU load。

GPU APC 当前保持 vLLM 原生 LRU。仓库保留的 admission/victim patch 只提供研究插桩，production
connector 默认不注册动作 hook。

逻辑内容键使用 vLLM 已生成的 `OffloadKey`，SAVER 把它当作不透明值，不再派生新键。

## 数据路径

```text
GPU APC --demote--> CPU primary --pressure--> SSD slab
   ^                     ^                       |
   |                     +------ promotion ------+
   +---------------- vLLM GPU load
```

CPU primary 是 `SharedOffloadRegion`。SSD 只支持当前服务内的固定槽 slab：每槽记录原生 key、
group、payload length 和 CRC32。store 以完整批次发布，load 先读入 job staging，全部块校验通过后
一次提交 CPU。正在读取的槽不能复用；pending jobs、bytes 与后台写都有固定上限。

promotion 只保留实际需要的机制：CPU-ready 块直接 pin；SSD 缺失块在完整 prefix 可预留时进入
共享 flight；资源不足立即 miss/recompute；最后 consumer 离开时取消尚未完成的 flight。GPU load
完成后发布一次 request-level 物理事件。

## 策略

- `lru`：按 vLLM 的可逐出顺序选择，作为公平基线。
- `chain`：Evidence-Gated Chain Survival 与 CPU second-touch exchange。CPU候选只看最旧 64 个物理项，
  按完整 KV group 合并后对逻辑内容评分；真实 selected→applied 后才登记逐出，真实 recall 后才
  形成反馈；request clean finish 提交，abort 丢弃。

策略不扫描 resident 全集，不修改 ref count，不读取未来、phase、tenant 或 request identity。

## GPU hook（默认休眠）

vLLM 补丁只增加窄接口，不替换 scheduler/cache manager。free queue 先保证候选可逐出；研究 hook 收到
最旧 64 项内的不透明 key、临时窗口位置和容量需求，返回 admission mask 或 victim 窗口位置，随后
接收实际 admitted/bypassed keys 与 applied victims。默认无注册 hook、单次申请超过 64 blocks 或
无法在窗口内完整释放时保持 vLLM 原行为。首版只为单一 KV group 注册 hook；hybrid 模型仍走原生路径。

当前 connector 始终传入 `None`，GPU 已计算的完整块按原生 APC 处理。历史 Fast 已证明把 CPU frontier
用于 GPU admission、重排 native victim 或同步 demote 都会降低 prefix 或吞吐；只有新的结构证据和
`current-status`书面 Go 才允许重新绑定该插桩。

## 请求抢占 hook

KV allocation 失败后的请求级抢占使用单独的纯规划 hook。Scheduler 向 hook 提供只读候选快照，hook
计算覆盖 projected shortfall 的最低重算成本 victim 集合，并只返回本轮应执行的第一个 request ID；
Scheduler 继续拥有当前 step 回滚、`_preempt_request()`、KV block 释放以及
后续恢复。默认 `native` 保持原生选择；实验模式 `min_recompute` 在不跨越 priority 边界的前提下，
根据已分配 block 和剩余生成 token 估算 projected capacity shortfall，用有界动态规划最小化集合的
总丢弃 token、victim 数和超额释放。观测 wrapper 记录候选、规划集合、策略 victim、
Scheduler 最终 victim、原因、延迟和 fallback；该入口不调用 CPU/SSD 驱逐和加载机制。

## 指标

原生 runner 记录 request/output/total-token throughput、goodput、TTFT/E2E、系统资源和 raw tier
events。连续 prefix reducer 合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，并在首个缺口停止；
scatter hit 单独报告。没有物理完成事件时不能从 catalog、策略或文件数量推断命中。
