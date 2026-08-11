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

在线学习策略与GPU接口的结构改革背景、评价维度和后续路线集中记录在
[在线学习策略现状与GPU接口结构改革备忘录](online-learning-gpu-interface-reform.md)。该备忘录保留讨论原文；
实际启用的候选、固定点和停止条件仍以[current-status](current-status.md)为准。

- `lru`：按 vLLM 的可逐出顺序选择，作为公平基线。
- `last-copy`：三级放置的确定性基础规则。SSD replacement 先保留唯一的下层副本，promotion需要换槽时
  先完成现有source-slot事务；这些已经有确定答案的位置不交给学习器改写。
- `chain`：只处理last-copy没有确定答案的剩余admission/victim/keep-demote-drop空间。CPU候选只看最旧
  64个物理项，按完整KV group合并后对逻辑内容评分；真实selected→applied后才登记逐出，真实recall
  后才形成反馈；request clean finish提交，abort丢弃。学习器不能反转last-copy intentional skip或未完成
  的迁移事务。

策略不扫描 resident 全集，不修改 ref count，不读取未来、phase、tenant 或 request identity。

### 冻结的生产组合

策略层当前冻结为`last-copy deterministic base -> chain residual learning`：确定性规则先保护最后副本并完成
source-slot事务，chain只在ordinary CPU的完整、安全候选中使用真实selected→applied与后续clean recall反馈。
GPU APC继续使用vLLM原生LRU。该边界保留在线学习对增长、复访和热点迁移的适应性，又不允许学习器推翻已经
验证有效的三级放置动作。

原生证据分开解释：tier-growing两次复现证明chain在recurrent高压增长流量中增加物理连续prefix且吞吐基本
不退化；agent branching验证独立工具噪声与sibling retry下不增加prefix但吞吐、延迟和资源不退化；pairwise
容量与active-KV有效上下文属于数据层能力，不能与chain增量相乘。新的策略研究只有发现此前不可达的终态安全
动作空间，且在独立场景预先证明反馈先于压力与评分访问时才重开；不再用新权重、阈值或同一victim集合排序公式
继续微调。

## GPU hook（默认休眠）

vLLM 补丁只增加窄接口，不替换 scheduler/cache manager。free queue 先保证候选可逐出；研究 hook 收到
最旧 64 项内的不透明 key、临时窗口位置和容量需求，返回 admission mask 或 victim 窗口位置，随后
接收实际 admitted/bypassed keys 与 applied victims。默认无注册 hook、单次申请超过 64 blocks 或
无法在窗口内完整释放时保持 vLLM 原行为。首版只为单一 KV group 注册 hook；hybrid 模型仍走原生路径。

当前 connector 始终传入 `None`，GPU 已计算的完整块按原生 APC 处理。历史 Fast 已证明把 CPU frontier
用于 GPU admission、重排 native victim 或同步 demote 都会降低 prefix 或吞吐；只有新的结构证据和
`current-status`书面 Go 才允许重新绑定该插桩。

## 指标

原生 runner 记录 request/output/total-token throughput、goodput、TTFT/E2E、系统资源和 raw tier
events。连续 prefix reducer 合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，并在首个缺口停止；
scatter hit 单独报告。没有物理完成事件时不能从 catalog、策略或文件数量推断命中。
