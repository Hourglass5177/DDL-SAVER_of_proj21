# 设计

## 所有权

vLLM 拥有 GPU 与 CPU allocator、ref count、free queue、物理槽和真实 load/store。SAVER 不复制
这些状态，只在三个边界参与：

1. GPU APC 准入或需要 victim 时，返回完整 KV group 的 `keep / demote / drop` 建议；
2. vLLM 实际应用动作后，把 applied victims 回传给策略；
3. CPU replacement 时，把可复用块写入 run-scoped SSD，或从 SSD 提升到 CPU/GPU。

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
- `chain`：Evidence-Gated Chain Survival 与 second-touch exchange。候选只看最旧 64 个物理项，
  按完整 KV group 合并后对逻辑内容评分；真实 selected→applied 后才登记逐出，真实 recall 后才
  形成反馈；request clean finish 提交，abort 丢弃。

策略不扫描 resident 全集，不修改 ref count，不读取未来、phase、tenant 或 request identity。

## GPU hook

vLLM 补丁只增加窄接口，不替换 scheduler/cache manager。free queue 先保证候选可逐出；hook 只收到
最旧 64 项内的不透明 key、临时窗口位置和容量需求，返回 admission mask 或 victim 窗口位置，随后
接收实际 admitted/bypassed keys 与 applied victims。默认无注册 hook、单次申请超过 64 blocks 或
无法在窗口内完整释放时保持 vLLM 原行为。首版只为单一 KV group 注册 hook；hybrid 模型仍走原生路径。

SAVER adapter 让 GPU 与 CPU replacement 共享 chain coordinator，但两层 admission 分离：GPU 已计算
的完整块全部进入 APC，CPU 继续使用 second-touch frontier 控制 staging；chain 只在 GPU 真正需要
replacement 时选择 victim。首轮 Fast 已证明把 CPU frontier 原样用于 GPU 会过早绕过热前缀。

## 指标

原生 runner 记录 request/output/total-token throughput、goodput、TTFT/E2E、系统资源和 raw tier
events。连续 prefix reducer 合并 GPU-local APC 与真实完成的 CPU/SSD→GPU load，并在首个缺口停止；
scatter hit 单独报告。没有物理完成事件时不能从 catalog、策略或文件数量推断命中。
