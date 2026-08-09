# DDL-SAVER 当前状态

> 2026-08-09。这里只保存恢复当前工作所需的事实；完整根因、历史候选与原生证据见
> [GPU APC性能回退审计与修复计划](gpu-apc-performance-recovery.md)。

## 已完成且不重做

- canonical suite已恢复十个互补点，正式场景直接验证parent/branch/growing、phase barrier、真实token
  LCP、arrival、model route和GPU/CPU/SSD geometry。旧平坦重复trace、单层replay与旧逻辑正收益只作
  历史诊断。
- CPU primary、SSD完整块发布、promotion shared flight、并发/bytes上限、CRC32、fallback和物理prefix
  reducer保持有效。正命中只来自GPU-local或完整payload真实完成GPU load的CPU/SSD事件。
- production GPU APC hook保持`None`，replacement使用vLLM原生LRU。custom victim/admission、
  pre-forward demote及CPU/SSD placement候选均已由原生Fast证伪并退役。
- 固定率INT4与SSD-exclusive CPU staging均已严格No-Go并退役；不得恢复或扫描bit width、dtype、
  backend、release比例、水位、rate、seed或capacity。
- 通用测量修复保留：动态真实source输出target、实际physical/logical页字节geometry、现有工件
  capacity assessor；isolation现在核对真实来源、成功状态和相同token边界，不再把串行CPU重放当作
  SSD证据。

## 最新原生结论

只读baseline `/root/autodl-tmp/native-fp8-capacity-fast-76d5dd4` 与阶段M候选
`/root/autodl-tmp/ssd-exclusive-staging-fast-0fbb25c` 均为Qwen3-4B、60请求、3 RPS、
`max_model_len=2048`、FP8/Triton、GPU/CPU/SSD=`160/372/434`且60/60成功。

| 指标 | native FP8 | exclusive staging | 结论 |
|---|---:|---:|---|
| score连续prefix | 16,544 / 38,384 | 14,192 / 38,384 | -2,352 tokens |
| request throughput | 2.527859 RPS | 2.510998 RPS | -0.6670% |
| token throughput | 4,287.250 tok/s | 4,258.653 tok/s | -0.6670% |
| promotion fallback | 2 | 4 | 两边均为CPU staging不足 |
| SSD load | 2 jobs / 134 blocks | 4 jobs / 202 blocks | 数据面压力增加 |

候选3次释放168块、7次write-around 541块，动作与SSD→GPU key闭包均真实有效；它仍让0028丢752
prefix tokens、0034丢1,600，并使live SSD target 0025输出与GPU reference不一致。根因是SSD promotion
仍需CPU resident allocation：释放可用CPU副本后，后续CPU hit变成pending SSD promotion，压力下以
`request_finished`取消或`cpu_allocation_unavailable` fallback。该结构严格No-Go，不是trace或动作未生效。

失败实现、公开CLI、专用assessor和vLLM `release_ready_blocks`补丁已退役；云端安装态vLLM也已恢复。
阶段M没有制造输出错误：旧FP8 baseline的同一SSD target已经生成相同错误文本。

独立源码审计定位出更早的P0：vLLM offload worker为FP8 per-token/head raw页注册DMA ref时错误使用
`real_page_size_bytes`。每层每块只复制32,768/33,792 bytes，Qwen3-4B的36层每个逻辑块少搬36,864
bytes；缺失的是各层raw页尾部的value/scale混合字节，总量恰等于scale预算。SSD的key/size/CRC、
active ref和完整发布均闭合，它保存的是已被GPU→CPU截断的CPU snapshot，不是SSD slot复用或阶段M
release造成的stale payload。

## 当前唯一任务

独立收口一次FP8 KV压缩实验：修复共享的GPU↔CPU完整页DMA，并先闭合真实SSD promotion输出正确性。
最小补丁只在
`OffloadingConnectorWorker`为per-token/head量化使用完整`page_size_bytes`；其它dtype和SAVER
manager/SSD/allocator/scheduler不变。该实验只回答“压缩是否明显有益”，不得计为策略收益。

压缩资格闭合前，策略authority仍是BF16 identity：
`/root/autodl-tmp/ssd-int4-capacity-fast-3e6b7b5/comparison/capacity/lru/1200/attempt-1`。若FP8正确且
综合收益明显，修复后的FP8 LRU将成为后续策略共同baseline，压缩更改继续保留；LRU与候选必须使用
相同FP8、物理页、模型/trace/arrival、GPU/CPU/SSD字节预算和160/372/434 geometry。若FP8失败才回到
BF16。两种情况下都不得把表示压缩带来的额外槽位计作GPU APC或keep/demote/drop策略收益。

## 本轮书面 Go

聚焦测试通过并确认锁定patch可应用后，允许一次修复后的阶段L原生LRU运行：Qwen3-4B、现有1200
block canonical trace、60请求、3 RPS、`max_model_len=2048`、GPU/CPU/SSD=`160/372/434`、LRU、
`fp8_per_token_head + TRITON_ATTN`。这是明确根因修复后的唯一验证，不是重跑阶段M。

- baseline：正确BF16 identity工件；旧截断FP8工件仅作修复前诊断对照，均不重跑。
- 主指标：`recall+rerecall`连续物理prefix严格高于BF16的4,896/38,384。
- guardrail：60/60；request 0025实际来自`ssd_promotion`且同boundary输出一致；页字节1,216,512；
  request与token throughput均不低于BF16的95%。
- 停止：任一正确性失败立即停止；性能按实报告，不扫dtype、backend、rate、seed或capacity。

压缩线路到该LRU固定点即结束，不在该线路运行chain。通过后立即把FP8固化为三级迁移的共同数据面，
再用同FP8 LRU与候选比较策略增量；失败则退回BF16共同数据面。

## 下一步

1. 完成本地补丁、元数据测试和受影响测试。
2. 提交并同步云端clean工作树，应用锁定vLLM worker hunk后运行上述唯一固定点。
3. 按正确性、physical prefix、吞吐顺序收口压缩线路，并以通过后的FP8或失败后的BF16登记三级迁移
   单变量冲刺。

## 停止条件

- 不得重跑阶段M、恢复exclusive release/write-around或改成比例/水位微调。
- 修复后的FP8若不能真实完成完整payload GPU load或同boundary输出不一致，立即停止压缩线路。
- 原生Fast若prefix或吞吐guardrail失败，按实No-Go；只允许明确同义实现错误修一次，不追加矩阵。
- 后续策略A/B必须同dtype、同页大小和同geometry；不复制scheduler/allocator，不直接改GPU ref count。
