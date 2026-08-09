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

独立FP8压缩资格在commit `98b8ece`完成，工件为
`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`。BF16 identity继续只读继承；两者同Qwen3-4B、trace、
60请求、3 RPS、GPU blocks 160和相同CPU/SSD字节预算，均60/60。

| 指标 | BF16 identity | 修复后FP8 LRU | 差值 |
|---|---:|---:|---:|
| 逻辑页字节 | 2,359,296 | 1,216,512 | -48.4375% |
| GPU/CPU/SSD逻辑块 | 160/192/224 | 160/372/434 | 总量576→966 |
| score连续prefix | 4,896/38,384 | 18,672/38,384 | +13,776 / +35.8900 pp |
| 全phase连续prefix | 15,792 | 40,368 | +24,576 |
| request throughput | 2.560047 RPS | 2.596435 RPS | +1.4214% |
| token throughput | 4,341.840 tok/s | 4,403.554 tok/s | +1.4214% |
| promotion fallback | 14 | 0 | -14 |
| TTFT/E2E P95 | 720.449/1,018.145 ms | 640.590/936.255 ms | -11.08%/-8.04% |

request 0025真实完成100块/121,651,200 bytes的SSD load和GPU load，来源为`ssd_promotion`，1,600-token
boundary输出与同server GPU reference一致；页和160/372/434 geometry有效。压缩资格通过，FP8修复
保留并成为后续策略共同数据面。静态逻辑容量上界576→966约1.677倍属于压缩收益，不属于策略收益。
该单点raw吞吐提高1.42%，不能冒充稳健均值；冻结SLO goodput仍未通过，作为次级诊断保留。

阶段M的exclusive release/write-around仍严格No-Go并已退役；它的失败根因仍是SSD promotion必须先占
CPU resident slot。旧截断FP8工件只作P0诊断，不再作为baseline。

## 当前唯一任务

回到三级迁移策略主线。共同baseline固定为上述修复后FP8 LRU；候选必须使用相同FP8、1,216,512-byte
页、模型/trace/arrival、GPU/CPU/SSD字节预算和160/372/434 geometry。当前优先解决SSD promotion
必须先占CPU resident slot、shared flight期间重复驻留和CPU staging不足，不再调chain公式或恢复
exclusive release。

新基线没有`promotion_fallback`，3次SSD promotion共167块全部成功，因此不实施零动作的demand
promotion exchange。当前非零瓶颈转为deferred backing写放大：measurement内82个urgent store jobs、
2,203 blocks、约2.680 GB；SSD load仅3 jobs/167 blocks。CPU与SSD完成key的run-level历史集合交集为
1,100块，但这不证明它们同时驻留，也不证明任一job提交时存在可替换副本。代码缺口是eviction只
检查最老的恰好n个候选，遇到CPU-only块便先写SSD，不向后寻找可能存在的零I/O victim；候选自身的
非零动作门槛负责证实该机会是否真的落在measurement内，不能用累计集合替代实测动作。

## 本轮书面 Go

实现唯一候选`ssd-backed-victim-scan-ahead.v1`：CPU需要腾槽且最老候选缺少可安全驱逐块时，沿同一
LRU继续寻找完整、ref0、非protected且SSD-ready的KV group，直接删除其CPU重复副本；只有全resident
仍不足时才走原urgent backing。普通lookup、promotion、shared flight、SSD格式和GPU原生LRU不变。

- baseline：`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`，不重跑。
- 唯一变量：candidate开启scan-ahead；两边同FP8、页、模型、trace、3 RPS和160/372/434 geometry。
- 主指标：total-token throughput严格高于4,403.554 tok/s。
- 动作证据：scan-ahead实际选择大于0；measurement backing blocks至少减少20%，即不高于1,762。
- guardrail：60/60、真实source与输出有效、promotion fallback保持0、score prefix不低于18,672、
  request throughput不低于2.596435 RPS。
- 任一失败立即退役，不扫scan长度、水位、rate、seed或capacity；若写入下降而吞吐不升，说明I/O已被
  隐藏，下一结构才研究本点确定存在的167-block SSD→GPU非resident staging。

## 下一步

scan-ahead开关、完整KV group选择和实际动作事件已实现；本地聚焦测试45项通过。下一步提交同步，
只运行一次同FP8、同geometry候选并按上述条件决策；通过后再独立启动GPU APC candidate，失败则转
direct staging结构审计。

## 停止条件

- 不得重跑阶段M、恢复exclusive release/write-around或改成比例/水位微调。
- 不再运行BF16↔FP8或其它dtype/codec压缩实验。
- 新候选若不能真实完成完整payload GPU load或同boundary输出不一致，立即停止。
- 原生Fast若prefix或吞吐低于共同FP8 baseline，按实No-Go；只允许同义实现错误修一次，不追加矩阵。
- 后续策略A/B必须同dtype、同页大小和同geometry；不复制scheduler/allocator，不直接改GPU ref count。
