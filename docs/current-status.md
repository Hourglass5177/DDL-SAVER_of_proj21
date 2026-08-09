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
页、模型/trace/arrival、GPU/CPU/SSD字节预算和160/372/434 geometry。当前只解决SSD promotion必须
先占CPU resident allocator slot、再复制到GPU的结构瓶颈；不调chain公式，不恢复exclusive release，
不同时修改GPU victim。

阶段O的`ssd-backed-victim-scan-ahead.v1`已由唯一原生Fast严格No-Go并从活跃代码退役。它确实触发
28次、选择2,032个SSD-backed CPU块，把measurement SSD backing从2,203降至1,786块（-18.93%），
但把SSD load从167放大到754块、promotion fallback从0增至4，说明它提前驱逐了后续仍热的CPU副本。

| 指标 | FP8 LRU baseline | scan-ahead | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 16,368 | -2,304 / -12.34% |
| token throughput | 4,403.554 tok/s | 4,187.445 tok/s | -4.91% |
| request throughput | 2.596435 RPS | 2.469013 RPS | -4.91% |
| SSD backing | 82 jobs / 2,203 blocks | 54 / 1,786 | -28 / -417 |
| SSD load | 3 jobs / 167 blocks | 11 / 754 | +8 / +587 |
| promotion fallback | 0 | 4 | +4 |

两边均60/60，但candidate的target 0025不再有cache boundary，正式source/output资格失败；TTFT/E2E P95
还分别回退42.31%/28.92%。这不是SSD payload或执行失败，而是placement动作与未来热度相反。不得重跑、
增加scan参数或用局部`avoided_backing_blocks`冒充端到端净收益。

## 本轮书面 Go

实现唯一候选`ssd-direct-gpu-staging.v1`：只对完整待加载prefix全部来自同一SSD tier、没有CPU-ready
member且没有shared-flight依赖的请求，跳过CPU primary allocator，用独立有界shared/pinned staging
完成SSD→host→GPU；mixed source和已有flight继续走现有resident promotion。SSD格式、完整header/
payload/CRC32验证、GPU allocator/ref count、GPU原生LRU和FP8页长度不变。

- baseline：`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`，不重跑。
- 唯一变量：candidate开启direct staging；两边同FP8、页、模型、trace、3 RPS、字节预算和
  160/372/434 tier geometry。staging上限固定继承现有SSD pending-read byte budget，不计入缓存容量。
- 已知动作面：baseline的0025/0027/0051是3个纯SSD plan，共167块；至少一个必须真实走direct路径。
- 主指标：recall+rerecall连续物理prefix严格高于18,672。
- guardrail：60/60；target 0025真实来源仍为`ssd_promotion`且同1,600-token boundary输出一致；完整
  payload GPU load后才计命中；token/request throughput分别不低于4,403.554/2.596435；fallback为0。
- 生命周期证据：direct key不占CPU allocator slot、不发布CPU resident；staging reserve/ready/release
  闭合，SSD slot lease保持到read完成，staging lease保持到GPU completion，峰值不超过固定byte bound。
- 任一失败立即退役；不扫staging blocks、chunk、owner、rate、seed、capacity或dtype，不扩成mixed
  source handler，不同时改GPU victim。

## 下一步

已移除scan-ahead并实现独立staging source spec/pool、SSD direct destination和manager完整生命周期；
本地71项聚焦测试、compileall、diff检查及独立高风险审阅通过。下一步提交同步后只运行一次同FP8、
同geometry候选；通过后再单独研究可返回替代victim的GPU APC hook。

## 停止条件

- 不得重跑阶段M/O、恢复exclusive release/write-around/scan-ahead或改成比例/水位微调。
- 不再运行BF16↔FP8或其它dtype/codec压缩实验。
- 新候选若不能真实完成完整payload GPU load或同boundary输出不一致，立即停止。
- 原生Fast若prefix或吞吐低于共同FP8 baseline，按实No-Go；只允许同义实现错误修一次，不追加矩阵。
- 后续策略A/B必须同dtype、同页大小和同geometry；不复制scheduler/allocator，不直接改GPU ref count。
