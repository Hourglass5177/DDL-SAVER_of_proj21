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
  pre-forward demote及阶段M/O/P/Q/R/S/T候选均已由原生Fast证伪并从活跃实现退役。
- 固定率INT4与SSD-exclusive CPU staging严格No-Go；不得恢复或扫描bit width、dtype、backend、释放比例、
  水位、rate、seed或capacity。
- 通用测量修复保留：动态真实source输出target、实际physical/logical页字节geometry、现有工件capacity
  assessor；isolation核对真实来源、成功状态和相同token边界。

## 共同原生基线

后续三级策略的共同baseline为修复后FP8 LRU，工件
`/root/autodl-tmp/fp8-dma-fix-fast-98b8ece/lru`。BF16 identity继续只读继承。两者使用同Qwen3-4B、
同trace、60请求、3 RPS、GPU blocks 160和相同CPU/SSD字节预算，均60/60。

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
boundary输出与同server GPU reference一致。压缩资格通过并作为后续策略共同数据面；静态逻辑容量上界
576→966约1.677倍属于压缩收益，不冒充迁移策略收益。

## 最近结构候选结论

阶段O到T都使用相同FP8、模型、trace、arrival、字节预算与160/372/434 geometry；LRU未重复运行。

| 阶段 | 结构动作 | 原生结论 |
|---|---|---|
| O | SSD-backed CPU scan-ahead | prefix -12.34%，吞吐 -4.91%，热CPU副本被过早逐出 |
| P | nonresident direct SSD→GPU staging | prefix +3.085%，吞吐 -0.7812%，重复SSD读和RSS增加 |
| Q | promotion-coupled三层轮换 | 完整可配对动作0；Python热路径查询还扰动promotion readiness |
| R | promotion后消费SSD副本 | 100块释放后全部回写，prefix -14.31%，吞吐 -0.684% |
| S | promotion lease驱动SSD victim | 100块覆盖后全部反向demote，prefix -5.74%，fallback 3 |
| T | reciprocal CPU victim | 可用pair仅34/100，实际选择/应用0，prefix -14.31%，fallback 4 |

Stage T工件为`/root/autodl-tmp/promotion-reciprocal-cpu-victim-fast-4e38355/lru`。60/60，0025真实SSD
source、完整GPU load和同1,600-token boundary输出有效，但严格No-Go：

| 指标 | FP8 LRU | Stage T | 差值 |
|---|---:|---:|---:|
| score连续prefix | 18,672 | 16,000 | -2,672 / -14.31% |
| 全phase连续prefix | 40,368 | 37,696 | -2,672 |
| token throughput | 4,403.554 tok/s | 4,394.774 tok/s | -0.1994% |
| request throughput | 2.596435 RPS | 2.591258 RPS | -0.1994% |
| SSD load | 3 jobs / 167 blocks | 1 / 100 | -2 / -67 |
| SSD store | 82 jobs / 2,203 blocks | 76 / 2,236 | -6 / +33 |
| promotion fallback | 0 | 4 | +4 |

漏斗为lease marked/selected 100、pair ready 34、pair fallback 100、reciprocal selected/applied 0、
pressure release applied 0、persistent union gain 0。原先“SSD发布完成的B可直接释放CPU”的预证明不成立：
B在真实异步touch/ref/protection/事务时序中仍然热，无法组成原子动作。不得通过等待、partial、放宽
touch/ref或参数扫描挽救。Stage T活跃实现、CLI、summary、owner补丁和专用测试已精确退役。

## 当前唯一任务

先把Stage T退役提交同步到云端并撤销云端site-packages中仅为Stage T增加的owner hook。随后按比赛目标
重做三级结构审查：以高压力、低资源、长对话中的有效上下文扩展为主指标，直接追踪活跃workload里
GPU eviction、CPU backing、SSD promotion、shared flight和重复驻留的真实时序。下一候选必须区别于
阶段M/O/P/Q/R/S/T，并在改代码前由raw证明有非零完整组动作及其预期净收益。

## 下一步

1. 完成本地退役检查点、云端同步和已安装vLLM owner hook反向清理。
2. 独立审查比赛要求与活跃workload/measurement，确认固定点没有用标签、总命中或失败请求掩盖语义。
3. 静态审查GPU→CPU→SSD数据流与时间线，选择一个当前最大结构瓶颈；写明固定点、baseline、主指标、
   最小值得继续的收益和停止条件后再实现。
4. 聚焦正确性通过后只运行一次原生Fast；明显无收益立即退役，不追加矩阵。

## 停止条件

- 不得重跑阶段M/O/P/Q/R/S/T或恢复其实现，也不把它们改成比例、水位、等待或partial微调。
- 不再运行BF16↔FP8或其它dtype/codec压缩实验；策略A/B固定相同FP8页和geometry。
- 不复制scheduler/allocator，不直接修改GPU/CPU ref count；vLLM继续拥有allocator和物理槽生命周期。
- 新候选若raw没有真实非零完整组动作，或不能闭合完整payload GPU load及同boundary输出，立即停止。
- 原生Fast若有效上下文/prefix没有超过预写最小收益，或吞吐超过预写容忍范围，按实No-Go；只允许
  同义实现错误修一次，不追加rate、seed、capacity或参数矩阵。
