# 数据路径性能整改与原生诊断

## 结论

本轮完成了数据路径热区整改、promotion生命周期修复、过载保护和runner资源治理。
在同一台原生Linux云主机、同一Qwen3-4B、同一2048 context/2 RPS/64请求诊断点上，
SAVER由`1.055 RPS`提升到`1.864 RPS`，相对最近LMCache-cpu的`1.942 RPS`低约4.0%，
进入当前“吞吐5%不劣于”诊断阈值。平均TTFT由7461 ms降到616 ms，p95由19015 ms
降到1647 ms。

这不是正式收益结论。最终SAVER goodput为`1.515 RPS`，仍比LMCache-cpu的
`1.942 RPS`低约22%；SLO通过率为81.25%，未达到99%门禁。当前短中上下文的绝对吞吐
短板已大幅收敛，但尾延迟仍需继续优化。

## 基线与环境

- 最终实测源码基线：`5dc417e`，与已实测`c14f4f1`树内容完全一致；`187744f`负向实验已由
  `5dc417e`完整回退。
- 环境：RTX 4090 24 GiB、约12 CPU配额、约90 GiB有效RAM、XFS数据盘、原生Linux、
  vLLM 0.23.0、LMCache 0.4.7、Qwen3-4B固定本地revision。
- 负载：context 2048、suffix 128、output 32、16 prefixes、64 prompts、4 warmups、
  Poisson 2 RPS、max concurrency 16、GPU utilization 0.40、CPU 2 GiB、SSD 4 GiB、
  TTFT SLO 1000 ms、E2E SLO 5000 ms。
- 最终SAVER工件：`/root/saver-runs/native-concurrency-c14f4f1-20260716/`；
  `MANIFEST.sha256`共15项，manifest摘要为
  `3d4e8c187e5a51f1b62df7fc4e7b76272baf790c82c7839588610e1a23d7bdb5`。
- LMCache对照工件：`/root/saver-runs/native-fixed2-cf1349b-20260716/`。两者在同机、
  同编排器、同trace和同资源配置运行，但不是同一次正式重复矩阵。

## 修复内容

1. SSD执行器拆分读写优先级并允许空闲worker窃取任务；同一job按block并行I/O。
2. store直接校验/写入受vLLM引用保护的共享CPU行，不再复制完整Python `bytes`；load使用
   job级staging，所有block校验成功后一次提交，继续保持all-or-nothing。
3. run模式采用deferred backing、批量索引提交、访问时间缓冲和summary metrics；显式
   restart root继续使用eager、强持久化和diagnostic语义。
4. run-scoped SSD使用CRC32，restart继续BLAKE2b-128；算法进入namespace和文件头，
   两种模式均保留corruption拒绝和staged load。
5. promotion owner组装期间通过vLLM `prepare_read`/`complete_read`临时pin住ready块，
   直到`prepare_load`取得CPU到GPU正式引用，消除恢复后再次被驱逐的组装抖动。
6. owner发生真实竞争后按实际组装耗时和竞争数自适应backoff；当前单owner架构在多个
   活跃请求时保留CPU ready命中，但不新启SSD promotion，避免恢复负载放大排队。
7. competition runner把run SSD payload归属到point并清理；server退出后还会按进程树
   打开文件和本run日志精确清理shared offload mmap，写独立marker。

## 定点演进

| 版本/动作 | 吞吐RPS | goodput RPS | SLO率 | 平均/p95 TTFT ms | SSD promote | 说明 |
|---|---:|---:|---:|---:|---:|---|
| `cf1349b` 修复前 | 1.055 | 0.297 | 0.281 | 7461 / 19015 | 3162 | promotion重复组装 |
| `a8422f2` assembly pin | 1.296 | 0.608 | 0.469 | 4864 / 15827 | 1768 | 重复迁移显著减少 |
| `c9a1e9d` CRC32 | 1.127 | 0.440 | 0.391 | 6383 / 20635 | 2347 | 单次更快但触发更多恢复，过载 |
| `cfd2642` 自适应backoff | 1.935 | 1.361 | 0.703 | 858 / 2258 | 361 | 吞吐恢复，尾延迟仍高 |
| `c14f4f1` 并发门禁 | 1.864 | 1.515 | 0.812 | 616 / 1647 | 190 | 当前保留版本 |
| `187744f` 抢占实验 | 1.793 | 1.232 | 0.688 | 1043 / 3241 | 236 | 在飞I/O与重算争用，已回退 |
| LMCache-cpu对照 | 1.942 | 1.942 | 1.000 | 256 / 472 | N/A | 最近同配置诊断值 |

最终点64请求全部完成、请求错误为0，demote 1841 blocks、promote 190 blocks、
CPU到GPU 1330 blocks、physical external-hit 21280 tokens。该点证明数据面仍实际工作，
不是通过完全关闭外部缓存获得数字；但performance point不替代exact功能门禁。

## 阶段遥测

最终点SSD store worker wall均值39.79 ms，load worker wall均值90.98 ms。load中读取阶段
累计均值59.12 ms、checksum累计均值238.93 ms、queue wait 69.34 ms；这些分项是同job
多block任务的累计值，不能与wall时间直接相加。固定槽/segment log可以减少文件元数据，
但当前主要剩余问题是恢复是否值得及并发容量所有权，暂不以高风险布局重构替代成本门禁。

## 共享内存泄漏

连续测试发现`/dev/shm`被47个本项目`vllm_offload_*.mmap`占满，共50165710848 bytes，
导致下一次启动在`MADV_POPULATE_WRITE`报`EFAULT`。47项均逐一对应本项目server.log的
`Created mmap file`记录，且无持有进程；已按精确集合删除，清单位于
`/root/saver-runs/stale-shm-cleanup-20260716.json`。修复后新的性能点生成
`shared_mmap_cleanup.json`，精确删除本run的一个mmap，errors为空；测试结束
`/dev/shm`占用0且遗留文件数0。

## 验证

- 本地最终保留树：`python -m pytest tests/test_saver -q`，302 passed。
- 云端最终保留树：同命令，302 passed；负向实验曾为303项，回退后树与`c14f4f1`一致。
- `git diff c14f4f1..5dc417e`为空，云端和本地均已确认。
- 最终性能点：clean commit、64/64完成、0请求错误、物理三级事件非零、mmap清理marker通过。

## 限制与下一步

1. goodput及p95 TTFT仍弱于LMCache；不能宣称短中上下文已全面追平。
2. 当前并发门禁是单owner架构的P0保护。下一步应实现prefix工作集容量预留和有界多owner，
   而不是直接放开并发promotion。
3. `recompute_cost_us`与APC覆盖仍不可观测。需要由统一编排器校准同context冷prefill成本，
   通过稳定接口传入load gate，再比较`SSD read + H2D + queue`与重算成本。
4. 在成本模型完成前不跑完整matrix/消融；只复跑2048定点和一个长上下文保护点，避免
   为短上下文优化破坏长上下文优势。
5. 正式结论仍需相同最终commit上的SAVER/LMCache/APC/native重复测量、置信区间和功能门禁。
