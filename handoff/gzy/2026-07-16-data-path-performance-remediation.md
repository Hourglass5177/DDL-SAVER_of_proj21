# 2026-07-16 数据路径性能整改交接

## 范围

- 修复promotion assembly thrash和CPU块生命周期保护。
- 降低run SSD校验、复制、索引、遥测及预写成本。
- 增加恢复过载保护、point SSD和shared mmap资源治理。
- 原生Linux只运行同一个2048/2 RPS痛点测点，不跑完整矩阵。

## 提交

- `b9d0d2b`：并行I/O、直接共享内存、deferred backing、summary metrics。
- `cf1349b`：point级runtime/SSD归属、磁盘预检和清理。
- `a8422f2`：promotion assembly临时pin直到GPU load取得正式引用。
- `c9a1e9d`：run CRC32、restart BLAKE2b-128。
- `cfd2642`：真实竞争后的自适应promotion backoff。
- `edf9cf8`：多活跃请求时保留CPU hit、拒绝新SSD promotion。
- `c14f4f1`：runner-owned shared mmap精确清理。
- `187744f`：并发抢占负向实验；`5dc417e`已完整回退，最终树等于`c14f4f1`。

## 验证

- 本地：最终保留树302 passed。
- 云端：`c14f4f1`上302 passed；最终`5dc417e`与该树diff为空。
- 最终保留性能点：64/64完成、0错误、1.864 RPS、1.515 goodput、SLO 0.8125、
  mean/p95 TTFT 616/1647 ms、demote/promote 1841/190、external 21280 tokens。
- 最近LMCache同配置：1.942 RPS、1.942 goodput、SLO 1.0、mean/p95 256/472 ms。
- mmap marker删除一个精确路径且errors为空，结束后`/dev/shm`遗留0。

精确性能命令与配置保存在工件`competition_metrics.json`和`command.json`。最终工件：
`/root/saver-runs/native-concurrency-c14f4f1-20260716/`，manifest共15项，SHA256为
`3d4e8c187e5a51f1b62df7fc4e7b76272baf790c82c7839588610e1a23d7bdb5`。

## 决策

- 保留并发门禁，不保留在飞promotion抢占；后者实测恶化吞吐和尾延迟。
- 暂不实现固定槽/segment log。当前优先补齐重算成本和prefix容量预留，否则更快I/O会
  触发更多低价值恢复，`c9a1e9d`已提供反例。
- 该点是diagnostic单次运行，吞吐进入5%阈值不等于正式获胜；goodput仍未达标。

## 下一步

1. 统一编排器校准cold prefill/recompute成本并传入load gate。
2. 设计按prefix工作集预留CPU容量的有界多owner协议，先模型检查再写代码。
3. 只复跑2048痛点和一个长上下文保护点；两者稳定后再做重复矩阵。
4. ljx可以继续通过`docs/policy-contract.md`优化策略，但不得绕过当前数据面过载门禁。
