# SSD热路径与benchmark边界修正

2026-07-16完成SSD运行期/跨重启语义拆分、批量索引事务、访问时间缓冲、读写独立回压、待写字节约束和schema 3阶段遥测。原生Linux上`run`与`restart`均通过exact三级恢复和MLT物理门禁；本地及云端回归为`285 passed`。

有效工作集改为逐前缀建立真实APC reference，并要求reference与recovery完整块边界一致。当前SAVER在8个prefix、`12717` tokens定点上8/8 exact且最小物理覆盖率0.9892，但搜索上限仍通过，所以只能报告容量下界，不能报告扩展倍数。

统一2 RPS固定负载暴露出当前主要短板：SAVER请求吞吐`1.391 RPS`，LMCache-cpu为`1.946 RPS`。SAVER三级路径真实发生，但1855个SSD发布只对应463个恢复，且另有1795个块被回压跳过；阶段遥测显示队列等待和checksum/编码为主要长尾。下一阶段先优化cost-aware backing和延迟demote，不在性能门槛前运行完整矩阵或消融。

详细证据、工件和限制见`docs/analysis/2026-07-16-ssd-hotpath-and-goodput.md`。
