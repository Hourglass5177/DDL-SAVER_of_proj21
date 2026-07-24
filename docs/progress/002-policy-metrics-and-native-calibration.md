# 阶段二：策略合同、指标合同与原生校准

本报告压缩原`014`至`017`阶段记录。

## 完成内容

- 固化`PolicySignals`/`SAVERDecision`合同，区分逻辑位置和物理allocator slot。
- 将owner、复用、完整性、共享度、容量压力和实测成本接入策略；未知值保持`None`。
- 建立比赛四项指标的直接scorecard，不再要求从原始日志手算。
- 将SAVER外部物理命中与vLLM APC `cached_tokens`分开。
- 定义迁移分段延迟、进程树CPU、RSS、GPU显存、进程I/O与采样器开销。
- 纠正吞吐增幅方法：固定物化trace、Poisson到达、TTFT/E2E SLO下搜索最大可持续goodput。
- 纠正有效上下文扩展方法：固定单请求长度，循环完整唯一prefix工作集并用指数扩张和二分定位。
- 区分SSD `run`与`restart`持久性，正式性能默认`run`，持久化专项使用`restart`。

## 主要教训

- 命中率必须来自物理token counter，不能从TTFT或catalog反推。
- 单配置只有绝对吞吐，没有同配置baseline时增幅必须为`N/A`。
- 缺少迁移样本时延迟写`N/A`，不能写0。
- 各connector自行按GPU block数生成filler会破坏公平性，必须固定同一workload预算。
- `SAVER_LOAD_VERIFY=1`是功能标签，不会自动证明主路径三级恢复。

当前合同见[复现说明](../reproduction.md)、[实验指南](../../experiments/EXPERIMENT_GUIDE.md)和
[排障手册](../../experiments/BENCHMARK_PITFALLS.md)。
