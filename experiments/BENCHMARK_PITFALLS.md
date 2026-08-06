# 原生测量注意事项

- GPU APC、CPU primary和SSD组成同一个可见复用路径。设计固定点时，活跃prefix工作集必须超过
  GPU容量，否则CPU replacement策略没有足够行动空间。
- `cached_tokens`包含GPU-local与external恢复。物理连续prefix汇总必须减去已归因的external部分，
  再把完整KV group且已完成GPU load的CPU/SSD位置接回连续前缀。
- 文件存在、catalog命中、lookup positive和策略decision都不是物理命中。
- arrival按canonical offset调度。吞吐比较同时查看最大dispatch lag，避免把客户端排队误判为服务收益。
- LRU与chain只改变`policy_mode`。模型、trace、request rate、GPU blocks、CPU/SSD容量、block size和
  concurrency必须一致。
- chain使用LRU的`requests.jsonl`做逐请求文本比较；任何请求错误或文本不一致都会使该请求失败。
- 进程清理只针对当前runner直接启动的独立进程组，不使用全局进程匹配。

## 数据层定位

- SSD store按完整job保留slot；所有stripe成功后才发布catalog。load先读入共享staging，所有stripe
  的key/group/length/CRC32都通过后才一次提交CPU。任一stripe失败时不能保留部分resident或改写
  部分目标。
- `ssd_io_stripe_bytes`控制单job并行粒度；连续物理slot使用vectored I/O。吞吐下降时先看stripe数、
  worker利用率、pending read/write jobs与bytes，避免把单线程I/O退化误判为策略问题。
- 活跃load持有slot引用；取消只阻止最终CPU提交，运行中的I/O结束前不能复用对应slot。
- promotion以完整prefix预留CPU，按物理key共享flight，并受owner/read-job/CPU容量约束。资源不足
  立即recompute；已预留flight无进展超过stall窗口时fail-open。
- 小型运行也依赖物理终态事件。关键load/store完成事件即时flush，其余事件低频flush；事件缺失时
  物理指标应为不可用，不能退回catalog或API counter猜测。
- 原生runner在vLLM仍存活时停止资源采样，再终止自己启动的进程组。正式比较同时检查CPU time、
  RSS、process I/O、GPU进程显存和采样器开销。
