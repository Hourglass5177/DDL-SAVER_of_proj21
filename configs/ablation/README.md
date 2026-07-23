# Legacy 消融说明

本目录没有活跃YAML配置。这里保留的名称只描述`--connector-mode saver-v2-legacy`的历史
正确性回归与压缩算法研发背景，不能作为`SAVEROffloadingSpec`主路径的配置或正式benchmark入口。

`no_ghost_ftrl`、`no_admission`和`no_force_eviction`属于legacy控制面开关；它们不证明
主路径策略收益。`no_mlt`在主路径仅等价于明确使用`--mlt-mode off`进行传输诊断，不能据此
形成MLT性能消融结论。运行时压缩入口已退休；量化与质量算法模块保留，不能作为legacy
预设或主路径开关使用。只有完整块SSD codec接入并通过独立质量、物理I/O与恢复门禁后，才可
定义新的压缩实验。

活跃主路径的运行参数、门禁顺序和证据限制见`experiments/EXPERIMENT_GUIDE.md`；正式消融、
矩阵、goodput和容量边界在当前数据层开发就绪前冻结。
