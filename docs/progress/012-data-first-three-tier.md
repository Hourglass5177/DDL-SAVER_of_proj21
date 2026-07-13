# 012 数据优先的三级链路整改

## 阶段目标

根据`docs/advanced_plan.md`先修数据所有权和GPU-CPU-SSD闭环，再允许策略、压缩和正式消融进入主线。本阶段只关闭本地可验证的数据正确性和benchmark语义问题。

## 稳定成果

- V2的CPU payload收敛到`CpuTensorPayloadStore`唯一所有者，不再逐层复制到serialized `CpuTier`。
- CPU容量不足执行demote-before-drop：只有SSD全层写入、fsync、checksum和catalog发布成功后才删除CPU副本；失败保留旧副本并拒绝新admission。
- SSD index schema记录complete和SHA256；重启忽略未完成allocation，读取和tensor反序列化均校验长度与checksum。
- Scheduler只有在SSD全层读取并成功预提升到CPU后才发布外部正命中；worker继续校验层数、shape、slot和实际copy数。
- MLT在所有平台默认关闭，原生Linux只能用`--enable-mlt`显式开启；失败立即走安全per-layer fallback。
- `native`与`apc`基线语义分离；runner记录实际EngineCore模型、GPU KV block数、环境、完整server log、命令和SHA256 manifest，并按实际block数生成压力。

## WSL开发门禁

修复后的服务日志确认实际加载Qwen3-1.7B。提交`47c5da3`的干净CPU smoke为4/4、exact match、7次load hit/112 external tokens，`git_dirty=false`且manifest全项通过。三级`tier_stress`连续三轮均为39/39、exact match、demote=8、promote=8、SSD读写各14,725,456 bytes、external hit=112 tokens。

三级运行记录的HEAD为`e524dae`且`git_dirty=true`，干净提交只复验了CPU smoke；两者均不进入正式性能表。旧“Qwen3-1.7B 18/18”WSL工件实际加载默认Qwen3-0.6B，模型级标签已作废。

## 阶段边界

本阶段不证明SAVER性能收益，不证明MLT、压缩或在线策略有效，也不解决vLLM启动时单请求KV pool约束、活跃GPU block主动offload、多进程共享数据面或跨重启payload恢复。下一门禁是在干净最终提交和原生Linux动态实例上复验三级链路、故障路径和物理资源指标。
