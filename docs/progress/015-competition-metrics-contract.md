# 四项比赛核心指标合同

2026-07-15完成比赛四项性能指标的证据层整改：物理token命中率保存分子、分母、来源
和有效性；请求cold/reference/pressure/recovery与四段tier迁移分别记录延迟分布；单run
只报告绝对吞吐；正式吞吐改为Poisson到达和TTFT/E2E SLO约束下的最大可持续goodput。

有效上下文不再逐级拉长单请求直到OOM，而定义为固定请求长度下可再次物理命中的最大
KV工作集token，并以vLLM APC GPU-only工作集为基线；活跃请求窗口扩展单独标为N/A，
不能与工作集混称。工作集与RPS均使用指数建区间、
二分定位，只在最终边界重复确认。正式入口、门禁和限制见
`docs/analysis/2026-07-15-competition-metrics-remediation.md`与`docs/reproduction.md`。

本阶段完成的是实现、合同和本地回归，不包含新的原生Linux性能数值。旧不公平矩阵、
TTFT推算命中率和单请求context sweep结论仍不得引用。
