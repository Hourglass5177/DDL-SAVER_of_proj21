# gzy交接索引

当前唯一交接：

- [2026-07-24 仓库收尾交接](2026-07-24-repository-closeout.md)

文件名保留首次建立日期；正文已连续更新至2026-08-06，并包含Stage 0/1、ARC-LRU v2、
Ghost-PACE v1–v12复盘、`policy-workload.v1`、Ghost证据门控production实现、原生漏斗审计、
两层压力固定点及TierJoint原生Fast No-Go。
当前正文还包含SSD-backed staging原生正收益、提交/合并状态以及下一步vLLM GPU APC hook入口。
不得因文件名日期较早另建并行handoff。

普通Fast任务不读取handoff，只读本地`AGENTS.md`/`CLAUDE.md`、`current-status`及受影响模块。
长时间中断、云端连续run、重大实现、Release或提交/推送检查点需要恢复执行细节时再读：

1. [`docs/current-status.md`](../../docs/current-status.md)
2. `git status --short --branch`、`git rev-parse HEAD`和实际工件
3. 当前交接
4. 交接明确引用的analysis/progress报告

旧交接已被七份progress、当前analysis和历史证据索引吸收后删除。不得因对话压缩重新运行
同commit、同环境已经通过的重型测试。
