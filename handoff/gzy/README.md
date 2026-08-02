# gzy交接索引

当前唯一交接：

- [2026-07-24 仓库收尾交接](2026-07-24-repository-closeout.md)

文件名保留首次建立日期；正文已连续更新至2026-08-03，并包含Stage 0、Stage 1、
ARC-LRU有界窗口v2检查点、云端确定性复验、四策略成本校准、验证和停止条件。不得因文件名
日期较早另建并行handoff。

恢复工作时先读：

1. [`docs/current-status.md`](../../docs/current-status.md)
2. [`docs/progress/006-arc-lru-window-v2.md`](../../docs/progress/006-arc-lru-window-v2.md)
3. 当前交接
4. `git status --short --branch`、`git rev-parse HEAD`和实际工件

旧交接已被六份progress、当前analysis和历史证据索引吸收后删除。不得因对话压缩重新运行
同commit、同环境已经通过的重型测试。
