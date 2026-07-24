# Handoff目录规范

`handoff/`保存需要团队共享的执行交接：当前代码状态、精确提交、验证、原始工件、风险和
下一条任务。它不是正式性能报告，也不是长期设计文档。

## 目录

```text
handoff/
├── README.md
└── gzy/
    ├── README.md
    └── 2026-07-24-repository-closeout.md
```

当前只维护一个canonical handoff。历史交接在被稳定progress/analysis吸收、内容绝大部分完成
或过时后删除；Git历史继续保存逐字记录。不要保留多个互相矛盾的“当前状态”。

## 每份交接必须包含

- scope、目标分支、起止commit和clean/dirty；
- 已完成且禁止重复的事项；
- 修改文件或模块；
- 精确验证命令、结果与证据边界；
- 原始工件位置和manifest；
- 已知失败、限制和不成立的结论；
- 当前唯一任务、下一条最小动作和停止条件。

禁止包含凭证、隐藏推理、大日志、模型权重、私有数据或未经审核的性能结论。

## 生命周期

1. 长任务中断、上下文压缩、关键实现、原生门禁、提交或推送后更新canonical handoff。
2. 稳定阶段完成后概括到`docs/progress/`。
3. 旧handoff绝大部分已解决且被progress概括后，可选择性删除以防冗余。
4. 删除前检查独有风险、命令、工件和引用是否已迁移；Git历史承担逐字追溯。
5. 新窗口先读`docs/current-status.md`和canonical handoff，再核对Git与实际工件。

除非必要或事先说明，交接及项目文档优先使用中文。
