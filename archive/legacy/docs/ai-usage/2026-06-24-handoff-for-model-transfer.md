# 2026-06-24：模型交接文档整理

- 使用者：高致远
- 辅助工具：Codex

## 人工工作

- 明确要求为后续Claude/DeepSeek接手整理完整项目现状、目标、运行方式、下一步和未解决问题。
- 指定需要覆盖`docs/handoff/`、`README.md`、`CLAUDE.md`等入口文档。
- 明确目标是降低后续模型幻觉风险，避免把未验证内容写成已完成。

## 辅助内容

- 更新`README.md`：补齐当前428测试状态、三级存储主线、环境、运行命令、下一步和硬边界。
- 更新`CLAUDE.md`：改为后续模型操作规约，列出启动检查、已完成/未完成、下一步smoke和禁止事项。
- 新增`docs/handoff/model-handoff.md`：提供完整接手手册、调试顺序和完成标准。
- 更新`docs/handoff/current.md`、`new-session-prompt.md`、`common-mistakes.md`：修正过期状态，强调文件载荷正命中已通过单元测试但尚未完成真实Qwen端到端验证。
- 更新`docs/reproduction.md`：补充SAVER自有三级存储当前复现命令和真实smoke边界。

## 复核

- 本次主要为文档整理，不改变运行代码。
- 文档明确区分“单元测试机制闭环”和“真实Qwen/vLLM端到端收益验证”。
- 文档明确`CLAUDE.md`、`docs/handoff/`为本地交接材料，默认被`.gitignore`忽略。
