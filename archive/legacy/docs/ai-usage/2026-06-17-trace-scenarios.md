# 2026-06-17：Trace场景生成模块

- 使用者：沈茜琳
- AI工具：Claude Code

## 人工工作
队员选定5种LLM推理场景（多轮对话/RAG/Agent/滑动窗口/Zipf），决定block级粒度、JSONL格式和固定种子+导出trace的双轨方案，给出5条验收条件。

## AI辅助
按人工选定的场景和格式生成5个trace生成器、元数据注册表和CLI集成代码。

## 复核
场景选择和设计决策由队员做出。集成测试验证sliding_window场景成功暴露LRU不足（LRU命中率4.0% vs LFU 7.2%）。未引入第三方代码。
