# 2026-06-20：Trace场景清理

- 使用者：沈茜琳
- AI工具：Claude Code

## 人工工作
队员代码审查发现sliding_window场景存在严重设计缺陷（5个参数形同虚设，窗口滑动与request级架构不兼容），决定删除该场景。同时审查其余5个场景，发现multi_turn_dialogue缺少回复长度方差、agent_tool_call默认无并发导致固定前缀压力不足等问题。

## AI辅助
按队员逐项指定的修改清单执行：删除sliding_window及其全部引用、新增回复长度抖动参数、调整agent默认并发数、补齐beam_search文档、标注过时测试数据。

## 复核
全部修改由队员审查确认。5种场景通过CLI端到端测试。无第三方代码引入。
