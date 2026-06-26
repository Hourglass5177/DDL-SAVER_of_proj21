# 005：Trace 场景清理 — 删除滑动窗口 + 修复各场景设计问题

- 日期：2026-06-20
- 阶段：模拟平台成型（阶段1）— 工作负载维护

## 背景

代码审查发现 `generate_sliding_window` 场景存在严重设计问题：定义的 5 个参数（窗口大小、步进、回溯概率、回溯跨度、池大小）均未实际参与 trace 生成，函数体仅做静态池分片。分析进一步确认该场景文档描述的"单请求 decode 过程中窗口逐步前移"与 trace + simulator 的 request 级一次性 segments 架构不匹配，无法有意义地实现。队员确认直接删除该场景。

后续检查发现其余 5 个场景各有不同程度的设计问题，一并修复。

## 完成内容

### A. 删除 sliding_window 场景

移除 `generate_sliding_window` 函数、`TraceMeta` 元数据、`GENERATORS` 注册、所有 CLI 参数（5 个）、文档章节、示例文件和残留引用。涉及 8 个文件的清理。

### B. Multi-turn 对话场景修复

新增 `response_tokens_std=0.3` 参数，每轮回复长度用 `rng.gauss()` 产生高斯抖动，模拟真实对话中回复长度的方差。之前固定为 256 的回复长度不自然。

### C. Agent 工具调用场景修复

默认 `num_sessions` 从 1 改为 3。之前单 session 场景下固定前缀的访问间隔太短，不易被 LRU 逐出，导致 LRU 缺陷无法在默认参数下观测。多 session 并发产生足够缓存竞争。

### D. Zipf 压力测试场景文档补充

在 `trace-scenarios.md` 中补充 LRU 污染可观察的参数范围表，说明不同 α/blocks_per_request/GPU 容量组合下冷访问冲刷效果的差异。

### E. Beam Search 场景文档补充

该场景在 `trace-scenarios.md` 中完全缺失（只存在于代码中）。新增完整的文档章节，包括参数表、访问模式说明、Cache 压力机制、LRU 缺陷分析和使用示例。同时在代码 docstring 中记录时序压缩的已知局限。

### F. 死代码清理

删除 `_CID_SYSTEM` 全局变量和 `_next_cids()` 函数，这两个内容从未被调用，是之前重构的残留。

### G. 过时数据清理

`docs/ai-usage/2026-06-17-trace-scenarios.md` 和 `docs/progress/003-trace-scenarios-implementation.md` 中记录了 `sliding_window` 场景在集成测试中暴露 LRU 不足的测试数据（LRU 4.0% vs LFU 7.2%），该数据来自重构前的实现，当前代码已无法复现。已在对应文件标注为过时。

## 各场景状态一览

| 场景 | 问题 | 修复方案 |
|------|------|---------|
| ~~sliding_window~~ | 5 参数形同虚设；不兼容 trace 架构 | 删除 |
| multi_turn_dialogue | 回复长度固定无方差 | 新增 `response_tokens_std` |
| rag_long_doc | ✅ 无问题 | — |
| agent_tool_call | 默认无并发，压力不足 | num_sessions 1→3 |
| zipf_stress | 默认参数 LRU 污染弱 | 文档补充参数建议 |
| beam_search | 时序压缩 gap 未记录；文档缺失 | 补充 docstring + doc 章节 |

## 已知限制

- `response_tokens_std=0.3` 的默认值尚未在实际对话分布中验证
- beam_search 的时序压缩 gap 是 trace 格式的固有限制，当前架构下无法完全消除
- 删除 sliding_window 后该方向（注意力漂移 + 零星回溯）的测试覆盖为空，可考虑未来重新设计为跨请求模式
