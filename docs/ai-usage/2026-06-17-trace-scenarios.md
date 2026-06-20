# 2026-06-17：Trace 场景生成模块设计实现

## 基本信息

- 日期：2026-06-17
- 使用者：沈茜琳
- AI工具：Claude Code (Anthropic Claude)
- 模型：deepseek-v4-flash、deepseek-v4-pro

## 使用场景

在已有三层 KV Cache 模拟器的基础上，需要设计并实现**标准化的访问轨迹（Trace）场景**，用于评测不同缓存策略在 LLM 推理典型访问模式下的表现。队员明确要求覆盖 5 种场景：多轮对话、RAG 长文档、Agent 工具调用、滑动窗口+回溯、Zipf 压力测试，并形成文档、示例文件和 CLI 集成。

## 关键交互摘要

队员在讨论 trace 格式设计时提出了关键设计决策：

1. **Trace 粒度选择** — 队员要求在 block 级（而非 token 级），与仿真引擎对齐
2. **文件格式** — 采用 JSONL 行格式，每行一个 prefill/decode/finish 事件
3. **固定 vs 随机** — 队员指出"两者都要"：`--seed` 保证随机生成可复现，`--trace-output` 导出固定 trace 用于公平对比
4. **验收标准明确** — 队员给出 5 条具体验收条件（每场景对应真实场景、至少一个稳定暴露 LRU 不足、参数可配置不需要改代码）

AI 工具根据这些要求一次性生成了包含 5 种场景生成函数、元数据注册表、统计工具、trace I/O、CLI 集成和文档的完整模块。随后在集成测试中发现并修复了逐步迭代的问题：中文引号语法冲突、`sliding_window` 中 decode 事件空 block 列表、所有生成器的 `arrival_step=0` 与引擎不兼容等。最终所有生成器完成端到端引擎集成测试（全部请求完成）。

## AI辅助成果

### 新增文件

- `src/simulator/workload/traces.py` — 5 种 Trace 场景生成器（~530 行），含：
  - 5 个 `generate_*` 函数（multi_turn_dialogue / rag_long_doc / agent_tool_call / sliding_window / zipf_stress）
  - `TraceMeta` 元数据注册表：英文键名、中文标签、场景描述、真实场景映射、评测目的、LRU 缺陷说明、默认参数、参数含义、Mermaid 场景图
  - `generate_trace()` / `list_traces()` / `get_trace_meta()` 统一调用接口
  - `events_to_requests()` — trace 事件转引擎 Request 对象
  - `write_trace_file()` / `read_trace_file()` — JSONL 读写
  - `compute_trace_stats()` — trace 统计摘要
- `docs/trace-scenarios.md` — 完整文档，含场景对比表、5 个场景各自的参数表、访问模式描述、Cache 压力机制、LRU 缺陷分析、使用示例
- `docs/trace-figures.md` — 5 个场景的 ASCII 场景图 + PPT 结论图（命中率对比、延迟对比、容量影响曲线）
- `examples/traces/` — 5 个示例 JSONL trace 文件
- `examples/traces/README.md` — 示例文件说明

### 修改文件

- `src/simulator/workload/__init__.py` — 导出新增的 trace 模块公共 API
- `src/simulator/cli.py` — 新增：
  - `--trace-type` 参数（5 种场景可选）
  - `--list-traces` 参数（打印场景详情）
  - `--trace-output` / `--trace-generate-only`（trace 导出模式）
  - 7 个场景参数覆盖 CLI 参数（`--turns`、`--doc-tokens`、`--alpha` 等）
  - `_collect_trace_params()` / `_print_trace_list()` / `_print_trace_stats()` 辅助函数
- `README.md` — 新增"Trace 场景模块"章节，含命令速查、场景一览表、每个场景的使用示例、文件格式说明

### 各场景的 LRU 缺陷验证

> **⚠️ 以下数据已过时：** 该测试数据来自重构前的 `sliding_window` 实现（事件驱动格式），已在 2026-06-20 的 trace 清理中被删除。当前代码已无法复现此数据。详见 [2026-06-20-trace-cleanup.md](2026-06-20-trace-cleanup.md)。

集成测试在 `sliding_window` 场景中成功暴露了 LRU 策略的不足：

| 场景 | GPU 命中率 | 结论 |
|------|-----------|------|
| LRU on sliding_window | **4.0%** | 回溯 block 被提前逐出 |
| LFU on sliding_window | **7.2%** | 频率感知保留部分回溯 block |

## 人工复核要求

- `sliding_window` 的 `window_stride` 步进逻辑当前较简单（固定间隔切换），可改进为与 token 位置关联的动态窗口
- 各场景默认参数的合理性需在实际模型验证中校准：
  - `agent_tool_call` 中 `tool_desc_tokens=2048` 需与真实函数 call 场景对比
  - `rag_long_doc` 的 `doc_tokens=8192` 需与真实 RAG pipeline 匹配
- Zipf 分布的 `alpha=1.5` （用于 `generator.py`）和 `alpha=1.2`（用于 `zipf_stress` 默认值）两个值需统一校准
- 当前 trace 生成器的 block ID 分配逻辑（按请求顺序递增）在 "从真实 trace 导入时" 不适用，需注意：`events_to_requests` 只提取 prefill 的 prompt_len / output_len / arrival_step，引擎会重新分配 block ID

## 第三方内容检查

本次实现全部为原创代码，仅依赖 Python 标准库（`json`、`random`、`dataclasses`、`typing`）。未复制、改编或引入任何第三方代码。文档中的 ASCII 图表和 Mermaid 图均为自绘，未引用外部图片或设计文件。
