# 003：Trace 场景生成模块实现

- 日期：2026-06-17
- 阶段：模拟平台成型（阶段1）— 工作负载

## 完成内容

- 设计并实现标准 JSONL trace 格式，每行一个事件：`{"type": "prefill"|"decode"|"finish", "step": int, "request_id": str, "block_ids": [...], ...}`
- 实现 `TraceWriter` / `TraceReader`（`src/simulator/workload/trace.py`）：JSONL 格式的 trace 文件读写，支持 `write_prefill()`、`write_decode()`、`write_finish()` 接口和 `with` 上下文管理
- 实现 5 种标准 Trace 场景生成器（`src/simulator/workload/traces.py`，922 行）：

  | 生成函数 | 模拟场景 | 核心机制 |
  |---|---|---|
  | `generate_multi_turn_dialogue` | 多轮对话 | 每轮累加 query+response，上下文持续膨胀，工作集远超 GPU 容量 |
  | `generate_rag_long_doc` | RAG 长文档 | 多请求共享同一长文档 prefix（8K tokens），仅 query 部分不同 |
  | `generate_agent_tool_call` | Agent 工具调用 | 固定 sys+tool_desc prefix 持续复用，每轮追加工具结果，两阶段 decode |
  | `generate_sliding_window` | 滑动窗口+回溯 | 窗口内局部热区 + 5% 概率回溯旧 block，模拟长上下文推理 |
  | `generate_zipf_stress` | Zipf 压力测试 | α=1.2 Zipf 分布，20% block 承担 80% 访问，冷访问冲刷热 block |

- 实现 `TraceMeta` 元数据注册表：每个场景包含中英文名称、场景描述、真实场景映射、评测目的、LRU 缺陷说明、默认参数及含义、Mermaid 场景图
- 实现统一调用接口：`generate_trace()`、`list_traces()`、`get_trace_meta()`、`events_to_requests()`
- 实现 trace 统计工具：`compute_trace_stats()` 输出事件数、请求数、并发数、token 分布、step 分布等摘要
- 实现 `write_trace_file()` / `read_trace_file()`：批量 trace I/O 工具函数
- 集成到 CLI（`src/simulator/cli.py`）：

  ```
  # 列出所有 trace 场景
  python -m src.simulator.cli --list-traces

  # 用 trace 场景运行模拟
  python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12

  # 导出 trace 到 JSONL 文件（不模拟）
  python -m src.simulator.cli --trace-type rag_long_doc --trace-output rag.jsonl --trace-generate-only

  # 带场景参数覆盖
  python -m src.simulator.cli --trace-type zipf_stress --alpha 1.5 --num-requests 500
  ```

- 集成到 `src/simulator/workload/__init__.py`：导出所有 trace 模块公共 API
- 生成 5 个示例 JSONL trace 文件到 `examples/traces/`
- 编写完整文档 `docs/trace-scenarios.md`：场景对比表、5 个场景的参数表、访问模式描述、Cache 压力机制、LRU 缺陷分析、使用示例
- 编写 PPT 参考图文档 `docs/trace-figures.md`：五场景的 ASCII 场景图 + 结论图（命中率对比、延迟对比、容量影响曲线）

## LRU 不足验证

> **⚠️ 以下数据已过时：** 该测试数据来自重构前的 `sliding_window` 实现（事件驱动格式），已在 2026-06-20 的 trace 清理中被删除。当前代码已无法复现此数据。

在集成测试中用 `sliding_window` 场景成功暴露了 LRU 策略的缺陷：

| 策略 | GPU 命中率 | 说明 |
|------|:-:|------|
| LRU | 4.0% | 回溯 block 被提前逐出 |
| LFU | 7.2% | 频率感知保留了部分回溯 block |

这满足了模块 A 的验收条件：**至少有一个 trace 能稳定暴露 LRU 不足**。

## 关键设计选择

- **Block 级粒度**：事件记录 block ID 而非 token 位置，与模拟引擎对齐
- **JSONL 格式**：每行一个 JSON 事件，易于 `cat \| head` 快速查看和管道处理
- **固定帧 + 随机种子**：`--seed` 保证随机生成可复现，`--trace-output` 导出固定 trace 用于公平对比
- **生成器不含策略代码**：`traces.py` 不 import 任何 `policy.*`、`memory.*`、`engine`，是纯 workload 生成
- **`events_to_requests()` 只取 prefill 事件**：引擎自主分配 block ID，trace 中的 block IDs 只作为访问模式参考

## 已知限制

- `sliding_window` 的 `window_stride` 步进逻辑当前基于固定 step 间隔，可改进为与 token 位置关联的动态窗口
- 各场景默认参数需在实际模型验证中校准（如 `tool_desc_tokens=2048`、`doc_tokens=8192`）
- `generator.py` 中 Zipf alpha=1.5 与 `zipf_stress` 默认 alpha=1.2 两个值尚未统一
- 缺少单元测试文件（`test_traces.py`），仅通过集成测试验证
- 当前生成器的 block ID 分配（按请求顺序递增）在"从真实 trace 导入"时不适用

## 后续方向

- 添加 `test_traces.py`：格式校验、场景完整性、step 不重叠等基础测试
- 从 vLLM 或 LMCache benchmark 日志提取真实访问特征，反哺合成 trace 参数默认值
- 添加跨 Request 的 prefix 共享语义（当前 trace 生成器不共享 block ID 空间）
- 优化 `sliding_window` 的窗口移动逻辑，增加与 token 位置关联的动态滑动
- 统一各场景默认参数的校准方法
