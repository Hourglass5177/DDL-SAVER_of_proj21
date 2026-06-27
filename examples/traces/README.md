# 示例 Trace 文件

本目录包含 5 种 trace 场景的小型示例文件，使用默认/小规模参数生成。

| 文件 | 场景 | 事件数 | 请求数 | Block 数 |
|------|------|--------|--------|----------|
| [multi_turn_dialogue.jsonl](multi_turn_dialogue.jsonl) | 多轮对话 (3轮) | 198 | 3 | 132 |
| [rag_long_doc.jsonl](rag_long_doc.jsonl) | RAG 长文档 (4查询) | 264 | 4 | 272 |
| [agent_tool_call.jsonl](agent_tool_call.jsonl) | Agent 工具调用 (2轮) | 200 | 4 | 964 |
| [beam_search.jsonl](beam_search.jsonl) | Beam Search (3会话) | 586 | 15 | 207 |
| [zipf_stress.jsonl](zipf_stress.jsonl) | Zipf 压力测试 (30请求) | 660 | 30 | 150 |

**文件格式**: 每行一个 JSON 事件 (JSONL): `type`, `step`, `request_id`, `block_ids`, `prompt_len`/`output_len` (prefill)。

**生成命令**:
```bash
python -m src.simulator.cli --trace-type <name> [params...] --trace-output <file> --trace-generate-only
```

**模拟命令**:
```bash
python -m src.simulator.cli --trace-type <name> [params...] --eviction lru -v
```
