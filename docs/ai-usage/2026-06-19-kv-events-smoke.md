# AI使用记录：KV Cache Events采集

- 日期：2026-06-19
- 使用者：高致远（通过Claude Code）
- AI工具：Claude Code（模型deepseek-v4-pro, effort max）
- 使用场景：KV Cache Events机制调研、事件采集脚本编写、实验验证和文档更新

## 关键交互

1. 调研LMCache和vLLM的KV Cache Events机制（Web搜索和源码阅读）
2. 编写`src/runtime/qwen_kv_events_smoke.py`和`scripts/run_qwen_kv_events_smoke.sh`
3. 发现事件被vLLM内部消耗的问题，设计monkey-patch拦截方案
4. 更新`configs/lmcache_cpu.yaml`和`configs/lmcache_file.yaml`添加`enable_kv_events: true`
5. 运行CPU和file后端验证
6. 编写`docs/progress/008-kv-events-smoke.md`并更新`docs/handoff/current.md`

## AI生成文件

- `src/runtime/qwen_kv_events_smoke.py`（AI编写，人工复核）
- `scripts/run_qwen_kv_events_smoke.sh`（AI编写，人工复核）
- `docs/progress/008-kv-events-smoke.md`（AI编写，人工复核）
- `docs/ai-usage/2026-06-19-kv-events-smoke.md`（AI编写）

## 人工修改文件

- `configs/lmcache_cpu.yaml`和`configs/lmcache_file.yaml`添加了`enable_kv_events: true`
- `docs/handoff/current.md`（更新已完成和已知问题）

## 人工复核

- 脚本运行验证通过，事件采集结果正确
- 事件schema已对比vLLM BlockStored分析
- 已知限制和下一步已在文档中说明
