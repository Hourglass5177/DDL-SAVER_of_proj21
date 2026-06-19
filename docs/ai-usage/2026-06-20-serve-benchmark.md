# AI使用记录 — 2026-06-20 vLLM Serve Benchmark

## 任务
完成下一里程碑第7步：通过vllm serve模式采集TTFT、ITL、端到端延迟、tokens/s、GPU显存和CPU内存。

## AI辅助内容
- 调试benchmark脚本中的MemoryMonitor baseline快照丢失bug（`_poll_once()`结果未存储）。
- 排查vLLM 0.23.0 serve API返回404的原因：模型名称`"default"`不被识别，需使用实际模型名`Qwen/Qwen3-0.6B`。
- 修复`build_kv_transfer_config`函数签名变更导致的`TypeError`（新增`use_native_connector`参数）。
- 分析baseline/CPU/file三种后端的benchmark结果对比。

## 增量贡献
- MemoryMonitor添加`_baseline`属性和`capture_baseline()`方法。
- `wait_for_server_ready`和`send_streaming_request`增加`model_name`参数。
- 全部API请求改用实际模型名称。
- 输出`docs/progress/009-serve-benchmark.md`进度文档。

## 模型
Claude Code (deepseek-v4-pro)
