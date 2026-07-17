# 正式Trace工件

本目录只保存trace合同说明，不提交正式运行生成的大型请求文件。正式benchmark先调用
`experiments/generate_adaptive_trace.py`，在run-scoped `tmp/`目录中一次性生成
`requests.jsonl`和`manifest.json`，随后所有connector mode复用这两个只读工件。

每个JSONL请求包含场景、阶段、arrival offset、tenant/session、prefix group、实测token数、
同prompt语义观测组和vLLM custom dataset所需的`prompt`/`output_tokens`。该观测组不替代
同缓存边界GPU reference恢复门禁。manifest固定schema、生成commit、
seed、tokenizer身份、内容来源、分布摘要和JSONL SHA256。

正式结果必须记录trace SHA256。跨模式SHA不一致、manifest校验失败或请求数不一致时，结果无效。
生成器只使用本地tokenizer（`local_files_only=True`），不会在测试时静默下载模型或tokenizer。
