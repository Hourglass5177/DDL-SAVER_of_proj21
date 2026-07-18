# 正式Trace工件

本目录只保存trace合同说明，不提交正式运行生成的大型请求文件。正式benchmark先调用
`experiments/generate_adaptive_trace.py`，在run-scoped `tmp/`目录中一次性生成
`requests.jsonl`和`manifest.json`，随后所有connector mode复用这两个只读工件。

每个JSONL请求包含场景、阶段、arrival offset、tenant/session、prefix group、实测token数、
同prompt语义观测组和vLLM custom dataset所需的`prompt`/`output_tokens`。该观测组不替代
同缓存边界GPU reference恢复门禁。manifest固定schema、生成commit、
seed、tokenizer身份、内容来源、分布摘要、composition coverage、按prefix group去重的prefix
文本/sha256 catalog，以及JSONL SHA256。JSONL行保存对应`prefix_sha256`；正式runner会核对
每条prompt确实以catalog中的原始prefix开头，不能只凭`prefix_group`元数据声称shared prefix。

正式`mixed` trace固定为80条：5个场景 × `cold_start`/`learn`/`shift`/`adapt` × 4个
显式角色（首次主请求、同prompt重放、同prefix不同tail、phase控制请求）。每一个cell必须
同时有一组exact-output观测和一组真实shared-prefix观测；`shift`切换至B热集，`adapt`
同时重放B并以控制请求回归A。多租户的A、B、配对和回归分别保留在各自tenant中，manifest
不得出现跨tenant的prefix或validation group。该合同由`coverage.formal_mixed=true`和逐cell
计数表示。

先在目标环境用本地模型tokenizer物化并审阅该trace，再通过`--trace-path`提供给正式
`run_competition_metrics.py`；runner会拒绝缺失或不一致的coverage。8至16条或其他未满足
此合同的mixed trace只能配合`--diagnostic`检查loader、数组、资源和事件关联，不能进入
goodput或比赛结论。

正式结果必须记录trace SHA256。跨模式SHA不一致、manifest校验失败或请求数不一致时，结果无效。
生成器只使用本地tokenizer（`local_files_only=True`），不会在测试时静默下载模型或tokenizer。
