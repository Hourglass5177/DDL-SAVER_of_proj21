# 正式Trace工件

本目录只保存trace合同说明，不提交正式运行生成的大型请求文件。正式benchmark先调用
`experiments/generate_adaptive_trace.py`，在run-scoped `tmp/`目录中一次性生成
`requests.jsonl`和`manifest.json`，随后所有connector mode复用这两个只读工件。

每个JSONL请求包含场景、阶段、arrival offset、tenant/session、prefix group、实测token数、
同prompt语义观测组和vLLM custom dataset所需的`prompt`/`output_tokens`。该观测组不替代
同缓存边界GPU reference恢复门禁。manifest固定schema、生成commit、seed、tokenizer身份、
内容来源、分布摘要、composition coverage、按prefix group去重的prefix文本/sha256 catalog，以及
JSONL SHA256。JSONL行保存对应`prefix_sha256`；正式runner会核对每条prompt确实以catalog中的
原始prefix开头，不能只凭`prefix_group`元数据声称shared prefix。

v2生成器先将完整prompt拟合到目标token数，再对同一group的最终prompt token ID计算LCP。
每个catalog条目必须同时保存`reported_prefix_tokens`、`prompt_lcp_tokens`和
`prompt_lcp_token_ids_sha256`；前者不得超过实际LCP，suffix必须补足完整prompt。运行
`run_competition_metrics.py --trace-path ...`时，入口会重新加载目标模型tokenizer、核对tokenizer
identity并重算所有group LCP，结果写入`token_lcp_verification`。该校验不是文本前缀或结构
coverage检查的替代，任一不一致都拒绝正式运行。

旧版v1正式`mixed` trace固定为80条：5个场景 × `cold_start`/`learn`/`shift`/`adapt` × 4个
显式角色（首次主请求、同prompt重放、同prefix不同tail、phase控制请求）。每一个cell必须
同时有一组exact-output观测和一组真实shared-prefix观测；`shift`切换至B热集，`adapt`
同时重放B并以控制请求回归A。多租户的A、B、配对和回归分别保留在各自tenant中，manifest
不得出现跨tenant的prefix或validation group。该合同由`coverage.formal_mixed=true`和逐cell
计数表示。

决赛长trace使用`--trace-version v2`，固定为480条：RAG、多轮对话、Agent、代码扫描、
多租户、冷热迁移6个场景 × `cold_start`/`learn`/`shift`/`adapt`/`recall` 5个阶段 ×
16个显式角色。角色同时覆盖精确重放、同prefix不同tail、热/温prefix、竞争prefix、一次性
冷噪声、阶段控制和旧热集回访。每个场景必须形成A→B→A的迁移与回访；多租户场景中所有
prefix和validation group必须保持单一tenant owner。`coverage.contract=formal-adaptive-v2`
记录逐cell角色、冷热prefix、回访转换和租户隔离的静态门禁结果。

v2 manifest还固定arrival profile的名称、类型、request rate、burstiness、seed及完整offset
序列SHA256。生成器提供`low_pressure`、`poisson`、`high_burst`三种确定性profile；跨模式
比较必须复用同一份物化trace，不能只复用参数重新随机生成。初始v2只使用项目自有的可控
合成内容。`TraceContentAdapter`是后续接入已审查公开语料的接口，生成器不会下载数据；外部
语料接入前必须另行完成许可证、隐私、来源和可复现性审查。

示例：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /path/to/local-model \
  --output-dir tmp/formal-trace-v2 \
  --trace-version v2 \
  --context-len 4096 \
  --suffix-len 128 \
  --output-len 32 \
  --request-rate 2 \
  --arrival-profile high_burst \
  --seed 42
```

先在目标环境用本地模型tokenizer物化并审阅该trace，再通过`--trace-path`提供给正式
`run_competition_metrics.py`；runner会拒绝缺失或不一致的coverage。8至16条或其他未满足
此合同的mixed trace只能配合`--diagnostic`检查loader、数组、资源和事件关联，不能进入
goodput或比赛结论。

在数据层开发就绪前，v2 trace只允许以`connectivity-only`方式做一次低到达率连通性检查：
固定已物化的JSONL/manifest和arrival offsets，验证request ID、prompt SHA、token-ID LCP、
phase/session/tenant、输出digest、进程树资源与工件manifest。该检查不搜索RPS、不比较模式、
不确认容量边界；即使发生外部恢复也只记录实际`reuse_tier`，不能作为三级性能或goodput证据。

正式结果必须记录trace SHA256。跨模式SHA不一致、manifest校验失败或请求数不一致时，结果无效。
生成器只使用本地tokenizer（`local_files_only=True`），不会在测试时静默下载模型或tokenizer。
