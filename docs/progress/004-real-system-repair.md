# 004 Real System Repair

## 覆盖原始记录

- `017-runtime-policy-audit.md`
- `018-third-audit-smoke-prep.md`
- `020-tag-pipeline-fix.md`
- `021-hybrid-tuning-loading.md`
- `022-docs-and-audit.md`
- `023-compression-real-system.md`
- `023-saver-implementation.md`
- `024-gpu-offload-cachepolicy.md`

## 阶段成果

审计阶段识别出早期代码中策略收益、APC收益、LMCache收益和SAVER自有收益混杂的问题，随后修复tagpipeline和metadata传递，建立更严格的真实系统验证口径。

SAVER实现阶段把项目重心转到自有三级存储：GPU/CPU/SSD层级、块目录、迁移队列、策略评分和运行时facade逐步成型。压缩真实系统、hybridtuning和GPUoffloadcachepolicy方向提供了候选优化，但部分路径依赖旧兼容层，现已降级为归档参考。

这一阶段的核心价值是清理事实边界：不能在没有真实KV回填前返回正命中，不能把Tensor塞进ConnectorMetadata，不能把单元测试通过写成真实Qwen端到端收益。

## 当前状态

- 真实系统主线保留在`src/saver/`和`src/integration/vllm/`。
- 旧hybrid/压缩/策略兼容路线已归档。
- 当前文档明确区分自有三级存储收益、LMCache路径收益和vLLMAPC行为。
