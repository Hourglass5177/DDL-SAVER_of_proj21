# 002 vLLM and LMCache Validation

## 覆盖原始记录

- `005-qwen-vllm-smoke.md`
- `006-vllm-apc-smoke.md`
- `007-lmcache-offload-smoke.md`
- `008-kv-events-smoke.md`
- `009-serve-benchmark.md`
- `010-out-of-tree-connector-smoke.md`

## 阶段成果

这一阶段完成了真实Qwen模型、vLLM服务、APC行为、LMCacheoffload能力和KVevents链路的基线验证。关键结论是：vLLM可作为真实系统验证入口，APC命中不能直接等价为SAVER命中，LMCache可作为接口和数据搬运参考，但不能把LMCache策略收益写成自有三级存储收益。

out-of-treeconnector验证确认项目可以不修改vLLM源码，通过Connector接口接入实验逻辑。这一点成为后续SAVERConnectorV1/V2的实现边界。

servebenchmark阶段沉淀了基本吞吐和延迟观测方式，但早期benchmark仍混有APC、LMCache和旧策略路径，需要在当前文档中明确区分实验口径。

## 当前状态

- 保留`src/runtime/qwen_vllm_smoke.py`作为基础smoke工具。
- 旧LMCache/offload/APC专项脚本已归档。
- 当前结果表述以SAVERConnectorV2真实smoke和`src/runtime/saver_bench.py`为准。
