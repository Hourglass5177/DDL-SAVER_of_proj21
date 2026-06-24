# 新对话启动Prompt

把下面内容复制给新模型：

```text
你正在接手/home/hourglass5177/proj21项目。请不要凭常识猜状态，必须先读文档和跑检查。

启动检查：
1. 运行：git status --short --branch
2. 激活环境：conda activate proj21-vllm
3. 运行：python -m pytest tests/test_saver -q

必读文件，按顺序：
1. README.md
2. CLAUDE.md
3. docs/handoff/current.md
4. docs/handoff/model-handoff.md
5. docs/handoff/common-mistakes.md
6. docs/progress/025-saver-payload-pipeline.md
7. docs/progress/026-saver-file-payload-hit.md
8. docs/development-plan.md
9. docs/design.md
10. docs/reproduction.md

项目当前事实：
- 这是2026系统能力大赛OS功能挑战proj21，目标是面向AI推理负载优化异构KV Cache存储管理。
- 当前主线是自有GPU/CPU/SSD三级存储系统，不是只在LMCache上写策略插件。
- src/saver/已有三级存储状态机、容量reservation、bytes payload迁移。
- src/integration/vllm/已有SAVERConnector、block planner、文件tensor payload store。
- 单元测试已打通：sealed block保存、文件manifest正命中、worker侧KV cache回填。
- 最新全量回归：python -m pytest -q -> 428 passed, 75 warnings。

当前未完成：
- 未完成真实Qwen/vLLM完整引擎路径下的SAVERConnector重复prefix smoke。
- 未证明真实benchmark收益。
- 未完成LMCache原生LRU/vLLM APC/SAVERConnector正式对比。
- 未完成消融实验和系统开销报告。

下一步唯一最高优先级：
真实Qwen/vLLM重复prefix smoke。验证第一轮保存KV block，第二轮SAVER正命中，metadata传给worker，worker实际回填KV cache，请求无HTTP 500。

如果失败，按顺序查：
1. register_kv_caches()的layer names和kv cache shape
2. save_kv_layer()的layer name、kv_layer shape、block id
3. build_connector_meta()生成的metadata
4. start_load_kv()读取的metadata和loaded数量
5. tmp/saver_payload_store/layers.json和block manifest完整性

禁止事项：
- 不要修改vLLM源码。
- 不要把Tensor放进SAVERConnectorMetadata。
- 不要在没有真实回填前返回正命中。
- 不要把单元测试通过写成真实Qwen端到端收益。
- 不要把LMCache策略路径收益写成自有三级存储收益。
- 不要把vLLM APC cached_tokens当成SAVER命中率。
- commit信息禁止Co-Authored-By/AI/Claude/agent字样。

常用命令：
python -m pytest tests/test_saver/test_connector_payload.py -q
python -m pytest tests/test_saver -q
python -m pytest -q
/usr/lib/wsl/lib/nvidia-smi
./scripts/run_qwen_vllm_smoke.sh --max-model-len 512 --max-tokens 8 --gpu-memory-utilization 0.55 --enforce-eager --disable-async-scheduling
```
