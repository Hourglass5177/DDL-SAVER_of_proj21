# 2026-06-19vLLMAPC最小实验

## 使用范围

本次使用AI辅助完成以下工作：

- 新增`src/runtime/qwen_vllm_apc_smoke.py`和`scripts/run_qwen_vllm_apc_smoke.sh`。
- 设计两个共享长前缀的tokenizedprompt，避免文本分词差异影响APC验证。
- 定位vLLM0.23.0的prefixcache统计开关，并通过`--enable-log-stats`输出`Prefix cache hit rate`。
- 更新`docs/reproduction.md`、`docs/progress/006-vllm-apc-smoke.md`和本地`docs/handoff/current.md`。

## 人工确认

已在WSL2的`proj21-vllm`环境中执行APC开启和关闭两组命令。开启APC时vLLM日志显示`Prefix cache hit rate: 49.5%`；关闭APC时显示`Prefix cache hit rate: 0.0%`。当前单次端到端时延波动较大，因此只把vLLM内部命中率作为APC是否生效的可靠判据。

