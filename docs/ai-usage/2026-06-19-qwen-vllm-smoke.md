# 2026-06-19Qwen3-0.6B普通vLLM推理smoke

## 使用范围

本次使用AI辅助完成以下工作：

- 分析vLLM0.23.0在WSL2中报`RuntimeError: UVA is not available`的原因。
- 新增`src/runtime/qwen_vllm_smoke.py`和`scripts/run_qwen_vllm_smoke.sh`。
- 记录Qwen3-0.6B普通vLLM推理的最小复现命令、输出和WSL2workaround限制。
- 更新`docs/reproduction.md`、`docs/progress/005-qwen-vllm-smoke.md`和本地`docs/handoff/current.md`。

## 人工确认

已在WSL2的`proj21-vllm`环境中执行smoke命令，vLLM成功加载`Qwen/Qwen3-0.6B`并完成一次短文本生成。该结果只证明WSL2轻量验证可运行，后续正式实验需要在原生Ubuntu或实验室Linux机器上复验。

