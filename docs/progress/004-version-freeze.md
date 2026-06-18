# 004：真实基线版本冻结

- 日期：2026-06-19
- 阶段：Linux真实基线版本冻结

## 已固定版本

| 项目 | 版本 |
| --- | --- |
| WSL内核 | `6.6.87.2-microsoft-standard-WSL2` |
| Ubuntu | 22.04.1LTS |
| GPU | NVIDIAGeForceRTX4060LaptopGPU，8188MiB |
| NVIDIA Driver | 595.97 |
| `nvidia-smi`显示CUDA | 13.2 |
| `nvcc` | 12.4 |
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu130 |
| PyTorch编译CUDA | 13.0 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| Transformers | 5.12.1 |
| HuggingFace Hub | 1.20.0 |
| CMake | 4.3.1 |
| Ninja | 1.13.0 |
| uv | 0.11.21 |

## 验证结果

- `torch.cuda.is_available()`返回`True`。
- PyTorch识别到设备`NVIDIAGeForceRTX4060LaptopGPU`。
- `import lmcache.c_ops`成功，LMCache日志显示使用`lmcache.c_ops`后端。
- vLLMCLI入口位于`/home/hourglass5177/miniconda3/envs/proj21-vllm/bin/vllm`。
- `vllm --help`可正常显示`chat`、`complete`、`serve`、`bench`、`collect-env`和`run-batch`等子命令。
- WSL环境下vLLM提示`pin_memory=False`，这会影响性能，但不阻塞功能验证。

## 当前结论

vLLM和LMCache基础环境已经配置完成，可以进入Qwen3-0.6B普通vLLM推理基线。当前尚未下载模型，也尚未记录TTFT、ITL、吞吐、显存或KVCacheEvents。

## 下一步

1. 使用Qwen3-0.6B跑通普通vLLM推理。
2. 保存最小运行命令和输出摘要。
3. 确认显存占用和生成结果正常。
4. 通过后再进入vLLMAutomaticPrefixCaching共享prefix基线。

