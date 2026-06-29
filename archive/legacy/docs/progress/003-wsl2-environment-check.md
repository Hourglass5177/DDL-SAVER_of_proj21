# 003：WSL2环境与依赖检查

- 日期：2026-06-18，更新于2026-06-19
- 阶段：Linux真实基线准备

## 检查内容

- 已拉取远端`main`最新提交`0ce3ec7`。
- 已阅读`AGENTS.md`、`Agent.md`、`docs/handoff/current.md`、`docs/development-plan.md`、`docs/design.md`、`docs/reproduction.md`和`docs/contest/`中包含“重要”的比赛材料。
- 已遍历仓库目录并确认当前主要内容包括项目文档、模块化三级KV Cache模拟器、脚本、实验配置和两份PDF参考资料。
- 已运行仓库自带轻量模拟器基线，32个请求全部完成，GPU命中率17.77%，CPU命中率82.23%，总迁移17168次。

## WSL2环境结果

- 系统：`Linux 6.6.87.2-microsoft-standard-WSL2`，Ubuntu22.04.1LTS。
- Python：`python`和`python3`均指向`/home/hourglass5177/miniconda3/envs/proj21-vllm/bin/`中的Python3.12.13。
- Git：2.34.1。
- 编译工具：GCC/G++11.4.0、GNU Make4.3、CMake4.3.1和Ninja1.13.0可用。
- CUDA工具链：`nvcc`12.4可用。
- NVIDIA WSL库：`/usr/lib/wsl/lib/`下存在`libcuda.so`、`libnvidia-ml.so.1`和`nvidia-smi`。
- Python依赖：`uv`0.11.21、PyTorch2.11.0+cu130、vLLM0.23.0和LMCache0.4.7已安装，见仓库根目录`requirements.txt`。

## GPU复验结果

在Codex默认沙箱内，`/usr/lib/wsl/lib/nvidia-smi`仍返回：

```text
Failed to initialize NVML: GPU access blocked by the operating system
Failed to properly shut down NVML: GPU access blocked by the operating system
```

但在非沙箱WSL2环境中，`/usr/lib/wsl/lib/nvidia-smi`已正常显示NVIDIAGeForceRTX4060LaptopGPU，Driver595.97，CUDA13.2，显存约782MiB/8188MiB，无运行中的GPU进程。因此GPU访问本身已恢复；沙箱内报错应视为工具隔离导致的假阴性。

## 依赖复验结果

- Codex沙箱内可读取包版本：PyTorch2.11.0+cu130，PyTorch编译CUDA13.0，vLLM0.23.0，LMCache0.4.7。
- Codex默认沙箱内`torch.cuda.is_available()`返回`False`并提示无法初始化NVML，这与非沙箱`nvidia-smi`通过相矛盾，应按沙箱限制处理。
- Codex使用沙箱外执行后，PyTorchCUDA验证通过：`torch.cuda.is_available()`返回`True`，设备为NVIDIAGeForceRTX4060LaptopGPU。
- Codex使用沙箱外执行后，LMCache导入验证通过：日志显示使用`lmcache.c_ops`后端，并输出`lmcache ok`。
- Codex默认沙箱内直接`import lmcache`会进入CPU fallback并触发Numba缓存异常：`cannot cache function '_encode_single_channel': no locator available`。后续GPU相关验证应使用普通WSL终端或Codex沙箱外执行。

## 当前阻塞

- 尚未下载或运行Qwen3-0.6B。
- 尚无真实vLLM、LMCache、TTFT、ITL、显存或KV事件结果。

## 后续任务

1. 将通过的版本矩阵记录到后续版本冻结文档。
2. 使用Qwen3-0.6B跑通普通vLLM推理。
3. 跑通vLLMAPC共享prefix基线。
4. 接入LMCacheConnectorV1，先跑CPUoffload，再跑fileoffload。
