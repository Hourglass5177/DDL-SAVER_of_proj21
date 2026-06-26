# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道，赛题`proj21`。

DDL-SAVER = Data-Driven Layered Scenario-Adaptive Versatile Eviction, Reloading and Reduction。

## 当前主线

本仓库当前只把“自有GPU/CPU/SSD三级KVCache存储系统+vLLMConnector集成”作为比赛主线。早期模拟器、LMCache策略插件、旧benchmark和旧测试已经归档到`archive/legacy/`，只作参考和回退，不参与默认测试和默认复现。

核心目标：

- 在GPU显存、CPU内存、SSD外存之间管理KVCache。
- 保存sealedKVblock，跳过open tail。
- 通过vLLM`KVConnectorBase_V1`实现外部prefix命中和worker侧KV回填。
- 不修改vLLM源码。

## 当前状态

最近验证：

```bash
python -m pytest -q
# 33 passed, 33 warnings

python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
# 12/12 success, exact_match=true, pt_files_added=0
```

当前默认`saver-v2`数据面：

- save路径：`CpuTensorPayloadStore`在layer保存时直接写入`KV_2LTD`packed CPUbuffer。
- load路径：从packed buffer解包连续CPUtensor，再由`BatchedCppCopyAdapter`用C++`cudaMemcpyAsync`批量DMA回GPU。
- `multi_layer_kv_transfer`保留为`enable_multi_layer_transfer`显式实验路径；实测默认打开会导致`exact_match=false`，不能作为默认性能结论。

## 当前目录

| 路径 | 作用 |
| --- | --- |
| `src/saver/` | 自有三级存储系统、runtime控制面、数据面和策略引擎 |
| `src/integration/vllm/` | vLLMConnector适配层、payload协议、scheduler patch、workload |
| `src/runtime/saver_bench.py` | 当前真实smoke和benchmark入口 |
| `src/runtime/saver_analyse.py` | benchmark结果分析 |
| `src/runtime/saver_ssd_gate.py` | SSD闸门和读写性能检查 |
| `src/runtime/_vllm_serve_wsl.py` | WSL2下启动vLLMserve的包装入口 |
| `tests/test_saver/` | 当前主线有效测试 |
| `docs/progress/README.md` | 压缩后的进度汇总 |
| `docs/ai-usage/README.md` | 压缩后的AI使用披露 |
| `archive/legacy/` | 旧路线代码、旧测试、旧脚本和碎片文档归档 |

本地接手文件和agent文件不进远程仓库：`docs/handoff/`、`AGENTS.md`、`CLAUDE.md`、`Agent.md`、`.agent/`、`.agents/`、`.codex/`、`.claude/`均被忽略。

## 环境

真实推理环境使用conda环境`proj21-vllm`：

```bash
conda activate proj21-vllm
python --version
python -m pip show vllm lmcache torch
```

已验证版本：

- Python3.12
- vLLM0.23.0
- LMCache0.4.7
- PyTorch2.11/CUDA13环境
- WSL2 RTX4060Laptop 8GB

首次搭建参考：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

WSL2注意：

- `nvidia-smi`使用`/usr/lib/wsl/lib/nvidia-smi`。
- 多次启动vLLM后如出现GPU显存残留，先确认进程，再必要时重启WSL。
- `saver_bench.py --wsl`会通过`src.runtime._vllm_serve_wsl`设置WSL2所需包装。

## 常用命令

启动检查：

```bash
git status --short --branch
python -m pytest tests/test_saver -q
```

全量测试：

```bash
python -m pytest -q
```

真实v2smoke：

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

SSD闸门：

```bash
python src/runtime/saver_ssd_gate.py
```

## 当前边界

- `saver-v2`真实smoke已通过，不能直接写成完整矩阵收益。
- `multi_layer_kv_transfer`不是默认路径。
- 旧LMCache策略插件和模拟器结果不能写成自有三级存储收益。
- vLLMAPC的`cached_tokens`不能替代SAVER命中率。
- 比赛提交不应包含本地handoff/agent文件。

## 下一步

1. 给`multi_layer_kv_transfer`补独立CUDAround-trip测试。
2. 重跑direct packed默认v2小矩阵。
3. 做SSD长压测。
4. 做消融实验和系统开销报告。
5. 准备比赛PPT和演示视频。
