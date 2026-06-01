# 复现说明

## 1. 当前阶段

当前版本为仓库初始化版本，仅提供轻量级三级KV Cache模拟器和统一脚本入口，不包含模型权重、数据集和正式实验结果。

## 2. 环境要求

- Linux或WSL Ubuntu
- Bash
- Python 3.8及以上版本

当前模拟器仅依赖Python标准库。

## 3. 运行基线

```bash
./scripts/run_baseline.sh
```

也可以自定义模拟器参数：

```bash
./scripts/run_simulator.sh \
  --gpu-blocks 4 \
  --cpu-blocks 8 \
  --storage-blocks 16 \
  --steps 32 \
  --working-set 12
```

## 4. 实验配置

示例配置见[../experiments/configs/baseline.example.yaml](../experiments/configs/baseline.example.yaml)。当前脚本尚未解析YAML配置，该文件用于约定后续实验配置结构。

## 5. 数据管理

模型权重、数据集、运行日志、访问轨迹和大型实验结果不得提交到Git仓库。`experiments/traces/`和`experiments/results/`仅保留目录占位文件。
