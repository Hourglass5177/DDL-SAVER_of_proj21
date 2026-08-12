# Trace 说明

当前 trace 只由 `python -m experiments.workload_generation` 从 canonical parent-chain workload
生成；生成文件写入本地输出目录，不提交仓库。默认native suite、显式active-KV点和显式Regret2长
trace都复用同一物化器与canonical v2格式。格式和运行命令见 `experiments/EXPERIMENT_GUIDE.md`。
