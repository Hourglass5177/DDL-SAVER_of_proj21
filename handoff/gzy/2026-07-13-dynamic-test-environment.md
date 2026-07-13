# 正式测试环境动态化

## 范围与决定

- 正式AutoDL实例不再固定写成某一GPU型号；能力下限为RTX4090级别、显存不少于24GiB、系统内存不少于90GiB，实际可使用5090或其他更高配置。
- 每次正式运行独立记录GPU型号/UUID/显存、CPU、RAM、SSD/文件系统、内核、驱动、CUDA/ROCm、PyTorch、vLLM、LMCache、模型revision和Git commit。
- 删除按历史GPU推算的固定KV容量表。上下文、并发、`gpu_memory_utilization`和三级链路压力点以当次启动预检与小规模sweep重新校准。

## 涉及文件

`AGENTS.md`、`CLAUDE.md`、`README.md`、`docs/reproduction.md`、`docs/advanced_plan.md`、`docs/ai-usage/README.md`、`configs/benchmark.yaml`和`experiments/`下的测试指南、踩坑记录及示例配置。

## 验证与证据边界

- 文档变更执行`git diff --check`，并检查`AGENTS.md`与`CLAUDE.md`完全一致。
- 配置文件只做YAML解析校验；本次不改变源代码，也不产生新的功能或性能证据。
- 旧结果只作为绑定原始工件的历史记录，不能代表下一次AutoDL实例。

## 后续动作

云端测试开始时先保存实际环境探测输出，再根据`num_gpu_blocks`、maximum concurrency和exact-match sweep确定正式矩阵；不得直接复用旧容量数字。
