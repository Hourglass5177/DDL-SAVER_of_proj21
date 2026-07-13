# 2026-07-13 数据优先三级链路整改交接

## 范围与决定

- 按`docs/advanced_plan.md`先修数据层，正式策略/压缩/消融继续暂缓。
- V2采用唯一CPU tensor owner、demote-before-drop和SSD scheduler预提升；任何不完整读取、checksum、shape或copy失败均不得发布正命中。
- MLT改为所有平台默认关闭，原生Linux仅通过`--enable-mlt`显式门禁。
- `native`和`apc`分离，压力按服务实际`num_gpu_blocks`计算，run artifact补齐环境、命令、完整日志和checksum manifest。

## 主要改动

- 数据面：`memory_payload_store.py`、`connector.py`、`connector_v2.py`、`async_saver.py`、`ssd_tier.py`、`coordinator.py`。
- Runner：`saver_bench.py`、`saver_workload.py`、`configs/benchmark.yaml`。
- 回归：容量失败保留、pre-drop顺序、SSD未完成/损坏、序列化损坏、MLT fallback、模型参数、native/APC语义。
- 文档：README、design、reproduction、advanced plan、AutoDL诊断更正和实验指南。

## 验证

```bash
python -m pytest tests/test_saver -q
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --wsl --model Qwen/Qwen3-1.7B \
  --output-dir tmp/saver_bench/data-first-wsl-smoke-model-fix
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --workload tier_stress --connector-mode saver-v2 --wsl \
  --model Qwen/Qwen3-1.7B --context-len 1024 \
  --gpu-memory-utilization 0.65 --lmcache-cpu-gb 0.032
```

实际1.7B smoke为4/4、exact match、external hit 112 tokens。三级压力连续三轮均39/39、exact match、demote/promote各8、SSD读写各14,725,456 bytes、external hit 112 tokens；对应目录为`data-first-wsl-tier-model-fix`、`data-first-wsl-tier-repeat2`和`data-first-wsl-tier-repeat3`。

提交后又对干净`47c5da3`运行`clean-47c5da3-smoke`：`git_dirty=false`、4/4、0错误、exact match、7/7 load hit、112 external tokens，服务日志确认实际Qwen3-1.7B和1072个GPU KV blocks，manifest全项通过；runner退出后登记表为空且无服务残留。该次warm E2E异常偏高，只作为正确性证据。

## 证据限制与风险

- 三级WSL运行时HEAD为`e524dae`且工作树dirty；干净`47c5da3`只复验了CPU smoke。两者均不产生性能结论。
- 旧WSL“1.7B 18/18”实际加载0.6B，已在复现文档中作废。
- 原生Linux MLT二分、干净提交三级复验、ENOSPC/restart/cancel长压和可靠GPU/device I/O仍未完成。
- V2仍受单进程拓扑限制，且保存的是外部副本，不拥有vLLM活跃GPU block的主动逐出。

## 下一步

1. 云端只在`gzy`目标分支或detached clean worktree验证，不新建远程分支，不修改源码。
2. 先验证最终提交的safe fallback三级闭环和故障门禁；MLT单独显式开启并与fallback二分。
3. 报告必须包含commit、dirty状态、实际环境、服务实际模型、命令、run目录、manifest和失败项；不做正式消融。
4. gzy/Codex复核云端原始工件后，才决定是否同步稳定分支和进入策略/压缩阶段。
