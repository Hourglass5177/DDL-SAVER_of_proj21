# 2026-07-14 原生 Linux 数据面验证复核

> 本条目已由 Codex 按原始工件复核。它保留有效的单服务三级闭环证据，撤回原先关于
> 跨服务复用、定点 corruption 和 int8/FP8 根因的错误结论。

## 范围与版本

- 云端执行范围：`f795227` → `48e59fd`
- Codex 整改提交：`0abac5b`
- 原运行环境：动态原生 Linux 实例；当次 GPU 为 RTX 4090 24 GiB，有效 RAM 90 GiB
- 软件：Python 3.12.13、torch 2.11.0+cu130、vLLM 0.23.0、LMCache 0.4.7
- 环境口径更正：驱动能力上限 CUDA 13.2，PyTorch runtime CUDA 13.0；宿主可见 128 CPU，有效 quota 约 12 核

## 仍然成立

1. 干净 `f795227` 的原生 Linux `mlt-mode=off` 单服务运行达到 17/17 exact、demote=202、promote=8、external hit=128 tokens，SSD 双向 I/O 非零。它证明当次服务内 GPU→CPU→SSD→CPU→GPU 闭环。
2. 旧 `auto` 回退时没有冒充 MLT，旧 `on` 在资格检查失败时没有静默回退。这只证明门禁语义，不证明 MLT 功能。
3. 旧运行的 190 个单元测试通过；诊断运行 warm TTFT 190 ms 高于 cold 125 ms，不能宣称性能收益。

## 撤回的结论

1. **跨服务 SSD 复用未通过。** run1 后约 202 个 `.saver`，run2 后约 404 个；run2 的 load 晚于本轮 store。未固定 `PYTHONHASHSEED` 导致 vLLM 默认内容 hash 跨进程变化。
2. **旧 corruption 门禁无效。** corruption run 后文件约 593 个，没有目标 key 的 `checksum_mismatch`、索引移除或 quarantine 证据；promote 8→6 不能归因于被破坏文件。
3. **canonical int8 不是 FP8 证据。** vLLM 0.23 用二维 `torch.int8` 暴露 canonical byte page；逻辑 dtype 和量化模式必须从 `AttentionSpec` 读取。
4. `mlt-mode=on` 启动失败是 strict gate 正常拒绝，但不是“MLT 测试通过”。

## 整改与验证

提交 `0abac5b` 完成：

- 固定 server 子进程 hash seed，namespace 记录 hash 算法、seed 和持久化模式；
- MLT 按 canonical byte page + `AttentionSpec` 构造逻辑视图并拒绝真实未支持量化；
- SSD 指标按实际完成 block/bytes 计数，记录失败类型、key 和 quarantine；
- 成功/失败运行都保存 raw metrics、命令、环境、日志、状态和 manifest；
- 新增三运行持久化/定点 corruption 门禁。

本地验证：

```bash
python -m pytest tests/test_saver -q
# 201 passed in 9.77s

SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B \
  --workload tier_stress --context-len 1024 --max-model-len 1536 \
  --gpu-memory-utilization 0.65 --max-num-seqs 2 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 --output-len 4 \
  --mlt-mode auto --output-dir tmp/wsl-tier-canonical-mlt-fix
```

WSL 结果：40/40 exact，demote=456、promote=8、external hit=128 tokens，SSD
双向 I/O 非零。effective engine 为 `wsl-safe-copy`，不能作为原生 MLT 证据。

## 工件与剩余任务

- 原始目录：`/root/proj21/tmp/autodl-native-20260714-173758/`
- 复核输入备份：`/root/autodl-tmp/proj21-evidence/autodl-native-20260714-173758-review-inputs.tar.gz`
- 备份 SHA256：`d8e6a627d80c5993266a58c0ef455947c9bf89585977f4bb8f7e896f3963dcc4`
- 下一门禁：干净提交上运行跨服务复用/定点 corruption，以及原生 MLT `off/auto/on`。在此之前不做策略、压缩或 MLT 收益消融。

详细证据：[原生 Linux 审计报告](../../docs/analysis/2026-07-14-autodl-native-offload.md)
