# 2026-07-14 持久化与MLT数据面整改

## 范围

Codex复核云端`af173b3`报告和原始工件后，修复跨服务key不稳定、SSD部分失败指标失真、失败工件缺失和MLT canonical ABI误判。受保护边界仍通过vLLM公开OffloadingSpec实现，没有修改vLLM源码。

## 关键决策

1. 显式持久SSD root属于`restart`模式，vLLM server启动前必须固定`PYTHONHASHSEED`；hash算法、seed身份和持久化模式进入namespace。
2. canonical二维`torch.int8`是byte-page storage view；逻辑dtype、量化、geometry和layout以`AttentionSpec`为准。
3. SSD demote/promote只统计实际完成的block/bytes。部分失败保留attempted、completed、failure code、failed key和quarantine，不能把请求量当完成量。
4. 跨重启复用必须证明run2在本轮store之前load了run1 key且文件不翻倍；corruption必须破坏成功load过的精确key并观察checksum rejection/quarantine。
5. 启动失败也是完整证据：command、environment、server log、raw metrics、run status和manifest均需发布。

## 修改

实现提交：`0abac5b`（`fix: restore persistent keys and canonical MLT`）

- `src/runtime/saver_bench.py`：稳定server hash seed、运行/重启模式、有效CPU/CUDA runtime、完整成功/失败工件。
- `src/integration/vllm/offloading/spec.py`：持久化契约和namespace身份。
- `src/integration/vllm/offloading/mlt_handler.py`：canonical byte page到逻辑KV视图及真实能力门禁。
- `src/integration/vllm/offloading/ssd_tier.py`：真实完成量、故障分类、目标key与quarantine遥测。
- `src/integration/vllm/offloading/metrics.py`：schema 2完成量汇总，兼容旧schema失败事件。
- `experiments/run_persistence_gate.py`：populate/restart/corruption三运行自动验收。
- `tests/test_saver/`：canonical CUDA roundtrip、hash契约、ENOSPC、partial write、duplicate、shutdown drain、指标与失败工件回归。

## 验证

```bash
python -m pytest tests/test_saver -q
# 201 passed；提交文档前完整复跑为12.16s

python -m py_compile src/runtime/saver_bench.py \
  src/integration/vllm/offloading/{metrics,mlt_handler,spec,ssd_tier}.py \
  experiments/run_persistence_gate.py
```

WSL真实回归：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B \
  --workload tier_stress --context-len 1024 --max-model-len 1536 \
  --gpu-memory-utilization 0.65 --max-num-seqs 2 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 --output-len 4 \
  --mlt-mode auto --output-dir tmp/wsl-tier-canonical-mlt-fix
```

结果：40/40、`exact_match=true`、demote=456、promote=8、external hit=128 tokens，SSD logical read=14,680,064 bytes、write=836,763,648 bytes。该运行发生在提交前同内容的dirty工作树（`metrics_git_dirty=true`），只证明整改方向；effective engine为`wsl-safe-copy`，不构成clean提交或原生MLT证据。warm TTFT高于cold，只作功能诊断。

## 旧证据更正

- 原生Linux单服务17/17 exact、demote=202、promote=8、external=128和SSD双向I/O继续成立。
- 文件约202→404证明旧run2没有复用同一key；文件约404→593且无目标拒绝事件证明旧corruption门禁无效。
- 旧`auto/on`只证明fallback/strict拒绝契约；`torch.int8`根因解释错误，不能称原生MLT通过或硬件不支持。
- 复核输入已备份为`/root/autodl-tmp/proj21-evidence/autodl-native-20260714-173758-review-inputs.tar.gz`，SHA256 `d8e6a627d80c5993266a58c0ef455947c9bf89585977f4bb8f7e896f3963dcc4`。

## 剩余风险与下一步

1. 在动态原生Linux实例的干净当前提交上运行三运行持久化门禁。
2. 同配置运行MLT off/auto/on；非量化BF16的auto/on应effective=mlt并通过guard、exact和三级物理门禁，否则按失败工件定位。
3. cancel、进程crash、真实ENOSPC服务注入、多group/TP/PP、多模型仍未验证。
4. 数据门禁未完成前不做策略、压缩、长上下文收益或正式消融。

该轮云端任务已完成，原任务书按交接清理规范删除；结果与更正见
[原生复验报告](2026-07-14-native-revalidation.md)和
[clean P0复验报告](2026-07-14-native-p0-clean-rerun.md)。
