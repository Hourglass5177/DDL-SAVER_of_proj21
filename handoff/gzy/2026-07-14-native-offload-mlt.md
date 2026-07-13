# 2026-07-14 原生offload与MLT交接

## 范围和决定

- vLLM native OffloadingSpec原型通过go/no-go，`saver-offload`成为唯一新增数据面主路径。
- legacy `SAVERConnectorV2`保留为`saver-v2-legacy`回归/压缩兼容，不继续新增CPU/SSD/MLT架构。
- MLT不是永久关闭：默认`auto`，原生能力门禁和启动自检通过才启用；`on`强制要求，`off`用于明确对照。WSL `auto`使用`wsl-safe-copy`。
- runner不再假设外部prefix免占GPU槽位；OOM预检统一按完整活跃context+output计算，避免虚假context extension。
- 正式策略和压缩收益仍未开始；数据门禁之后由ljx负责策略、sql负责SSD冷层压缩。

## 提交和文件

- `81888b3 feat: add native offloading data path`
- `a6ed2eb fix: preserve offload evidence identity`
- 主实现：`src/integration/vllm/offloading/`
- runner：`src/runtime/saver_bench.py`
- 稳定说明：`docs/design.md`、`docs/reproduction.md`、`docs/progress/013-native-offload-and-mlt.md`

## 验证

```bash
python -m pytest tests/test_saver -q
# 190 passed

SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B \
  --workload tier_stress --context-len 1024 --max-model-len 1536 \
  --gpu-memory-utilization 0.65 --max-num-seqs 2 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 --output-len 4 \
  --mlt-mode auto --output-dir tmp/saver-offload-tier-a6ed2eb
```

结果：干净提交`a6ed2eb`，40/40、exact match、429 demote、8 promote、128 external tokens，SSD双向I/O非零。run ID为`1783962738211605125-p15257-port18910`。

## 证据限制和风险

- WSL effective engine为`wsl-safe-copy`，不能证明native MLT性能。
- WSL GPU process memory为`unavailable-no-matched-process`；结果中的0不是实际GPU峰值。
- 尚未验证原生NVMe、跨服务复用、多GPU/TP/PP、多KV group、第二模型、ENOSPC/cancel/crash长压。
- admission本轮1988 accept/0 reject；八维`complete`仍是死特征。不得据此宣称策略收益。
- 新主路径尚未接在线压缩，压缩配置会明确拒绝，不能引用legacy历史压缩数字。

## 下一步

1. AutoDL先跑原生功能门禁：MLT `auto/on/off`、SSD三级、exact recovery和环境/设备指标。
2. 完成多模型/多拓扑capability matrix和跨服务SSD restart reuse。
3. 数据门禁稳定后，ljx重构真实BlockSignals和加载/驱逐策略；sql实现SSD cold-tier压缩。
4. 系统稳定后再做正式性能、压缩和策略消融，不提前解释收益。
