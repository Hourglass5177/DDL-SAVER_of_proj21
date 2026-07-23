# 013 原生OffloadingSpec与MLT数据面收敛

## 阶段目标

完成`docs/advanced_plan.md`中的vLLM native OffloadingSpec go/no-go，修复MLT和CPU/SSD数据边界，使GPU→CPU→SSD→CPU→GPU成为唯一新增主路径，并保留可审计fallback。

## 稳定成果

- 新增`src/integration/vllm/offloading/`，通过vLLM内置`OffloadingConnector`动态加载`SAVEROffloadingSpec`，未修改vLLM源码。
- CPU主层复用`SharedOffloadRegion`的完整逻辑block；SSD次层采用一block一文件、BLAKE2b checksum、临时写+`fdatasync`+原子rename+目录`fsync`、SQLite WAL索引和实际字节LRU。
- SSD namespace覆盖模型/revision/config摘要、tokenizer/RoPE、KV groups、dtype、并行拓扑和依赖版本；可变本地权重支持显式fingerprint。
- MLT改为`auto|on|off`：`auto`经过布局、拓扑、锁页内存、精确geometry和CUDA启动roundtrip门禁；`on`失败即拒绝启动；WSL `auto`使用可观测的`wsl-safe-copy`。
- legacy MLT不再静默修改block size或丢弃在飞行buffer；保存失败、pin分配失败、layout异常和不完整token数均回退到完整per-layer保存。
- admission改为logical key级sticky decision；replacement遵守vLLM ref/protected规则；指标按run/role/PID分片，区分scheduler ready、CPU→GPU成功token和SSD成功block。
- runner默认、主矩阵和context sweep切换到`saver-offload`；当时`saver-v2-legacy`仍保留兼容和未迁移压缩实验。
- OOM预检不再假设外部prefix只占decode GPU空间；所有模式按完整活跃context+output计算GPU block下限，context extension只能来自成功且exact的实测边界。
- runner新增`--require-offload-roundtrip`和`--require-mlt-roundtrip`硬门禁，只有GPU→CPU、SSD双向I/O、SSD→CPU、CPU→GPU、external token和exact全部满足才发布功能通过；MLT还要求两方向成功事件的effective engine均为`mlt`。
- 三运行持久化门禁区分总复用和首次新store前复用，并验证corruption后目标key最终缺席或已被有效重发布。

## 验证

首版代码提交：`81888b3`；证据身份修复：`a6ed2eb`；clean原生Linux数据面提交：`22cd883`。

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

干净提交结果：40/40、`exact_match=true`、429个GPU→CPU完整block、429个SSD store、8个SSD load/promotion、8个CPU→GPU block、128 external hit tokens；SSD读14,680,064 bytes、写787,218,432 bytes，`metrics_git_commit=a6ed2eb...`、`metrics_git_dirty=false`。工件只在本地`tmp/`，不提交大型原始日志。

clean原生Linux工件`tmp/native-p0-clean-20260714-200632/`进一步确认：off模式17/17 exact、194 demote、8 promote、128 external tokens；持久化run2总复用112个run1 key，其中94个在首次新物理store前完成；corruption旧payload被拒绝/隔离后有效重发布。BF16 `mlt-mode=on`完成MLT D2H/H2D和128 external tokens；`auto`只有MLT D2H且external为0，不能算双向通过。

修复证据门禁后的commit `c4316ec`又以`--require-mlt-roundtrip`复验`auto`：194个MLT D2H block、8个MLT H2D block、128 external tokens、17/17 exact，12项物理谓词全部通过。旧run失败仍保留，不能用新通过覆盖为历史telemetry错误。

## 阶段边界

现有结果证明单卡、单KV group、Qwen、BF16主路径功能，不证明MLT或NVMe性能收益及正式系统开销。WSL按进程GPU显存采样仍不可用；`wsl-safe-copy`不是MLT性能结果。多进程/多GPU/多KV group、多模型、ENOSPC/short-write/cancel/crash长压、`auto`双向复验、策略收益和在线压缩仍待后续阶段。

> 2026-07-22口径更新：旧服务级压缩入口会在配置或codec异常时静默回退未压缩存储，现已退休；`saver-v2-legacy`只保留历史正确性回归。量化与质量算法仍保留，后续只能在主SSD完整块codec边界重新接入。本文前文保留的是当时阶段事实，不是当前运行说明。
