# 复现

## 环境

原生性能只在 Linux/CUDA 环境运行。安装锁定的 vLLM 0.23.0、仓库依赖和本地模型快照：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-inference.txt
```

从 vLLM 0.23.0 源码根目录应用仓库内的窄补丁后安装该源码：

```bash
git apply /path/to/proj21/patches/vllm/v0.23.0-gpu-apc-hook.patch
python -m pip install -e .
```

`native_runner`会加载 `SAVEROffloadingConnector`；`lru`与`chain`都保持GPU hook关闭，GPU APC使用
vLLM原生LRU。锁定补丁仍提供connector调用的休眠hook接口，但不改变默认 victim/admission。

每次记录 commit/dirty、GPU/driver/CUDA、CPU/cgroup、RAM、SSD、依赖、模型 revision 和完整 argv。

## 生成 canonical workload

```bash
python -m experiments.workload_generation \
  --point tier-growing-recall \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir /path/to/workload
```

## 原生运行

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/workload/tier-growing-recall/requests.jsonl \
  --manifest /path/to/workload/tier-growing-recall/manifest.json \
  --policy lru \
  --cpu-gb 0.217529296875 \
  --ssd-gb 0.25379669666290283 \
  --gpu-blocks 160 \
  --request-rate 3 \
  --max-model-len 2048 \
  --ssd-last-copy-admission \
  --server-arg=--kv-cache-dtype=fp8_per_token_head \
  --server-arg=--attention-backend=TRITON_ATTN \
  --output-dir /path/to/lru
```

复制同一命令，只把`--policy lru`改成`--policy chain`、output目录改为chain并增加
`--reference-result /path/to/lru`运行候选。`--ssd-last-copy-admission`必须在两侧同时保留；它是冻结组合的
确定性放置基础，不是`chain`的隐式默认值。A/B 必须共用模型、trace、arrival、GPU blocks、CPU/SSD
容量、采样和输出长度。代表性输出逐请求直接比较；物理 prefix 必须来自 GPU-local 或实际完成的
CPU/SSD→GPU load。

普通点 manifest 的`design_capacity_blocks`是场景设计值，不声称由 runner 执行；正式运行以完整
argv、run contract 和原生`cache_geometry`为准。`tier-growing-recall`例外：其 manifest 明确要求
160 GPU / 192 CPU / 224 SSD logical blocks，任一不一致均为不合格。
Qwen3-4B tokenizer下五个phase累计完整块应为137/335/352/508/557，对应GPU/CPU/CPU/SSD/SSD；
`cpu-recall`与`recall`共同评分，output probe接受GPU/CPU/SSD任一真实复用来源（`any_reused`）。
该点最大请求为 1632 tokens，固定使用`--max-model-len 2048`；160 GPU blocks 无法启动声明
4096-token 上限的 vLLM 服务，runner 会在加载模型前直接报告 geometry 不一致。

## 有效上下文固定点

先物化显式`active-kv-capacity`点：

```bash
python -m experiments.workload_generation \
  --point active-kv-capacity --format canonical \
  --model-path /path/to/Qwen3-4B --request-rate 3 \
  --output-dir /path/to/active-workload
```

GPU288只生成同边界正确性oracle，不作为性能baseline：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/active-workload/active-kv-capacity/requests.jsonl \
  --manifest /path/to/active-workload/active-kv-capacity/manifest.json \
  --output-dir /path/to/gpu288-oracle --policy lru \
  --cpu-gb 0.217529296875 --ssd-gb 0.25379669666290283 \
  --workload-gpu-blocks 288 --request-rate 3 --max-model-len 4608 \
  --store-admission-mode all --ssd-last-copy-admission \
  --output-probe-source gpu_local \
  --server-arg=--kv-cache-dtype=fp8_per_token_head \
  --server-arg=--attention-backend=TRITON_ATTN
```

随后在160-block GPU上运行active candidate：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/active-workload/active-kv-capacity/requests.jsonl \
  --manifest /path/to/active-workload/active-kv-capacity/manifest.json \
  --output-dir /path/to/gpu160-active --policy lru \
  --cpu-gb 0.217529296875 --ssd-gb 0.25379669666290283 \
  --workload-gpu-blocks 160 --request-rate 3 --max-model-len 4608 \
  --store-admission-mode all --active-kv-streaming \
  --active-kv-scratch-blocks 64 --ssd-last-copy-admission \
  --output-oracle-dir /path/to/gpu288-oracle \
  --output-probe-request-id active-kv-capacity-target \
  --output-probe-source active_cpu_stream \
  --server-arg=--kv-cache-dtype=fp8_per_token_head \
  --server-arg=--attention-backend=TRITON_ATTN
```

合格结果必须是3/3、target输出与oracle逐字一致、active source为192 blocks且physical有效。该点证明固定
parent-chain完整请求footprint从vanilla 159页扩展到287页（`>=1.805031×` fixed-footprint lower bound）；oracle的额外GPU页不计为候选资源或
吞吐对照，策略命中收益也不与该倍率相乘。

`model-a`默认路由到基础模型。`agent-model-switch`的`model-b`必须是真实 LoRA，不能用两个别名
伪造模型切换：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/workload/agent-model-switch/requests.jsonl \
  --policy chain --output-dir /path/to/model-switch \
  --model-route model-b=model-b \
  --server-arg=--enable-lora \
  --server-arg=--lora-modules \
  --server-arg=model-b=/path/to/compatible-lora
```

旧 workload bundle 没有 parent completion、phase barrier 和独立 root block 隔离，必须重新物化。
当前冻结 capacity 结论；不要给普通 fixed-point manifest 手工补 capacity contract。

## 本地检查

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
