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
  --point conversation-growing-recall \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir /path/to/workload
```

## 原生运行

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/workload/conversation-growing-recall/requests.jsonl \
  --policy lru \
  --cpu-gb 1 \
  --ssd-gb 0 \
  --gpu-blocks 727 \
  --output-dir /path/to/lru
```

只改变 `--policy chain` 运行候选。A/B 必须共用模型、trace、arrival、GPU blocks、CPU/SSD
容量、采样和输出长度。代表性输出逐请求直接比较；物理 prefix 必须来自 GPU-local 或实际完成的
CPU/SSD→GPU load。

普通点 manifest 的`design_capacity_blocks`是场景设计值，不声称由 runner 执行；正式运行以完整
argv、run contract 和原生`cache_geometry`为准。`tier-growing-recall`例外：其 manifest 明确要求
160 GPU / 192 CPU / 224 SSD logical blocks，任一不一致均为不合格。
Qwen3-4B tokenizer下五个phase累计完整块应为137/335/352/508/557，对应GPU/CPU/CPU/SSD/SSD；
`cpu-recall`与`recall`共同评分，output probe接受GPU/CPU/SSD任一真实复用来源（`any_reused`）。
该点最大请求为 1632 tokens，固定使用`--max-model-len 2048`；160 GPU blocks 无法启动声明
4096-token 上限的 vLLM 服务，runner 会在加载模型前直接报告 geometry 不一致。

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

请求级抢占发生时，`events/`写入完整的 `request_preemption_decision`；`result.json`的
`request_preemption`汇总决策次数、候选/应用 blocks、策略原因和 fallback 原因。若 count 为 0，
该轮没有形成请求级抢占压力，不能用于比较 victim 策略。

## 本地检查

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
