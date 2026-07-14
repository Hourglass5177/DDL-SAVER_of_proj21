# 原生 Linux MLT auto 双向硬门禁报告

## 目的

复核旧clean run中`mlt-mode=auto`只有MLT D2H、没有H2D却被误报为双向通过的问题。修复报告口径后，在相同模型、布局和压力配置上增加`--require-mlt-roundtrip`重新执行；任何exact重算、仅SSD promote或单向MLT都会使run状态失败。

## 身份与环境

| 项目 | 实际值 |
|---|---|
| commit / dirty | `c4316ec35c29fe6b28c65ada5b4c2d9c6af29c87` / `false` |
| 模型 | Qwen3-4B，revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| GPU | NVIDIA GeForce RTX 4090，24,564 MiB，UUID已记录于`environment.json` |
| CPU / RAM | cgroup有效12核 / 90 GiB |
| SSD工件文件系统 | 50 GiB，总余量约28.1 GiB |
| 软件 | Python 3.12.13，torch 2.11.0+cu130，CUDA runtime 13.0，vLLM 0.23.0，LMCache 0.4.7 |
| KV能力 | 727 GPU blocks，BF16逻辑dtype，HND，单GPU、单KV group |

实际设备仅是本次工件事实，不作为后续云实例硬编码配置。

## 命令

在旧`auto` argv上仅增加硬门禁并更换输出目录：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path <recorded-snapshot> \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --kv-cache-dtype bfloat16 --mlt-mode auto \
  --require-mlt-roundtrip --port 18923 \
  --output-dir tmp/native-auto-strict-20260714-c4316ec
```

## 结果

`functional_evidence_gate.requested=mlt-roundtrip`，12项谓词全部为true，`run_status=passed`：

| 物理门禁 | 结果 |
|---|---:|
| 请求 / 错误 / exact | 17 / 0 / true |
| requested / effective | auto / mlt |
| GPU→CPU | 194 blocks，3个MLT batch |
| CPU→SSD | 194 blocks，457,703,424 bytes写 |
| SSD→CPU | 8 blocks，18,874,368 bytes读 |
| CPU→GPU | 8 blocks，1个MLT batch |
| physical external hit | 128 tokens |
| manifest | `sha256sum -c MANIFEST.sha256 --quiet`通过，10个被列工件、11个文件含manifest |

诊断绝对值：cold TTFT 187.74 ms、warm TTFT 184.60 ms、吞吐1,890.97 tok/s、CPU RSS增量324.3 MiB、GPU进程树显存增量258 MiB、启动127.14 s。该结果只有一次，且设置`SAVER_LOAD_VERIFY=1`作为功能配置标签，**不得解释为MLT性能收益**。

## 结论与限制

1. `auto`在该单卡BF16/HND配置上能够真实完成MLT D2H和H2D，严格物理闭环已通过。
2. 旧run没有H2D仍然是有效失败事实；新run证明它不是`auto`/`on`处理器分支差异，也不能把单次未触发恢复的问题抹成旧telemetry错误。
3. runner硬门禁已解决“exact重算、SSD promote、effective engine被拼成完整MLT证据”的报告缺陷。
4. 尚不能外推正式性能收益、多GPU/TP/PP、多KV group、其他模型/layout或故障注入能力。

原始工件：云端`/root/proj21/tmp/native-auto-strict-20260714-c4316ec/`。
