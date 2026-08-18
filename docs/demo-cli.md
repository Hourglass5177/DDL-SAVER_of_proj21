# 实机演示 CLI 使用说明

入口是 `experiments/demo_cli.py`，从仓库根目录执行：

```bash
conda activate proj21-vllm
python -m experiments.demo_cli list
```

## 子命令

| 命令     | 作用                                                  |
| ------ | --------------------------------------------------- |
| `list` | 展示四个系统、10 个注册场景和推荐录制顺序                              |
| `plan` | 只打印演示配置和将要调用的正式 runner 命令，不启动模型                     |
| `run`  | 以短 trace 调用正式 `run_business_benchmark`，默认最多执行一个 run |
| `cloud` | 使用标准云机模型路径、CUDA 路径和输出目录运行短演示 |

## 常用参数

| 参数                      | 含义                                                       | 演示默认值                     |
| ----------------------- | -------------------------------------------------------- | -------------------------:|
| `--model-path`          | 本地模型快照目录                                                 | 必填                        |
| `--output-root`         | 仓库外的结果目录                                                 | 必填                        |
| `--catalog`             | 场景 ID，如 `longdoc`、`tool-agent`、`coding-repository-agent` | `longdoc`                 |
| `--arm`                 | `saver`、`lmcache`、`vllm_apc` 或 `native`                  | `saver`                   |
| `--tier-profile`        | GPU/CPU/SSD 注册 geometry                                  | `tier-b16-g160-c192-s224` |
| `--context-limit`       | 服务上下文上限，单位 token                                         | `8192`                    |
| `--trace-request-count` | trace 请求数；演示可用160，正式矩阵用800+                              | `160`                     |
| `--pressure-intensity`  | workload 压力等级                                            | `1.0`                     |
| `--logical-block-bytes` | 一个逻辑 block 的字节预算                                         | `2359296`                 |
| `--max-runs`            | `run` 最多执行的 system run 数                                 | `1`                       |

示例：

```bash
python -m experiments.demo_cli plan --model-path /models/Qwen3-4B \
  --output-root /tmp/ddl-saver-demo --catalog coding-repository-agent --arm saver
python -m experiments.demo_cli run --model-path /models/Qwen3-4B \
  --output-root /tmp/ddl-saver-demo-saver --catalog tool-agent --arm saver \
  --trace-request-count 160 --max-runs 1
```

`demo_cli` 只负责可读展示和参数转发，不复制策略、数据层或 scorecard 逻辑。正式实验请直接使用
`experiments.run_business_benchmark`，并遵循 [`reproduction.md`](reproduction.md) 的 800-request 合同。

真实运行采用中文界面，依次显示轨迹准备、模型加载、服务就绪、分窗口请求进度、事件排空和结果写入状态。模型首次
加载期间每 10 秒报告一次等待时间；请求阶段的进度条按真实完成的 workload 窗口推进，不使用估算进度。
完整 runner 输出仍保存在输出目录的 `driver-logs/` 中。

输出目录支持断点续跑：如果同目录已有同配置合格结果，结尾会显示“复用已有合格结果”，此时
`executed_runs` 为 0。录制完整执行过程时请指定一个新的 `--output-root`。单系统演示不会生成多系统
`scorecard`（评分卡），显示为空属于正常情况。





  conda activate proj21-vllm

  python -m experiments.demo_cli list

  python -m experiments.demo_cli plan \
    --model-path /root/autodl-tmp/Qwen3-4B-model \
    --output-root /root/autodl-tmp/ddl-saver-demo \
    --catalog longdoc \
    --arm saver

  python -m experiments.demo_cli run \
    --model-path /root/autodl-tmp/Qwen3-4B-model \
    --output-root /root/autodl-tmp/ddl-saver-demo-saver \
    --catalog longdoc \
    --arm saver

  你不需要手动填写一大串正式参数；未指定的参数会使用演示默认值：

- 160 请求 smoke trace

- tier-b16-g160-c192-s224

- context limit 8192

- block bytes 2359296

- pressure intensity 1.0

- 最多执行一个 run

  WSL 中可以这样做无 GPU 烟测：

  conda activate proj21-vllm
  python -m experiments.demo_cli list
  python -m experiments.demo_cli --help
  python -m compileall -q experiments/demo_cli.py

  云电脑上可以使用内置 preset，不必重复输入模型路径：

  python -m experiments.demo_cli cloud \
    --catalog longdoc \
    --arm saver

  它默认采用 `/root/autodl-tmp/Qwen3-4B-model`、CUDA 13.2 和 `/root/autodl-tmp/ddl-saver-demo-*`；也可用
  `SAVER_MODEL_PATH`、`SAVER_DEMO_ROOT` 覆盖默认路径。
