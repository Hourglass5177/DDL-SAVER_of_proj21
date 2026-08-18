# DDL-SAVER 实机演示录制脚本

这段演示展示真实命令行入口、固定配置、三级缓存路径和策略事件；它不是正式性能矩阵。录制时使用
`160` 请求 smoke trace，正式结论仍使用 `800` 请求 progressive trace。

## 1. 开场与环境

```text
这是 DDL-SAVER 的实机演示。系统运行在 vLLM 上，GPU、CPU、SSD 分别承担热数据、CPU primary
和持久化 backing；SAVER 通过窄 hook 接入 vLLM，物理 allocator 和 ref count 仍由 vLLM 管理。
```

```bash
conda activate proj21-vllm
python -m experiments.demo_cli list
```

## 2. 展示固定参数

```bash
python -m experiments.demo_cli plan \
  --model-path /path/to/Qwen3-4B \
  --output-root /tmp/ddl-saver-demo \
  --catalog longdoc --arm saver
```

解说：模型、容量、block bytes、context limit 和 trace 长度都明确显示；160 请求只用于快速演示，不能替代正式矩阵。

## 3. 运行 SAVER

```bash
python -m experiments.demo_cli run \
  --model-path /path/to/Qwen3-4B \
  --output-root /tmp/ddl-saver-demo-saver \
  --catalog longdoc --arm saver
```

录制日志中出现请求进入、GPU 命中、CPU/SSD promotion、完整 block load、策略选择和最终 scorecard 时，说明正命中必须完成真实物理 GPU load；目录文件和策略事件不算命中。

## 4. 展示基线

用同一场景、模型和 trace 分别运行 `--arm vllm_apc` 与 `--arm native`。vLLM APC 是跨请求倍率的 GPU-only 分母；native 显式关闭 APC，用来展示纯 GPU 基线的低延迟和有限容量边界，不能与三级系统做不公平的延迟比较。

## 5. 收尾

```text
同一条 workload 经过相同的 vLLM runner，SAVER 在真实 GPU/CPU/SSD 数据路径上完成保存、迁移和恢复，策略层根据数据层提供的合法候选在线选择驱逐动作。正式结果按场景报告有效上下文、命中、吞吐、平均访问延迟和资源占用，短演示数字不冒充正式矩阵结论。
```

正式矩阵命令和 8+2 场景说明见 [`docs/reproduction.md`](reproduction.md)。
