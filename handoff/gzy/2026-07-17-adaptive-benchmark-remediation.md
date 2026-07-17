# 在线自适应Benchmark整改交接

## Scope与决定

依据`docs/analysis/2026-07-17-adaptive-workload-benchmark-audit.md`完成本地P0/P1基础设施整改。
正式goodput不再以同seed临时生成负载作为公平性证据，而是一次物化trace后跨mode固定回放。
本轮没有修改SAVER数据面和策略决策语义，也没有运行原生Linux性能实验。

## 文件

- trace合同/生成：`src/runtime/adaptive_trace.py`、`experiments/generate_adaptive_trace.py`；
- 结果/成本分析：`src/runtime/adaptive_metrics.py`；
- 正式编排：`experiments/run_competition_metrics.py`；
- 资源与SSD key汇总：`src/runtime/saver_bench.py`、
  `src/integration/vllm/offloading/metrics.py`；
- 稳定说明：`docs/reproduction.md`、`experiments/EXPERIMENT_GUIDE.md`、
  `docs/progress/022-adaptive-benchmark-and-system-overhead.md`。

## 本地验证

```bash
python -m pytest tests/test_saver -q
# 357 passed
```

聚焦测试覆盖trace确定性/篡改、custom command、数组绑定、输出错误门禁、资源分布、采样器
duty、窗口backing血缘和既有offloading指标。本轮最终commit见本文所在提交；没有原始GPU工件。

本地还执行了64请求、512 context的mixed trace生成，并直接调用vLLM 0.23 custom dataset
loader：64条按顺序加载，request ID连续，输出长度均为8，prompt实测均为512 tokens。
首次运行暴露`pandas`缺失，已补入`requirements.txt`/`requirements-inference.txt`后复验通过。
工件为`/tmp/proj21-adaptive-current/`，trace SHA256为
`e9f4c8f5430dcf34d7c5e6196f3746beaf9df50e6ec3f6db1c89ae4a524554d9`；仅用于本地loader兼容
检查，不是性能工件。

随后按WSL协议尝试`saver-offload`短smoke。指定的ModelScope目录只有tokenizer、没有模型
权重，vLLM加载阶段报`Cannot find any model weights`，未进入SAVER路径。失败工件及
`MANIFEST.sha256`保留在`tmp/adaptive-wsl-smoke/`；没有在相同错误前提下重复运行。

## 证据限制与风险

- 没有原生Linux服务级custom回放、NVML进程utilization或x-request-id归因证据；
- physical external miss和recompute token仍不能逐请求归因，phase字段为N/A；
- synthetic工程场景由项目自写，许可证清晰，但不代替后续真实公开数据接入；
- backing utility在workload结束时右删失，只能解释本窗口；
- 请求结束后的LMCache遥测settle已移出性能/资源窗口，不能再把发布等待误计为服务成本；
- 不得因本地单测通过宣称goodput、尾延迟、容量或Pareto收益。

## 下一步

云端只做高信息量P0：clean单元测试后，用本地模型跑8至16请求mixed diagnostic，确认custom
参数、detailed数组、输出配对、资源有效和策略event归因；失败先修runner。通过后各跑一个
2048和4096四模式定点，保留全部N/A/负向结果。完整场景×seed矩阵、消融、压缩、多模型和
多GPU均暂缓。
