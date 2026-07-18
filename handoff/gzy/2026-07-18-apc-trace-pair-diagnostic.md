# APC trace-pair 严格确定性诊断（2026-07-18）

## Scope 与决定

- 起点：`5acc870`；新增隔离诊断并已推送：`4a5a4af`。
- 不改动 SAVER 数据面、policy、MLT、CPU/SSD 事务、refcount 或正式 goodput 默认配置。
- 该诊断只允许`apc`和`native`，以同一已锁定 trace 的两个`first/repeat` pair 单并发回放；它不是
  吞吐、容量或性能 benchmark。

## 新诊断合同

`src/runtime/saver_bench.py --trace-pair-diagnostic`在启动服务前校验版本化 trace 和两个有序 exact
pair。每条请求保存 payload、`x-request-id`回显、原始 SSE bytes/base64/SHA256、prompt/output SHA256、
输入/输出 token 数和 APC cache token。以下任一项失败即失败落盘：request error、request ID 不一致、
prompt/output 长度不一致、pair 输出不一致、APC first 非零或 repeat 非零缺失、native cache token 非零。
失败也生成`run_status.json`与`MANIFEST.sha256`。

## 本地验证

```bash
python -m pytest tests/test_saver/test_trace_pair_diagnostic.py \
  tests/test_saver/test_saver_bench_model_args.py -q
# 43 passed

python -m pytest tests/test_saver -q
# 386 passed
```

这些是本地单测，证明诊断入口和失败工件契约，不证明原生 Linux 行为或性能。

## 原生 Linux 定点证据

环境：原生 Linux、RTX 4090（24,564 MiB）、PyTorch `2.11.0+cu130`、vLLM `0.23.0`、
LMCache `0.4.7`、Qwen3-4B 本地 snapshot、commit `4a5a4af`、隔离 detached worktree 干净。
两次服务均为 BF16、`--enforce-eager`、`max_model_len=2336`、GPU utilization `0.4`、
`max-num-seqs=1`、默认受支持的`enable_chunked_prefill=true`和 FLASH_ATTN。trace SHA256 是
`9c8931549a04b4e79e4e1609108bdbce1133b035653730fcd56137f9a555d69a`。

通用命令（`QWEN4B_SNAPSHOT`为当次环境中已记录的本地 snapshot，不写入交接）：

```bash
python src/runtime/saver_bench.py --trace-pair-diagnostic \
  --connector-mode <apc|native> --model Qwen/Qwen3-4B \
  --model-path "$QWEN4B_SNAPSHOT" --served-model-name qwen3-4b \
  --diagnostic-trace-path tmp/formal-mixed-80-2048-20260718-9256b98/requests.jsonl \
  --diagnostic-request-ids trace-00020 trace-00021 trace-00052 trace-00053 \
  --context-len 2048 --output-len 32 --max-model-len 2336 \
  --gpu-memory-utilization 0.4 --max-num-seqs 1 --port <fresh-port> \
  --runtime-parent <new-output>/server-runtime --output-dir <new-output>
```

原始工件位于该隔离 worktree 的下列 repo-relative 目录，均保留了 command、environment、server.log、
run status、diagnostic result 与 manifest：

| 模式 | 工件目录 | 结果 | 关键证据 |
|---|---|---|---|
| APC | `tmp/trace-pair-apc-20260718-4a5a4af/` | 失败（预期保留） | `20/21`严格一致；`52/53`严格不一致；两个 repeat 的`cached_tokens=2032` |
| native | `tmp/trace-pair-native-20260718-4a5a4af/` | 通过 | 两个 pair 严格一致，全部`cached_tokens=0` |

- APC `MANIFEST.sha256`文件 SHA256：`5ab0bcc9b12858a9d7d56760a6bd79e03c462460cc8bb1b531234a36ad4d1e8c`；
  `trace_pair_diagnostic.json` SHA256：`349170156de88abfa840a20b2ccf2a17e92988e77d3798999024a7e92db152a3`。
- native `MANIFEST.sha256`文件 SHA256：`f0b3d691489c1d2021117ee4433aa600f26a70294ccc173ccd76721a4a522039`；
  `trace_pair_diagnostic.json` SHA256：`2b317e87afca01eb3f00ce7723e852a76137b7667f6fd14062e6d33f2f32b921`。
- 两个 APC repeat 都回显对应 request ID，prompt 为 2048 tokens、输出为 32 tokens、零请求错误；
  `trace-00052/53`的 prompt SHA256 相同，而 output SHA256 分别为
  `7a6c18b7bf6d19dee4df56a818b541874ef8e377bfc77139b6a83ab9079015dc`和
  `bfb0033b166ac53990318c69015547a35ec0fa1ca7b6abed17ed6b82c6d61194`。

## 可归因范围与限制

本定点排除了 trace 行/数组错位、请求 ID 错配、prompt/output token 截断和 native 无 APC 重算。
它证明在上述默认 vLLM 配置下，真实 APC 命中会影响该 pair 的严格输出确定性；不能单独证明
FlashAttention、vLLM APC 实现或模型数值路径中的哪一层是根因，更不能归因于 SAVER payload。

此前完整 80 请求 mixed trace 中 APC、vLLM 原生 CPU offload 和 SAVER 路径均出现严格失败；本次仅将
其中 APC 的`52/53`失败缩小为直接、可复核的 APC 命中现象。独立`tier_stress`物理三级功能资格仍有效，
但不反驳该 multi-prefix strict-digest 失败。

没有任何性能结论：诊断没有吞吐搜索、SLO goodput、跨模式对照、SSD 外部恢复或资源收益比较。因此不得
报告性能提升、不弱于基线、三级性能、Pareto 改进或 2048/4096 正式结果。

## 下一步

1. 保持严格 digest 门禁，不删除 pair、不调低压力、不关闭 APC/MLT/验证来取得通过，也不改 SAVER
   生命周期或数据面。
2. 评审一个可逆的同 pair attention-backend 定位（保持 chunked prefill 默认值）；若配置不受支持或
   仍失败，保留工件并停止将该方向解释为修复。
3. 在 APC 严格门禁有可接受的根因/修复证据前，不运行 4096、完整矩阵、策略/压缩/MLT 收益实验。
4. 参见`docs/reproduction.md`的 trace-pair 用法和
   `docs/analysis/2026-07-17-adaptive-workload-benchmark-audit.md`的正确性/证据边界。
