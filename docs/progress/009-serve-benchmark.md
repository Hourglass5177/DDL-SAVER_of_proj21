# 009 — vLLM Serve Benchmark：TTFT/ITL/吞吐/显存 测量

完成日期：2026-06-20

## 目的

完成下一里程碑第7步：记录TTFT、ITL、端到端延迟、tokens/s、GPU显存和CPU内存。

使用vllm serve模式（而非离线API），通过OpenAI-compatible streaming API发送请求，测量每个请求的TTFT/ITL/E2EL/tokens/s，并同时采集GPU和CPU内存快照。

## 方式

新增入口：

- `src/runtime/qwen_vllm_serve_benchmark.py`：benchmark主逻辑，启动vllm serve子进程，发送流式请求，轮询nvidia-smi和psutil采集内存。
- `src/runtime/_vllm_serve_wsl.py`：WSL2专用的vllm serve启动wrapper，在子进程内应用UVA workaround。
- `scripts/run_qwen_vllm_serve_benchmark.sh`：启动脚本，设置WSL网络变量和PYTHONHASHSEED。

支持三种后端（通过`--lmcache-mode`选择）：

- `none`：仅vLLM APC基准
- `cpu`：LMCache LocalCPUBackend
- `file`：LMCache LocalDiskBackend

## 测试参数

```bash
# 所有模式下共用参数
--model Qwen/Qwen3-0.6B
--max-model-len 640
--max-tokens 32
--shared-prefix-tokens 256
--gpu-memory-utilization 0.55
--enforce-eager
--num-requests 2
--temperature 0.2
```

LMCache模式下关闭vLLM内置native connector（使用LMCache 0.4.7 latest connector），file后端使用`tmp/lmcache-file-offload/run-*`作为本次运行的唯一磁盘目录。

## 修复记录

- **MemoryMonitor baseline bug**：`capture_baseline()`调用后结果未存入`_snapshots`，导致baseline取的是线程首轮采样而非请求前的快照。添加`_baseline`属性和`capture_baseline()`方法修复。
- **404模型名称问题**：probe请求使用`"model": "default"`，但vLLM 0.23.0要求实际模型名称。改为使用`args.model`（即`Qwen/Qwen3-0.6B`）。
- **build_kv_transfer_config缺少参数**：函数增加了`use_native_connector`参数，benchmark调用处补充`use_native_connector=False`。

## 结果

### Baseline（仅vLLM APC，无LMCache）

| 指标 | 请求1（store） | 请求2（lookup） |
|------|---------------|----------------|
| TTFT (ms) | 262.3 | 36.7 |
| Mean ITL (ms) | 23.0 | 17.8 |
| E2EL (ms) | 951.8 | 589.4 |
| TPOT (ms) | 22.2 | 17.8 |
| tokens/s | 45.0 | 56.1 |
| output_tokens | 32 | 32 |
| prompt_len | 271 | 270 |

- Speedup（E2EL比）：1.615x
- shared_prefix_tokens: 258
- GPU baseline: 5536 MB, peak: 5536 MB, delta: 0 MB
- CPU baseline: 825.7 MB, peak: 825.7 MB, delta: 0 MB

### LMCache CPU offload

| 指标 | 请求1（store） | 请求2（lookup） |
|------|---------------|----------------|
| TTFT (ms) | 289.2 | 50.2 |
| Mean ITL (ms) | 24.4 | 20.1 |
| E2EL (ms) | 1021.8 | 674.5 |
| TPOT (ms) | 23.6 | 20.1 |
| tokens/s | 42.3 | 49.7 |

- Speedup（E2EL比）：1.515x
- GPU baseline: 5562 MB, peak: 5562 MB, delta: 0 MB
- CPU baseline: 825.7 MB, peak: 825.7 MB, delta: 0 MB
- between_requests_sleep: 3s

### LMCache file offload

| 指标 | 请求1（store） | 请求2（lookup） |
|------|---------------|----------------|
| TTFT (ms) | 213.9 | 87.9 |
| Mean ITL (ms) | 25.4 | 25.9 |
| E2EL (ms) | 996.5 | 865.9 |
| TPOT (ms) | 25.4 | 25.1 |
| tokens/s | 39.4 | 39.8 |

- Speedup（E2EL比）：1.151x
- GPU baseline: 5559 MB, peak: 5559 MB, delta: 0 MB
- CPU baseline: 825.8 MB, peak: 825.8 MB, delta: 0 MB
- between_requests_sleep: 5s
- File backend第二个请求前几个ITL值明显偏高（~75ms），反映磁盘读取延迟

## 分析

1. **三种模式均验证了prefix caching收益**：第二个请求TTFT均显著低于第一个请求，baseline下TTFT加速7.1x。
2. **Baseline APC最快**：第二个请求TTFT仅37ms，E2EL加速1.615x。APC在GPU内部缓存，无额外数据移动开销。
3. **CPU offload表现良好**：第二个请求TTFT 50ms，相比baseline仅增加13ms。第一个请求因LMCache store略慢约70ms。
4. **File offload受磁盘IO影响**：第二个请求TTFT 88ms（比CPU多38ms），且前几个ITL值约75ms（vs正常~25ms），说明从磁盘取回KV cache引入了可观测的延迟。
5. **内存变化为零**：Qwen3-0.6B模型小（1.12 GiB），256-token前缀产生的KV cache也很小（约2.6M参数×256 tokens×2 bytes≈少量MB），GPU和CPU内存峰值与baseline无差异。
6. **num_cached_tokens始终为null**：vLLM completions streaming API未在usage中返回该字段，后续需检查chat completions API或添加`--enable-prompt-tokens-details`标志。

## 结论

- 下一里程碑第7步已完成。
- vllm serve模式已确认可用于benchmark采集TTFT/ITL/吞吐/内存指标。
- 当前小模型+短前缀不适合展示LMCache在内存容量和带宽方面的优势；后续在1.7B模型、更长前缀和更多请求下复验。
- 文件`src/runtime/qwen_vllm_serve_benchmark.py`（含`_vllm_serve_wsl.py`和启动脚本）已作为可复用benchmark工具提供。

## 下一步

- 后续在非WSL2环境（原生Ubuntu或实验室机器）去掉UVA workaround复验。
- 将benchmark扩展为支持更多请求、更长前缀和更高并发。
- 切换到chat completions API或添加`--enable-prompt-tokens-details`以获取`num_cached_tokens`。
- 开始阶段2（Connector接口与trace对齐）。
