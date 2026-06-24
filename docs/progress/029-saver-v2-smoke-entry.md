# 029：SAVER-v2入口smoke验证

日期：2026-06-25

## 背景

028阶段新增了`SAVERConnectorV2`和`--connector-mode saver-v2`，但只在`proj21_lmcache_bench.py`中接入。进入真实smoke前发现专用`saver_bench.py`还不能选择v2，且按文档方式直接执行时会因仓库根目录未加入`sys.path`导致`ModuleNotFoundError: No module named 'src'`。

## 本次改动

- `src/runtime/saver_bench.py`支持`--connector-mode saver-v2`。
- smoke模式不再强制把用户选择的connector改回`saver`。
- 矩阵模式加入`saver-v2`，后续可并行比较`saver`、`saver-v2`、`lmcache-cpu`、`apc`。
- 直接执行`saver_bench.py`时自动把仓库根目录加入`sys.path`。

## 验证命令

```bash
python src/runtime/saver_bench.py --help | rg -n "saver-v2|connector-mode|smoke"
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18920
```

## smoke结果

配置：

```text
model: Qwen/Qwen3-1.7B
context_len: 1024
gpu_util: 0.65
output_len: 16
connector_mode: saver-v2
num_fillers: 10
```

结果：

```text
num_requests: 12
num_success: 12
num_errors: 0
validation.exact_match: true
cache_hit_rate_warm: 0.8058
avg_ttft_cold_ms: 185.37
avg_ttft_warm_ms: 151.50
ttft_ratio: 0.8173
pt_files_added: 224
payload_mb_added: 14.55
```

## 结论

`SAVERConnectorV2`入口已经能穿过真实Qwen/vLLM smoke，输出正确。当前性能仍受v1文件payload路径限制，224个`.pt`文件说明热路径尚未替换。下一步应开始LMCache-derived数据面改造：用MemoryObj/GPU connector/CPU backend批量路径替代逐block/layer文件I/O。
