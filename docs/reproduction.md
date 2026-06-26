# 复现说明

本文只描述当前主线复现方式。早期模拟器、LMCache策略插件、APC/offload最小实验和旧benchmark脚本已经归档到`archive/legacy/`，不再作为默认复现入口。

## 环境

```bash
conda activate proj21-vllm
python --version
python -m pip show vllm lmcache torch
```

首次搭建：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

WSL2下GPU检查：

```bash
/usr/lib/wsl/lib/nvidia-smi
```

## 测试

当前有效测试集中在`tests/test_saver/`：

```bash
python -m pytest tests/test_saver -q
```

最近结果：

```text
33 passed, 33 warnings
```

全量测试现在只收集当前测试目录，配置见`pytest.ini`：

```bash
python -m pytest -q
```

最近结果：

```text
33 passed, 33 warnings
```

## 真实vLLMsmoke

默认v2入口：

```bash
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

最近结果：

- `num_success=12/12`
- `exact_match=true`
- `pt_files_added=0`
- `payload_mb_added=0.0`
- `avg_ttft_cold_ms=118.95`
- `avg_ttft_warm_ms=71.20`
- `ttft_ratio=0.599`

如果端口冲突，换一个未占用端口即可。

## SSD闸门

```bash
python src/runtime/saver_ssd_gate.py
```

该命令用于评估SSD随机读、顺序读和chunk读延迟，判断SSD是否能进入性能路径。

## 当前数据面

默认`saver-v2`：

- 保存时直接写`KV_2LTD`packed CPUbuffer。
- 默认加载从packed buffer解包连续CPUtensor。
- GPU回填使用`BatchedCppCopyAdapter`，底层是C++`cudaMemcpyAsync`。
- `multi_layer_kv_transfer`仅通过`enable_multi_layer_transfer`显式打开。

重要边界：

- 本轮实测`multi_layer_kv_transfer`默认打开会导致`exact_match=false`，不能作为默认路径。
- 旧LMCache策略插件、模拟器和旧benchmark已归档，不参与当前复现。
- 模型权重、运行日志、trace和大型结果文件不提交Git。

## 失败排查顺序

真实smoke失败时，优先查：

1. `register_kv_caches()`收到的layer names和KVcache shape。
2. `save_kv_layer()`收到的layer name、`kv_layer.shape`和block id。
3. `build_connector_meta()`生成的`SAVERConnectorMetadata`。
4. `start_load_kv()`读取的metadata和实际loaded数量。
5. `CpuTensorPayloadStore.known_layers()`、`stats()`、`load_block_layers()`和`load_packed_block()`。
