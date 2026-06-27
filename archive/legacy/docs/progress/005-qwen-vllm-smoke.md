# 005：Qwen3-0.6B普通vLLM推理

- 日期：2026-06-19
- 阶段：Linux真实基线普通vLLM推理

## 目标

验证WSL2中的`proj21-vllm`环境能使用vLLM加载`Qwen/Qwen3-0.6B`并完成一次最小生成，为后续vLLMAPC、LMCacheConnector和KVCacheEvents采集建立可运行入口。

## 运行入口

项目新增最小smoke脚本：

```bash
./scripts/run_qwen_vllm_smoke.sh \
  --max-model-len 512 \
  --max-tokens 8 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling
```

脚本默认把vLLM分布式初始化绑定到本地回环接口：

- `VLLM_HOST_IP=127.0.0.1`
- `GLOO_SOCKET_IFNAME=lo`
- `NCCL_SOCKET_IFNAME=lo`

这样可以避免WSL2代理/TUN网卡导致vLLM选择`198.18.0.1`之类的虚拟地址后卡住。

## WSL2workaround

vLLM0.23.0的V1GPUrunner会在普通推理路径中使用UVA-backedstagingbuffer。vLLM检测到WSL后默认认为pinmemory不可用，导致初始化时报错：

```text
RuntimeError: UVA is not available
```

本机实测PyTorch可以成功执行`torch.empty(1,pin_memory=True)`。因此`src/runtime/qwen_vllm_smoke.py`在WSL2中默认启用一个仅限当前Python进程的workaround：

1. 设置`VLLM_ENABLE_V1_MULTIPROCESSING=0`，避免补丁丢到子进程外。
2. 临时覆盖vLLM的WSL检测，使`is_pin_memory_available()`和`is_uva_available()`重新返回可用。
3. 不修改conda环境中的第三方vLLM源码。

这个workaround只用于WSL2轻量验证。正式实验仍应优先在原生Ubuntu或实验室Linux机器上复验。

## 验证结果

命令：

```bash
env PATH='/home/hourglass5177/miniconda3/envs/proj21-vllm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' \
  ./scripts/run_qwen_vllm_smoke.sh \
  --max-model-len 512 \
  --max-tokens 8 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling
```

关键输出：

```json
{
  "model": "Qwen/Qwen3-0.6B",
  "prompt": "用一句话解释KV Cache是什么。",
  "output": "KV Cache是用于存储和检索键",
  "max_model_len": 512,
  "max_tokens": 8,
  "temperature": 0.2,
  "wsl_uva_workaround": true,
  "enforce_eager": true,
  "async_scheduling": false,
  "load_seconds": 87.158,
  "generate_seconds": 0.292,
  "total_seconds": 87.449
}
```

初始化日志显示：

- 模型架构解析为`Qwen3ForCausalLM`。
- 权重大小约`1.40GiB`，加载后模型占用约`1.12GiB`GPU显存。
- 可用KVcache内存约`3.0GiB`。
- GPUKVcache容量约`28032tokens`。
- 512token/request下最大并发约`54.75x`。

## 当前结论

Qwen3-0.6B普通vLLM推理已在WSL2中跑通，但使用了WSL2专用workaround和eager模式。下一步可以进入vLLMAutomaticPrefixCaching最小复用实验：构造两个共享长prefix的请求，比较第二次请求的TTFT、日志和KVcache命中行为。

