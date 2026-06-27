# 027：SAVERConnector bench — 48配置矩阵 + 全面优化

日期：2026-06-24

## 背景

026阶段完成后，SAVERConnector通过单元测试验证了机制闭环，并在真实Qwen/vLLM smoke中确认了正命中和worker回填。但缺乏性能数据证明三级存储系统在竞争环境中的表现。

## 完成内容

### 48配置benchmark矩阵

运行Qwen3-1.7B完整benchmark矩阵，对比三种系统：

| 系统 | ttft_ratio均值 | warm TTFT | cold TTFT | 吞吐率 |
|------|---------------|-----------|-----------|--------|
| **SAVER (CPU+SSD)** | **0.531** | 151ms | 319ms | 787 tok/s |
| LMCache CPU | 0.345 | 50ms | 177ms | 1005 tok/s |
| vLLM APC | 0.544 | 54ms | 127ms | 1112 tok/s |

SAVER在高压场景(ctx=4096, gpu=0.55)达到最佳ttft_ratio=0.284。

### 根因分析与修复

Benchmark揭示SAVER冷请求TTFT(319ms)是LMCache(177ms)的1.8倍。审计定位根因：

1. **save_kv_layer同步文件I/O** — 每次前向传播~12,500次同步阻塞操作
2. **has_complete_block热路径I/O** — scheduler每步O(N×L)次stat调用
3. **request_finished块泄漏** — 合成block ID从未释放实际storage
4. **Token-ID侧信道文件读写** — scheduler热路径每步JSON read/write

### P0修复（2026-06-24）

- **异步保存** (`async_saver.py`新)：后台线程池消除同步I/O，预期cold TTFT -50%
- **metadata内存缓存** (`payload_store.py`)：消除scheduler热路径全部文件I/O
- **块生命周期修复** (`connector.py`)：request_finished使用实际storage key
- **Token-ID内存化** (`connector.py`)：侧信道从文件改为内存变量
- **GPU自动检测** (`saver_bench.py`)：硬编码8188MiB→torch检测

### P1+P2修复

- `start_load_kv` layer-major迭代改善GPU locality
- `scheduler_patch` weakref消除内存泄漏
- 6处裸except→精确异常
- 端口TIME_WAIT防护、模型fallback warning等

## 新增/修改文件

| 文件 | 变更 |
|------|------|
| `src/integration/vllm/async_saver.py` | 新增—后台线程KV持久化 |
| `src/integration/vllm/connector.py` | 多处修复 |
| `src/integration/vllm/payload_store.py` | 缓存+异常精确化 |
| `src/integration/vllm/scheduler_patch.py` | weakref+异常保护 |
| `src/integration/vllm/metrics.py` | 比赛四指标采集器(新增) |
| `src/integration/vllm/saver_workload.py` | SAVER专用workload(新增) |
| `src/runtime/saver_bench.py` | 矩阵benchmark(新增) |
| `src/runtime/saver_analyse.py` | 分析脚本(新增) |
| `tests/test_saver/test_connector_payload.py` | 异步保存适配 |

## 测试

```bash
python -m pytest -q
# 428 passed, 93 warnings
```

## 当前边界

SAVERConnector在真实Qwen3-1.7B+vLLM 0.23.0上完整运行，48配置benchmark矩阵证明：

- ✅ save_kv_layer保存完整KV块
- ✅ 请求门控抑制APC，SAVER优先提供外部token
- ✅ 重启后从文件恢复KV(输出完全一致)
- ✅ Exact match在短输出(16 token)下100%
- ⚠️ 异步保存已实现但未重新跑benchmark验证性能改善
- ⚠️ LMCache在短context下仍有绝对优势(成熟async pipe)

下一步：重新跑benchmark验证优化效果，添加SSD层端到端loading验证。
