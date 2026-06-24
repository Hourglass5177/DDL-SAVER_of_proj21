# DDL-SAVER：面向AI推理负载的异构存储管理系统优化

2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道，赛题`proj21`。

DDL-SAVER = Data-Driven Layered Scenario-Adaptive Versatile Eviction, Reloading and Reduction。

## 项目目标

构建GPU显存、CPU内存、SSD外存三级异构KV Cache存储系统，面向长上下文、多轮对话、RAG和agent工作流优化：

- 驱逐：决定哪些KV block留在GPU、降到CPU或落到SSD。
- 加载：决定什么时候把CPU/SSD中的KV block拉回GPU。
- 预取：根据prefix和请求模式提前准备可能复用的KV block。
- 压缩/稀疏化：减少KV Cache占用和传输量。

当前比赛主线已经从“在LMCache上写策略插件”转向“自有三级存储系统+vLLM Connector集成”。模拟器和LMCache路径仍保留，用作策略试验台和外部基线。

## 当前状态（2026-06-24 深夜）

当前分支：`gzy`。最新全量回归：

```bash
python -m pytest -q
# 428 passed, 93 warnings
```

### ✅ 已完成

- **SAVERConnector真实系统闭环**：Qwen3-1.7B + vLLM 0.23.0完整验证，save→命中→metadata→回填→HTTP 200全链路打通。
- **请求门控**：scheduler_patch抑制APC，SAVER优先提供外部KV（External hit rate 46%）。
- **Async保存**：后台线程池消除~12,500次同步文件I/O（async_saver.py）。
- **48配置benchmark矩阵**：Qwen3-1.7B × 3 context × 3 GPU压力 × 2输出 × 3模式对比。
- **外部基线**：LMCache CPU + vLLM APC正式对比数据（见`tmp/saver_bench/analysis_report.json`）。
- **8队竞品审计**：HotMigrate、3384、Dogeheads/KVHC等全面分析（`docs/audit/`）。
- **P0/P1/P2代码修复**：异步保存、metadata缓存、块生命周期、GPU自动检测、裸except精确化等。
- LMCache兼容路径保留作策略试验台和外部基线。

### ⚠️ 待完成

- Async保存优化后的benchmark重跑验证。
- SSD层端到端loading（connector当前仅用CPU层）。
- 消融实验（gate off, FTRL off, SSD off）。
- 比赛PPT、演示视频、系统开销报告。

## 代码结构

| 路径 | 作用 |
|------|------|
| `src/saver/` | 自有三级存储系统，核心重构主线 |
| `src/integration/vllm/` | vLLM `KVConnectorBase_V1`适配层 |
| `src/policy/` | LMCache策略兼容层，保留作为基线和策略复用 |
| `src/runtime/` | smoke、benchmark、serve包装、SSD闸门 |
| `src/simulator/` | 轻量策略模拟器 |
| `tests/test_saver/` | 三级存储、block planner、connector payload单元测试 |
| `docs/handoff/` | 本地交接文档，默认不提交远程 |
| `docs/progress/` | 阶段进度记录 |
| `docs/contest/` | 比赛要求材料 |

## 环境

真实推理环境使用conda环境`proj21-vllm`：

```bash
conda activate proj21-vllm
python --version
python -m pip show vllm lmcache torch
```

当前已验证版本：

- Python 3.12
- vLLM 0.23.0
- LMCache 0.4.7
- WSL2 RTX 4060 Laptop 8GB，CUDA可通过`/usr/lib/wsl/lib/nvidia-smi`查看

首次搭建可参考：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

WSL2注意：

- `nvidia-smi`用`/usr/lib/wsl/lib/nvidia-smi`。
- 多次vLLM启动后可能出现GPU显存泄漏，必要时在Windows中执行`wsl --shutdown`后重开。
- WSL2运行vLLM优先使用项目脚本，它们会设置`VLLM_HOST_IP=127.0.0.1`、`GLOO_SOCKET_IFNAME=lo`、`NCCL_SOCKET_IFNAME=lo`等变量。

## 常用命令

启动前检查：

```bash
git status --short --branch
sed -n '1,220p' docs/handoff/current.md
```

全量测试：

```bash
python -m pytest -q
```

SAVER三级存储相关测试：

```bash
python -m pytest tests/test_saver -q
```

Connector文件载荷正命中和KV回填测试：

```bash
python -m pytest tests/test_saver/test_connector_payload.py -q
```

SSD闸门：

```bash
python src/runtime/saver_ssd_gate.py
```

模拟器：

```bash
python -m src.simulator.cli --list-traces
./scripts/run_simulator.sh --gpu-blocks 4 --cpu-blocks 8 --storage-blocks 16 --steps 32 --working-set 12
```

普通Qwen vLLM smoke：

```bash
./scripts/run_qwen_vllm_smoke.sh \
  --max-model-len 512 \
  --max-tokens 8 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling
```

LMCache CPU/file offload smoke见`docs/reproduction.md`第8节。

SAVERConnector benchmark入口是：

```bash
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa \
  --policy proj21-lru \
  --connector-mode saver \
  --model Qwen/Qwen3-1.7B \
  --gpu 0.55
```

注意：上面命令是入口，不代表当前已经完成真实性能验证。真实下一步是先做短prompt重复prefix smoke，再跑正式benchmark。

## 下一步

1. 真实Qwen/vLLM重复prefix smoke：用SAVERConnector跑两轮相同prefix请求，确认`get_num_new_matched_tokens()`、`build_connector_meta()`、`save_kv_layer()`、`start_load_kv()`在完整引擎路径中一致。
2. 若smoke失败，优先打印/记录真实`scheduled_new_reqs`、layer name、KV cache tensor shape、block id，修正metadata适配，不要猜。
3. smoke通过后跑小矩阵benchmark，对比`connector-mode=lmcache`和`connector-mode=saver`。
4. 加入LMCache原生LRU和vLLM APC外部基线。
5. 做系统开销记录：迁移字节数、CPU RSS、GPU显存、SSD读写延迟、策略计算开销。

## 硬边界

- 不修改vLLM源码，优先通过`KVConnectorBase_V1`接口集成。
- 不能宣称“真实Qwen端到端收益已验证”；目前只完成单元测试机制闭环。
- 不能把LMCache策略benchmark收益当成自有三级存储收益。
- 不能把vLLM APC的`cached_tokens`当成SAVER命中率。
- `docs/handoff/`、`CLAUDE.md`、`AGENTS.md`等本地交接/agent文件默认被`.gitignore`忽略，不应直接用于比赛远程提交。
- commit信息只能用`feat:`、`fix:`、`test:`、`docs:`等前缀，禁止`Co-Authored-By`、`AI`、`Claude`、`agent`字样。

更多交接细节见`docs/handoff/current.md`和`docs/handoff/model-handoff.md`。
