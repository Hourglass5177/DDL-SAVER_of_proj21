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

## 当前状态（2026-06-25）

当前分支：`gzy`。最新全量回归：

```bash
python -m pytest -q
# 440 passed, 93 warnings
```

### ✅ 已完成

- **SAVERConnector真实系统闭环**：Qwen3-1.7B + vLLM 0.23.0完整验证，save→命中→metadata→回填→HTTP 200全链路打通。
- **请求门控**：scheduler_patch抑制APC，SAVER优先提供外部KV（External hit rate 46%）。
- **Async保存**：后台线程池消除~12,500次同步文件I/O（async_saver.py）。
- **48配置benchmark矩阵**：Qwen3-1.7B × 3 context × 3 GPU压力 × 2输出 × 3模式对比。
- **外部基线**：LMCache CPU + vLLM APC正式对比数据（见`tmp/saver_bench/analysis_report.json`）。
- **8队竞品审计**：HotMigrate、3384、Dogeheads/KVHC等全面分析（`docs/audit/`）。
- **P0/P1/P2代码修复**：异步保存、metadata缓存、块生命周期、GPU自动检测、裸except精确化等。
- **SAVER-native v2控制面骨架**：新增`src/saver/runtime/`，包含catalog、movement scheduler、admission policy、online policy engine；新增`SAVERConnectorV2`入口和`--connector-mode saver-v2`。
- **SAVER-v2入口smoke**：`python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18920`已通过，12/12请求成功，输出exact match。
- **SAVER-v2内存payload store**：v2单进程smoke不再写`.pt`文件，`pt_files_added: 224 -> 0`，同配置12/12请求成功。
- **内存store审查修复**：修复跨实例complete cache陈旧问题，增加容量/LRU控制，并把内部payload包装为LMCache `TensorMemoryObj`风格对象。
- **SAVER-v2块级批量load接口**：v2新增`load_block_layers()`并改为block-major load，真实smoke 12/12成功、exact match、`pt_files_added=0`。
- **SAVER-v2正确性修复**：034阶段修复request生命周期、catalog加锁、packed布局完整性、SSD layer-key迁移、copy adapter语义和加载策略随机性；`python -m pytest -q`为448 passed，最新`saver-v2` smoke 12/12成功、exact match、`pt_files_added=0`。
- **异步保存计数修复**：保存成功回调用于更新runtime和FTRL计数，避免临时list计数器无法回写。
- LMCache兼容路径保留作策略试验台和外部基线。

### ⚠️ 待完成

- Async保存优化后的benchmark重跑验证。
- v2性能数据面替换：packed payload、C++ batch copy和LMCache-derived `multi_layer_kv_transfer`已经有实验边界，但默认关闭，必须先做CUDA形状测试和小矩阵验证。
- SSD层真实长压测和SSD load性能验证。
- 消融实验（gate off, FTRL off, SSD off）。
- 比赛PPT、演示视频、系统开销报告。

## 代码结构

| 路径 | 作用 |
|------|------|
| `src/saver/` | 自有三级存储系统，核心重构主线 |
| `src/saver/runtime/` | SAVER-native v2控制面 |
| `src/saver/dataplane/` | LMCache-derived数据面适配边界 |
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

SAVER-native v2入口是：

```bash
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa \
  --policy proj21-lru \
  --connector-mode saver-v2 \
  --model Qwen/Qwen3-1.7B \
  --gpu 0.55
```

注意：`saver`是v1真实系统基线，`saver-v2`目前完成控制面、入口、单进程内存payload store、块级批量load接口和034正确性修复。packed payload、C++ batch copy和LMCache `multi_layer_kv_transfer`仍是显式opt-in实验路径，不是默认稳定数据面。

## 下一步

1. 将`CpuTensorPayloadStore`内部clone改为LMCache `TensorMemoryAllocator`或`PinMemoryAllocator`分配。
2. 在`SAVERConnectorV2._copy_to_kv_cache()`下接入可替换GPU copy adapter，逐步替换为LMCache/vLLM GPU connector批量copy。
3. 跑小矩阵benchmark，对比`lmcache-cpu`、`apc`、`saver`、`saver-v2`。
4. 接入SSD真实stage/demote/load路径。
5. 做系统开销记录：迁移字节数、CPU RSS、GPU显存、SSD读写延迟、策略计算开销。

## 硬边界

- 不修改vLLM源码，优先通过`KVConnectorBase_V1`接口集成。
- 只能宣称v1已完成真实Qwen端到端闭环和48配置benchmark；v2已完成多轮smoke，但尚未完成完整矩阵性能重测。
- 不能把LMCache策略benchmark收益当成自有三级存储收益。
- 不能把vLLM APC的`cached_tokens`当成SAVER命中率。
- `docs/handoff/`、`CLAUDE.md`、`AGENTS.md`等本地交接/agent文件默认被`.gitignore`忽略，不应直接用于比赛远程提交。
- commit信息只能用`feat:`、`fix:`、`test:`、`docs:`等前缀，禁止`Co-Authored-By`、`AI`、`Claude`、`agent`字样。

更多交接细节见`docs/handoff/current.md`和`docs/handoff/model-handoff.md`。
