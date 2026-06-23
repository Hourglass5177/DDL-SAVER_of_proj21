# 实验室Ubuntu 4060Ti 16GB — Claude任务清单

> 此文件在WSL2笔记本上编写，手动迁移到实验室机器后供实验室Claude使用。

## 给实验室Claude的提示词

将以下内容发送给实验室机器上的新Claude Code会话：

---

```
请先阅读以下文件建立项目全貌认知：

## 必读（按顺序）
1. CLAUDE.md — 项目说明、工作原则
2. docs/handoff/current.md — 完整交接文档
3. docs/handoff/common-mistakes.md — 30+条易错点速查（必读！特别是第9、10章）
4. docs/development-plan.md — 模块划分、分阶段工作流
5. docs/design.md — 架构设计
6. docs/audit/comprehensive-review-2026-06-23.md — 全面审计报告（比赛评分卡）

## 补充参考
7. docs/test/batch2-scenario-comparison.md — 108组分场景对比
8. docs/test/benchmark-matrix.md — 当前测试矩阵

## 环境
- 分支：gzy
- 实验室机器：Ubuntu原生Linux, RTX 4060 Ti 16GB
- 需要创建conda环境（见下方"环境部署"）
- Qwen3-1.7B需下载到~/.cache/huggingface/hub/

## 当前状态
- 324测试通过（WSL2上已验证）
- Tag管道修复、成本模型校准、Hybrid维度修复均已完成
- 批跑脚本experiments/run_batch_core.py已含BASELINES基线模式
- batch2 108组数据在WSL2 8GB上完成，需在16GB上重新验证

## 工作原则
- 不修改vLLM源码
- commit用feat:/fix:/test:/docs:前缀，禁止Co-Authored-By/Claude/AI字样
- 中文思考和回复，中西文间不加空格
- 每次重大修改后更新AI使用记录、进度文档、交接文档
```

---

## 环境部署（在实验室机器上手动执行）

### 1. 克隆仓库
```bash
git clone https://gitlab.eduxiji.net/T2026104879911556/project3136859-389485.git proj21
cd proj21
git checkout gzy
git pull origin gzy
# 密码：toomanyDDLs555
```

### 2. 创建conda环境
```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
uv pip install aiohttp psutil
```

### 3. 下载模型
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
```

### 4. 验证环境
```bash
python -c "import torch; print(torch.cuda.is_available())"  # 必须True
python -c "import vllm; print(vllm.__version__)"            # 0.23.0
python -c "import lmcache; print(lmcache.__version__)"      # 0.4.7
python -m pytest tests/ -q                                   # 324 passed
```

### 5. WSL2 vs 原生Linux差异

**删除/修改**：
- `src/runtime/_vllm_serve_wsl.py`中的UVA workaround不适用于原生Linux
- 批跑和环境变量中不再需要`VLLM_HOST_IP=127.0.0.1`和`VLLM_ENABLE_V1_MULTIPROCESSING=0`
- `nvidia-smi`路径是`/usr/bin/nvidia-smi`（不是WSL2的`/usr/lib/wsl/lib/nvidia-smi`）

**需要修改的文件**：
- `experiments/run_batch_core.py`中的`nvidia-smi`路径
- `experiments/run_batch_core.py`中的GPU内存检查（16GB vs 8GB）
- `src/runtime/proj21_lmcache_bench.py`中`build_server_cmd`的`_vllm_serve_wsl`模块引用

---

## 任务清单（按优先级）

### 🔴 任务1：环境验证（~30min）
1. 完成环境部署（见上）
2. 确认324测试通过
3. 跑一次最小benchmark验证端到端：
```bash
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa --policy proj21-lru \
  --model Qwen/Qwen3-1.7B --max-model-len 4096 --max-tokens 16 \
  --gpu-memory-utilization 0.55 --doc-tokens 2500 --num-queries 6 \
  --lmcache-cpu-gb 0.3 --arrival-mode fixed --port 19500
```
预期：TTFT>0, cache_hit_rate>0, 12/12 ok

### 🔴 任务2：跑外部基线（~30min）
```bash
# 修改 run_batch_core.py 的 GPU_MiB 从 8188 改为 16384
# 然后跑基线（LMCache原生LRU，无Proj21Connector）
python experiments/run_batch_core.py
# 批跑会自动先跑9组BASELINE，再跑108组策略矩阵
```

### 🔴 任务3：跑完整Batch3矩阵（~4h）
同上命令，批跑自动执行。

### 🟡 任务4：16GB高压力测试
利用16GB显存跑更极限的压力配置：
```bash
# 修改BASE_ARGS中gpu_memory_utilization=0.35（极限低压）
# 修改doc_tokens=5000（更长文档）
# 跑核心策略对比
```

### 🟡 任务5：系统开销分析
跑完数据后，分析CPU%/RSS delta/context_extension/acess_latency，写文档。

### 🟢 任务6：文档更新
更新handoff、progress、results-catalog反映16GB数据。

---

## 16GB vs 8GB 配置调整

| 参数 | WSL2 (8GB) | 实验室 (16GB) | 说明 |
|------|-----------|-------------|------|
| GPU_MiB | 8188 | **16384** | `run_batch_core.py`中硬编码 |
| gpu_util | 0.55 | **0.35-0.40** | 16GB可以压更低 |
| doc_tokens | 2500 | **4000-5000** | 更高压力 |
| CPU cache | 0.3GB | 0.3GB | 保持 |
| max_gpu_tokens_est | ~9300 | ~25000+ | 上下文扩展因子需重算 |

---

## 注意事项

1. **原生Linux不需要WSL2 workaround**：去掉`VLLM_HOST_IP`/`GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME`/`VLLM_ENABLE_V1_MULTIPROCESSING`
2. **UVA在原生Linux上可用**：`_vllm_serve_wsl.py`中的UVA workaround可能引起问题，建议直接用`vllm serve`命令
3. **GPU内存不会泄漏**：原生Linux上fuser -k有效，GPU内存正常释放
4. **Push auth**：实验室机器需要配置git credential（密码：toomanyDDLs555）
