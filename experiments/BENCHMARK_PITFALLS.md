# Benchmark 踩坑记录

记录AutoDL原生Linux动态实例上DDL-SAVER benchmark遇到的问题和修复。正式环境只规定不低于RTX4090级别、24GiB显存和90GiB系统内存；实际设备配置必须以每次run artifact为准，本文经验不绑定某一GPU型号。

## 环境记录规则

- GPU/显存: 每次运行实时记录，不固定型号
- CPU/RAM/SSD: 每次运行实时记录
- Driver/CUDA/ROCm: 每次运行实时记录
- vLLM: 0.23.0
- 用户: coder (非root)
- 模型: Qwen3-4B (8GB, 主力), Qwen3-1.7B (3.5GB, 基线)

---

## 1. HF 缓存权限问题

**症状**: vLLM 服务器启动时 `PermissionError: /root/autodl-tmp/huggingface/hub`

**根因**: HuggingFace 模型首次由 root 用户下载到 `/root/autodl-tmp/huggingface/hub/`（默认路径），当前用户 coder 无写权限。后续即使是读操作，huggingface_hub 库也会尝试创建 lock 文件。

**修复**: 
- 将 `HF_HOME` 指向 repo 内的 `.hf_cache/` 目录（coder有完全权限）
- `saver_bench.py` 的 `_start_server` 函数中自动设置 `env["HF_HOME"] = str(_REPO_ROOT / ".hf_cache")`
- **教训**: 不要依赖系统默认 HF 路径。手动启动 vLLM 时必须显式设置 `HF_HOME` 或使用 `saver_bench.py` 封装

---

## 2. HuggingFace 网络不可达

**症状**: 
- vLLM 服务器启动时 `Error retrieving file list: [Errno 99] Cannot assign requested address`
- **benchmark 客户端卡死**：只输出一个 `.` 后无限等待，无错误日志，GPU 0% 利用率

**根因**: AutoDL 云电脑位于中国境内，huggingface.co 被 GFW 封锁无法直连。vLLM 服务器子进程通过 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像）可正常访问，但 **benchmark 客户端进程继承了不同的环境变量**（无 `HF_ENDPOINT`）。

**关键坑位**：`AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")` 在 `saver_workload.py:_tokens_for_text()` 中被调用时，运行在 benchmark **客户端**进程（不是 vLLM 服务器子进程）。客户端进程没有 `HF_ENDPOINT` 镜像设置，且 `local_files_only=False`（默认），因此 `from_pretrained` 尝试直连 huggingface.co → **无限阻塞**（不抛异常、不超时）。

**为什么 WSL2 没问题**：WSL2 开发机配有代理，可通过代理访问 huggingface.co。

**为什么之前误判为 LMCache/CUDA hang**：所有模式（native、lmcache-cpu、saver、saver-v2）都卡在同一个点（workload 构建阶段），症状完全一样。没有先用 native 模式隔离测试就假设 LMCache 有问题。

**修复**: 
1. `saver_workload.py` 的 `_tokens_for_text()` 中添加 `local_files_only=True`
2. 5 秒 `signal.SIGALRM` 超时硬守卫
3. Fallback 到本地已有的 Qwen3-4B tokenizer
4. 最终 fallback：char/4 字符估算
5. **教训**: 服务器子进程的环境 ≠ 客户端进程的环境。国内机器上所有 `from_pretrained` 调用都必须加 `local_files_only=True`。
6. **排查教训**: 当所有 connector mode 都出现问题时，先用 `--connector-mode native` 测试以隔离问题范围
7. **网络策略**: 已知被墙网站（huggingface.co）直接用镜像/本地文件；其他国外网站先尝试连接+合理超时（5-10s），超时后再找替代方案；国内网站（如 gitlab.eduxiji.net）可直连

---

## 3. 较大模型在历史显存预算下 OOM

**症状**: `ValueError: No memory remaining for KV cache. Consider decreasing gpu_memory_utilization...`

**根因**: 历史实例中，Qwen3-8B FP16权重加上vLLM V1的CUDA context和workspace等额外开销后，分配给KV cache的空间为0。该现象说明不能只按模型权重估算，但具体边界不应外推到5090或其他更高配置实例。

**修复**: 
- 删除 Qwen3-8B（释放 16GB 磁盘空间）
- 改用 Qwen3-4B (8GB)，通过降低 gpu_memory_utilization 制造等效驱逐压力
- 使用较小模型和经当次容量预检确认的`gpu_memory_utilization`制造等效压力
- **教训**: 不要假设模型参数量的简单计算足够。vLLM V1 有额外 ~2GB 开销，必须在规划 GPU 利用率时考虑

---

## 4. GPU 显存僵尸进程 (VLLM::EngineCore)

**症状**: 
- `nvidia-smi` 显示 GPU 显存被占用但无进程列表
- 或 `VLLM::EngineCore` 进程存活但父进程 (API server) 已死
- benchmark 矩阵连续运行时 `Server exited rc=-9` (被 SIGKILL)

**根因**: vLLM 的 multiprocessing worker (`VLLM::EngineCore`) 在父进程被 SIGKILL 后不会自动退出。GPU 显存被 CUDA driver 保留。`pgrep -f "vllm.entrypoints"` 不会匹配 `VLLM::EngineCore` 进程名。

**修复**:
1. `_cleanup_gpu()` 函数增加 kill pattern: `"VLLM::EngineCore"` 和 `"multiprocessing.resource_tracker"`
2. 历史上曾增加`fuser -k /dev/nvidia*`兜底；该做法会误杀同机任务，2026-07-13已由PID+创建时间+进程组登记机制替代
3. 每次 cleanup 后 sleep 3-5s 等待 CUDA driver 异步释放显存
4. **教训**: `VLLM::EngineCore` 是独立的 multiprocessing 进程，必须单独 kill。同一次 `nvidia-smi` 输出中的 "Processes" 列表才是真正占用显存的进程

---

## 5. Benchmark 矩阵中不要手动 kill 进程

**症状**: 矩阵连续多配置全部 `rc=-9` (SIGKILL)

**根因**: 在 benchmark 运行时手动执行 `pkill -f "vllm"` 或 `fuser -k /dev/nvidia*` 会杀死矩阵刚启动的 server 进程。

**修复**: 
- 让 benchmark 矩阵自己管理进程生命周期（`_cleanup_gpu()` + `finally` 清理）
- 只在 benchmark 完全停止后手动清理 GPU
- **教训**: 矩阵循环中的 `proc.send_signal(SIGTERM)` + `_cleanup_gpu()` 已经足够，不要额外干预

---

## 6. UnboundLocalError: proc 未赋值

**症状**: `UnboundLocalError: cannot access local variable 'proc' where it is not associated with a value`

**根因**: `_start_server()` 抛出非 `RuntimeError` 的异常（如 `OSError`）时，`proc` 变量从未赋值。后续 `finally` 块中引用 `proc.send_signal()` 导致崩溃。

**修复**:
1. 在外层 try 前初始化 `proc = None`
2. `except RuntimeError` 改为 `except Exception` 捕获所有异常
3. `finally` 块中加 `if proc is not None` 检查
4. **教训**: `subprocess.Popen` 可能抛出多种异常（`FileNotFoundError`, `OSError`, `PermissionError`），不能只 catch `RuntimeError`

---

## 7. multi_layer_kv_transfer CUDA kernel hang (SAVER 内部，非 LMCache)

**症状**: SAVER v2 在第二个请求时永远挂起（无HTTP响应、无错误日志），`nvidia-smi` 显示 GPU 利用率 0%

**根因**: SAVER 自己 fork 的 `lmcache_derived/gpu_connector.py` 中使用的 `multi_layer_kv_transfer` CUDA kernel 在 CUDA 13.0 + driver 580.82.07 组合下挂死。**这是 SAVER 内部代码路径的问题，不是 LMCache 的问题。** LMCache 0.4.7 自身在 CUDA 13.0 + driver 580 上完全正常（已验证：lmcache-cpu smoke 22/22 success，multi_round 106/106 success）。

**当时修复**: legacy WSL路径改用`_load_packed_blocks_unpack` + `BatchedCppCopyAdapter`。2026-07-14新`saver-offload`改为`--mlt-mode auto|on|off`：`auto`必须通过能力门禁和CUDA启动自检；WSL明确选择`wsl-safe-copy`，原生Linux门禁失败才回退native handler。本条历史行为不得作为当前默认配置。

**教训**: 
- CUDA kernel 兼容性测试必须在目标驱动/CUDA版本上进行
- 先排除外部依赖问题再排查自己代码（用 native/lmcache-cpu 做对照）
- 始终保留 fallback 路径（如 BatchedCppCopyAdapter）

---

## 8. PinMemoryAllocator 内存损坏（clone地址注入）

**症状**: 不定时 CUDA 错误、segfault 或数据损坏

**根因**: `_free_if_allocator_backed()` 和 `_free_any()` 函数在处理 clone()-backed 的 `TensorMemoryObj` 时，fall through 到 `PinMemoryAllocator.free(payload)` 调用。clone() 创建的 tensor 地址在常规 Python 堆上（非 pinned memory pool），该地址被注入 PinMemoryAllocator 的 `AddressManager` free list 后，后续 `allocate()` 可能返回重叠地址，导致数据损坏。

**修复**:
1. `_free_if_allocator_backed`: 删除 class-level allocator fallback，只通过 `payload.parent_allocator.free()` 释放
2. `_free_any`: class-level allocator fallback 前添加所有权检查 `getattr(payload, "parent_allocator", None) is class_allocator`
3. **教训**: clone() 和 PinMemoryAllocator 分配的内存在释放路径上必须严格区分

---

## 9. `_load_packed_blocks_unpack` 死代码 Phase 2

**症状**: `NameError: name 'load_contiguous_to_gpu' is not defined` — 导致第二个请求 HTTP 500

**根因**: Phase 1 解包 packed blocks 并传输后，Phase 2 是从 `_load_packed_blocks_mlt` 复制来的代码但缺少 `load_contiguous_to_gpu` 的 import。第二个请求找到 packed blocks → Phase 1 成功 → Phase 2 `NameError`。

**修复**: 删除 Phase 2 全部代码，仅保留 Phase 1 的 `BatchedCppCopyAdapter` 传输 + GPU sync。

---

## 10. `_save_direct_packed_layer` Fallback 销毁已保存数据

**症状**: 部分 block 的 layer 在加载时缺失（不完全块）

**根因**: Fallback 路径无条件 `pop("_packed")` 并 `_free_any` 销毁 packed buffer。如果 `_save_direct_packed_layer` 成功为部分 layer 写入 packed buffer 后对新 layer 失败，fallback 会销毁整块 packed buffer，丢失已保存的 layer。

**修复**: 删除 fallback 路径中的 `pop("_packed")` 块。保留 packed buffer，新 layer 作为 per-layer entry 存到旁边。

---

## 11. `_enable_packed_payload` 默认值不一致

**症状**: `_save_direct_packed_layer` 与 `try_pack_contiguous` 行为不一致

**根因**: 前者无条件运行（只要有 PinMemoryAllocator），后者受 `config.enable_packed_payload` 管控

**修复**: 
- `CpuTensorPayloadStore` 新增类变量 `_enable_packed_payload = True`
- `save_block_layer` 中添加门控检查
- `clear_global_state()` 重置为 `True`

---

## 12. Matrix 缩进错误 — server 启动后直接 skip

**症状**: 所有 config server HTTP ready 后立即进入下一 config，workload 从未执行，results 文件始终为 `[]`。

**根因**: `_save()`, `_cleanup_gpu()`, `sleep(5)`, `continue` 四行缩进在 `try/except` 外面而非 except 块内，导致 server 成功启动后无条件执行 cleanup+continue。

**同时**: 第二个 `try:` 块（workload 执行）缩进与 `for mode in modes:` 同级，在循环外部。所有 mode 只启动了 server 但从未执行 workload。

**修复**: 修正两处缩进（commit `a4712ad`）。

---

## 13. GPU 饥饿 — vLLM 永不驱逐

**症状**: eviction=1~8，ghost=0，catalog 几乎为空。GPU 利用 9-44%。

**根因链**:
1. `max_model_len=clen+512` 过度预留 32+ blocks/请求
2. `max_num_seqs` 硬 cap=4，但 ctx=1024 时 4×69=276 块仍不满 291 块 GPU
3. benchmark 顺序发送请求 (`await` 逐个)，从不同时并发
4. GPU 永不满 → vLLM 不驱逐 → SAVER save 不触发 → catalog 空 → coordinator 无 block 可驱逐 → Ghost+FTRL 饿死

**修复** (commits `87f4b6f`, `8f5159d`, `84ba7bd`):
- `max_model_len` 缩到 `clen+olen+64`（4 blocks 解码余量）
- `max_num_seqs` 动态计算（目标 GPU≥85%），cap=24
- filler 计数改用 `_compute_filler_counts` 自适应实际容量

---

## 14. GhostTracker 跨实例隔离

**症状**: eviction=8, FTRL=1, 但 ghost=0。`_track_accesses` 被调用 155 次，`record_eviction` 记录 8 条，key 格式匹配，但 `check_ghost` 从未命中。

**根因**: vLLM 为 scheduler 和 worker 角色各创建一个 Connector 实例。每个实例有独立的 Coordinator → EvictionEngine → GhostTracker。Scheduler 侧记录驱逐，Worker 侧检查 ghost — 用的是**不同 GhostTracker 实例**，registry 不互通。

**修复** (commit `40619b7`): GhostTracker 和 FTRLLearner 改为 `SAVEREvictionEngine` 的 class-level 共享单例，所有实例共用同一 registry。

---

## 15. rsplit 截断 block_hash

**症状**: ghost=0 即使所有其他路径正常。

**根因**: `coordinator._evict_tier` 中 `block_key.rsplit("|", 1)[0]` 原意是去掉 `|layer.N` 后缀。但 catalog key 格式为 `BlockKey.storage_key()`（无 layer 后缀），`rsplit` 错误地将最后的 `|block_hash` 截掉。Ghost registry 记录截断的 key，lookup 用完整 key → 永远不匹配。

**修复** (commit `a2cdf5c`): 移除 rsplit，直接用 catalog key。

---

## 14. Packed buffer 层序错位 — exact_match 全灭

**症状**: BUG 10-13 修复后，exact_match 在 gpu≤0.45 时全部 False。recovery 输出垃圾（"boardboard..."）。

**根因**: `_save_direct_packed_layer` 按 `sorted()` **字母序**存 layer：`[0, 1, 10, 11, ..., 19, 2, 20, ...]`。`_load_packed_blocks_unpack` 按 dict **插入序**（数字序 `[0, 1, 2, 3, ...]`）读取。层号 ≥2 全部错位 — layer 2 的数据从 packed buffer 的 layer 10 位置读取。

**修复** (commit `b2e6207`): load 端用 `sorted(layer_names)` 构建索引映射，与 save 端对齐。

---

## 15. MLT kernel 从未启用 — warmTTFT 40x 差距

**症状**: SAVER warmTTFT=2300ms vs LMCache=56ms。load 路径用逐层 clone + cudaMemcpy（224次/request）。

**根因**: `connector_v2.py:_load_request_blocks` 硬编码调用 `_load_packed_blocks_unpack`，从未调用 `_load_packed_blocks_mlt`。后者使用 LMCache `multi_layer_kv_transfer` 单 kernel 处理全部层。

**修复** (commit `77ccc5f`): `_load_request_blocks` 优先调用 MLT，失败时 fallback unpack。实测 load 时间从 224 次 API 调用降至 1 次 kernel launch（~15ms）。

---

## 16. `default_stream.synchronize()` 阻塞 warmTTFT

**症状**: MLT 启用后，gpu=0.50 warmTTFT 仍 2149ms。load 本身只需 15ms。

**根因**: `lmcache_derived/gpu_connector.py` 在 MLT kernel 前调用 `torch.cuda.default_stream().synchronize()`，阻塞 CPU 等待 vLLM prefill 完成（100+ms）。高并发时 queuing 效应放大。

**修复** (commit `426c516`): `synchronize()` → CUDA Event + `stream.wait_event()`，保留 GPU 序但非阻塞。

状态：**已修复但待 matrix 验证**。专用流+event 方案在低并发下 warmTTFT=72ms（接近 LMCache 60ms），高并发待验证。

---

## 17. exact_match 低 gpu 失败、高 gpu 通过（待解决）

**症状**: 
- gpu≤0.40: exact=False, warmTTFT=72ms ✅（快但错）
- gpu=0.50: exact=True, warmTTFT≈2s ❌（对但慢）

**已排除**: 层序错位(BUG14)、MLT 未启用(BUG15)、GPU stream 阻塞(BUG16)、admission gate(已修复)、async_saver 竞态(确认 `.cpu()` 同步)。

**推测**: 低 gpu 时 CPU pool(512MB) 不够大，multi_round 的 filler 填充后强制驱逐 shared prefix block。Ghost+FTRL(27 ghost, 9 ftrl) 已激活但来不及学习。高 gpu 时 queue 效应放大 warmTTFT。

**尝试过但未成功的方案**:
- CPU pool 0.5→1.0GB：改善但 gpu=0.35 时 vLLM OOM（`_check_enough_kv_cache_memory`）
- 强制驱逐 50%/2步→15%/4步：降低 churn 但 Ghost+FTRL 训练样本减少
- 默认流替代专用流：MLT 和 vLLM prefill 串行，warmTTFT 更差

---

## 18. Admission gate 始终不触发

**症状**: admission=0/0（修复前）。

**根因**: 单进程模式 role=WORKER，代码跳过 admission gate。且 `PolicySignals.cpu_pressure=0.0` 硬编码。

**修复** (commit `77ccc5f`): 单进程模式启用 admission + 真实 pressure 计算。现已显示 accepts/rejects。

---

## 19. save_kv_layer 重复保存 + 低 GPU shared prefix 逐出（双指标困境解决）

**症状**:
- gpu=0.40: exact=false 但 warmTTFT=72ms（快但错）
- gpu=0.50: exact=true 但 warmTTFT≈1944ms（对但慢，比 LMCache 慢 25x）

**根因 A — 高 GPU warmTTFT 1944ms**:
vLLM 的 ``@maybe_transfer_kv_layer`` 装饰器在每次前向传播中每层调用 ``save_kv_layer``。SAVER 对每个 block 执行 ``kv_layer[bid].detach().cpu().contiguous()``（36 层×8 blocks = 288 次 GPU 同步/请求）。关键是 **warm recovery 请求也执行全部 288 次 `.cpu()`**，即使其 KV 已在 CPU store 中。SAVER 没有 guard 跳过已存储 block 的重复保存。

**根因 B — 低 GPU exact_match=false**:
CPU pool（1GB ≈ 728 blocks）被 multi_round filler 淹没（~43 fillers/round，~2,752 唯一 block 引用）。shared prefix block 在 recovery 可复用前被逐出。Ghost+FTRL 冷启动+15% 探索率+无 per-block 学习能力 = 跟不上。

LMCache 避免了根因 A：使用 ``multi_layer_kv_transfer`` 在专用流上异步传输，256-token chunk（少 16× 传输），页锁定内存。

**修复** (commit `840ae41`):

| Fix | 文件 | 改动 |
|-----|------|------|
| 1A: 跳过已存储 block 重复保存 | `connector.py:save_kv_layer` | ``if sk in self._stored_block_keys: continue`` |
| 1C: 跳过整个 save_kv_layer | `connector.py:save_kv_layer/start_load_kv/request_finished` | ``_skip_save_request_ids`` set |
| 2A: 按 token 位置分级保护 | `coordinator.py:_evict_tier` | prefix 3×, body 2×, decode 1× |
| 2B: 提高 chain 权重 | `ftrl_learner.py:_init_weights` | prefix chain 0.05→0.25, complete 0.40→0.10 |
| 2C: 低 GPU 退化 LRU | `coordinator.py:__init__+_evict_tier` | gpu<0.45 时使用确定性 LRU |
| 2D: 提高 protection_steps | `benchmark.yaml` | 5→8 |

**结果**:
| 指标 | 修复前 gpu=0.40 | 修复后 gpu=0.40 | 修复前 gpu=0.50 | 修复后 gpu=0.50 |
|------|----------------|----------------|----------------|----------------|
| exact_match | false | **true** | true | **true** |
| warmTTFT | 73ms | **72ms** | 1944ms | **75ms** |

**教训**:
- ``@maybe_transfer_kv_layer`` 在**每次**前向传播中**每层**调用 ``save_kv_layer``，包括 warm recovery 请求
- ``.cpu()`` 隐式触发 GPU 同步 — 在模型前向中避免逐 block 调用
- 分级保护（prefix block 长生命周期）替代均一保护窗口
- 低 GPU 下在线学习无法收敛 → 退化为确定性 LRU
- 代码优先调试：3 个并行 Explore agent + 1 个 Plan agent 定位根因，未跑一次测试

---

## 20. Ghost+FTRL 反馈回路三重阻断（ghost 恒为 0）

**症状**: BUG 19 修复后 eviction=2866, FTRL=75，但 ghost_hits 恒为 0 (所有 8 维度)。之前 ghost=27 的记录来自错误的 workload（每轮重复 filler），exact_match 实际是 false。

**根因链 — 三重阻断**:

1. **Catalog `list_blocks_by_tier` 过滤 `state.is_ready`**:
   - `mark_layer_ready` 中 `is_complete` 使用 `expected_layers.issubset(complete_layers)`
   - `expected_layers` 设为全部 36 层名（`_known_layers`）
   - async persist 每次只存一层 → 块永远不完整 → state=STORING_TO_CPU
   - `is_ready` 不包含 STORING_TO_CPU → `list_blocks_by_tier` 返回空
   - coordinator 看不到任何块 → 驱逐永远不触发 → ghost registry 空

2. **Ghost check 只在 `_count_complete_prefix_blocks` 中（且函数未被调用）**:
   - 该函数检查 `has_complete_block` → 被驱逐块已从 payload store 删除 → break
   - 且该函数仅在 `available_blocks>0` 时被调用 → catalog miss 的情况永远不检查 ghost
   - 从未被任何调用者使用（项目中唯一的定义，零引用）

3. **multi_round workload 每轮用 unique filler**:
   - 被驱逐的 filler block 不会被后续轮次 re-access
   - 唯一 re-access 的 shared prefix block 受保护永不驱逐
   - 驱逐的块和访问的块没有交集 → ghost hit 不可能发生

**修复** (commit `1a67290`):

| Fix | 文件 | 改动 |
|-----|------|------|
| 移除 is_ready 过滤 | `catalog.py:list_blocks_by_tier` | ``if record.tier == tier``（去掉 state.is_ready） |
| catalog miss 路径 ghost check | `connector.py:get_num_new_matched_tokens` | available_blocks==0 时也检查 ghost registry |
| Ghost probe 机制 | `saver_workload.py:multi_round` | 保存 round 1 filler，后续轮次用 ghost_probe phase replay |
| 4 级分级保护 | `coordinator.py:_evict_tier` | t0<64:5×, prefix<256:3×, body<1024:2×, decode:1× |
| 参数调优 | `benchmark.yaml` | protection_steps:5, force_ratio:0.30, force_interval:2 |
| 跨进程指标采集 | `saver_bench.py` | matrix runner 用 `_collect_saver_internals()` 替代 `SAVERMetrics.dump()` |

**结果**:
| 指标 | 修复前 | 修复后 gpu=0.50 | 修复后 gpu=0.40 |
|------|--------|----------------|----------------|
| ghost_hits | 0 | **3,962** | **4,401** |
| eviction | 0 | **2,866** | **2,866** |
| FTRL updates | 0 | **75** | **75** |
| exact_match | true | **true** | **true** |
| warmTTFT | 79ms | **77ms** | **73ms** |

**教训**:
- Ghost+FTRL 需要三个条件同时满足：保存→驱逐→re-access。任意一环断裂，ghost=0
- 跨层持久化的异步时序必须和同步驱逐管线协调（catalog 过滤了未完成的块）
- Ghost hits 需要 workload 设计保证驱逐和 re-access 有交集，不能只靠策略引擎
- 代码路径必须端到端追踪，不能假设函数"会被调用" — `_count_complete_prefix_blocks` 定义但零引用

---

## BUG 21: SAVER load 路径从未触发 + MLT D2H save 优化（2026-06-30）

### 症状

- `_pending_loads` 始终为空，SAVER 的 load 路径（含 ljx 的 `_load_packed_blocks_mlt` MLT H2D）从未被调用
- `cache_hit_rate` 始终为 0（vLLM API `cached_tokens` 只报告 APC 内部命中）
- coldTTFT ~200ms（per-layer `.cpu()` × 36 层 GPU 同步）
- 高 GPU（≥0.45）时 exact_match=true，低 GPU 时不稳定

### 根因

**总共修复了 6 个子问题（Fix A1-B3），分两个 commit 提交：**

**Fix A — Load 路径不可达（`0f7c2ae`）：**

| 子问题 | 根因 | 修复 |
|--------|------|------|
| A1: catalog 路径返回 0 | `count_complete_prefix` 要求 `is_loadable`（36 层全存 + READY），block 在 `STORING_TO_CPU` 时不可见 | 添加 `_count_complete_prefix_blocks` fallback — 直查 payload store packed buffer |
| A2: 缓存命中率 = 0 | vLLM API `cached_tokens` 只报 APC 命中 | 改用 `SAVERMetrics.load_hit / (load_hit + load_miss)` |

**Fix B — coldTTFT 优化（`0f7c2ae`）：**

| 子问题 | 根因 | 修复 |
|--------|------|------|
| B1: per-layer GPU sync | `save_kv_layer` 每层做 `.cpu()` → 36×N 次同步 | defer 到 `wait_for_save`，记录到 `_deferred_saves` |
| B2: 无 bulk D2H | 已有 `save_gpu_to_contiguous` 但未接入 | `_flush_deferred_mlt_saves` 调用 MLT D2H kernel |
| B3: 无 bulk store | 无方法直接存完整 packed buffer | 新增 `CpuTensorPayloadStore.save_packed_block` |

**Fix C+D — Catalog 完整性 + 正确性保护（`1bd8798`）：**

| 子问题 | 根因 | 修复 |
|--------|------|------|
| C: catalog 标记不全 | `_flush_deferred_mlt_saves` 只标记 1 个空字符串层 → block 永远 STORING_TO_CPU | 为每个 layer_name 调用 `record_layer_saved` |
| D: catalog 与 payload 不一致 | catalog 标记完但 payload store 可能写入失败 → 返回无数据的 block | `get_num_new_matched_tokens` 始终 cross-check，取 `min(catalog, payload)` |

### 未解决的发现

**SAVER load 路径仍未实际触发。**经 `start_load_kv` 日志确认：metadata 中只有 `is_store=True` 请求，`is_store=False` (load) 请求数为 0。原因是 `scheduler_patch` 的 APC-first 策略：vLLM APC 在 GPU 内命中 → SAVER 不被咨询。只有 GPU block 被驱逐后 APC 失效，SAVER load 路径才会激活。

**ljx 的 `_load_packed_blocks_mlt` 代码完整但从未被调用。**等待 GPU 驱逐压力触发。

### 关键教训

- **不能假设代码"会被调用"**：`_load_packed_blocks_mlt` 写了但从未执行，因为上游链路 `_pending_loads` 始终为空
- **APC-first 策略是正确的**：GPU 内复用比 CPU→GPU 加载快，SAVER load 是 fallback 而非主路径
- **catalog 与 payload store 是两个独立的真相源**：必须 cross-check
- **MLT D2H save 效果显著**：coldTTFT 200→120ms (-40%)，证明 bulk kernel 比 per-layer 好

### 结果

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| exact_match (gpu=0.40) | ❌ false | ✅ true |
| exact_match (gpu=0.45) | ✅ true | ✅ true |
| coldTTFT | ~200ms | **~120ms** (-40%) |
| warmTTFT | ~75ms | **~59ms** (-21%) |
| cache_hit_rate_warm | 0% | **92%** |
| Ghost+FTRL | ✅ | ✅ |
| MLT H2D load | ❌ 未触发 | ❌ 未触发（APC 优先） |

---

## BUG 22: 模型标签与实际EngineCore模型不一致、SSD正命中发布过早（2026-07-13）

### 症状

- WSL结果报告`model=Qwen/Qwen3-1.7B`，但server命令没有显式`--model`，EngineCore实际加载wrapper默认Qwen3-0.6B。
- 三级压力中catalog和SSD均显示ready，scheduler返回正命中，但worker只读CPU tensor store；结果`external_lookup_positive_count=1`而`load_hit_count=0`，恢复输出错误。

### 根因

1. WSL wrapper的第一个位置参数只是历史`model_tag`，runner把模型写入报告却没有传给服务端参数解析器。
2. V2在CPU容量驱逐时先drop再尝试demote，且每层又镜像到独立serialized CPU tier，造成容量与所有权分裂。
3. Scheduler把SSD可读元数据当作可加载payload，但SSD→CPU提升发生在worker路径之后；正命中一旦发布就没有安全重算机会。

### 修复和门禁

- WSL命令显式传`--model <model_path>`，并从完整`server.log`读取实际模型和`num_gpu_blocks`。
- V2只保留一个CPU tensor owner；容量不足先完整写SSD并发布checksum，再drop CPU。失败则保留旧payload并拒绝新admission。
- SSD命中在scheduler阶段全层读取、校验和预提升到CPU；任一层读取、反序列化、容量或copy失败均返回miss。
- 修复后实际Qwen3-1.7B的`tier_stress`连续三轮均39/39、exact match、demote=8、promote=8、SSD双向I/O非零、external hit=112 tokens。工件为dirty working tree，只是开发门禁。

### 教训

- 逻辑模型ID、加载路径、served name和EngineCore日志必须四者一致，不能只相信结果JSON标签。
- catalog/ledger存在不是正命中；必须证明当前worker能够完整恢复并在失败时回退重算。
- 压力数量必须依据服务启动后的真实KV block数，不能依赖固定filler上限。

---

## BUG 23: WSL native shared-mmap swap非法地址、offload证据身份丢失（2026-07-14）

### 症状与根因

- 新`SAVEROffloadingSpec`首次WSL smoke在vLLM native CPU/GPU handler的`swap_blocks_batch`出现CUDA illegal address。WSL shared mmap并未形成该kernel要求的安全锁页指针，继续重试会污染CUDA context。
- 修复后三级链路正确，但新JSONL汇总没有`external_lookup_count`和Git身份，结果错误显示lookup为0、commit为空、dirty=true。

### 修复

- WSL `mlt_mode=auto`不调用高风险native mmap swap，使用同步canonical tensor copy并记录`effective=wsl-safe-copy`。`mlt_mode=on`仍严格失败，不把fallback伪装成MLT。
- 原生Linux只有在layout、geometry、world size、锁页staging和CUDA guard roundtrip全部通过后启用MLT；失败原因进入qualification事件。
- `process_start`写入commit/dirty/model/port；汇总只读取目标run ID，并分别统计scheduler ready、SSD block和CPU→GPU token。
- 干净提交`a6ed2eb`的WSL tier stress为40/40、exact match、429 demote、8 promote和128 external tokens。

### 教训

- `torch.Tensor.is_pinned()`或接口名称相同不等于WSL mmap指针对自定义CUDA kernel安全；必须做真实启动roundtrip并保留guard block。
- 功能成功但证据身份为空同样不能提交为正式结果。commit、dirty、环境、命令和raw metrics必须来自同一run。

---

## BUG 24: 随机Python hash让“跨服务复用”实际写出第二套SSD文件（2026-07-14）

### 症状与误判

- 固定`--saver-ssd-root`的run1和run2都exact、都有promote，于是被报告为跨服务复用成功。
- 实际`.saver`文件数约202→404，run2成功load发生在本轮store之后；corruption run又增至约593。

### 根因与修复

vLLM默认prefix hash使用Python `hash()`，没有在进程启动前固定`PYTHONHASHSEED`时，同一token内容跨服务得到不同key。旧namespace也未记录hash算法和seed，因此“namespace相同”不能保证key相同。

- runner对子进程固定稳定seed；显式SSD root标记`restart`模式。
- namespace记录prefix hash算法、seed身份和持久化模式；直接启动restart模式但无稳定seed时fail-fast。
- `run_persistence_gate.py`只在run1使用同服务完整`--require-offload-roundtrip`。run2允许纯读取复用且不要求本轮write/demote，但必须在第一笔新物理store前证明run1 key的SSD read→GPU load因果链；run3要求定点checksum拒绝、未损坏key继续物理恢复。损坏key若在拒绝后完成有效重发布，可以再次恢复；判定必须按rejection→publication/store→load→GPU的状态顺序，不能仅按key终身禁止。三个阶段都按精确key事件核对最终索引和文件集合。
- 不要把run2合法的零新写入判成跨重启失败，也不要因为run2有aggregate promote/external token就跳过物理read bytes、同key时序、run identity和run1集合交集。

### 教训

两次都exact、promote非零只证明两次各自可恢复。跨重启复用必须验证key交集、事件先后和物理文件增量。

---

## BUG 25: 把canonical `torch.int8`字节页误判为FP8量化（2026-07-14）

### 症状与误判

原生Linux `auto`因“MLT不支持torch.int8”回退，`on`启动失败；即使传`--kv-cache-dtype bfloat16`仍看到int8，于是错误归因于硬件/FP8 KV量化。

### 根因与修复

vLLM 0.23的`CanonicalKVCacheTensor`统一用二维`torch.int8`表示底层byte page。逻辑dtype、量化模式、block/head geometry和布局位于`AttentionSpec`。旧adapter直接检查storage tensor dtype，并用伪造五维tensor测试，测试没有覆盖真实ABI。

- adapter从`AttentionSpec`建立零拷贝逻辑五维视图，再传给MLT。
- 资格检查独立验证逻辑dtype、`kv_quant_mode`、page padding、K/V对称和拓扑。
- 聚焦测试用真实canonical int8 view作为输入，同时检查逻辑FP16 roundtrip和资格遥测。

### 教训

storage dtype不等于logical dtype，更不等于量化格式。`on`严格失败只说明门禁没有静默回退，不是MLT功能通过；修复必须在原生Linux重新跑CUDA guard和exact recovery。

---

## BUG 26: 把重启后的持久集合增长误判为重复SSD文件（2026-07-14）

### 症状与错误归因

- run1持久化189个key；run2在首次store前从run1加载112个key，又新持久化200个key，最终文件数为389。
- 旧门禁要求run2后文件数仍等于189，因此提前失败，未执行run3 corruption。
- 初版报告又把两轮“新store集合不相交”错误归因于物理block分配使`Request.block_hashes`变化。

### 根因与修复

vLLM 0.23的block hash由父hash、token IDs和extra keys派生，不包含物理GPU block ID。run2复用旧key后，缓存和tier状态已改变，后续完全可以把同一工作负载中的其他逻辑块首次持久化；`189 + 200 = 389`本身没有重复发布证据。

- SQLite提交后立即写逐key的`ssd_store_published`物理事件；`ssd_store_complete`分别记录`attempted_key_ids`、`completed_key_ids`和`skipped_existing_key_ids`，两类事件还要相互对账。
- SSD容量驱逐记录`ssd_evict_complete.key_id`。
- 门禁从run1索引开始，按时间顺序重放新发布、驱逐和拒绝事件，再与run2最终SQLite索引及`.saver`文件数核对。
- 重复物理发布的定义是：未先驱逐的已有key再次出现在`completed_key_ids`，而不是“文件总数增长”。
- 门禁在普通异常或断言失败时也生成`persistence_gate.json`和`MANIFEST.sha256`，避免只有通过运行才有可审计工件。

### 教训

持久缓存是集合状态机，不是单个文件计数器。跨重启门禁必须同时区分“复用旧key”“跳过已有key”“首次发布新key”“驱逐后重建”，并以事件、索引和物理文件三方一致为准。

---

## BUG 27: 把SSD promote和exact误报为MLT H2D通过（2026-07-14）

### 症状与误判

clean原生Linux的`mlt-mode=auto`运行记录了`effective=mlt`、202个MLT D2H block、10个SSD promote block和exact输出，因此被报告为双向MLT通过；同时把`external_hit_tokens=0`解释为指标汇总问题。

### 根因与修复

- `ssd_load_complete`只证明payload从SSD回到CPU shared region，不证明随后写入GPU KV cache。
- 该run没有任何成功`cpu_to_gpu_complete`事件，`load_count=0`、`external_hit_tokens=0`；exact来自vLLM重算，而不是external recovery。
- 当时`SAVER_LOAD_VERIFY=1`的SAVER-first scheduler patch只适配旧connector，主`SAVEROffloadingSpec`仍由vLLM原生offloading生命周期决定，因此环境变量本身不是恢复门禁；该旧connector和patch现已从活跃源码退休。
- telemetry现在按`gpu_to_cpu`/`cpu_to_gpu`和实际engine分别汇总成功batch/block。
- runner新增`--require-offload-roundtrip`和`--require-mlt-roundtrip`：前者要求完整物理三级闭环，后者还要求D2H/H2D两方向均由MLT成功完成。失败结果仍落盘并以failed manifest结束。

### 教训

`effective=mlt`是能力选择，`promote_count`是SSD→CPU完成，`exact_match`也可能来自重算。三者都不能代替CPU→GPU完成事件和physical external token；功能报告应直接由硬门禁生成，而不是人工拼接若干看似正向的计数器。

---

## BUG 28: 把不等价prefill和不公平workload误报为数据/策略结论（2026-07-15）

### 症状与误判

- `out=128`时SAVER恢复输出与冷态warmup在长解码后分叉，被报告为SAVER特有
  payload损坏。
- 正式矩阵中SAVER/LMCache与native/APC的请求数不同，却直接比较TTFT和吞吐。
- `no_admission`更快，但该运行`promote_count=0`、`external_hit_tokens=0`、SSD读为0，
  实际走重算而不是恢复。
- expansion固定`max_model_len=4608`却请求6144--16384 context，把HTTP 400当成
  context-extension边界。

### 根因与修复

冷态完整prefill与缓存完整块后重算开放tail使用不同kernel分段；微小数值差异可在
长贪心解码后放大。vLLM原生`CPUOffloadingSpec`复现了与SAVER相同的恢复输出哈希，
而纯native冷态重算一致，证明旧比较不能定位到SAVER数据层。

- recovery workload在压力前增加GPU驻留`reference`重放；external recovery只和
  等价APC路径逐字比较，同时保留cold/reference两个hash。
- 功能门禁新增`reference_cached_tokens>0`，防止“参考”其实又是冷态重算。
- runner新增`vllm-cpu-offload`诊断模式，隔离共享vLLM生命周期与SAVER spec。
- runner新增`--workload-gpu-blocks`；跨模式正式矩阵必须使用同一预算。
- 编排器非零退出、请求错误或exact失败不再聚合为成功；扩展sweep动态保证
  `max_model_len >= context + output + margin`；p95/p99和CV追加重复真实汇总。

### 教训

正确性对照必须保持相同缓存边界，性能对照必须保持相同请求集合。没有物理恢复的
消融不能评价恢复策略；参数上限导致的HTTP错误不能报告为容量极限。

---

## 总结：跑 benchmark 前检查清单

1. `nvidia-smi`只用于记录环境和观察；共享机器不要求全设备0MiB，也不清理不属于本runner的进程
2. 检查`tmp/saver_owned_servers.json`，只按登记PID、创建时间和进程组处理本项目残留
3. `HF_ENDPOINT=https://hf-mirror.com` — 设置 HF 镜像（`_start_server` 已自动设置）
4. `HF_HOME` 指向 coder 可写的 `.hf_cache/` 目录（`_start_server` 已自动设置）
5. **确认 `saver_workload.py` 的 tokenizer 使用 `local_files_only=True`** — 防止客户端进程网络下载卡死
6. `python -m pytest tests/test_saver -q` — 记录本次实际通过数和commit
7. 确认 `max_model_len=clen+olen+64`（非 +512）— 否则 GPU 不饱和
8. 确认 `GhostTracker` 为 class-level 共享（`SAVEREvictionEngine._shared_ghosts`）
9. 启动 benchmark 后，**不要再手动 kill 任何进程**
10. 如遇所有模式都 hang：先用 `--connector-mode native` 隔离问题范围
11. 为新矩阵使用新的`--output-dir`，或先审阅已有结果是否应继续resume；不要静默覆盖旧证据
12. 检查`server.log`中的实际模型和`runtime_capability.json.num_gpu_blocks`，不得只看结果标签
13. 新主路径检查`mlt_requested/mlt_effective/fallback_reason`，不得把WSL safe copy或native fallback写成MLT
14. 主路径三级运行添加`--require-offload-roundtrip`；MLT双向运行添加`--require-mlt-roundtrip`，不能用promote、exact或effective engine单项代替
15. 长输出恢复用GPU驻留`reference`作等价正确性基准，并检查`reference_cached_tokens>0`
16. 跨connector矩阵显式传相同`--workload-gpu-blocks`，先核对各run请求数一致
17. 单run的`throughput_ratio`应为N/A；正式增幅来自Poisson RPS+SLO边界的配对结果
18. 平均访问延迟必须有phase TTFT/E2E和tier latency样本数；没有样本不能写0
19. 有效上下文扩展搜索固定请求长度和物理复用工作集，以APC为GPU-only基线

---

## BUG 29: 四项核心指标字段存在但口径不闭环（2026-07-15）

### 症状

- 真实SSD恢复发生时`load_avg_latency_us=0`。
- reference请求耗时进入吞吐分母，但token没有进入分子。
- 没有配对基线的单run把`throughput_ratio`写成`1.0`。
- 旧context sweep逐个尝试长`max_model_len`，倍数只打印到终端，而且测到的是
  vLLM活跃请求GPU容量，不是三级系统保留的可复用KV工作集。
- SAVER run级external token直接除以warm请求token并截断到1，可能掩盖事件归属错配。

### 修复

- 请求增加phase/metric-role；cold、GPU reference、pressure、recovery分别聚合，所有
  实际请求一致进入workload吞吐窗口。
- SAVER命中率保存source、物理分子、分母和validity；无法请求归属时warm-only为N/A，
  分子超过分母直接判无效。
- 四段迁移成功事件写入latency并聚合count/mean/p50/p95/p99/max，无样本为N/A。
- 单run增加request/output/total-token绝对吞吐，未绑定基线时ratio为N/A。
- 新编排器使用vLLM官方serving benchmark、Poisson到达、TTFT/E2E SLO和RPS二分搜索
  最大goodput；有效上下文改为固定请求长度下的物理可复用工作集，以APC为基线，
  使用指数建区间和二分定位。

### 教训

指标字段不等于指标证据。容量、吞吐和延迟必须先定义被测对象及失败条件，再选择
搜索算法；逐点线性扫描既浪费GPU时间，也容易把配置上限、重算或缺失遥测误写成
系统能力。

## BUG 30: 用单热点保留距离冒充工作集容量（2026-07-15）

### 症状

旧容量搜索先写入一个target，再用大量唯一filler施压，最后只验证target能否恢复。
策略可以保护这一个热点，同时淘汰绝大多数filler；把全部filler token计入“可复用
工作集”会系统性高估容量。若人为`max-fillers`仍通过，旧摘要还会把搜索上限写成最大值。

### 修复

- `working_set_reuse`对同一组唯一前缀执行冷填充、预热回放和全量测量回放；
- 每个测量回放请求分别检查physical cached-token覆盖率，任何一个低于固定阈值即失败；
- reference/recovery输出按前缀逐一exact，不能只比较最后一个请求；
- SAVER/LMCache保留external token和SSD事件作为层级来源证据；
- 没有找到失败点时标记right-censored，只报告容量下界，扩展倍数为N/A。
- 边界候选确认首次失败后立即降级为失败上界，并回退确认次高通过点；不得继续运行
  已不可能满足全通过合同的剩余重复，也不能直接把整个模式汇总为N/A。

### 教训

缓存“仍能找回一个被保护对象”和“能复用整个工作集”是不同命题。容量基准必须让
判定覆盖工作集中的每个对象，并明确处理搜索上限截断。

## BUG 27: 功能资格配置与正式公平配置混用（2026-07-15）

`tier_stress`在0.25 GiB LMCache CPU池中出现真实store，但单个2048-token KV前缀已
接近或超过池容量，目标在recovery前被淘汰，因此只有APC token而没有physical
retrieve。同时vLLM 0.23的native进程在未传正向开关时仍可能启用APC，旧runner把
“没有传`--enable-prefix-caching`”误当成关闭。

修复后native显式传`--no-enable-prefix-caching`且门禁要求APC token为0。四模式gate
只证明各自功能资格，允许使用定点的tier压力和容量，不能比较gate性能；正式point
仍由同一编排器统一模型、资源预算、trace、到达率和SLO。LMCache分配失败日志不能
通过把APC命中改名为外部命中绕过，应提高资格池容量或改用能保留目标的定点workload。

此外，LMCache 0.4.7的`LMCacheStatsLogger`每10秒才把interval stats刷新到Prometheus。
recovery后立即抓取会出现“日志已写need to load，结构化计数仍为0”的假阴性。runner
必须等待下一次发布或超时保留0，不能手工从日志改写结果JSON。

## BUG 31: 正式性能编排器误用跨重启强持久化模式（2026-07-16）

### 症状

正式吞吐和有效工作集point为SAVER显式传入固定`--saver-ssd-root`。runner据此进入
`restart`模式，对每个payload执行`fdatasync`并同步目录。该成本适合跨服务持久性门禁，
但不是单服务可重建冷层的默认性能语义，会把可靠性专项成本混入与APC/LMCache的主对照。

### 修复

- SSD数据层区分`run`和`restart`：两者都保留完整块、checksum、原子rename和staged load；
  `run`省略逐文件/目录强同步，`restart`保持严格顺序和稳定hash身份。
- 同一store job先准备完整文件，再按批次同步目录和提交SQLite索引；lookup访问时间缓冲，
  不再每次命中单独提交事务。
- 读任务、写任务和待写字节独立有界；写回压只跳过可重算backing，不误报失败、resident或命中。
- metrics v3拆分queue、copy、checksum、write/read、sync、index和commit阶段。
- `run_competition_metrics.py`默认`--saver-persistence-mode run`；只有显式restart才传固定root。

### 教训

持久性等级是benchmark配置，不是隐藏实现细节。比较性能前必须固定并记录故障保证；
跨服务正确性门禁和默认在线数据面可以共享格式与校验，但不能被迫承担相同同步频率。

## BUG 32: 工作集reference与recovery缓存边界不一致（2026-07-16）

### 症状

`working_set_reuse`先cold填充全部前缀，再统一执行reference。工作集超过GPU容量时，
后执行的reference已经混入重算或外部恢复：同一请求reference只有128至480个cached
tokens，而recovery有1376至1728个。即使7/8输出一致，单个不同输出也不能在不同计算
边界下归因为SSD payload错误。

### 修复

- 每个唯一前缀按`cold -> 紧邻GPU APC reference`生成参考输出，再统一循环recovery；
- 记录每个reference/recovery的cached-token数，并要求逐请求边界相等且reference非零；
- 输出不一致时保存索引、长度、哈希和公共前缀比例，不把原始文本复制进报告；
- exact、物理覆盖、external来源和缓存边界四项同时通过才接受容量点。

### 教训

恢复正确性比较必须控制计算边界。相同prompt和temperature=0仍可能因完整prefill、
GPU APC、外部KV恢复及开放tail重算的数值路径不同而产生输出差异；不同边界比较只能
用于诊断，不能证明payload损坏或正确。

## BUG 33: 边界探索点未计入确认次数（2026-07-16）

搜索器先执行一次边界探索，再额外运行`confirmations`次相同点，导致默认“三次确认”
实际启动四次服务，`confirmations=1`也执行两次。修复后探索阶段的成功观察计为第一次，
只补足到请求的总次数；边界失败和回退逻辑不变。确认次数描述的是总独立运行数，不能
在实现中解释为探索之外的额外次数。

## BUG 34: run模式SSD未归属point且清理了错误路径（2026-07-16）

### 症状

吞吐编排器只在`restart`模式把SSD设为`<point>/ssd`。`run`模式沿用runner默认的
全局`tmp/saver_runtime/<run_id>/ssd`，但point结束时仍只尝试删除`<point>/ssd`。
结果JSON和清理标记看似正常，真实payload却跨point累计；容量搜索或吞吐搜索可耗尽
云盘，并在写结果/manifest而不是SSD任务本身时才报`ENOSPC`。

### 修复

- runner增加`--runtime-parent`，正式编排器把每个server runtime固定到当前point下；
- 清理同时发现显式restart root和point runtime内的run-scoped root，删除后记录全部真实路径；
- SAVER point启动前按实际目标文件系统检查`ssd_gb`与工件余量，不足时在启动模型前失败；
- server日志、环境、raw metrics和结果继续保留在point内，只有可重建payload被删除。

### 教训

run-scoped不仅是namespace语义，也必须是文件所有权语义。资源清理要针对实现最终解析的
绝对路径，并由测试同时覆盖默认路径和显式路径，不能根据CLI是否传参猜测数据位置。

## BUG 35: vLLM shared offload mmap跨服务泄漏（2026-07-16）

### 症状

runner通过SIGTERM结束vLLM时，scheduler/worker不保证执行`SharedOffloadRegion.cleanup()`。
每次SAVER服务会在`/dev/shm`遗留数百MiB至数GiB的`vllm_offload_*.mmap`；连续矩阵最终
填满tmpfs，下一次启动在`madvise(MADV_POPULATE_WRITE)`报`EFAULT/Bad address`。GPU显存
仍全空，容易被误判为随机CUDA或新代码回归。

### 修复

- server启动前记录已有mmap集合，并把server log和清理marker绑定到runner-owned进程；
- 终止前只收集该进程树当前打开的offload mmap，同时解析本run日志中明确`Created`的路径；
- 进程组完全退出后删除“本run新建且能精确归属”的路径，写入`shared_mmap_cleanup.json`；
- registry恢复清理同样只处理登记进程树正在打开的路径，不全局匹配进程名或共享内存。

### 教训

服务退出不等于外部资源已经回收。GPU进程、SSD payload、共享mmap和指标文件必须各自有
run-scoped所有权与清理证据；没有精确归属时宁可停止并报告，也不能全局删除共享主机资源。

## BUG 36: 同seed临时负载与异窗口资源不能证明公平在线适应（2026-07-17）

### 症状

正式goodput曾让每个connector各自按相同seed生成`prefix_repetition`。这只能说明生成参数
相同，仓库和结果中没有逐请求内容、phase、session、arrival contract或SHA256。资源开销
又来自另一个串行功能workload，不能与并发goodput拼成同一性能点；point也没有逐请求输出
配对，错误恢复可能进入吞吐聚合。

### 修复

- 用本地tokenizer一次物化custom JSONL和manifest，记录场景、phase、身份、token分布、
  内容来源、sampling和SHA256，所有mode固定顺序回放同一文件；
- 正式point零显式warmup，同时保存vLLM detailed arrays并按trace request ID绑定；
- 相同缓存边界的reference/recovery输出digest必须一致；cold完整prefill与cached/open-tail、
  或不同RPS跨模式的摘要差异只保留为数值路径诊断，最终边界仍逐请求核对请求集合；
- workload窗口内启动进程树采样，记录CPU core-seconds、配额归一利用率、RSS、GPU显存、
  可用时的NVML进程utilization、process I/O和采样器自身duty；缺采样时正式point失败；
- 最后一个请求完成即封口性能/资源窗口，LMCache等遥测发布settle在窗口外执行；
- SSD完成事件按timestamp和精确key建立本窗口backing复用血缘，并显式标记右删失；
- 按cold_start/learn/shift/adapt汇总延迟、SLO恢复和可归属策略事件，不能逐请求观测的
  physical miss/recompute token保持N/A。

### 教训

seed不是trace身份，功能workload的资源也不是性能workload的开销。在线系统必须把请求、
到达、阶段、输出、物理事件和资源放在同一证据窗口；采不到的字段宁可N/A，不能用TTFT或
另一次运行补齐。

## BUG 37: 把跨缓存边界摘要差异当作 payload 或性能失败（2026-07-18）

### 症状

正式goodput曾将cold完整prefill的输出摘要与APC/外部恢复完整块后仅重算开放tail的摘要直接
比较，并把不一致作为性能点失败；最终又比较不同connector各自最大RPS边界的摘要。两类比较
都可能经过不同的kernel分段、cache边界或动态batch，不能证明payload错误。

### 修复

- 将formal point的硬门禁收敛为trace/request完整性、错误、token长度、SLO、物理命中、策略归属
  和资源窗口；
- 同缓存边界的GPU reference与external recovery继续严格比较，并保持功能/容量硬门禁；
- cold/cached与跨模式摘要以`numerical_path_diagnostic`保存请求ID、SHA和差异，不影响性能
  evidence validity；
- APC同路径使用`primer -> reference -> candidate`，要求reference/candidate具有相同正缓存边界
  且输出严格一致。

### 教训

摘要是审计证据，不天然是正确性判据。比较摘要前必须先证明两次请求共享同一逻辑缓存边界与
数值执行条件；否则差异只能引导诊断，不能推断SAVER、APC或payload故障。

## BUG 38: 物化trace却没有精确回放物化到达过程（2026-07-22）

### 症状

旧正式入口虽然固定了JSONL请求顺序，但交给通用benchmark客户端后仍由客户端按RPS重新生成
到达过程，且不能稳定证明HTTP响应与trace request ID一一对应。相同trace SHA不能证明各模式
经历了相同burst、idle和phase边界，尤其会破坏在线适应与SLO恢复比较。

### 修复

- 新增`experiments/replay_adaptive_trace.py`，按manifest中的物化offset调度全部请求；
- RPS搜索只对完整offset序列做统一比例缩放，不改变相对顺序和burst结构；
- 用`X-Request-Id`同时约束请求头和响应头，保存request/response ID数组；
- 结果记录trace SHA、scaled-offset SHA、实际dispatch offset和最大dispatch lag；
- 正式point缺任一身份或回放证据时失败，不能退回“同seed等价”。

聚合器还会从manifest rate和本point实际offered RPS独立重算scale及scaled-offset SHA，并用
显式`--max-dispatch-lag-ms`拒绝迟到过大的point；只检查64位十六进制格式和非负数不足以形成
正式公平性证据。

### 教训

固定请求内容不等于固定在线负载。正式在线系统对照必须同时冻结内容、身份、顺序、到达间隔
和phase，服务端回显也必须进入门禁。

## BUG 39: 重叠promotion重复读、取消后迟到发布（2026-07-22）

### 症状

多个并发请求共享部分SSD prefix时，按请求独立提交读取会重复占用SSD、CPU staging和primary
预留。请求提前结束后，无法区分排队、运行和已终态job；迟到完成还可能写回已放弃的CPU目标，
造成引用泄漏、错误ready状态或后续请求读到无owner结果。

### 修复

- 每个物理key最多属于一个活动promotion flight，重叠请求加入consumer集合；
- 每个请求等待其全部private/shared flight，再取得自己的临时pin；
- consumer结束只撤销自身，最后一个consumer离开才取消底层job；
- executor按job追踪future并区分queued/running/terminal取消结果；
- 失败、取消、超时、shutdown和迟到完成均成对释放slot、CPU预留、pin和flight ownership；
- 联合prefix key集合、owner数和SSD read slot同时进入硬预算。

### 教训

合并I/O不能只做“相同key去重”。必须同时定义consumer所有权、取消传播、完成发布和引用释放，
否则性能优化会变成状态机正确性错误。

## BUG 40: run模式仍承担逐block文件与索引事务放大（2026-07-22）

### 症状

即使run模式关闭强`fsync`，逐block文件创建、header编码、rename、目录遍历和SQLite catalog
维护仍会制造大量syscall与元数据开销。它不提供跨重启价值，却保留了restart布局的大部分
固定成本，长prefix store/backing下会放大CPU和SSD压力。

### 修复

- run模式改用预分配定长slot slab和进程内catalog，服务启动截断、结束整体清理；
- 按有界字节条带提交`pwritev/preadv`，减少task和元数据操作数量；
- 所有store条带成功后才发布catalog，失败归还全部slot；
- load继续job级staging、逐slot身份/checksum校验和all-or-nothing CPU commit；
- restart仍保留独立不可变文件、BLAKE2b-128、原子rename、同步和SQLite索引，不削弱跨服务合同。

### 教训

性能持久性等级需要适合其生命周期的物理布局。不能通过删掉同步调用就假设逐文件事务成本
已经消失，也不能为跑分快而把run语义偷换成无校验裸文件。

## BUG 41: 名义LRU仍运行SAVER学习链路（2026-07-22）

### 症状

上游cache policy选择LRU后，scheduler coordinator仍可能构造Ghost/FTRL、逐访问feedback、
权重快照和详细feature统计。淘汰结果虽然是LRU，CPU开销和遥测写放大却仍包含SAVER学习，
使“同数据面LRU vs在线策略”消融不公平。

### 修复

`policy_mode=lru`保留相同CPU/SSD准入、backing、load和失败合同，但不构造Ghost/FTRL，不执行
学习feedback、权重更新或详细feature累计；候选严格按vLLM维护的LRU顺序选择。SAVER和ARC
原路径不变。

### 教训

策略消融既要控制决策结果，也要控制未使用机制的运行成本。看到`lru`标签不足以证明公平，
还要检查学习事件为零、数据层配置相同且资源窗口完整。

## BUG 42: 把GPU load准备或独立总量当成三级完成因果（2026-07-22）

### 症状

`promotion_gpu_load_prepared`只表示vLLM已取得GPU传输引用，后续传输仍可能失败；独立观察到
SSD store、SSD load和CPU→GPU总量非零，也不能证明它们对应同一个物理KV block。将这些计数
直接拼接会把重算、CPU命中或不同key的迁移误报为三级闭环。

### 修复

- `complete_load`成功后才发布`promotion_gpu_load_completed`及精确`completed_key_ids`；
- 聚合器按timestamp排序事件并以物理key求交；
- 跨重启SSD恢复要求同key `ssd_load_complete → promotion_gpu_load_completed`；
- 同run完整往返要求同key `ssd_store_complete` → `ssd_load_complete` →
  `promotion_gpu_load_completed`；
- prepared只保留诊断价值，完成链未闭合时`reuse_tier=cpu_or_ssd_unattributed`。

### 教训

状态准备不是数据传输完成，三个方向的非零计数也不是因果链。三级证据必须同时满足事件语义、
时间顺序和物理key身份。

## BUG 43: gate接受非有限值或自相矛盾的命中指标（2026-07-22）

### 症状

只检查`cache_hit_valid=true`或字段存在，会让NaN/Inf、负数、非整数token、hit大于eligible、
rate与token比例不一致，甚至SAVER/LMCache/APC/native的选定counter与原始物理counter不一致
的工件进入scorecard。

### 修复

- counter必须是有限非负整数，eligible必须为正且hit不超过eligible；
- rate必须有限、位于`[0, 1]`且严格等于`hit / eligible`；cold/warm TTFT必须有限且为正；
- SAVER统一counter与external/SAVER external-hit对账；LMCache与physical retrieved对账；
  APC与API cached tokens对账；native要求API、external和统一命中均为0；
- SAVER的SSD load/CPU→GPU latency count和LMCache retrieve count必须是正整数，APC external
  counter必须为0；
- 任一检查失败时拒绝整个qualification gate，不以N/A掩盖无效输入继续跑正式矩阵。

### 教训

指标schema正确不代表数值可信。所有派生率都应从受信任原始counter重算，并在进入比较器前
完成有限性、范围和跨字段一致性验证。

## BUG 44: 字符串prefix或分段token数不能证明共享token前缀（2026-07-22）

### 症状

BPE tokenizer可能跨`prefix + suffix`拼接边界合并token。即使完整prompt长度精确，同一
`prefix_group`中不同suffix也可能让最后一个prefix token不同；字符串都以相同prefix文本开头
并不能证明它们共享同样长度的token-ID前缀。此外，把三种arrival profile描述成同一manifest
的运行时选项，会失去offset身份和公平回放边界。
上一份generator v5 bundle随后发现8个group把共享prefix高报1 token，因此已作废，不能继续
引用其trace SHA或把它当作当前正式工件。

### 修复

- 生成器版本6对同group全部最终prompt token-ID求LCP，reported prefix取声明上限与LCP较小
  值，suffix补足到完整prompt；
- catalog记录`reported_prefix_tokens`、`prompt_lcp_tokens`和
  `prompt_lcp_token_ids_sha256`；
- 正式competition入口使用当次model-path tokenizer重新核对tokenizer identity、全部prompt、
  group LCP和catalog证据，并发布`token_lcp_verification`；结构coverage不能替代运行时复核；
- verification后再次读取manifest并比较完整对象，防止复核结果与后来变化的catalog/tokenizer/
  LCP字段脱钩；
- 每个manifest只固定一个profile及其`arrival_profile.offsets_sha256`，三种profile分别物化；
- WSL离线工件`tmp/formal-adaptive-v2-wsl-20260722/requests.jsonl`已静态确认480请求全部为
  4096 prompt tokens；280条prefix/suffix为3968/128，200条为3967/129，144个group中8个
  边界敏感group报告3967。trace SHA为
  `47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`；runtime复核
  `verified=true`，实际group LCP最小3967、最大4096。

### 教训

正式trace的token预算属于完整prompt，不属于可独立相加的字符串片段；共享prefix长度属于
同group最终prompt token-ID的LCP，而不是字符串prefix长度。arrival profile也属于工件身份，
不能在回放时脱离manifest重新选择。

## BUG 45: 把restart store批次和load事务写成相同原子粒度（2026-07-22）

### 症状

把“store/load均job级all-or-nothing”写成统一合同会掩盖真实语义：restart store的多个完整key
由独立worker发布，批次可能部分成功；同时，若普通因果分析完全丢弃失败批次，也会遗漏其中
已经rename/index/catalog发布并后来被真实恢复的key。

### 修复

- run store在一个job的全部stripe成功后发布catalog，失败归还全部slot；
- restart store按完整key原子发布，批次允许部分失败，`completed_key_ids`只含已完成
  rename/index/catalog发布的key；
- run/restart load都先完成job级staging和全部校验，再all-or-nothing写CPU目标；
- 普通键级血缘只消费`completed_key_ids`，可保留部分失败批次中的真实成功key；
- 严格`functional_evidence_gate`额外要求SSD store/load failure count均为0，部分成功不能通过。

### 教训

“完整块原子”不等于“整个批次全成全败”。报告必须分别描述每个方向和持久性模式的发布点，
并区分观测血缘允许的真实部分成功与资格门禁要求的零失败。

## BUG 46: 预期故障门禁丢弃部分成功或没有故障后重试（2026-07-23）

### 症状

ENOSPC和publish窗口故障的restart store批次中，多个key已独立完成发布，只有一个key失败；
若按整个job的`success=false`丢弃全部`completed_key_ids`，会误报没有未受影响三级链。另一边，
普通`tier_stress`只有一次SSD恢复机会；load被one-shot取消后可以正确fail-open重算并保持
exact，但没有第二次load，不能据此宣称取消后的SSD恢复仍有效。

### 修复

- store物理血缘按`completed_blocks == len(completed_key_ids)>0`消费已发布子集，即使批次整体
  失败；failed/resource-skipped key仍严格排除；
- load继续保持staged all-or-nothing，失败job的completed block/byte/key必须全部为0；
- load-cancel改用两轮专用workload：首次压力触发取消并验证fail-open输出，第二轮重放同一
  有界工作集再次逐出相同target，避免额外SSD身份/容量干扰，并验证完整失败key集合的
  successful load→GPU completion；
- 两次recovery分别与reference核对，最终retry成功不能掩盖第一次输出错误；one-shot hook也
  必须只产生一个预期fault event；retry通过job/flight/consumer/request绑定，store故障的
  未受影响链必须发生在fault之后；故障注入结果强制标记为diagnostic-only。

### 教训

故障测试既不能把真实部分成功抹掉，也不能把“安全重算”冒充“故障后恢复”。证据必须匹配事务
粒度，并主动创造故障后的第二次物理机会。

## BUG 47: vLLM内部请求ID与共享GPU复用被误判为shared-flight失败（2026-07-23）

### 症状

原生事件已经出现两个consumer加入同一job、一个SSD load、两个job completion和一次完整GPU
load，但外层判定仍把全部manager事件过滤为空。修正ID后，旧门禁又要求每个consumer重复一次
`promotion_gpu_load_completed`，与相同prefix直接复用刚恢复GPU/APC块的行为冲突。

### 修复

- 只接受client原ID、`cmpl-{client}`或严格的
  `cmpl-{client}-0-{8位hex}`完整匹配，禁止substring和前缀碰撞；
- 每个flight consumer仍必须一一对应client并完成同一job，shared key每个只允许一次物理读；
- flight完成后至少一个consumer必须把完整shared key集合恢复到GPU；未重复H2D的consumer
  必须在该恢复后正常结束、同边界exact，单独归类为GPU-resident reuse；
- GPU-resident reuse不增加SAVER external transfer/hit，最后状态仍必须归零。

### 教训

共享I/O的目标包含消除重复H2D。门禁应证明物理恢复和所有consumer都安全消费了结果，而不是
强制每个consumer重复同一数据搬运；同时，跨层request identity必须解析真实的受约束wrapper。

## BUG 48: 热primer与不足CPU池使partial门禁只命中CPU（2026-07-23）

### 症状

partial-prefix的请求全部exact，全局也有大量GPU→CPU和SSD write，但目标primer key从未被
CPU eviction选择；recovery直接从CPU primary恢复16 tokens，`ssd_read/promote`均为0。
同时，0.25 GiB CPU池小于2047-token reference的完整KV工作集，reference新增suffix虽被
admission接受，却没有形成连续可恢复的SSD prefix。

### 修复

- partial数据面资格固定使用`no_ghost_ftrl`对应的受控LRU profile，避免把在线策略合理保留
  热prefix误判为数据面不支持partial恢复；
- runner从实际加载的本地模型配置读取KV geometry和dtype，优先级高于YAML/内置估算。该
  环境的Qwen3-4B为36层、8个KV head、`head_dim=128`、BF16，即147456 bytes/token和
  2359296 bytes/16-token block；旧`head_dim=80`速查值会把容量低估37.5%；
- 只为该诊断把CPU池提高到可容纳完整reference并留小幅块余量，同时在结果中记录
  requested/effective/minimum预算、geometry来源、dtype和bytes/token；
- 外层门禁要求同一selected key完成
  `SSD published/complete → SSD load → job → flight → GPU`，并检查块、字节、token、位置、
  external counter和最终零状态；SSD publication/store/load的物理bytes必须等于记录的完整
  块geometry。CPU ready命中、全局SSD写入或exact都不能代替。

### 教训

功能门禁必须先构造可达的物理前置条件。受控LRU只隔离数据面，不代表默认在线策略表现；
容量应按真实KV geometry计算，不能用模型名速查表或全局迁移计数推断目标prefix已进入SSD。
