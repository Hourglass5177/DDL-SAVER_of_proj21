# 进度记录索引

## 最新进展（2026-06-29）

### v3: warmTTFT 25x 提升 + 低 GPU exact_match 恢复（BUG 19）
- **高 GPU warmTTFT 1944ms→75ms**：根因是 `@maybe_transfer_kv_layer` 每次前向传播中每层调用 `save_kv_layer`，SAVER 对每个 block 做 `.cpu()`（288 次 GPU 同步/请求），warm recovery 请求也不例外。修复：跳过已存储 block 的重复保存（Fix 1A）+ 跳过完全预热请求的整个 save_kv_layer（Fix 1C）。
- **低 GPU exact_match=false→true**：根因是 CPU pool 被 filler 淹没 + shared prefix block 被逐出 + Ghost+FTRL 收敛不及。修复：分级 protection_steps（prefix 3×, body 2×, decode 1×, Fix 2A）+ 提高 FTRL chain 权重（Fix 2B）+ 低 GPU 退化 LRU（Fix 2C）+ protection_steps 5→8（Fix 2D）。
- **方法**：3 个并行 Explore agent + 1 个 Plan agent 定位根因，代码优先调试，全程零跑测。
- 测试：87 passed，smoke exact_match=true warmTTFT=81ms，multi_round 矩阵 2/2 通过。
- 已知遗留：Ghost+FTRL 被保护压制（ghost=0），需后续调参平衡保护窗口和学习速率。

### v2 packed/MLT加载链路收敛（2026-06-29 接手修复）
- **packed payload默认启用**：`CpuTensorPayloadStore`和`SAVERConnectorV2`默认打开direct packed保存，save端直接写`KV_2LTD` contiguous buffer；仍可用`enable_packed_payload=false`显式关闭。
- **MLT默认同步**：原生Linux继续默认启用`multi_layer_kv_transfer`，但默认同步等待kernel完成，避免异步回填未完成时被当成正命中；异步路径改为`async_multi_layer_transfer=true`显式消融。
- **fallback语义修复**：packed unpack路径不再在实际GPU写入前标记`loaded_storage_keys`，避免部分加载/越界block跳过per-layer fallback。
- **越界防护**：MLT和unpack路径都会跳过超过paged cache容量的block id，避免把非法slot_mapping交给底层CUDA扩展。
- **验证**：`tests/test_saver/test_connector_payload.py -q` → 9 passed；待AutoDL原生Linux重新跑`saver-v2` smoke/matrix。

### Ghost+FTRL 在线学习闭环激活
- **BUG 13**: GhostTracker 和 FTRLLearner 为 scheduler/worker 各自实例化独立对象，registry 不互通 → ghost 永远为 0。
- **根因**: vLLM 为 scheduler 和 worker 角色各创建独立的 Connector 实例，各自有 Coordinator → EvictionEngine → GhostTracker。Scheduler 侧记录驱逐，Worker 侧通过 `_track_accesses` → `on_block_accessed` → `check_ghost` 检测 ghost 命中 — 但用的是不同实例的 registry。
- **修复** (commit `40619b7`): GhostTracker 和 FTRLLearner 改为 `SAVEREvictionEngine` 的 class-level 共享单例 (`_shared_ghosts`, `_shared_ftrl`)。
- **验证**: ctx=1024 gpu=0.35 multi_round → GHOST=27, FTRL=9, EVICT=8, DEMOTE=8, FORCED=4。156/156 success, coldTTFT=99ms, warmTTFT=70ms, cache_hit=0.81。

### GPU 饱和策略修复（BUG 10-13 相关链）
- **BUG 10+11**: Matrix runner 缩进错误 — `_save/cleanup/sleep/continue` 在 except 外，workload `try:` 在 for 循环外。
- **BUG 12**: `rsplit("|", 1)` 截断 block_hash → ghost registry key 与 lookup key 不匹配。
- **GPU 饥饿链**: `max_model_len=clen+512` 过度预留 + `max_num_seqs` 硬 cap=4 → GPU 利用 9-44% → vLLM 从不驱逐 → SAVER save 不触发 → catalog 空 → coordinator 无 block 可驱逐。
- **修复**: `max_model_len` 缩紧到 `clen+olen+64`，`max_num_seqs` 动态计算 (cap=24)，filler 计数改为自适应 `_compute_filler_counts`。

### 60 配置矩阵完成
- 60/60 rows (5 mode × 4 ctx × 3 gpu_util × 1 out): 0 errors, 0 server failures, 5 OOM skips。
- lmcache-cpu/apc/native: 11/11 exact_match ✅
- saver/saver-v2: 2/11 exact_match (ctx=1024 gpu≥0.45 时通过)
- **关键发现**: SAVER exact_match 在 ctx≥2048 时全部为 False，即使 gpu=0.50。LMCache 在所有配置下全部 True。

### AutoDL 网络限制导致 Tokenizer Hang 修复（BUG 9）
- `saver_workload.py:_tokens_for_text()` 中的 `AutoTokenizer.from_pretrained` 在 AutoDL（中国境内，huggingface.co 被墙）上无限阻塞。
- 修复: `local_files_only=True` + 5s `SIGALRM` 超时 + fallback。
- HF_ENDPOINT 已在 `_start_server` 中设置。

### LMCache 验证状态
- **LMCache 0.4.7 在 CUDA 13.0 + driver 580 上完全正常** — 之前误判为 LMCache hang
- lmcache-cpu smoke: 22/22, exact_match=true
- lmcache-cpu multi_round: 106/106, exact_match=true

## 之前进展（2026-06-28）

### v2 崩溃彻底修复（BUG 1-8）
- BUG 1: `_load_packed_blocks_unpack` Phase 2 死代码 → NameError
- BUG 2: PinMemoryAllocator clone 地址注入 → 内存损坏
- BUG 3-6: packed buffer 生命周期、泄漏、重复计数、gating 一致性
- BUG 7: `_load_request_blocks` try/except 防御
- BUG 8: MLT CUDA kernel hang (CUDA 13.0+r580) → 绕过改用 BatchedCppCopyAdapter

### v2 smoke 验证
- 22/22 success, exact_match=true
- 三级迁移: eviction=1, demote=8

## 验证
```bash
python -m pytest -q  # 85 passed
```
