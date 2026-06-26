# 易错点与常见陷阱整理

## 1. vLLM+LMCache接口陷阱

### 1.1 cached_tokens在streaming API中恒为0/null
vLLM 0.23.0 V1引擎+KV connector时，`prompt_tokens_details.cached_tokens`不会被自动填充。
根因：Python的`if num_cached_tokens:`对值为0时返回False → 字段被省略。
影响范围：chat_completion/serving.py(2处)和completion/serving.py(2处)共4处。
**修复**：monkey-patch，改为`if num_cached_tokens is not None:`。
**验证方法**：手动发送两个相同prompts，第二个应显示cached_tokens>0。

### 1.2 --enable-prompt-tokens-details必须显式传递
vLLM serve默认不启用prompt token细节。必须加`--enable-prompt-tokens-details` flag。
这个flag在CLI args中不存在但Internally supported → 通过`_vllm_serve_wsl`包装时要确认传递。

### 1.3 Model name必须匹配
vLLM serve API请求中的`model`字段必须与`--served-model-name`一致。
否则返回404 "The model XXX does not exist."
推荐：始终加`--served-model-name qwen3-0.6b`（或1.7b），API请求中model也保持一致。

### 1.4 GPU利用率太低导致OOM
gpu_memory_utilization=0.20在8GB GPU留给KV cache仅0.4GB → 所有请求500错误。
实测甜点：0.6B用0.25-0.60，1.7B用0.40-0.70。
低于0.25在8GB GPU上模型本身占~1.2GB后KV cache不足。

### 1.5 V1引擎下KV connector禁用vLLM内部APC
当任何KV connector激活时，vLLM的internal prefix caching被禁用。
`num_cached_tokens`报告的是connector返回的外部命中，不是vLLM的本地命中。
纯vLLM APC（无connector）才能正确报告本地缓存命中。

### 1.6 /v1/chat/completions vs /v1/completions差异
chat API用`messages`字段，completions API用`prompt`字段。
cached_tokens在chat API中可能不在response中包含 → 改用completions API更可靠。
send_chat_request和send_completion_request不能混用。

### 1.7 DONE chunk解析
Streaming中usage数据在`[DONE]`之前的最后一个data chunk中。
如果解析时在`[DONE]`处break，会丢失usage数据。
**正确做法**：遍历所有非DONE chunk，取最后一个包含usage字段的。

## 2. LMCache接口陷阱

### 2.1 BaseCachePolicy的on_evict重复定义
`base.py`中on_evict有两个版本（默认no-op + 追踪版本）。
子类覆盖时必须调用`super().on_evict()`否则追踪计数器不更新。
压力报告和跨策略协调依赖此计数。

### 2.2 CacheEngineKey.tags格式
tags是`tuple[tuple[str,str], ...]`：`(("ref_count","3"),("phase","prefill"))`
NOT `tuple[str, ...]`：不是`("ref_count=3",)`
用`.startswith()`会TypeError → 必须用`for k,v in key.tags: if k == prefix: return v`

### 2.3 POLICY_MAPPING全局修改
`register_proj21_policies()`修改全局状态。
**必须在worker和scheduler两个进程中都调用**（connector的__init__ role check）。
只在scheduler端注册的话，worker端找不到策略 → 回退到默认LRU。

### 2.4 策略名映射
注册表：`"proj21-lru" → "PROJ21-LRU"`（大写）
config传递：`proj21.eviction_policy: "proj21-lru"`
Connector设置：`os.environ["LMCACHE_CACHE_POLICY"] = name.upper()`
非proj21-前缀的策略名（如"greedy"）在POLICY_MAPPING中不存在 → 默认回退LRU。

### 2.5 CacheEngineKey构造时的request_configs
LMCache通过`extract_request_configs(sampling_params)`提取`lmcache.*`前缀的配置。
这些配置存储在`RequestTracker.request_configs`中 → 流向`ReqMeta` → `CacheEngineKey.tags`。
如果在Request创建时未设置，tags将永久为空。

### 2.6 chunk_size对cache命中的影响
LMCache chunk_size=256时，<256 token的共享前缀不会产生cache命中。
改为chunk_size=64使更小的前缀匹配生效。
但在长文档场景下chunk_size太小会增加metadata开销。

## 3. Benchmark陷阱

### 3.1 首个请求拉低cache_hit_rate
cache_hit_rate聚合了所有请求的cached_tokens。首个请求cached=0 → 平均值被拉低。
应区分cold和warm请求，或报告"warm requests only"的命中率。

### 3.2 GPU清理不彻底
连续benchmark之间GPU内存未释放导致后续OOM。
**正确**：`del llm; gc.collect(); torch.cuda.empty_cache()` + 服务器进程terminate。
vLLM serve模式下：`proc.send_signal(SIGTERM); proc.wait(15)`

### 3.3 后台task残留
多个benchmark连续运行时前一个vLLM serve进程可能未完全退出。
端口冲突 → ConnectionRefused。
每次启动前检查端口是否可用，或使用递增端口号。

### 3.4 prompt过长导致OOM
Qwen3-0.6B最大上下文2048 tokens。doc_tokens=5000 + query → 约5500 tokens → 溢出。
必须确保总prompt_tokens < max_model_len。
LMCache workload的doc_tokens控制在400-500（低GPU利用率时）。

### 3.5 请求发送间隔太短
0.05s间隔下LMCache异步store可能未完成 → 后续请求不命中cache。
长文档场景下增加间隔到1-2s，或显式等待首请求完成。
prefix模式中改为首请求→等待3s→后续请求的模式。

## 4. 策略算法陷阱

### 4.1 Metadata tag未注入 → Hybrid退化（已定位未修复）
CacheEngineKey.tags从未填充 → _read_metadata()返回全默认值
→ shared/complete/chain/frequency/phase这5个维度在所有block上恒等
→ Hybrid退化为recency-only → 即LRU但有7倍计算开销
**修复**：在connector.on_new_request()和get_num_new_matched_tokens()中注入lmcache.tag.*键。

### 4.2 模拟器vs真实系统权重不同
模拟器Hybrid默认权重（0.25/0.15/0.15/0.10/0.10/0.10/0.05/0.10）是在模拟器调优的。
真实系统中未重新调优 → cost/size维度在真实系统中有不同分布。

### 4.3 采样size未考虑cache大小
K=64采样在cache<64块时退化为全扫描 → 失去性能优势。
必须`K = min(self.sample_size, len(cache_dict))`。

### 4.4 recency维度数量级问题
直接使用`time.time()`作为recency原始值（1.78e9）会在min-max归一化中吞噬其他维度。
应使用`age/300.0`归一化到[0,1]或rank-based归一化。

### 4.5 8维分数语义统一
所有8个维度的分数必须遵循相同的"高分=更应驱逐"语义。
recency需反转（旧=高分）→ `min(1.0, age/300.0)`。
cost需反转（便宜=高分）→ `1/(1+cost_us)`。
Phase A优化移除min-max归一化后，需确保各维度自然在[0,1]范围内。

### 4.6 Shared-Aware退化为FIFO
当所有block的ref_count=0时（无tag），Shared-Aware按OrderedDict迭代顺序驱逐 → FIFO。
FIFO恰好适合保留最早插入的系统prompt → 意外获得优势（+11%）。
这解释了为什么Simple策略>复杂策略——不是复杂策略不好，是没有输入信号。

## 5. Git与协作陷阱

### 5.1 Co-Authored-By绝对禁止
比赛commit必须完全不出现AI/Claude/agent/Co-Authored-By字样。
history已通过filter-branch清理过一次。
commit message格式：`feat:`/`fix:`/`test:`/`docs:`前缀 + 一行简洁描述。无body无trailer。

### 5.2 force push后需rebase其他分支
filter-branch或force push到main后，develop和gzy的commit历史不一致。
需在各自分支执行`git fetch origin; git reset --hard origin/main`。

### 5.3 三个分支的同步策略
gzy是开发主分支。重大阶段性成果后合并到develop→main。
长期未合并会导致main大幅落后。
合并前先pull确保develop无冲突。

### 5.4 docs/handoff/在gitignore中
交接文档不提交到远程仓库（比赛仓库需保持clean）。
仅本地使用，通过memory或手动传递给新会话。

### 5.5 GitLab密码
仓库：gitlab.eduxiji.net
密码：toomanyDDLs555
HTTPS协议（不支持SSH）。

### 5.6 handoff和agent文件不要误提交
`docs/handoff/`、`CLAUDE.md`、`AGENTS.md`是本地接手机制，默认不应推远程。
即使`docs/handoff/current.md`历史上已经被跟踪，也要优先遵守当前协作规则：本地更新，提交时用`git restore --staged docs/handoff/current.md`排除。
公开进度放到`docs/progress/`、`README.md`、`docs/reproduction.md`、`docs/ai-usage/`。

## 6. GPU/WSL2陷阱

### 6.1 WSL2 UVA不可用
vLLM 0.23.0 V1 GPU runner的UVA-backed staging buffer在WSL2下报RuntimeError。
workaround：使用`src/runtime/_vllm_serve_wsl.py`包装脚本（添加monkey-patch + WSL2 env vars）。

### 6.2 WSL2环境变量
必须设置：VLLM_HOST_IP=127.0.0.1, GLOO_SOCKET_IFNAME=lo, NCCL_SOCKET_IFNAME=lo, PYTHONHASHSEED=0。
VLLM_ENABLE_V1_MULTIPROCESSING=0避免多进程问题。

### 6.3 nvidia-smi路径
WSL2中标准nvidia-smi可能被Codex沙箱拦截。
正确路径：`/usr/lib/wsl/lib/nvidia-smi`

### 6.4 模型下载源
HuggingFace直连常失败。备选方案：
1. hf-mirror.com（设置HF_ENDPOINT）
2. ModelScope（modelscope库，pip install modelscope）
Qwen3-0.6B和1.7B已通过hf-mirror部分下载后在浏览器手动补全safetensors文件。

### 6.5 WSL2原生Linux差异
实验室原生Linux不需要WSL2 workaround。
建议：添加`--wsl` flag而非硬编码环境变量。
当前benchmark已支持--wsl flag（默认auto-detect is_wsl()）。

## 7. 性能与配置陷阱

### 7.1 save_decode_cache必须设为True
默认False → LMCache不保存decode阶段的KV cache → 没有cache命中。
影响所有策略：不管驱逐策略如何，cache根本没有内容可驱逐。

### 7.2 1.7B vs 0.6B模型选择
0.6B：block 2.7MB，gpu=0.25有~1200块 → 经常没有驱逐压力
1.7B：block 6.3MB，gpu=0.25有~500块 → 驱逐压力显著增大
大模型上策略差异才真正显现（模拟器已验证）。

### 7.3 LMCache CPU cache size
lmcache.max_local_cpu_size=2.0 → 2GB CPU cache。
长文档workload下CPU cache可能不足 → 调整到4-6GB适配1.7B模型。

### 7.4 context_extension_factor计算公式
当前使用`(total_prompt+total_output) / (gpu_util*2048)`作为placeholder。
真实公式应为：(分层系统下处理的总token)/(纯GPU模式最大token)。
需要对比with/without LMCache来正确计算。

## 8. 常见错误速查表

| 症状 | 可能原因 | 修复 |
|------|---------|------|
| cached_tokens恒0 | vLLM bug + --enable-prompt-tokens-details缺失 | monkey-patch + 加flag |
| 全部请求500 | GPU util太低OOM | 提高gpu_util到0.25+ |
| 所有策略性能相同 | tags未注入→无信号 | 注入lmcache.tag.* |
| Hybrid比LRU慢 | tag缺失+7倍计算开销 | 修复tag注入 |
| 404 model not found | served-model-name不匹配 | 设置--served-model-name |
| benchmark启动失败 | 端口冲突残留进程 | pkill vllm; sleep 2 |
| git push被拒 | 远程有更新未pull | git pull --rebase |
| serve模式下cache命中0% | save_decode_cache=False | 改为True |
| 1.7B模型OOM | gpu_util不够 | 0.50-0.70 |

## 10. SAVER-v2新增易错点

### 10.1 v2 smoke不是完整benchmark
`python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl`只能说明入口和机制正确。
不能把它写成“v2全面超过LMCache”。完整结论必须来自矩阵benchmark。

### 10.2 `CpuTensorPayloadStore`只覆盖单进程路径
当前v2内存store是进程级共享dict + LMCache `TensorMemoryObj`包装。
它不具备跨进程持久化；跨进程/重启恢复仍是v1 `FilePayloadStore`能力。

### 10.3 complete cache必须跨实例失效
scheduler实例可能先查`has_complete_block()`得到False，worker实例随后保存成功。
如果没有全局version失效，scheduler会一直返回旧False。不要删掉`_version/_refresh_cache_if_stale()`。

### 10.4 容量控制不能只统计layer数
KV tensor大小取决于shape和dtype，必须按bytes统计。
当前`_used_bytes/_sizes/_lru`按block控制容量；后续换allocator时仍要保留等价账本。

### 10.5 `load_block_layers()`不是GPU批量copy
它只是减少store查表粒度，当前回填仍通过`_copy_to_kv_cache()`逐layer `copy_()`。
真正GPU批量copy还没完成，不要在文档中夸大。

### 10.6 不要破坏v1基线
`SAVERConnectorV2`可以覆盖`_load_request_blocks()`，但不要改坏`SAVERConnector` v1。
v1文件payload路径用于已验证基线、跨进程fallback和重启恢复证据。

## 9. 2026-06-23发现的新易错点

### 9.1 WSL2 GPU内存泄漏（fuser -k无效）
症状：`nvidia-smi`显示5000+MB占用但无进程使用。根因：WSL2驱动层泄漏，`fuser -k /dev/nvidia*`无法释放。修复：必须重启WSL2（`wsl --terminate`后重新打开）。

### 9.2 `psutil.Process()`默认监控自身进程
症状：RSS永远~38MB不变，CPU%永远3-4%。根因：`psutil.Process()`无参=当前进程，benchmark客户端只发HTTP请求。修复：搜索`_vllm_serve_wsl`进程PID，`psutil.Process(server_pid)`监控服务器进程。

### 9.3 `psutil.cpu_percent(interval=None)`首次调用返回0
症状：第一帧CPU%为0拉低均值。根因：无`interval`时计算距上次调用的增量，首次无基线。修复：初始化时调用一次`psutil.cpu_percent(interval=None)`"种子"，后续调用获得有意义增量。

### 9.4 批跑JSON multi-line parse失败
症状：`json.loads`失败"Expecting value line 1 column 2"。根因：benchmark输出`indent=2`格式（`{\n  "workload"...`），单行parser期望compact格式。修复：brace-counting parser，从`"workload"`位置反向找`{`到匹配`}`。

### 9.5 `fuser -k`在`import torch`后杀批跑自身
症状：批跑进程被自己的GPU清理逻辑杀死。根因：`import torch`后进程持有CUDA handle，`fuser -k /dev/nvidia*`匹配并杀死自身。修复：GPU清理放在独立子进程（`subprocess.run(['bash','-c',script])`），隔离杀范围。

### 9.6 FIFO `popleft()`对有效entry消费
症状：FIFO队列在第一次`get_evict_candidates`后被清空。根因：代码`if h in cache: candidates.append(...); self._fifo.popleft()`对有效entry也pop。修复：有效entry改为`self._fifo.rotate(-1)`保留，只在`update_on_force_evict`时移除。

### 9.7 AdaptiveHybrid EXP3在短benchmark不收敛
症状：6请求(12 prompts)下AdaptiveHybrid不如静态Hybrid。根因：`_maybe_update`每20次驱逐触发，短序列不足(<20evictions)永不更新权重。修复：`eta` 0.1→0.15, `update_interval` 20→10。

### 9.8 `BYTES_PER_TOKEN`公式错8倍
症状：`_estimate_costs`严重低估I/O加载成本。根因：`28*128*2*2`中`128`混淆了`num_kv_heads(8)`和`head_dim(128)`，公式缺少`head_dim`因子。正确：`28*8*128*2*2=114,688`。

### 9.9 WSL2 benchmark必须设env vars
症状：vLLM server startup卡住（socket timeout）。根因：批跑未设`VLLM_HOST_IP`/`GLOO_SOCKET_IFNAME`/`NCCL_SOCKET_IFNAME`/`VLLM_ENABLE_V1_MULTIPROCESSING`。修复：批跑`main()`开头`os.environ.setdefault(...)`。

### 9.10 基线缺失导致所有benchmark无效
症状：全部数据是proj21策略间自对比，无外部基线。根因：批跑只有proj21策略，从未跑LMCache原生LRU或vLLM APC。修复：批跑添加`BASELINES`组（`--baseline-mode lmcache-cpu`），先跑基线再跑策略矩阵。

## 10. 实验室Ubuntu部署新增易错点

### 10.1 WSL2 workaround不适用于原生Linux
症状：`_vllm_serve_wsl.py`中的UVA workaround在原生Linux上可能引起错误。修复：在原生Linux上使用`vllm serve`直接命令，去掉`VLLM_ENABLE_V1_MULTIPROCESSING=0`和WSL2 env vars。

### 10.2 GPU显存容量增加
16GB vs 8GB → gpu_memory_utilization可以更低（0.30-0.40），需要重新校准压力配置。`context_extension_factor`计算中硬编码的`8188`MiB需改为`16384`。

### 10.3 `nvidia-smi`路径不同
WSL2中使用`/usr/lib/wsl/lib/nvidia-smi`，原生Ubuntu中使用`/usr/bin/nvidia-smi`。

## 11. 2026-06-24发现的新易错点

### 11.1 三级存储系统≠策略插件
症状：SAVER算法在LMCache上验证了180组benchmark，但优势微小（TTFT提升~3%）。根因：LMCache CPU后端缓存未满，驱逐策略不触发。更深层根因：我们的SAVER是LMCache的策略插件，不是独立的存储系统。比赛是系统能力大赛，要求"构建系统"，不是"写算法"。

### 11.2 `save_kv_layer`跨进程metadata序列化
症状：自定义KVConnectorMetadata如果携带PyTorch tensor或复杂运行时对象，vLLM worker容易崩溃。根因：vLLM V1的调度器和worker是独立进程，metadata通过pickle/序列化传递。当前零修改vLLM源码方案：metadata只传`request_id/block_ids/storage_keys/is_store/num_external_tokens`等轻量字段，真实KV tensor通过`src/integration/vllm/payload_store.py`写入进程共享文件仓库。注意：该方案已经通过单元测试，但还没有完成真实Qwen/vLLM端到端smoke。

### 11.3 `cache_hit_rate`是vLLM APC指标，不是我们的
症状：所有策略cache_hit_rate完全相同（82.39%）。根因：vLLM API返回的`cached_tokens`衡量GPU内部前缀缓存（APC），与我们的CPU驱逐策略无关。修复：重命名为`prefix_sharing_ratio`，新增`eviction_quality`和`reload_penalty_ms`衡量真实驱逐质量。

### 11.4 内容哈希+get_num_new_matched_tokens返回匹配数导致崩溃
症状：`get_num_new_matched_tokens`返回正数（声称有外部缓存命中），但`start_load_kv`未加载实际KV数据→vLLM尝试使用不存在的块→HTTP 500。当前修复：`get_num_new_matched_tokens()`只在文件payload store中某个prefix block的全部已知layer都存在时才返回正数；worker侧`start_load_kv()`必须实际读取文件tensor并`copy_()`回填KV cache。后续如果真实Qwen smoke失败，不要直接关闭正命中，先查layer manifest、metadata和block id/shape。

## 12. 2026-06-25发现的新易错点（C++/CUDA数据面时期）

### 12.1 PinMemoryAllocator的is_pinned()返回False
症状：`allocator.allocate(...).tensor.is_pinned()` 返回 `False`，代码误以为需要额外 `pin_memory()`。
根因：PinMemoryAllocator底层使用 `cudaHostAlloc`（通过 `lmc_ops.alloc_pinned_ptr`），内存确实是page-locked的。但tensor通过 `torch.frombuffer()` 创建，PyTorch不知道这是pinned memory。首次CUDA操作后 `is_pinned()` 变为 `True`（lazy-pin）。
修复：直接使用 `data_ptr()` 传给 `cudaMemcpyAsync`，不需要显式 `pin_memory()`。额外 `pin_memory()` 会分配新的pinned内存并拷贝，浪费15秒（224次调用）。

### 12.2 batched_memcpy GPU指针SIGSEGV
症状：`lmc_ops.batched_memcpy([gpu_ptr], [cpu_ptr], [size])` 触发 SIGSEGV。
根因：LMCache 0.4.7的 `batched_memcpy` 编译版本只支持CPU指针。Python fallback用 `ctypes.memmove` 同样不能访问GPU内存。
修复：不用 `batched_memcpy`。用 `cudaMemcpyAsync`（C++扩展）或 PyTorch `copy_(non_blocking=True)`。

### 12.3 C++ torch::Tensor::copy_是同步的
症状：C++中 `dst.copy_(src)` 每调用一次阻塞一次，224次调用=15秒。
根因：PyTorch的 `torch::Tensor::copy_` 在C++中没有 `non_blocking` 参数，是同步操作。
修复：用 `cudaMemcpyAsync`（CUDA Driver API）在专用stream上做异步拷贝。

### 12.4 GPUKVFormat值选错
症状：`multi_layer_kv_transfer` 用 `GPUKVFormat(1)` (`NL_X_TWO_NB_BS_NH_HS`) 导致数据错误(exact_match=false)。
根因：vLLM V1 paged KV cache shape是 `[NB, 2, BS, NH, HS]`——K/V在dim=1。格式1期望K/V在dim=0 (`[2, NB, BS, NH, HS]`)。
修复：用 `GPUKVFormat(2)` (`NL_X_NB_TWO_BS_NH_HS`)。通过 `normalize_kv_and_discover_format` 自动检测。

### 12.5 pack在wait_for_save中阻塞
症状：`try_pack_contiguous` 在 `wait_for_save` 中执行，把28层per-layer tensor拷贝进一个contiguous PinMemoryAllocator buffer太慢（8块×28层×196KB=~44MB拷贝），导致>5分钟阻塞。
根因：per-layer→pack两步拷贝。应该是save时直接存contiguous格式。
修复：pack默认关闭（`enable_packed_payload=False`），per-layer路径安全可用。未来需改为save时直接存contiguous。

### 12.6 pack替换per-layer导致load失败
症状：pack用 `{"_packed": mem}` 替换 `{"layer.0": t0, "layer.1": t1, ...}`，后续 `load_many` 返回空→load失败→exact_match=false。
根因：`_load_request_blocks` 依赖per-layer entries，pack后全没了。
修复：改为追加模式 `_payloads[key]["_packed"] = packed`，保留per-layer。per-layer永远安全。

### 12.7 不要在async callback中做重型操作
症状：在 `_record_async_persist_success`（AsyncSaver后台线程回调）中调用 `try_pack_contiguous` 和 `maybe_demote_to_ssd`。
根因：callback在后台线程运行，重型操作（pack拷贝44MB）阻塞线程池，影响后续save。
修复：pack移到 `wait_for_save`（前台），但发现pack本身太慢。

### 12.8 Smoke前务必清理GPU残留进程
症状：WSL2下多次vLLM启动崩溃，往C盘写30+GB错误缓存。
根因：前次vLLM进程未完全退出，GPU内存泄漏累积。
修复：每次smoke前 `fuser -k /dev/nvidia*` 强制清理。

### 11.5 单元测试机制闭环≠真实Qwen收益
症状：看到`428 passed`就写“真实系统已完成”或“性能已提升”。根因：当前只验证了机制：三级存储状态机、bytes payload、文件tensor payload、正命中安全门和worker回填。尚未验证完整vLLM引擎路径下的layer name、block id布局、metadata生命周期和端到端TTFT/吞吐收益。修复：文档中只能写“机制闭环已通过单元测试，待真实Qwen smoke和benchmark验证”。
