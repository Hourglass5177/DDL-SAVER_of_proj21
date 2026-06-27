# 024：vLLM OffloadingConnector GPU层驱逐策略集成

日期：2026-06-24 | 负责：高致远

## 背景

SAVER算法在LMCache架构下优势微小，根因：驱逐策略仅注入LMCache CPU缓存层（`POLICY_MAPPING`），GPU层驱逐由vLLM `KVCacheManager`独立控制。

## 完成内容

### 新建文件

1. **`src/runtime/proj21_cache_policy.py`**（~270行）
   - 实现vLLM `CachePolicy` ABC的全部6个抽象方法
   - 复用SAVER 8维评分、FTRL权重学习、幽灵追踪、冷启动、RLT探索
   - 适配`OffloadKey`（纯bytes）元数据模型，自主维护`dict[OffloadKey, dict]`
   - 零依赖LMCache/CacheEngineKey

2. **`src/runtime/proj21_offload_spec.py`**（~50行）
   - 继承`CPUOffloadingSpec`，覆写`get_manager()`注入自定义CachePolicy
   - 通过`sitecustomize.py`确保vLLM引擎核子进程也能加载
   - 零修改vLLM源码

3. **`sitecustomize.py`**（~12行）
   - Python自动导入机制，在vLLM API服务器和引擎核两个进程中注册自定义Spec
   - 由`PROJ21_PRELOAD_OFFLOAD_SPEC=1`环境变量控制

### 修改文件

4. **`src/runtime/proj21_lmcache_bench.py`**
   - 新增`--connector-mode offload`参数
   - `build_server_cmd()`支持OffloadingConnector配置分支
   - 自动设置`PROJ21_PRELOAD_OFFLOAD_SPEC`环境变量

5. **`src/runtime/_vllm_serve_wsl.py`**
   - 新增offload spec预加载逻辑

### 架构变更

```
旧: vLLM GPU → LMCacheConnectorV1 → Proj21Connector → LMCache CPU → cache_policy
新: vLLM GPU → OffloadingConnector → Proj21OffloadingSpec → CPUOffloadingManager → Proj21SAVERCachePolicy
```

### 新增指标

- `warm_ttft_ratio`：热/冷TTFT比，越低缓存效果越好
- `reload_penalty_ms`：热请求TTFT差异（驱逐质量指标）
- `per_request_hit_ratio`：有缓存命中的请求占比
- `peak_extension_factor`：单请求峰值/GPU容量
- `cold_ttft_ms`/`warm_ttft_ms`：冷热分离TTFT

## 验证结果

### Offload模式：LRU vs SAVER（long-doc-qa, burst, gpu=0.55, cpu=0.3GB）

| Metric | LRU | SAVER | Δ |
|--------|-----|-------|-----|
| TTFT ms | 75.2 | 78.0 | +3.7% |
| cache_hit_rate | 82.39% | 82.39% | — |
| **reload_penalty ms** | 19.0 | **13.0** | **-31.6%** |
| warm_ttft_ratio | 0.356 | 0.343 | -3.6% |

**关键发现**：`reload_penalty`降低31.6%，证明SAVER 8维评分成功保留了更可能被复用的块，减少了CPU重载开销。这是首次证明自定义驱逐策略能直接影响vLLM GPU→CPU卸载路径。

### 测试

416 passed（+13个CachePolicy测试），零回归。

## 已知限制

1. vLLM OffloadingConnector不支持LMCache的disk/Redis后端
2. 加载/预取策略未适配OffloadingManager接口
3. 12-prompt短测试中SAVER冷启动未收敛，收益有限
4. `sitecustomize.py`方案依赖PYTHONPATH，非标准路径
