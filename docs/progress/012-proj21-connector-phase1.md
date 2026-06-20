# 012：Proj21Connector Phase 1 — LMCache策略决策点接入

- 日期：2026-06-20
- 阶段：阶段3 Phase 1 — LMCache决策点接入

## 完成内容

### Proj21Connector 架构升级

`src/runtime/proj21_connector.py` 从 no-op pass-through（继承 `KVConnectorBase_V1`）升级为 **继承 `LMCacheConnectorV1Dynamic`**（LMCache v1 连接器）。类层次：

```
KVConnectorBase_V1
  └── LMCacheConnectorV1Dynamic  (LMCache包)
        └── Proj21Connector      (本队, out-of-tree)
```

**Scheduler 侧策略决策点**：

1. **`get_num_new_matched_tokens`** — 调用 LMCache 的 prefix lookup 后，应用 `proj21.min_retrieve_tokens` 阈值过滤。若命中 token 数低于阈值，返回 0（vLLM 重算），但 LMCache 内部的 LoadSpec 仍然保留（已缓存 chunk 不会被重复 store）。

2. **`build_connector_meta`** — 当前完全委托给 LMCache，作为未来 skip_save / 驱逐覆盖的预留 hook 点。

**Worker 侧**：全部继承自 `LMCacheConnectorV1Dynamic`，不覆写任何方法。LMCache 的数据搬运路径完全不变。

### 策略参数传递

通过 `kv_connector_extra_config` 的 `proj21.*` 前缀传递策略参数，与 `lmcache.*` 前缀互不干扰：

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `proj21.min_retrieve_tokens` | int | 0 | 命中低于此阈值时跳过 retrieve |
| `proj21.force_skip_save` | bool | False | 全局跳过所有 KV store（设置 `LMCACHE_FORCE_SKIP_SAVE` 环境变量） |
| `proj21.skip_save_decode` | bool | False | 预留：decode 阶段跳过 KV 保存 |

`proj21.force_skip_save` 在 `super().__init__()` 之前设置环境变量 `LMCACHE_FORCE_SKIP_SAVE`，确保 LMCache 初始化时就能读取。

### 策略配置文件

新增三个配置文件：

| 文件 | min_retrieve | force_skip_save | 行为 |
|------|-------------|-----------------|------|
| `configs/proj21_default.yaml` | 0 | False | 与 LMCacheConnectorV1 完全一致 |
| `configs/proj21_pass_through.yaml` | 999999 | False | 所有命中强制重算（模拟 Stage 2 no-op） |
| `configs/proj21_aggressive_skip.yaml` | 512 | True | 短命中跳过 + 全局不 store |

### 多配置 Smoke 测试

`src/runtime/proj21_connector_smoke.py` 升级为多配置对照测试：

- 使用 2-request shared-prefix 模式（与 LMCache offload smoke 相同）
- 4 个测试场景：default、pass_through、threshold、force_skip_save
- 每个测试输出 JSON summary
- 基于启发式 timing 规则给出 PASS/INCONCLUSIVE 结论

## 验证结果

### 导入验证

```
Proj21Connector: <class 'src.runtime.proj21_connector.Proj21Connector'>
Bases: ['Proj21Connector', 'LMCacheConnectorV1Dynamic', 'KVConnectorBase_V1', 'ABC', 'object']
```

类层次正确，`LMCacheConnectorV1Dynamic` 是可子类化的具体类（无未实现 abstract 方法）。

### 语法验证

所有修改文件通过 AST 语法检查。

### 完整 smoke 测试

待 WSL2 GPU 环境运行。脚本入口：

```bash
./scripts/run_proj21_connector_smoke.sh
./scripts/run_proj21_connector_smoke.sh --tests default pass_through
```

## 设计决策

### 为什么子类化而非组合

1. `LMCacheConnectorV1Dynamic` 已做好对 `LMCacheConnectorV1Impl` 的完整委托。
2. 子类化只需覆写2个 scheduler 方法即可插入策略，worker 侧零代码。
3. 避免双重包装——若组合内嵌 `LMCacheConnectorV1Dynamic`，每次方法调用会多一层间接。

### 为什么不在 build_connector_meta 中修改 skip_save

LMCache 已有完善的内置机制：
- `save_decode_cache` 控制 decode 阶段 KV 保存
- `priority_limit` 按请求优先级控制 store
- `LMCACHE_FORCE_SKIP_SAVE` 全局跳过

当前通过 `proj21.force_skip_save`（映射到 env var）和 `lmcache.save_decode_cache`（映射到 extra_config）即覆盖 Phase 1 需要的所有 skip_save 场景。未来按请求类型区分的 skip_save 策略可在 `build_connector_meta` hook 中实现。

## 下一步

- 真实 GPU smoke 测试验证行为差异（需 WSL2 终端）
- 通过 LMCache 日志确认 hit/retrieve/store 差异
- 进入 Phase 2：驱逐策略和加载策略并行实现
