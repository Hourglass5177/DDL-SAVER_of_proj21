# vLLM OffloadingConnector GPU层驱逐策略集成方案

日期：2026-06-24 | 作者：高致远

## 背景

SAVER算法在模拟器中已验证优势（8维FTRL+幽灵追踪+逐层预算），但在真实系统中优势微小。根因分析发现：

1. **LMCache架构边界**：当前Proj21Connector继承自LMCacheConnectorV1Dynamic，策略仅注入LMCache的CPU缓存层`POLICY_MAPPING`，GPU层驱逐由vLLM的`KVCacheManager`独立控制
2. **评测系统缺陷**：`cache_hit_rate`聚合所有token掩盖了驱逐质量差异，`context_extension_factor`公式有误
3. **学术界共识**：纯驱逐策略改进的TTFT上限5-15%，大幅提升需架构级改动

## 方案调研

### 已排除的方案

- **PR #43946 OffloadingConnector + register_eviction_listener**：未被合并（Open状态，需rebase）
- **tierKV模式拦截save_kv_layer**：只能影响save决策，不能影响GPU驱逐选择
- **monkey-patch BlockPool**：修改vLLM源码，违反比赛约束

### 选定方案：vLLM原生OffloadingConnector + 自定义CachePolicy

vLLM v0.23.0已有正式的out-of-tree插件系统：

- `OffloadingSpecFactory`通过`spec_module_path`支持自定义Spec
- `CachePolicy`抽象基类（`vllm.v1.kv_offload.cpu.policies.base`）提供`evict(n, protected)`接口
- `TieringOffloadingSpec.get_manager()`创建`CPUPrimaryTierOffloadingManager(cache_policy=...)`

**这是完全不修改vLLM源码的正规路径。**

### 接口链

```
kv_transfer_config = {
    "spec_module_path": "src.runtime.proj21_offload_spec",
    "spec_name": "Proj21TieringOffloadingSpec",
    "eviction_policy": "lru",  // 字符串参数，但我们覆写get_manager()绕过
}
        ↓
OffloadingSpecFactory.create_spec()  // 通过importlib加载
        ↓
Proj21TieringOffloadingSpec.get_manager()  // 覆写，注入自定义CachePolicy
        ↓
CPUPrimaryTierOffloadingManager(cache_policy=我们的策略)
        ↓
CachePolicy.evict(n, protected)  // GPU→CPU驱逐时调用
```

### 架构变更

```
当前（LMCache包装，触不到GPU）：
  vLLM GPU → LMCacheConnectorV1 → Proj21Connector → LMCache CPU Backend → policy

改为（vLLM原生Offloading，直接GPU层控制）：
  vLLM GPU → OffloadingConnector → Proj21OffloadingSpec → CPUPrimaryTier → 我们的CachePolicy
```

### CachePolicy接口

```python
class CachePolicy(ABC):
    @abstractmethod
    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, BlockStatus]] | None: ...
    @abstractmethod
    def touch(self, keys: Iterable[OffloadKey]) -> None: ...
    @abstractmethod
    def insert(self, key: OffloadKey, block: BlockStatus) -> None: ...
    @abstractmethod
    def remove(self, key: OffloadKey) -> None: ...
    @abstractmethod
    def get(self, key: OffloadKey) -> BlockStatus | None: ...
    @abstractmethod
    def clear(self) -> None: ...
```

### 代价

- 放弃LMCache的disk/Redis后端（OffloadingConnector仅支持CPU+次级层）
- 加载/预取策略需重新适配OffloadingManager接口
- 需要新建约200行自定义Spec模块

## 实现计划

1. 创建`src/runtime/proj21_offload_spec.py`：继承`TieringOffloadingSpec`，覆写`get_manager()`
2. 创建`src/runtime/proj21_cache_policy.py`：实现`CachePolicy`，复用SAVER 8维打分+幽灵追踪+FTRL
3. 修改benchmark脚本：从Proj21Connector切换到OffloadingConnector+自定义spec
4. 保留`proj21_policy.py`中的策略逻辑，复用`_parse_tag`和MetadataRegistry
