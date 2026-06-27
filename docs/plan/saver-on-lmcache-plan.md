# SAVER-on-LMCache 全面改造升级计划

日期：2026-06-27　　|　　分支：develop　　|　　代号：SAVER-on-LMCache

## 〇、研究结论

### 结论1：HotMigrate的1.27x提升不是来自复杂算法

HotMigrate README第7节明确承认：MLP预测器、migration-value active、layer policy active全部处于"待接入主链路"状态。实际产生性能收益的是一条简单得多的异步缓存路径：GPU block密封 → async cudaMemcpy → CPU pinned pool → (压力大时) SSD段日志。他们真正做得好的不是算法复杂，而是把简单路径做到极致。

### 结论2：LMCache可以深度魔改

LMCache 0.4.7有明确的插件注入点：`StoragePluginInterface`（自定义存储后端）、`BaseCachePolicy`（自定义驱逐策略）、`GPUConnectorInterface`（自定义GPU传输）、`LMCStatsMonitor`（可观测性钩子）。编译后的.so文件（CUDA内核、分配器）不需要修改——它们是纯数据面，我们只需控制决策面。

### 结论3：当前最大问题是缺乏高压环境

HotMigrate的benchmark覆盖6个context长度（1024→24576）、2种workload、APC on/off。我们的benchmark只有smoke(12请求)+旧矩阵。SSD demote/load链路从未在真实vLLM压力下触发过。

---

## 一、新架构

```
                         ┌──────────────────────────┐
                         │   SAVER 策略引擎 (大脑)     │
                         │  catalog + Ghost + FTRL   │
                         │  + 8-dim scoring          │
                         │  + admission policy       │
                         └──────────┬───────────────┘
                                    │ 控制决策
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
              ┌──────────┐  ┌──────────┐  ┌──────────┐
              │ GPU Tier │  │ CPU Tier │  │ SSD Tier │
              │ (vLLM    │  │ (LMCache │  │ (LMCache │
              │  Block   │  │ PinMemory│  │ LocalDisk│
              │  Pool)   │  │ Allocator│  │ Backend) │
              └──────────┘  └──────────┘  └──────────┘
                    │               │               │
                    └───────────────┼───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   LMCache 数据面 (存储管线)      │
                    │   multi_layer_kv_transfer      │
                    │   + PinMemoryAllocator         │
                    │   + LocalDiskBackend           │
                    │   + LMCStatsMonitor (可观测)    │
                    └───────────────────────────────┘
```

**核心思想**：LMCache做存储管线（数据面），SAVER做决策引擎（控制面）。

### 模块重新划分

| 模块 | 旧（当前） | 新（改造后） |
|------|----------|------------|
| CPU存储 | 自建CpuTensorPayloadStore | LMCache LocalCPUBackend + SAVER policy |
| SSD存储 | 自建SsdTier（热路径未使用） | LMCache LocalDiskBackend + SAVER admission |
| GPU传输 | 自建BatchedCppCopyAdapter (JIT C++) | LMCache multi_layer_kv_transfer (修复后默认) |
| 驱逐策略 | 自建SAVEREvictionEngine（很少触发） | SAVER BaseCachePolicy子类注入LMCache |
| 准入策略 | 自建SAVERAdmissionPolicy | SAVER StoragePluginInterface实现 |
| 可观测性 | 空（telemetry/只有docstring） | 复用LMCache LMCStatsMonitor + SAVER指标 |
| Catalog | SAVERCatalog（自建） | 保留 |
| Ghost+FTRL | 自建（触发不足） | 加强版（高压benchmark确保触发） |

---

## 二、Phase划分

### Phase 0：环境与基础设施（1-2天）

- [ ] 克隆LMCache v0.4.7源码，开发模式安装
- [ ] 创建 `src/saver/lmcache_plugin/` 目录
- [ ] 建立LMCache API完整审计

### Phase 1：SAVER存储后端插件（2-3天）

- [ ] 实现 `SAVERStorageBackend(StoragePluginInterface)`，admission/eviction委托给SAVER
- [ ] 实现 `SAVERFTRLCachePolicy(BaseCachePolicy)`，Ghost+FTRL+8-dim评分替代LRU
- [ ] LMCache配置集成（YAML + extraConfig）
- [ ] 单元测试：插件加载、策略决策、驱逐候选选择

### Phase 2：GPU传输升级（1-2天）

- [ ] 独立CUDA round-trip测试定位multi_layer_kv_transfer问题
- [ ] 修复后设为默认load路径
- [ ] 统一GPU传输层（LMCache内核 / C++ JIT / Python stream 可切换）

### Phase 3：高压Benchmark重新设计（2-3天）

- [ ] 5级压力场景：GPU压力 / CPU压力 / SSD恢复 / 长生成 / 极限容量
- [ ] 5种workload：chat / docqa / code / mixed / prefix_bomb
- [ ] 三级联动触发：预热→GPU满→CPU满→SSD demote→SSD恢复→warm验证
- [ ] 完整指标采集：性能、系统开销、命中、策略、正确性

### Phase 4：策略引擎强化（2-3天）

- [ ] 强制周期性驱逐，确保Ghost反馈信号持续流动
- [ ] FTRL参数调优：update_interval 10→5, eta 0.05→0.10, 冷启动ε=0.15
- [ ] 修复on_access()中Ghost命中被丢弃的bug
- [ ] 接入LMCache CachePolicy接口（标准驱逐钩子）

### Phase 5：可观测性系统（1-2天）

- [ ] 复用LMCache Prometheus/NVTX/OTel导出
- [ ] SAVER专用指标：ghost_hits、ftrl_weights、demote_count、ssd_load_latency
- [ ] 离线分析脚本：saver_analyse.py增强

### Phase 6：实验与验证（2-3天）

- [ ] 48+配置基准矩阵
- [ ] 消融实验：Ghost off / FTRL off / SSD off / Gate off / 8-dim off
- [ ] 比赛PPT + 演示视频 + 设计方案文档

---

## 三、时间线

```
Day 1-2   │ Phase 0: 环境搭建
Day 3-5   │ Phase 1: 存储后端插件 (核心改造)
Day 6-7   │ Phase 2: GPU传输升级
Day 8-10  │ Phase 3: 高压Benchmark
Day 11-13 │ Phase 4: 策略引擎强化
Day 14-15 │ Phase 5: 可观测性
Day 16-18 │ Phase 6: 实验 + 材料
```

## 四、风险与退路

| 风险 | 应对 |
|------|------|
| LMCache插件接口不兼容 | 保留自建存储作为fallback |
| multi_layer_kv_transfer始终无法修复 | 保留BatchedCppCopyAdapter作为默认 |
| SSD延迟太高 | 诚实报告，作为系统限制而非失败 |
| FTRL短benchmark不收敛 | 使用预训练权重 |

## 五、差异化定位

| 维度 | 纯LMCache | 改造后SAVER-on-LMCache |
|------|----------|------------------------|
| 存储管线 | LMCache | 复用LMCache |
| GPU传输 | LMCache | 复用LMCache内核 + 自建fallback |
| 驱逐策略 | LRU/LFU（通用） | **Ghost+FTRL+8-dim在线学习** |
| 准入策略 | 全量存储 | **成本感知选择性存储** |
| 可解释性 | 无 | **逐块可解释评分+消融实验** |
| SSD路径 | 通用 | **SAVER策略控制迁移时机** |
