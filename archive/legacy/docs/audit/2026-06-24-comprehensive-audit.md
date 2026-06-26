# proj21 综合审查报告 — 裁判视角

日期：2026-06-24
审查范围：本队代码 + 8支同题竞品 + 赛题要求

---

## 一、竞品对比总览

| 维度 | HotMigrate | 3384 | Dogeheads/KVHC | 彳亍(4015) | kv-cache | KVCacheMgr(388909) | LSD(375288) | **本队(proj21)** |
|------|-----------|------|----------------|-----------|----------|---------------------|-------------|-----------------|
| 代码规模 | ~48K行 | ~3K行 | ~15K行 | ~1.5K行 | ~1.6K行 | ~0.8K行 | ~0.1K行 | **~26K行** |
| 存储层次 | ✅GPU/CPU/SSD | ✅GPU/CPU/SSD | ✅GPU/CPU/SSD | 仅监控 | 模拟器 | 骨架 | 设计阶段 | **✅GPU/CPU/SSD** |
| vLLM集成 | ✅KVConnector | ✅LMCache注入 | ⚠️存根级 | ✅猴子补丁 | ❌无 | ⚠️LD_PRELOAD骨架 | ❌无 | **✅KVConnector** |
| 测试覆盖 | 1315个测试 | ~40个测试 | 54个测试 | 0 | 4个测试 | 1个测试 | 0 | **428个测试** |
| 真实GPU验证 | ✅1.27x-1.50x吞吐 | ❌未发布 | ❌无 | ❌无 | ❌无 | ❌无 | ❌无 | **❌仅有单元测试** |
| ML/预测 | ✅但断开连接 | ❌无 | ✅但合成数据 | ❌无 | ❌无 | ❌无 | ❌无 | **✅FTRL+幽灵追踪** |
| 多硬件 | ✅NVIDIA+AMD | ❌ | ✅6后端 | ❌ | ❌ | ⚠️CUDA开关 | ❌ | **❌仅NVIDIA** |
| 异步I/O | ✅CUDA流+线程池 | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | **❌同步** |
| NUMA感知 | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | **❌** |

## 二、裁判视角评分（假设满分100）

按评分标准逐项评估：

### 性能提升（30%）— 自评：5/30

**致命缺陷：无任何真实GPU端到端性能数据。**

- HotMigrate：有`1.27x-1.50x`吞吐和`0.66x TTFT`的实测数据 → 可给25-28分
- 本队：零端到端数据。428个测试全是单元测试。SAVERConnector从未在真实vLLM进程中跑过完整请求。
- 唯一的"性能"数据来自LMCache旧路径的180组benchmark，但那不是自有三级存储系统的收益。

### 系统开销（20%）— 自评：3/20

- 无CPU占用测量、无迁移延迟测量、无RSS增量测量。
- saver_ssd_gate.py可以测SSD延迟，但从未与真实推理结合。
- GpuTier硬编码`16*114688`字节/块（仅匹配Qwen3-1.7B），换模型会崩溃。
- SSD段日志无实际I/O基准数据。

### 通用性（20%）— 自评：8/20

- ✅ 通过KVConnectorBase_V1集成，理论上支持vLLM所有版本
- ✅ block_planner通过token hash生成稳定key，模型无关
- ❌ 仅NVIDIA GPU，无AMD/Intel/国产硬件支持
- ❌ 无多GPU/张量并行支持
- ❌ 硬编码模型参数（GpuTier的block_size）
- ❌ 无NUMA感知

### 创新性（15%）— 自评：9/15

- ✅ 内容哈希+文件载荷正命中安全门 — 独特设计
- ✅ 8维FTRL+幽灵追踪 — 有在线学习框架
- ✅ SSD闸门（性能路径/冷层/纯后备） — 实用创新
- ⚠️ 但FTRL在connector路径中几乎不更新（每4步调一次step，驱逐很少触发）
- ⚠️ 幽灵追踪将所有维度等量追责（设计缺陷，见第四节）
- ❌ 无ML预测（与HotMigrate离线MLP、Dogeheads 22维MLP对比）

### 工程质量（15%）— 自评：7/15

- ✅ 428个测试通过，代码量最多
- ✅ 清晰模块边界（src/saver vs src/integration vs src/policy）
- ❌ **9,448行旧LMCache路径 vs 2,155行新SAVER核心** — 大部分代码属于已弃用路径
- ❌ **只有3个connector测试**（最关键路径只占0.7%的测试覆盖）
- ❌ **两套SAVERCoordinator**（saver/engine/ vs policy/）
- ❌ **两套8维评分系统**（saver/scoring/ vs policy/saver_eviction.py）
- ❌ **6个裸except Exception**仅在connector.py中
- ❌ 提交历史从6月1日开始（filter-branch清理后），虽然178次提交但缺乏早期演进记录

## 三、竞品核心教训

### HotMigrate（最强竞品）教会我们的：

1. **真实端到端验证是不可替代的。** 48K行代码 + 1315个测试 + 6个模型 × 2种GPU的实测数据。这是评审最看重的。
2. **渐进式构建。** 分5个阶段，每个阶段交付明确的可展示成果。
3. **实验纪律。** 每个结果都关联到具体的commit、config和工件目录。
4. **ML组件可以分离但必须存在。** 训练管道完善但未接入主路径。明确标注"待接入"而不是假装工作。
5. **弱点：SSD层性能差。** 2048输出token测试中SSD配置比纯CPU配置慢。这是我们可以攻击的点。

### 3384教会我们的：

1. **自研vs复用边界要清楚。** 他们明确标注哪些是自研（热度检测）、哪些复用LMCache。
2. **文档质量极高。** roadmap、状态文件、风险登记、29个任务分解。
3. **先做baseline再做优化。** P0/P1/P2完成后再做在线系统。
4. **弱点：也缺真实benchmark数据。** 只有SSD闸门数据，无端到端性能数字。

### Dogeheads/KVHC教会我们的：

1. **模块化架构。** HAL抽象层让系统支持6种硬件后端。
2. **优雅降级。** 熔断器、重试、回退——系统在故障时不死。
3. **弱点：vLLM集成是存根。** VLLMAdapter.hook_into_framework()只是log一条消息。这是致命伤。

### 其他队伍的教训：

- 彳亍(4015)：**只做监控不够。** 必须有调度/迁移引擎。
- proj21-kv-cache：**纯模拟器不能参加系统赛。** 必须有真实框架集成。
- KVCacheManager(388909)：**核心通路断开会导致整体失败。** heat calculator从未被调用。

## 四、本队代码缺陷清单（按严重程度排序）

### 🔴 P0 — 阻塞性缺陷

#### P0-1: 无真实vLLM端到端验证
- **症状**: SAVERConnector从未在真实vLLM进程中与Qwen模型一起运行
- **影响**: 无法证明系统工作。评审直接给0分。
- **修复**: 运行真实Qwen/vLLM smoke（第一轮保存→第二轮命中→worker回填→HTTP 200）

#### P0-2: 旧LMCache路径污染项目叙事
- **症状**: 9,448行src/policy/ + src/runtime/代码 vs 2,155行新SAVER核心
- **影响**: 评审会问"这到底是SAVER三级存储还是LMCache策略插件？"叙事混乱
- **建议**: 将旧路径明确标注为`legacy/`或在README中清晰说明边界

#### P0-3: Connector只有3个测试
- **症状**: 428个测试中只有3个测试SAVERConnector
- **影响**: 最关键的集成路径几乎无覆盖。任何vLLM接口变化都会导致静默失败。
- **修复**: 至少添加以下测试：
  - `register_kv_caches`收到真实vLLM kv cache shape
  - `get_num_new_matched_tokens`跨请求prefix共享
  - `build_connector_meta` + `start_load_kv` 多请求多layer
  - `save_kv_layer` 多层多block
  - 错误场景：缺layer、缺block、manifest损坏

### 🟡 P1 — 严重设计缺陷

#### P1-1: 幽灵追踪所有维度等量追责
- **位置**: `src/saver/scoring/ghost_tracker.py:49`
- **代码**: `for dim in _DIMS: self.ghosts[dim].add(block_id)`
- **问题**: 一个被错误驱逐的block会被记录到全部8个维度的幽灵队列中。所有维度获得同等惩罚，丧失区分度。
- **修复**: 应仅对实际导致驱逐决策的top-K维度追责，或按特征贡献比例分配。

#### P1-2: FTRL在实际connector路径几乎不更新
- **位置**: `src/integration/vllm/connector.py:164`
- **代码**: `if self._step_count % 4 == 0: for action in self._coordinator.step()`
- **问题**: step()每4个请求完成才调一次，且coordinator的驱逐只在GPU/CPU使用率超过高水位线(0.90)时才触发。在connector的CPU-only保存模式下，GPU压力永不触发，CPU也很难达到90%。
- **影响**: FTRL在线学习形同虚设。

#### P1-3: 两套SAVERCoordinator
- **位置**: `src/saver/engine/coordinator.py` (151行) vs `src/policy/saver_coordinator.py` (176行)
- **问题**: 旧LMCache路径的SAVERCoordinator通过proj21_connector.py使用；新SAVER路径的Coordinator通过SAVERConnector使用。功能重叠。
- **修复**: 弃用旧Coordinator或明确文档说明差异。

#### P1-4: GpuTier硬编码模型参数
- **位置**: `src/saver/storage/gpu_tier.py:34`
- **代码**: `block_size = 16 * 114688  # ~1.8 MB per block for Qwen3-1.7B`
- **问题**: `114688`是`28层 × 8头 × 128维 × 2(KV) × 2字节` = Qwen3-1.7B特定值。换任何其他模型都会导致容量计算错误。
- **修复**: 从vLLM config或实际KV cache tensor动态计算。

### 🟠 P2 — 代码质量问题

#### P2-1: 6个裸except Exception
- **位置**: `connector.py:66, 167, 344, 355, 393, 402`
- **问题**: 生产环境调试困难。`except Exception: pass` 静默吞掉所有错误。

#### P2-2: SSD存储初始化但connector只用CPU层
- `SAVERConnector`的`save_kv_layer()`始终调用`self._storage.register_block(..., preferred_tier=Tier.CPU)`
- SSD层和`TieredStorageManager`的三层迁移能力在connector路径中从未使用
- 问题：代码存在但不工作，评审会问"SSD真的能用吗？"

#### P2-3: Coordinator硬编码token_count=16
- **位置**: `coordinator.py:104`, `meta.setdefault('token_count', 16)`
- **问题**: 对token_count<16的tail block不正确

#### P2-4: 无异步I/O
- 所有`save_kv_layer`中的文件I/O是同步的
- 无CUDA流或线程池用于重叠I/O与计算
- 相比HotMigrate的CUDA流+线程池设计，这是显著劣势

### 🔵 P3 — 叙事和文档问题

#### P3-1: docs/design.md仍描述旧架构
- 主要内容是LMCache策略插件架构。新SAVER架构只在开头加了简短的状态说明。

#### P3-2: 缺少SAVER三级存储的设计文档
- 没有doc解释TieredStorageManager的设计、BlockLedger状态机、文件载荷正命中协议
- HotMigrate有18个设计规格文件

#### P3-3: 测试叙事倒挂
- 428个测试中约410个测试旧LMCache路径
- 评审会看到大量不相关的测试，掩盖新路径测试不足的问题

## 五、赛题合规性检查

| 赛题要求 | 状态 | 证据 |
|---------|------|------|
| KV缓存感知 | ✅ | block_planner通过token hash识别prefix |
| 自适应策略 | ⚠️ | FTRL存在但基本不更新 |
| 透明集成 | ✅ | 零修改vLLM源码 |
| 性能评估 | ❌ | 无真实GPU端到端性能数据 |
| NVIDIA GPU | ⚠️ | 代码有但未端到端验证 |
| 初赛≥8次提交 | ✅ | 178次提交（但全在6月） |
| 设计方案文档 | ⚠️ | design.md描述的是旧架构 |
| AI工具声明 | ⚠️ | ai-usage/存在但需确认完整性 |
| 第三方来源声明 | ✅ | design.md第6节 |
| 开源协议 | ✅ | Apache 2.0 LICENSE存在 |
| 仓库public | ⚠️ | .gitignore排除handoff/CLAUDE等 |

## 六、修复优先级路线图

### 立即修复（今天）
1. **[P0-1]** 跑真实Qwen/vLLM重复prefix smoke
2. **[P2-4]** 给connector添加详细日志（layer名、shape、block id）
3. **[P2-1]** 至少把静默except改为logger.exception

### 短期修复（1-3天）
4. **[P0-3]** 添加至少5个connector集成测试
5. **[P1-4]** 从vLLM config动态计算block字节数
6. **[P1-2]** 修复FTRL更新频率（从每4步改为每次save后）
7. **[P2-2]** 实现至少一次GPU→CPU→SSD迁移的connector集成测试

### 中期修复（1-2周）
8. **[P1-1]** 修复幽灵追踪维度追责
9. **[P1-3]** 弃用/合并重复的SAVERCoordinator
10. **[P3-1]** 更新design.md描述SAVER自有三级存储架构
11. **[P3-2]** 写SAVER三级存储设计文档
12. 跑真实benchmark获取性能数据

### 决赛前
13. 添加异步I/O（CUDA流）
14. 实现SSD→CPU→GPU回填的完整路径
15. LMCache原生LRU + vLLM APC + SAVERConnector三方对比
16. 消融实验和系统开销报告

---

## 七、一句话总结

**本队有最完善的三级存储状态机、最安全的文件载荷正命中协议、最多的测试覆盖——但这一切都是纸上谈兵。HotMigrate已经用真实GPU跑出了1.5倍吞吐，而我们连一次真实vLLM请求都没跑过。当前最紧急的不是写新代码，而是让SAVERConnector穿过真实Qwen/vLLM引擎，证明系统真的能工作。**
