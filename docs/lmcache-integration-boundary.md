# LMCache 集成与自主实现边界

## 1. 决策

DDL-SAVER采用“选择性复用成熟原语、独立维护SAVER生命周期”的集成方式，不复制或接管
LMCache完整引擎。

```text
vLLM OffloadingConnector 生命周期
  -> SAVER 策略、准入、promotion和三级事务
  -> LMCache提供的合格传输/布局原语或vLLM native fallback
  -> SAVER SSD完整块事务和物理指标
```

该边界同时满足三个目标：

1. 复用已有、经过工程验证的底层传输能力，避免重复实现通用CUDA/页锁定原语。
2. 保留SAVER面向在线学习策略、GPU-CPU-SSD三级迁移和失败语义的自主实现。
3. 不让第三方内部生命周期改变本项目已经建立的namespace、checksum、promotion和指标合同。

## 2. Make / Buy / Reuse 矩阵

| 能力 | 决策 | 所有权与限制 |
|---|---|---|
| `multi_layer_kv_transfer`、KV布局探测 | 复用已安装LMCache公开能力 | 通过`mlt_handler.py`能力门禁调用；失败回退vLLM native |
| 页锁定内存和底层移动原语 | 选择性复用 | 必须保留容量上限、生命周期和正确性自检 |
| LMCache CPU connector | 仅作正式对比基线 | 不作为SAVER主路径，也不能用其counter冒充SAVER命中 |
| LMCache L2/SSD引擎 | 当前不接入 | 未证明兼容SAVER完整块事务、restart和策略所有权 |
| vLLM OffloadingConnector生命周期 | 直接使用 | 不修改vLLM源码 |
| SAVER准入、驱逐、加载、预取和在线反馈 | 自主实现 | 只通过`PolicySignals`/`SAVERDecision`与策略层交互 |
| promotion、prefix预留、多owner和fail-open | 自主实现 | 属于主数据面受保护状态机 |
| SSD namespace、checksum、run/restart和reconciliation | 自主实现 | 保持完整块、原子发布和staged load不变量 |
| 物理命中、分层延迟和资源指标 | 自主实现 | 与APC/LMCache counter严格分离 |
| 在线codec | SAVER定义合同后选择实现或复用算法 | codec不能接管SSD事务或产生部分块命中 |

## 3. 引入第三方能力的准入问题

新增LMCache或其他第三方能力前必须回答：

1. 是否只提供通用原语，还是会接管SAVER生命周期和状态？
2. 是否保持完整逻辑块、namespace、checksum和staged all-or-nothing load？
3. 是否能在当前固定推理栈上做能力和正确性自检？
4. 失败时是否能够明确回退，且不会把fallback报告为第三方性能收益？
5. 是否有有界队列、内存、线程和后台任务？
6. 指标能否与SAVER、APC和基线分别归属？
7. 第三方版本、许可证、调用文件和本项目增量是否已更新披露？

任一问题无法回答时，该能力只能停留在隔离实验或baseline，不得进入默认主数据面。

## 4. 当前实现

- 主路径`src/integration/vllm/offloading/mlt_handler.py`调用已安装LMCache包的公开传输和
  布局工具，并负责逻辑dtype、量化模式、page geometry、正确性及相对native门禁。
- `src/integration/vllm/offloading/`的manager、SSD tier、策略适配和metrics属于SAVER实现。
- `src/saver/dataplane/lmcache_derived/`及旧pinned payload store已随legacy从活跃树删除，
  历史来源由Git、progress和第三方说明保存。
- 当前不会把LMCache L2/SSD实现直接替换进主路径。未来只有在独立方案证明其能保持全部
  受保护合同且显著降低维护成本时，才重新评审。

## 5. 创新性和兼容性口径

项目创新不建立在重复实现通用memcpy或allocator上，而在于可观测在线策略、prefix级准入、
有界promotion、GPU-CPU-SSD完整块事务、失败恢复和统一benchmark合同。选择性复用LMCache
不会削弱这些能力；反之，直接让LMCache完整引擎接管生命周期会模糊策略归属和物理证据。

当前实现首先保证vLLM主路径。其他推理引擎应复用策略合同、codec和存储事务，而不是复用
vLLM特有的block ID或scheduler对象。相关迁移必须作为独立适配器和功能矩阵验证，不能仅凭
架构抽象宣称已经兼容。
