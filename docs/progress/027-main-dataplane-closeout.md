# 主数据面收尾

日期：2026-07-24

## 阶段目标

本阶段不追求最终跑分，而是把数据层收敛到单一、可维护、可继续优化的主路径：

```text
vLLM OffloadingConnector
  -> SAVEROffloadingSpec
  -> SharedOffloadRegion
  -> SAVER primary/secondary manager
  -> whole-block SSD tier
```

最终性能矩阵、正式goodput、容量边界和策略/压缩消融继续冻结。

## 稳定成果

1. 旧`SAVERConnector`/`SAVERConnectorV2`、进程内payload store、旧catalog/movement和旧storage
   manager整体退出活跃源码与CLI；相关专属测试随实现删除，历史由Git和早期阶段报告保存。
2. AST模块边界检查阻止主路径或正式runner重新依赖旧数据面、归档代码、runner内部实现或
   未接入服务合同的离线压缩算法。
3. SSD增加identity codec合同。codec和checksum身份进入namespace/header；decode、
   checksum和geometry全部成功后才能提交CPU target。namespace版本变化安全失效旧缓存root，
   不混写v0/v1对象。
4. SSD I/O执行器全局优先前台load，并以有限load burst保证write不会永久饥饿；任务数、
   读写job、待读写字节和后台请求均保持有界。
5. 请求在第一个完整block出现前计入活跃预算，初始化异常会回滚本次登记。策略成本使用
   worker物理执行时间，不再把scheduler迟轮询混入SSD成本学习。请求初始化失败会共同撤销
   本次新增的active owner与重算成本画像，但不会删除既有同ID状态。
6. adaptive sticky只评估新owner扩展出的有界prefix窗口；deferred backing按完整KV group
   原子进入单步字节预算，并以SSD容量和有限pressure episode credit约束后台写放大。
7. 新增正字节partial short-write与queue-saturation安全hook。部分写不发布最终对象；
   写回压只产生resource-skipped并允许CPU父任务fail-open。
8. runner删除旧`.pt` payload目录扫描及其恒零伪指标；当前SSD物理I/O和命中只能来自
   run-scoped真实事件。

## 本地证据

```text
聚焦审计修复批次：363 passed
请求/profile回滚聚焦批次：69 passed
最终 tests/test_saver：667 passed
module boundaries：passed
repository hygiene：passed
compileall：passed
git diff --check：passed
```

测试数量下降来自已退休实现及其专属测试整体删除，不是为减少数量而删断言。活跃MLT、
SSD、策略、runner、指标、故障合同和离线压缩算法仍进入默认完整回归。

同一clean提交的原生Linux完整单测也为`667 passed`。新增故障门禁已通过：short-write
证明部分写失败不发布且健康key仍完成三级链；queue-saturation证明86个受回压key只记为
resource-skipped，CPU父任务、SSD读取和exact恢复继续。

MLT三模式首次1 GiB资格因目标key在recovery前被容量LRU淘汰而没有形成读取/提升；事件
复核已经排除MLT、key、payload和promotion状态机共同失败。固定727个GPU blocks并改用
2 GiB池后，`off`完成native-copy同key三级roundtrip；`on`在XFS SSD root完成MLT D2H/H2D
同key三级roundtrip；`auto`因当前环境MLT/native启动比值1.527高于1.25阈值正确fallback。
一次根盘`on`运行受物理ENOSPC污染，未计入通过。C7功能资格已关闭。提交`4b712c1`修复
正式trace策略请求归属后，2048/4096原生结构性diagnostic均在0.5 RPS、有界并发4和250 ms
dispatch门禁下通过：2048 TTFT基本持平；4096 SAVER mean约高3.6%、p95约高10.9%，但E2E
与吞吐持平且有608个物理CPU命中tokens。随后唯一解冻的v2低压确认完成480/480并形成SSD
三级链，却暴露promotion reservation queue p95约30秒、13次固定30秒后才fail-open；
learn/shift/recall TTFT p95达到约29/29/26秒。C8恢复No-Go，先修复该竞争状态机。

当前候选已完成结构修复：promotion queue改为请求级稳定wait state和严格FIFO，等待预算
同时受真实重算收益、观测load成本、竞争波次、1秒硬上限和64 waiter上限约束；缺成本或
等待无收益时直接重算。load策略决定在本次queue residence内sticky，且不延长绝对deadline。
原30秒参数只保留为active-I/O无进展watchdog。queue中间reason不再重复进入终态p95，
reserve前/后的fallback分开统计。before-I/O fallback用正式临时read pin保留连续完整CPU
前缀，消除淘汰窗口和O(n²)重扫。修复提交形成时本地完整回归713项通过，尚未取得原生
复验；上述实现已在`a30b155`形成稳定检查点并推送`origin/gzy`。

随后在同一锁定v2 low-pressure trace、相同资源和压力配置上完成原生复验：480/480请求、
零错误、exact arrival通过，最大dispatch lag降至2.392 ms；promotion queue
mean/p95/p99/max为0.732/1.198/1.901/1.996 ms，物理demote/promote为342/561，
external-hit为9680 tokens。57次plan reservation全部释放，reserve后I/O stall为0。
因此旧固定约30秒等待的结构性缺陷已经在原复现场景闭合。

提交`c0c57ce`进一步增加同SAVER数据面的在线策略/LRU受控配对入口。原生低压力配对两点
均480/480、SLO成功率1.0、物理迁移和命中完全相同；在线策略产生281次Ghost命中与281次
在线权重更新，LRU为0，但在线策略没有形成物理命中或goodput优势，且CPU/迁移开销略高。
该运行明确为非性能connectivity，说明合同和学习链可用，也说明当前低压力同构trace不足以
证明适应性优势。正式性能准入仍冻结，下一阶段先改进场景特有复用结构与受控压力，再做少量
校准和正式配对。完整证据见
`docs/analysis/2026-07-24-promotion-native-and-policy-pair.md`。

## 尚未成立

- 本阶段功能资格不证明当前候选的性能收益、goodput、容量或比赛四项指标。
- 真实进程crash/reconciliation仍没有可安全归属的phase hook，保持`unsupported/N/A`。
- 多模型、多KV group、多GPU/TP/PP和NVMe长压尚未资格化。
- codec当前只有identity；在线压缩仍须在该合同上独立实现和验收。
- 正式四指标、goodput、容量、适应性和比赛性能结论仍冻结；30秒阻塞已关闭，但有效策略
  压力场景与正式配对尚未完成。

执行细节、审计发现和恢复顺序见
`handoff/gzy/2026-07-24-repository-closeout.md`。
