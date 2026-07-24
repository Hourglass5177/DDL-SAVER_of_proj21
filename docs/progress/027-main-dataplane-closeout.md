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
一次根盘`on`运行受物理ENOSPC污染，未计入通过。C7功能资格已关闭；因当前候选仍缺C6
要求的2048/4096结构性性能定点，C8性能测试准入保持No-Go。

## 尚未成立

- 本阶段功能资格不证明当前候选的性能收益、goodput、容量或比赛四项指标。
- 真实进程crash/reconciliation仍没有可安全归属的phase hook，保持`unsupported/N/A`。
- 多模型、多KV group、多GPU/TP/PP和NVMe长压尚未资格化。
- codec当前只有identity；在线压缩仍须在该合同上独立实现和验收。
- 正式四指标、系统开销、goodput、容量与适应性结论必须等待C6定点闭合并重新评审C8。

执行细节、审计发现和恢复顺序见
`handoff/gzy/2026-07-24-repository-closeout.md`。
