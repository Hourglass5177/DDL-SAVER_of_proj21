# 阶段四：主数据面收敛与promotion闭环

## 阶段目标

删除第二套数据面，闭合主路径的资源、故障、指标和promotion问题，并为在线策略/LRU公平
配对建立入口；在开发未就绪时继续冻结最终性能矩阵。

## 已完成

- 唯一主路径收敛为`saver-offload`/`SAVEROffloadingSpec`。
- 删除旧connector、payload store、catalog/movement和旧storage manager及其专属测试。
- 落地模块边界、repository hygiene、runner职责拆分和identity codec。
- SSD新增short-write、queue saturation安全hook及load优先、有界read burst。
- request活跃登记、profile回滚、deferred backing原子提交、SSD写预算和成本口径完成整改。
- prefix promotion改为reserve-before-wait、shared flight和有界fail-open；修复固定约30秒等待。
- 建立相同SAVER数据面的在线策略/LRU配对runner。
- 本地和原生Linux在`c0c57ce`均通过720项测试。

## 原生证据分层

### 基础资格：`f5c3ea7`

- short-write：通过，部分写不会发布；
- queue saturation：通过，回压写计为resource-skipped；
- 2 GiB native-copy三级恢复：通过；
- MLT `auto`：当次比值1.527，正确回退native；
- MLT `on`：显式XFS root下双向严格功能通过。

`f5c3ea7`本身相对更早restart/corruption证据对SSD/codec做了较大变化，因此旧结果不能被
描述成当前候选同提交门禁已通过。

### Promotion复验：`7b2dcd3`，包含`a30b155`

同一480请求失败trace复验：

| 指标 | 结果 |
|---|---:|
| 完成/错误 | 480/0 |
| 最大dispatch lag | 2.392 ms |
| queue mean/p95/p99/max | 0.732/1.198/1.901/1.996 ms |
| demote/promote | 342/561 |
| physical external-hit | 9680 tokens |
| plan reserved/released | 57/57 |
| reserve后I/O stall | 0 |

固定约30秒promotion阻塞在该场景闭合，但不能外推多GPU、真实crash或正式goodput。

### 策略配对：`c0c57ce`

在线策略和LRU均480/480、零错误、SLO成功率1.0。两者demote/promote、physical hit和
SSD→GPU completed完全相同；在线策略有281次学习更新，LRU为0。结果证明学习链活动和
配对合同可用，但**没有证明在线策略优于LRU**。在线策略还表现出略高CPU与迁移开销。

## 当前No-Go

- 最终跨connector矩阵、正式goodput、容量边界和完整消融继续冻结。
- v2六类场景仍主要套用同构A→B→A结构，只能作为结构/连通性候选。
- 当前候选缺同提交restart/corruption三运行及事件/索引/文件账本对账复验。
- ENOSPC、after-publish、load-cancel、short-write和queue saturation已有安全hook；真实
  crash-phase及after-publish orphan的跨重启reconciliation仍缺runner-owned hook。
- 多模型、多GPU/TP/PP、多KV group和在线压缩尚未验证。

## 下一阶段

1. 本地重构六类场景的真实复用和干扰机制并做聚焦验证。
2. 冻结候选，补当前候选restart/corruption及受影响功能资格。
3. 以少量受控working-set校准让在线策略与LRU产生可解释的物理分叉。
4. 通过Go/No-Go后再执行顺序平衡、多seed、SLO边界正式配对。
5. 最后才解冻四项指标、系统开销、容量和跨connector矩阵。

动态状态与精确工件见[当前状态](../current-status.md)和
[当前交接](../../handoff/gzy/2026-07-24-repository-closeout.md)。
