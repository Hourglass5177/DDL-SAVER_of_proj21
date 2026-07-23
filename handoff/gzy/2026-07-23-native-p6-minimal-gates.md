# P6原生最小门禁交接

## Scope

- 分支：`gzy`
- 已推送起点：`1fb5de3984fcc0cba6ddf9460bd35303f0450e1e`
- 结果提交：本文件所在提交
- 当前状态：本地实现与审计完成，等待新提交上的原生persistence三阶段重跑
- 云端clean worktree：`/root/proj21-p6-1fb5de3`
- 云端会话工件：`tmp/native-p6-20260723-230127/`
- 长期计划：`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`

本轮只运行最小、高信息量的原生功能门禁。最终性能矩阵、goodput、容量边界、策略/压缩
消融继续冻结。

## 已完成且不重做

1. P4实现已在`1fb5de3`完成，本地最终`605 passed`，三轮独立审计无未闭合P0/P1/P2。
2. 云端原生环境、commit和clean状态已记录；原始`/root/proj21`存在未知脏修改，未触碰。
3. 在detached clean worktree完成：
   - 云端全量单测：`605 passed in 33.46s`；
   - 短smoke：5成功、0错误、exact；
   - run-scoped tier roundtrip：gate通过，demote=1370、promote=8、
     external-hit tokens=128。
4. 上述三项在代码或环境不变时禁止重复。

## 当前唯一问题

三阶段`run_persistence_gate.py`在run2退出。失败工件：

```text
tmp/native-p6-20260723-230127/persistence/
```

run1已完成1466个持久key并通过同服务完整三级门禁。run2实际完成18/18、exact、
1474个SSD promotion block和23584个external-hit tokens，但没有新demote/write，因为目标
payload均已由run1发布。旧脚本仍给run2传`--require-offload-roundtrip`，于是把合法的纯读取
跨重启复用误判为缺少本服务store→load闭环。这是benchmark阶段合同错误，不是数据面恢复失败。

## 修复决策

1. 不修改或放宽`saver_bench.py`全局同服务三级门禁。
2. run1保留`--require-offload-roundtrip`，并从同key store→SSD load→GPU load交集选择
   corruption目标。
3. run2改用跨重启专用判定：run1 key、物理read bytes、SSD load→GPU load时序、
   external token、GPU完成块、首次新store前复用、run identity和事件/索引/文件对账。
   本轮demote/write允许为零。
4. run3改用corruption专用判定：精确checksum rejection/quarantine、损坏key只有在完成
   新的publication/store后才允许再次恢复、未损坏key仍SSD→GPU、有效重发布或最终缺席，
   以及完整集合对账。

## 本地修改与验证

本次修改：

- `experiments/run_persistence_gate.py`
- `tests/test_saver/test_persistence_gate.py`
- `docs/reproduction.md`
- `experiments/BENCHMARK_PITFALLS.md`
- `README.md`

已执行：

```bash
python -m pytest tests/test_saver/test_persistence_gate.py -q
# 18 passed

python -m pytest \
  tests/test_saver/test_persistence_gate.py \
  tests/test_saver/test_saver_bench_model_args.py \
  tests/test_saver/test_offloading_metrics.py -q
# 102 passed

python -m pytest tests/test_saver -q
# 615 passed

python -m compileall -q \
  experiments/run_persistence_gate.py \
  tests/test_saver/test_persistence_gate.py
python experiments/run_persistence_gate.py --help
git diff --check
# 全部退出码0
```

这只是本地runner合同回归，不是原生跨重启通过证据。
独立只读auditor先发现并推动闭合了“后续rejection未使旧republication状态失效”的P1；
最终复核未发现遗留P0/P1/P2。残余风险是当前同key因果使用timestamp关联，依赖manager现有
的单key单活跃promotion-flight不变量。未来放宽为同key多flight时，应为SSD/GPU事件补充
job/request correlation。

## 原生反馈与第二轮修正

`0b6845b`第一次重跑把output误放在30GB容器根盘，复制corruption snapshot时触发ENOSPC，
没有生成完整report。这是工件路径错误，不是数据面结论。按既有清理授权删除可重建的
`.saver`/`run-slab.bin`和旧显式SSD root，保留日志、JSON和`PAYLOADS_CLEANED.txt`；根盘恢复
约8.3GB。后续所有大型工件必须直接写XFS `/root/autodl-tmp`。

第二次在XFS运行，工件：

```text
/root/autodl-tmp/proj21-evidence/native-p6-persistence-0b6845b-r2/
```

该次证明run2专用合同通过：

- run1 keys：1466；run1同key完整roundtrip keys：8；
- run2在零新store下复用1466个run1 keys；
- physical SSD read bytes：3477602304；
- SSD→GPU completed blocks：1474；
- external-hit tokens：23584；
- run2 exact、clean commit和三账对账通过。

run3真实事件为
`checksum rejection/quarantine → 重算 → store_published/store_complete → 后续load/GPU`。
旧增量把同key后续恢复终身禁止，因而误报；现已改为按最近一次rejection重置的状态机。
只有重新完成publication/store后才允许load/GPU，最终indexed文件仍校验key、geometry和
BLAKE2b-128。上述XFS工件有`MANIFEST.sha256`，但整体status为failed，只能作为诊断证据。

## 停止条件与下一步

1. 形成一个可回溯提交并推送`gzy`。
2. 新建指向新提交的云端detached clean worktree；保留失败工件，只重跑persistence三阶段。
3. persistence通过后才依次运行expected fault、shared-flight、partial-prefix。
4. 以上全部通过后只运行一次锁定v2 trace低压力connectivity。
5. 任一原生门禁失败立即停止后续步骤、保留工件并回到根因修复；禁止转入最终性能测试。
