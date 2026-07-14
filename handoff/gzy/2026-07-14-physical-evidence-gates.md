# 2026-07-14 物理恢复证据门禁修复

## 范围与结论

Codex逐事件复核`tmp/native-p0-clean-20260714-200632/`后确认：off三级闭环、持久化/corruption和`mlt-mode=on`双向MLT证据有效；`auto`没有CPU→GPU完成事件，不能按双向MLT通过。原报告的run2“首次store前112 key”应为总计112、首次store前94。

## 修改

- `offloading/metrics.py`：按D2H/H2D方向和实际engine汇总成功batch/block。
- `saver_bench.py`：新增`--require-offload-roundtrip`和`--require-mlt-roundtrip`失败门禁；结果先落盘，门禁失败后生成failed状态和manifest。
- `run_persistence_gate.py`：三次运行启用三级硬门禁；分别记录总复用/首次store前复用；corruption后验证目标key缺席或有效重发布。
- 聚焦测试覆盖exact重算误报、MLT单向误报、复用时序和replacement checksum。
- README、reproduction、advanced plan、progress、实验踩坑、原始报告和协作规范统一更正。

## 本地验证

```bash
python -m pytest tests/test_saver -q
```

结果：`214 passed in 9.66s`（WSL，本轮未执行真实模型测试）。

## 证据边界与下一步

- 旧clean工件仍可证明`on`双向MLT和off三级闭环；不能证明`auto`双向MLT或性能收益。
- 云端已在clean commit `c4316ec`重跑`auto + --require-mlt-roundtrip`：17/17 exact，D2H/H2D分别为194/8个MLT block，demote/promote=194/8，external=128，SSD读写非零，12项硬门禁全部通过，manifest校验通过。
- 原始工件：`/root/proj21/tmp/native-auto-strict-20260714-c4316ec/`；长期报告：`docs/analysis/2026-07-14-native-auto-strict-gate.md`。
- 功能硬门禁稳定前不进入MLT性能对照、策略消融或压缩收益测试。
