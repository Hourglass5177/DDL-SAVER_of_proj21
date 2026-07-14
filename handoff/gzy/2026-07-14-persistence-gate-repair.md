# 2026-07-14 持久化集合门禁与证据纠偏交接

## 范围

复核原生Linux工件`tmp/native-revalidation-20260714-192235/`，修复SSD事件口径和`run_persistence_gate.py`的错误文件数断言，并更正初版报告中的block hash与单次性能归因。

## 决策

1. run2在首次store前加载run1的112个key，跨服务复用事实成立。
2. run2随后新增200个key使文件数由189增至389，符合持久集合扩充；不能据此推断物理块分配改变内容hash。
3. 门禁以“事件顺序重放后的集合 = 最终SQLite索引 = 物理文件集合”为准。未先驱逐的已有key再次被报告为新完成写入，才属于重复物理发布。
4. 原生单卡BF16 MLT功能证据成立，但该轮`metrics_git_dirty=true`且开启`SAVER_LOAD_VERIFY`，不能作为正式clean性能证据。

## 修改

- `src/integration/vllm/offloading/ssd_tier.py`：新增提交点逐key publication、精确attempted/completed/skipped-existing key遥测和SSD驱逐事件。
- `experiments/run_persistence_gate.py`：按事件重放集合；核对索引/文件；失败也生成状态JSON与manifest。
- `tests/test_saver/`：覆盖新增、跳过、驱逐后重建、重复发布拒绝和文件/索引不一致。
- `README.md`、`docs/advanced_plan.md`、`docs/reproduction.md`、原生复验报告和踩坑文档：统一证据边界和下一步顺序。

## 验证

```bash
python -m pytest tests/test_saver/test_offloading_ssd_tier.py \
  tests/test_saver/test_persistence_gate.py -q
# 17 passed

python -m pytest tests/test_saver -q
# 208 passed
```

## 限制与风险

- WSL单测不能代替真实服务跨进程SQLite/WAL、文件系统和定点corruption验收。
- 新增驱逐遥测后仍需在容量压力下确认事件顺序与最终索引一致。
- 本次不运行性能、策略或压缩消融；先完成clean原生P0门禁。

## 下一步

严格执行[clean原生P0复验任务书](2026-07-14-native-p0-clean-rerun-prompt.md)：先把仓库内历史备份移到仓库外并确认clean，再完整运行三阶段持久化/corruption门禁，最后复验MLT auto/on。
