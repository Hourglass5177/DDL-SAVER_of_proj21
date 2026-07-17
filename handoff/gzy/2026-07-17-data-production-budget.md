# 2026-07-17 数据生产预算交接

## Scope与决定

- CPU store和SSD backing改为请求/prefix级两级准入。
- adaptive首owner默认只接纳256-token窗口，每个新增真实owner只扩展一个窗口。
- sticky按canonical内容跨KV group共享，最多reject到CPU、CPU到SSD两次单调升级。
- backing按全部物理group block聚合真实store/load/recompute成本。
- background write服从promotion/read优先、在飞write和活跃前台请求预算。
- 性能点要求真实external物理恢复及本轮CPU保存或SSD promotion；是否完整SSD往返单独披露。严格三级功能gate不变。

## Commit与文件

- `8dee815`：请求级数据生产预算、两级准入、后台预算和遥测。
- `e6b1cda`：限制每个真实owner只扩展一个prefix窗口。
- `d57d70d`：正式四指标编排器透传新预算参数。
- `8ae796e`：区分CPU external性能与独立三级资格，补齐报告和交接。
- 长期报告：`docs/analysis/2026-07-17-data-production-budget.md`。
- 稳定合同：`docs/design.md`、`docs/policy-contract.md`、`docs/reproduction.md`。

## 验证

- 本地：`python -m pytest tests/test_saver -q`，335 passed。
- 云端clean `8ae796e`编排器聚焦测试：27 passed。
- WSL smoke：5/5 exact、零错误；只证明safe-copy回归。
- 云端clean `e6b1cda`：全量330 passed。
- 云端严格MLT/三级门禁：18/18 exact，demote/promote 881/8，external 128，双向SSD I/O。
- 云端4096 adaptive：默认256窗口为1.692 RPS、0.344 goodput、20.31% SLO率；相对整改前
  单点吞吐约提高30%、goodput约4.2倍、D2H字节减少约94%，但仍不达标。
- 云端最终2048 adaptive：64/64、1.946 RPS、100% SLO率、mean/p95 TTFT 219/314 ms、
  663次保存、14592 external tokens，无SSD promotion；物理证据口径正确通过。

严格门禁的可复现runner参数为`tier_stress`、context 2048、CPU 0.25 GiB、SSD 2 GiB、
`--mlt-mode auto --require-mlt-roundtrip`；原始`command.json`记录本次完整argv和实际模型路径。
性能诊断均为64 prompts、4 warmups、16 prefixes、Poisson 2 RPS、CPU 2 GiB、SSD 8 GiB。

## 工件与证据边界

- 工件ID：`admission-e6b1cda/function`、`admission-e6b1cda/ctx4096`、
  `admission-d57d70d/ctx4096-p384`、`admission-d57d70d/ctx4096-p512`、
  `admission-8dee815/ctx2048`和最终`admission-8ae796e/ctx2048`。
- 最终2048 manifest共15项，SHA256为
  `a3c6c45bdbacb2e318013285a1fcfccb6f59ff46696f45471bf20d5b29a10602`。
- 工件保留日志、结构化结果、raw metrics和manifest，可重建SSD payload已清理。
- 全部性能点均为单次诊断，不是正式重复收益结论；384窗口的单次优势不足以更改默认256。
- 2048没有SSD promotion，只证明CPU external性能；严格三级能力由独立all门禁证明。
- 未覆盖多模型、多GPU、TP/PP、压缩、故障矩阵和最终四模式配对搜索。

## 下一步

1. 最终commit只复跑2048 Saver/LMCache-cpu配对重复，确认不劣边界。
2. 4096只重复256与384两个候选；若仍超SLO，不扩大window，转向D2H批处理和CPU工作集目标。
3. 策略层可继续使用`PolicySignals`/`SAVERDecision`，不得绕过数据层预算、payload或任务状态。
4. 三级goodput另设CPU不足且demote/promote真实发生的同trace测点，不要求所有性能点强制SSD。
