# 2026-07-17 Prefix恢复与成本接入交接

## Scope与决定

- 完整prefix在scheduler step末尾原子预留CPU工作集，不允许部分promotion。
- 默认最多2个owner，并同时受SSD read job和联合CPU block预算约束。
- 正式goodput使用专用native/no-APC同context cold校准，不复用短`tier_stress` target。
- 真实成本证明多数4096 SSD恢复不比重算便宜时，保留`load_not_cheaper`，不调高伪造成本。
- 当前下一瓶颈是store/backing写放大和前后台争用，不运行完整矩阵。

## Commit与文件

- `a197db8`：prefix原子预留、有界多owner、请求成本和聚焦测试。
- `b1eaaa7`：正式同context校准、短画像拒绝、raw metrics同盘move。
- 长期报告：`docs/analysis/2026-07-17-prefix-reservation-and-recompute-cost.md`。
- 合同：`docs/design.md`、`docs/reproduction.md`、`docs/policy-contract.md`。

## 验证

- 本地：`python -m pytest tests/test_saver -q`，319 passed。
- 云端clean detached `b1eaaa7`聚焦测试：56 passed。
- WSL smoke：5/5 exact；不构成三级证据。
- 原生4096严格门禁：SSD 4 GiB因目标被淘汰失败；8 GiB时exact，demote/promote
  1996/8，external 128。
- 原生同context校准：5个4096-token cold请求，native/no-APC TTFT中位数296.3 ms。
- 4096固定2 RPS：64/64、0错误、1.299 RPS、0.081 goodput、SLO 6.25%、promote 119、
  external 28432；功能改善但性能不达标。

## 工件

- 云端功能工件ID：`prefix-a197db8-20260717`。
- 云端校准/诊断工件ID：`prefix-b1eaaa7-20260717/ctx4096-diagnostic`。
- 诊断manifest共25项，SHA256：
  `37d49cbe141458555347c616b18ad21fc6fe480662b9c7fc03da6f13d15e53e2`。
- 历史可再生成payload/metrics已按用户要求清理，只保留日志；模型和本次30 MiB工件保留。

## 限制与下一步

- 双owner状态机有单测，但本次真实成本只形成1个物理plan，不能宣称原生双owner并发通过。
- 单次诊断不是正式收益；旧4096点SSD容量也不同，不计算性能增减比例。
- 下一步先做request/prefix级store/backing成本准入和后台I/O预算，再只复跑4096、2048。
- store/backing价值模型触及策略合同，ljx负责策略取舍；gzy/Codex评审动作语义和数据边界。
