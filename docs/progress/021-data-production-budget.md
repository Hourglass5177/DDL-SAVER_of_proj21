# 请求级数据生产预算阶段

本阶段将CPU store与SSD backing拆成两级准入，并加入canonical内容sticky有界升级、真实
store/load/recompute成本比较、prefix接纳窗口和前台读优先的后台D2H/SSD write预算。
run性能路径默认adaptive；严格三级、MLT和restart门禁强制all，功能资格没有被性能优化绕过。

原生Qwen3-4B严格门禁18/18 exact，demote/promote为881/8，MLT双向和SSD物理读写均通过。
4096固定2 RPS单次诊断相对整改前吞吐约提高30%、goodput约4.2倍、D2H字节减少约94%，
但SLO率仍约20%，长上下文性能尚未达标。最终clean commit的2048单点达到1.946 RPS、
100% SLO率和physical CPU external reuse，但没有SSD promotion，因此只作为CPU外部复用诊断。

正式编排器已把“物理外部复用性能”和“独立三级SSD资格”分开：每个SAVER性能点必须有
physical external-hit和本轮CPU保存或SSD promotion，是否发生完整SSD往返另行记录；三级性能结论必须使用
真正触发demote/promote的同资源测点。完整实现、证据和限制见
[`docs/analysis/2026-07-17-data-production-budget.md`](../analysis/2026-07-17-data-production-budget.md)。
