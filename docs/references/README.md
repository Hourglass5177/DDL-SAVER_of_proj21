# 参考资料与第三方内容

项目通过已安装的 vLLM 0.23.0 `OffloadingConnector`、`OffloadingSpec` 和 shared offload region
接口集成，并对该锁定版本应用仓库内的窄 GPU APC hook 补丁；不复制 vLLM 或 LMCache 源码。

## 当前依赖与参考

- vLLM 0.23.0：Apache-2.0；SAVER 在 `src/integration/vllm/offloading/` 实现 SSD tier、策略
  适配和遥测。
- LMCache：初赛数据面曾抽取并适配其 pinned-memory、内存对象和多层传输机制；当前正式 SAVER
  数据面已经重构为自研 connector、CPU primary、SSD tier、promotion 与事务遥测，活跃路径不依赖
  LMCache 包或源码。正式对照使用官方 LMCache 0.4.7 加仓库公开的最小 local-disk 竞态补丁。
  许可证副本保留在 `third_party/LMCache-LICENSE-Apache-2.0.txt`。
- 论文与项目链接统一列在 [References.md](References.md)。本地 PDF 不进入仓库。

第三方来源、许可证、用途和本队增量见 `third_party/README.md`。新增复制或改编内容时必须同步
更新该清单。

## 自主实现边界

| 能力 | 上游提供 | 本项目实现 |
|---|---|---|
| GPU KV 生命周期 | vLLM allocator、ref count、free queue、APC | 已实现的窄 admission/victim 决策 hook；仅Regret2单组模式启用 |
| CPU offload | vLLM shared offload region 与 tier manager | policy coordinator、完整 group 动作和反馈 |
| SSD backing | 无本项目专用实现 | run-scoped slab、完整批发布、staged load、promotion |
| 策略和指标 | vLLM 基础 LRU/APC 事件 | chain对照、per-tier Regret2、tier exchange、物理连续 prefix reducer |

SAVER 不复制上游 allocator 或直接修改 ref count；补丁只暴露有界候选和实际应用回执，具体所有权以
`docs/design.md` 和 `docs/current-status.md` 为准。
