# 参考资料与第三方内容

项目通过已安装的 vLLM 0.23.0 公开 `OffloadingConnector`、`OffloadingSpec` 和 shared offload
region 接口集成，不在本仓库复制 vLLM 或 LMCache 源码。

## 当前依赖与参考

- vLLM 0.23.0：Apache-2.0；SAVER 在 `src/integration/vllm/offloading/` 实现 SSD tier、策略
  适配和遥测。
- LMCache：仅作为架构和数据移动设计参考，当前活跃路径不依赖 LMCache 包或其源码。许可证
  副本保留在 `third_party/LMCache-LICENSE-Apache-2.0.txt`。
- 论文与项目链接统一列在 [References.md](References.md)。本地 PDF 不进入仓库。

第三方来源、许可证、用途和本队增量见 `third_party/README.md`。新增复制或改编内容时必须同步
更新该清单。

## 自主实现边界

| 能力 | 上游提供 | 本项目实现 |
|---|---|---|
| GPU KV 生命周期 | vLLM allocator、ref count、free queue、APC | 计划中的窄 admission/victim 决策 hook |
| CPU offload | vLLM shared offload region 与 tier manager | policy coordinator、完整 group 动作和反馈 |
| SSD backing | 无本项目专用实现 | run-scoped slab、完整批发布、staged load、promotion |
| 策略和指标 | vLLM 基础 LRU/APC 事件 | chain survival、tier exchange、物理连续 prefix reducer |

SAVER 不复制上游 allocator 或直接修改 ref count；后续允许对锁定 vLLM 版本增加最窄 hook，具体
所有权以 `docs/design.md` 和 `docs/current-status.md` 为准。
