# 第三方内容清单

本目录只保存许可证副本和来源边界，不保存上游源码镜像。

| 上游 | 版本 | 许可证 | 本仓库使用 | 本队增量 |
|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | 0.23.0 | Apache-2.0 | 运行依赖；公开 offloading API 加仓库内窄 GPU APC hook 补丁 | GPU/CPU/SSD 策略适配、SSD tier、Regret2、指标和 runner |
| [LMCache](https://github.com/LMCache/LMCache) | 调研版本 0.4.7 | Apache-2.0 | 架构与数据移动参考；当前无运行依赖或复制源码 | 三级事务、promotion 和物理命中口径由本项目实现 |

LMCache 的许可证副本见 `LMCache-LICENSE-Apache-2.0.txt`。更完整的论文与项目链接见
`docs/references/README.md`。
