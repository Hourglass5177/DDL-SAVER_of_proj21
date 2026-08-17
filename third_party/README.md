# 第三方内容清单

本目录只保存许可证副本和来源边界，不保存上游源码镜像。

| 上游 | 版本 | 许可证 | 本仓库使用 | 本队增量 |
|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | 0.23.0 | Apache-2.0 | 运行依赖；公开 offloading API 加仓库内窄 GPU APC hook 补丁 | GPU/CPU/SSD 策略适配、SSD tier、Regret2、指标和 runner |
| [LMCache](https://github.com/LMCache/LMCache) | 0.4.7 | Apache-2.0 | 初赛数据面曾派生适配；当前仅作架构参考和独立实验基线，基线应用公开的最小 local-disk 竞态补丁 | 当前 SAVER connector、CPU primary、SSD tier、三级事务、promotion、策略和物理命中口径均由本项目实现 |

LMCache 的许可证副本见 `LMCache-LICENSE-Apache-2.0.txt`。更完整的论文与项目链接见
`docs/references/README.md`。
