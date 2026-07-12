# 第三方代码与资料清单

本目录保存许可证副本和第三方边界清单，不存放未经审查的上游源码镜像。新增、复制或改编第三方内容时，必须同步记录上游项目、精确版本、许可证、来源文件、本仓库位置、使用目的和本队修改。

## 当前清单

| 上游 | 核对版本 | 许可证 | 本仓库范围 | 使用目的 | 本队增量 |
|---|---|---|---|---|---|
| [LMCache/LMCache](https://github.com/LMCache/LMCache) | `84685ef319ac6a683ecc0d788d8b62d347655ddb`；运行依赖版本 `0.4.7` | Apache-2.0，副本见 `LMCache-LICENSE-Apache-2.0.txt` | `src/saver/dataplane/lmcache_derived/` | 复用已安装 LMCache 包的 `multi_layer_kv_transfer`、内存布局与 pinned-memory 能力 | 增加 SAVER 的 block 映射、批处理、同步/回退、WSL 保护和控制面集成；不包含完整 LMCache Connector 复制 |
| LMCache 公共插件 API | 同上 | Apache-2.0 | `src/saver/lmcache_plugin/`、`configs/saver_lmcache.yaml` | 独立实验性策略/存储插件路线 | SAVER 8 维评分、Ghost 反馈与策略适配；不属于当前 `SAVERConnectorV2` 正式 benchmark 主线 |
| vLLM | 运行依赖版本 `0.23.0` | Apache-2.0 | `src/integration/vllm/` | 通过公开 KV Connector V1 接口接入推理生命周期 | SAVER catalog、payload、movement、admission、telemetry 和 benchmark 集成；不修改 vLLM 上游源码 |

## 文件级来源边界

- `src/saver/dataplane/lmcache_derived/gpu_connector.py`：围绕 LMCache `lmcache.c_ops.multi_layer_kv_transfer` 的本项目适配器；布局和调用约束来自 LMCache，请求分块、批量映射、同步策略与 WSL 回退由本项目实现。
- `src/saver/dataplane/memory_payload_store.py`：本项目实现；通过 LMCache 公共 `PinMemoryAllocator` 接口申请 pinned memory，未复制完整 allocator 实现。
- `src/saver/lmcache_plugin/`：面向 LMCache 公共插件接口的实验实现，与正式 `SAVERConnectorV2` 路径分离。

更完整的论文和实现调研记录见 `docs/references/README.md`。设计文档、README、答辩 PPT 和最终提交中的第三方口径必须与本清单一致。
