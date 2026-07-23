# 第三方代码与资料清单

本目录保存许可证副本和第三方边界清单，不存放未经审查的上游源码镜像。新增、复制或改编第三方内容时，必须同步记录上游项目、精确版本、许可证、来源文件、本仓库位置、使用目的和本队修改。

## 当前清单

| 上游 | 核对版本 | 许可证 | 本仓库范围 | 使用目的 | 本队增量 |
|---|---|---|---|---|---|
| [LMCache/LMCache](https://github.com/LMCache/LMCache) | `84685ef319ac6a683ecc0d788d8b62d347655ddb`；运行依赖版本 `0.4.7` | Apache-2.0，副本见 `LMCache-LICENSE-Apache-2.0.txt` | `src/integration/vllm/offloading/mlt_handler.py`（main）；`src/saver/dataplane/lmcache_derived/`和`memory_payload_store.py`（legacy） | main路径能力门禁式调用已安装包的`multi_layer_kv_transfer`；legacy保留布局和pinned-memory适配 | 主路径实现逻辑dtype/布局校验、有界staging、事件和fallback；legacy适配保留本项目block映射与批处理，不复制完整LMCache Connector |
| vLLM | 运行依赖版本 `0.23.0` | Apache-2.0 | `src/integration/vllm/offloading/` | 通过公开`OffloadingConnector`、`OffloadingSpec`和canonical KV offload API接入推理生命周期 | SAVER SSD tier、策略适配、指标与runner集成；不修改vLLM上游源码 |

## 文件级来源边界

- `src/integration/vllm/offloading/mlt_handler.py`：当前主路径的本项目实现。它在能力、逻辑dtype、量化模式和页布局检查通过后调用已安装LMCache包的`lmcache.c_ops.multi_layer_kv_transfer`；不复制上游Connector。
- `src/saver/dataplane/lmcache_derived/gpu_connector.py`：legacy路径的LMCache-derived适配器；布局和调用约束来自LMCache，请求分块、批量映射、同步策略与WSL回退由本项目实现。
- `src/saver/dataplane/memory_payload_store.py`：legacy路径的本项目实现；通过LMCache公共`PinMemoryAllocator`接口申请pinned memory，未复制完整allocator实现。

此前面向LMCache公共插件API的实验实现已从活跃源码移除；它未接入`SAVEROffloadingSpec`主路径，也不构成当前能力。相关历史归属由`docs/references/README.md`和Git历史保留。

更完整的论文和实现调研记录见 `docs/references/README.md`。设计文档、README、答辩 PPT 和最终提交中的第三方口径必须与本清单一致。
