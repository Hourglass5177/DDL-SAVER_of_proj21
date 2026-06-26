# 007 Native V2 Control Plane

## 覆盖原始记录

- `028-saver-native-v2-control-plane.md`
- `029-saver-v2-smoke-entry.md`

## 阶段成果

SAVERv2阶段建立了自有runtime控制面，包括class-level共享catalog、movement队列、policy接口和runtimefacade。该设计解决了vLLM V1scheduler和worker不同Connector实例之间需要共享目录状态的问题。

ConnectorV2接入后，metadata只保留可序列化控制信息，不传Tensor；真实KVpayload由数据面管理。请求门控抑制APC干扰，正命中必须建立在已保存payload且可真实回填的基础上。

v2smoke入口验证了真实Qwen3-1.7B+vLLM0.23.0下的端到端路径，形成当前最重要的系统正确性检查。

## 当前状态

- 控制面代码位于`src/saver/runtime/`。
- vLLM集成位于`src/integration/vllm/connector_v2.py`。
- 最新smoke口径为12/12 exactmatch、`pt_files_added=0`。
