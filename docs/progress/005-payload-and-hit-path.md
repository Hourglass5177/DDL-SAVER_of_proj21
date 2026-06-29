# 005 Payload and Hit Path

## 覆盖原始记录

- `025-saver-payload-pipeline.md`
- `026-saver-file-payload-hit.md`

## 阶段成果

SAVERConnectorV1阶段补齐了真实payloadpipeline：worker侧保存KVpayload，scheduler侧基于manifest判断完整前缀，worker侧按计划回填KVCache。该阶段把“目录命中”推进到“有真实payload可加载”的正命中口径。

filepayloadstore完成了块级持久化、manifest元数据、缺层检测和load计划构建。测试覆盖了完整payload才允许正命中、缺文件不返回命中、请求结束不错误驱逐可复用外部块等关键行为。

该阶段也暴露出V1路径的局限：per-layer文件payload和控制逻辑耦合较重，性能和结构都不适合作为最终主线，因此后续转向自有v2控制面和内存payloadstore。

## 当前状态

- V1仍作为真实系统基线保留。
- 当前默认开发重心为SAVERConnectorV2和内存/GPU数据面。
- 测试保留在`tests/test_saver/test_connector_payload.py`，作为命中语义防回归用例。
