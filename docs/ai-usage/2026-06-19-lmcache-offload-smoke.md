# 2026-06-19LMCacheoffload最小实验

## 使用范围

本次使用AI辅助完成以下工作：

- 新增`configs/lmcache_cpu.yaml`和`configs/lmcache_file.yaml`。
- 新增`src/runtime/qwen_lmcache_offload_smoke.py`和`scripts/run_qwen_lmcache_offload_smoke.sh`。
- 设计CPU/file两组LMCacheConnector最小验证命令。
- 定位file后端异步写入导致紧邻第二个请求miss的问题，并加入`--between-requests-sleep`。
- 更新`docs/reproduction.md`、`docs/progress/007-lmcache-offload-smoke.md`和本地`docs/handoff/current.md`。

## 人工确认

已在WSL2的`proj21-vllm`环境中执行CPU和file两组smoke。CPU后端第二个请求从`LocalCPUBackend`取回256个tokens；file后端创建`LocalDiskBackend`、生成`.pt`缓存文件，并在加入5秒请求间隔后从磁盘后端取回256个tokens。

## 第三方内容检查

本次未复制第三方源码，只通过公开安装的vLLM0.23.0和LMCache0.4.7接口调用`LMCacheConnectorV1`。新增代码为本队实验脚本和配置。
