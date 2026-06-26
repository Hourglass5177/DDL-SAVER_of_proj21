# 开发计划

## 当前原则

仓库已经收敛到一条主线：自有GPU/CPU/SSD三级KVCache存储系统+vLLMConnector集成。早期模拟器、LMCache策略插件和大量探索性测试已归档到`archive/legacy/`，不再作为默认工程入口。

## P0：保持当前主线可复现

- 默认测试只保留`tests/test_saver/`。
- `python -m pytest -q`必须稳定通过。
- `saver-v2`真实smoke必须保持12/12成功、exact match、`pt_files_added=0`。
- 不再新增handoff/agent文件到Git。

## P1：修复multi-layer批量回填

当前`multi_layer_kv_transfer`默认打开会导致`exact_match=false`。下一步不要直接跑真实smoke盲试，应先补小型CUDAround-trip测试：

1. 构造一个或两个layer的fake paged KVcache。
2. 用`save_gpu_to_contiguous()`做D2H。
3. 清空目标cache。
4. 用`load_contiguous_to_gpu()`做H2D。
5. 对比目标cache和源cache逐元素一致性。

只有独立测试通过后，才允许重新尝试真实vLLMsmoke。

## P2：重跑性能矩阵

以当前默认数据面为准：

- direct packed CPU保存；
- packed解包连续CPUtensor；
- `BatchedCppCopyAdapter`回填GPU；
- SSD默认代码路径保留但需单独验证。

重跑顺序：

1. `saver-v2`单配置smoke。
2. `saver-v2`小矩阵。
3. 外部基线：vLLMAPC、LMCacheCPU。
4. 消融：gate off、FTRL off、SSD off。

## P3：SSD长压测

- 跑`src/runtime/saver_ssd_gate.py`。
- 增加长时间store/demote/load验证。
- 记录SSD读写延迟、迁移字节数、CPU RSS、GPU显存。

## P4：比赛材料

- 系统架构图：vLLMConnector、runtime catalog、CPU/SSD tier、GPUcopyadapter。
- 关键实验表：smoke、矩阵、消融、系统开销。
- 第三方说明：vLLM、LMCache、归档旧路线、本队新增代码。
- AI使用披露：使用`docs/ai-usage/README.md`压缩版，细节在`archive/legacy/docs/ai-usage/`。

## 不做

- 不修改vLLM源码。
- 不把旧LMCache策略插件收益写成SAVER三级存储收益。
- 不把vLLMAPC的`cached_tokens`写成SAVER命中率。
- 不把未通过exact match的`multi_layer_kv_transfer`写成默认路径。
