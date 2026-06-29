# AI使用汇总

早期逐日AI使用记录已归档到`archive/legacy/docs/ai-usage/`。本目录保留压缩后的公开披露入口。

## 使用范围

本项目开发过程中使用过Codex、Claude和DeepSeek等AI辅助工具，主要用于：

- 阅读和整理vLLM/LMCache接口资料；
- 生成和审查Python/C++/CUDA集成代码；
- 编写测试、benchmark脚本和复现文档；
- 辅助定位vLLMConnector生命周期、payload布局和GPUcopy问题；
- 整理阶段性进度、交接材料和比赛披露材料。

## 人工决策

关键技术路线由团队人工确定，包括：

- 从LMCache策略插件路线切换到自有GPU/CPU/SSD三级存储系统；
- 保持“不修改vLLM源码”的Connector集成边界；
- 把LMCache-derived代码限定在`src/saver/dataplane/lmcache_derived/`；
- 在真实smoke输出不匹配时拒绝把`multi_layer_kv_transfer`设为默认路径；
- 以真实Qwen/vLLMsmoke和pytest结果作为状态口径。

## 当前披露口径

AI辅助成果包括代码草拟、测试补充、文档整理和问题排查。所有关键修改均经过本地测试验证；失败尝试保留在归档记录和进度汇总中，不作为默认性能结论。
