# 参考资料与第三方内容记录

## 使用规则

引用、复制或改编第三方代码与文档前，必须记录：

- 来源链接和版本或commit；
- 许可证；
- 使用目的；
- 引入范围；
- 本队增量贡献。

未经审查的第三方代码不得放入`third_party/`。

## 当前状态

当前未复制vLLM源码。主路径使用vLLM内置`OffloadingConnector`和公开out-of-tree `OffloadingSpec`、canonical shared offload region及tier manager接口集成。

活跃LMCache适配边界只有`src/integration/vllm/offloading/mlt_handler.py`：它调用已安装LMCache
包提供的`multi_layer_kv_transfer`和布局工具，并由SAVER实现能力、正确性、相对native性能
门禁和fallback。旧LMCache-derived connector、pinned payload store和公共插件实验已随legacy
数据面退休，不能作为当前能力；历史设计和AI辅助记录仍由Git历史及
`docs/progress/001-foundation-and-legacy-evolution.md`保留。逐文件来源、版本、用途、本队增量和许可证副本
见`third_party/README.md`及`third_party/LMCache-LICENSE-Apache-2.0.txt`。

## 待调研项目

以下项目来自比赛材料或导师答疑，仅作为调研候选项，当前未引入仓库：

- SGLang HiRadixTree
- vLLM Automatic Prefix Caching
- HiSparse

策略层结构改革的原始论文、本地PDF SHA、合同适配点与禁止照搬部分统一见
[policy/README.md](policy/README.md)。论文二进制默认只保存在被Git忽略的本地目录，不作为本队
代码或已验证结论。

## 已调研：LMCache

- 论文：Cheng et al., *LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*，本地文件为`LMCACHE_AN_EFFICIENT_KV_CACHE_LAYER.pdf`，公开版本见[arXiv:2510.09665](https://arxiv.org/abs/2510.09665)。
- 开源项目：[LMCache/LMCache](https://github.com/LMCache/LMCache)，本次核对版本commit为`84685ef319ac6a683ecc0d788d8b62d347655ddb`，代码采用Apache-2.0许可证。
- 项目定位：LMCache位于vLLM/SGLang等推理引擎与CPU、磁盘、远端存储和网络之间，通过标准KV Connector完成跨请求复用、offload和prefill-decode传输。
- 关键接口：scheduler侧负责查询外部命中token、更新分配状态和生成Connector metadata；worker侧负责异步load/store、逐层同步和完成通知。
- 关键优化：将小page聚合为可配置chunk，批量传输；逐层compute-I/O流水；排队期预取；独立数据移动进程；零拷贝和引用计数；动态offloading。
- 对本队启发：不重写PagedAttention；先部署`vLLM + LMCache`基线，再通过vLLM动态Connector和独立策略层实现驱逐、加载/预取与压缩改进。
- 重要边界：LMCache默认假设输入和输出token数量一致，依赖attention内部状态的token dropping并不适合直接在Connector层实现，应视为高风险方向。
- 当前引入范围：论文调研、配置方式、接口设计参考和`multi_layer_kv_transfer`能力门禁；
  活跃适配文件仅为`src/integration/vllm/offloading/mlt_handler.py`。当前主线benchmark使用
  `SAVEROffloadingSpec`，不把已退休Connector或实验plugin的历史结果混入主线结论。

## 赛题参考文献

赛题原始材料列出的参考资料包括vDNN、异构内存系统软件模拟技术综述、ZeRO内存优化和KV Cache压缩综述。
