# 阶段三：数据面结构性提优与benchmark治理

本报告压缩原`018`至`023`阶段记录。

## 数据面改进

- 以vLLM canonical shared offload region替代旧自建payload主路径。
- 引入请求/prefix级store/backing准入、真实重算成本和sticky有界升级。
- 实现prefix工作集容量预留、shared flight、有界owner和fail-open重算。
- 后台SSD写受promotion/read优先、在飞job、字节和活跃前台预算约束。
- SSD按完整块并发读写，load staged all-or-nothing，run/restart分别优化。
- C++只用于可选窄主机页快路径；状态机、SSD事务和CUDA生命周期仍在受审查主路径。
- MLT增加逻辑dtype/page geometry解析、正确性guard和相对native启动性能门禁。

## Benchmark治理

- 建立物化trace、manifest、SHA256、tokenizer身份、逐请求输出和资源采样合同。
- 修复请求ID/策略事件归属、arrival replay和客户端semaphore排队混淆。
- 将正式测试划分为功能资格、定点诊断、策略配对和最终矩阵，禁止越级得出收益结论。
- 4096定点曾显示SAVER TTFT尾部风险，但样本量不足，不构成结构性性能定论。

## 仍然有效的风险

- SSD I/O可能牺牲低压延迟，必须与容量、命中、goodput和资源开销综合评价。
- 单owner和CPU primary整prefix要求会约束并发promotion，不能用无限deferred或直接改ref解决。
- MLT“功能可用”不等于“默认更快”；`auto`慢时回退native是正确行为。
- trace若不能制造不同策略的物理选择，重复增加seed没有信息价值。

当前实现和证据见[当前状态](../current-status.md)。
