# 2026-07-17 MLT主机页快路径交接

## 范围与决定

- 新增独立C++17 pack/unpack，只替换MLT主机页重排热循环。
- 保留Python控制面、SSD、CUDA生命周期和安全fallback。
- 加入64 MiB默认有界staging池及host阶段遥测。
- 只运行严格功能门禁、2048痛点和4096保护点，没有启动完整矩阵。
- `AGENTS.md`和`CLAUDE.md`改为本地维护、Git忽略；云端副本不再通过仓库分发。

## 提交与文件

- `87f7a07`：C++微内核、loader、staging池、遥测、runner、微基准和测试。
- `81726c7`：修复预构建脚本直接执行入口。
- 长期说明：`docs/analysis/2026-07-17-native-cpu-fast-path.md`、`docs/design.md`、
  `docs/reproduction.md`。

## 验证

- 阅读：本地协作规范、README、repository-layout、design、reproduction、advanced_plan、
  最新progress/handoff、实验指南、MLT实现和相关测试。
- 原生Linux完整单测：311 passed。
- 微基准：1/8/32 blocks pack为4.32/4.69/2.69倍，unpack为4.97/5.75/3.35倍。
- 严格门禁：18/18 exact，demote/promote为712/8，external-hit 128 tokens，双向MLT、
  SSD读写和C++ host engine均有物理事件。
- 2048点：64/64、0错误、1.946 RPS、1.703 goodput、SLO 87.5%、mean/p95 TTFT
  533/1884 ms、promote 216、external 22672 tokens。
- 4096点：64/64、0错误，但1.467 RPS、0.092 goodput、SLO 6.25%、promote 0，因
  66次promotion backpressure fallback不满足三级恢复门禁。

云端外部功能工件ID为`native-cpp-81726c7-20260717`，性能工件ID为
`native-cpp-perf-81726c7-20260717`；实际根目录保留在本地执行记录，不写入handoff。
两处均有`MANIFEST.sha256`，摘要
分别为`4c8afedb2423be66a0788eab83954be5bdfa32f02a12613975759fefcadb5f0c`和
`fb421b4dfbcbaeb80a758fa48f0e6424852e6f8fd8e0d4f2a8d6b8edde0f3d13`。

## 资源和限制

- 历史SSD payload已释放约31.9 GB，只保留日志/指标/命令/manifest，模型未删除。
- 测试结束无vLLM服务进程、无shared offload mmap遗留。
- 单次诊断不能证明正式性能收益；2048尾延迟未达标，4096未发生SSD promotion。
- 目前不要跑完整矩阵，也不要直接解除并发promotion保护。

## 下一步

1. 设计prefix完整工作集CPU容量预留。
2. 在容量和I/O预算内实现有界多owner，而不是无限并发promotion。
3. 接入真实重算成本，拒绝成本高于重算的SSD恢复。
4. 先让2048和4096两个定点同时通过正确性、物理恢复和SLO门槛，再扩大实验。
