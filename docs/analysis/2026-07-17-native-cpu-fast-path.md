# MLT主机页C++快路径与原生性能诊断

## 结论

本轮以“少量替换、高价值、低风险”为边界，没有重写数据层。新增的C++模块只承担
canonical CPU字节页与连续MLT staging之间的同步pack/unpack；Python继续拥有配置、
状态机、异步job、CUDA event、fallback、SSD事务和遥测。原生Linux严格三级门禁证明
该快路径可在真实Qwen3-4B恢复中生效并保持exact，但单次性能点只显示局部正向效果，
尚未解决尾延迟和长上下文并发promotion问题。

可成立的结论：

- 原生Linux微基准中，1/8/32 blocks的host pack分别加速4.32/4.69/2.69倍，unpack
  分别加速4.97/5.75/3.35倍。
- `mlt-mode=on`、`native-cpu-ops=on`严格门禁18/18请求成功且exact，13项物理谓词
  全部通过；GPU→CPU→SSD→CPU→GPU和双向MLT均真实发生。
- 2048 context、2 RPS单次诊断相对改造前近似同配置点，吞吐提高约4.4%，goodput
  提高约12.4%，平均TTFT下降约13.6%。

不能成立的结论：

- 不能宣称SAVER已经全面追平LMCache-cpu；2048点SLO率仍只有87.5%，p95 TTFT反而
  比改造前单点高约14.4%。
- 不能宣称长上下文优势得到保护。4096/2 RPS点因持续并发触发promotion过载门禁，
  SSD→CPU promotion为0，SLO率只有6.25%。
- 微基准加速不能按比例外推服务吞吐；staging等待、mapping准备、SSD队列和重算竞争
  仍占主导。

## 实现边界

### C++微内核

`src/saver/dataplane/cpu_page_ops.cpp`提供稳定C ABI的pack/unpack：

- 支持NHD/HND、FP16/BF16/FP32逻辑dtype对应的字节页几何。
- 输入是已验证的CPU层基址、row stride、block ID和连续staging，不解析Python对象。
- 不分配内存、不启动线程、不持有跨调用状态，也不接触SSD、CUDA或vLLM对象。
- 逐调用检查基本指针、几何和block范围；Python侧再检查tensor device、dtype、stride、
  shape和page size。

`src/saver/dataplane/native_cpu_ops.py`按“源码内容+ABI版本”摘要编译共享库到用户缓存，
使用文件锁和原子替换避免多进程并发构建。它只依赖C++17和C ABI，不依赖PyTorch C++
ABI。`auto`失败时记录原因并回退Python，`on`失败时明确拒绝，`off`不加载共享库。

### 有界staging池

MLT handler按精确shape、dtype和pin属性复用staging，默认上限64 MiB。buffer只有在对应
CUDA event完成后才归还；池满时允许使用不入池的一次性buffer，不能为了复用覆盖在飞
传输。资格事件记录`host_page_engine=native-cpp`和池上限，每个完成事件记录是否命中池、
host pack/unpack、staging acquire、mapping prepare和kernel submit耗时。

该设计保留原有Python路径作为安全fallback，也避免把高风险状态机和生命周期迁入C++。

## 环境和工件

- 实测提交：`81726c7`，工作树clean；功能主体提交为`87f7a07`。
- GPU：本次实例实际为RTX 4090 24 GiB；该型号只是本次环境事实，不是后续硬编码要求。
- CPU/内存/存储：约12 CPU配额、约90 GiB有效RAM、XFS数据盘。
- 软件：原生Linux、vLLM 0.23.0、Qwen3-4B本地固定revision、BF16逻辑KV、HND布局。
- 功能/微基准工件：`/root/saver-runs/native-cpp-81726c7-20260717/`，27个文件；
  `MANIFEST.sha256`摘要为
  `4c8afedb2423be66a0788eab83954be5bdfa32f02a12613975759fefcadb5f0c`。
- 性能诊断工件：`/root/proj21/tmp/native-cpp-perf-81726c7-20260717/`，31个文件；
  `MANIFEST.sha256`摘要为
  `fb421b4dfbcbaeb80a758fa48f0e6424852e6f8fd8e0d4f2a8d6b8edde0f3d13`。
- 每个测点的精确argv、环境、run ID和原始指标在对应`command.json`、`environment.json`、
  `point_result.json`及run-scoped JSONL中。

## 验证

### 构建、单元和微基准

```bash
python scripts/build_native_cpu_ops.py
python -m pytest tests/test_saver -q
python experiments/bench_native_cpu_ops.py \
  --layers 36 --dtype bfloat16 --layout HND \
  --blocks 1,8,32 --pin-memory --output <artifact>/microbenchmark.json
```

- 原生Linux完整测试：311 passed。
- 共享库预构建成功，编译器严格告警检查也通过。
- 原生页锁定内存微基准：

| blocks | pack加速 | unpack加速 |
|---:|---:|---:|
| 1 | 4.32x | 4.97x |
| 8 | 4.69x | 5.75x |
| 32 | 2.69x | 3.35x |

### 严格三级与MLT门禁

核心参数为Qwen3-4B、context 2048、`gpu-memory-utilization=0.40`、CPU 0.25 GiB、
SSD 4 GiB、BF16、`mlt-mode=on`、`native-cpu-ops=on`、staging pool 64 MiB和
`--require-mlt-roundtrip`。完整命令位于功能工件的`command.json`。

结果为18/18成功、0错误、exact；demote 712 blocks、promote 8 blocks、physical
external-hit 128 tokens。资格事件为`effective=mlt`、`host_page_engine=native-cpp`；
D2H/H2D均有MLT成功事件，staging池出现真实复用。13项门禁谓词全部为true。

## 聚焦性能诊断

两点都使用64 prompts、4 warmups、16 prefixes、Poisson 2 RPS、max concurrency 16、
CPU 2 GiB、SSD 4 GiB、TTFT/E2E SLO 1000/5000 ms。它们是单次定位点，不是正式重复矩阵。

### 2048 context

| 指标 | 改造前`c14f4f1` | C++快路径`81726c7` | 变化 |
|---|---:|---:|---:|
| 请求吞吐RPS | 1.864 | 1.946 | +4.4% |
| goodput RPS | 1.515 | 1.703 | +12.4% |
| SLO通过率 | 81.25% | 87.50% | +6.25pp |
| 平均TTFT | 616 ms | 533 ms | -13.6% |
| p95 TTFT | 1647 ms | 1884 ms | +14.4% |

新点64/64完成、0错误，demote 1807、promote 216、external-hit 22672 tokens，证明
三级数据面仍实际参与。88个GPU传输完成事件全部记录`host_page_engine=native-cpp`，其中
30次命中staging池。但该点仍未满足99% SLO，且不是与LMCache同commit重复对照。

D2H的mapping prepare均值约19.6 ms、host unpack均值约22.4 ms；H2D host pack均值
约34.0 ms。staging acquire中位数很低但尾部达到百毫秒级，说明池竞争/在飞生命周期和
映射开销仍会制造长尾。C++减少了Python循环，但没有消除这些成本。

### 4096 context

64请求全部完成且无API错误，但吞吐1.467 RPS、goodput 0.092 RPS、SLO率6.25%，平均/
p95 TTFT为6327/9316 ms。系统demote 2583 blocks并写入SSD，却出现66次
`promotion_backpressure_fallback`，`promote_count=0`；因此该点没有形成SSD→CPU物理
恢复，runner正确判定失败。external-hit 6672 tokens和5个H2D批次来自已在CPU ready的
外部块，不能替代SSD promotion证据。

根因边界是：当前单owner保护在多个活跃请求时禁止新SSD promotion，以避免此前验证过的
promotion thrash；长请求使服务持续处于并发态，门禁因而长期转为重算，重算又进一步拉长
请求并维持并发。这个正反馈不是放宽断言或增加C++ memcpy即可解决。

## 资源清理

云端数据盘一度被历史SSD payload占至99%。在保留日志、命令、指标、manifest和全部模型
的前提下，精确删除19个历史`ssd`/`persistent-ssd` payload目录，共释放
31,935,205,889 bytes；数据盘恢复到40%使用率、约31 GiB可用。清理清单位于
`/root/saver-runs/historical-ssd-cleanup-20260717.json`。本轮runner也已清除可重建SSD
payload，测试结束后vLLM服务进程为0、`/dev/shm`遗留mmap为0。

## 下一步

1. 在scheduler侧建立prefix工作集容量预留：promotion前预留完整请求需要的CPU blocks，
   失败时一次性fail-open重算，避免装载一半后抖动。
2. 把单owner升级为严格有界多owner，按预留容量、SSD read预算和活跃请求公平排队；上限
   由内存/带宽推导，不直接解除并发门禁。
3. 接入真实cold prefill/recompute成本，把`SSD queue + read + checksum + H2D`和重算比较；
   无收益的恢复不进入队列。
4. 每次只复跑2048痛点和4096保护点。两点同时满足正确性、物理恢复、零错误和尾延迟门槛
   后，才运行SAVER/LMCache/APC/native正式重复矩阵。
