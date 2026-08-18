# 原生测量注意事项

- 无限定语的“有效上下文扩展倍数”专指跨请求可复用工作集相对同场景 GPU-only vLLM APC 的倍率；active-KV
  单个在途请求的最长边界称为“单请求最高有效上下文扩展倍数”。两者不得混称或相乘。

- GPU APC、CPU primary和SSD组成同一个可见复用路径。设计固定点时，活跃prefix工作集必须超过
  GPU容量，否则CPU replacement策略没有足够行动空间。
- `cached_tokens`包含GPU-local与external恢复。物理连续prefix汇总必须减去已归因的external部分，
  再把完整KV group且已完成GPU load的CPU/SSD位置接回连续前缀。
- 文件存在、catalog命中、lookup positive和策略decision都不是物理命中。
- arrival按canonical offset调度。吞吐比较同时查看最大dispatch lag，避免把客户端排队误判为服务收益。
- policy A/B（包括Regret2）只改变`policy_mode`。模型、trace、request rate、GPU blocks、CPU/SSD容量、
  block size、last-copy和concurrency必须一致。
- 候选使用LRU的`requests.jsonl`做逐请求文本诊断；请求执行错误才是请求失败，跨server文本差异不改写
  goodput。同server、同cached boundary的恢复探针才是输出正确性资格。
- 进程清理只针对当前runner直接启动的独立进程组，不使用全局进程匹配。

## Workload与trace语义易漏项

- 文本parent关系不等于token parent关系。BPE可能在child追加文本时重分词父prompt末尾，使字符串仍为前缀、
  token LCP却少一个完整KV block；增长链必须在真实模型tokenizer下逐edge核对完整块LCP。当前显式1-token
  suffix只使用不改写已有prefix token IDs的固定边界，不能再用任意截断词片段代替。
- **接口支持不等于正式场景覆盖。** `parent_id`、LCP materializer或micro test存在，不能证明活跃
  workload真的包含增长链或branch。审计时直接统计正式场景的parent edge、每session长度序列、branch、
  root数、请求数和访问顺序；不能只读数据模型与测试工具。
- 固定prefix反复访问只适合作为static recall calibration，不能外推为多会话增长、有效上下文扩展或
  agent branch收益。真正的conversation点必须让同一session逐轮增长，并让下一轮继承上一轮已提交
  上下文；独立suffix用完即丢不算增长。
- 仓库清理或场景合并必须比较修改前后的**行为覆盖清单**，至少关注growing、branch、stable、drift和
  tier pressure。代码路径更少不代表实验能力没有退化；不要原样恢复旧analysis runner，只恢复仍有
  决策价值的native-canonical语义。
- 不同逻辑prefix可能因统一模板开头产生意外的完整block LCP，使cold请求实际命中。用目标模型
  tokenizer检查不同root的首个完整block和cold请求LCP，不能把content ID不同当作token内容不同。
- 相邻的同prefix重复访问会让aggregate hit主要反映即时二次访问，而不是跨shift survival。固定点应
  单独核对即时重复、跨phase recall和增长链复用各自贡献，避免一个总数掩盖负收益。
- `learn/shift/recall`字段只是标签；固定rate并发发送时phase可能交叠。只有执行时序确实满足假设，或
  指标按真实请求阶段解释时，才能声称测到了“shift后的recall”。
- capacity搜索必须尽量只改变working set。若容量点同时改变请求数、访问频率、冷热比例或suffix总量，
  得到的是复合负载边界，不能宣传为有效上下文扩展倍数。
- trace中的tenant/session/resource pool若没有进入server路由或实际容量配置，只是分析元数据。资源
  压力与A/B公平性以runner完整argv和实际GPU/CPU/SSD geometry为准。

## 指标与runner易漏项

- 物理复用的eligible范围来自tokenizer验证后的完整block LCP，不是整个prompt长度。cold请求、独立
  suffix和不足一个block的LCP不能进入可复用分母。
- child prompt若包含父请求已经生成并冻结的continuation，该部分也属于真实物化依赖边界；eligible reducer
  必须按执行顺序纳入，不能只看静态输入prompt，也不能截断或伪造API cached tokens。
- 输出reference必须与候选保持同trace、arrival rate和执行边界。不同rate或不同batch shape的独立
  server可能产生低精度数值路径差异，不能复用第一个LRU run作为其他rate候选的reference。
- runner子进程失败时不能读取目录里的旧结果；先看本次return code，再读取本次新输出目录。继承LRU
  时直接核对关键argv与trace/resource配置，不用文件存在代替同边界证据。
- request goodput和token throughput要区分成功完成与尝试流量；失败请求的token不能制造吞吐提升。
  高rate边界同时看dispatch lag，不能把客户端semaphore排队藏在TTFT计时之前。
- `cached_tokens`细节或external完成事件缺失时，物理来源是`N/A`，不是0，也不能默认归为GPU-local。
  同一请求发生多次external load时要合并所有完整KV group，不能只保留最后一次完成事件。
- exact-text输出探针不能使用top1候选精确同分的退化尾巴；纯GPU同cached boundary也会因argmax平局
  翻转。探针suffix应先证明稳定margin，并保持prompt长度、parent LCP和working set不变。
- output target只能要求策略无关的物理来源类别（如任一external完整恢复）；不能硬编码CPU或SSD，
  具体tier命中由独立tier qualification证明，否则会把不同replacement结果误判为正确性失败。
- scorecard只使用已确认的边界和实际存在的service指标；实现中的`>`/`>=`、source改善条件必须与
  当前冲刺书面口径一致，避免代码与结论使用两套通过标准。

## 数据层定位

- SSD store按完整job保留slot；所有stripe成功后才发布catalog。load先读入共享staging，所有stripe
  的key/group/length/CRC32都通过后才一次提交CPU。任一stripe失败时不能保留部分resident或改写
  部分目标。
- `ssd_io_stripe_bytes`控制单job并行粒度；连续物理slot使用vectored I/O。吞吐下降时先看stripe数、
  worker利用率、pending read/write jobs与bytes，避免把单线程I/O退化误判为策略问题。
- 活跃load持有slot引用；取消只阻止最终CPU提交，运行中的I/O结束前不能复用对应slot。
- promotion以完整prefix预留CPU，按物理key共享flight，并受owner/read-job/CPU容量约束。资源不足
  立即recompute；已预留flight无进展超过stall窗口时fail-open。
- 小型运行也依赖物理终态事件。关键load/store完成事件即时flush，其余事件低频flush；事件缺失时
  物理指标应为不可用，不能退回catalog或API counter猜测。
- 原生runner在vLLM仍存活时停止资源采样，再终止自己启动的进程组。正式比较同时检查CPU time、
  RSS、process I/O、GPU进程显存和采样器开销。
