# Benchmark与数据面排障手册

本文件把历史48条按时间堆叠记录压缩为按问题检索的手册，不再要求Agent每次完整阅读。逐字
事故记录可从Git历史查阅；当前状态和唯一任务见
[`docs/current-status.md`](../docs/current-status.md)。

## 1. 先判断是否值得运行

运行前回答：

1. 本次能验证哪个不变量、根因或修复？
2. 相同commit、环境和配置是否已有证据？
3. 失败时会得到哪项新增信息？
4. 是否错误地在开发未就绪时启动最终矩阵？
5. 本次属于Fast、Candidate还是Release，为什么需要升级？

答案不清楚就先检索对应代码、summary和本手册相关主题，不默认展开全部raw或历史文档。禁止
用重复run弥补根因不清。Fast固定点没有达到预设收益时直接停止，不为解释一个劣势候选追加
完整工程资格。

## 2. 环境与模型

### 2.1 不猜环境

每次记录GPU/UUID/显存、driver、CUDA、CPU/cgroup、RAM、SSD/文件系统、内核、依赖和模型。
云环境只规定能力下限，不绑定某型号或驱动。

### 2.2 HuggingFace与模型路径

- 国内网络优先本地snapshot，tokenizer使用`local_files_only=True`。
- server子进程与benchmark客户端环境可能不同，分别记录`HF_HOME/HF_ENDPOINT`。
- 模型逻辑ID不等于实际加载路径；检查server argv和config。
- 模型权重不是显存全部开销，先做vLLM容量预检。

历史上曾因报告写Qwen3-1.7B但实际加载默认0.6B而撤销结论。任何模型事实以server日志和
config为准。

## 3. 进程与共享资源

- 只清理由本runner登记且PID、创建时间、端口、命令和仓库所有权匹配的进程组。
- 禁止`pkill -f vllm`、`killall`、`fuser -k /dev/nvidia*`。
- `VLLM::EngineCore`可能独立存在，但仍必须先做归属核对。
- shared mmap按本run打开文件和日志归属，禁止通配符清空`/dev/shm`。
- 服务器启动异常时`proc`可能为空；清理代码必须可重复和空安全。

## 4. Workload与容量

### Workload常见错误

- 用每种connector自己的GPU block数生成不同filler；
- 通过vLLM启动容量失败制造“SSD压力”；
- CPU池小于完整prefix却要求整prefix promotion；
- 只恢复一个热点就宣称工作集扩展；
- 用单请求OOM sweep代替有效上下文容量；
- 客户端`max_concurrency=1`在burst中排队，却把dispatch lag归因服务器。

### 正确方法

- 从实际模型config计算层数、KV heads、head dim、dtype和bytes/token。
- 跨模式固定同一`--workload-gpu-blocks`。
- dispatch lag包含semaphore排队；arrival profile和并发必须共同审计。
- 功能压力只证明可达路径，性能point统一资源、trace和SLO。

## 5. 内容身份与Prefix

- 逻辑内容/位置和物理allocator slot严格分离。
- Python `hash()`跨服务前固定`PYTHONHASHSEED`并写入namespace。
- 不使用“最近请求token”作为全局索引。
- 字符串公共前缀不等于token-ID公共前缀；BPE可跨prefix/suffix边界合并。
- 正式trace对同group最终prompt求LCP，并保存长度与token SHA。
- verification后再次读取完整manifest，避免校验与回放工件脱钩。

历史v2工件曾把共享prefix高报1 token，说明字符级检查不足。

## 6. 正命中与正确性

### 正命中

必须有完整payload并真实GPU load完成：

```text
同run：ssd_store_complete -> ssd_load_complete -> promotion_gpu_load_completed
跨重启：ssd_load_complete -> promotion_gpu_load_completed
```

事件按时间和物理key求交。`promotion_gpu_load_prepared`、catalog、文件数、APC counter或三个
方向各自非零都不能证明三级闭环。

### 正确性

恢复输出与相同缓存边界的GPU-resident reference比较，并证明reference真实命中APC。冷态完整
prefill与cached/open-tail可能走不同数值路径，digest差异只能作为诊断，不能直接归因payload。

请求ID只接受client原ID或受约束的vLLM completion envelope，拒绝子串和模糊匹配。

## 7. CPU/SSD事务

### Run与Restart

- `run`：预分配slab、CRC32、进程内catalog、job级stripe发布。
- `restart`：独立完整key、BLAKE2b-128、sync/rename/index和稳定hash身份。
- 两种load都做staged all-or-nothing CPU commit。
- restart store批次可以部分成功，但严格资格要求store/load failure均为0。

### SSD事务常见错误

- 先发布resident再完成物理写；
- short-write或回压仍计store/hit；
- pending key被另一个job改成失败；
- load失败后部分写CPU目标；
- slot被活动读引用时复用，造成ABA错读；
- cancel迟到完成再次发布；
- corruption与主动cancel都进quarantine。

### 正确语义

- existing、pending、new、resource-skipped分别计数；
- read/write job和bytes有硬上限；
- resource-skipped正常完成CPU父任务但不产生SSD resident；
- 只有身份/解码/checksum失败进入quarantine；
- staging分配失败回滚bytes、引用和pending状态。

## 8. Promotion与并发

vLLM要求命中prefix全部block同时在CPU primary ready。并发总工作集超过CPU池时会互相驱逐。

当前机制：

- lookup step先收集完整prefix；
- 先pin CPU-ready块，再原子预留SSD缺失块；
- 相同物理key共享promotion flight；
- owner、read jobs和CPU工作集都有硬预算；
- FIFO队首竞争reservation；
- 缺成本或等待不优于重算时及时fail-open；
- reserve前deadline不可续期；
- reserve后stall watchdog只监控活动I/O。

### 已闭合的30秒问题

旧路径把reserve前等待误用30秒I/O stall timeout，480请求trace出现queue p95约30秒。修复后
同trace queue p95 1.198 ms、480/480、物理三级恢复保留。该证据绑定`7b2dcd3`。

若30秒复发，先区分：

1. reserve前资源等待；
2. 已reserve的SSD I/O无进展；
3. client dispatch排队；
4. vLLM scheduler wait。

不要直接调小timeout掩盖所有权或容量问题。

## 9. MLT与GPU传输

- canonical二维`torch.int8`可能只是字节页，不是量化证据。
- 从`AttentionSpec`读取逻辑dtype、quant mode、geometry、padding和布局。
- scratch roundtrip检查目标和guard block。
- job持有staging、mapping和CUDA event直到完成。
- `auto`同时做能力、正确性和相对native性能门禁；慢时回退native。
- `on`可以越过慢速阈值做严格功能，但不能宣传默认收益。
- WSL safe-copy不是MLT。
- C++快路径只做host pack/unpack，不接管状态机、SSD或CUDA生命周期。

看到`effective=native`先读fallback reason，不要为了让MLT“生效”关闭门禁。

## 10. 策略与LRU

当前算法准确表述为Ghost引导的负熵正则乘法权重。历史类名/计数含`FTRL`，但不能写成已证明
完整FTRL-Proximal或“碾压LRU”。

公平LRU必须：

- 使用相同CPU/SSD准入、backing、load和失败合同；
- 不构造Ghost/在线权重，不训练或累计详细feature；
- 按vLLM LRU候选顺序驱逐；
- 学习事件为0。

online有权重更新只证明学习链活动。`c0c57ce`首次低压力配对的物理结果相同；`db87c70`
后续固定顺序v3校准虽出现可归属物理恢复分叉，但aggregate external token相同且没有
same-boundary正式正确性、顺序平衡、多seed或SLO边界，仍不能形成收益结论。

`6e23d96`的历史online/LRU点还表明aggregate external总量相同可能掩盖来源构成不同：
online为104个SSD promotion块加7个CPU-primary块，LRU为111个SSD块。不能从总量推断SSD
等价。`db4ba68`的ghost-clock pair仅用于验证年龄时钟机制：A=`scheduler`失败时B不得运行；
即便B恢复历史签名，只要端点没有收益，结论仍是“机制成立、性能No-Go”。

## 11. Trace与Arrival

固定请求内容不等于固定在线负载。必须同时冻结：

- JSONL/manifest、tokenizer/LCP；
- request/session/tenant/phase/prefix；
- arrival offset序列和SHA；
- sampling和内容来源。

回放只整体缩放offset，不重新采样。保存请求/响应ID、实际dispatch offset和最大lag。

v2六个场景主要使用同一A→B→A角色布局，只保留为结构/连通性候选。v3已加入场景特有状态机、
层级prefix、eligible token-LCP来源和分段arrival；`db87c70`已用实际tokenizer/KV geometry
重算并观察到按scenario/state/probe归属的物理恢复分叉。该单次校准仍不能替代
per-request same-boundary正确性、顺序平衡、多seed或SLO边界；只有权重差异而无物理分叉时
仍应停止且不增加seed。

## 12. 指标和Scorecard

### 物理计数

- SAVER external、LMCache retrieved、APC cached、native zero分别使用固定来源。
- token counter是有限非负整数，hit不超过eligible，rate由原始值重算。
- unavailable与真实0严格区分。

### 延迟

- TTFT/E2E与四段迁移分开；
- 成功任务才进入迁移分布；
- 无样本为`N/A`；
- queue wait、worker total和物理I/O分段不能混用。

### 吞吐与容量

- 单点绝对吞吐不能写增幅；
- goodput需要固定trace、SLO、正确性和资源；
- 容量需要完整唯一工作集循环，边界重复确认；
- 搜索上限通过时只报下界。

## 13. 系统开销

正式窗口同时采集进程树CPU、RSS、GPU显存/利用率、process I/O、SSD bytes、迁移放大和
采样器开销。缺进程树或GPU归属时point失败。post-request metrics settle不计入请求窗口。

SAVER牺牲部分I/O换容量并不自动合理：必须证明代价换来了命中、工作集或SLO goodput收益，
并报告低压力guardrail。

## 14. 高信息量排障顺序

1. 先保存失败argv、核心环境、result/summary和仍需定位的raw路径。
2. 判断环境、模型、容量、数据面、策略、遥测或runner。
3. 全模式失败先跑native；MLT失败先跑off。
4. 用事件和物理key验证因果，不先看总体均值。
5. 做最小代码修复和聚焦测试。
6. 重跑原失败命令一次。
7. 达到Candidate阈值后才跑相关更广测试；Release才执行完整集合。
8. 只有长时间中断、云端连续run、重大实现、Release或提交/推送检查点才更新canonical handoff。

## 15. 禁止事项

- 不放宽断言、删失败请求、手改JSON或降低压力到路径不发生。
- 不从TTFT反推命中或从文件数推断复用。
- 不把功能门禁延迟横向比较。
- 不把connectivity写成performance。
- 不把fallback写成优化生效。
- 不用历史模型/GPU速查表代替实时geometry。
- 不全局杀进程或清共享内存。
- 不在`current-status`没有对应专项Go时启动heldout、goodput、容量、完整消融或最终矩阵。

## 16. 历史事故索引

| 主题 | 历史问题 |
|---|---|
| 环境 | HF权限/网络、模型误加载、GPU残留、server生命周期 |
| 旧数据面 | pinned allocator、packed层序/销毁、catalog双账本、假命中 |
| SSD | 文件事务放大、pending/store竞态、short-write、cancel、部分成功 |
| Promotion | ref泄漏、重叠读、owner活锁、30秒reserve前等待 |
| MLT | storage dtype误判、layout、stream、guard、默认慢路径 |
| Benchmark | matrix缩进、不同workload、错误命中率、OOM扩展、arrival未冻结 |
| Trace | 字符prefix、LCP高报、请求ID envelope、同构场景 |
| 指标 | prepared冒充completed、source归属缺失、physical-key/logical-position双账混用、NaN/Inf、资源窗口拼接、N/A写0 |

逐条旧描述和补丁存在Git历史；当前执行只使用本手册和最新代码。
