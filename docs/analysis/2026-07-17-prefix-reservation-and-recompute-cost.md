# Prefix原子预留、有界多owner与真实重算成本

## 结论

本轮完成了三个数据层P0：完整prefix的CPU容量原子预留、受CPU/SSD I/O共同约束的有界
多owner，以及同model/context的真实cold prefill重算成本接入。原生Linux的4096 context
诊断首次从历史的`promote=0`变为`promote=119`、physical external-hit 28432 tokens，证明
prefix组装不再被旧单owner门禁永久阻断；但该点吞吐和尾延迟仍明显不合格，不能宣称性能
问题已经解决。

当前可信边界如下：

- prefix预留、成对pin/unpin、容量失败回滚、超时fail-open和双owner上界均有回归测试；
- Qwen3-4B原生严格功能门禁完成真实GPU→CPU→SSD→CPU→GPU、exact recovery；
- 正式吞吐编排不再把`tier_stress`的短target画像外推为长context重算成本；
- 4096点的真实成本门禁在首次采到SSD load EWMA后拒绝了31次`load_not_cheaper`，行为符合
  合同；
- 原生运行只形成一个实际SSD promotion plan，因此“两个owner同时物理恢复”仍只有状态机
  单测，没有原生服务级证据；
- 4096固定2 RPS点只有1.299 RPS吞吐、0.081 RPS goodput和6.25% SLO率，性能不达标。

## 实现

### 完整prefix原子预留

`SAVERTieringOffloadingManager.lookup()`在一个scheduler step内收集请求从起点到首个真实
miss的完整prefix。step结束时先临时pin住已在CPU ready的块，再通过primary的批量分配
一次性预留全部SSD缺失块。分配不足时不保留部分结果；SSD恢复完成的块立即获得组装pin，
直到GPU `prepare_load`拿到常规引用后才释放。请求结束、准备失败、超时和shutdown也释放
全部临时引用。

### 有界多owner

默认`promotion_max_owners=2`，同时受以下约束：

1. 活跃owner数不超过显式上限；
2. SSD tier仍有真实read job额度；
3. 所有活跃prefix的物理CPU block并集不超过
   `capacity_blocks * promotion_reserve_ratio`。

等待请求保存在有界FIFO队列；单prefix超预算立即重算，暂时无额度则等待，超过stall超时
后fail-open。共享在飞块只等待已有job，不重复提交SSD读取。

### 真实重算成本

请求合同为`saver_recompute_cost_us`、`saver_recompute_tokens`和
`saver_recompute_source`。scheduler只接受有限正值，并按本次可恢复tokens缩放。SSD load
EWMA只采成功job、按实际完成block归一，再按本次缺失block数聚合；SSD catalog探测阶段不
逐块重复收取固定margin。

功能runner仍会用首阶段cold请求为同一workload后续请求生成画像，但正式goodput不再复用
功能门禁画像。`run_competition_metrics.py`会另起`native`、显式no-APC服务，以相同
prefix/suffix长度、单并发和低到达率执行默认5个cold prefill；全部input token覆盖目标
prefix且commit/dirty一致后，才取TTFT/token中位数。显式手填成本仅允许诊断运行。

### 工件发布

同一文件系统上的run-scoped raw metrics从runtime目录直接移动到最终工件目录，避免高压
运行收尾时把多GiB metrics复制一遍。跨文件系统时仍复制，但先计算源目录字节数并检查
目标空闲空间。该修复来自一次真实ENOSPC收尾失败，云端聚焦测试已覆盖同盘移动路径；尚未
再次执行高压`single_result`最终发布来形成原生服务级证据。

## 验证

### 本地和WSL

- 本地全量：`319 passed`。
- Qwen3-1.7B WSL smoke：5/5成功、exact、零错误；该smoke不制造SSD恢复。
- WSL smoke生成的画像为244500 us / 139 tokens，只能作用于该短请求，不能外推。

### 原生严格功能门禁

clean detached提交`a197db8`，Qwen3-4B、context 4096、CPU 2 GiB、MLT auto：

| SSD容量 | exact | demote | promote | external tokens | 判定 |
|---:|---:|---:|---:|---:|---|
| 4 GiB | 否 | 1936 | 0 | 0 | 目标prefix被冷层容量淘汰，失败工件保留 |
| 8 GiB | 是 | 1996 | 8 | 128 | 严格三级物理谓词全部通过 |

8 GiB运行在最终复制raw metrics时因系统盘ENOSPC退出，但`single_result.json`、server log和
已复制的run-scoped metrics均存在，功能门禁本身已通过。该事件促成同盘move修复。两次
`tier_stress`的target都只有139 tokens，因此只能证明功能，不能提供4096成本或性能结论。

### 原生同context校准

clean detached提交`b1eaaa7`，实际环境为本次RTX 4090 24 GiB、约90 GiB有效RAM、XFS
数据盘、vLLM 0.23.0和Qwen3-4B固定本地revision。校准服务明确关闭APC，5个请求均为
4096 input tokens：

| 样本 | TTFT us |
|---:|---:|
| 1 | 339243 |
| 2 | 278722 |
| 3 | 296312 |
| 4 | 307850 |
| 5 | 292878 |

中位数画像为296311.9 us / 4096 tokens，source为
`native_no_apc_same_context_median`。云端相关聚焦测试为`56 passed`。

### 4096固定2 RPS诊断

配置为64 prompts、4 warmups、16 prefixes、Poisson 2 RPS、max concurrency 16、CPU
2 GiB、SSD 8 GiB、MLT auto、owner上限2。它是单次诊断，不是正式重复对照。

| 指标 | 结果 |
|---|---:|
| 完成/错误 | 64 / 0 |
| 请求吞吐 | 1.299 RPS |
| goodput | 0.081 RPS |
| SLO通过率 | 6.25% |
| mean / p95 TTFT | 8504 / 12063 ms |
| demote / promote | 3629 / 119 blocks |
| physical external-hit | 28432 tokens |
| promotion plan reserved | 1 |
| `load_not_cheaper` | 31 |

历史`81726c7`的近似点为SSD 4 GiB且没有同context成本画像，不能与本点形成正式增减结论；
它只用于确认旧点`promote=0`，而新点已发生SSD物理恢复。

## 剩余症结

首次SSD恢复在尚无load EWMA时按正确性优先进入；完成后，策略估计119个缺失块的load成本
最高约293 ms，而相应可恢复tokens的重算成本最高约287 ms，后续31次恢复因此被拒绝。
这说明load gate已经在做正确取舍。性能仍差主要来自恢复之前的数据生产成本：

- 101次GPU→CPU完成事件，平均约135 ms；
- 142个SSD store job，checksum/encode阶段均值约175 ms、write均值约71 ms；
- CPU压力长期接近1，背景backing与前台prefill、D2H和H2D竞争；
- 当前store decision在逐block首次接纳时尚未使用请求级重算画像，且sticky决定可能在复用
  证据出现前承诺SSD backing。

分阶段worker指标存在并行重叠，不能简单相加成用户TTFT；但事件分布足以把下一瓶颈定位到
store/backing准入和后台I/O预算，而不是再次放宽prefix组装或伪造更高重算成本。

## 下一步

1. 设计请求/prefix级store与SSD backing价值合同，把预计复用收益、真实重算成本、store
   成本、未来load成本和容量目标分开；CPU cache admission与SSD backing不能继续等价。
2. 允许sticky store决策在获得真实复用反馈后有界升级，不允许低价值首次请求永久占满SSD；
   该项属于策略合同，需与ljx共同评审，数据层只执行动作。
3. 给D2H和SSD write增加前台负载感知的有界预算，优先SSD read/H2D，避免后台写放大吞吐
   排队；保留context-extension所需的最小冷层储备。
4. load成本继续补齐CPU→GPU排队/传输成本；当前SSD job EWMA已包含SSD排队和worker，尚未
   覆盖完整恢复尾部。
5. 修改后先复跑4096单点，再跑2048痛点；两点满足正确性、物理恢复和SLO后才启动正式
   SAVER/LMCache/APC/native重复矩阵。

## 工件

- 功能工件：`/root/saver-runs/prefix-a197db8-20260717/`，保留日志和结构化结果，已删除
  可再生成的大体积payload/metrics。
- 成本与4096诊断：
  `/root/autodl-tmp/saver-runs/prefix-b1eaaa7-20260717/ctx4096-diagnostic/`。
- 后者`MANIFEST.sha256`共25项，自身SHA256为
  `37d49cbe141458555347c616b18ad21fc6fe480662b9c7fc03da6f13d15e53e2`。

