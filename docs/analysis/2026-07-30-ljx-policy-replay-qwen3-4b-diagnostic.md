# ljx Qwen3-4B 策略回放诊断

日期：2026-07-30
代码基线：`origin/gzy@9ecc76a`
工作分支：`ljx/policy-replay-adapters`
云端工作树：`/root/proj21-ljx-adapters-9ecc76a`

## Git 与模型身份

测试前已执行 `git fetch origin --prune`。本地 `HEAD`、`origin/gzy` 和云端隔离工作树均为
`9ecc76ad1c76b9c318cd9222c9f6201950efb127`，远端没有更新提交。

模型位于：

```text
/root/autodl-tmp/proj21/.hf_cache/hub/
models--Qwen--Qwen3-4B/snapshots/
1cfa9a7208912126459214e8b04321603b3df60c
```

模型配置为 Qwen3ForCausalLM、36 层、hidden size 2560、8 个 KV heads、BF16。离线加载
`Qwen2Tokenizer` 成功，vocab size 为 151643。

## Stage 0 工件

输入使用已有 v3 high-burst trace：

- 480 请求；
- 每请求 4096 tokens；
- trace SHA256：`90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- tokenizer 身份与上述 Qwen3-4B snapshot 一致。

KV geometry 取自已通过原生 persistence 资格的 `namespace.json`：

- block tokens：16；
- KV group count：1；
- row/logical block bytes：2,359,296；
- native hash：SHA256；
- namespace：`6b8c57913c9dab9976d95378`。

完整工件物化和合同验证通过：

- 云端证据目录：`/root/autodl-tmp/ljx-policy-replay-qwen3-4b-20260730`；
- access events：122,880；
- unique logical blocks：36,617；
- access SHA256：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- oracle SHA256：`68b68baca87f904d98b73733f5fd535937eab7aff6ddbd1a481cee34e92553fb`；
- access validation：passed；
- oracle/access identity validation：passed。

## 容量边界诊断

第一组固定抽样在每个“场景 × phase”取第一个请求，共 30 请求、7680 个逻辑块访问。该
抽样用于验证跨阶段复用距离，不按策略结果选择。

| 容量 | 可容纳块数 | LRU | SIEVE | ARC | Value density |
|---|---:|---:|---:|---:|---:|
| 0.25 GiB | 113 | 0% | 0% | 0% | 0% |
| 1 GiB | 455 | 0% | 0% | 0% | 0% |

0.25 GiB 小于一个 4096-token 前缀的 256 个完整块，不能保留一个完整前缀。1 GiB 能容纳
455 块，但该抽样的相邻选中请求间隔 16 个原始请求，复用距离仍超过容量。这组结果只能说明
容量和抽样不具备比较灵敏度。

## 相邻请求诊断

第二组抽样固定为六个场景各自 adapt phase 的前四个相邻请求，共 24 请求、6144 次访问。
该选择在运行任何策略前固定，保持场景平衡并保留真实相邻共享 prefix。

该子集有 2054 个唯一逻辑块，因此无限容量最多产生 4090 次命中，理论逻辑命中率为
66.569%。测试容量为 1 GiB，即 455 个完整逻辑块。

| 策略 | Logical hits | Hit rate | Decision 数 | p50 | p95 | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 4090 | **66.569%** | 1599 | 44.20 us | 53.96 us | 0 |
| SIEVE | 751 | 12.223% | 4938 | 869.20 us | 1106.30 us | 0 |
| Byte-aware ARC | 3853 | 62.712% | 1836 | 956.65 us | 1607.72 us | 0 |
| Value density v1（无成本 profile） | 751 | 12.223% | 4938 | 1551.97 us | 2800.20 us | 0 |

LRU 命中数等于该子集“总访问数减唯一块数”，已经达到无限容量上界。其他策略不可能在这个
子集上超过 LRU。ARC 比 LRU 少 237 次命中；SIEVE 和无成本 value-density 比 LRU 少
3339 次命中，且决策开销明显增加。

对应 decision semantic SHA256：

- LRU：`e636f5d10f2d7322fb33bd2bb76684906ad700c2d994fca785ef20b123d1b72a`；
- SIEVE：`beef91fcdb8e96ccf9cdb8a2ef7bb6d616c25ae9a1cc793fd539e5c250867d23`；
- ARC：`a421aee498b62d1e45e3022809318456e36dd91c6173d687fd92c5100af28584`；
- value-density：`40280918bcbbdfb6ee5512b13db87b9251861a0d6c67529ee64c63da81366976`。

## 初始 v1 结论

当前真实 Qwen3-4B 诊断没有发现效能提升，反而发现重要回归：

- 合成 Zipf/扫描污染上的 SIEVE 优势不能迁移到连续 prefix-chain 访问；
- ARC 接近 LRU，但命中率和决策开销均不占优；
- 当前 SIEVE 和无成本 value-density v1 不应进入生产候选；
- 所有 fallback 为 0，说明结果来自策略语义本身，而不是非法选择后的 LRU 回退。

本次仍是纯离线 logical replay，不是 vLLM 原生 A/B；没有修改生产默认、SSD 或数据面，也
不能形成 TTFT、吞吐、GPU 恢复或 current-SAVER 性能结论。

## 退化原因定位与回归固化

新增测试
`test_qwen_prefix_chain_phase_shift_freezes_sieve_regression_and_density_recovery`，把真实 Qwen
访问形状压缩为两个 phase。每个请求包含三个共享的16-token chain block和两个请求唯一
tail block；每个 phase 连续四个请求，缓存恰好容纳一个完整请求。逻辑块仍使用真实
Qwen3-4B geometry 的2,359,296 bytes。

冻结结果：

- LRU：18 hits；
- SIEVE：9 hits；
- 无成本 value-density v1：9 hits；
- 三者 fallback：0。

在第二个 phase 的 event 22：

- SIEVE 选择淘汰刚进入新 phase 的 `phase-1-prefix-0`；
- 三个旧 phase prefix 仍在候选窗口，但本轮 `candidate_scores` 都为 `null`，表示 hand
  没有再次扫描它们；
- 无成本 value-density 同样选择 `phase-1-prefix-0`；旧 prefix 的 resident
  `access_count=4`，新 prefix 的 `access_count=1`。

原因分为两类：

1. 精确 SIEVE 的 quick-demotion 与该访问形状不匹配。SIEVE 原算法规定 hand 从 FIFO tail
   向 head 移动、新对象插入 head；新对象可能在证明热度前被快速检查和淘汰。项目实现与
   该语义一致，因此不能通过悄悄改变 `sieve-exact.v1` 来“修复”结果。原论文也明确指出
   小缓存下新对象可能来不及证明 popularity：
   [USENIX NSDI 2024 SIEVE paper](https://www.usenix.org/system/files/nsdi24-zhang-yazhuo.pdf)。
2. 无成本 value-density 使用 resident `access_count`、recency 和logical ID排序，频次
   没有相位衰减。旧热点只要仍 resident，就会持续压制 access count 从1开始的新阶段
   prefix。`_history` 当前只进入state digest，不参与该保守排序。

因此SIEVE结论是“保持精确基线，但不作为该Qwen prefix-chain的生产候选”；value-density
v1需要单独设计只使用过去信息的相位衰减，不能改写缺成本为0，也不能用未来phase标签。

## Value-density v2 修复

`lhd-inspired-value-density.v2`采用：

```text
effective_frequency = historical_access_count / (event_age + 1)^3
```

衰减只使用截至当前decision已经发生的访问。缺少成本profile时，成本score继续输出`null`；
衰减频次只用于保守victim排序。带成本路径也使用同一衰减频次估计reuse probability。

v2同时把每次decision序列化完整history改为增量history fingerprint，并在state digest中
记录历史规模、最老/最新ID、XOR-SHA256指纹和当前候选的衰减频次。该调整不改变policy可见
字段，也不接触生产路径。

最小40事件回归结果：

| 策略 | Hits |
|---|---:|
| LRU | 18 |
| SIEVE exact | 9 |
| Value-density v2 | **18** |

原固定24请求、6144事件、1 GiB full-resident Qwen诊断复跑：

- value-density v2：4090 hits，66.569%，与LRU及无限容量上界一致；
- decision count：1599；
- fallback：0；
- p50/p95：1525.733/1882.686 us；
- semantic SHA：`bb85bd95b69120ca7204e6197e5696fce5241d464e51d228de673b9ee47a6ed5`。

## 完整480请求复验

使用完整122,880事件access SHA `422ace7f...`、1 GiB/455 blocks和
`logical_production_bounded`，通过正式CLI输出完整decision trace：

| 策略 | Hits | Hit rate | Decisions | p50 | p95 | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 73044 | 59.4434% | 49381 | 10.566 us | 13.631 us | 0 |
| Value-density v2 | **73417** | **59.7469%** | 49008 | 236.083 us | 295.310 us | 0 |

v2比LRU多373个完整块命中，即5968 tokens和0.3035个命中率百分点；少发生373次eviction。
49,008个共同decision event中有30,090次victim分叉，LRU另有373个decision event，而v2
没有独有decision event。所有候选窗口均按bounded合同截断，两份decision trace重新验证
通过。

完整证据：

- LRU semantic SHA：`f68c022ab291a66560133e3bf4d59b9c0a584cec36dc56e54d2ec05a5ef6ec33`；
- v2 semantic SHA：`84cdba62bdc33211c3c601654d6fd4acad4d0b2f2d2b7d6f42055c2ad7303ab2`；
- 目录：`/root/autodl-tmp/ljx-policy-replay-qwen3-4b-20260730/full-bounded-1g`。

该结果证明v2修复了冻结退化，并在这一完整离线bounded点小幅超过LRU；但单次decision
p50约为LRU的22倍，收益尚未扣除策略CPU成本，也没有current-SAVER reference snapshot、
observed cost profile或原生A/B。因此v2只能保留为离线候选，不能形成生产性能claim。

## Value-density v2 决策优化

在不改变排序键的前提下完成两项优化：

- 每个候选的decayed frequency只计算一次；
- 使用最小堆按需取出足够释放bytes的victim，不再全量排序；
- state digest只保留policy-owned历史指纹、历史规模/端点、配置和selected，不再重复
  序列化由context与history可推导的候选频次；
- cost profile SHA在构造策略时缓存，不在每个decision重复计算。

固定24请求full-resident诊断仍为4090 hits、1599 decisions和fallback 0，p50从
1525.733 us下降至515.150 us，下降66.2%。

完整480请求bounded复跑保持：

- 73417 hits；
- 59.7469% hit rate；
- 49008 decisions；
- 0 fallback。

逐decision对比优化前后结果：

| 字段 | 不一致数量 |
|---|---:|
| event | 0 |
| victim | 0 |
| candidate scores | 0 |
| reason | 0 |
| fallback | 0 |

完整trace决策开销：

| 版本 | p50 | p95 |
|---|---:|---:|
| v2优化前 | 236.083 us | 295.310 us |
| v2优化后 | **95.342 us** | **127.446 us** |

p50下降59.6%，p95下降56.8%。优化后decision semantic SHA为
`10e688d376f39b08546e1e23ae6fb0baeb6cc77037c31cc5fa4a7fb09c76290d`，因state digest
投影发生变化而不同；victim和score语义已逐行证明一致。优化后trace位于：

```text
/root/autodl-tmp/ljx-policy-replay-qwen3-4b-20260730/
full-bounded-1g/value-density-v2-optimized
```

优化后p50仍约为LRU的9倍，尚未证明策略CPU成本小于373个额外命中的saved compute，因此
依然只保留为离线候选。
