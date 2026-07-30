# ljx 离线策略云端合成基准

日期：2026-07-30
代码基线：`origin/gzy@9ecc76a`
测试工作树：`/root/proj21-ljx-adapters-9ecc76a`
Python：3.12.13
云端设备：NVIDIA GeForce RTX 4090（本测试仅运行 CPU 逻辑回放）

## 结论

当前修改在具有稳定热点、Zipf 长尾和扫描污染的合成访问流上能提高逻辑命中率，其中
SIEVE 的收益和开销权衡最好。但没有证据表明所有负载都提升：

- SIEVE 在三个 Zipf 容量点分别比 LRU 提高 11.06、8.40 和 4.78 个命中率百分点；
- SIEVE 在扫描污染用例中从 1.19% 提高到 40.32%；
- ARC 在 Zipf 和扫描污染用例中提升，但通常低于 SIEVE；
- 相位切换用例中，SIEVE 与 LRU 持平，ARC 下降 0.82 个百分点；
- 无成本 profile 的 value-density 在相位切换用例中从 66.67% 降至 24.01%，不能作为
  当前默认候选；
- 所有测试的 policy fallback 均为 0。

因此本轮只能得出“纯离线合成负载中，SIEVE 值得优先进入真实工件评估”的候选结论。
不能据此声称真实 Qwen、current-SAVER、TTFT、吞吐或 GPU/SSD 效能已经提升。

## 方法

所有策略使用相同访问序列、相同逻辑容量和相同 replay mode：

- `lru-reference.v1`
- `sieve-exact.v1`
- `arc-byte-aware.v1`
- `lhd-inspired-value-density.v1`

测试负载：

- 固定随机种子的 Zipf-1.10 长尾访问，256 个对象、5000 次访问；
- 16 个热点对象和一次性扫描对象组成的扫描污染；
- 四个工作集轮换的相位切换；
- 超过 64 个候选的 bounded 大扫描，用于覆盖候选窗口截断路径。

value-density 未提供合成成本 profile，使用其缺失成本的保守路径。每个对象在本基准中为
等字节逻辑块，因此该结果不能评估 byte-aware ARC 在非等长对象上的收益。

## 命中率结果

| 用例 | 容量（块） | LRU | SIEVE | ARC | Value density |
|---|---:|---:|---:|---:|---:|
| Zipf | 16 | 48.34% | 59.40% | 55.60% | 59.44% |
| Zipf | 32 | 60.64% | 69.04% | 66.58% | 68.80% |
| Zipf | 64 | 74.02% | 78.80% | 75.56% | 78.52% |
| 扫描污染 | 32 | 1.19% | 40.32% | 40.32% | 40.32% |
| 相位切换 | 48 | 66.67% | 66.67% | 65.85% | 24.01% |
| bounded 大扫描 | 128 | 1.64% | 22.95% | 22.95% | 22.95% |

## 决策开销

`decision_cpu_ns` 只包围 Python policy `select_victims()` 调用，不等价于生产请求延迟。

| 用例 | LRU p50 | SIEVE p50 | ARC p50 | Value density p50 |
|---|---:|---:|---:|---:|
| Zipf / 16 | 8.41 us | 50.31 us | 43.17 us | 127.86 us |
| Zipf / 32 | 7.17 us | 49.05 us | 67.89 us | 132.33 us |
| Zipf / 64 | 9.65 us | 81.06 us | 109.66 us | 150.59 us |
| 扫描污染 | 6.29 us | 46.49 us | 67.45 us | 1014.11 us |
| 相位切换 | 9.54 us | 72.53 us | 90.70 us | 137.92 us |
| bounded 大扫描 | 10.75 us | 145.71 us | 204.22 us | 1505.20 us |

SIEVE 的单次决策成本高于 LRU，但命中率提升会减少 eviction decision 数量。ARC 的单次
开销通常又高于 SIEVE。value-density 在扫描负载中的候选评分成本过高，需要在进入任何
生产候选之前优化。

## 下一步

1. 把 SIEVE 作为真实 access 工件到位后的第一优先候选；
2. 对 value-density 增加相位衰减或历史窗口，修复旧频次在相位切换后的长期污染；
3. 优化 value-density 候选评分和 state digest，避免随历史/候选规模放大；
4. 使用非等长逻辑块补测 byte-aware ARC；
5. 正式 Qwen3-4B access/oracle/cost 和 current-SAVER reference snapshot 到位后，先通过
   工件身份、LRU 重现和 physical reconciliation，再做正式同输入比较。
