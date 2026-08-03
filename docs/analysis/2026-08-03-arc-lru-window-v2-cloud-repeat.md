# ARC-LRU有界窗口v2云端确定性复验

> 支撑性时间点报告。文末“下一步补cost/LRU/Belady”已由同日
> [四策略成本校准](2026-08-03-policy-calibration-lru-arc-v2-belady.md)完成；当前结论以后者
> 和[当前状态](../current-status.md)为准。

## 技术摘要

`arc-lru-window.v2`在同一份canonical calibration访问流上完成两次独立bounded回放，
两次均为clean `02831a5c4eb45b0588a2a0d785e651bfc40ad353`、fallback为0，且
`decision_semantic_sha256`逐字相同：
`ab6d3bed798261d15ae0c0eab545b6dbfd240281bf2939cfcdc6839b5fe45952`。
总体、五阶段和六场景的source-first重算结果也逐字一致。因此，固定输入和当前提交下的
v2逻辑决策可确定复现。

本次没有取得命中收益：v2的普通命中率`59.5304%`、连续前缀命中率`59.4759%`，与旧
`arc-byte-aware.v1` bounded工件完全相同。两版仍有`9,162 / 49,274`次victim选择不同，
说明v2确实改变了内部状态轨迹，只是这份校准负载对这些差异不敏感。

v2两次离线选择区间总计时平均`5.616 s`，相比旧v1单次`52.261 s`下降`89.25%`；P95从
`1,106.94 us`降到平均`131.24 us`。这是同一云端机器上的离线回放诊断，不是vLLM原生
延迟、吞吐或GPU性能。两次运行都没有成本画像，故`native_candidate_eligible=false`。

## 固定范围和指标定义

本报告只回答三个问题：v2能否确定复现、它是否改变旧策略的实际victim轨迹，以及离线
回放器记录的策略选择区间elapsed是否下降。

- 普通命中率：命中prefix token数除以`1,966,080`个eligible prefix tokens；
- 连续前缀命中率：每个请求从token 0开始连续可用的命中token数除以上述分母；
- 离线决策计时：回放器在`select_victims`周围用`perf_counter_ns`记录的选择区间elapsed；
  工件字段历史名为`decision_cpu`，但它不是进程CPU time；
- 语义SHA：排除run ID和决策计时等非语义字段后，对选择结果和状态轨迹形成的稳定摘要；
- source-first重算：从访问流和逐行decision trace重建resident、候选和命中，不采信手写
  evaluation汇总。

本次不是在线学习，也没有启动vLLM或模型推理。Qwen3-4B仅用于冻结tokenizer和KV geometry
身份。

## 两遍回放给出完全一致的逻辑结果

| 指标 | 第1遍 | 第2遍 | 判定 |
|---|---:|---:|---|
| 请求数 / 访问事件数 | 480 / 122,880 | 480 / 122,880 | 一致 |
| 淘汰决策数 | 49,274 | 49,274 | 一致 |
| 普通命中token | 1,170,416 | 1,170,416 | 一致 |
| 普通命中率 | 59.5304% | 59.5304% | 一致 |
| 连续前缀命中token | 1,169,344 | 1,169,344 | 一致 |
| 连续前缀命中率 | 59.4759% | 59.4759% | 一致 |
| fallback | 0 | 0 | 通过 |
| 语义SHA | `ab6d3bed...45952` | `ab6d3bed...45952` | 逐字一致 |
| source overall / phase / scenario | 基准 | 与第1遍逐字一致 | 通过 |
| `semantic_stable` | `false` | `true` | 符合预期 |

第1遍没有提供expected semantic SHA，所以其`semantic_stable=false`只表示“没有外部期望值
可核对”，不表示语义失败。第2遍显式传入第1遍摘要并通过硬校验。

两份完整decision trace的文件SHA分别为`58795adb...57c85`和`27ce74c1...f555`，不应要求
相同：原始行包含每次决策选择区间计时。语义SHA、命中和来源归因才是跨运行确定性门禁。

## v2改变了victim轨迹，但没有改变这份负载的命中结果

旧v1 bounded与v2第1遍逐行对账如下：

| 对账项 | 结果 |
|---|---:|
| 总决策数 | 49,274 |
| event sequence不同 | 0 |
| eligible candidate count不同 | 0 |
| required bytes不同 | 0 |
| fallback reason不同 | 0 |
| candidate window不同 | 9,241（18.75%） |
| selected victim不同 | 9,162（18.59%） |
| 首次victim分叉 | 第17,632次决策 |

尽管约五分之一决策选了不同块，旧v1和v2的overall、五阶段、六场景命中汇总逐字相同。
这证明“内部轨迹已改变”和“当前命中结果没提高”可以同时成立。一个合理推测是该
prefix-chain校准流包含大量等大小、后续价值相同的可替代块，因此不同victim未改变聚合命中；
当前证据没有专用反例trace，不能把这个推测当成已证明根因。

五阶段连续前缀命中率均在两遍v2及旧v1之间一致：

| 阶段 | 连续前缀命中率 |
|---|---:|
| cold start | 57.9549% |
| learn | 61.0921% |
| shift | 58.3130% |
| adapt | 60.4085% |
| recall | 59.6110% |

六场景中conversation最低（`45.0049%`），multi-tenant最高（`72.5879%`）。这些切片适合
后续定位短板，但本轮没有基于它们调参或追加运行。

## 离线决策计时明显下降，但不能外推到原生性能

旧v1只有一次历史运行；v2有两次。下表用两次v2平均值与旧v1单次值作描述性比较：

| 指标 | 旧v1 bounded | v2 bounded平均 | 变化 |
|---|---:|---:|---:|
| 选择区间总计时 | 52.261 s | 5.616 s | -89.25% |
| 单次决策均值 | 1,060.63 us | 113.98 us | -89.25% |
| 决策P50 | 943.06 us | 109.61 us | -88.38% |
| 决策P95 | 1,106.94 us | 131.24 us | -88.14% |
| 决策P99 | 1,398.79 us | 141.81 us | -89.86% |
| 整体回放墙钟 | 155.81 s | 123.19 s | -20.93% |

墙钟降幅使用run manifest原始纳秒值计算：旧v1为`155,805,499,904 ns`，v2两遍分别为
`125,159,451,830 ns`和`121,218,070,511 ns`，平均`123,188,761,170.5 ns`；精确降幅
`20.9342666%`，显示为`20.93%`。不能用表中已四舍五入到两位小数的秒值反向重算。

这与v2把bounded选择扫描量限制到`O(window)`的实现目标一致。不过旧值和新值不是交错、
多轮微基准，仍可能受到机器背景负载和Python运行态影响；只能称为强烈的离线开销信号。
更重要的是，离线选择区间elapsed不等于请求TTFT/E2E，也不能直接换算成vLLM吞吐提升。

## 身份、方法和工件

- 云端worktree：`/root/proj21-arc-v2-02831a5`，detached clean
  `02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
- 实现祖先：`10abfc6`；运行tip还包含状态、资格修复和README收口；
- Linux：`5.15.0-89-generic`，CPython `3.12.13`；
- 机器：12 CPU cores、约90 GB RAM、RTX 4090；本实验没有启动GPU推理；
- 模型revision：`1cfa9a7208912126459214e8b04321603b3df60c`；
- 访问流SHA：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- 访问manifest SHA：`330274b47f3b3773d4de05fd67f49b7dc350e50cc42f7a9fc1fda09f7dd6fba8`；
- trace SHA：`90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- geometry SHA：`ab37759674aba08564e8cf404c63e755c95b14d9fa7f0695c082b31c85c50ae4`；
- 容量：`1,073,479,680 bytes`，即455个`2,359,296-byte`逻辑块；
- 模式：`logical_production_bounded`，策略：`arc-lru-window.v2`，trace role：
  `calibration`；
- 策略源码SHA：`3379210e1f5e17fb01e3dbfb84d2df231382c657ab4dc2f3e54ab84b88807ccf`。

跨版本逐decision比较固定使用旧v1工件根目录
`/root/autodl-tmp/arc-full-vs-bounded-calibration-e1034f0/`：

| 旧v1 bounded输入 | SHA256 |
|---|---|
| `arc-bounded/decision-trace.jsonl` | `2c02bc2bbc35b6668fa325e4cacad2bdf447202fee9a799fe87e207840fbb576` |
| `arc-bounded/run-manifest.json` | `54252ef1c3efcf4fbf8bf8555a7a6e0b17301e5264fdd5d68dbc61ff493d046e` |
| `arc-bounded-evaluation.json` | `9de549caddc2d8d8d2ed06dd6619b8e1d18e6c3d7b1c062242469d6df69cd676` |

云端工件根目录：

```text
/root/autodl-tmp/arc-v2-bounded-calibration-02831a5/
├── r1/decision-trace.jsonl
├── r1/run-manifest.json
├── r1/replay-summary.json
├── r1/evaluation.json
├── r2/decision-trace.jsonl
├── r2/run-manifest.json
├── r2/replay-summary.json
└── r2/evaluation.json
```

关键文件SHA：

| 工件 | 第1遍 | 第2遍 |
|---|---|---|
| decision trace | `58795adb6e735879d5417ac064e588f77712dfce3c178d0515867ea523157c85` | `27ce74c119b96f1e40468ccbc57639a8f76a0958dac8ece72df0a171c5b0f555` |
| run manifest | `14c2bf86e743c693f1e82f7d2a010521e5bb943b58e9e4e35ffaa5a5f3392f33` | `22c8790728b4e311591c2c33619a551ab8cfee851944fe63343936aac889982a` |
| replay summary | `9d9bfe85e3a72373df84c849feb3be1719036bdf55df632201d90978e39c2cf4` | `cfe579ca17c7c4423669b058e61e99154e595d010cb0b520a357de46a89e3417` |
| evaluation | `a3042448cc5e777b6b43837fb72381c38cc9c8ea9ba60319deb325a55ed47c68` | `9ccfb7ddeb08be511124070a7e60b3ae508e58a69d5b4a29eb1cb95b2baac77e` |

执行顺序是：校验access工件、focused contract test、v2回放第1遍、decision validator、以第1遍
语义SHA作为expected运行第2遍、第二次decision validator、分别执行source-first analyze、
最后使用上述固定旧v1 decision/evaluation输入，精确比较overall/by-phase/by-scenario和
逐decision字段。两个replay和两个analyze均返回0，stderr为空。结束时没有活动
`policy_replay`或vLLM进程。

## 限制和停止结论

本轮没有加载raw cost samples或cost profile；也没有运行LRU、Belady、v2 full、heldout、
native snapshot、vLLM A/B、goodput、容量搜索或最终矩阵。因此：

- 可以声明：v2 bounded固定回放确定、fallback为0、来源重算闭合、内部victim轨迹相对
  旧v1改变、离线决策计时出现显著下降信号；
- 不能声明：命中率提高、真实GPU净收益、TTFT/E2E下降、吞吐提高、有效上下文扩大，或
  v2优于LRU/SAVER/Belady；
- 旧v1 bounded相对旧full的`+5.7064 pp`仍是历史跨mode诊断，不能继承为v2成绩。

云盘结束时只剩约`3.9 GB`，而旧full decision trace单份约`9.4 GB`。按预设停止条件保留
全部工件，不删除旧数据、不强行续跑full或更多策略。

## 下一步建议

1. 先准备与当前trace、geometry、commit绑定的raw cost samples并生成cost profile；没有成本
   画像时，任何“净收益”排序都没有资格。
2. 在获得至少约`20 GB`安全余量后，以同一clean commit和同一访问流运行LRU、v2 bounded、
   v2 full诊断和bounded Belady上界；保留相同source-first与语义稳定门禁。
3. 若v2在calibration相对LRU仍没有命中或净节省收益，不进入heldout，先构造能区分历史
   价值的专用反例trace并定位conversation短板。
4. 只有calibration与固定heldout都通过，且native revision/content authority和current-SAVER
   reference snapshot闭合，才讨论显式非默认production adapter和单固定点原生A/B。

立即停止条件保持不变：identity/geometry/trace漂移、fallback非零、语义SHA不稳定、source
重算不闭合、Belady普通命中上界被突破、成本画像不匹配，或把离线结果冒充原生性能。
