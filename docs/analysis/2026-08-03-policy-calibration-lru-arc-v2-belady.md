# LRU、ARC-LRU v2与Belady校准对比

## 一句话结论

在同一份Qwen3-4B prefix-chain校准访问流和455块容量下，`arc-lru-window.v2` bounded
（有界64候选）只比LRU多命中`1,712`个普通prefix tokens、`640`个连续可用prefix tokens，
提升分别只有`+0.0871`和`+0.0326`个百分点；其策略选择区间累计耗时却比LRU多
`4.8325 s`。按同一原生成本画像估算，v2 bounded的净节省为`66.9352 s`，LRU为
`71.7281 s`，v2低`4.7929 s`（`-6.682%`）。因此当前候选在calibration成本门禁即为
**No-Go**，不进入heldout或原生vLLM A/B。

这不是“原生策略跑慢了”的结论：本轮只有逻辑策略回放和原生动作成本采样，没有让四种策略
驱动真实vLLM服务。它回答的是“同一访问序列如果交给这些淘汰规则，会留下什么、命中多少、
策略本身计算多久，以及按实测动作单价粗算是否值得继续”。

## 固定身份和范围

- 实验代码：detached clean
  `02831a5c4eb45b0588a2a0d785e651bfc40ad353`；
- 访问流SHA：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- access manifest SHA：`330274b47f3b3773d4de05fd67f49b7dc350e50cc42f7a9fc1fda09f7dd6fba8`；
- trace SHA：`90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- geometry SHA：`ab37759674aba08564e8cf404c63e755c95b14d9fa7f0695c082b31c85c50ae4`；
- Qwen3-4B revision：`1cfa9a7208912126459214e8b04321603b3df60c`；
- 480个请求、122,880个访问事件、`1,966,080`个eligible prefix tokens；
- 每块16 tokens、`2,359,296 bytes`，容量`1,073,479,680 bytes`即455块；
- bounded候选窗口为全局LRU最旧的64块；full每次查看全部455个resident块；
- LRU、v2 bounded、bounded Belady为`logical_production_bounded` calibration；
  v2 full为`logical_full_resident` diagnostic，只作跨模式消融。

四组均运行两遍，第二遍用第一遍语义SHA作硬约束。各组两遍语义SHA一致、fallback均为0，
随后由canonical access和decision trace重新计算命中，不采信手写汇总。

## 原生成本画像

本轮先在同一台RTX 4090云主机、同一Qwen3-4B revision上运行独立的低压力原生动作校准。
成本工件来自真实runner/vLLM事件，不是手填数字：

| 动作 | 样本数 | P50 | P95 | 单位 |
|---|---:|---:|---:|---|
| 冷重算一个块 | 5 | 1,203.51 us | 1,365.91 us | 物理逻辑块 |
| CPU→GPU加载一个块 | 9 | 214.33 us | 266.16 us | 物理逻辑块 |
| SSD读取一个块 | 2 | 1,838.98 us | 2,125.52 us | 物理逻辑块 |
| SSD写入一个块 | 89 | 2,965.28 us | 7,414.76 us | 物理逻辑块 |

成本profile SHA为
`f24450220054d26ed7dc18da601a459efc969e278835ec5021b62959b655ecf3`，raw samples SHA为
`91ae76f4cb52ad364828af96521829af81b5d73b7c45e711b1fd79116de9f716`，来源清单SHA为
`98b1ff03b8d5deca55efbe7c5087f579484f2c8ffdac471726a15875f03d9e35`。profile合同校验通过。

当前`net_prefix_saved`（连续前缀净节省）只使用冷重算P50、CPU→GPU P50和策略选择区间
elapsed：

```text
连续命中tokens × (每token冷重算成本 - 每token CPU→GPU成本) - 策略选择区间累计耗时
```

SSD读取/写入样本保留在profile中，但不进入这个公式。特别是SSD读取只有2个样本，不能用本轮
证明稳定SSD时延。工件历史字段名为`decision_cpu_ns`，实际由`perf_counter_ns`包围
`select_victims`所得，是墙钟elapsed，不是进程CPU time。

## 四组结果

| 策略 | 普通命中率 | 连续前缀命中率 | 决策数 | 选择累计耗时 | 选择P95 | 估算净节省 |
|---|---:|---:|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 49,381 | 0.5256 s | 14.03 us | 71.7281 s |
| ARC-LRU v2 bounded（64） | 59.5304% | 59.4759% | 49,274 | 5.3581 s | 137.55 us | 66.9352 s |
| ARC-LRU v2 full（455，诊断） | 57.1257% | 53.7695% | 52,229 | 64.3578 s | 1,336.46 us | 0.9994 s |
| Belady bounded（oracle；普通命中上界） | 60.6071% | 60.5493% | 47,951 | 2.6559 s | 68.07 us | 70.9421 s |

### v2 bounded对LRU

- 普通命中多`1,712 tokens`，即`+0.0871`个百分点；
- 连续前缀命中多`640 tokens`，即`+0.0326`个百分点；
- 决策少107次，但选择区间累计多`4.8325 s`；
- 估算净节省少`4.7929 s`，相对LRU为`-6.682%`。

增益只出现在少数切片：continuous指标只有cold-start `+0.1628 pp`和agent
`+0.1953 pp`出现正差，其他三个阶段和五个场景均为0；普通命中另在shift、recall及
multi-tenant出现很小正差。conversation、code-scan、cold-hot migration和RAG没有改善。

这说明v2确实略微改变了缓存内容，但收益太稀疏，完全覆盖不了当前Python策略实现的额外计算。
合同要求候选相对LRU的连续前缀命中和净节省都严格大于0；前者勉强通过，后者明确失败。

### bounded对full

bounded相对full：

- 普通命中多`47,280 tokens`，即`+2.4048`个百分点；
- 连续前缀命中多`112,192 tokens`，即`+5.7064`个百分点；
- 少2,955次淘汰决策；
- 选择区间累计少约`59.000 s`。

source-first窗口分析显示，两组从`event_seq=2657`开始分叉；48,746个共同决策事件中，
48,195个（`98.87%`）选择了不同victim。bounded所有49,274次决策都把候选截断为64块，
full所有52,229次决策都查看455块。这说明窗口不是小扰动，而是同时改变复杂度和后续ARC状态
轨迹。五阶段、六场景的连续前缀命中均由bounded胜出，其中conversation提升最大
`+11.0938 pp`，cold-hot migration为`+7.4609 pp`。

本次prefix-chain跨模式诊断说明“全局LRU新近性过滤”在该trace中有效。让ARC历史状态在
全部resident上长期主导，与更慢的选择和更多过期历史保护现象一致；当前证据不能外推到一般
工作负载或原生系统。full仍只作跨模式诊断；窗口比较合同固定
`cost_available=false`、`native_claim_eligible=false`，不能把上述消融冒充正式性能资格。

### Belady告诉了我们什么

bounded Belady能看见未来访问，是不可部署的oracle；只有其普通命中可作为当前合同的上界：

- 相对v2 bounded，普通命中仍多`21,168 tokens`（`+1.0767 pp`）；
- 相对v2 bounded，连续前缀命中观测多`21,104 tokens`（`+1.0734 pp`），但这不是硬上界；
- v2连续命中距离Belady普通命中上界还有`22,240 tokens`（`1.1312 pp`）。

这说明64候选窗口内的普通命中仍有`1.1312 pp`上界差，但不能直接照搬Belady，因为它使用
未来信息。continuous的`1.0734 pp`只能作为同trace诊断差。Belady的估算净节省也略低于
LRU；这不否定其普通命中上界作用，只说明当前离线实现的决策开销会吃掉额外命中收益。

## 工件与可复核性

云端工件根目录：

```text
/root/autodl-tmp/arc-policy-calibration-02831a5/
├── cost-native/                 # 原生动作事件和runner结果，保留
├── cost-profile/                # raw samples、来源、身份和profile，保留
├── replay/                      # run manifest、summary、evaluation和日志，保留
└── window-comparison/           # source-first窗口报告，保留
```

关键评估SHA：

| 工件 | SHA256 |
|---|---|
| LRU r2 evaluation | `1b6c194492fdc8f54596421615d50eb34ed69ec41b9621a74fc0e33ed49e3863` |
| v2 bounded r2 evaluation | `1352d60cafaec185a16129b5c75e8951635a6c38e34248db7457a3288333bf11` |
| v2 full r2 evaluation | `b9e0b5f4c27c6b1d60eaab2361ea24f59894be87bb0ea7b2a5d9e7938f438ce8` |
| bounded Belady r2 evaluation | `a075dc22f6751c4b561c1e1c3aca0f050548b79ff42c969d37e7a16eb7430a84` |
| window analysis | `0c9261130ab8bc0c525b3a9f16a1ec2521cfecce9091c5f2f221f750ccda0b32` |
| window comparison summary | `43c9ee43861376c34bdfc78d841a963648bc42a92a52e0c717a3c70d54fc3bec` |

窗口两文件分别通过`window-analysis`和`window-comparison`合同validator。四组r2的decision、
run和evaluation在清理前均已通过对应validator；每组r1/r2语义SHA一致。

独立tester对清理后复制出的精简工件复核为`NO-BLOCK`：1份cost profile、9份run manifest、
5份evaluation及两份窗口报告共17/17合同校验通过；105条成本样本的计数/SHA/profile重聚合、
四组净节省公式和窗口对齐均独立闭合。精简副本有意不含已删除的decision trace，也未复制
canonical access/oracle，因此不能在本地再次做逐行source-first；该部分以云端清理前已经
通过的validator、窗口报告及保留的SHA为证，不能误写成本地重新执行了一次source-first。

## 空间清理

在窗口source-first报告和文件SHA闭合后，精确删除了五份可再生的逐decision JSONL：LRU r2、
v2 bounded r2、v2 full r2、bounded Belady r2和额外的bounded diagnostic，共
`13,953,517,443 bytes`；另删除已由成本身份和来源清单绑定的临时4096-token低压力trace
`15,568,709 bytes`。这些大文件不可直接恢复，但其内容可由保留的canonical access、oracle、
run manifest和固定代码重新生成，原文件SHA仍保存在evaluation/window report中。

没有删除canonical access/oracle、原生raw成本事件、cost samples/profile/provenance、
run manifest、evaluation、窗口报告或driver日志。工件根目录从约`14 GB`降至`46 MB`，
`/root/autodl-tmp`可用空间从约`28 GB`升至`41 GB`。结束时没有活动policy replay、vLLM或
GPU计算进程。

## 停止结论和下一步

本轮可以声明：四组逻辑回放确定、来源重算闭合；本次prefix-chain跨模式诊断中，bounded
的命中和选择elapsed均优于full；v2 bounded命中略高于LRU，但在当前成本模型下净节省低于
LRU；Belady普通命中上界仍高`1.1312 pp`，其continuous差只作诊断，不能称为理论上界。

本轮不能声明：真实GPU净收益、TTFT/E2E下降、吞吐提高、有效上下文扩大、SSD稳定时延，或
SAVER在线Ghost+FTRL优于任何策略。本轮没有current-SAVER native reference snapshot，故
没有把SAVER加入离线四方表，也没有运行heldout、原生策略A/B、goodput、容量搜索或最终矩阵。

按预锁定停止条件，当前v2 bounded路线在calibration停止，不为它追加seed/rate、heldout或
原生A/B。下一项性能工作应回到“在64候选窗口内用更便宜、更能预测未来复用的在线分数”这一
结构问题；新候选必须先在同一calibration上同时超过LRU的连续前缀命中和估算净节省，才有
资格进入固定heldout。未经新的明确Go，当前唯一任务恢复为冻结证据并等待指令。
