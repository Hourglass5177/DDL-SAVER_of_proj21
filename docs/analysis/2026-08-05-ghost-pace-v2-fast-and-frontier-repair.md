# Ghost-PACE v2 Fast No-Go与长上下文Frontier修复审计

> 日期：2026-08-05。本文只记录`ghost-pace.v2`在canonical calibration上的Fast证据、
> 数据/测试缺陷和下一轮靶向修复。逻辑回放与action cost均不是原生GPU、有效上下文、吞吐、
> goodput或访问延迟结论。

## 1. 结论先行

`ghost-pace.v2`把v1相对LRU的额外decision total wall从约`48.684 s`降到`4.979 s`，相对降幅
约`89.77%`，说明反馈编译、整数tier和单扫窗口已经消除了主要Python gross cost瓶颈。但它在
同一canonical calibration上只增加普通命中`13,072` tokens，却让连续prefix命中减少`992`
tokens，逻辑净节省比LRU低`5.039932 s`。因此v2 Fast **No-Go**，不得重复本固定点、进入
Candidate、heldout、原生策略A/B、goodput或容量搜索。

失败不是“在线学习没有活动”，也不是比较器方向写反。根因是prefix-frontier的位置保护尺度：

```python
position_blocks = token_start // token_count
position_protection = max(0, 10 - 2 * position_blocks.bit_length())
```

16 tokens/block时，`token_start >= 256`便使位置保护归零。两个决定连续prefix胜负的热内部块
位于`token_start=1392/1408`，均已有`access_count=8`且处于64候选LRU窗口近最新端，却因
frontier tier为0而被高压力bank当成高可逐出对象。当前高压力先验给prefix-frontier约`0.64`
权重，所以这个尺度错误会压过recency和reuse，主动逐出LRU本来保留的连续prefix内部块。

下一轮唯一瓶颈改为：**修复长上下文内部块的prefix-criticality尺度，同时保留高压力Ghost在线
学习接管，不退化为纯LRU。** 最便宜的候选是把基础位置保护改为跨长上下文缓慢衰减的0–10
对数tier，再由已观测dependent/sharing/completion把总frontier扩到0–15；同时升级scoring/
compiled-state identity，不新增窗口外resident shadow，不读取未来长度，选择仍为
`O(max(64,4*n))`。

## 2. Material Passport与证据边界

- **Origin**：`experiment-agent/run + validate`；action cost固定点和canonical replay各只登记
  一次有效run；没有失败后追加seed、rate、8192或矩阵。
- **Code**：云端独立clean detached clone
  `053cfd1f70a48295546a4e21639045018708f230`；本地证据脚本checkpoint为
  `0b524720bfc7a841ff0a41ccff46769c9424d22a`。
- **Environment**：Ubuntu 22.04.5/Docker、kernel 5.15、Xeon Platinum 8352V宿主，实际
  cgroup为12 CPU quota、90 GiB RAM、0 swap；RTX 4090 24 GiB、driver 595.58.03；数据盘
  XFS；显式项目Conda为Python 3.12.13、torch 2.11.0+cu130、vLLM 0.23.0。
- **Model identity**：Qwen3-4B snapshot revision
  `1cfa9a7208912126459214e8b04321603b3df60c`，config SHA `8ba006f7...f8a`，tokenizer
  config SHA `d5d09f07...101`。
- **Data**：canonical access SHA `422ace7f...a688b`、access manifest SHA
  `330274b4...fba8`、Belady oracle SHA `68b68bac...53fb`；480 requests、`1,966,080`
  eligible prefix tokens、16 tokens/block、455 blocks、`logical_production_bounded`。
- **Artifact root**：`/root/autodl-tmp/ghost-pace-fast-v2-053cfd1`。
- **Operator post-run manifest**：runner遗漏后使用仓库同commit的原子helper补写，共42项；
  `MANIFEST.sha256` SHA为
  `f1e27d8caf3dc56b0cd3af34ce459fb44ce77e21d3e0fd3dc703d23d8b9a7b1a`，临时文件不存在。
- **Claim boundary**：action-cost run只采一个PACE点，不是策略A/B；canonical replay只提供
  固定trace逻辑Fast代理。两者都不能证明原生上下文扩展、吞吐、goodput、物理命中或GPU延迟。

关键工件SHA：

| 工件 | SHA-256 |
|---|---|
| `competition_metrics.json` | `e46dcfab38de13183c6350bddc8bbf2554714c19efd6c4376993dac10650de92` |
| cost samples / identity / provenance / profile | `dec19255...bd1` / `d62089a9...12e8` / `7271c021...7e6` / `1b818750...5ce` |
| LRU decision / run manifest / evaluation | `06331518...253` / `a63c7094...335` / `69727e85...1bb` |
| PACE v2 decision / run manifest / evaluation | `ca4a497b...f9c4` / `e86571e0...233e` / `e479f22b...fd2c` |
| Belady decision / run manifest / evaluation | `0b16f66b...518a` / `e873f327...e460` / `c495ee5b...f397` |
| comparison | `c19dc8abf9dda0ecad7b49317a558ed951bea7fe589f9b4b1cd67501d5572309` |

三份decision/run及三份evaluation/comparison validator均通过，source-first三方重现语义稳定，
fallback为0。这只证明逻辑工件自身闭合，不提高claim层级。

## 3. Action cost刷新

同模型固定diagnostic命令先做5次native/no-APC cold prefill calibration，随后只运行一次PACE
点；480/480请求完成，arrival检查通过，86个external GPU load均prepared/completed，fallback
和解析错误为0。采样得到：

| action | samples | P50 us/block | P95 us/block | 本轮用途 |
|---|---:|---:|---:|---|
| recompute | 5 | `1195.209` | `1251.334` | logical Fast使用P50 |
| CPU load | 10 | `214.344` | `337.344` | logical Fast使用P50 |
| SSD load | 2 | `2434.340` | `4463.360` | 稀疏，不参与本轮主结论 |
| SSD store | 44 | `3317.157` | `7738.622` | 不参与本轮主结论 |

该run的`measurement_valid=true`不等于正确性或性能资格。runner同时记录30个numerical repeat
pairs中有4个不一致（`trace-00033/00129/00241/00337`），并明确其比较范围不是payload
correctness oracle；same-boundary authority不可用。因此本工件只能作为action cost代理。

## 4. Canonical Fast结果

| 策略 | 普通命中 tokens / rate | 连续prefix tokens / rate | select sum / P95 | total wall sum / P95 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| LRU | `1,168,704 / 59.443359%` | `1,168,704 / 59.443359%` | `0.661732 s / 17.150 us` | `67.804430 s / 1.644823 ms` | `+3.841881 s` |
| Ghost-PACE v2 | `1,181,776 / 60.108236%` | `1,167,712 / 59.392904%` | `7.182704 s / 170.100 us` | `72.783548 s / 1.583793 ms` | `-1.198050 s` |
| bounded Belady | `1,191,584 / 60.607096%` | `1,190,448 / 60.549316%` | `2.889932 s / 74.951 us` | `62.940762 s / 1.425010 ms` | `+10.038545 s` |

PACE v2相对LRU：普通命中`+13,072`，连续prefix`-992 / -0.050456 pp`，逻辑净节省
`-5.039932 s`。普通与连续之间多出`14,064`个首断点后的散点命中。total-wall P95反而略低于
LRU，`<=3x`门通过；但连续prefix与净节省两项同时失败，所以结论不受“允许1–3倍决策变慢”
偏好影响。

阶段切片中，PACE相对LRU连续prefix在`shift`为`-2,272` tokens；场景切片在RAG和
multi-tenant分别为`-960/-1,312`。请求级只有9个请求连续prefix更好、2个更差、469个相同；
普通命中20个更好、2个更差，18个请求产生首断点后的散点收益。收益稀疏且没有转化为主指标。

## 5. 两个决定性错误victim

只读重建定位到两个连续prefix损失请求：

| 请求 | phase/scenario | LRU首miss | PACE首miss | PACE连续差 | 最终错误victim |
|---|---|---:|---:|---:|---|
| `trace-00202` | shift / RAG | `2720` | `1408` | `-1312` | token `1408`，event `51424` |
| `trace-00266` | shift / multi-tenant | `2704` | `1392` | `-1312` | token `1392`，event `67808` |

两块在错误逐出前均被访问8次，最后访问分别为step `51032/67415`，位于64候选窗口近最新的
第`63/62`位；PACE评分均约`0.7333`。selection实现选择最大evictability tier，生产与replay
方向一致，公式也确实把较高frontier tier解释为较强保护；不存在max/min符号反转。真正错误是
上述位置tier在256 tokens后归零，让高压力prefix专家错误地把长上下文内部块视为无frontier
价值。

## 6. 数据、基准和测试缺陷登记

| ID | 发现 | 严重度/风险 | 处理 |
|---|---|---|---|
| D75 | 第一次证据检查选择了未界定的嵌套trace/output SHA结构，打印超大对象并被工具截断 | 中；污染审计上下文，难以确认实际查看范围 | 以后先列keys，再只投影标量；该输出不作证据 |
| D76 | action cost首次命令假定镜像存在`/usr/bin/time`，被`taskset`在runner启动前拒绝 | 低；无模型/GPU/样本启动，但若只看外层命令易误记为run | 明确登记为invalid pre-run；只删除非必要wrapper后执行一次有效命令 |
| D77 | non-connectivity固定diagnostic路径没有生成顶层`MANIFEST.sha256` | 高；Release式工件完整性无法自动闭合 | 本run已补42项operator post-run manifest（SHA `f1e27d8...a7b1a`）；runner后续应统一所有退出路径 |
| D78 | point结果的`owned_server_shutdown=null`，但runner已终止server且现场无进程/GPU占用 | 中；进程归属/清理字段与实际状态不闭合 | 现场只读核对作为补充；runner应对成功、失败和无server路径写显式布尔/原因 |
| D79 | 第二次证据检查又选择了巨大嵌套映射，输出再次被截断 | 中；说明“bounded inspection”缺少机器可执行上限 | 后续证据脚本必须显式白名单字段和最大行数，禁止打印任意nested map |
| D80 | 30个numerical repeat pairs有4个不一致，且当前scope不是payload correctness oracle | 高；action cost点不能支持代表性输出正确或native claim | 保留原结果与request IDs；在原生A/B前必须使用same-boundary reference另行闭合 |
| D81 | 固定diagnostic runner没有把顶层原始launcher argv自动写入工件；只有解析配置、嵌套命令和SSH transcript | 高；最低provenance门需人工补充，容易丢失wrapper/env/affinity | 本run在operator provenance声明限制；runner后续应原样保存argv/env allowlist |
| D82 | 现有PACE测试只比较token 0与2048/4096，并断言body被逐出；它实际固化了“256 tokens后位置保护归零”的错误 | 高；长上下文连续prefix回归无法被Fast单测发现 | 下一版新增长上下文tier、热内部块排序、生产/replay同victim和continuous目标测试 |
| D83 | replay的65,536项有界history截断后，history-miss候选回退`token_start=0`却未传`position_known=false` | 高；未知位置可伪装成最前缀，v3更强位置tier会放大错误保护 | 本次在候选/编译链显式传递availability，并以小history截断测试fail closed |
| D84 | `current-status`把“状态/选择复杂度”统写为`O(window)`，与合同允许64k有界key摘要和512项Ghost的事实冲突 | 中；可能误判合法有界历史，或反向掩盖窗口外victim读取 | 改为选择/临时空间`O(window)`；持久历史必须有硬上限且不得用于扩窗或full-resident扫描 |
| D85 | 首版v3实现把位置基础tier抬到15后令相邻prefix块同时饱和；原相邻单/多group测试会逐出更早块，Coder却插入31个中间块使测试转绿 | 高；通过弱化fixture掩盖连续prefix正确性回归 | 主审在性能运行前拦截；恢复原fixture，改用保留证据headroom的`max(0,10-bit_length)`并交Luna-max独立复核 |
| D86 | 历史`pace_source_pair_20260804.py`导入当前`GhostPACEPolicy`，v3后仍会输出名为`v1v2`的benchmark contract | 高；可能把v3样本错标成历史配对并污染数值证据 | 脚本新增policy-id fail closed；v3不得复用该历史命令，另建身份明确的固定source检查 |

D77/D78/D81是runner/provenance缺陷，D80是正确性证据缺口，D82/D83是策略测试/回放缺陷；
均不得被策略命中收益掩盖。本轮不扩大修改到数据面，只记录并把直接策略缺陷纳入修复。

## 7. Frontier修复书面Go

当前只授权一个候选：`ghost-pace.v3`长上下文frontier尺度修复。

- **假设**：让已知位置基础保护改为
  `max(0, 10 - (token_start // token_count).bit_length())`，可避免高压力bank
  淘汰热内部块，把v2的散点普通命中转化为连续prefix命中；Ghost、fast/slow压力记忆和三专家
  自适应仍保留。
- **允许修改**：`pace_learner.py`共享评分primitive、生产/replay adapter的版本身份、直接合同
  和聚焦测试。不得改SSD、payload、allocator、ref、promotion、异步数据面。
- **合同**：原`max(64,4*n)`物理LRU窗口，常见`n=1`单扫，时间/临时空间`O(window)`；只使用
  已观测`token_start/token_count/reuse/recency`及已有事务feedback；不读取未来request length、
  phase/scenario或窗口外逐对象resident状态。
- **身份**：评分语义变化必须同时升级scoring contract和compiled-state contract，旧compiled
  snapshot不得被新代码接受。
- **最便宜证伪**：先用纯函数、生产engine和logical replay聚焦测试证明token 1392/1408仍有
  非零保护，且高压力下“高复用近最新内部块”不输给“低复用更旧尾块”；再做一次固定source
  counterfactual/复杂度检查。未通过则不跑canonical。
- **固定测量点**：新clean commit先刷新一次同Qwen3-4B/480×4096/1 RPS单PACE action cost，
  再使用同access、455 blocks、bounded、LRU baseline、Belady只作oracle登记一次canonical
  calibration Fast；不得追加seed/rate/8192。单PACE cost点不是策略A/B。
- **主要指标**：连续prefix hit tokens/rate；候选必须至少比LRU高`+0.25 pp`。
- **共同硬门**：逻辑`net_prefix_saved`严格高LRU；decision total-wall P95不超过LRU`3x`；
  fallback 0、source semantics、identity、capacity和mode闭合。
- **停止条件**：任何一门失败立即No-Go；不得repeat、heldout、native A/B、goodput或容量搜索。
  只有连续prefix和净节省同时严格提高，才可进入Candidate。

这一步是对在线学习输入信号的靶向修复，不是把策略改回LRU。若修复后仍只有普通散点命中或
收益小于门槛，下一瓶颈将转为Ghost反馈的连续prefix价值加权，而不是复活ARC隐藏状态、full
resident扫描或添加更多实验点。

## 8. v3源码checkpoint与聚焦验证

实现checkpoint为`105d0a9e28b712614a72badf1519c7135934694f`。当前producer升级为
`ghost-pace.v3`，scoring contract为`pace.feedback-compiled-prefix-frontier-tier.v4`，
compiled-state contract为`pace.compiled-pressure-bank-candidate-tier.v2`；v1/v2 factory与
source reproducer均fail closed。逻辑history被有界淘汰后显式传递`position_known=false`，不再
让数值占位0获得头部保护。历史v1/v2 source-pair脚本也拒绝在v3身份下进入warmup或采样。

主审没有接受Sol-high首版“15-bit基础tier + 拉开测试fixture”的绿灯：它会使相邻prefix块在
叠加completion/dependent证据后同时饱和，原测试实际逐出更早块。最终恢复原相邻单group和
多group fixture，改用`max(0,10-bit_length)`；token start `0/256/1408/4096`的纯位置tier固定为
`10/5/3/1`，既修复1408内部块保护归零，又给生产dependent/sharing/completion留出headroom。

Luna-max tester在最终diff上按完整冻结命令各执行一次：

```text
compileall: exit 0; wall 4.14 s
pytest: 10 passed in 11.56 s; outer wall 16.59 s; exit 0
historical source-pair script syntax compile: exit 0; wall 1.84 s
git diff --check: exit 0
```

10个节点覆盖原相邻单/多group策略合同、compiled hot path事务、request frontier一次编译和
增量刷新、replay隔离、pending digest、长上下文tier、生产/replay同victim、history截断未知位置
以及v1/v2历史身份拒绝。source+experiments补丁SHA为
`11e5134a7ab74488a69f585552cb5d723e6b02f3d74af18bd728e1ba305c6484`；含直接测试的聚焦补丁
SHA为`e03cc53b60905c11ff0cba567233add10e05fa05eb6d0f654f1f109a2ef48846`。

这些证据只证明源码合同和目标反例闭合，不证明命中、上下文、吞吐或决策开销改善。下一合法
动作仍是新clean云端commit的最小source检查、一次单PACE action cost刷新和一次canonical Fast。
