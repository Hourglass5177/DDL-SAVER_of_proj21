# 策略改革论文索引

本目录服务于Ghost-PACE v1-v12之后的结构改革。论文PDF只下载到本地被忽略的`papers/`目录；
Git只保存来源、用途、许可状态和下载文件SHA，不复制第三方代码。若来源未明确授权再分发，PDF只作
本地研究材料。

| 本地文件 | 原始来源 | 本轮用途 | 许可/保存方式 |
|---|---|---|---|
| `lhd.pdf` | [LHD / NSDI 2018](https://www.usenix.org/conference/nsdi18/presentation/beckmann) | 条件生存概率与value-density | USENIX公开论文；PDF仅本地 |
| `lrb.pdf` | [LRB / NSDI 2020](https://www.usenix.org/conference/nsdi20/presentation/song) | relaxed target、密集延迟标签、有限特征 | USENIX公开论文；PDF仅本地 |
| `3l-cache.pdf` | [3L-Cache / FAST 2025](https://www.usenix.org/conference/fast25/presentation/zhou-wenbin) | 过滤训练样本、降低预测与训练频率 | USENIX公开论文；PDF仅本地 |
| `saecache.pdf` | [SAECache / arXiv 2605.18825](https://arxiv.org/abs/2605.18825) | prefix生存、在线时间分布与权重适应 | 预印本；PDF仅本地，不把结论当同行评审定论 |
| `s3-fifo.pdf` | [S3-FIFO / SOSP 2023](https://doi.org/10.1145/3600006.3613147) | one-hit pollution与quick demotion | 论文标注CC BY 4.0；本轮仍只本地保存 |
| `sieve.pdf` | [SIEVE / NSDI 2024](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo) | lazy promotion、scan resistance | USENIX公开论文；PDF仅本地 |
| `tinylfu.pdf` | [TinyLFU / arXiv 1512.00727](https://arxiv.org/abs/1512.00727) | 低成本历史频度与admission | 作者公开预印本；PDF仅本地 |
| `lecar.pdf` | [LeCaR / HotStorage 2018](https://www.usenix.org/conference/hotstorage18/presentation/vietri) | regret minimization、受限资源下自适应 | USENIX公开论文；PDF仅本地 |
| `learning-augmented-caching.pdf` | [Competitive Caching with ML Advice / ICML 2018](https://proceedings.mlr.press/v80/lykouris18a.html) | 不可靠预测下的稳健fallback | PMLR公开论文；PDF仅本地 |
| `sglang-radixattention.pdf` | [SGLang / arXiv 2312.07104](https://arxiv.org/abs/2312.07104) | prefix结构、连续复用与吞吐目标 | 作者公开预印本；PDF仅本地 |
| `delayed-online-learning.pdf` | [Joulani et al. / ICML 2013](https://proceedings.mlr.press/v28/joulani13.html) | origin feedback归属与延迟反馈 | PMLR公开论文；PDF仅本地 |
| `fixed-share.pdf` | [Herbster & Warmuth / 1998](https://doi.org/10.1023/A:1007424614876) | fixed-share概念漂移恢复 | 作者公开PDF；PDF仅本地 |
| `kvcache-cache-in-the-wild.pdf` | [KVCache Cache in the Wild / USENIX ATC 2025](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) | 真实workload复用差异、head offset与空间局部性 | USENIX公开论文；PDF仅本地 |
| `preble.pdf` | [Preble / ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc342f48de8264779952fac378f96dc-Abstract-Conference.html) | 全局radix共享收益与prefix级eviction cost | ICLR公开论文；PDF仅本地 |

## 合同适配结论

- LHD/SAECache生存排序器已由唯一Signal否决；相关生存概率实现只保留为analysis证据，不接生产。
- LRB/3L-Cache的未来next-use只用于独立Signal Audit；在线policy只接收既有安全access与terminal
  feedback。
- window-local bounded SIEVE唯一控制在99.66%的决策仍选LRU头，连续prefix与高压力增益均为0；
  visited/hand及S3-FIFO queue组件已停止，不再塞进64块LRU窗口。
- TinyLFU的incoming-victim admission已在独立analysis合同中完成唯一滚动固定点。生产接口仍证明
  SAVER可在调用上游`prepare_store`前过滤incoming，但当前候选连续prefix整体`-1.336263 pp`、
  高压力和五类场景退化，故不接生产，也不把该失败实现称为W-TinyLFU或继续调频度窗口。
- LeCaR证明“资源越受限，自适应相对收益可能越大”值得保留，但v1-v12已经证伪两套完整proposal
  的共线混合；本轮只把regret思想下沉到稳定特征权重，不复活LRU/LFU专家轮转。
- learning-augmented caching的稳健fallback用于约束低压LRU保险；论文的next-use advice在本项目
  只能作analysis-only oracle，不能伪装为在线可见特征。
- RadixAttention说明prefix结构必须直接进入价值目标，但本项目不改vLLM radix/hash、ref或allocator；
  只采用“首缺口前连续物理复用”口径，不照搬树级eviction。
- KVCache Cache in the Wild说明复用概率、prefix头部位置和空间局部性在资源受限时具有价值，但其
  workload/request类别不在DDL-SAVER安全policy输入内，静态offset又已被历史混淆审计否决；本轮只
  继承“直接验证已闭合prefix结构，而不是把普通hit当收益”的测量启发。
- Preble使用全局radix、跨实例调度和request-sharing rate估算共享prefix重算成本；DDL-SAVER既没有
  全局请求队列，也禁止窗口外resident扫描，因此不能照搬。可安全审计的最小交集仅是：在当前最多
  64个LRU候选的诱导子图内，比较内部prefix头与其已知后代叶块。
- [KVFlow](https://arxiv.org/abs/2507.07400)依赖已知Agent Step Graph，[PBKV](https://arxiv.org/abs/2605.06472)
  又结合目标workflow当前上下文预测未来数步；二者说明workflow级预测可能带来显著KV收益，但这些
  输入不在当前安全policy合同内，不能从trace metadata或未来队列偷取。
- [SHiP](https://istc-cc.cmu.edu/publications/papers/2011/SHiP.pdf)的低成本signature复用预测可借鉴
  “稳定类别上在线学习”这一思想。旧canonical上的content/anchor/父链静态signature缺乏增益；
  新`policy-workload.v1`证明已完成请求链的生存热度在高headroom负载上可行动，但只有历史Ghost
  recall证据达到门槛才应取得接管权，不能继续堆content hash特征或引入未来类别。
- fixed-share/负熵更新已作用于两个稳定动作`admit incoming`与`keep victim`；64个瞬时候选没有被
  当作bandit arms。实际51,023次容量冲突只有34次可归因Ghost反馈、47,483次censor，最终权重
  95.10%偏向admit，说明单块first-break责任不足以支撑这条准入路线。
- `first-break`继续只能作延迟Ghost纠错，不能把unknown或scatter改成奖励来“补密度”。旧canonical
  的64窗口局部后代叶Signal虽触发48,340次动作，连续prefix仍只`+112 / +0.005697 pp`，说明父链
  拓扑本身不是充分预测器。后续8点suite采用“已闭合链生存热度 + 事务Ghost recall接管证据”，
  相对LRU连续prefix增加`10.387555 pp`且无负点，现为Candidate Go；该结果仍需heldout或原生验证。

## 本地文件SHA-256

下载后由`sha256sum papers/*.pdf`记录。SHA只绑定本地研究副本，不表示论文结论已被项目验证。

<!-- POLICY_PAPER_SHA256_START -->
```text
25427cb6e666849f617294371da11d61477e5926e942424f2eb2a5e68e5c2981  3l-cache.pdf
0f2317fdd858aaa2d9c7f7a34f8420882593693bc353f9a2caf9c1078f94b284  delayed-online-learning.pdf
143374312a88cd273edd84388716753d672edea9d14a05568e5280a140fa2484  fixed-share.pdf
4c4e923bcc94006b316be64c9def8efffdf771786484e99ba1b820a46dd41bbf  kvcache-cache-in-the-wild.pdf
e0e33540bdadc221c9418798e1251070c83e071804c9bbb57385d14048645db5  learning-augmented-caching.pdf
1973ea559c51e213d4d00edcf8ee408215523965ac6d1fb6472ee56795490998  lecar.pdf
71cd23566fa5859d98050121a56bade0f54a72476079637e60f3526b73730e0e  lhd.pdf
dca4c4a5b9670f31a8bd04f558e990c720c282e7262cff37c870b8fba493d9d9  lrb.pdf
44114cf18e9e33e52fdc7c45c69dbbac8ddd69ae3cabefcd3b366d5660e39750  preble.pdf
56e4419d9709aca891aec97b8630c4f2b53de089eac32270eb52679baf795e0e  s3-fifo.pdf
42abe1458dd0fc4d62f13c1d8bcda5eeafbe4ee0941ba3ff08b8dc6f55bff3d0  saecache.pdf
161e0a0123a89cd8a57d68734ae704680b0e577fee41e1e7e1029c37a9d99b57  sglang-radixattention.pdf
6192e388ad6f9319193d38e2ae7ee65cbbaed6b094ea9a24930d32ed185c65ab  sieve.pdf
7358c2ad100899c566158fabf0076065309d0dba3fc7265a5b8a38cdf2ecba60  tinylfu.pdf
```
<!-- POLICY_PAPER_SHA256_END -->
