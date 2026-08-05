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

## 合同适配结论

- LHD/SAECache生存排序器已由唯一Signal否决；相关生存概率实现只保留为analysis证据，不接生产。
- LRB/3L-Cache的未来next-use只用于独立Signal Audit；在线policy只接收既有安全access与terminal
  feedback。
- window-local bounded SIEVE唯一控制在99.66%的决策仍选LRU头，连续prefix与高压力增益均为0；
  visited/hand及S3-FIFO queue组件已停止，不再塞进64块LRU窗口。
- 下一条独立路线只借鉴TinyLFU的incoming-victim admission：生产接口核实表明SAVER可在调用上游
  `prepare_store`前过滤incoming，但vLLM `CachePolicy`本身没有admission方法，当前逻辑回放合同也
  明确不支持W-TinyLFU。故必须先显式扩展自己的analysis合同，不冒充标准W-TinyLFU。
- LeCaR证明“资源越受限，自适应相对收益可能越大”值得保留，但v1-v12已经证伪两套完整proposal
  的共线混合；本轮只把regret思想下沉到稳定特征权重，不复活LRU/LFU专家轮转。
- learning-augmented caching的稳健fallback用于约束低压LRU保险；论文的next-use advice在本项目
  只能作analysis-only oracle，不能伪装为在线可见特征。
- RadixAttention说明prefix结构必须直接进入价值目标，但本项目不改vLLM radix/hash、ref或allocator；
  只采用“首缺口前连续物理复用”口径，不照搬树级eviction。
- fixed-share/负熵更新下一步只作用于两个稳定动作`admit incoming`与`keep victim`；64个瞬时候选
  不能当作稳定bandit arms。被淘汰victim和被拒incoming分别进入有界Ghost，只有真实first-break
  recall才能对原动作记loss。
- `first-break`只作配额的延迟Ghost纠错；主要密集反馈来自已闭合请求的连续prefix命中密度，
  尚未返回的反馈保持未知并按右删失处理。

## 本地文件SHA-256

下载后由`sha256sum papers/*.pdf`记录。SHA只绑定本地研究副本，不表示论文结论已被项目验证。

<!-- POLICY_PAPER_SHA256_START -->
```text
25427cb6e666849f617294371da11d61477e5926e942424f2eb2a5e68e5c2981  3l-cache.pdf
0f2317fdd858aaa2d9c7f7a34f8420882593693bc353f9a2caf9c1078f94b284  delayed-online-learning.pdf
143374312a88cd273edd84388716753d672edea9d14a05568e5280a140fa2484  fixed-share.pdf
e0e33540bdadc221c9418798e1251070c83e071804c9bbb57385d14048645db5  learning-augmented-caching.pdf
1973ea559c51e213d4d00edcf8ee408215523965ac6d1fb6472ee56795490998  lecar.pdf
71cd23566fa5859d98050121a56bade0f54a72476079637e60f3526b73730e0e  lhd.pdf
dca4c4a5b9670f31a8bd04f558e990c720c282e7262cff37c870b8fba493d9d9  lrb.pdf
56e4419d9709aca891aec97b8630c4f2b53de089eac32270eb52679baf795e0e  s3-fifo.pdf
42abe1458dd0fc4d62f13c1d8bcda5eeafbe4ee0941ba3ff08b8dc6f55bff3d0  saecache.pdf
161e0a0123a89cd8a57d68734ae704680b0e577fee41e1e7e1029c37a9d99b57  sglang-radixattention.pdf
6192e388ad6f9319193d38e2ae7ee65cbbaed6b094ea9a24930d32ed185c65ab  sieve.pdf
7358c2ad100899c566158fabf0076065309d0dba3fc7265a5b8a38cdf2ecba60  tinylfu.pdf
```
<!-- POLICY_PAPER_SHA256_END -->
