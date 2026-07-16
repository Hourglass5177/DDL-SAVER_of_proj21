# SSD 热路径、工作集边界与固定负载诊断

日期：2026-07-16

分支：`gzy`

代码提交：`c929310`、`bdd5851`、`cb5c30e`
环境：原生 Linux，RTX 4090 24 GiB，约 12 个 cgroup CPU，90 GiB cgroup 内存，XFS SSD，vLLM 0.23.0，LMCache 0.4.7，Qwen3-4B

## 1. 结论

1. 单卡主数据面功能门禁稳定：`restart`与`run`两种SSD语义均完成exact三级恢复，MLT `auto`实际生效，物理external-hit、SSD读写和run ID门禁均通过。
2. SSD指标已升级到schema 3，可区分排队、快照、校验/编码、写入、同步、发布、索引和CPU提交阶段；正式性能默认使用`run`，跨服务持久化与corruption仍使用`restart`。
3. 有效工作集旧测试存在reference与recovery缓存边界不一致的问题。修正为每个前缀先冷请求、立即构造真实APC reference，再执行全工作集恢复；当前单点只能证明SAVER至少物理复用`12717` tokens，不能证明最大容量或扩展倍数。
4. 固定2 RPS诊断中SAVER未达到相对LMCache-cpu不劣于5%的目标。SAVER请求吞吐为`1.391 RPS`，LMCache-cpu为`1.946 RPS`，差约28.5%；这是一轮诊断，不是正式性能结论。
5. 当前主要性能问题是SSD全量预写、checksum/编码成本和队列等待，而不是`fsync`。策略对所有admitted store都请求SSD backing，固定负载中发布1855块、回压跳过1795块，最终只恢复463块。

因此，数据正确性合同可以继续支撑策略开发，但性能优化尚未完成。下一阶段应先减少低价值SSD backing并保留demote-before-drop正确性，再做固定负载复验；未达到短中上下文不劣于目标前，不开展完整RPS矩阵或消融。

## 2. 本轮代码整改

| 提交 | 内容 |
|---|---|
| `b6eccb9` | 区分`run`/`restart`持久化语义；批量SQLite事务、访问时间缓冲、读写独立回压、待写字节上限和资源型fail-open |
| `c929310` | metrics schema 3完整进入single result、metrics report和四项指标报告 |
| `bdd5851` | 有效工作集逐请求建立真实GPU APC reference，并要求reference/recovery缓存边界一致 |
| `cb5c30e` | 边界探索成功点计入确认次数，避免`confirmations=1`仍重复执行 |

完整本地和云端单元回归均为`285 passed`。

## 3. 功能与持久化语义

相同Qwen3-4B、GPU预算0.4、CPU池256 MiB、SSD池2 GiB的三级压力诊断结果如下：

| 模式 | exact | MLT effective | demote | promote | external tokens | 判定 |
|---|---:|---|---:|---:|---:|---|
| `restart` | 是 | mlt | 483 | 8 | 128 | 严格持久化功能通过 |
| `run` | 是 | mlt | 892 | 8 | 128 | 运行期快速冷层功能通过 |

`run`模式把store data-sync均值从约`949 ms`降至约`19 us`，但该短诊断接受并写入了更多块，端到端吞吐没有随之提升。因此只能说明同步成本被移除，不能声称整体性能收益。

## 4. 有效工作集方法修正

旧流程先建立全部reference，再进行恢复。GPU APC会在reference阶段自身发生驱逐，导致同一前缀的reference和recovery实际缓存完整块数不同，出现高物理覆盖但输出不一致，不能归因为SSD损坏。

修正后的每个prefix流程为：

1. 冷请求生成目标prefix缓存。
2. 立即重复请求，要求APC `cached_tokens > 0`，保存reference输出摘要和完整块边界。
3. 全部prefix处理后按相同集合恢复。
4. 每个请求同时校验输出、reference/recovery cached-token边界和物理external-token覆盖率。

在`start_fillers=max_fillers=8`的定点诊断中，8/8输出一致，最小物理覆盖率`0.9892`，均值`0.9939`，物理external tokens为`10880`，工作集为`12717` tokens。由于搜索上限仍通过，结果是右删失下界：`>=12717 tokens`。没有失败上界，不能计算最大容量和相对APC扩展倍数。

## 5. 固定负载诊断

统一配置：2048 context、128 suffix、32 output、64请求、16前缀、Poisson 2 RPS、TTFT SLO 1000 ms、E2E SLO 5000 ms、单次诊断。四种模式均零请求错误，结果如下：

| 模式 | 请求吞吐RPS | goodput RPS | TTFT mean/p95 ms | E2E mean/p95 ms | SLO通过 |
|---|---:|---:|---:|---:|---|
| SAVER | 1.391 | 0.326 | 4839 / 10083 | 7133 / 14801 | 否 |
| LMCache-cpu | 1.946 | 1.946 | 247 / 465 | 1100 / 1439 | 是 |
| APC | 1.947 | 1.947 | 169 / 265 | 944 / 1113 | 是 |
| native | 1.927 | 1.927 | 217 / 365 | 1073 / 1313 | 是 |

SAVER仍完成三级物理路径：`demote=1855`、`promote=463`、`external_hit_tokens=17824`。因此失败不是“没有命中”，而是外部层工作量和长尾成本超过收益。

### 5.1 阶段成本

| 阶段 | count | mean | p95 |
|---|---:|---:|---:|
| store queue wait | 38 jobs | 470 ms | 1518 ms |
| store checksum/encode | 38 jobs | 338 ms | 1022 ms |
| store write | 38 jobs | 101 ms | 未作正式结论 |
| store data sync | 38 jobs | 14 us | 未作正式结论 |
| store worker total | 38 jobs | 635 ms | 1801 ms |
| load read | 5 jobs | 182 ms | 未作正式结论 |
| load checksum/decode | 5 jobs | 536 ms | 未作正式结论 |
| load total | 5 jobs | 800 ms | 993 ms |

物理写入约`4.38 GB`，读取约`1.09 GB`。事件账显示`ssd_store_published=1855 blocks`、`ssd_store_backpressure=1795 blocks`、`ssd_load_complete=463 blocks`、`ssd_evict_complete=35 blocks`，没有失败事件。

## 6. 根因与边界

当前策略对每个admitted store都设置SSD backing，包括仍有CPU价值的`cpu_hot_admit`。这是为保证CPU驱逐前已有可恢复副本而采用的保守设计，并非简单误写。直接只为高压目标写SSD会降低写放大，但可能让尚未获得后续demote回调的CPU块在逐出时丢失，破坏长上下文容量。

所以不能通过关闭SSD backing、降低三级压力或削弱external-hit门禁来获取更好的短期数字。正确方向是：

1. 策略层根据复用概率、读写队列、pending bytes、实测store/load成本和重算成本选择backing时机。
2. 数据层设计受限的延迟demote/后台迁移生命周期，确保未预写块在drop前仍能可靠发布。
3. 评估checksum算法或并行编码，但必须携带算法身份、schema兼容和restart迁移方案，不能静默改变持久化格式。

## 7. 下一步验收顺序

1. ljx先实现cost-aware backing/admission，使用`docs/policy-contract.md`已有信号，不直接改payload、索引或异步所有权。
2. gzy/Codex评审延迟demote状态机、带宽预算和checksum格式方案，补充失败及并发测试。
3. 只重跑一个相同的2 RPS固定负载点。必须保持零错误、exact、物理三级恢复和相同资源预算。
4. SAVER与LMCache-cpu请求吞吐差距收敛到5%以内后，才运行正式RPS边界；否则继续定位，不消耗资源做完整矩阵。
5. 短中上下文门槛通过后，再复跑APC与SAVER有效工作集上下界并计算扩展倍数。

## 8. 证据与限制

原始工件及根manifest：

- `/root/autodl-tmp/proj21/tmp/codex-ssd-v3-final-20260716-190307/`，526项。
- `/root/autodl-tmp/proj21/tmp/codex-capacity-boundary-20260716-191455/`，30项。
- `/root/autodl-tmp/proj21/tmp/codex-fixed-goodput-20260716-192251/`，23项。

限制：固定负载每模式仅一次；容量仅测SAVER单点且右删失；没有多模型、多GPU或长期NVMe压力；阶段耗时样本数按job聚合，不能用block数冒充独立样本。上述结果只用于确定下一修复点，不进入最终比赛性能表。
