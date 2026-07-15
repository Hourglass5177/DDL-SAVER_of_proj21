# 原生Linux竞赛指标资格与负载校准报告

日期：2026-07-15  
状态：功能采集已验证；发现并修复并发SSD回迁活锁；正式goodput和有效工作集边界未完成

## 1. 范围与固定合同

本轮只执行四项核心指标的步骤1至3：四模式功能资格、固定SLO下的最小诊断校准、
最大可持续goodput与有效工作集搜索。模型为Qwen3-4B，单卡、`max_model_len=4096`、
测量请求`context=2048`、固定输出32 tokens、16个重复prefix、Poisson到达，预先固定
`TTFT <= 1000 ms`、`E2E <= 5000 ms`、至少99%请求满足SLO且achieved/offered不低于
0.90。SAVER正式点还必须同时出现SSD demote、SSD promote和物理external-hit token。

实际环境为RTX 4090 24 GiB、约12核CPU、cgroup有效内存约90 GiB、XFS数据盘、
PyTorch 2.11/CUDA 13.0、vLLM 0.23.0、LMCache 0.4.7。这些值只描述本次运行，
不得硬编码为后续环境事实。

## 2. 四模式资格采集

clean commit `edde41d` 上，四种模式均通过各自的功能资格：

| 模式 | 正确性 | 物理资格证据 |
|---|---:|---|
| SAVER | 18/18 exact | MLT双向、SSD读写、demote/promote和external token均非零 |
| LMCache CPU | 19/19 exact | physical retrieve 128 tokens，retrieve count 1 |
| vLLM APC | 4/4 exact | API/APC cached token非零 |
| native | 4/4 exact | 显式关闭APC，reference/recovery cached token均为0 |

资格workload按各后端语义定点制造能力证据，因此这些延迟不能横向比较。LMCache 0.4.7
的内部Prometheus logger每10秒发布一次；runner增加有界轮询后，结构化JSON与server log
中的物理retrieve一致。native必须显式传`--no-enable-prefix-caching`，否则当前vLLM版本
仍可能产生APC token。原始工件位于：

`/root/autodl-tmp/proj21/tmp/codex-competition-edde41d-20260715/`

## 3. 诊断校准结果

同一SLO和trace下：

| 模式/CPU池 | Offered RPS | SLO成功率 | TTFT mean/p99 | 三级证据 | 判定 |
|---|---:|---:|---:|---|---|
| SAVER/4 GiB | 2.0 | 100% | 338/844 ms | external token非零，但promote=0 | 性能通过，未触发SSD恢复 |
| SAVER/1 GiB，修复前 | 2.0 | 68.75% | 1419/5577 ms | demote=968、promote=421、external=11584 | 真实三级，但超过SLO |
| LMCache/1 GiB | 2.0 | 100%（两次） | 309/577、321/578 ms | physical hit=256、retrieve=4（两次） | 通过 |
| SAVER/1 GiB，修复后 | 1.0 | 93.75% | 486/2915 ms | demote=1304、promote=353、external=1952 | 32/32完成，超过固定SLO |

因此正式SAVER资源点选择`CPU=1 GiB、SSD=4 GiB`，因为4 GiB CPU点不能证明三级恢复；
可持续负载边界低于1 RPS，不能通过放宽SLO或增大CPU池掩盖。

## 4. 并发promotion活锁

首次正式`SAVER/1 GiB/1 RPS`点在修复前没有结束。服务已生成32个测量请求的全部
65536 prompt tokens和1024 output tokens，但另有4个请求长期处于vLLM `deferred`。
约5分钟内scheduler产生92004次external lookup、629个成功SSD load batch且没有SSD
load失败，指标文件增长到约57 MB。

根因不是I/O错误：一个2048-token前缀需要约128个逻辑块，1 GiB CPU池约容纳455块，
4个并发恢复请求合计需要约512块。vLLM tier manager要求同一prefix的全部块同时在CPU
primary ready后才能开始GPU load；多个请求并发promotion时会互相驱逐已恢复块，形成
“成功搬运但永远凑不齐完整前缀”的thrash。

commit `4785494`在SAVER manager增加两层fail-open保护：

1. 同一时间只允许一个请求成为SSD promotion owner；竞争请求保留已经ready的CPU前缀，
   遇到未ready块立即按cache miss重算，不再启动互相驱逐的promotion。
2. owner若30秒内ready块数量没有增长，当前请求回退重算；事件记录
   `promotion_contention_fallback`或`promotion_stall_fallback`，绝不计为external hit。

修复不修改vLLM源码、不改变payload/index/refcount、不把fallback算成命中。修复后原
1 RPS复现点在85.7秒内32/32完成、零请求错误，并保留真实三级事件；失败原因仅为预设
SLO成功率不足。原始工件位于：

`/root/autodl-tmp/proj21/tmp/codex-competition-4785494-20260715/`

本地与云端完整单元回归均为`263 passed`。

## 5. 当前证据边界和后续

`0.5 RPS`校准运行期间云实例SSH入口关闭并变为`Connection refused`，尚未确认该点是否
形成完整工件，不能写成通过。正式goodput增幅和有效工作集扩展倍数仍为N/A。

由于数据面从`edde41d`变为`4785494`，旧四模式资格只能证明采集方法，不能授权新commit
的正式报告。云端恢复后按以下最小顺序继续：

1. 核对断线点工件和runner登记进程；不得猜测、手改JSON或全局清理GPU。
2. 在clean `4785494`重跑四模式快速资格门禁。
3. 只补SAVER 0.5 RPS和必要的0.5至1.0二分点；边界确认后再搜索其他三模式。
4. goodput合同通过后，使用指数建区间加二分搜索SAVER、LMCache、APC最大物理可复用
   工作集；不恢复旧线性OOM sweep。
5. 生成run-scoped manifest后才能形成比赛可引用的正式报告。

