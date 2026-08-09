# DDL-SAVER 当前状态

> 2026-08-09。这里只保存恢复当前工作所需的事实；逐轮历史见 Git，完整性能审计见
> [GPU APC性能回退审计与修复计划](gpu-apc-performance-recovery.md)。

## 已完成且不重做

- canonical suite 已恢复十个互补点，正式场景直接检查 parent/branch/growing、phase barrier、真实
  token LCP、arrival、model route 和原生 GPU/CPU/SSD geometry。旧平坦重复 trace、单层 replay 与
  旧正收益都只作历史诊断。
- CPU primary、SSD完整块发布、promotion shared flight、并发/bytes上限、CRC32、fallback和物理
  prefix reducer保持有效。正命中只来自GPU-local或完整payload真实完成GPU load的CPU/SSD事件。
- GPU APC patch保留最窄插桩，但production connector默认`hook=None`，GPU replacement使用vLLM原生
  LRU。custom victim、admission bypass、pre-forward demote及CPU/SSD旧placement候选均已被原生Fast
  证伪，不恢复、不改名重跑。
- SSD固定率INT4已退役：1200点score复用43.8933%，吞吐为identity的94.8156%，且同server输出资格
  未闭合。不得补跑960或扫描bit width、group、rate、seed、capacity。
- capacity评分已使用manifest声明的`recall/rerecall`物理连续复用与原始request throughput；TTFT/E2E
  只报告。identity decode返回值已真实提交，INT4 production/CLI路径已删除。

## 最新原生结论

唯一native FP8 Fast在commit `76d5dd4`完成；identity baseline只读继承。两边均为Qwen3-4B、60请求、
3 RPS、`max_model_len=2048`、GPU blocks 160、CPU 0.421875 GiB、SSD
0.49220001697540283 GiB，且60/60成功。

| 指标 | identity BF16 | native FP8 |
|---|---:|---:|
| logical page bytes | 2,359,296 | 1,216,512 |
| CPU / SSD slots | 192 / 224 | 372 / 434 |
| recall+rerecall prefix | 4,896 / 38,384 | 16,544 / 38,384 |
| score reuse | 12.7553% | 43.1013% |
| request throughput | 2.56005 RPS | 2.52786 RPS |
| token throughput | 4,341.84 tok/s | 4,287.25 tok/s |

FP8的134个SSD load key与134个`ssd_promotion` GPU-load key全量相交，target输出也与同boundary GPU
reference一致；数据层没有发现payload、scale页、SSD或GPU load错误。但score reuse低于预写60%，
0058实际来源为`cpu_primary`而非预写`ssd_promotion`，因此该固定点严格No-Go。不得重跑或尝试其他
FP8 dtype、scale、backend、rate、seed、960或capacity点。Triton首次inference JIT混入TTFT尾延迟，
不据此追加一次warmup run。

## 当前唯一任务

关闭FP8暴露的两个独立漏洞：

1. measurement冻结后从真实source事件解析score-phase输出探针，不再跨geometry硬编码请求号；增加
   只读capacity candidate评估入口，并在现有cache geometry记录实际页字节。
2. 实现一个单变量`SSD-authoritative / CPU-transient`数据路径：SSD promotion完成真实GPU load后，
   只对本批完整、SSD-ready、ref0 group释放CPU staging；后续CPU store对完整SSD-ready group直接
   write-around，避免同内容再次占用CPU。

第二项不重排GPU victim，不改SSD catalog/admission，不扫描resident，不复活completion aging或旧
demote intent；CPU allocator仍由锁定vLLM拥有，只恢复其历史验证过的完整组原子释放窄接口。

## 本轮书面 Go

测量修复和上述exclusive-staging实现获Go。先完成聚焦测试与锁定vLLM patch正向应用检查，再运行唯一
原生Fast；LRU/native-FP8 baseline只读继承，不重跑。

- baseline：`/root/autodl-tmp/native-fp8-capacity-fast-76d5dd4`。
- candidate只改变SSD-backed CPU residency；仍使用同一FP8页、`TRITON_ATTN`、Qwen3-4B、trace、
  60请求、3 RPS、GPU/CPU/SSD=`160/372/434`和相同字节预算。
- 主指标：`recall+rerecall`连续物理prefix至少60%，且严格高于baseline的16,544/38,384。
- 继续条件：60/60；动态解析到真实score-phase `ssd_promotion` target且同boundary输出一致；SSD load
  与GPU load key闭合；transient release和write-around动作都非零；request与token throughput均不低于
  FP8 baseline；fallback为0。
- 任一失败立即No-Go；不扫release比例、水位、rate、seed、capacity或dtype，也不把两个动作拆成参数
  消融。只有明确的同义实现错误允许修一次后重跑原失败命令。

## 下一步

1. 完成测量与exclusive-staging源码、最小聚焦测试和diff审阅。
2. 提交到`gzy`并同步云端clean工作树；确认锁定patch与安装态vLLM一致。
3. 运行唯一Fast并按上述条件决策；通过才允许另立Candidate Go，失败则终止该方向。
