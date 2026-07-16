# 数据路径性能整改

本阶段完成promotion组装引用保护、run-scoped CRC32、竞争backoff、单owner并发门禁、
point级SSD归属及shared mmap精确清理。数据层仍保持完整块、staged load、namespace、
checksum和vLLM ref生命周期不变量。

同机2048 context、2 RPS诊断中，SAVER由`1.055 RPS`提升到`1.864 RPS`，平均TTFT由
7461 ms降到616 ms，p95由19015 ms降到1647 ms；相对最近LMCache-cpu吞吐低约4.0%。
goodput仍低约22%，因此只能认定吞吐短板大幅收敛，不能认定性能已全面追平。

连续运行还发现47个shared offload mmap累计占用50165710848 bytes。runner现仅按
进程树和本run日志精确清理并发布marker；云端清理后`/dev/shm`无遗留。

详细版本演进、负向抢占实验、工件和下一步见
`docs/analysis/2026-07-16-data-path-performance-remediation.md`。
