# 006 Benchmark Matrix

## 覆盖原始记录

- `027-benchmark-matrix-and-optimization.md`

## 阶段成果

benchmark矩阵阶段完成了50配置对比，覆盖SAVER、LMCache、不同复用比例、不同输出长度和不同运行模式。该阶段给出了早期可量化结果：SAVER在部分配置下达到ratio=0.397，对比LMCache的0.334有优势。

该阶段同时明确了benchmark结果的解释边界：必须区分APC cachedtokens、LMCache命中和SAVER自有payload命中；必须记录`pt_files_added`、exactmatch和warm latency，避免把错误路径的收益写入报告。

优化侧沉淀了`src/runtime/saver_bench.py`作为当前benchmark入口，支持smoke和矩阵实验，后续消融和系统开销报告应继续基于该脚本扩展。

## 当前状态

- benchmark入口保留在`src/runtime/saver_bench.py`。
- 旧benchmark脚本已归档。
- 仍需在directpacked和v2默认路径稳定后重跑小矩阵和最终矩阵。
