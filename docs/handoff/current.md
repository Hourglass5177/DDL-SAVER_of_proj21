# 当前开发交接

最后更新：2026-06-23（审计修复完成，准备实验室部署）

## 项目状态总览

gzy分支，领先origin/gzy 13 commits，324测试通过。WSL2验证完毕，**准备迁往实验室Ubuntu 4060Ti 16GB**。

关键里程碑：Tag管道修复完成 → 成本模型校准完成 → Hybrid维度复活 → 108组全指标矩阵完成 → 5轨审计+修复完成。

## 已完成

### 模拟器策略体系（src/simulator/）

驱逐21种/加载12种/预取12种/放置6种/迁移6种。324测试全通过。

### 真实系统策略层（src/runtime/）

`proj21_policy.py`（~1600行）：驱逐17种 + 加载7种 + 预取4种
`proj21_connector.py`（~720行）：Proj21Connector，子类化LMCacheConnectorV1Dynamic

### 关键修复历程（2026-06-22 ~ 2026-06-23）

| 阶段 | 修复 | commit | 效果 |
|------|------|--------|------|
| Tag管道 | 双路径注入+decode更新 | 7941600 | Hybrid从+6%→-22% |
| 成本模型 | BYTES_PER_TOKEN 8x修正+HF auto-detect | f0048b5 | 加载决策准确 |
| Hybrid维度 | shared+chain位置启发式 | 9a9f5ee | 7/8维有效信号 |
| AdaptiveLoad | EG对称反馈+成本代理 | 7106ed1 | EG不再退化 |
| 资源监控 | 监控vLLM进程非客户端 | e930e55 | RSS/CPU准确 |
| FIFO Bug | popleft→rotate修复 | 6ae22de | FIFO策略可用 |
| 审计修复 | 日志+EXP3加速+PCIe可配+基线模式 | 6ae22de | 7项FATAL修5项 |

### Benchmark数据

**Batch1**（`docs/test/batch1-analysis.md`）：72组，4E×3L×3S×2A，gpu=0.60/doc=1500/cpu=0.5GB，全部OK

**Batch2**（`docs/test/batch2-scenario-comparison.md` + `docs/test/batch2-full-results.md`）：
- 108组，4E×3L×3S×3A，gpu=0.55/doc=2500/cpu=0.3GB/turns=4
- 重跑7组失败数据 → 108/108全部OK（merged）
- 每组展示8项比赛指标：TTFT+E2EL+Cache%+tok/s+CTX+AccLat+CPU%+RSS

**核心数据（Burst LongDocQA，AlwaysLoad加载）**：
| 驱逐 | TTFT | vs LRU | CPU% |
|------|------|--------|------|
| Greedy | 62ms | -33% | 3% |
| AdaptiveHybrid | 65ms | -30% | 6% |
| Hybrid | 76ms | -19% | 7% |
| LRU（基线） | 93ms | — | 4% |

**最优组合（全部108组）**：Hybrid+HybridLoad=57ms TTFT/340ms E2EL（Burst LongDocQA）

### 审计报告

`docs/audit/comprehensive-review-2026-06-23.md`：5轨并行审计，7 FATAL + 10 HIGH findings，比赛评分卡。

## 待办（优先级排序）

### 🔴 最优先：实验室部署+跑基线（抵达立即执行）
1. 部署环境到实验室Ubuntu 4060Ti 16GB（详见 CLAUDE-UBUNTU.md）
2. 跑基线数据（LMCache原生LRU 9组 ~30min）— 代码已就绪在`run_batch_core.py`的BASELINES
3. 跑完整Batch3（108+9=117组 ~4h）— 含baseline+修复后指标

### 🟡 重要
4. 写系统开销分析文档（CPU%/迁移延迟/内存消耗的完整分析）
5. 实验室16GB显存下跑更高压力配置（gpu=0.35极限测试）
6. P95延迟统计

### 🟢 增强
7. SGLang烟测（通用性评分）
8. 消融实验文档
9. 最终比赛材料（PPT+视频）

## 环境信息

**WSL2**：RTX 4060 Laptop 8GB, CUDA 13.2, vLLM 0.23.0, LMCache 0.4.7, Python 3.12, Qwen3-1.7B已下载
**实验室**：RTX 4060 Ti 16GB, Ubuntu原生Linux（待部署，详见CLAUDE-UBUNTU.md）

## 关键文件索引

| 文件 | 内容 | 说明 |
|------|------|------|
| `src/runtime/proj21_policy.py` | 17驱逐+7加载+4预取 | ~1600行 |
| `src/runtime/proj21_connector.py` | Proj21Connector | ~720行 |
| `src/runtime/proj21_lmcache_bench.py` | 主力Benchmark | 588行，CORPUS+到达调度+并发+指标 |
| `experiments/run_batch_core.py` | 批跑编排器 | 含BASELINES基线模式 |
| `docs/audit/comprehensive-review-2026-06-23.md` | 全面审计报告 | 7FATAL+10HIGH+评分卡 |
| `docs/test/batch2-full-results.md` | 108组完整数据表 | 全部8项指标 |
| `docs/test/batch2-scenario-comparison.md` | 分场景对比 | 9截面逐组对比 |
| `docs/test/benchmark-matrix.md` | 测试矩阵 | 压力配置+分批计划 |
| `CLAUDE-UBUNTU.md` | 实验室任务清单 | （待创建，见根目录） |
