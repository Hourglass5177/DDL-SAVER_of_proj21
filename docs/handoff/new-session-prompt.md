# 新对话启动Prompt

将以下内容发送给新Claude Code会话：

---

```
请先按顺序阅读以下文件，建立项目全貌认知：

## 必读（按顺序）
1. CLAUDE.md — 项目说明、工作原则、每次修改后的规定
2. docs/handoff/current.md — 完整交接文档：已完成、待办、关键文件索引
3. docs/handoff/common-mistakes.md — 40+条易错点速查（必读！特别是第9、10章新增）
4. docs/development-plan.md — 模块划分、分阶段工作流
5. docs/design.md — 架构设计
6. docs/audit/comprehensive-review-2026-06-23.md — 全面审计报告（比赛评分卡、7 FATAL + 10 HIGH）

## 补充参考
7. docs/eviction-strategy-plan.md — 驱逐策略完整设计计划书
8. docs/test/batch2-scenario-comparison.md — 108组分场景对比（全部8项比赛指标）
9. docs/test/benchmark-matrix.md — 当前测试矩阵
10. docs/test/results-catalog.md — 历史benchmark结果索引

## 环境
- 分支：gzy（gzy/develop/main三支对齐）
- WSL2, RTX 4060 Laptop 8GB, CUDA 13.2
- conda activate proj21-vllm
- vLLM 0.23.0, LMCache 0.4.7, Python 3.12
- Qwen3-0.6B和1.7B已下载到~/.cache/huggingface/hub/
- 实验室机器待部署（详见根目录CLAUDE-UBUNTU.md，手动维护）

## 当前状态
- 324测试通过（零回归）
- Tag管道修复、成本模型校准(8x修正)、Hybrid维度修复(7/8维有效信号)均已完成
- AdaptiveLoad EG对称反馈修复
- Batch2 108组全指标矩阵完成（gpu=0.55/doc=2500/cpu=0.3GB）
- 5轨并行审计完成，7 FATAL已修5项
- 批跑scripts/experiments/run_batch_core.py已含BASELINES基线模式
- 基准数据（LMCache原生LRU）待跑（代码已就绪）

## 比赛评分卡（审计后）
- 性能提升30%: 55/100（缺外部基线）→ 跑BASELINES后可提到70+
- 系统开销20%: 45/100（CPU/RSS已修复，待重新验证+写分析文档）
- 通用性20%: 35/100（WSL2 only，无SGLang）
- 创新性15%: 75/100（EXP3+8维混合+跨策略协调）
- 工程质量15%: 75/100（324测试，FIFO已修）
- 加权总分：~57/100 → 目标75+

## 最优先任务
1. **跑外部基线**：`python experiments/run_batch_core.py`（先跑9组LMCache原生LRU，再跑108组策略矩阵）
2. **验证修复后指标**：avg_access_latency/cpu/rss已修复，需重新验证
3. **补充系统开销分析文档**

## 工作原则
- 不修改vLLM源码（除已做的monkey-patch）
- commit用`feat:`/`fix:`/`test:`/`docs:`前缀，一行描述，禁止Co-Authored-By/Claude/AI字样
- 中文思考回复，中西文间不加空格
- 每次重大修改后更新AI使用记录、进度文档、交接文档
- Git密码：toomanyDDLs555（gitlab.eduxiji.net, HTTPS）
```

---

## 实验室版本

如果在实验室机器上启动新会话，额外补充：

```
## 环境差异
- 原生Ubuntu Linux, RTX 4060 Ti 16GB（非WSL2）
- nvidia-smi路径：/usr/bin/nvidia-smi（非WSL路径）
- 不需要WSL2环境变量（VLLM_HOST_IP/GLOO/NCCL/V1_MULTIPROCESSING）
- 不需要UVA workaround（_vllm_serve_wsl.py不适用）
- GPU_MiB需从8188改为16384（run_batch_core.py中硬编码）
```
