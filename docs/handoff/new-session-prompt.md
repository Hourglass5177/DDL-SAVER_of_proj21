# 新对话启动Prompt

将以下内容发送给新Claude Code会话：

---

```
请先按顺序阅读以下文件，建立项目全貌认知：

## 必读（按顺序）
1. CLAUDE.md — 项目说明、工作原则
2. docs/handoff/current.md — 完整交接文档
3. docs/handoff/common-mistakes.md — 40+条易错点速查（必读！第9、10章尤其重要）
4. docs/development-plan.md — 模块划分、分阶段工作流
5. docs/design.md — 架构设计
6. docs/audit/comprehensive-review-2026-06-23.md — 全面审计报告

## 补充参考
7. docs/test/batch2-scenario-comparison.md — 108组分场景对比
8. docs/test/benchmark-matrix.md — 当前测试矩阵
9. docs/plan/saver-algorithm-design.md — SAVER算法设计文档

## 环境
- 分支：gzy（gzy/develop/main三支对齐）
- WSL2, RTX 4060 Laptop 8GB, CUDA 13.2
- conda activate proj21-vllm
- vLLM 0.23.0, LMCache 0.4.7, Python 3.12
- Qwen3-1.7B已下载到~/.cache/huggingface/hub/

## WSL2关键注意事项
- benchmark脚本自动检测WSL2（is_wsl()），使用_vllm_serve_wsl而非vllm serve
- GPU内存泄漏：多次vLLM启动后GPU内存累积，需重启WSL
- gpu_memory_utilization >= 0.60 for Qwen3-1.7B+LMCache
- GPU自动清理工具在benchmark main()中自动调用（restart时不必手动fuser -k）

## 当前状态
- 324测试通过
- SAVER算法完整实现（模拟器+真实系统双轨）
- 180组benchmark数据（Batch1 72+Batch2 108）
- 5轨审计完成，比赛评分卡57/100
- WSL2 benchmark验证通过

## 最优先任务
1. 跑外部基线（LMCache原生LRU）：`python experiments/run_batch_core.py`
2. 实验室4060Ti 16GB正式测试（详见根目录CLAUDE-UBUNTU.md，手动维护）
3. SAVER全场景真实系统对比

## 工作原则
- 不修改vLLM源码
- commit用feat:/fix:/test:/docs:前缀，禁止Co-Authored-By/Claude/AI字样
- 中文思考和回复，中西文间不加空格
- 每次重大修改后更新AI使用记录、进度文档、交接文档
- Git密码：toomanyDDLs555（gitlab.eduxiji.net, HTTPS）
```
