# CLAUDE项目说明

## 启动检查

每次新会话开始：
1. `git status --short --branch`
2. 阅读 `docs/handoff/current.md`
3. 阅读 `docs/development-plan.md` 和 `docs/design.md`

## 项目背景

proj21（DDL-SAVER）：面向AI推理负载的异构存储管理系统优化。Data-Driven Layered Scenario-Adaptive Versatile Eviction, Reloading and Reduction。2026年全国大学生计算机系统能力大赛OS功能挑战赛道。

核心：在GPU显存、CPU内存和外存之间管理KV Cache，优化驱逐、加载和稀疏化/压缩策略。

## 当前分工

- 高致远：驱逐策略、模拟器、真实系统集成
- 李金轩：加载策略、预取策略、跨策略协调
- 沈茜琳：压缩/稀疏化、工作负载、图表

## 关键路径

- 模拟器：`src/simulator/` — 策略试验台
- 真实系统：`src/runtime/proj21_connector.py` + `proj21_policy.py`
- 测试：`tests/` (236个，pytest)
- 配置：`configs/proj21_*.yaml`
- 实验：`experiments/run_ablation.py`

## 当前状态（2026-06-23更新）

- 模拟器：驱逐21种/加载12种/预取12种
- 真实系统策略层：驱逐**17种**/加载**7种**/预取4种（`proj21_policy.py`, ~1600行）
- Proj21Connector：子类化LMCacheConnectorV1Dynamic（~720行）
- Tag管道：双路径注入修复 + decode阶段更新
- 成本模型：BYTES_PER_TOKEN 8x修正 + HF auto-detect
- Hybrid 8维：7/8有信号（shared+chain位置启发式修复）
- AdaptiveLoad：EG对称反馈修复
- Batch2：108组全指标矩阵完成（gpu=0.55/doc=2500/cpu=0.3GB）
- 审计：5轨并行审计完成（docs/audit/），7 FATAL修5项
- 测试：**324个**，全部通过
- **准备迁往实验室Ubuntu 4060Ti 16GB**

## 工作原则

- 不修改vLLM源码，优先通过LMCache扩展或Connector接口
- commit使用`feat:`/`fix:`/`test:`/`docs:`前缀，**禁止Co-Authored-By或AI/Claude/agent字样**
- AI使用记录在`docs/ai-usage/`
- 第三方内容声明在`docs/references/README.md`
- **中文思考和回复**，仅在必须时使用英文（如代码API名）；中文与西文字符间不加空格

## 每次重大修改后必须执行

1. AI使用记录：在`docs/ai-usage/`新增文件，精简记录关键节点（架构设计、模块实现、重大重构），突出人工决策和复核。简单测试和非关键修复不单独记录
2. 进度文档：在`docs/progress/`新增或更新对应进度文件
3. 交接文档：更新`docs/handoff/current.md`
4. 开发计划：如有补充修改，及时更新`docs/development-plan.md`
5. Git提交：`git commit -m "feat/fix/docs: 简洁描述"`（一行，无body，无trailer）
6. Git推送：`git push origin gzy`（密码：toomanyDDLs555）
