# AI使用汇总

本项目开发过程中使用AI辅助工具（Claude Code等），主要用于代码草拟、测试编写、bug修复定位、文档整理和benchmark脚本开发。

## 使用范围

- 阅读和整理vLLM/LMCache接口资料
- 生成和审查Python/C++/CUDA集成代码
- 编写测试、benchmark脚本和复现文档
- 调试vLLM Connector生命周期、payload布局和GPU copy问题
- 整理阶段性进度和比赛材料

## 人工决策

核心技术路线由团队人工确定：
- SAVER-on-LMCache架构（LMCache数据面 + SAVER控制面）
- 不修改vLLM源码的Connector集成原则
- Ghost+FTRL在线学习驱逐策略
- MLT D2H bulk save路径选择
- 以真实vLLM smoke和pytest结果作为唯一状态口径

## 重要声明

所有关键修改均经过本地测试验证（87 passed），benchmark数据为AutoDL原生Linux实测结果。
