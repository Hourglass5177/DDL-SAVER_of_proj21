# AI辅助使用说明

本项目开发过程中合理使用了AI辅助工具，主要用于提高代码阅读、问题定位、测试补充和文档整理效率。核心技术路线、实验取舍、最终代码合并和结果判断均由团队成员人工决定。

## 使用工具

- ChatGPT/Codex类编程辅助工具
- Claude Code类本地代码辅助工具
- 其他用于资料整理和文本润色的大模型工具

## 使用场景

1. 代码阅读和结构梳理
   辅助理解vLLMConnector接口、LMCache数据面、SAVER控制面和benchmark脚本之间的调用关系。

2. 实现草拟和重构建议
   辅助生成局部函数、测试样例、错误处理和文档初稿。所有代码在提交前由团队人工审查，并通过本地测试或真实benchmark验证。

3. Bug定位
   辅助排查AutoDL网络阻塞、vLLM子进程残留、packed payload层序错位、catalog/payload不一致、Ghost+FTRL断链和warmTTFT异常等问题。

4. 测试和benchmark整理
   辅助完善`tests/test_saver/`、`saver_bench.py`参数说明、benchmark检查清单和踩坑记录。

5. 文档整理
   辅助压缩阶段性进展记录、重写README、整理复现说明和AI使用披露。

## 人工决策

以下关键内容由团队人工确定：

- 以vLLMConnector作为透明集成边界，不修改vLLM源码。
- 采用GPU-CPU-SSD三级存储系统作为赛题实现核心。
- 采用SAVER控制面+LMCache数据面思想的组合路线。
- 使用Ghost+FTRL、8维评分、准入门控和分级保护作为策略核心。
- 以真实Qwen+vLLM端到端结果作为性能结论依据。
- 最终比赛数据由队友统一清洗和分析后再写入README、PPT和报告。

## 验证原则

- AI生成或辅助修改的代码必须经过人工审查。
- 单元测试通过不直接等同于真实系统收益。
- benchmark结论必须记录环境、命令、commit和输出目录。
- 第三方代码和资料来源必须在源码或文档中说明。

当前主线验证：

```bash
python -m pytest tests/test_saver -q
# 87 passed
```

详细问题排查记录见`experiments/BENCHMARK_PITFALLS.md`。
