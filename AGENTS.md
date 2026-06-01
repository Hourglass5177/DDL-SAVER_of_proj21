# AGENTS.md

## 项目背景

本仓库用于参加2026年全国大学生计算机系统能力大赛-操作系统设计赛-OS功能挑战赛道，赛题为proj21：面向AI推理负载的异构存储管理系统优化。

请优先阅读：

- docs/contest/比赛摘要.md
- docs/contest/目录下的比赛原始材料（.txt）

## 工作原则

- 使用中文编写主要文档。
- 中文技术报告中，西文字符和汉字之间不要额外加空格，例如写作“使用vLLM测试”。
- 保持提交记录真实、分阶段、可解释。
- 不要复制第三方代码，除非明确记录来源、许可证、使用目的和本队增量贡献。
- 使用AI生成或大幅修改的内容必须在docs/ai-usage/中记录。
- 大模型权重、数据集、实验大文件、日志不要提交到Git仓库。
- 初始化阶段只创建轻量级代码、文档和脚本骨架。
- 每次修改后先运行git status检查。
- commit message使用英文前缀，例如chore、docs、feat、fix、test。

## 当前任务

初始化proj21仓库结构，创建README、文档骨架、脚本入口、源码目录、.gitignore，完成第一次commit，并将远程origin设置为比赛GitLab HTTPS地址。

## 当前权限
你当前的可用权限如下：
mkdir
cat
touch
chmod
git init
git branch -M main
git status
git add .
git commit
git remote add origin
git remote set-url origin
git push -u origin main
其他权限需要时再向我确认。