"""Build the concise 20-slide DDL-SAVER defense presentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

INK = RGBColor(0x17, 0x20, 0x33)
TEAL = RGBColor(0x00, 0x8B, 0x95)
RED = RGBColor(0xE3, 0x57, 0x57)
BLUE = RGBColor(0x31, 0x6D, 0xA6)
MUTED = RGBColor(0x5F, 0x6B, 0x7A)
PALE = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD8, 0xDE, 0xE8)
FONT = "Microsoft YaHei"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _text(slide, x, y, w, h, value, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = Inches(0.05)
    frame.margin_top = frame.margin_bottom = Inches(0.03)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = value
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    return box


def _rect(slide, x, y, w, h, fill=PALE, line=LINE, radius=True):
    kind = 5 if radius else 1
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    return shape


def _slide(prs, title: str, subtitle: str, page: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    _rect(slide, 0, 0, 0.16, 7.5, TEAL, TEAL, False)
    _text(slide, 0.62, 0.30, 11.7, 0.48, title, 24, INK, True)
    _text(slide, 0.64, 0.82, 11.4, 0.28, subtitle, 10, TEAL, True)
    _rect(slide, 0.64, 1.17, 12.05, 0.015, LINE, LINE, False)
    _text(slide, 0.64, 7.12, 5.5, 0.20, "DDL-SAVER（情境自适应缓存系统）· MustSaveDDL", 8, MUTED)
    _text(slide, 12.0, 7.10, 0.42, 0.22, f"{page:02d}", 9, MUTED, False, PP_ALIGN.RIGHT)
    return slide


def _picture(slide, path: Path, x, y, w, h=None):
    kwargs = {"left": Inches(x), "top": Inches(y), "width": Inches(w)}
    if h is not None:
        kwargs["height"] = Inches(h)
    slide.shapes.add_picture(str(path), **kwargs)


def _card(slide, x, y, w, h, title, body, accent=TEAL, value=None):
    _rect(slide, x, y, w, h)
    _rect(slide, x, y, 0.08, h, accent, accent, False)
    _text(slide, x + 0.24, y + 0.14, w - 0.42, 0.34, title, 16, accent, True)
    if value is not None:
        _text(slide, x + 0.24, y + 0.52, w - 0.42, 0.58, value, 29, accent, True)
        _text(slide, x + 0.24, y + 1.12, w - 0.42, h - 1.24, body, 12, MUTED)
    else:
        _text(slide, x + 0.24, y + 0.56, w - 0.42, h - 0.70, body, 14, INK)


def _factor(summary: dict, scenario: str) -> float:
    return float(summary["scenarios"][scenario]["systems"]["saver"]["effective_context_factor"])


def _title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = INK
    _rect(slide, 0, 0, 0.20, 7.5, TEAL, TEAL, False)
    _text(slide, 0.82, 1.02, 11.7, 0.54, "DDL-SAVER：异构 KV Cache（键值缓存）管理系统", 29, WHITE, True)
    _text(slide, 0.84, 1.74, 11.2, 0.78, "GPU（图形处理器）/ CPU（中央处理器）/ SSD（固态硬盘）三级缓存\n在线驱逐、恢复与请求级抢占", 21, WHITE, False)
    _rect(slide, 0.84, 3.05, 11.45, 1.42, RGBColor(0x23, 0x30, 0x46), RGBColor(0x23, 0x30, 0x46))
    _text(slide, 1.10, 3.28, 10.95, 0.92, "低资源 · 高压力 · 长上下文\n用在线学习扩大跨请求可复用工作集", 22, RGBColor(0x6F, 0xD2, 0xD6), True, PP_ALIGN.CENTER)
    _text(slide, 0.86, 5.55, 11.2, 0.50, "2026 全国大学生计算机系统能力大赛 · proj21", 16, WHITE)
    _text(slide, 0.86, 6.18, 11.2, 0.64, "MustSaveDDL · 华中科技大学\n高致远 · 沈茜琳 · 李金轩", 14, RGBColor(0xC8, 0xD0, 0xDC))


def build(summary: dict, figures: Path) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    _title(prs)

    s = _slide(prs, "核心结果先看", "RESULTS FIRST（结果优先）", 2)
    cards = (
        ("Coding Agent（代码智能体）", "仓库回访、日志污染与分支回退", _factor(summary, "coding-repository-agent")),
        ("Multi-doc RAG（多文档检索增强生成）", "热知识对抗冷检索污染", _factor(summary, "multi-doc-rag")),
        ("LongDoc（长文档）", "问答、摘要与版本回访", _factor(summary, "longdoc")),
        ("Tool Agent（工具智能体）", "工具等待、长输出与失败重试", _factor(summary, "tool-agent")),
    )
    for i, (name, note, value) in enumerate(cards):
        _card(s, 0.75 + (i % 2) * 6.25, 1.42 + (i // 2) * 2.32, 5.72, 1.98, name, note, TEAL, f"{value:.2f}×")
    _text(s, 0.95, 6.25, 11.4, 0.46, "8 个主场景中 6 个高于 vLLM APC（自动前缀缓存）；其余两场最坏退化低于 8%", 17, INK, True, PP_ALIGN.CENTER)

    s = _slide(prs, "问题、目标与优势区间", "WHY SAVER（为什么需要 SAVER）", 3)
    _card(s, 0.72, 1.42, 3.82, 4.85, "现有瓶颈", "KV Cache（键值缓存）随上下文和并发增长；GPU（图形处理器）容量小；固定 LRU（最近最少使用）只看访问时间；原生尾部抢占忽略恢复代价。", RED)
    _card(s, 4.75, 1.42, 3.82, 4.85, "系统目标", "把冷 KV（键值）安全迁移到 CPU（中央处理器）和 SSD（固态硬盘）；在线选择更值得保留的完整前缀；优先扩大跨请求有效上下文。", TEAL)
    _card(s, 8.78, 1.42, 3.82, 4.85, "预期优势区间", "低资源、高压力、超长上下文；多租户、RAG（检索增强生成）和 Agent（智能体）负载；低压力和无信息差时接近基线。", BLUE)

    s = _slide(prs, "四项核心创新与边界", "CONTRIBUTIONS（创新贡献）", 4)
    items = (
        ("自研三级数据层", "独立 SAVER connector（连接器）、CPU primary（中央处理器主副本）、SSD tier（固态硬盘层）和 promotion（晋升恢复）。"),
        ("last-copy（最后副本保护）", "确定性保护唯一副本；在线策略不能越过完整性与物理所有权。"),
        ("Regret2（在线遗憾最小化）", "LRU（最近最少使用）与 reuse-prefix（前缀复用）双专家按真实反馈平滑调整份额。"),
        ("集合抢占与真实评测", "按真实缺口选择请求集合；用 8+2 workload（工作负载）和物理事件报告结果。"),
    )
    for i, (a, b) in enumerate(items):
        _card(s, 0.75 + (i % 2) * 6.25, 1.48 + (i // 2) * 2.40, 5.72, 2.03, a, b, (TEAL, BLUE, RED, TEAL)[i])
    _text(s, 0.94, 6.37, 11.45, 0.34, "vLLM（大模型推理服务框架）继续拥有 allocator（分配器）、ref count（引用计数）与物理页生命周期", 14, MUTED, True, PP_ALIGN.CENTER)

    s = _slide(prs, "总体架构：数据层与策略层闭环", "ARCHITECTURE（系统架构）", 5)
    _card(s, 0.72, 1.52, 3.45, 3.55, "vLLM（推理服务框架）", "Scheduler（调度器）\nGPU allocator（显存分配器）\nAPC（自动前缀缓存）\nref count（引用计数）", BLUE)
    _card(s, 4.42, 1.52, 4.08, 3.55, "SAVER 数据层", "CPU primary（中央处理器主副本）\nSSD fixed-slot（固态硬盘固定槽位）\nstore/load（写入/加载）\npromotion（晋升）与 last-copy（最后副本）", TEAL)
    _card(s, 8.75, 1.52, 3.85, 3.55, "SAVER 策略层", "PolicySignals（策略信号）\n双专家 Regret2（在线学习）\nvictim plan（驱逐计划）\npreemption（请求抢占）", RED)
    _text(s, 1.10, 5.48, 11.15, 0.52, "合法候选 → 策略决策 → 真实执行 → exact-applied feedback（精确已执行反馈）", 19, WHITE, True, PP_ALIGN.CENTER)
    band = s.shapes[-1]; band.fill.solid(); band.fill.fore_color.rgb = TEAL; band.line.fill.background()
    _text(s, 1.05, 6.24, 11.25, 0.42, "数据层回答“KV 在哪里、如何恢复”；策略层回答“淘汰谁”；两者通过最小接口沟通", 16, MUTED, True, PP_ALIGN.CENTER)

    s = _slide(prs, "数据层核心：三级容量与物理所有权", "DATA PLANE（数据平面）", 6)
    tiers = (
        ("GPU（图形处理器）", "vLLM 所有\n最低访问延迟\n保存最热完整前缀", RED),
        ("CPU（中央处理器）", "SAVER primary（主副本）\n承接异步 demotion（降级迁移）\n作为恢复提交目标", TEAL),
        ("SSD（固态硬盘）", "固定大小 slot（槽位）\n完整 block（块）发布\n扩大长期可恢复工作集", BLUE),
    )
    for i, (a, b, c) in enumerate(tiers):
        _card(s, 0.78 + i * 4.15, 1.50, 3.75, 3.48, a, b, c)
    _text(s, 0.95, 5.25, 11.45, 1.28, "逻辑内容与物理 slot（槽位）分离\nGPU（图形处理器）/CPU（中央处理器）分配器仍由 vLLM（推理服务框架）管理\nSAVER 只管理外部位置、SSD（固态硬盘）、策略状态与遥测", 15, INK, True, PP_ALIGN.CENTER)

    s = _slide(prs, "数据层核心：写入、恢复与容量扩展", "STORE / LOAD（写入 / 加载）", 7)
    _card(s, 0.72, 1.43, 4.00, 4.83, "写入路径", "GPU（图形处理器）\n→ asynchronous copy（异步复制）\n→ CPU primary（中央处理器主副本）\n→ deferred backing（延迟备份）\n→ SSD（固态硬盘）", TEAL)
    _card(s, 4.92, 1.43, 4.00, 4.83, "恢复路径", "SSD（固态硬盘）\n→ promotion（晋升）到 CPU（中央处理器）\n→ vLLM load（加载）到 GPU（图形处理器）\n→ 完成后才计 physical hit（物理命中）", BLUE)
    _card(s, 9.12, 1.43, 3.48, 4.83, "两项关键能力", "last-copy\n（最后副本保护）\n防止唯一副本丢失\n\nactive-KV\n（活跃键值缓存）\n单请求容量：\n287/159 = 1.805×", RED)

    s = _slide(prs, "在线学习：双专家 Regret2", "ONLINE LEARNING（在线学习）", 8)
    _card(s, 0.75, 1.45, 3.55, 3.85, "专家一：LRU（最近最少使用）", "稳定基线；\n对规则、对称和近期复用场景有效；\n始终保留曝光。", BLUE)
    _card(s, 4.55, 1.45, 3.55, 3.85, "专家二：reuse-prefix（前缀复用）", "保护累计复用价值更高的\n完整 prefix（前缀）；\n利用 LRU 看不到的历史收益。", TEAL)
    _card(s, 8.35, 1.45, 4.25, 3.85, "Regret2（在线遗憾最小化）", "按 tier（层级）维护\npaired advantage（成对优势）；\n平滑加权轮转，避免 100% 接管。", RED)
    _text(s, 0.94, 5.72, 11.45, 0.70, "设计目标：有信息差时逐步提高优质专家份额；热点变化时快速衰减；无可信优势时自然退回 LRU（最近最少使用）", 17, INK, True, PP_ALIGN.CENTER)

    s = _slide(prs, "事务反馈与请求集合抢占", "FEEDBACK & PREEMPTION（反馈与抢占）", 9)
    _card(s, 0.72, 1.45, 5.78, 4.95, "反馈闭环", "select（选择）→ apply（执行）\n→ access（访问）→ settle（结算）\n\n只有 exact-applied（精确已执行）动作建立事务\nGPU/CPU/SSD（图形处理器/中央处理器/固态硬盘）分层反馈\n主信号：连续物理前缀损失\n次信号：恢复成本", TEAL)
    _card(s, 6.78, 1.45, 5.82, 4.95, "集合抢占", "原生策略：只抢队尾请求\nSAVER：按释放缺口选择最小 victim set（受害请求集合）\n优先选择 CPU（中央处理器）已有 KV（键值）的请求\n\n总重算：7811 → 6445 token（词元），下降 17.5%\nAgent（智能体）：4460 → 2149", RED)

    s = _slide(prs, "8+2 业务场景与渐进压力", "WORKLOAD（工作负载）", 10)
    names = ("LongDoc（长文档）", "Multi-doc RAG（多文档检索增强）", "Multi-turn RAG（多轮检索增强）", "Long Chat（长对话）", "Tool Agent（工具智能体）", "Coding Agent（代码智能体）", "Shared Prefix（共享前缀）", "Mixed Production（混合生产）")
    for i, name in enumerate(names):
        x = 0.72 + (i % 4) * 3.04; y = 1.45 + (i // 4) * 1.42
        _rect(s, x, y, 2.78, 1.10); _text(s, x + 0.12, y + 0.18, 2.54, 0.72, name, 13, INK, True, PP_ALIGN.CENTER)
    _card(s, 0.72, 4.47, 5.80, 1.66, "两个退化护栏", "Symmetric（对称）检查无信息差时是否接近 LRU（最近最少使用）；No-reuse（无复用）测量纯管理开销。", BLUE)
    _card(s, 6.78, 4.47, 5.80, 1.66, "一条长 trace（轨迹）直接给出容量轴", "warmup（预热）→ 工作集逐步增长 → drift（热点漂移）→ overflow（超容量）；不为单个指标另造有利场景。", TEAL)

    s = _slide(prs, "指标、环境与公平性", "EVALUATION CONTRACT（评测合同）", 11)
    _card(s, 0.72, 1.42, 5.85, 4.95, "五项分场景指标", "① 跨请求有效上下文倍率\n② continuous physical hit（连续物理命中率）\n③ throughput（吞吐量）\n④ mean TTFT（平均首词元延迟）\n⑤ CPU/RSS/GPU/SSD（处理器/内存/显存/磁盘）资源", TEAL)
    _card(s, 6.78, 1.42, 5.82, 4.95, "固定实验配置", "RTX 5090D 32GB\n24 vCPU（虚拟处理器），90GB 内存\nQwen3-4B；vLLM 0.23.0；LMCache 0.4.7\nGPU/CPU/SSD（图形处理器/中央处理器/固态硬盘）\n= 160/192/224 blocks（块）\n每场 800 requests（请求），560 scored（计分），并发 32\n同模型、trace（轨迹）、arrival（到达过程）与采样", BLUE)

    s = _slide(prs, "核心数据：有效上下文与物理命中", "CAPACITY & HIT RATE（容量与命中率）", 12)
    _picture(s, figures / "effective-context-factor.png", 0.45, 1.32, 6.25, 5.50)
    _picture(s, figures / "cache-hit-rate.png", 6.70, 1.32, 6.18, 5.50)

    s = _slide(prs, "Agent（智能体）场景的独特潜力", "AGENTIC WORKLOAD（智能体工作负载）", 13)
    _card(s, 0.72, 1.45, 4.15, 4.98, "为什么 Agent（智能体）适合 SAVER", "长仓库/长文档\n+ 检索与工具输出\n+ 多轮上下文增长\n+ delayed return（延迟返回）\n+ 失败重试、日志污染和分支回退", TEAL)
    _picture(s, figures / "preemption-strategy.png", 5.05, 1.35, 7.55, 5.42)
    _text(s, 0.88, 5.88, 3.82, 0.42, "Coding Agent（代码智能体）5.55×\nTool Agent（工具智能体）1.76×", 17, RED, True, PP_ALIGN.CENTER)

    s = _slide(prs, "时间代价：吞吐量与 TTFT（首词元延迟）", "PERFORMANCE（性能）", 14)
    _picture(s, figures / "throughput.png", 0.45, 1.32, 6.25, 5.50)
    _picture(s, figures / "mean-ttft.png", 6.70, 1.32, 6.18, 5.50)

    s = _slide(prs, "压力增长与在线适应", "PROGRESSIVE PRESSURE（渐进压力）", 15)
    _picture(s, figures / "progressive-pressure.png", 0.40, 1.35, 7.80, 5.48)
    _picture(s, figures / "saver-relative-gain.png", 8.20, 1.35, 4.72, 5.48)

    s = _slide(prs, "退化护栏与资源代价", "GUARDRAILS & RESOURCES（护栏与资源）", 16)
    _picture(s, figures / "guardrail-overhead.png", 0.45, 1.32, 6.25, 5.50)
    _picture(s, figures / "resource-usage.png", 6.70, 1.32, 6.18, 5.50)

    s = _slide(prs, "LMCache（分层键值缓存系统）对照与证据边界", "BASELINE DISCLOSURE（基线披露）", 17)
    _card(s, 0.72, 1.45, 5.80, 4.98, "独立基线", "官方 LMCache 0.4.7 wheel（软件包）\nLMCacheConnectorV1（连接器）\n256-token chunk（256词元分块）\nCPU/local-disk LRU（中央处理器/本地磁盘最近最少使用）\n仅应用公开最小 local-disk race patch（本地磁盘竞态补丁）", BLUE)
    _card(s, 6.78, 1.45, 5.82, 4.98, "极低资源下的失败", "CPU（中央处理器）≈453MiB\nSSD（固态硬盘）≈528MiB，并发 32\n单 chunk（分块）约 37.7MiB\n\nMulti-turn（多轮）、Mixed（混合）和\nLong Chat（长对话）保留 N/A（无可用数据）\nLong Chat 已独立补跑：持续无法分配内存块，\n且无可驱逐候选；不外推到常规数 GiB 配置", RED)

    s = _slide(prs, "工程实现、复现与功能演示", "IMPLEMENTATION & DEMO（实现与演示）", 18)
    _card(s, 0.72, 1.45, 5.82, 4.98, "工程结构", "src/saver：策略内核\nsrc/integration/vllm：vLLM（推理框架）窄接入\nsrc/runtime：runner（运行器）与指标\nexperiments：workload（工作负载）、矩阵与图表\npatches：锁定版本的最小上游补丁", TEAL)
    _card(s, 6.78, 1.45, 5.82, 4.98, "现场演示", "ssh ddl-cloud（连接云电脑）\ncd /root/autodl-tmp/proj21-demo-current\nconda activate proj21-vllm\npython -m experiments.demo_cli cloud\n  --catalog longdoc --arm saver\n\nCLI（命令行界面）只转发参数\n真实执行仍使用正式 runner（运行器）", BLUE)

    s = _slide(prs, "借鉴边界、原创增量与 AI（人工智能）使用", "ATTRIBUTION & AI（借鉴与人工智能）", 19)
    _card(s, 0.72, 1.45, 5.82, 4.98, "参考与增量", "参考：\nvLLM/PagedAttention（分页注意力）\nLMCache（分层键值缓存系统）\nLongBench（长文本评测）及相关论文\n\n初赛：LMCache-derived（基于 LMCache 改造）数据层\n当前：自研 SAVER connector（连接器）、\nCPU primary（主副本）、SSD tier（固态硬盘层）、\npromotion（晋升）、在线策略和统一评测", TEAL)
    _card(s, 6.78, 1.45, 5.82, 4.98, "AI（人工智能）辅助范围", "辅助：\n数据清理、局部代码、资料筛选、批量测试、\n实验监控、制图和排版\n\n队员负责：\n架构选择、参数冻结、结果采信、代码合并和最终提交\n没有真实工件的建议不写成性能结论", BLUE)

    s = _slide(prs, "总结：用在线学习释放三级缓存价值", "CONCLUSION（总结）", 20)
    _card(s, 0.72, 1.48, 3.80, 4.55, "数据层", "GPU/CPU/SSD（图形处理器/中央处理器/固态硬盘）三级迁移\nlast-copy（最后副本保护）\nactive-KV（活跃键值缓存）", TEAL)
    _card(s, 4.76, 1.48, 3.80, 4.55, "策略层", "双专家 Regret2（在线遗憾最小化）\n连续前缀反馈\n集合抢占", RED)
    _card(s, 8.80, 1.48, 3.80, 4.55, "结果与潜力", "6/8 场景高于 APC（自动前缀缓存）\nCoding Agent（代码智能体）5.55×\n单请求最高容量1.805×", BLUE)
    _text(s, 0.95, 6.35, 11.45, 0.38, "SAVER 的目标不是所有场景强行不同，而是在压力越高、上下文越长时逐步释放更大的可恢复工作集", 16, INK, True, PP_ALIGN.CENTER)
    return prs


def main() -> int:
    args = _args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    prs = build(summary, args.figures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
