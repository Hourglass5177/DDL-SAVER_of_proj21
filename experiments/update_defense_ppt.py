"""Fill the defense slide skeleton with final native experiment evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


INK = RGBColor(0x17, 0x20, 0x33)
TEAL = RGBColor(0x00, 0x8B, 0x95)
MUTED = RGBColor(0x5F, 0x6B, 0x7A)
PALE = RGBColor(0xF7, 0xF9, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _set_text(shape, text: str, size: float | None = None, color=INK, bold: bool | None = None) -> None:
    shape.text = text
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.name = FONT
            run.font.color.rgb = color
            if size is not None:
                run.font.size = Pt(size)
            if bold is not None:
                run.font.bold = bold


def _remove_after(slide, keep: int) -> None:
    for shape in list(slide.shapes)[keep:]:
        shape._element.getparent().remove(shape._element)


def _text(slide, x, y, w, h, value, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = Inches(0.04)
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


def _new_slide(prs: Presentation, title: str, kicker: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = WHITE
    accent = slide.shapes.add_shape(1, 0, 0, Inches(0.16), prs.slide_height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()
    _text(slide, 0.62, 0.32, 11.2, 0.48, title, 25, INK, True)
    _text(slide, 0.64, 0.82, 10.8, 0.26, kicker, 10, TEAL, True)
    line = slide.shapes.add_shape(1, Inches(0.64), Inches(1.18), Inches(11.72), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xD8, 0xDE, 0xE8)
    line.line.fill.background()
    _text(slide, 0.64, 7.10, 5.0, 0.22, "DDL-SAVER · MustSaveDDL", 8, MUTED)
    _text(slide, 11.88, 7.08, 0.50, 0.24, "00", 8, MUTED, align=PP_ALIGN.RIGHT)
    return slide


def _picture(slide, path: Path, x, y, w, h=None) -> None:
    kwargs = {"left": Inches(x), "top": Inches(y), "width": Inches(w)}
    if h is not None:
        kwargs["height"] = Inches(h)
    slide.shapes.add_picture(str(path), **kwargs)


def _move_before(prs: Presentation, slide, before) -> None:
    slides = prs.slides._sldIdLst
    element = next(item for item in slides if item.id == slide.slide_id)
    before_element = next(item for item in slides if item.id == before.slide_id)
    slides.remove(element)
    slides.insert(list(slides).index(before_element), element)


def _available_count(summary: dict) -> tuple[int, int]:
    total = 0
    saver = 0
    for scenario in summary["scenarios"].values():
        systems = scenario["systems"]
        total += sum(
            item.get("status") in {"qualified", "overhead-only"}
            for item in systems.values()
        )
        saver += int(
            systems.get("saver", {}).get("status")
            in {"qualified", "overhead-only"}
        )
    return saver, total


def _factor(summary: dict, scenario: str) -> float:
    return float(
        summary["scenarios"][scenario]["systems"]["saver"][
            "effective_context_factor"
        ]
    )


def _find_slide(prs: Presentation, text: str):
    for slide in prs.slides:
        if any(text in getattr(shape, "text", "") for shape in slide.shapes):
            return slide
    return None


def _renumber(prs: Presentation) -> None:
    _set_text(prs.slides[1].shapes[25], f"26—{len(prs.slides):02d}")
    for index, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if shape.top > Inches(6.3) and getattr(shape, "text", "").isdigit():
                _set_text(shape, f"{index:02d}", 10, MUTED)


def main() -> int:
    args = _args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    prs = Presentation(args.input)
    saver_count, total_count = _available_count(summary)

    evidence = _find_slide(prs, "正式实验设置与证据边界")
    _set_text(evidence.shapes[2], "正式实验设置与证据边界")
    _set_text(evidence.shapes[3], "22 · NATIVE EVALUATION")
    _set_text(evidence.shapes[7], "同模型、同 trace、同 arrival、同 GPU block geometry 的逐场景原生对照")
    rows = (
        ("硬件", "RTX 5090D 32GB；24 vCPU；可分配内存 90GB；四机分场景、单机串行"),
        ("软件", "Qwen3-4B；vLLM 0.23.0；LMCache 0.4.7；CUDA compiler 13.2"),
        ("缓存资源", "GPU / CPU / SSD = 160 / 192 / 224 blocks；16-token block；CPU≈453MiB，SSD≈528MiB"),
        ("负载合同", f"每场800请求 / 560 scored；并发32；同trace、arrival与采样；{total_count}/40条可报告"),
    )
    for index, (left, right) in enumerate(rows):
        _set_text(evidence.shapes[8 + index * 2], left)
        _set_text(evidence.shapes[9 + index * 2], right)

    comparison = _find_slide(prs, "跨请求复用与有效上下文")
    _remove_after(comparison, 7)
    _set_text(comparison.shapes[2], "跨请求复用与有效上下文")
    _set_text(comparison.shapes[3], "23 · PREFIX REUSE & CAPACITY")
    _picture(comparison, args.figures / "cache-hit-rate.png", 0.55, 1.38, 6.15, 4.85)
    _picture(comparison, args.figures / "effective-context-factor.png", 6.72, 1.38, 6.02, 4.85)

    cli = _find_slide(prs, "实机演示：CLI 与参数")
    if cli is None:
        cli = _new_slide(prs, "实机演示：CLI 与参数", "LIVE DEMO · REPRODUCIBLE ENTRYPOINT")
        _text(cli, 0.82, 1.45, 5.55, 0.48, "三步完成一次演示", 21, TEAL, True)
        _text(cli, 0.82, 2.05, 5.55, 2.55, "1  python -m experiments.demo_cli list\n2  ... demo_cli plan ...\n3  ... demo_cli cloud ...", 18, INK)
        _text(cli, 6.82, 1.45, 5.35, 0.48, "参数控制什么", 21, TEAL, True)
        _text(cli, 6.82, 2.05, 5.35, 2.55, "model-path：模型快照\noutput-root：仓库外结果目录\ncatalog / arm：场景与系统\ntier-profile / block-bytes：容量 geometry\ncontext / trace / pressure：负载轴", 17, INK)
        _text(cli, 0.95, 5.40, 11.25, 0.82, "demo_cli 只做可读展示和参数转发；实际执行复用正式 runner，160 请求用于录屏，800+ 请求才用于正式结论。", 17, MUTED, True, PP_ALIGN.CENTER)
        _move_before(prs, cli, comparison)

    performance = _find_slide(prs, "吞吐量与首 Token 延迟")
    _remove_after(performance, 7)
    _set_text(performance.shapes[2], "吞吐量与首 Token 延迟")
    _set_text(performance.shapes[3], "24 · THROUGHPUT & TTFT")
    _picture(performance, args.figures / "throughput.png", 0.55, 1.38, 6.15, 4.85)
    _picture(performance, args.figures / "mean-ttft.png", 6.72, 1.38, 6.02, 4.85)

    part_one = _find_slide(prs, "PART 01 / 04")
    highlights = _find_slide(prs, "先看结果：高压力长上下文收益")
    if highlights is None:
        highlights = _new_slide(prs, "先看结果：高压力长上下文收益", "RESULTS FIRST · 8 BUSINESS SCENARIOS")
        cards = (
            ("Coding Agent", _factor(summary, "coding-repository-agent"), "仓库回访 + 日志污染 + 分支回退"),
            ("Multi-doc RAG", _factor(summary, "multi-doc-rag"), "热 corpus 对抗冷检索污染"),
            ("LongDoc", _factor(summary, "longdoc"), "长文档问答、摘要与版本回访"),
            ("Tool Agent", _factor(summary, "tool-agent"), "工具等待、长输出与失败重试"),
        )
        for index, (name, value, note) in enumerate(cards):
            column = index % 2
            row = index // 2
            x = 0.82 + column * 6.20
            y = 1.42 + row * 2.45
            _text(highlights, x, y, 5.48, 0.42, name, 17, MUTED, True)
            _text(highlights, x, y + 0.46, 2.10, 0.74, f"{value:.2f}×", 31, TEAL, True)
            _text(highlights, x + 2.05, y + 0.48, 3.40, 0.72, note, 14, INK, True)
            _text(highlights, x, y + 1.30, 5.45, 0.42, "相对同场景 GPU-only vLLM APC 等效可复用工作集", 11, MUTED)
        _text(highlights, 0.95, 6.25, 11.35, 0.46, "6 / 8 场景高于 APC；其余两场约 0.92–0.93×，最坏退化低于 8%", 17, INK, True, PP_ALIGN.CENTER)
        _move_before(prs, highlights, part_one)

    agent = _find_slide(prs, "Agent 工作负载：SAVER 的独特优势区间")
    if agent is None:
        agent = _new_slide(prs, "Agent 工作负载：SAVER 的独特优势区间", "WHY AGENTIC WORKLOADS FIT SAVER")
        _text(agent, 0.82, 1.42, 4.25, 0.48, "Agent 是多种 KV 压力的交汇点", 21, TEAL, True)
        _text(agent, 0.82, 2.02, 4.25, 2.72, "长仓库 / 长文档\n+ 检索与工具输出\n+ 多轮历史增长\n+ 工具等待与 delayed return\n+ 失败重试、日志污染和分支回退", 18, INK)
        _text(agent, 5.55, 1.48, 3.10, 0.52, "Coding Agent", 18, MUTED, True, PP_ALIGN.CENTER)
        _text(agent, 5.55, 2.05, 3.10, 0.92, f"{_factor(summary, 'coding-repository-agent'):.2f}×", 38, TEAL, True, PP_ALIGN.CENTER)
        _text(agent, 9.15, 1.48, 3.10, 0.52, "Tool Agent", 18, MUTED, True, PP_ALIGN.CENTER)
        _text(agent, 9.15, 2.05, 3.10, 0.92, f"{_factor(summary, 'tool-agent'):.2f}×", 38, TEAL, True, PP_ALIGN.CENTER)
        _text(agent, 5.55, 3.38, 6.70, 0.70, "跨请求等效可复用工作集", 18, INK, True, PP_ALIGN.CENTER)
        _text(agent, 5.55, 4.35, 6.70, 0.70, "抢占集合规划：总重算量 -17.5%", 21, TEAL, True, PP_ALIGN.CENTER)
        _text(agent, 1.05, 5.52, 11.15, 0.68, "三级数据层负责长期保留，在线策略适应热点变化，集合抢占减少资源紧张时的重复重算", 17, MUTED, True, PP_ALIGN.CENTER)
        _move_before(prs, agent, part_one)

    resource = _find_slide(prs, "外部访问延迟与资源占用") or _find_slide(prs, "资源占用")
    _remove_after(resource, 7)
    for shape in resource.shapes:
        value = getattr(shape, "text", "")
        if "外部访问延迟与资源占用" in value:
            _set_text(shape, "资源占用：空间收益的代价")
        elif "25 · COST OF HIERARCHICAL REUSE" in value:
            _set_text(shape, "25 · RESOURCE USAGE")
    _picture(resource, args.figures / "resource-usage.png", 1.05, 1.30, 11.25, 5.65)

    progressive = _find_slide(prs, "压力增长曲线与在线适应")
    _remove_after(progressive, 7)
    _picture(progressive, args.figures / "progressive-pressure.png", 0.45, 1.30, 7.55, 5.55)
    _picture(progressive, args.figures / "saver-relative-gain.png", 8.03, 1.30, 4.82, 5.55)

    guardrail = _find_slide(prs, "退化护栏：无信息差与无复用")
    _remove_after(guardrail, 7)
    _picture(guardrail, args.figures / "guardrail-overhead.png", 1.15, 1.30, 10.9, 5.65)

    effective = _find_slide(prs, "两个有效上下文指标必须分开")
    _remove_after(effective, 7)
    _text(effective, 0.85, 1.55, 5.65, 0.55, "跨请求有效上下文扩展倍数", 22, TEAL, True)
    _text(effective, 0.85, 2.18, 5.65, 1.18, "max（窗口 reusable WSS ×\n连续物理前缀复用率）\n÷ 同场景 GPU-only vLLM APC", 18, INK, True)
    _text(effective, 0.85, 3.72, 5.65, 1.12, "吞吐与 TTFT 独立报告；80% 命中等门槛\n只属于“服务合格容量”，不制造主指标 N/A", 15, MUTED)
    _text(effective, 6.80, 1.55, 5.35, 0.55, "单请求最高有效上下文扩展倍数", 22, TEAL, True)
    _text(effective, 6.80, 2.34, 5.35, 0.84, "287 / 159 = 1.805×", 28, INK, True)
    _text(effective, 6.80, 3.54, 5.35, 1.22, "相对 native GPU-only 单请求容量；\n属于 active-KV 数据层能力，不与跨请求倍率相乘", 16, MUTED)

    architecture = _find_slide(prs, "数据层、策略层与反馈接口")
    if architecture is None:
        architecture = _new_slide(prs, "数据层、策略层与反馈接口", "08 · TWO-LAYER CONTROL LOOP")
        _text(architecture, 0.78, 1.48, 5.25, 0.50, "数据层：存得下、取回来", 22, TEAL, True)
        _text(architecture, 0.78, 2.05, 5.25, 2.15, "• vLLM-owned GPU allocator / APC\n• SAVER CPU primary 与 SSD fixed-slot tier\n• 完整 group、promotion、last-copy\n• 真实 store/load 与物理命中遥测", 17, INK)
        _text(architecture, 7.10, 1.48, 5.05, 0.50, "策略层：决定淘汰谁", 22, TEAL, True)
        _text(architecture, 7.10, 2.05, 5.05, 2.15, "• tier-local LRU + reuse-prefix\n• Regret2 平滑在线调整专家份额\n• 只选择完整、合法、等释放单位计划\n• 不拥有 slot，不修改 ref count", 17, INK)
        _text(architecture, 0.95, 4.68, 11.35, 0.90, "PolicySignals  →  SAVERDecision  →  vLLM / 数据层执行  →  exact-applied feedback", 20, WHITE, True, PP_ALIGN.CENTER)
        band = architecture.shapes[-1]
        band.fill.solid(); band.fill.fore_color.rgb = TEAL; band.line.fill.background()
        _text(architecture, 1.35, 5.72, 10.55, 0.60, "未来 trace、phase 标签不进入策略输入；只有真实动作结果反馈连续前缀损失与恢复成本", 15, MUTED, False, PP_ALIGN.CENTER)
        _move_before(prs, architecture, _find_slide(prs, "整体架构与 vLLM 接入"))

    lmcache = _find_slide(prs, "LMCache 对照：低资源压力与失败边界")
    if lmcache is None:
        lmcache = _new_slide(prs, "LMCache 对照：低资源压力与失败边界", "23 · BASELINE DISCLOSURE")
        _text(lmcache, 0.82, 1.48, 5.55, 0.48, "独立基线，不是 SAVER 数据层", 21, TEAL, True)
        _text(lmcache, 0.82, 2.06, 5.55, 1.86, "官方 LMCache 0.4.7 wheel\n+ LMCacheConnectorV1 / 256-token chunk\n+ 公开最小 local-disk race patch\n不接入 Regret2、SAVER CPU/SSD manager", 16, INK)
        _text(lmcache, 6.92, 1.48, 5.30, 0.48, "本次是极严苛低资源配置", 21, TEAL, True)
        _text(lmcache, 6.92, 2.06, 5.30, 2.22, "CPU ≈ 453 MiB，SSD ≈ 528 MiB，并发 32\n单个 LMCache chunk ≈ 37.7 MiB\nCPU 仅容纳约十余个 chunk\n失败保留 N/A，不计入吞吐或命中", 16, INK)
        _text(lmcache, 0.92, 4.72, 11.32, 1.05, "Multi-turn / Mixed / Long Chat 均保留 N/A；Long Chat 已独立补跑，但 37.7 MiB 块持续无法分配且无可驱逐 candidate。该结论不外推到 LMCache 常规数 GiB CPU 配置。", 16, MUTED, False, PP_ALIGN.CENTER)
        _move_before(prs, lmcache, comparison)

    attribution = _find_slide(prs, "借鉴边界与本队增量")
    if attribution is None:
        attribution = _new_slide(prs, "借鉴边界与本队增量", "30 · ATTRIBUTION & ORIGINAL WORK")
        _text(attribution, 0.80, 1.48, 5.45, 0.50, "参考与借鉴", 22, TEAL, True)
        _text(attribution, 0.80, 2.08, 5.45, 2.65, "• vLLM / PagedAttention：allocator、APC、调度生命周期\n• LMCache：初赛分层数据移动原型与正式独立基线\n• LongBench、LMCache Bench、vLLM Bench：业务拓扑\n• 在线学习与异构内存相关论文：策略与分层设计参考", 16, INK)
        _text(attribution, 6.90, 1.48, 5.40, 0.50, "本队创新与增量", 22, TEAL, True)
        _text(attribution, 6.90, 2.08, 5.40, 2.65, "• 自研 SAVER connector、CPU primary、SSD tier 与 promotion\n• last-copy + tier-local 双专家 Regret2 闭环\n• vLLM 窄 victim hook 与请求集合抢占\n• 8+2 progressive workload、真实物理指标与统一 runner", 16, INK)
        _text(attribution, 1.05, 5.26, 11.05, 0.68, "初赛 LMCache-derived → 当前独立 SAVER 数据层；许可证、补丁和参考资料均在仓库公开", 17, MUTED, True, PP_ALIGN.CENTER)
        _move_before(prs, attribution, _find_slide(prs, "总结与展望"))

    ai = _find_slide(prs, "AI 辅助使用说明")
    if ai is None:
        ai = _new_slide(prs, "AI 辅助使用说明", "31 · RESPONSIBLE AI ASSISTANCE")
        _text(ai, 0.88, 1.48, 11.55, 1.72, "数据清理  ·  局部代码辅助  ·  论文/官方资料筛选\n辅助制图与排版  ·  实验监控与结果提取  ·  批量测试", 21, TEAL, True, PP_ALIGN.CENTER)
        _text(ai, 1.18, 3.55, 10.90, 1.20, "AI 作为批量处理、检索和实现助手；不替代队员理解赛题、冻结参数、决定架构、采信实验或完成最终提交。", 19, INK, True, PP_ALIGN.CENTER)
        _text(ai, 1.42, 5.16, 10.42, 0.80, "AI 产出的代码与材料进入相同的人工复核、聚焦测试和原生实验流程；无真实工件的建议不写成性能结论。", 16, MUTED, False, PP_ALIGN.CENTER)
        _move_before(prs, ai, _find_slide(prs, "总结与展望"))

    conclusion = _find_slide(prs, "总结与展望")
    _set_text(conclusion.shapes[7], "DDL-SAVER 将自研三级数据层与在线策略层闭环连接，并公开借鉴、AI 使用和实验边界")
    _set_text(conclusion.shapes[8], "数据层\nGPU / CPU / SSD\n完整迁移与恢复")
    _set_text(conclusion.shapes[9], "策略层\nlast-copy + 双专家 Regret2\n在线适应")
    _set_text(conclusion.shapes[10], "评测层\n8+2 Progressive WSS\n真实物理事件")
    _set_text(conclusion.shapes[11], "证据边界：单模型、单卡 5090D、固定 tier geometry；失败与 N/A 不跨场景平均掩盖。")

    _renumber(prs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
