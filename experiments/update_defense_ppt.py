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

    evidence = prs.slides[27]
    _set_text(evidence.shapes[2], "正式实验设置与证据边界")
    _set_text(evidence.shapes[3], "22 · NATIVE EVALUATION")
    _set_text(evidence.shapes[7], "同模型、同 trace、同 arrival、同 GPU block geometry 的逐场景原生对照")
    rows = (
        ("实验平台", "4 × RTX 5090D 32GB；Qwen3-4B；vLLM 0.23.0"),
        ("容量配置", "GPU / CPU / SSD = 160 / 192 / 224 blocks；每场 800 requests"),
        ("系统矩阵", f"8+2 × 4 系统；已获得 {total_count}/40 条可报告结果"),
        ("报告原则", f"SAVER 共 {saver_count}/10 场；no-reuse 仅报告开销，不跨场景平均"),
    )
    for index, (left, right) in enumerate(rows):
        _set_text(evidence.shapes[8 + index * 2], left)
        _set_text(evidence.shapes[9 + index * 2], right)

    comparison = prs.slides[28]
    _remove_after(comparison, 7)
    _set_text(comparison.shapes[2], "跨请求复用与有效上下文")
    _set_text(comparison.shapes[3], "23 · PREFIX REUSE & CAPACITY")
    _picture(comparison, args.figures / "cache-hit-rate.png", 0.55, 1.38, 6.15, 4.85)
    _picture(comparison, args.figures / "effective-context-factor.png", 6.72, 1.38, 6.02, 4.85)

    performance = prs.slides[29]
    _remove_after(performance, 7)
    _set_text(performance.shapes[2], "吞吐量与首 Token 延迟")
    _set_text(performance.shapes[3], "24 · THROUGHPUT & TTFT")
    _picture(performance, args.figures / "throughput.png", 0.55, 1.38, 6.15, 4.85)
    _picture(performance, args.figures / "mean-ttft.png", 6.72, 1.38, 6.02, 4.85)

    if len(prs.slides) > 31:
        guardrail = _find_slide(prs, "退化护栏：无信息差与无复用")
        if guardrail is None:
            before = _find_slide(prs, "请求抢占：集合规划降低无效重算") or prs.slides[-1]
            slide = _new_slide(prs, "退化护栏：无信息差与无复用", "27 · PERFORMANCE GUARDRAILS")
            _picture(slide, args.figures / "guardrail-overhead.png", 1.15, 1.30, 10.9, 5.65)
            _move_before(prs, slide, before)
            guardrail = slide
        for title, kicker in (
            ("退化护栏：无信息差与无复用", "27 · PERFORMANCE GUARDRAILS"),
            ("请求抢占：集合规划降低无效重算", "28 · PREEMPTION-AWARE SET PLANNING"),
            ("两个有效上下文指标必须分开", "29 · EFFECTIVE CONTEXT"),
            ("总结与展望", "30 · CONCLUSION"),
        ):
            slide = _find_slide(prs, title)
            if slide is not None:
                shape_index = 3 if title == "总结与展望" else 2
                _set_text(slide.shapes[shape_index], kicker)
                if title != "总结与展望" and len(slide.shapes) > 3:
                    duplicate = slide.shapes[3]
                    if getattr(duplicate, "text", "") == kicker:
                        duplicate._element.getparent().remove(duplicate._element)
        _renumber(prs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prs.save(args.output)
        return 0

    conclusion = prs.slides[-1]
    additions = []
    slide = _new_slide(prs, "外部访问延迟与资源占用", "25 · COST OF HIERARCHICAL REUSE")
    _picture(slide, args.figures / "external-access-latency.png", 0.55, 1.35, 6.15, 4.95)
    _picture(slide, args.figures / "resource-usage.png", 6.72, 1.35, 6.02, 4.95)
    additions.append(slide)

    slide = _new_slide(prs, "压力增长曲线与在线适应", "26 · PROGRESSIVE CAPACITY TRACE")
    _picture(slide, args.figures / "progressive-pressure.png", 0.48, 1.30, 7.38, 5.55)
    _picture(slide, args.figures / "saver-relative-gain.png", 7.87, 1.30, 4.98, 5.55)
    additions.append(slide)

    slide = _new_slide(prs, "退化护栏：无信息差与无复用", "27 · PERFORMANCE GUARDRAILS")
    _picture(slide, args.figures / "guardrail-overhead.png", 1.15, 1.30, 10.9, 5.65)
    additions.append(slide)

    slide = _new_slide(prs, "请求抢占：集合规划降低无效重算", "28 · PREEMPTION-AWARE SET PLANNING")
    _picture(slide, args.figures / "preemption-strategy.png", 0.68, 1.36, 8.0, 5.25)
    _text(slide, 9.0, 1.65, 3.35, 0.65, "总重算量", 16, MUTED, True)
    _text(slide, 9.0, 2.20, 3.35, 0.70, "7811 → 6445", 28, TEAL, True)
    _text(slide, 9.0, 3.12, 3.35, 0.65, "相对 Native 降低 17.5%", 16, INK, True)
    _text(slide, 9.0, 4.08, 3.35, 0.65, "抢占次数", 16, MUTED, True)
    _text(slide, 9.0, 4.62, 3.35, 0.70, "旧策略 7 → 集合规划 5", 19, INK, True)
    _text(slide, 9.0, 5.46, 3.35, 0.66, "Agent：4460 → 2149 tokens", 16, TEAL, True)
    additions.append(slide)

    slide = _new_slide(prs, "两个有效上下文指标必须分开", "29 · EFFECTIVE CONTEXT")
    _text(slide, 0.85, 1.65, 5.65, 0.55, "跨请求有效上下文扩展倍数", 22, TEAL, True)
    _text(slide, 0.85, 2.30, 5.65, 1.05, "同场景最大合格 reusable WSS\n÷ GPU-only vLLM APC 边界", 19, INK, True)
    _text(slide, 0.85, 3.68, 5.65, 1.10, "Progressive trace 一次覆盖从 GPU 内\n到三级容量与 overflow 的完整压力轴", 16, MUTED)
    _text(slide, 6.80, 1.65, 5.35, 0.55, "单请求最高有效上下文扩展倍数", 22, TEAL, True)
    _text(slide, 6.80, 2.34, 5.35, 0.84, "287 / 159 = 1.805×", 28, INK, True)
    _text(slide, 6.80, 3.54, 5.35, 1.22, "相对 native GPU-only 单请求容量；\n属于 active-KV 数据面能力，不与跨请求倍率相乘", 16, MUTED)
    additions.append(slide)

    for slide in additions:
        _move_before(prs, slide, conclusion)

    _set_text(conclusion.shapes[7], "DDL-SAVER 在 vLLM 原生数据面上实现了可恢复、可学习、可复核的三级 KV Cache")
    _set_text(conclusion.shapes[8], "数据能力\nGPU / CPU / SSD\n完整迁移与恢复")
    _set_text(conclusion.shapes[9], "策略能力\nlast-copy + 双专家 Regret2\n在线适应")
    _set_text(conclusion.shapes[10], "评测能力\n8+2 场景 + Progressive WSS\n真实物理事件")
    _set_text(conclusion.shapes[11], "证据边界：单模型、单卡 5090D、固定 tier geometry；失败与 N/A 不用跨场景平均掩盖。")

    _renumber(prs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
