#!/usr/bin/env python3
"""Generate DDL-SAVER project presentation — enriched version."""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR  = os.path.join(BASE_DIR, "experiments", "final_result", "figures")

# ── Color palette ──────────────────────────────────────────────
BG_DARK   = RGBColor(0x1A, 0x1A, 0x2E)
BG_CARD   = RGBColor(0x25, 0x25, 0x3A)
ACCENT    = RGBColor(0x00, 0xD2, 0xFF)
ACCENT2   = RGBColor(0x7C, 0x3A, 0xED)
GREEN     = RGBColor(0x10, 0xB9, 0x81)
ORANGE    = RGBColor(0xF5, 0x9E, 0x0B)
RED       = RGBColor(0xEF, 0x44, 0x44)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
GRAY      = RGBColor(0x94, 0x94, 0xB8)
MUTED     = RGBColor(0x60, 0x60, 0x7A)

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)

# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def add_bg(slide, color=BG_DARK):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color

def tb(slide, left, top, width, height, text, font_size=18,
       color=WHITE, bold=False, alignment=PP_ALIGN.LEFT):
    """Shortcut: add textbox."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = "Arial"
    p.alignment = alignment
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    return tf

def ml(slide, left, top, width, height, lines, font_size=16,
       color=WHITE, bold_first=False, ls=1.15):
    """Shortcut: add multiline textbox."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Arial"
        p.space_before = Pt(0)
        p.space_after = Pt(int(font_size * (ls - 1)))
        if bold_first and i == 0:
            p.font.bold = True
    return tf

def card(slide, left, top, width, height, color=BG_CARD):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid(); shape.fill.fore_color.rgb = color; shape.line.fill.background()
    return shape

def bar(slide, left, top, width, height, color=ACCENT):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                   Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid(); shape.fill.fore_color.rgb = color; shape.line.fill.background()
    return shape

def section_title(slide, title, subtitle=None, y=0.4):
    bar(slide, 0.6, y + 0.1, 0.06, 0.6, ACCENT)
    tb(slide, 1.0, y, 11, 0.7, title, font_size=34, bold=True)
    if subtitle:
        tb(slide, 1.0, y + 0.65, 11, 0.35, subtitle, font_size=15, color=GRAY)

def metric_card(slide, left, top, w, h, label, value, sub="", accent=ACCENT):
    """All internal text boxes positioned by h-relative ratios — no overlap."""
    card(slide, left, top, w, h)
    tb(slide, left + 0.2, top + 0.08, w - 0.4, 0.28, label, font_size=11, color=GRAY)
    val_top = top + h * 0.32
    tb(slide, left + 0.2, val_top, w - 0.4, h * 0.38, value, font_size=28, color=accent, bold=True)
    if sub:
        sub_top = top + h * 0.72
        tb(slide, left + 0.2, sub_top, w - 0.4, h - (sub_top - top) - 0.05,
           sub, font_size=9, color=MUTED)

def img_card(slide, img_name, left, top, width, height):
    """Add image with subtle border card."""
    card(slide, left - 0.05, top - 0.05, width + 0.1, height + 0.1, color=RGBColor(0x30, 0x30, 0x50))
    img_path = os.path.join(FIG_DIR, img_name)
    if os.path.exists(img_path):
        slide.shapes.add_picture(img_path, Inches(left), Inches(top), Inches(width), Inches(height))

def tbl_row(slide, left, top, cols, widths, font_size=13, header=False, color=None, bold=False):
    if color is None: color = ACCENT if header else WHITE
    if header: bold = True
    if header:
        tw = sum(widths)
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                    Inches(left), Inches(top), Inches(tw), Inches(0.38))
        bg.fill.solid(); bg.fill.fore_color.rgb = RGBColor(0x1E, 0x3A, 0x5F); bg.line.fill.background()
    x = left
    for i, (col, w) in enumerate(zip(cols, widths)):
        tb(slide, x + 0.05, top + 0.02, w - 0.1, 0.34, str(col),
           font_size=font_size, color=color, bold=bold,
           alignment=PP_ALIGN.CENTER if i > 0 else PP_ALIGN.LEFT)
        x += w


# ══════════════════════════════════════════════════════════════
# SLIDE 1 — TITLE
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
bar(s, 0.8, 2.0, 0.07, 1.2, ACCENT)
tb(s, 1.2, 1.8, 11, 1.2, "DDL-SAVER", font_size=54, bold=True)
tb(s, 1.2, 3.1, 11, 0.7, "数据驱动的异构层级化情境自适应 KVCache 存储管理系统", font_size=21, color=GRAY)
tb(s, 1.2, 4.0, 11, 0.5, "GPU-CPU-SSD 三级异构存储 · Ghost+FTRL 在线学习 · 透明 vLLM 集成", font_size=15, color=ACCENT)
tb(s, 1.2, 5.6, 5, 0.35, "MustSaveDDL  ·  华中科技大学", font_size=17, color=GRAY)
tb(s, 1.2, 6.0, 5, 0.35, "高致远  ·  沈茜琳  ·  李金轩", font_size=15, color=GRAY)
tb(s, 9.5, 5.8, 3.3, 0.35, "2026 全国大学生计算机系统能力大赛", font_size=11, color=GRAY, alignment=PP_ALIGN.RIGHT)
tb(s, 9.5, 6.15, 3.3, 0.35, "OS 功能挑战赛道 proj21", font_size=11, color=GRAY, alignment=PP_ALIGN.RIGHT)

# ══════════════════════════════════════════════════════════════
# SLIDE 2 — PROBLEM & OBJECTIVES
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "问题背景与项目目标", "PROBLEM & OBJECTIVES", y=0.4)

card(s, 0.6, 1.5, 5.6, 2.6)
tb(s, 1.0, 1.65, 5, 0.35, "▎核心问题", font_size=18, bold=True, color=ACCENT)
ml(s, 1.0, 2.15, 4.8, 1.8, [
    "▸ KV Cache 随上下文长度线性增长——每 token",
    "  产生 ~0.5-2MB 的 KV 数据",
    "▸ Agent / 工具调用 / 长文档场景下，",
    "  KV Cache 比模型权重更占显存",
    "▸ 单 GPU 显存有限（24GB），难以承载长上下文",
    "▸ 现有方案策略简单（LRU），缺少自适应学习",
    "▸ 缺乏 GPU→CPU→SSD 完整三级管理",
], font_size=13, color=GRAY, ls=1.2)

card(s, 6.8, 1.5, 5.9, 2.6)
tb(s, 7.2, 1.65, 5, 0.35, "▎项目目标", font_size=18, bold=True, color=GREEN)
objs = [
    ("透明集成", "vLLM KVConnectorBase_V1，零源码修改"),
    ("三级存储", "GPU → CPU → SSD 完整迁移闭环"),
    ("策略引擎", "Ghost+FTRL 在线学习自适应驱逐"),
    ("KVCache 压缩", "多 preset 量化，2-4× 存储压缩"),
]
for i, (t, d) in enumerate(objs):
    y = 2.1 + i * 0.48
    tb(s, 7.2, y, 1.6, 0.4, t, font_size=14, bold=True)
    tb(s, 8.9, y, 3.5, 0.4, d, font_size=13, color=GRAY)

tb(s, 0.6, 4.5, 12, 0.35, "▎赛题五维度评价", font_size=16, bold=True, color=ACCENT)
dims = ["性能提升", "系统开销", "通用性", "创新性", "工程质量"]
dim_desc = [
    "冷TTFT −14.6%\n吞吐 +7.2%",
    "CPU RSS≈0\n无文件序列化",
    "6上下文×8负载\n双环境兼容",
    "Ghost+FTRL\n在线学习闭环",
    "92单元测试\n完整复现文档",
]
for i in range(5):
    x = 0.6 + i * 2.5
    card(s, x, 5.0, 2.3, 2.1)
    tb(s, x + 0.2, 5.1, 2.0, 0.35, dims[i], font_size=15, bold=True)
    tb(s, x + 0.2, 5.6, 2.0, 1.2, dim_desc[i], font_size=12, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 3 — EXISTING SOLUTIONS & GAP ANALYSIS (NEW)
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "现有方案对比与需求分析", "EXISTING SOLUTIONS & GAP ANALYSIS", y=0.3)

# Comparison table
tb(s, 0.6, 1.3, 5, 0.35, "▎现有方案对比", font_size=16, bold=True, color=ACCENT)

comp_headers = ["方案", "存储层级", "驱逐策略", "压缩", "集成方式"]
comp_widths  = [1.8, 1.8, 2.2, 1.5, 2.8]
tbl_row(s, 0.8, 1.8, comp_headers, comp_widths, font_size=12, header=True)

comparisons = [
    ["vLLM APC",       "GPU only",    "LRU（GPU内）",       "无",       "内置（不可扩展）"],
    ["LMCache",        "CPU + SSD",   "LRU（简单）",        "无",       "KVConnector 插件"],
    ["SGLang RadixTree","GPU only",   "Radix 前缀匹配",     "无",       "内置"],
    ["InfiniGen等",    "CPU offload", "预取式（离线）",     "部分支持",  "修改推理框架"],
    ["DDL-SAVER",      "GPU+CPU+SSD", "Ghost+FTRL 在线学习","8/4/2-bit","KVConnector 透明"],
]
for i, row in enumerate(comparisons):
    is_saver = (i == len(comparisons) - 1)
    tbl_row(s, 0.8, 2.22 + i * 0.42, row, comp_widths, font_size=12,
            bold=is_saver, color=GREEN if is_saver else WHITE)

# Gap analysis on the right / below
tb(s, 0.6, 4.5, 12, 0.35, "▎现有方案的核心不足", font_size=16, bold=True, color=ORANGE)

gaps = [
    ("❌ 层级割裂", "APC 仅 GPU 内、LMCache 仅 CPU/SSD —— 没有任何方案实现 GPU→CPU→SSD 完整三级联动"),
    ("❌ 策略静态", "全部使用 LRU 或其变体 —— 无法从实际访问模式中学习，对对抗性 pattern 无鲁棒性"),
    ("❌ 无在线学习", "驱逐决策一旦做出便无反馈 —— 缺少 \"驱逐→重访问→修正\" 的闭环机制"),
    ("❌ 无压缩集成", "KV Cache 压缩与存储管理分离 —— 缺乏根据存储压力动态选择压缩级别的能力"),
    ("❌ 可解释性差", "现有驱逐策略是黑盒 —— 无法解释为何某个 block 被保留而另一个被逐出"),
]
for i, (title, desc) in enumerate(gaps):
    y = 4.95 + i * 0.48
    card(s, 0.8, y, 11.7, 0.4, color=RGBColor(0x2A, 0x2A, 0x3E))
    tb(s, 1.0, y + 0.05, 3.0, 0.3, title, font_size=13, bold=True, color=ORANGE)
    tb(s, 4.1, y + 0.05, 8.3, 0.3, desc, font_size=11, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 4 — ARCHITECTURE
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "系统架构总览", "SYSTEM ARCHITECTURE", y=0.3)

layers = [
    ("vLLM 0.23.0  —  Scheduler / Worker / PagedAttention", ACCENT2, 16),
    ("KVConnectorBase_V1  接口层", ACCENT, 16),
    ("SAVERConnectorV2  —  save / load / gating / scheduler_patch", ACCENT, 15),
    ("控制面:  Catalog 状态机 · Policy Engine 准入 · Coordinator 驱逐协调 · Ghost+FTRL · 8维评分 · 分级保护", GREEN, 14),
    ("数据面:  Packed KV_2LTD · MLT 多层传输 · BatchedCppCopy · CpuTensorPayloadStore · PinMemoryAllocator", ORANGE, 14),
    ("KVCache 压缩:  per_tensor / per_channel / per_token / KIVI  —  8-bit · 4-bit · 2-bit", ACCENT, 14),
    ("三级存储:  GPU VRAM  ←→  CPU Memory (页锁定)  ←→  SSD Storage", RGBColor(0xEC, 0x48, 0x99), 16),
]
for i, (text, color, fs) in enumerate(layers):
    y = 1.35 + i * 0.85
    card(s, 0.8, y, 11.7, 0.75)
    bar(s, 0.8, y, 0.05, 0.75, color)
    tb(s, 1.15, y + 0.15, 11.1, 0.45, text, font_size=fs, color=color, bold=(i in [0, 1, 6]))

# ══════════════════════════════════════════════════════════════
# SLIDE 5 — Ghost+FTRL
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "核心创新：Ghost+FTRL 在线驱逐学习", "CORE INNOVATION: GHOST TRACKER + FTRL LEARNER", y=0.3)

steps = [
    ("① 8维评分驱逐", "shared / complete / chain\nrecency / frequency\ncost / phase / size"),
    ("② Ghost 记录", "被逐出块进入\nGhostTracker 队列\n（pop-once 机制）"),
    ("③ Ghost 命中", "后续请求重访问\n→ 产生反事实\n→ 维度级 blame"),
    ("④ FTRL 更新", "按 prefix / body /\ndecode 三组\n独立调整权重"),
    ("⑤ 下次更智能", "学会保护真正\n重要的 KV 块\nscore 更准确"),
]
for i, (title, desc) in enumerate(steps):
    x = 0.5 + i * 2.55
    card(s, x, 1.35, 2.3, 2.8)
    bar(s, x, 1.35, 2.3, 0.04, ACCENT)
    tb(s, x + 0.15, 1.5, 2.0, 0.65, title, font_size=15, bold=True, color=ACCENT)
    tb(s, x + 0.15, 2.3, 2.0, 1.6, desc, font_size=11, color=GRAY)
    if i < 4:
        tb(s, x + 2.3, 2.4, 0.25, 0.4, "▸", font_size=22, color=ACCENT, bold=True)

card(s, 0.5, 4.55, 12.3, 2.6)
tb(s, 1.0, 4.7, 11, 0.4, "▎实测在线学习运行数据（Qwen3-4B, multi_round, ctx=1024-10240）", font_size=16, bold=True, color=ACCENT)
stats_cols = [
    ("Ghost Hits\n17,694 次", "覆盖 shared / chain /\nfrequency / cost / phase /\nsize 六个维度"),
    ("FTRL 权重更新\n125 轮", "按 prefix / body / decode\n三组独立学习\n每次 ghost hit 触发更新"),
    ("Admission 拒绝\n2,334,960 次", "93-95% 拒绝率\n有效过滤无效 save/load\n保护 CPU 带宽"),
]
for i, (big, detail) in enumerate(stats_cols):
    x = 1.2 + i * 4.0
    tb(s, x, 5.25, 3.5, 0.7, big, font_size=17, bold=True, color=GREEN if i == 0 else ACCENT)
    tb(s, x, 6.05, 3.5, 1.0, detail, font_size=12, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 6 — COMPRESSION
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "KVCache 压缩", "KV CACHE COMPRESSION", y=0.3)

card(s, 0.6, 1.25, 5.3, 1.4)
tb(s, 0.95, 1.35, 4.6, 0.3, "▎量化方法", font_size=15, bold=True, color=ACCENT)
ml(s, 0.95, 1.7, 4.6, 0.85, [
    "▸ per_tensor / per_channel / per_token / KIVI",
    "▸ 8-bit · 4-bit · 2-bit 精度  |  纯 PyTorch",
], font_size=12, color=GRAY, ls=1.2)

card(s, 6.3, 1.25, 6.4, 1.4)
tb(s, 6.65, 1.35, 5.8, 0.3, "▎80 配置压缩矩阵关键发现", font_size=15, bold=True, color=GREEN)
ml(s, 6.65, 1.7, 5.8, 0.85, [
    "▸ 全部 exact_match=true  ·  冷TTFT波动±4ms  ·  2-4×存储压缩",
    "▸ per_tensor 8-bit 吞吐最高 +1.9%  ·  int8 是唯一安全策略",
], font_size=12, color=GRAY, ls=1.2)

CHART_W, CHART_H = 9.5, 4.27
chart_x = (13.333 - CHART_W) / 2
img_card(s, "compression_analysis.png", chart_x, 2.85, CHART_W, CHART_H)

# ══════════════════════════════════════════════════════════════
# SLIDE 7 — CORE RESULTS
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
bar(s, 0.6, 0.2, 0.06, 0.45, ACCENT)
tb(s, 0.9, 0.15, 11, 0.45, "核心性能结果：冷 TTFT 与吞吐", font_size=28, bold=True)
tb(s, 0.9, 0.58, 11, 0.25,
    "Qwen3-4B @ RTX 4090, 1024-10240 tokens, multi_round, gpu_util=0.40  |  SAVER vs LMCache vs Native",
    font_size=11, color=GRAY)

CW, CH = 3.0, 1.25
metric_card(s, 0.6, 0.95, CW, CH, "冷 TTFT (vs LMCache)", "−14.6%", "@10240: −110ms (−16.1%)", GREEN)
metric_card(s, 3.85, 0.95, CW, CH, "吞吐提升 (vs LMCache)", "+7.2%", "@10240: +9.4% 峰值", GREEN)
metric_card(s, 7.1, 0.95, CW, CH, "温缓存命中率（校准）", "98%", "Round1后稳态持平 @60ms", ACCENT)
metric_card(s, 10.35, 0.95, 2.6, CH, "正确性", "100%", "全部 exact_match ✓", ACCENT)

img_card(s, "cold_ttft_by_context.png", 0.6, 2.45, 6.05, 3.55)
img_card(s, "throughput_by_context.png", 6.9, 2.45, 6.05, 3.55)

tb(s, 0.6, 6.05, 12, 0.35,
    "冷 TTFT：SAVER 优势随上下文增大（−10ms @1K → −110ms @10K）  |  "
    "吞吐：SAVER 全线优于 LMCache（+4.2% ~ +9.4%），在长上下文端趋近 Native 性能",
    font_size=12, color=MUTED, alignment=PP_ALIGN.CENTER)

card(s, 0.6, 6.5, 12.1, 0.85)
tbl_row(s, 0.9, 6.55, ["上下文", "1024", "2048", "4096", "6144", "8192", "10240"],
        [1.5, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3], font_size=11, header=True)
tbl_row(s, 0.9, 6.93,
    ["SAVER vs LMCache", "冷−10ms/吞吐+4.8%", "冷−31ms/吞吐+8.5%",
     "冷−46ms/吞吐+7.5%", "冷−46ms/吞吐+4.2%",
     "冷−74ms/吞吐+7.6%", "冷−110ms/吞吐+9.4%"],
    [1.5, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3], font_size=10, bold=True, color=GREEN)

# ══════════════════════════════════════════════════════════════
# SLIDE 8 — CACHE HIT + SAVER GAIN
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
bar(s, 0.6, 0.2, 0.06, 0.45, ACCENT)
tb(s, 0.9, 0.15, 11, 0.45, "缓存命中率与性能增益分析", font_size=28, bold=True)
tb(s, 0.9, 0.58, 11, 0.25,
    "校准：同 prompt 长度冷热 TTFT 直接对比（ctx=1024/4096/10240），消除基线 bias  |  SAVER 98% vs LMCache 99%（稳态持平）",
    font_size=11, color=GRAY)

img_card(s, "cache_hit_rate_by_context.png", 0.6, 1.05, 6.05, 3.5)
img_card(s, "saver_gain_vs_lmcache.png", 6.9, 1.05, 5.85, 2.6)

AC_Y, AC_H = 4.75, 2.5
card(s, 0.6, AC_Y, 6.05, AC_H)
tb(s, 0.95, AC_Y + 0.12, 5.3, 0.3, "▎缓存命中率分析", font_size=15, bold=True, color=ACCENT)
ml(s, 0.95, AC_Y + 0.5, 5.3, 1.85, [
    "▸ SAVER 校准命中率 98%，LMCache 99%",
    "▸ 1% 差距仅来自 Round 1 首次 CPU 回填 + 策略引擎开销",
    "▸ Round 2+ 稳态: SAVER warm TTFT ≈ 60ms，与 LMCache 持平",
    "▸ 结论: Ghost/FTRL/catalog 开销仅首轮可见，稳态零差异",
], font_size=12, color=GRAY, ls=1.2)

card(s, 6.9, AC_Y, 5.85, AC_H)
tb(s, 7.25, AC_Y + 0.12, 5.2, 0.3, "▎SAVER vs LMCache 增益分析", font_size=15, bold=True, color=GREEN)
ml(s, 7.25, AC_Y + 0.5, 5.2, 1.85, [
    "▸ 冷 TTFT 改善: 9.8% ~ 19.4%（上下文越大优势越明显）",
    "▸ 吞吐改善: 4.2% ~ 9.4%（全程正向，长上下文更优）",
    "▸ 10240 tokens 峰值: 冷TTFT −110ms(−16.1%), 吞吐 +574 tok/s(+9.4%)",
    "▸ Native vLLM 无 KV 管理开销 = 性能上界参考",
], font_size=12, color=GRAY, ls=1.2)

# ══════════════════════════════════════════════════════════════
# SLIDE 9 — DEVELOPMENT JOURNEY (NEW)
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "开发历程：从模拟器到真实系统", "DEVELOPMENT JOURNEY: FROM SIMULATOR TO PRODUCTION", y=0.3)

phases = [
    ("P1", "模拟器原型", "构建 KVCache block、tier、\neviction、workload 抽象\n验证三级存储可行性", ACCENT2),
    ("P2", "vLLM 基线验证", "Qwen+vLLM+LMCache 环境\n确认 Connector 为集成切入点\n区分 APC 命中 ≠ SAVER 命中", ACCENT),
    ("P3", "Connector V1", "打通文件 payload 路径\ncontent-hash BlockKey\n正命中 = 真实 payload 可回填", ACCENT),
    ("P4", "真实系统审计", "清理策略收益 attribution\n严格验证口径\n不修改 vLLM 源码", ORANGE),
    ("P5", "Payload & 命中", "per-layer 文件 payload\nmanifest 元数据\n缺失层检测 + 加载计划", ACCENT),
    ("P6", "Benchmark 矩阵", "50 配置矩阵\nSAVER/LMCache/Native 对比\n多 workload + 上下文扩展", ACCENT),
    ("P7", "V2 控制面", "进程级共享 Catalog\nGhostTracker/FTRL 单例\n准入门控 + 分级保护", GREEN),
    ("P8", "V2 数据面 & 统一", "Packed KV_2LTD · MLT\nBatchedCppCopy · 压缩\ndirect packed save 单次保存", GREEN),
]
for i, (label, title, desc, color) in enumerate(phases):
    x = 0.4 + (i % 4) * 3.2
    y = 1.35 + (i // 4) * 2.95
    card(s, x, y, 3.0, 2.7)
    bar(s, x, y, 3.0, 0.04, color)
    tb(s, x + 0.15, y + 0.1, 0.6, 0.3, label, font_size=14, bold=True, color=color)
    tb(s, x + 0.8, y + 0.1, 2.0, 0.3, title, font_size=15, bold=True)
    tb(s, x + 0.15, y + 0.55, 2.7, 2.0, desc, font_size=11, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 10 — KEY ENGINEERING CHALLENGES (NEW)
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "关键工程挑战与解决方案", "KEY ENGINEERING CHALLENGES & FIXES", y=0.3)

challenges = [
    ("Bug 13: GPU 饥饿", "max_model_len 过大 → max_num_seqs 上限 4 → GPU 永不填满 → SAVER 不保存 → Ghost+FTRL 饿死",
     "缩小 max_model_len 到 clen+olen+64，动态 max_num_seqs（目标 GPU>85%）"),
    ("Bug 14: Ghost 跨实例隔离", "vLLM 为 scheduler/worker 创建不同 Connector → GhostTracker 独立 → 驱逐在 A、检测在 B → 从未命中",
     "GhostTracker 和 FTRLLearner 改为类级别共享单例（SAVEREvictionEngine）"),
    ("Bug 19: 双指标困境", "GPU=0.40 exact=false（快但错）；GPU=0.50 warmTTFT=1944ms（对但慢，比 LMCache 慢 25×）",
     "跳过已存储 block 重复保存 + 按位置分级保护 + GPU<0.45 退化为确定性 LRU"),
    ("Bug 20: Ghost 三连阻断", "① catalog 过滤掉未完成 block → 无驱逐候选；② ghost 检测函数零引用；③ workload 每轮唯一 block → 无重访",
     "移除 is_ready 过滤 + 在 catalog miss 路径加 ghost 检查 + workload 加 ghost_probe 阶段"),
    ("Bug 14b: 压缩层序错位", "save 按字母序存层 [0,1,10,11,...,19,2,...]；load 按插入序读 → 第 2 层起数据全错 → exact_match 全部 False",
     "加载端也用 sorted(layer_names) 构建索引映射，与保存端一致"),
    ("Bug 21: 加载路径从未触发", "_pending_loads 始终为空 → MLT H2D 从未调用 → cache_hit_rate=0 → coldTTFT ~200ms",
     "catalog 回退到 payload 直接查询 + 延迟 .cpu() 到 wait_for_save + MLT D2H bulk save"),
]
for i, (title, cause, fix) in enumerate(challenges):
    y = 1.3 + i * 0.98
    card(s, 0.6, y, 12.1, 0.9)
    bar(s, 0.6, y, 0.05, 0.9, ORANGE)
    tb(s, 0.95, y + 0.08, 3.2, 0.28, title, font_size=13, bold=True, color=ORANGE)
    tb(s, 4.3, y + 0.05, 4.0, 0.4, "原因: " + cause, font_size=10, color=GRAY)
    tb(s, 8.5, y + 0.05, 4.0, 0.4, "修复: " + fix, font_size=10, color=GREEN)

# ══════════════════════════════════════════════════════════════
# SLIDE 11 — WORKLOAD & ADVERSARIAL
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "工作负载与对抗验证", "WORKLOAD & ADVERSARIAL VALIDATION", y=0.3)

card(s, 0.6, 1.4, 5.8, 5.5)
tb(s, 1.0, 1.55, 5, 0.35, "▎8 种 Workload 覆盖", font_size=17, bold=True, color=ACCENT)
tb(s, 1.0, 2.05, 5, 0.3, "常规负载", font_size=14, bold=True, color=WHITE)
regular = [
    "multi_round   — 多轮重复请求（主矩阵）",
    "multi_turn    — 多轮对话",
    "rag           — 长文档 RAG",
    "agent         — Agent 工具调用",
    "beam_search   — Beam Search 解码",
    "zipf_stress   — Zipf 分布压力测试",
]
for i, line in enumerate(regular):
    tb(s, 1.0, 2.4 + i * 0.38, 5, 0.35, f"▸ {line}", font_size=12, color=GRAY)

card(s, 6.9, 1.4, 5.8, 5.5)
tb(s, 7.3, 1.55, 5, 0.35, "▎3 种对抗模式", font_size=17, bold=True, color=ORANGE)
adv_items = [
    ("prefix_fork", "共享前缀分叉", "测试 prefix 保护机制\n验证 Ghost 能否识别关键前缀"),
    ("recency_trap", "周期性重访旧块", "测试 LRU 退化下策略鲁棒性\n验证 FTRL 能否适应非平稳模式"),
    ("hot_prefix_noise", "热门 prefix + 一次性噪声", "测试 Admission 门控过滤\n验证噪声不污染 Ghost 反馈"),
]
for i, (name, title, desc) in enumerate(adv_items):
    y = 2.05 + i * 1.5
    card(s, 7.3, y, 5.0, 1.35, color=RGBColor(0x2A, 0x2A, 0x40))
    tb(s, 7.5, y + 0.1, 4.5, 0.3, f"{name}", font_size=12, color=ORANGE)
    tb(s, 7.5, y + 0.4, 4.5, 0.25, title, font_size=14, bold=True)
    tb(s, 7.5, y + 0.7, 4.5, 0.55, desc, font_size=11, color=GRAY)

tb(s, 0.6, 7.05, 12, 0.3,
    "所有 workload + 对抗模式均通过 exact_match=true 验证  ·  覆盖 1024 / 2048 上下文  ·  saver-v2 / lmcache-cpu / native 三模式对比",
    font_size=11, color=MUTED, alignment=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════
# SLIDE 12 — ABLATION
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "消融实验设计", "ABLATION STUDY DESIGN", y=0.3)

tb(s, 0.8, 1.3, 11, 0.35,
    "已规划 5 组消融配置（configs/ablation/），用于量化各组件的独立贡献",
    font_size=14, color=GRAY)

ablations = [
    ("ghost_ftrl_off", "关闭 Ghost+FTRL 在线学习", "退化为静态 8 维评分 → 量化 FTRL 在线学习的增量收益", ACCENT2),
    ("gate_off",        "关闭 Admission 准入门控", "所有 save/load 请求通过 → 量化门控对 CPU 带宽保护的价值", ORANGE),
    ("force_off",       "关闭强制驱逐", "仅 catalog 压力触发 → 量化强制驱逐对 Ghost 反馈的影响", ACCENT),
    ("no_mlt",          "关闭 MLT 多层传输", "仅 per-layer fallback → 量化 packed+MLT 数据面加速效果", GREEN),
    ("lru_baseline",    "纯 LRU 基线", "8 维评分退化为仅 recency → 量化多维评分 vs 简单 LRU 差距", GRAY),
]
for i, (key, title, desc, color) in enumerate(ablations):
    y = 1.85 + i * 1.05
    card(s, 1.0, y, 11.3, 0.92)
    bar(s, 1.0, y, 0.05, 0.92, color)
    tb(s, 1.35, y + 0.08, 3.0, 0.3, f"configs/ablation/{key}.yaml", font_size=11, color=GRAY)
    tb(s, 1.35, y + 0.38, 3.5, 0.35, title, font_size=16, bold=True)
    tb(s, 5.5, y + 0.38, 6.5, 0.35, desc, font_size=13, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 13 — ENGINEERING QUALITY
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "工程质量与开发保障", "ENGINEERING QUALITY", y=0.3)

items = [
    ("测试体系", "92 个单元测试全部通过\n覆盖 block / catalog / policy /\nstorage / compression / connector"),
    ("复现体系", "smoke → matrix → final-matrix\n三级 benchmark 验证\n完整复现文档 + 一键脚本"),
    ("代码规范", "LMCache-derived Apache-2.0\n边界清晰标注\nsitecustomize.py 无侵入注册"),
    ("双环境", "WSL2 (RTX 4060) + 原生 Linux\n(RTX 4090) 均验证通过\nMLT 自动检测 + fallback"),
    ("可观测", "SAVERMetrics 全链路追踪\nGhost / FTRL / Admission /\nEviction 指标实时 dump"),
    ("文档体系", "README + design + reproduction\n+ BENCHMARK_PITFALLS\n+ progress 日志 + AI 披露"),
]
for i, (title, desc) in enumerate(items):
    x = 0.5 + (i % 3) * 4.2
    y = 1.4 + (i // 3) * 2.85
    card(s, x, y, 3.9, 2.6)
    bar(s, x, y, 3.9, 0.04, ACCENT)
    tb(s, x + 0.25, y + 0.15, 3.4, 0.35, title, font_size=17, bold=True)
    tb(s, x + 0.25, y + 0.65, 3.4, 1.7, desc, font_size=12, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 14 — LIMITATIONS & FUTURE
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
section_title(s, "不足与展望", "LIMITATIONS & FUTURE WORK", y=0.3)

card(s, 0.6, 1.4, 5.8, 5.5)
tb(s, 1.0, 1.55, 5, 0.35, "当前不足", font_size=18, bold=True, color=ORANGE)
limitations = [
    "SSD 路径长时间压测不充分",
    "Ghost 产量在短 benchmark 中偏低",
    "Cross-process 指标采集有延迟",
    "多模型覆盖有限（仅 Qwen3-4B）",
    "消融实验已规划但未执行",
    "MLT 在 WSL2 下不可用（WDDM 限制）",
]
for i, line in enumerate(limitations):
    tb(s, 1.0, 2.1 + i * 0.55, 5, 0.5, f"▸ {line}", font_size=13, color=GRAY)

card(s, 6.9, 1.4, 5.8, 5.5)
tb(s, 7.3, 1.55, 5, 0.35, "可改进方向", font_size=18, bold=True, color=GREEN)
future_items = [
    "在线压缩决策（低压 8-bit / 高压 4-bit）",
    "基于历史模式的预取策略",
    "多 GPU 张量并行支持",
    "接入 Prometheus / Grafana 可观测性",
    "LLaMA / Mistral 等多模型族验证",
    "持久化恢复（vLLM 重启后从 SSD 恢复）",
]
for i, line in enumerate(future_items):
    tb(s, 7.3, 2.1 + i * 0.55, 5, 0.5, f"▸ {line}", font_size=13, color=GRAY)

# ══════════════════════════════════════════════════════════════
# SLIDE 15 — SUMMARY
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(s)
bar(s, 0.8, 1.2, 0.07, 1.5, ACCENT)
tb(s, 1.2, 1.1, 11, 0.9, "总结", font_size=42, bold=True)
tb(s, 1.2, 1.95, 11, 0.4, "SUMMARY", font_size=18, color=GRAY)

card(s, 1.0, 2.7, 11.3, 1.5)
tb(s, 1.4, 2.8, 10.5, 0.35, "系统能力", font_size=17, bold=True, color=ACCENT)
ml(s, 1.4, 3.2, 10.5, 0.9, [
    "GPU-CPU-SSD 三级异构 KV Cache 管理  ·  vLLM KVConnectorBase_V1 透明集成  ·  Ghost+FTRL 在线学习",
    "8 维可解释评分 + 准入门控 + 分级保护  ·  Packed KV_2LTD + MLT + BatchedCppCopy 数据面优化  ·  KVCache 多 preset 压缩",
], font_size=13, color=GRAY, ls=1.3)

card(s, 1.0, 4.5, 11.3, 1.5)
tb(s, 1.4, 4.6, 10.5, 0.35, "关键结果", font_size=17, bold=True, color=GREEN)
ml(s, 1.4, 5.0, 10.5, 0.9, [
    "冷 TTFT −14.6% · 吞吐 +7.2% (vs LMCache)  ·  温缓存命中率 98%（校准） · 100% exact_match",
    "8 种 workload（含 3 种对抗模式）  ·  80 配置压缩矩阵  ·  92 单元测试  ·  完整复现文档",
], font_size=13, color=GRAY, ls=1.3)

tb(s, 1.2, 6.3, 5, 0.35, "MustSaveDDL  ·  华中科技大学", font_size=17, color=GRAY)
tb(s, 1.2, 6.7, 5, 0.35, "高致远  ·  沈茜琳  ·  李金轩  ·  2026", font_size=14, color=GRAY)

# ── Save ──────────────────────────────────────────────────────
output_path = os.path.join(BASE_DIR, "DDL-SAVER_Presentation.pptx")
prs.save(output_path)
print(f"✓ PPT saved to: {output_path}")
print(f"  Slides: {len(prs.slides)}")
print(f"  Charts embedded: 5")
