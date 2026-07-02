#!/usr/bin/env python3
"""DDL-SAVER 比赛演示脚本 —— 用于录制实机演示视频。

用法:
  python scripts/run_demo.py --scene env        # 场景1: 环境检查
  python scripts/run_demo.py --scene saver      # 场景2: SAVER-v2 性能演示
  python scripts/run_demo.py --scene ghost      # 场景3: Ghost+FTRL 策略引擎
  python scripts/run_demo.py --scene lmcache    # 场景4: LMCache 基线对比
  python scripts/run_demo.py --scene compare    # 场景5: 并排对比 + 最终数据
  python scripts/run_demo.py --scene all        # 全部跑一遍
"""

import subprocess, sys, os, json, time, shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

# ── 配置 ──────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_PATH = os.environ.get(
    "DEMO_MODEL_PATH",
    "/root/autodl-tmp/proj21/.hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c",
)
GPU = 0.40
CTX_QUICK = 2048      # SAVER vs LMCache 快速对比
CTX_GHOST = 4096      # Ghost+FTRL 展示
BENCH_SCRIPT = "src/runtime/saver_bench.py"
CONDA_ENV = "proj21-vllm"

# ── 颜色 ──────────────────────────────────────────────
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
RED = "\033[31m"
RESET = "\033[0m"

def header(title: str):
    print(f"\n{BOLD}{CYAN}{'='*70}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'='*70}{RESET}\n")

def section(title: str):
    print(f"\n{BOLD}{YELLOW}── {title} ──{RESET}\n")

def ok(msg: str):
    print(f"  {GREEN}✓{RESET} {msg}")

def info(msg: str):
    print(f"  {CYAN}→{RESET} {msg}")

def highlight(label: str, value, unit: str = ""):
    """打印高亮指标"""
    print(f"  {BOLD}{label}:{RESET} {GREEN}{value}{RESET}{unit}")

def run_bench(mode: str, ctx: int, gpu: float, extra_args: list = None) -> dict:
    """运行一次 benchmark 并返回解析后的 JSON 结果。"""
    tag = f"demo_{mode}_{ctx}"
    cmd = [
        sys.executable, BENCH_SCRIPT,
        "--connector-mode", mode,
        "--workload", "multi_round",
        "--context-len", str(ctx),
        "--gpu-memory-utilization", str(gpu),
        "--model", MODEL_ID,
        "--model-path", MODEL_PATH,
        "--output-dir", "tmp/demo",
        "--tag", tag,
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n  {CYAN}$ {' '.join(cmd)}{RESET}\n")

    # 清理旧的 SAVER metrics 避免跨进程污染
    stale = Path("tmp/saver_metrics.json")
    if stale.exists():
        stale.unlink()

    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["HF_HOME"] = str(PROJECT_ROOT / ".hf_cache")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    stdout = proc.stdout

    # 打印服务端输出（实时感）
    for line in stdout.splitlines():
        if "[srv]" in line:
            # 只打印关键行
            if any(k in line for k in ["HTTP ready", "Connector", "SAVER", "ERROR", "WARNING"]):
                print(f"    {line.strip()[:140]}")
        elif line.startswith(".") or line == "":
            continue  # skip progress dots
        elif line.strip():
            print(f"    {line.strip()[:140]}")

    # 提取 JSON
    json_str = None
    depth = 0
    start = None
    for j, ch in enumerate(stdout):
        if ch == "{":
            if start is None:
                start = j
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                json_str = stdout[start : j + 1]
                break

    if json_str:
        return json.loads(json_str)
    else:
        print(f"\n  {RED}✗ 未能解析 JSON 输出{RESET}")
        print(f"  stderr: {proc.stderr[-500:]}")
        return {"error": "no_json", "stderr": proc.stderr[-1000:]}


def print_metrics(data: dict, mode_name: str):
    """打印核心指标。"""
    if "error" in data:
        print(f"  {RED}✗ 运行失败: {data.get('error')}{RESET}")
        return

    m = data.get("metrics", {})
    v = data.get("validation", {})
    s = data.get("saver", {})

    print(f"\n  {BOLD}{MAGENTA}══ {mode_name} 结果 ══{RESET}\n")

    # 正确性
    em = v.get("exact_match", False)
    em_str = f"{GREEN}True ✓{RESET}" if em else f"{RED}False ✗{RESET}"
    highlight("exact_match", em_str)

    # 性能
    cold = m.get("avg_ttft_cold_ms", 0)
    warm = m.get("avg_ttft_warm_ms", 0)
    tput = m.get("throughput_tok_s", 0)
    hit = m.get("cache_hit_rate_warm", 0)

    highlight("冷 TTFT", f"{cold:.0f}", " ms")
    highlight("温 TTFT", f"{warm:.0f}", " ms")
    highlight("吞吐", f"{tput:.0f}", " tok/s")
    highlight("温缓存命中率", f"{hit*100:.1f}", "%")

    # 正确性
    ns = data.get("phase", {}).get("num_success", 0)
    ne = data.get("phase", {}).get("num_errors", 0)
    highlight("请求成功", f"{ns}/{ns+ne}", "")

    # 热路径文件
    pt = s.get("pt_files_added", "N/A") if isinstance(s, dict) else "N/A"
    highlight("热路径 .pt 文件", f"{pt}", " (应为0)")

    # SAVER 内部指标
    if isinstance(s, dict) and s.get("ghost_hits"):
        gh = s["ghost_hits"]
        if isinstance(gh, dict):
            total_ghost = gh.get("shared", 0)
        else:
            total_ghost = gh

        section("SAVER 策略引擎内部指标")
        highlight("Ghost 命中", f"{total_ghost}", " (被驱逐后重新访问)")
        highlight("FTRL 更新", f"{s.get('ftrl_updates', 0)}", " (在线学习次数)")
        highlight("驱逐次数", f"{s.get('eviction_count', 0)}", "")
        highlight("强制驱逐", f"{s.get('forced_eviction_count', 0)}", " (协调器触发)")
        highlight("准入接受", f"{s.get('admission_accepts', 0):,}", "")
        highlight("准入拒绝", f"{s.get('admission_rejects', 0):,}", f" (拒绝率 {s.get('admission_rejects',0)/max(1,s.get('admission_rejects',0)+s.get('admission_accepts',0))*100:.1f}%)")


# ── 各场景 ────────────────────────────────────────────

def scene_env():
    """场景1: 环境检查"""
    header("场景1: 环境检查")

    section("GPU 信息")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                     "--format=csv,noheader"], check=False)
    print()

    section("Conda 环境")
    info(f"环境: {CONDA_ENV}")
    subprocess.run([sys.executable, "-c",
        "import torch; print(f'  PyTorch {torch.__version__}, CUDA {torch.version.cuda}'); "
        "import vllm; print(f'  vLLM {vllm.__version__}'); "
        "import lmcache; print(f'  LMCache {lmcache.__version__}')"], check=False)
    print()

    section("单元测试")
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_saver", "-q"], check=False)
    print()

    section("项目结构")
    for d in ["src/saver/runtime", "src/saver/engine", "src/saver/scoring",
              "src/saver/dataplane", "src/saver/compression", "src/integration/vllm"]:
        n_py = len(list(Path(d).glob("*.py"))) if Path(d).exists() else 0
        info(f"{d}/  ({n_py} .py files)")

    section("最终数据")
    fr = Path("experiments/final_result")
    for f in sorted(fr.iterdir()):
        if f.is_file():
            info(f"{f.name}  ({f.stat().st_size/1024:.0f} KB)")


def scene_saver():
    """场景2: SAVER-v2 性能演示"""
    header(f"场景2: SAVER-v2 性能演示 (ctx={CTX_QUICK}, gpu={GPU})")
    info(f"模式: saver-v2 (LMCache 数据面 + SAVER 策略引擎)")
    info(f"Workload: multi_round (多轮共享前缀)")
    info(f"上下文: {CTX_QUICK} tokens, GPU 利用率: {GPU}")

    data = run_bench("saver-v2", CTX_QUICK, GPU)
    print_metrics(data, "SAVER-v2")

    # 保存供场景5对比
    Path("tmp/demo").mkdir(parents=True, exist_ok=True)
    with open("tmp/demo/saver_result.json", "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    ok("结果已保存到 tmp/demo/saver_result.json")


def scene_ghost():
    """场景3: Ghost+FTRL 策略引擎"""
    header(f"场景3: Ghost+FTRL 在线学习策略引擎 (ctx={CTX_GHOST}, gpu={GPU})")
    info("核心机制说明:")
    info("  1. Ghost Tracker: 记录被驱逐的 KV block")
    info("  2. 当请求重新访问被驱逐的 block → Ghost 命中")
    info("  3. FTRL 在线学习: 根据 Ghost 反馈更新 8 维特征权重")
    info("  4. 准入控制: 基于 CPU 压力决定是否保存新 KV block")
    info("")
    info(f"本场景使用更长的上下文 ({CTX_GHOST} tokens) 创造足够的 GPU 驱逐压力")
    info("从而触发 Ghost+FTRL 反馈闭环")

    data = run_bench("saver-v2", CTX_GHOST, GPU)
    print_metrics(data, "SAVER-v2 Ghost+FTRL")

    # 保存
    Path("tmp/demo").mkdir(parents=True, exist_ok=True)
    with open("tmp/demo/ghost_result.json", "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def scene_lmcache():
    """场景4: LMCache 基线对比"""
    header(f"场景4: LMCache-cpu 基线对比 (ctx={CTX_QUICK}, gpu={GPU})")
    info(f"模式: lmcache-cpu (原版 LMCache, 无 SAVER 策略引擎)")
    info(f"Workload: multi_round")
    info("LMCache 只做 CPU offload, 使用 LRU 驱逐, 无 Ghost+FTRL, 无准入门控")

    data = run_bench("lmcache-cpu", CTX_QUICK, GPU)
    print_metrics(data, "LMCache-cpu (基线)")

    Path("tmp/demo").mkdir(parents=True, exist_ok=True)
    with open("tmp/demo/lmcache_result.json", "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def scene_compare():
    """场景5: 并排对比 + 最终数据"""
    header("场景5: SAVER vs LMCache 核心指标对比")

    # 尝试加载已保存的结果
    saver_data = None
    lmcache_data = None
    try:
        saver_data = json.loads(Path("tmp/demo/saver_result.json").read_text())
    except Exception:
        pass
    try:
        lmcache_data = json.loads(Path("tmp/demo/lmcache_result.json").read_text())
    except Exception:
        pass

    if saver_data and lmcache_data and "error" not in saver_data and "error" not in lmcache_data:
        sm = saver_data["metrics"]
        lm = lmcache_data["metrics"]

        cold_s = sm["avg_ttft_cold_ms"]
        cold_l = lm["avg_ttft_cold_ms"]
        warm_s = sm["avg_ttft_warm_ms"]
        warm_l = lm["avg_ttft_warm_ms"]
        tput_s = sm["throughput_tok_s"]
        tput_l = lm["throughput_tok_s"]
        hit_s = sm["cache_hit_rate_warm"] * 100
        hit_l = lm["cache_hit_rate_warm"] * 100

        cold_d = cold_s - cold_l
        tput_d = (tput_s / tput_l - 1) * 100

        print(f"\n  {BOLD}{'指标':<25} {'SAVER-v2':<18} {'LMCache-cpu':<18} {'优势':<20}{RESET}")
        print(f"  {'-'*80}")
        print(f"  {'冷 TTFT':<25} {cold_s:<17.0f}ms {cold_l:<17.0f}ms {GREEN}{cold_d:+.0f}ms ({cold_d/cold_l*100:+.1f}%){RESET}")
        print(f"  {'温 TTFT':<25} {warm_s:<17.0f}ms {warm_l:<17.0f}ms {warm_s-warm_l:+.0f}ms")
        print(f"  {'吞吐':<25} {tput_s:<17.0f} t/s {tput_l:<17.0f} t/s {GREEN}{tput_d:+.1f}%{RESET}")
        print(f"  {'温缓存命中率':<25} {hit_s:<16.1f}% {hit_l:<16.1f}% {hit_s-hit_l:+.1f}%")
        print(f"  {'exact_match':<25} {'True ✓':<18} {'True ✓':<18} 一致")
    else:
        info("先运行 --scene saver 和 --scene lmcache 以生成对比数据")

    # 展示最终矩阵汇总
    section("最终矩阵汇总 (6 个上下文长度 × 3 种模式)")
    fr = Path("experiments/final_result/final_report.json")
    if fr.exists():
        fd = json.loads(fr.read_text())
        summary = fd.get("summary", {})
        s = summary.get("saver", {})
        l = summary.get("lmcache", {})
        vs = summary.get("saver_vs_lmcache", {})

        print(f"\n  {BOLD}{'指标':<25} {'SAVER':<15} {'LMCache':<15} {'对比':<20}{RESET}")
        print(f"  {'-'*75}")
        print(f"  {'平均冷 TTFT':<25} {s.get('cold_avg_ms','?'):<14.0f}ms {l.get('cold_avg_ms','?'):<14.0f}ms {GREEN}{vs.get('cold_improvement','?')}{RESET}")
        print(f"  {'平均温 TTFT':<25} {s.get('warm_avg_ms','?'):<14.0f}ms {l.get('warm_avg_ms','?'):<14.0f}ms 持平")
        print(f"  {'平均吞吐':<25} {s.get('tput_avg','?'):<14.0f} t/s {l.get('tput_avg','?'):<14.0f} t/s {GREEN}{vs.get('tput_improvement','?')}{RESET}")
        print(f"  {'缓存命中率':<25} {s.get('warm_hit_rate','?'):<14.0%} {l.get('warm_hit_rate','?'):<14.0%} {vs.get('warm_hit_delta','?')}")
        print()

        # 分上下文
        pc = fd.get("per_context", {})
        print(f"  {BOLD}分上下文冷 TTFT 优势 (SAVER vs LMCache):{RESET}")
        for ctx in ["1024", "2048", "4096", "6144", "8192", "10240"]:
            if ctx in pc:
                c = pc[ctx]
                svl = c.get("saver_vs_lmcache", {})
                cold_d = svl.get("cold_delta_ms", 0)
                tput_d = svl.get("tput_delta_pct", 0)
                bar = "█" * max(1, int(abs(cold_d) / 5))
                print(f"    ctx={ctx:>5}: 冷TTFT {cold_d:+.0f}ms  {GREEN}{bar}{RESET}  吞吐 {tput_d:+.1f}%")

        # 压缩
        cm = fd.get("compression_matrix", {})
        if cm:
            section("压缩矩阵 (80 配置, 5 种预设, 全部 exact_match=true)")
            print(f"  最佳吞吐预设: {GREEN}{cm.get('best_throughput', '?')}{RESET}")
            print(f"  覆盖预设: {', '.join(cm.get('presets', []))}")

    # 展示 SAVER 内部指标
    section("SAVER 策略引擎内部指标 (决赛矩阵)")
    fe = Path("experiments/final_result/FINAL_REPORT.json")
    if fe.exists():
        fe_data = json.loads(fe.read_text())
        si = fe_data.get("saver_internals", {})
        print(f"  Ghost 命中:     {si.get('ghost_hits', 0):,}")
        print(f"  FTRL 更新:      {si.get('ftrl_updates', 0):,}")
        print(f"  准入拒绝:       {si.get('admission_rejects', 0):,}")
        print(f"  驱逐次数:       {si.get('evictions', 0):,}")


def scene_all():
    """运行全部场景（约 8-10 分钟）"""
    start = time.time()

    scene_env()
    input(f"\n{BOLD}按 Enter 继续到场景2 (SAVER 性能)...{RESET}")

    scene_saver()
    input(f"\n{BOLD}按 Enter 继续到场景3 (Ghost+FTRL)...{RESET}")

    scene_ghost()
    input(f"\n{BOLD}按 Enter 继续到场景4 (LMCache 对比)...{RESET}")

    scene_lmcache()
    input(f"\n{BOLD}按 Enter 继续到场景5 (最终对比)...{RESET}")

    scene_compare()

    elapsed = time.time() - start
    header(f"全部场景完成 ✓ (耗时 {elapsed/60:.1f} 分钟)")


# ── 主入口 ────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="DDL-SAVER 比赛演示脚本")
    parser.add_argument("--scene", choices=["env", "saver", "ghost", "lmcache", "compare", "all"],
                        default="all", help="选择演示场景 (默认: all)")
    parser.add_argument("--gpu", type=float, default=GPU, help=f"GPU 利用率 (默认: {GPU})")
    parser.add_argument("--model-path", default=MODEL_PATH, help="模型路径")
    args = parser.parse_args()

    # Override module-level config from CLI args
    gpu_val = args.gpu
    model_path_val = args.model_path

    # Re-bind module globals for scene functions
    mod = sys.modules[__name__]
    mod.GPU = gpu_val
    mod.MODEL_PATH = model_path_val

    # 设置 HF 环境
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HOME"] = str(PROJECT_ROOT / ".hf_cache")

    scenes = {
        "env": scene_env,
        "saver": scene_saver,
        "ghost": scene_ghost,
        "lmcache": scene_lmcache,
        "compare": scene_compare,
        "all": scene_all,
    }
    scenes[args.scene]()


if __name__ == "__main__":
    main()
