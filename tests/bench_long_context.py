"""SAVER Sync-1S 长上下文基准测试套件。

架构
----
- 每个 (mode, chunk_size) 配置在**独立子进程**中运行。
- 每个子进程：加载模型 → 计算安全 GPU block cap → 填充 KV cache →
  触发 streaming → 单次 ``llm.generate()`` 长解码 → metrics hook 记录逐层数据。
- 运行顺序随机化，避免 GPU 温度/频率系统性偏差。

用法
----
    # 完整矩阵（默认）
    python tests/bench_long_context.py

    # 自定义参数
    python tests/bench_long_context.py --reps 5 --max-decode 200

输出
----
- results/bench_long_context/*.json  — 原始 metrics hook 采样
- results/bench_long_context/summary.json — 分桶聚合
- 终端打印 Sync-1S 性能矩阵
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import textwrap
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch

# ═══════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_TRUST_REMOTE = True
MAX_MODEL_LEN = 32768
GPU_MEM_UTIL = 0.85
BLOCK_SIZE = 16
MAX_NUM_SEQS = 1
ENFORCE_EAGER = True

# Qwen2.5-0.5B: 24 layers, 2 KV heads, head_size=64, GQA=7
# 每个 token 的 KV cache: 2(K+V) × 24(layers) × 2(kv_heads) × 64(hd) × 2(bytes/fp16)
#                     = 2 × 24 × 2 × 64 × 2 = 12288 bytes = 12 KiB/token
BYTES_PER_TOKEN_KV = 2 * 24 * 2 * 64 * 2  # 12288

# Prompt 文本：软件工程指南，足够长用于填充 KV cache。
_BASE_PROMPT_PARAGRAPH = (
    "Write a comprehensive technical guide about modern software engineering practices. "
    "Cover version control with Git workflows, branching strategies like GitFlow and "
    "trunk-based development, code review best practices, pull request etiquette, "
    "merge versus rebase trade-offs, conventional commits, semantic versioning, "
    "and monorepo versus polyrepo architectural decisions. Discuss testing strategies "
    "including unit testing, integration testing, end-to-end testing, property-based "
    "testing, mutation testing, test-driven development, behavior-driven development, "
    "test doubles like mocks stubs and fakes, test coverage metrics and their limitations, "
    "flaky test management, snapshot testing, and contract testing for microservices. "
    "Explain continuous integration and deployment pipeline design, build automation, "
    "artifact management, canary deployments, blue-green deployments, feature flags, "
    "A/B testing methodologies, rollback strategies, infrastructure as code principles, "
    "containerization with Docker, orchestration with Kubernetes, service mesh patterns, "
    "and production observability including metrics logging and distributed tracing. "
    "Cover software architecture patterns including clean architecture, hexagonal "
    "architecture, domain-driven design, event-driven architecture, CQRS, event sourcing, "
    "microservices patterns like service discovery circuit breaker bulkhead and API "
    "gateway, serverless architecture, reactive systems, the actor model, and sagas "
    "for distributed transactions. Address performance engineering topics such as "
    "profiling methodologies, caching strategies at CDN application and database levels, "
    "database indexing and query optimization, connection pooling, load balancing, "
    "horizontal versus vertical scaling, CAP theorem implications, consistent hashing, "
    "eventual consistency patterns, CRDT data structures, and performance testing. "
    "Discuss security practices including the OWASP Top Ten, threat modeling, secure "
    "coding principles, authentication and authorization with OAuth2 OIDC JWT and SAML, "
    "encryption at rest and in transit, secrets management, dependency scanning, "
    "SAST and DAST tools, zero trust architecture, and security incident response. "
    "Cover developer experience and productivity including IDE configuration, code "
    "formatting and linting, pre-commit hooks, documentation as code, internal developer "
    "platforms, developer portals, API documentation standards, and knowledge management. "
    "Discuss emerging trends such as large language models in software development, "
    "AI-assisted coding tools, platform engineering practices, WebAssembly adoption, "
    "edge computing architectures, confidential computing, supply chain security with "
    "SLSA and SBOM standards, green software engineering principles, and quantum "
    "computing implications for cryptography. For each topic provide practical examples, "
    "common pitfalls to avoid, and recommended tools and frameworks. Focus on actionable "
    "advice that engineering teams can apply immediately. Write in a clear professional "
    "style suitable for senior engineers and engineering managers. Additionally discuss "
    "how these practices evolve across different company sizes from startups with fewer "
    "than twenty engineers to mid-size companies with fifty to two hundred engineers "
    "to large enterprises with over one thousand engineers. Provide a roadmap for teams "
    "looking to improve their engineering maturity organized by impact and implementation "
    "difficulty. Include case studies from well-known engineering organizations where "
    "applicable and cite relevant industry reports and surveys on engineering productivity."
)


def _build_long_prompt(tokenizer, target_tokens: int) -> str:
    """Build a prompt text of approximately ``target_tokens`` tokens."""
    # Encode one copy to get tokens-per-repeat
    single = tokenizer.encode(_BASE_PROMPT_PARAGRAPH)
    toks_per = len(single)
    n_repeats = (target_tokens // toks_per) + 2
    full = " ".join([_BASE_PROMPT_PARAGRAPH] * n_repeats)
    tokens = tokenizer.encode(full)
    if len(tokens) > target_tokens:
        tokens = tokens[:target_tokens]
        full = tokenizer.decode(tokens, skip_special_tokens=True)
    return full


# ═══════════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RunConfig:
    mode: str              # production mode: "sync"
    chunk_size: int
    gpu_blocks: int        # resident block target used to size the prompt
    max_decode: int        # target decode tokens
    seed: int
    trigger_mode: str = "experimental"
    physical_gpu_blocks: int = 0
    warmup_tokens: int = 30
    prompt_fill_ratio: float = 0.95
    collect_metrics: bool = True
    prompt_file: str | None = None
    collect_logprobs: bool = False

    def run_id(self) -> str:
        trigger = (
            f"auto_phys{self.physical_gpu_blocks}"
            if self.trigger_mode == "auto"
            else "experimental"
        )
        return (
            f"{self.mode}_{trigger}_chunk{self.chunk_size}_rep{self.seed}"
        )


# ═══════════════════════════════════════════════════════════════════
# Worker（在独立子进程中运行）
# ═══════════════════════════════════════════════════════════════════

def _worker_entry(config_json: str, output_dir: str) -> int:
    """子进程入口：``python tests/bench_long_context.py --worker ...``"""
    cfg = RunConfig(**json.loads(config_json))
    run_id = cfg.run_id()
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # 设置环境变量
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PROJ21_PRELOAD_STREAMING_BACKEND"] = "1"
    os.environ["PROJ21_STREAMING_ENABLE"] = "1"
    os.environ["PROJ21_STREAMING_MAX_BLOCKS"] = (
        "auto" if cfg.trigger_mode == "auto" else str(cfg.gpu_blocks)
    )
    if cfg.trigger_mode == "auto" and cfg.physical_gpu_blocks > 0:
        os.environ["PROJ21_STREAMING_TEST_UNDERSIZED_KV"] = "1"
    else:
        os.environ.pop("PROJ21_STREAMING_TEST_UNDERSIZED_KV", None)
    os.environ["PROJ21_OVERFLOW_LAYERS"] = "24"
    os.environ["PROJ21_OVERFLOW_TOKENS"] = "65536"
    os.environ["PROJ21_OVERFLOW_KV_HEADS"] = "2"
    os.environ["PROJ21_OVERFLOW_HEAD_SIZE"] = "64"
    os.environ["SAVER_CHUNK_SIZE"] = str(cfg.chunk_size)
    # 确保项目根目录在 sys.path 中（子进程的 os.environ 修改不生效）
    proj_root = os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    # Metrics file path（EngineCore 子进程写入此文件）
    metrics_file = os.path.join(output_dir, f"{run_id}_metrics.jsonl")
    if cfg.collect_metrics:
        os.environ["SAVER_METRICS_FILE"] = metrics_file
    else:
        os.environ.pop("SAVER_METRICS_FILE", None)
    os.environ["SAVER_BACKEND_MARKER_FILE"] = metrics_file + ".backend"

    torch.cuda.synchronize()

    try:
        run_result = _run_one_config(cfg, metrics_file)
    except Exception:
        traceback.print_exc()
        return 1

    # 写结果
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{run_id}.json")
    with open(out_path, "w") as f:
        json.dump(run_result, f, indent=2)

    # 基本统计
    samples = run_result["samples"]
    if samples:
        ov_max = max(s["overflow_tokens"] for s in samples)
        fwd_vals = [s["forward_ms"] for s in samples]
        print(f"  [{run_id}] {len(samples)} forward samples, "
              f"max overflow={ov_max}, "
              f"fwd median={statistics.median(fwd_vals):.3f}ms, "
              f"→ {out_path}", flush=True)
    else:
        print(f"  [{run_id}] 0 samples! → {out_path}", flush=True)
    return 0


def _run_one_config(cfg: RunConfig, metrics_file: str) -> dict:
    """加载模型 → 构建 prompt → warmup → 长解码 → 读取 metrics 文件。"""
    from vllm import LLM, SamplingParams

    # ── 1. 加载模型 ──
    t0 = time.perf_counter()
    llm_kwargs = dict(
        model=MODEL,
        trust_remote_code=MODEL_TRUST_REMOTE,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_num_seqs=MAX_NUM_SEQS,
        disable_log_stats=True,
        enforce_eager=ENFORCE_EAGER,
    )
    if cfg.physical_gpu_blocks > 0:
        llm_kwargs["num_gpu_blocks_override"] = cfg.physical_gpu_blocks
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t0
    print(f"    model loaded in {load_s:.1f}s", flush=True)

    # ── 2. 构建 prompt（长度超过 GPU cap，触发 prefill 阶段 overflow）──
    tokenizer = llm.get_tokenizer()
    # Keep prefill on GPU and cross the cap during autoregressive decode.
    # The streaming attention path is exact for decode (Tq=1); forcing a
    # multi-token prefill across the boundary would require a position-aware
    # causal mask and would invalidate both correctness and timing results.
    resident_blocks = (
        cfg.physical_gpu_blocks
        if cfg.trigger_mode == "auto"
        else cfg.gpu_blocks
    )
    resident_capacity_tokens = resident_blocks * BLOCK_SIZE
    if cfg.trigger_mode == "auto":
        # Prefix caching reserves one null block in this vLLM configuration.
        resident_capacity_tokens = max(
            0, (resident_blocks - 1) * BLOCK_SIZE,
        )
    prompt_tokens = int(
        resident_blocks * BLOCK_SIZE * cfg.prompt_fill_ratio
    )
    if cfg.prompt_file:
        with open(cfg.prompt_file) as f:
            prompt_artifact = json.load(f)
        prompt_text = prompt_artifact["prompt_text"]
    else:
        prompt_text = _build_long_prompt(tokenizer, prompt_tokens)
    prompt_tokens_actual = len(tokenizer.encode(prompt_text))
    if cfg.prompt_file and prompt_tokens_actual != prompt_tokens:
        raise RuntimeError(
            f"fixed prompt has {prompt_tokens_actual} tokens, "
            f"expected {prompt_tokens}"
        )
    print(f"    prompt: {prompt_tokens_actual} tokens "
          f"(resident KV cap≈{resident_capacity_tokens})", flush=True)

    # ── 3. Warmup ──
    sp_short = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for _ in range(3):
        llm.generate("Hello, world.", sp_short)
    torch.cuda.synchronize()

    # 用真实 prompt 做 warmup。max_tokens=0 is invalid in vLLM, so a
    # requested zero-token warmup means "skip", not "generate zero".
    if cfg.warmup_tokens > 0:
        llm.generate(prompt_text, SamplingParams(
            temperature=0.0, max_tokens=cfg.warmup_tokens, ignore_eos=True,
        ))
        torch.cuda.synchronize()

    # ── 4. 清除 warmup metrics 文件内容 ──
    if os.path.exists(metrics_file):
        os.remove(metrics_file)

    # ── 5. 长解码 ──
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=cfg.max_decode,
        ignore_eos=True,
        logprobs=20 if cfg.collect_logprobs else None,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompt_text, sp)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    out_tokens = len(outputs[0].outputs[0].token_ids)
    print(f"    decode: {out_tokens} tokens in {wall_s:.1f}s "
          f"({out_tokens / wall_s:.1f} tok/s)", flush=True)

    # ── 6. 读取 EngineCore 写入的 metrics 文件 ──
    metrics_samples: list[dict] = []
    if os.path.exists(metrics_file):
        with open(metrics_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        metrics_samples.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    # ── 7. Cleanup ──
    del llm
    torch.cuda.empty_cache()
    if os.path.exists(metrics_file):
        os.remove(metrics_file)

    generated = outputs[0].outputs[0]
    chosen_logprobs = None
    if cfg.collect_logprobs and generated.logprobs is not None:
        chosen_logprobs = []
        for token_id, step_logprobs in zip(
            generated.token_ids, generated.logprobs,
        ):
            chosen = step_logprobs.get(token_id)
            chosen_logprobs.append(
                None if chosen is None else float(chosen.logprob)
            )
    return {
        "samples": metrics_samples,
        "wall_s": wall_s,
        "output_tokens": out_tokens,
        "output_token_ids": list(generated.token_ids),
        "output_text": generated.text,
        "chosen_token_logprobs": chosen_logprobs,
        "prompt_tokens": len(outputs[0].prompt_token_ids),
    }


# ═══════════════════════════════════════════════════════════════════
# GPU block cap 计算
# ═══════════════════════════════════════════════════════════════════

def _estimate_gpu_blocks(args) -> int:
    """估算安全的 GPU block cap。

    对 Qwen2.5-0.5B (8GB GPU)：KV cache 远小于可用显存，
    因此从 max_model_len 比例中选取合理值。
    """
    max_blocks = MAX_MODEL_LEN // BLOCK_SIZE  # 2048

    if args.gpu_blocks > 0:
        return min(args.gpu_blocks, max_blocks)

    # 使用 max_model_len 的 ~12.5% 作为 GPU cache。
    # Prompt 按照 120% GPU cap 构建 → prefill 立刻触发 streaming，
    # overflow 随 decode 自然增长。
    return int(max_blocks * 0.125)  # 256 blocks = 4096 tokens


# ═══════════════════════════════════════════════════════════════════
# 分桶与聚合
# ═══════════════════════════════════════════════════════════════════

OVERFLOW_BUCKETS = [
    (0, 1023, "0-1K"),
    (1024, 4095, "1K-4K"),
    (4096, 8191, "4K-8K"),
    (8192, 16383, "8K-16K"),
    (16384, 32767, "16K-32K"),
    (32768, 999999, "32K+"),
]

CHUNK_COUNT_BUCKETS = [
    (0, 1, "0-1"),
    (2, 3, "2-3"),
    (4, 7, "4-7"),
    (8, 15, "8-15"),
    (16, 31, "16-31"),
    (32, 999, "32+"),
]


def _bucket_overflow(tokens: int) -> str:
    for lo, hi, label in OVERFLOW_BUCKETS:
        if lo <= tokens <= hi:
            return label
    return "unknown"


def _bucket_chunks(n_chunks: int) -> str:
    for lo, hi, label in CHUNK_COUNT_BUCKETS:
        if lo <= n_chunks <= hi:
            return label
    return "unknown"


def _compute_n_chunks(overflow_tokens: int, chunk_size: int) -> int:
    if overflow_tokens <= 0 or chunk_size <= 0:
        return 0
    return math.ceil(overflow_tokens / chunk_size)


# ═══════════════════════════════════════════════════════════════════
# 输出格式化
# ═══════════════════════════════════════════════════════════════════

def print_performance_table(
    all_samples: dict[str, dict],  # run_id → aggregate info
    args,
) -> None:
    """打印性能矩阵表。"""
    # 按 (overflow_bucket, chunk_size, mode) 聚合
    groups: dict[tuple, list[float]] = defaultdict(list)

    for run_id, info in all_samples.items():
        # 解析 run_id: sync_chunk512_rep42
        parts = run_id.split("_")
        mode = parts[0]
        cs_str = [p for p in parts if p.startswith("chunk")][0]
        cs = int(cs_str.replace("chunk", ""))

        for s in info.get("samples", []):
            ov = s["overflow_tokens"]
            bucket = _bucket_overflow(ov)
            n_chunks = _compute_n_chunks(ov, cs)
            chunk_bucket = _bucket_chunks(n_chunks)
            groups[(bucket, cs, mode, chunk_bucket)].append(s["forward_ms"])

    sep = "─" * 105
    print("\n" + sep)
    print(f"  {'Overflow':>10s} {'Chunk':>6s} {'Mode':>6s} {'Chunks':>7s} "
          f"{'n':>5s} {'Med(ms)':>8s} {'P95(ms)':>8s} "
          f"{'Mean(ms)':>8s} {'Min(ms)':>7s} {'Max(ms)':>8s}")
    print(sep)

    for key in sorted(groups.keys()):
        bucket, cs, mode, chunk_bucket = key
        vals = groups[key]
        vals.sort()
        n = len(vals)
        if n < 5:
            continue
        print(f"  {bucket:>10s} {cs:>6d} {mode:>6s} {chunk_bucket:>7s} "
              f"{n:>5d} {vals[n//2]:7.2f}  {vals[int(n*0.95)]:7.2f}  "
              f"{statistics.mean(vals):7.2f}  {vals[0]:6.2f}  {vals[-1]:7.2f}")

    print(sep)


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="SAVER Sync-1S 长上下文基准测试",
    )
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-decode", type=int, default=150,
                   help="最大 decode token 数")
    p.add_argument("--chunk-sizes", type=int, nargs="*",
                   default=[256, 512, 1024])
    p.add_argument("--output-dir", default="results/bench_long_context")
    p.add_argument("--gpu-blocks", type=int, default=0,
                   help="GPU block cap (0 = auto: 12.5%% max_model_len)")
    p.add_argument(
        "--trigger-mode",
        choices=["experimental", "auto"],
        default="experimental",
        help="experimental proactively caps SAVER; auto waits for native allocation failure",
    )
    p.add_argument(
        "--physical-gpu-blocks",
        type=int,
        default=0,
        help="test-only vLLM num_gpu_blocks_override (auto extreme validation)",
    )
    p.add_argument("--warmup-tokens", type=int, default=30)
    p.add_argument("--prompt-fill-ratio", type=float, default=0.95,
                   help="prompt 占 GPU token cap 的比例，必须小于 1")
    p.add_argument("--no-layer-metrics", action="store_true",
                   help="disable intrusive per-layer synchronization/JSON metrics")
    p.add_argument("--prompt-file",
                   help="fixed prompt artifact JSON shared by every worker")
    p.add_argument("--collect-logprobs", action="store_true",
                   help="store top-20 chosen-token logprobs for correctness")
    p.add_argument("--resume", action="store_true",
                   help="reuse completed run JSON files in the output directory")
    p.add_argument("--correctness-only", action="store_true",
                   help="仅正确性验证（未实现）")
    p.add_argument("--fallback-only", action="store_true",
                   help="仅 fallback 验证（未实现）")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if not 0 < args.prompt_fill_ratio < 1:
        raise SystemExit("--prompt-fill-ratio must be between 0 and 1")
    print("P0.5 长上下文基准测试")
    print(f"  模型:    {MODEL}")
    print(f"  max_model_len: {MAX_MODEL_LEN}")
    print(f"  reps:    {args.reps}")
    print(f"  max decode: {args.max_decode}")
    print("  mode:    sync")
    print(f"  trigger: {args.trigger_mode}")
    print(f"  chunks:  {args.chunk_sizes}")
    print()

    # 输出目录
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.output_dir,
    )
    os.makedirs(output_dir, exist_ok=True)

    # GPU block cap
    gpu_blocks = _estimate_gpu_blocks(args)
    if args.trigger_mode == "auto" and args.physical_gpu_blocks <= 0:
        raise SystemExit(
            "--trigger-mode auto requires --physical-gpu-blocks for this "
            "single-request extreme validation benchmark"
        )
    resident_blocks = (
        args.physical_gpu_blocks
        if args.trigger_mode == "auto"
        else gpu_blocks
    )
    if args.trigger_mode == "auto":
        print(
            f"  Physical vLLM KV pool override: {resident_blocks} blocks "
            f"({resident_blocks * BLOCK_SIZE} tokens)"
        )
        print(
            "  Expected request-resident capacity: "
            f"{max(0, resident_blocks - 1)} blocks "
            "(one prefix-cache null block reserved)"
        )
    else:
        print(
            f"  Experimental SAVER cap: {gpu_blocks} blocks "
            f"({gpu_blocks * BLOCK_SIZE} tokens)"
        )

    # Fill GPU KV close to the cap, then enter streaming during decode.
    prompt_target = int(
        resident_blocks * BLOCK_SIZE * args.prompt_fill_ratio
    )
    print(f"  Prompt target: ~{prompt_target} tokens "
          f"({args.prompt_fill_ratio:.0%} of GPU cap → overflow on decode)")
    resident_capacity_tokens = resident_blocks * BLOCK_SIZE
    if args.trigger_mode == "auto":
        resident_capacity_tokens = max(
            0, (resident_blocks - 1) * BLOCK_SIZE,
        )
    max_possible_overflow = max(
        0, prompt_target + args.max_decode - resident_capacity_tokens,
    )
    print(f"  Expected max overflow: ~{max_possible_overflow} tokens")
    if max_possible_overflow < 1024:
        print("  WARNING: this run cannot substantially cover buckets above 0-1K")
    if prompt_target + args.max_decode > MAX_MODEL_LEN:
        raise SystemExit(
            "prompt + max-decode exceeds max_model_len: "
            f"{prompt_target} + {args.max_decode} > {MAX_MODEL_LEN}"
        )
    print()

    # 生成配置列表
    configs = []
    for cs in args.chunk_sizes:
        for rep in range(args.reps):
            configs.append(RunConfig(
                mode="sync",
                chunk_size=cs,
                gpu_blocks=gpu_blocks,
                max_decode=args.max_decode,
                seed=42 + rep,
                trigger_mode=args.trigger_mode,
                physical_gpu_blocks=args.physical_gpu_blocks,
                warmup_tokens=args.warmup_tokens,
                prompt_fill_ratio=args.prompt_fill_ratio,
                collect_metrics=not args.no_layer_metrics,
                prompt_file=(
                    os.path.abspath(args.prompt_file)
                    if args.prompt_file else None
                ),
                collect_logprobs=args.collect_logprobs,
            ))

    random.shuffle(configs)
    print(f"  配置数: {len(configs)} (已随机化)")
    print()

    # ── 运行所有配置 ──
    all_samples: dict[str, dict] = {}
    worker_script = os.path.abspath(__file__)

    for i, cfg in enumerate(configs):
        print(f"  [{i+1}/{len(configs)}] {cfg.mode} chunk={cfg.chunk_size} "
              f"rep={cfg.seed} ...", end=" ", flush=True)

        run_id = cfg.run_id()
        out_path = os.path.join(output_dir, f"{run_id}.json")
        if args.resume and os.path.exists(out_path):
            with open(out_path) as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                loaded = {"samples": loaded}
            if (
                loaded.get("output_tokens") == cfg.max_decode
                and loaded.get("prompt_tokens") == prompt_target
            ):
                all_samples[run_id] = loaded
                print("REUSED")
                continue

        config_json = json.dumps(dict(
            mode=cfg.mode,
            chunk_size=cfg.chunk_size,
            gpu_blocks=cfg.gpu_blocks,
            max_decode=cfg.max_decode,
            seed=cfg.seed,
            trigger_mode=cfg.trigger_mode,
            physical_gpu_blocks=cfg.physical_gpu_blocks,
            warmup_tokens=cfg.warmup_tokens,
            prompt_fill_ratio=cfg.prompt_fill_ratio,
            collect_metrics=cfg.collect_metrics,
            prompt_file=cfg.prompt_file,
            collect_logprobs=cfg.collect_logprobs,
        ))

        cmd = [
            sys.executable, worker_script,
            "--worker", config_json, output_dir,
        ]
        try:
            result = subprocess.run(
                cmd,
                timeout=3600,
            )
            if result.returncode != 0:
                print(f"FAILED (exit={result.returncode})")
            else:
                # 加载结果文件
                if os.path.exists(out_path):
                    with open(out_path) as f:
                        loaded = json.load(f)
                    if isinstance(loaded, list):
                        loaded = {"samples": loaded}
                    all_samples[run_id] = loaded
                    samples = loaded["samples"]
                    ov_max = max(
                        (s["overflow_tokens"] for s in samples), default=0
                    )
                    print(f"OK ({len(samples)} samples, "
                          f"max overflow={ov_max})")
                else:
                    print(f"NO OUTPUT FILE at {out_path}")
        except subprocess.TimeoutExpired:
            print("TIMEOUT")
        except Exception as e:
            print(f"ERROR: {e}")

    # ── 聚合输出 ──
    if not all_samples:
        print("\n  无有效结果。")
        return

    print(f"\n{'='*80}")
    print(f"  结果聚合 ({len(all_samples)} 个有效 run)")
    print(f"{'='*80}")

    print_performance_table(all_samples, args)
    print("\n  End-to-end decode wall time")
    for run_id, info in sorted(all_samples.items()):
        wall_s = info.get("wall_s")
        out_tokens = info.get("output_tokens")
        if wall_s and out_tokens:
            print(
                f"  {run_id:28s} {wall_s:7.3f}s "
                f"{out_tokens / wall_s:7.2f} tok/s"
            )

    # Greedy decoding must produce exactly the same tokens in all modes.
    token_sequences = {
        run_id: info.get("output_token_ids")
        for run_id, info in all_samples.items()
        if info.get("output_token_ids") is not None
    }
    if token_sequences:
        reference = next(iter(token_sequences.values()))
        mismatches = [
            run_id for run_id, tokens in token_sequences.items()
            if tokens != reference
        ]
        print(
            "  Generated-token correctness:",
            "ALL IDENTICAL" if not mismatches else f"MISMATCH {mismatches}",
        )
        logprob_sequences = {
            run_id: info.get("chosen_token_logprobs")
            for run_id, info in all_samples.items()
            if info.get("chosen_token_logprobs") is not None
        }
        if logprob_sequences:
            ref_logprobs = next(iter(logprob_sequences.values()))
            max_delta = 0.0
            for values in logprob_sequences.values():
                for ref_value, value in zip(ref_logprobs, values):
                    if ref_value is not None and value is not None:
                        max_delta = max(max_delta, abs(ref_value - value))
            print(f"  Chosen-token logprob max delta: {max_delta:.3e}")

    # 写汇总 JSON
    summary = {}
    for run_id, info in all_samples.items():
        samples = info["samples"]
        entry = dict(
            wall_s=info.get("wall_s"),
            output_tokens=info.get("output_tokens"),
            tokens_per_second=(
                info["output_tokens"] / info["wall_s"]
                if info.get("wall_s") and info.get("output_tokens")
                else None
            ),
        )
        if samples:
            fwd = sorted(s["forward_ms"] for s in samples)
            n = len(fwd)
            entry.update(
                n_samples=n,
                fwd_median=fwd[n // 2],
                fwd_mean=statistics.mean(fwd),
                fwd_p95=fwd[int(n * 0.95)],
                max_overflow=max(s["overflow_tokens"] for s in samples),
            )
        summary[run_id] = entry

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  汇总写入: {summary_path}")


# ═══════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        config_json = sys.argv[idx + 1]
        output_dir = sys.argv[idx + 2]
        sys.exit(_worker_entry(config_json, output_dir))
    main()
