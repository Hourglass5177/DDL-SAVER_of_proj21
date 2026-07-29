"""Regression: SAVER in NORMAL mode must not change any vLLM behaviour.

Verifies that installing and registering the SAVER streaming backend, with
streaming *disabled* (``enable=False``), produces identical results to a
native vLLM ``FLASH_ATTN`` run — on every dimension that matters:

    1. Output token IDs (greedy decode)
    2. GPU KV cache block allocation
    3. CUDA Graph enabled / disabled status
    4. TTFT  (time to first token)
    5. Decode throughput (tokens / s)

Usage::

    VLLM_USE_FLASHINFER_SAMPLER=0 conda run -n proj21 \\
        python -m pytest tests/test_saver/test_normal_mode_noop.py \\
        -v -x --tb=long -s
"""

from __future__ import annotations

import gc
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("vllm")
pytest.importorskip("torch")
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)

# ── constants ──────────────────────────────────────────────────────────────
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GEN_LEN = 32  # enough tokens to measure decode throughput
SHORT_LEN = 1  # proxy for TTFT (prefill + 1 decode)

BASELINE_TAG = "BASELINE"
SAVER_DISABLED_TAG = "SAVER_DISABLED"


# ═══════════════════════════════════════════════════════════════════════════
# Worker — runs in its own process (spawn) per scenario
# ═══════════════════════════════════════════════════════════════════════════

_ScenarioResult = dict[str, Any]


def _worker(
    tag: str,
    prompt: str,
    seed: int,
    result_queue: multiprocessing.Queue,
) -> None:
    """Run one scenario and push results.

    This function runs at module level so it is picklable for ``spawn``.
    It carefully separates module-level setup (runs in EVERY process) from
    the actual LLM init (runs only when called as worker entry-point).
    """
    # ── Module-level: runs in ALL processes ──────────────────────────
    # Nothing SAVER-specific here; only the tag-based branching below.

    # ── Guard: only run LLM when explicitly invoked ──────────────────
    # The module-level code above runs every time the subprocess starts.
    # We know we are the worker if the queue is not None.
    if result_queue is None:
        return

    try:
        result = _run_scenario(tag, prompt, seed)
        result_queue.put(result)
    except BaseException as exc:
        result_queue.put({"tag": tag, "error": str(exc), "traceback": True})


def _run_scenario(tag: str, prompt: str, seed: int) -> _ScenarioResult:
    """Construct LLM, generate, collect metrics."""
    from vllm import LLM, SamplingParams
    from vllm.config import AttentionConfig

    if tag == SAVER_DISABLED_TAG:
        # ── SAVER installed, streaming disabled ──────────────────────
        # The backend override (`register_backend(FLASH_ATTN, ...)`)
        # arrives via ``sitecustomize.py`` triggered by the env var
        # ``PROJ21_PRELOAD_STREAMING_BACKEND=1`` set in the parent
        # process before spawning this worker.  That ensures the engine
        # core subprocess (grandchild) also has the override.
        from src.saver.streaming import set_config

        set_config(enable=False, max_gpu_blocks=0)
        # Do NOT call register_backend here — it would only affect this
        # process, not the engine core subprocess.  The sitecustomize
        # hook handles it for ALL processes via the env var.
        # Do NOT call init_overflow_buffers — pinned CPU memory would
        # reduce GPU KV cache budget vs baseline.

    # Common LLM args — no enforce_eager so vLLM decides the default
    # behaviour (CUDA Graph may be enabled on CUDA-capable systems).
    llm_args = dict(
        model=MODEL,
        max_model_len=1024,
        gpu_memory_utilization=0.85,
        max_num_seqs=1,
        trust_remote_code=True,
    )
    if tag == SAVER_DISABLED_TAG:
        # Explicitly select FLASH_ATTN so the override takes effect.
        # The baseline relies on vLLM's auto-detection (also FLASH_ATTN).
        llm_args["attention_config"] = AttentionConfig(backend="FLASH_ATTN")

    llm = LLM(**llm_args)

    try:
        # ── 0. Warmup — primes Triton JIT kernel caches ──────────────
        llm.generate(
            [prompt],
            SamplingParams(temperature=0.0, max_tokens=1, seed=seed),
        )

        # ── 1. TTFT proxy: prefill + 1 decode step ───────────────────
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        short_out = llm.generate(
            [prompt],
            SamplingParams(temperature=0.0, max_tokens=SHORT_LEN, seed=seed),
        )
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0
        first_token = short_out[0].outputs[0].token_ids

        # ── 2. Multi-token generation for throughput ─────────────────
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        long_out = llm.generate(
            [prompt],
            SamplingParams(temperature=0.0, max_tokens=GEN_LEN, seed=seed),
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        tokens = long_out[0].outputs[0].token_ids

        # ── 3. Collect engine info from config ───────────────────────
        # KV cache block count is set during engine init.  We retrieve it
        # from the cache_config that was broadcast from the engine core.
        cache_cfg = llm.llm_engine.vllm_config.cache_config
        num_gpu_blocks = cache_cfg.num_gpu_blocks

        # ── 4. CUDA Graph status from compilation_config ─────────────
        comp_cfg = llm.llm_engine.vllm_config.compilation_config
        cudagraph_mode = str(comp_cfg.cudagraph_mode)

        return {
            "tag": tag,
            "tokens": tokens,
            "first_token": first_token,
            "ttft_s": ttft,
            "total_elapsed_s": elapsed,
            "decode_tokens_s": (GEN_LEN - 1) / max(elapsed - ttft, 1e-9),
            "num_gpu_blocks": num_gpu_blocks,
            "cudagraph_mode": cudagraph_mode,
        }
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════
# Test
# ═══════════════════════════════════════════════════════════════════════════

_SEED = 42
_PROMPT = (
    "Write a short story about a robot that learns to paint. "
    "Include details about the first painting it creates, "
    "the reaction of its human teacher, and how this changes "
    "the robot's understanding of creativity."
)

# Enough tokens to fill ~2-3 blocks so we exercise the full path
# without being too expensive.
_PROMPT_LEN = 150


@pytest.mark.needs_cuda
@pytest.mark.slow
class TestNormalModeNoop:
    """SAVER in NORMAL mode must be a no-op vs native vLLM."""

    @pytest.fixture(autouse=True)
    def _check_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

    def test_normal_mode_is_noop(self):
        """All five metrics match between baseline and SAVER-disabled."""
        ctx = multiprocessing.get_context("spawn")
        q: multiprocessing.Queue = ctx.Queue()

        procs = []
        for tag in (BASELINE_TAG, SAVER_DISABLED_TAG):
            # Set env var so the sitecustomize hook registers the SAVER
            # backend in this worker AND its engine-core grandchild.
            # We set/clear per-worker so baseline runs pure vLLM.
            if tag == SAVER_DISABLED_TAG:
                os.environ["PROJ21_PRELOAD_STREAMING_BACKEND"] = "1"
            else:
                os.environ.pop("PROJ21_PRELOAD_STREAMING_BACKEND", None)

            p = ctx.Process(
                target=_worker,
                args=(tag, _PROMPT, _SEED, q),
            )
            p.start()
            procs.append(p)
            # Run sequentially so GPU memory is fully available for each.
            # With concurrent workers, the two CUDA contexts race for the
            # same GPU and produce inconsistent block counts.
            p.join(timeout=180)
            if p.exitcode != 0:
                pytest.fail(f"{tag} worker failed (exit code {p.exitcode})")

        results = {}
        while not q.empty():
            r = q.get_nowait()
            tag = r.pop("tag")
            if "error" in r:
                pytest.fail(f"{tag} worker failed: {r['error']}")
            results[tag] = r

        assert BASELINE_TAG in results, f"Baseline worker produced no result"
        assert SAVER_DISABLED_TAG in results, (
            f"SAVER-disabled worker produced no result"
        )

        base = results[BASELINE_TAG]
        saver = results[SAVER_DISABLED_TAG]

        # ── 1. Output token IDs ──────────────────────────────────────
        assert base["tokens"] == saver["tokens"], (
            f"Token mismatch!\n"
            f"  Baseline:               {base['tokens']}\n"
            f"  SAVER-disabled:         {saver['tokens']}\n"
            f"  First token:            {base['first_token']} vs {saver['first_token']}"
        )

        # ── 2. GPU block allocation ──────────────────────────────────
        assert base["num_gpu_blocks"] == saver["num_gpu_blocks"], (
            f"GPU block count differs!\n"
            f"  Baseline:       {base['num_gpu_blocks']}\n"
            f"  SAVER-disabled: {saver['num_gpu_blocks']}"
        )

        # ── 3. CUDA Graph mode ───────────────────────────────────────
        assert base["cudagraph_mode"] == saver["cudagraph_mode"], (
            f"CUDA Graph mode differs!\n"
            f"  Baseline:       {base['cudagraph_mode']}\n"
            f"  SAVER-disabled: {saver['cudagraph_mode']}"
        )

        # ── 4. TTFT — allow 50 % noise (Triton kernel cache can vary) ─
        ttft_ratio = saver["ttft_s"] / max(base["ttft_s"], 1e-9)
        assert 0.50 <= ttft_ratio <= 1.50, (
            f"TTFT differs beyond noise!\n"
            f"  Baseline:       {base['ttft_s']:.4f}s\n"
            f"  SAVER-disabled: {saver['ttft_s']:.4f}s\n"
            f"  Ratio:          {ttft_ratio:.3f}"
        )

        # ── 5. Decode throughput — allow 25 % noise ──────────────────
        dec_ratio = saver["decode_tokens_s"] / max(base["decode_tokens_s"], 1e-9)
        assert 0.75 <= dec_ratio <= 1.25, (
            f"Decode throughput differs beyond noise!\n"
            f"  Baseline:       {base['decode_tokens_s']:.1f} tok/s\n"
            f"  SAVER-disabled: {saver['decode_tokens_s']:.1f} tok/s\n"
            f"  Ratio:          {dec_ratio:.3f}"
        )

        # ── Summary ──────────────────────────────────────────────────
        summary = "\n".join([
            "=" * 60,
            "NORMAL-mode no-op regression — PASSED",
            "=" * 60,
            f"  {'Metric':<28s} {'Baseline':<12s} {'SAVER(d)':<12s} {'Match':s}",
            f"  {'------':<28s} {'--------':<12s} {'--------':<12s} {'-----':s}",
            f"  {'Tokens':<28s} {'✓' if base['tokens'] == saver['tokens'] else '✗'}",
            f"  {'GPU blocks':<28s} {base['num_gpu_blocks']:<12d} {saver['num_gpu_blocks']:<12d} "
            f"{'✓' if base['num_gpu_blocks'] == saver['num_gpu_blocks'] else '✗'}",
            f"  {'CUDA Graph mode':<28s} {str(base['cudagraph_mode']):<12s} {str(saver['cudagraph_mode']):<12s} "
            f"{'✓' if base['cudagraph_mode'] == saver['cudagraph_mode'] else '✗'}",
            f"  {'TTFT (s)':<28s} {base['ttft_s']:<12.4f} {saver['ttft_s']:<12.4f} "
            f"{'✓' if 0.50 <= ttft_ratio <= 1.50 else '✗'}",
            f"  {'Decode (tok/s)':<28s} {base['decode_tokens_s']:<12.1f} {saver['decode_tokens_s']:<12.1f} "
            f"{'✓' if 0.75 <= dec_ratio <= 1.25 else '✗'}",
            "=" * 60,
        ])
        print(summary, flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    pytest.main([__file__, "-v", "-x", "--tb=long", "-s"])
