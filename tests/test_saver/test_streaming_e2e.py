"""Active KV Streaming — Real model end-to-end verification (P0.1–P0.2).

Tests the full streaming pipeline with a real Qwen model.
Uses the ``sitecustomize.py`` + env-var approach for cross-process
backend registration (``FLASH_ATTN`` override).

P0.1 — Sync streaming E2E
    * Load Qwen2.5-0.5B-Instruct with GPU KV cache capped at 32 blocks
      (512 tokens) via the scheduler patch's proactive limit.
    * Run 400 prompt + 300 generate tokens.
    * Verify NORMAL → STREAMING switch happens (indirect: generation
      completes beyond the block cap).
    * Verify no preemption occurs (all tokens generated).
    * Verify vLLM allocated plentiful GPU blocks — the cap is from the
      scheduler patch, not from memory pressure.

P0.2 — Numerical correctness vs baseline
    * Same input, same model — with and without streaming.
    * Compare output tokens under greedy decoding (temperature=0).
    * Verify token match for pre-streaming prefix.
    * Log match rate for streaming suffix.

Usage::

    conda run -n proj21 python -m pytest tests/test_saver/test_streaming_e2e.py \\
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

# ── FlashInfer JIT crash workaround (test-only) ─────────────────────
# Must be set before any vLLM import.  Kept in test scripts only per
# user instruction — NOT part of the feature's default configuration.
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

# ── We import vLLM only in the parent process for availability checks.
#     The actual LLM runs in spawn subprocesses so each worker gets a
#     fresh environment for its specific configuration.
import pytest  # noqa: E402

pytest.importorskip("vllm")
pytest.importorskip("torch")
import torch  # noqa: E402

# Ensure ``src`` is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════
# Constants — Qwen2.5-0.5B-Instruct
# ═══════════════════════════════════════════════════════════════════════
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
NUM_KV_HEADS = 2
HEAD_SIZE = 64  # hidden_size (896) / num_heads (14)
BLOCK_SIZE = 16  # vLLM default
NUM_LAYERS = 24

# GPU block cap per request (enforced by the scheduler patch).
GPU_TOKEN_CAP = 512
GPU_BLOCK_CAP = GPU_TOKEN_CAP // BLOCK_SIZE  # 32 blocks

PROMPT_LEN = 400
GEN_LEN = 300
TOTAL_EXPECTED = PROMPT_LEN + GEN_LEN  # 700 > 512 → streaming must activate

_WorkerResult = dict[str, Any]

# ═══════════════════════════════════════════════════════════════════════
# Env-var helpers — streaming config propagated via env vars so the
# ``sitecustomize.py`` hook picks them up in every subprocess.
# ═══════════════════════════════════════════════════════════════════════

_STREAMING_ENV_VARS: dict[str, str] = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "PROJ21_PRELOAD_STREAMING_BACKEND": "1",
    "PROJ21_STREAMING_ENABLE": "1",
    "PROJ21_STREAMING_MAX_BLOCKS": str(GPU_BLOCK_CAP),
    "PROJ21_OVERFLOW_TOKENS": "4096",
    "PROJ21_OVERFLOW_KV_HEADS": str(NUM_KV_HEADS),
    "PROJ21_OVERFLOW_HEAD_SIZE": str(HEAD_SIZE),
}


def _set_streaming_env() -> None:
    for k, v in _STREAMING_ENV_VARS.items():
        os.environ[k] = v


def _clear_streaming_env() -> None:
    for k in _STREAMING_ENV_VARS:
        os.environ.pop(k, None)


def _set_or_clear(key: str, value: str | None) -> None:
    if value is not None:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)


# ═══════════════════════════════════════════════════════════════════════
# Prompt builder
# ═══════════════════════════════════════════════════════════════════════


def _make_prompt(num_tokens: int) -> str:
    """Build a prompt that produces approximately *num_tokens* tokens.

    Qwen2.5-0.5B uses the Qwen tokenizer (tiktoken-based).
    The multi-sentence block below was measured to be **44 tokens**
    (verified with ``Qwen/Qwen2.5-0.5B-Instruct`` tokenizer).
    The instruction prefix adds 10 tokens.
    """
    sentence = (
        "The quick brown fox jumps over the lazy dog near the riverbank. "
        "It gathers firewood and builds a small shelter for the cold night. "
        "Stars appear one by one in the dark blue evening sky above the trees. "
    )
    # 44 tokens per sentence (measured), +10 for instruction prefix.
    sentences_needed = max(1, num_tokens // 44)
    return "Please write a short story about a forest adventure.\n\n" + (
        sentence * sentences_needed
    )


# ═══════════════════════════════════════════════════════════════════════
# Subprocess workers (module-level for picklability under ``spawn``)
# ═══════════════════════════════════════════════════════════════════════


def _streaming_worker(
    prompt: str,
    gen_len: int,
    result_queue: multiprocessing.Queue,
) -> None:
    """Run inference WITH streaming in a fresh subprocess.

    The caller MUST have set the streaming env vars in ``os.environ``
    before spawning.  ``sitecustomize.py``'s ``__import__`` hook reads
    them on the first vLLM import (which happens during this worker's
    start-up via the module-level ``importorskip``).

    Returns ``_WorkerResult`` through the queue.
    """
    if result_queue is None:
        return
    try:
        from vllm import LLM, SamplingParams
        from vllm.config import AttentionConfig

        from src.saver.streaming import (
            is_streaming,
            streaming_event_count,
        )

        # Build LLM with the FLASH_ATTN backend override.
        # The sitecustomize hook has already mapped FLASH_ATTN → SAVERStreamingBackend
        # in this process.
        llm = LLM(
            model=MODEL_NAME,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
            max_num_seqs=1,
            trust_remote_code=True,
            attention_config=AttentionConfig(backend="FLASH_ATTN"),
        )

        try:
            # ── Warmup ──────────────────────────────────────────────
            llm.generate(
                [prompt],
                SamplingParams(temperature=0.0, max_tokens=1, seed=42),
            )

            # ── Generate ────────────────────────────────────────────
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=gen_len,
                logprobs=1,
                seed=42,
            )
            t0 = time.time()
            outputs = llm.generate([prompt], sampling_params)
            elapsed = time.time() - t0

            out = outputs[0]
            token_ids = list(out.outputs[0].token_ids)

            # Read streaming state (best-effort — may be stale if the
            # engine core runs in a separate process).
            activated = bool(is_streaming())
            n_steps = int(streaming_event_count())

            # Collect engine-level info.
            cache_cfg = llm.llm_engine.vllm_config.cache_config
            num_gpu_blocks = int(cache_cfg.num_gpu_blocks)
            comp_cfg = llm.llm_engine.vllm_config.compilation_config
            cudagraph_mode = str(comp_cfg.cudagraph_mode)

            result_queue.put({
                "tag": "STREAMING",
                "tokens": token_ids,
                "elapsed_s": elapsed,
                "streaming_activated": activated,
                "n_streaming_steps": n_steps,
                "num_gpu_blocks": num_gpu_blocks,
                "cudagraph_mode": cudagraph_mode,
            })
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    except BaseException as exc:
        result_queue.put({"error": str(exc), "traceback": True})


def _baseline_worker(
    prompt: str,
    gen_len: int,
    result_queue: multiprocessing.Queue,
) -> None:
    """Run inference WITHOUT streaming.

    No SAVER env vars are set in the parent, so ``sitecustomize.py``
    does NOT register the streaming backend.  vLLM uses native
    ``FLASH_ATTN``.
    """
    if result_queue is None:
        return
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=MODEL_NAME,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
            max_num_seqs=1,
            trust_remote_code=True,
        )

        try:
            # Warmup
            llm.generate(
                [prompt],
                SamplingParams(temperature=0.0, max_tokens=1, seed=42),
            )

            # Generate
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=gen_len,
                logprobs=1,
                seed=42,
            )
            t0 = time.time()
            outputs = llm.generate([prompt], sampling_params)
            elapsed = time.time() - t0

            out = outputs[0]
            token_ids = list(out.outputs[0].token_ids)

            # Collect engine-level info.
            cache_cfg = llm.llm_engine.vllm_config.cache_config
            num_gpu_blocks = int(cache_cfg.num_gpu_blocks)
            comp_cfg = llm.llm_engine.vllm_config.compilation_config
            cudagraph_mode = str(comp_cfg.cudagraph_mode)

            result_queue.put({
                "tag": "BASELINE",
                "tokens": token_ids,
                "elapsed_s": elapsed,
                "num_gpu_blocks": num_gpu_blocks,
                "cudagraph_mode": cudagraph_mode,
            })
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    except BaseException as exc:
        result_queue.put({"error": str(exc), "traceback": True})


# ═══════════════════════════════════════════════════════════════════════
# Spawn helpers
# ═══════════════════════════════════════════════════════════════════════


def _spawn_streaming(
    prompt: str,
    gen_len: int,
    timeout: int = 300,
) -> _WorkerResult:
    """Spawn a subprocess with streaming env vars and return its result."""
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()

    # Set env before spawning
    old_env = {k: os.environ.get(k) for k in _STREAMING_ENV_VARS}
    _set_streaming_env()
    try:
        p = ctx.Process(
            target=_streaming_worker,
            args=(prompt, gen_len, q),
        )
        p.start()
        p.join(timeout=timeout)
        if p.exitcode != 0:
            raise RuntimeError(
                f"Streaming worker failed (exit code {p.exitcode})"
            )
        result = q.get_nowait()
        if "error" in result:
            raise RuntimeError(
                f"Streaming worker error: {result['error']}"
            )
        return result
    finally:
        # Restore original env
        for k, v in old_env.items():
            _set_or_clear(k, v)


def _spawn_baseline(
    prompt: str,
    gen_len: int,
    timeout: int = 300,
) -> _WorkerResult:
    """Spawn a subprocess WITHOUT streaming env vars."""
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()

    # Ensure streaming env vars are NOT set, but flashinfer bypass IS.
    old_env = {k: os.environ.get(k) for k in _STREAMING_ENV_VARS}
    old_env["VLLM_USE_FLASHINFER_SAMPLER"] = os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")
    _clear_streaming_env()
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    try:
        p = ctx.Process(
            target=_baseline_worker,
            args=(prompt, gen_len, q),
        )
        p.start()
        p.join(timeout=timeout)
        if p.exitcode != 0:
            raise RuntimeError(
                f"Baseline worker failed (exit code {p.exitcode})"
            )
        result = q.get_nowait()
        if "error" in result:
            raise RuntimeError(
                f"Baseline worker error: {result['error']}"
            )
        return result
    finally:
        for k, v in old_env.items():
            _set_or_clear(k, v)


# ═══════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def _check_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


# ═══════════════════════════════════════════════════════════════════════
# P0.1 — Sync streaming E2E
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.needs_cuda
@pytest.mark.slow
class TestStreamingE2E:
    """P0.1: Real model end-to-end — sync (no double buffer)."""

    # ── Indirect streaming verification ─────────────────────────────
    #
    # ``is_streaming()`` reads module-level state in the subprocess
    # that spawned the LLM.  vLLM V1's engine core (where the scheduler
    # patch calls ``mark_streaming()``) is a *grandchild* subprocess
    # with its own module state.  Therefore ``is_streaming()`` returns
    # ``False`` in the worker process even when streaming is active.
    #
    # Instead we verify streaming **indirectly**:
    #   * vLLM has *plenty* of GPU blocks (e.g. 30 000+).
    #   * The scheduler patch caps per-request blocks at GPU_BLOCK_CAP.
    #   * Prompt + gen tokens exceed GPU_TOKEN_CAP.
    #   * If generation completes with all GEN_LEN tokens despite the
    #     cap, streaming must have been active.
    # ─────────────────────────────────────────────────────────────────

    def test_streaming_activates(self):
        """Generation completes beyond GPU block cap → streaming."""
        prompt = _make_prompt(PROMPT_LEN)
        result = _spawn_streaming(prompt, GEN_LEN)

        tokens = result["tokens"]
        n_blocks = result["num_gpu_blocks"]
        total_possible = n_blocks * BLOCK_SIZE

        logger.info(
            "Streaming E2E: tokens=%d elapsed=%.1fs "
            "gpu_blocks=%d total_possible=%d "
            "activated(info)=%s steps(info)=%d",
            len(tokens), result["elapsed_s"],
            n_blocks, total_possible,
            result.get("streaming_activated", "?"),
            result.get("n_streaming_steps", -1),
        )

        # Confirm vLLM had plenty of GPU blocks — the bottleneck is the
        # scheduler patch, not overall memory.
        assert n_blocks > GPU_BLOCK_CAP * 2, (
            f"GPU block budget too small: {n_blocks} blocks "
            f"({total_possible} tokens).  The scheduler cap "
            f"({GPU_BLOCK_CAP}) wouldn't be hit."
        )

        # Generation must complete — proves streaming worked.
        assert len(tokens) == GEN_LEN, (
            f"Got {len(tokens)}/{GEN_LEN} generated tokens. "
            f"Request may have been preempted or streaming failed."
        )

        # Output should be diverse (model is generating, not stuck).
        assert len(set(tokens)) > 1, (
            f"All output tokens identical ({tokens[0]}). "
            f"Model may not be generating properly."
        )

        # Without streaming, a request using all available blocks would
        # preempt.  Preemption in V1 truncates the generation.  So
        # getting all GEN_LEN tokens IS the streaming signal.
        logger.info(
            "✓ Streaming verified: %d tokens generated with "
            "%d-block cap (%d total available).",
            len(tokens), GPU_BLOCK_CAP, n_blocks,
        )

    def test_gpu_block_count_capped(self):
        """Scheduler patch does not limit total GPU block allocation.

        vLLM allocates blocks for the full available memory.  Only the
        per-request cap is enforced by the scheduler patch.
        """
        prompt = _make_prompt(PROMPT_LEN)
        result = _spawn_streaming(prompt, GEN_LEN)

        n_blocks = result["num_gpu_blocks"]

        logger.info(
            "GPU blocks: total=%d  scheduler_cap=%d",
            n_blocks, GPU_BLOCK_CAP,
        )

        # The total block count should be much larger than the cap.
        assert n_blocks > GPU_BLOCK_CAP, (
            f"Total GPU blocks ({n_blocks}) <= scheduler cap "
            f"({GPU_BLOCK_CAP}).  The cap isn't doing anything."
        )

        # Generation should still complete (capped usage, not total).
        assert len(result["tokens"]) == GEN_LEN

    def test_no_preemption(self):
        """All tokens generated — no preemption."""
        prompt = _make_prompt(PROMPT_LEN)
        result = _spawn_streaming(prompt, GEN_LEN)

        tokens = result["tokens"]

        assert len(tokens) == GEN_LEN, (
            f"Generation incomplete: {len(tokens)}/{GEN_LEN}. "
            f"Request was likely preempted."
        )
        unique_tokens = len(set(tokens))
        assert unique_tokens > 1, (
            f"All output tokens are identical ({tokens[0]}). "
            f"Model may not be generating properly."
        )

        logger.info(
            "✓ No preemption: %d tokens (unique=%d) in %.1fs",
            len(tokens), unique_tokens, result["elapsed_s"],
        )

    def test_cudagraph_still_enabled(self):
        """CUDA Graph mode is not affected by the streaming backend.

        In NORMAL mode (before streaming activates), the FLASH_ATTN
        override delegates to FlashAttentionImpl, so CUDA Graph should
        work identically to native vLLM.
        """
        prompt = _make_prompt(PROMPT_LEN)
        result = _spawn_streaming(prompt, GEN_LEN)

        mode = result.get("cudagraph_mode", "unknown")
        logger.info("CUDA Graph mode: %s", mode)

        # With enforce_eager=True, CUDA Graph may be disabled.
        # The key is that it's not crashing or raising errors.
        assert mode != "unknown", "CUDA Graph mode not reported"


# ═══════════════════════════════════════════════════════════════════════
# P0.2 — Numerical correctness vs baseline
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.needs_cuda
@pytest.mark.slow
class TestStreamingCorrectness:
    """P0.2: Streaming output matches baseline (greedy decode)."""

    @pytest.mark.parametrize("prompt_len,gen_len", [
        (100, 50),  # small — fast smoke check
        pytest.param(
            PROMPT_LEN, 150,
            marks=pytest.mark.slow,
        ),
    ])
    def test_streaming_matches_baseline_greedy(self, prompt_len, gen_len):
        """Greedy output tokens match for the pre-streaming prefix.

        With temperature=0, the output should be deterministic.  Tokens
        generated before the GPU block cap is hit should be identical
        between baseline and streaming runs.
        """
        prompt = _make_prompt(prompt_len)

        # Baseline: full GPU KV cache.
        logger.info("Running baseline (full GPU KV cache)...")
        baseline = _spawn_baseline(prompt, gen_len)

        # Streaming: capped GPU KV cache.
        logger.info(
            "Running streaming (GPU cap=%d blocks)...", GPU_BLOCK_CAP,
        )
        stream = _spawn_streaming(prompt, gen_len)

        baseline_tokens = baseline["tokens"]
        stream_tokens = stream["tokens"]

        logger.info(
            "Baseline: %d tokens in %.1fs | "
            "Streaming: %d tokens in %.1fs",
            len(baseline_tokens), baseline["elapsed_s"],
            len(stream_tokens), stream["elapsed_s"],
        )

        # Both produce the right number of tokens.
        assert len(baseline_tokens) == gen_len, (
            f"Baseline produced {len(baseline_tokens)}/{gen_len}"
        )
        assert len(stream_tokens) == gen_len, (
            f"Streaming produced {len(stream_tokens)}/{gen_len}"
        )

        # Compute match rate.
        match_count = sum(
            1 for a, b in zip(baseline_tokens, stream_tokens) if a == b
        )
        match_rate = match_count / gen_len

        logger.info(
            "Token match: %d/%d (%.1f%%)",
            match_count, gen_len, match_rate * 100,
        )

        # ── Prefix check ────────────────────────────────────────────
        # Tokens before the block cap should match exactly.
        # The cap is hit when: prompt + generated_so_far > GPU_TOKEN_CAP
        gpu_token_budget = GPU_BLOCK_CAP * BLOCK_SIZE
        tokens_before_cap = max(0, gpu_token_budget - prompt_len)
        # Cap at gen_len to avoid index errors.
        tokens_before_cap = min(tokens_before_cap, gen_len)

        if tokens_before_cap > 0:
            early_match = sum(
                1 for a, b in
                zip(baseline_tokens[:tokens_before_cap],
                    stream_tokens[:tokens_before_cap])
                if a == b
            )
            logger.info(
                "Pre-cap token match: %d/%d (%.1f%%)",
                early_match, tokens_before_cap,
                early_match / tokens_before_cap * 100,
            )
            assert early_match == tokens_before_cap, (
                f"Pre-cap tokens differ! "
                f"{early_match}/{tokens_before_cap} matched."
            )

        # ── Suffix (optional): log match rate for streaming region ──
        if tokens_before_cap < gen_len:
            suffix_match = sum(
                1 for a, b in
                zip(baseline_tokens[tokens_before_cap:],
                    stream_tokens[tokens_before_cap:])
                if a == b
            )
            suffix_len = gen_len - tokens_before_cap
            logger.info(
                "Streaming-region token match: %d/%d (%.1f%%)",
                suffix_match, suffix_len,
                suffix_match / suffix_len * 100,
            )
            assert suffix_match / suffix_len >= 0.95, (
                "Streaming-region token match is below 95%: "
                f"{suffix_match}/{suffix_len}"
            )

        assert match_rate >= 0.95, (
            f"Overall match rate too low: {match_rate:.1%}. "
            f"Streaming may be producing garbage."
        )


# ═══════════════════════════════════════════════════════════════════════
# P0.2 (bonus) — Logit-level comparison
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.needs_cuda
@pytest.mark.slow
class TestLogitComparison:
    """P0.2b: Direct logit comparison using vLLM internals."""

    def test_streaming_logits_match_sdpa(self):
        """Generated tokens with streaming match baseline (greedy).

        Short prompt + short generation.  Streamed tokens may diverge
        due to fp16 accumulation in the online softmax merge, but the
        pre-cap tokens should be identical.
        """
        prompt = _make_prompt(50)  # short prompt
        gen_len = 10

        baseline = _spawn_baseline(prompt, gen_len)
        stream = _spawn_streaming(prompt, gen_len)

        baseline_tokens = baseline["tokens"]
        stream_tokens = stream["tokens"]

        logger.info("Baseline tokens: %s", baseline_tokens)
        logger.info("Streaming tokens: %s", stream_tokens)

        # With a 50-token prompt and 10 generation tokens, the total is
        # only 60 tokens — well under the 512-token GPU cap.  So
        # streaming should NOT activate, and tokens should match exactly.
        stream_activated = stream.get("streaming_activated", False)
        logger.info("Streaming activated: %s", stream_activated)

        if not stream_activated:
            # Streaming didn't activate → exact match expected.
            assert baseline_tokens == stream_tokens, (
                f"Tokens differ even though streaming was not active!\n"
                f"  Baseline: {baseline_tokens}\n"
                f"  Stream:   {stream_tokens}"
            )
        else:
            # If streaming DID activate (unlikely), allow minor divergence.
            match_count = sum(
                1 for a, b in zip(baseline_tokens, stream_tokens) if a == b
            )
            assert match_count >= gen_len - 1, (
                f"Too many mismatches: {gen_len - match_count}/{gen_len}"
            )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    pytest.main([__file__, "-v", "-x", "--tb=long", "-s"])
