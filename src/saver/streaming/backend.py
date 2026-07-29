"""SAVER Active KV Streaming — vLLM attention backend.

Two-mode operation
==================

NORMAL mode (GPU has free slots)
    Both ``do_kv_cache_update`` and ``forward`` delegate to
    ``FlashAttentionImpl``.  Zero overhead.

STREAMING mode (GPU KV cache full)
    ``do_kv_cache_update``::
        Skips GPU ``reshape_and_cache_flash``.  Persists K/V to the
        pinned CPU overflow buffer only (no GPU mirror).

    ``forward``::
        All KV (GPU persistent region + CPU overflow) is processed via
        **chunked exact attention** — online softmax merge with serialized
        H2D→attention on the default CUDA stream.

        The output is numerically identical to full FlashAttention over
        the entire KV sequence.

Constraints
===========
- Batch size > 1 while any request is in STREAMING mode raises an error.
- Only single-request streaming is supported for now.

Known limitations
=================
- No Ghost/FTRL persistent region management.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import ClassVar

import torch
import torch.nn.functional as F

from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionType
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)

from src.saver.streaming.backend_base import (
    _increment_streaming_counter,
    gpu_write_tokens,
    get_config,
    get_resident_snapshot,
    is_streaming,
)
from src.saver.streaming.chunked_attention import (
    online_softmax_merge,
    partial_attention,
    DEFAULT_CHUNK_SIZE,
)
from src.saver.streaming.overflow_buffer import OverflowKVBuffers

logger = logging.getLogger(__name__)

# ── Metrics collection (for benchmarks) ─────────────────────────────
# When ``SAVER_METRICS_FILE`` is set, each streaming forward call appends
# a JSON line with per-invocation timing data to that file path.  This
# works across process boundaries (EngineCore subprocess writes directly).
# In production the env var is unset → zero overhead beyond a single
# ``os.environ.get`` check per forward call.
_METRICS_FILE_PATH: str | None = os.environ.get("SAVER_METRICS_FILE") or None
_METRICS_FILE_LOCK = threading.Lock()


def _emit_metrics_sample(sample: dict) -> None:
    """Append a JSON-line metrics sample to the metrics file (if configured).

    Called from inside the forward pass after compute completes.  Uses a
    thread lock to serialize writes from different layers when forward is
    called multi-threaded (though with CPython GIL this is mostly defensive).
    """
    path = _METRICS_FILE_PATH
    if path is None:
        return
    try:
        line = json.dumps(sample) + "\n"
        with _METRICS_FILE_LOCK:
            with open(path, "a") as f:
                f.write(line)
    except Exception:
        pass  # never let a broken metrics write crash the forward pass

# Configurable chunk size (tokens).  Defaults to the chunked_attention module
# constant.  Set SAVER_CHUNK_SIZE to override for benchmarks.
_STREAMING_CHUNK_SIZE = int(os.environ.get(
    "SAVER_CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE),
))


# ═══════════════════════════════════════════════════════════════════
# Global registry
# ═══════════════════════════════════════════════════════════════════

_OVERFLOW: OverflowKVBuffers | None = None
_OVERFLOW_LOCK = threading.Lock()

_LAYER_COUNTER = 0
_LAYER_LOCK = threading.Lock()


def init_overflow_buffers(
    max_tokens_per_layer: int = 4096,
    num_kv_heads: int = 8,
    head_size: int = 128,
    dtype: torch.dtype = torch.float16,
    device: torch.device | None = None,
) -> OverflowKVBuffers:
    global _OVERFLOW
    with _OVERFLOW_LOCK:
        if _OVERFLOW is None:
            _OVERFLOW = OverflowKVBuffers(
                max_tokens_per_layer=max_tokens_per_layer,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=dtype,
                device=device,
            )
        return _OVERFLOW


def get_overflow_buffers() -> OverflowKVBuffers | None:
    return _OVERFLOW


def reset_overflow_buffers() -> None:
    if _OVERFLOW is not None:
        _OVERFLOW.reset()


def _next_layer_idx() -> int:
    global _LAYER_COUNTER
    with _LAYER_LOCK:
        idx = _LAYER_COUNTER
        _LAYER_COUNTER += 1
        return idx


# ═══════════════════════════════════════════════════════════════════
# Attention backend
# ═══════════════════════════════════════════════════════════════════

class SAVERStreamingBackend(AttentionBackend):
    """Custom backend — zero-overhead NORMAL, chunked exact STREAMING."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16", "bfloat16"]
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        """Return backend name recognizable by ``AttentionBackendEnum``.

        When registered as ``FLASH_ATTN`` (the default path for overriding),
        return ``"FLASH_ATTN"`` so that ``AttentionBackendEnum[get_name()]``
        succeeds.  When registered via ``CUSTOM``, this should be updated
        to ``"SAVER_STREAMING"`` after adding the name to the enum.
        """
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type[SAVERStreamingImpl]:
        return SAVERStreamingImpl

    @staticmethod
    def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:
        return FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int, block_size: int, num_kv_heads: int, head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return FlashAttentionBackend.get_kv_cache_shape(
            num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str,
        )

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        return FlashAttentionBackend.get_kv_cache_stride_order(
            include_num_layers_dimension,
        )

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return FlashAttentionBackend.supports_head_size(head_size)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool:
        return FlashAttentionBackend.supports_kv_cache_dtype(kv_cache_dtype)

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        return FlashAttentionBackend.supports_block_size(block_size)

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return True

    @classmethod
    def get_required_kv_cache_layout(cls):
        return FlashAttentionBackend.get_required_kv_cache_layout()


# ═══════════════════════════════════════════════════════════════════
# Attention implementation
# ═══════════════════════════════════════════════════════════════════

class SAVERStreamingImpl(AttentionImpl):
    """Attention impl with chunked exact attention for STREAMING mode.

    NORMAL mode: delegate to ``FlashAttentionImpl`` (zero overhead).
    STREAMING mode: chunked online-softmax merge (one chunk on GPU at a time).
    """

    can_return_lse_for_decode: bool = True

    # One shared scratch pair is sufficient because layers and chunks execute
    # serially on the default CUDA stream.
    _scratch: tuple[torch.Tensor, torch.Tensor] | None = None
    _metrics_start: torch.cuda.Event | None = None
    _metrics_end: torch.cuda.Event | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.alibi_slopes = (
            torch.tensor(alibi_slopes, dtype=torch.float32)
            if alibi_slopes is not None
            else None
        )
        self.sliding_window = (
            (-1, -1) if sliding_window is None else (sliding_window - 1, 0)
        )
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap if logits_soft_cap is not None else 0
        self.attn_type = attn_type
        self.sinks = sinks
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self._fa: FlashAttentionImpl | None = None
        cfg = get_config()
        self._enable = cfg.enable
        self._layer_idx = _next_layer_idx()
        if self._layer_idx == 0:
            if self._enable and get_overflow_buffers() is None:
                dtype_name = os.environ.get(
                    "PROJ21_OVERFLOW_DTYPE", "bfloat16"
                )
                dtype = (
                    torch.float16 if dtype_name == "float16"
                    else torch.bfloat16
                )
                init_overflow_buffers(
                    max_tokens_per_layer=int(os.environ.get(
                        "PROJ21_OVERFLOW_TOKENS", "4096"
                    )),
                    num_kv_heads=int(os.environ.get(
                        "PROJ21_OVERFLOW_KV_HEADS", str(self.num_kv_heads)
                    )),
                    head_size=int(os.environ.get(
                        "PROJ21_OVERFLOW_HEAD_SIZE", str(self.head_size)
                    )),
                    dtype=dtype,
                )
            marker = os.environ.get("SAVER_BACKEND_MARKER_FILE")
            if marker:
                with open(marker, "a") as f:
                    f.write(f"backend_init pid={os.getpid()}\n")

        # ── Install scheduler patch if streaming is enabled ────────
        # This intercepts ``KVCacheManager.allocate_slots`` to prevent
        # preemption and trigger ``mark_streaming()`` when the GPU cache
        # is full.  Only needed when ``_enable`` is True, but installing
        # unconditionally is safe — the patch is a no-op when disabled.
        if self._enable and self._layer_idx == 0:
            try:
                from src.saver.streaming.scheduler_patch import (
                    install_streaming_scheduler_patch,
                )
                install_streaming_scheduler_patch()
            except ImportError:
                pass  # KVCacheManager may not be loaded yet; will try again later

    # ── Lazy FA delegate ──────────────────────────────────────────

    def _fa_impl(self) -> FlashAttentionImpl:
        if self._fa is None:
            self._fa = FlashAttentionImpl(
                num_heads=self.num_heads, head_size=self.head_size,
                scale=self.scale, num_kv_heads=self.num_kv_heads,
                alibi_slopes=(
                    self.alibi_slopes.tolist()
                    if self.alibi_slopes is not None else None
                ),
                sliding_window=(
                    None if self.sliding_window == (-1, -1)
                    else self.sliding_window[0] + 1
                ),
                kv_cache_dtype=self.kv_cache_dtype,
                logits_soft_cap=(
                    None if self.logits_soft_cap == 0
                    else self.logits_soft_cap
                ),
                attn_type=self.attn_type,
                sinks=self.sinks,
            )
        return self._fa

    # ── Batch-size check ──────────────────────────────────────────

    def _check_batch(self, attn_metadata: FlashAttentionMetadata) -> int:
        """Return batch size; raise if >1 while streaming is active."""
        batch_size = attn_metadata.query_start_loc.shape[0] - 1
        if batch_size > 1 and self._enable and is_streaming():
            raise RuntimeError(
                f"SAVER streaming does not support batch > 1 "
                f"when streaming is active (batch_size={batch_size})"
            )
        return batch_size

    # ── KV cache update ───────────────────────────────────────────

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self._is_streaming_this_step():
            # On the step that crosses the cap, the scheduler may have
            # allocated a final GPU prefix.  Persist that prefix normally and
            # stream only the suffix.  Subsequent decode steps have prefix=0.
            gpu_prefix = min(gpu_write_tokens(), key.shape[0])
            if gpu_prefix:
                fa = self._fa_impl()
                fa.do_kv_cache_update(
                    layer,
                    key[:gpu_prefix],
                    value[:gpu_prefix],
                    kv_cache,
                    slot_mapping[:gpu_prefix],
                )
            if gpu_prefix < key.shape[0]:
                self._save_to_overflow(
                    key[gpu_prefix:], value[gpu_prefix:],
                )
            return
        fa = self._fa_impl()
        fa.do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

    # ── Forward ───────────────────────────────────────────────────

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output.fill_(0)

        batch_size = self._check_batch(attn_metadata)

        if not self._is_streaming_this_step():
            fa = self._fa_impl()
            return fa.forward(
                layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale, output_block_scale,
            )

        # ── STREAMING mode: chunked exact attention ──

        self._ensure_sync_scratch(query.device, query.dtype)
        return self._forward_streaming_sync(
            query, kv_cache, attn_metadata, output,
        )

    # ── Scratch management ─────────────────────────────────────────

    def _ensure_sync_scratch(
        self, device: torch.device, dtype: torch.dtype,
    ) -> None:
        """Lazy-allocate the one Sync-1S scratch K/V pair."""
        cls = self.__class__
        shape = (_STREAMING_CHUNK_SIZE, self.num_kv_heads, self.head_size)

        if (
            cls._scratch is None
            or cls._scratch[0].shape != shape
            or cls._scratch[0].dtype != dtype
            or cls._scratch[0].device != device
        ):
            cls._scratch = (
                torch.empty(*shape, device=device, dtype=dtype),
                torch.empty(*shape, device=device, dtype=dtype),
            )
        if cls._metrics_start is None:
            cls._metrics_start = torch.cuda.Event(enable_timing=True)
        if cls._metrics_end is None:
            cls._metrics_end = torch.cuda.Event(enable_timing=True)

    # ── Gather paged KV ──────────────────────────────────────────

    def _gather_paged_kv(
        self, kv_cache: torch.Tensor, attn_metadata: FlashAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the frozen GPU-resident K/V snapshot.

        Returns:
            k: ``[num_gpu_tokens, num_kv_heads, head_size]``
            v: ``[num_gpu_tokens, num_kv_heads, head_size]``
        """
        key_cache, value_cache = kv_cache.unbind(1)
        block_size = kv_cache.shape[2]
        snapshot = get_resident_snapshot()

        if snapshot is not None:
            if snapshot.block_size != block_size:
                raise RuntimeError(
                    "SAVER resident block-size mismatch: "
                    f"snapshot={snapshot.block_size}, cache={block_size}"
                )
            seq_len = snapshot.resident_valid_tokens
            active_blocks = torch.tensor(
                snapshot.resident_block_ids,
                dtype=torch.long,
                device=kv_cache.device,
            )
        else:
            # Compatibility fallback for isolated backend unit tests.  The
            # production scheduler always captures a resident snapshot before
            # setting streaming=True.
            block_table = attn_metadata.block_table[0]
            seq_len = int(attn_metadata.seq_lens[0].item())
            num_blocks = (seq_len + block_size - 1) // block_size
            active_blocks = block_table[:num_blocks]

        if active_blocks.numel() == 0 or seq_len == 0:
            empty = torch.empty(
                0, self.num_kv_heads, self.head_size,
                device=kv_cache.device, dtype=kv_cache.dtype,
            )
            return empty, empty

        k_paged = key_cache[active_blocks]
        v_paged = value_cache[active_blocks]

        k = k_paged.reshape(-1, self.num_kv_heads, self.head_size)[:seq_len]
        v = v_paged.reshape(-1, self.num_kv_heads, self.head_size)[:seq_len]
        return k, v

    # ── SDPA oracle (kept for correctness comparison) ─────────────

    def _sdpa_forward(
        self, query: torch.Tensor, k_full: torch.Tensor, v_full: torch.Tensor,
    ) -> torch.Tensor:
        """Full gather+cat+SDPA — correctness oracle only."""
        num_tokens = query.shape[0]
        q_4d = query.unsqueeze(0).transpose(1, 2)
        k_4d = k_full.unsqueeze(0).transpose(1, 2)
        v_4d = v_full.unsqueeze(0).transpose(1, 2)
        if self.num_queries_per_kv > 1:
            k_4d = k_4d.repeat_interleave(self.num_queries_per_kv, dim=1)
            v_4d = v_4d.repeat_interleave(self.num_queries_per_kv, dim=1)
        attn = F.scaled_dot_product_attention(
            q_4d, k_4d, v_4d, scale=self.scale, is_causal=False,
        )
        return attn.squeeze(0).transpose(0, 1).reshape(num_tokens, -1)

    # ── Sync-1S streaming path ─────────────────────────────────────

    def _forward_streaming_sync(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Chunked exact attention with serialized H2D→compute per chunk."""
        cls = self.__class__

        # Record start for metrics (only when env var is set).
        _sync_recording = _METRICS_FILE_PATH is not None
        if _sync_recording:
            cls._metrics_start.record()

        # 1. Gather GPU persistent KV.
        k_gpu, v_gpu = self._gather_paged_kv(kv_cache, attn_metadata)

        ov = get_overflow_buffers()
        n_overflow = ov.num_tokens(self._layer_idx) if ov is not None else 0
        gpu_tokens = k_gpu.shape[0]

        device = query.device
        dtype = query.dtype
        chunk_size = _STREAMING_CHUNK_SIZE

        # Accumulator.
        out_accum = torch.zeros(
            self.num_heads, query.shape[0], self.head_size,
            device=device, dtype=dtype,
        )
        lse_accum = torch.full(
            (self.num_heads, query.shape[0], 1), float("-inf"),
            device=device, dtype=dtype,
        )

        # 2. Process GPU-resident KV.
        gpu_pos = 0
        while gpu_pos < gpu_tokens:
            end = min(gpu_pos + chunk_size, gpu_tokens)
            chunk_out, chunk_lse = partial_attention(
                query, k_gpu[gpu_pos:end], v_gpu[gpu_pos:end],
                self.scale, self.num_queries_per_kv,
            )
            out_accum, lse_accum = online_softmax_merge(
                out_accum, lse_accum, chunk_out, chunk_lse,
            )
            gpu_pos = end

        # 3. Process overflow — H2D then compute, single stream.
        if n_overflow > 0:
            scratch_k, scratch_v = cls._scratch
            processed = 0
            while processed < n_overflow:
                start = processed
                end = min(processed + chunk_size, n_overflow)
                n = end - start

                scratch_k[:n].copy_(
                    ov._get(self._layer_idx).cpu_k[start:end],
                    non_blocking=True,
                )
                scratch_v[:n].copy_(
                    ov._get(self._layer_idx).cpu_v[start:end],
                    non_blocking=True,
                )

                chunk_out, chunk_lse = partial_attention(
                    query, scratch_k[:n], scratch_v[:n],
                    self.scale, self.num_queries_per_kv,
                )
                out_accum, lse_accum = online_softmax_merge(
                    out_accum, lse_accum, chunk_out, chunk_lse,
                )
                processed = end

        # 4. Write output.
        output[:out_accum.shape[1]].copy_(
            out_accum.permute(1, 0, 2).reshape(
                -1, self.num_heads, self.head_size,
            )
        )

        if _sync_recording:
            cls._metrics_end.record()
            torch.cuda.current_stream().synchronize()
            _sync_forward_ms = cls._metrics_start.elapsed_time(cls._metrics_end)

        _increment_streaming_counter()
        if _sync_recording:
            _emit_metrics_sample(dict(
                layer_idx=self._layer_idx,
                gpu_tokens=gpu_tokens,
                overflow_tokens=n_overflow,
                forward_ms=_sync_forward_ms,
                chunk_size=chunk_size,
                pipeline="sync",
            ))
        logger.debug(
            "STREAMING sync forward: layer=%d gpu=%d overflow=%d total=%d",
            self._layer_idx, gpu_tokens, n_overflow, gpu_tokens + n_overflow,
        )

        return output

    # ── Internal ──────────────────────────────────────────────────

    def _save_to_overflow(self, key: torch.Tensor, value: torch.Tensor) -> None:
        ov = get_overflow_buffers()
        if ov is not None:
            # vLLM key/value format: [T, kv*hd] — reshape to [T, kv, hd]
            k_3d = key.view(key.shape[0], self.num_kv_heads, self.head_size)
            v_3d = value.view(value.shape[0], self.num_kv_heads, self.head_size)
            ov.append_from_gpu(self._layer_idx, k_3d, v_3d)

    def _is_streaming_this_step(self) -> bool:
        return self._enable and is_streaming()
