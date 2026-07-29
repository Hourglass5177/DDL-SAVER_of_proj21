"""Overflow KV buffer — pinned CPU storage with on-demand H2D chunk loading.

Unlike the earlier design which mirrored all overflow to GPU, this module
stores overflow K/V exclusively on CPU (pinned) and provides a targeted
``h2d_slice`` method that copies one chunk at a time into a caller-provided
GPU scratch buffer.  This enables chunked exact attention without requiring
all overflow tokens to be GPU-resident simultaneously.

Usage::

    buf = OverflowKVBuffers(4096, 8, 128, torch.float16, device)

    # In do_kv_cache_update (one token per call):
    buf.append_from_gpu(layer_idx, key, value)

    # In forward (chunked):
    scratch_k = torch.empty(chunk_size, kv_heads, hd, device=device, dtype=dtype)
    scratch_v = torch.empty(chunk_size, kv_heads, hd, device=device, dtype=dtype)
    for chunk_start in range(0, buf.num_tokens(layer_idx), chunk_size):
        chunk_end = min(chunk_start + chunk_size, buf.num_tokens(layer_idx))
        n = chunk_end - chunk_start
        buf.h2d_slice(layer_idx, chunk_start, chunk_end,
                      scratch_k[:n], scratch_v[:n])
        # ... attention on scratch_k, scratch_v ...
"""

from __future__ import annotations

import logging
import threading

import torch

logger = logging.getLogger(__name__)


class _LayerBuffer:
    """Per-layer overflow storage (CPU pinned only)."""

    __slots__ = ("cpu_k", "cpu_v", "count", "data_ready")

    def __init__(
        self,
        max_tokens: int,
        num_kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        pin = device.type == "cuda"
        self.cpu_k = torch.empty(
            max_tokens, num_kv_heads, head_size,
            dtype=dtype, pin_memory=pin,
        )
        self.cpu_v = torch.empty(
            max_tokens, num_kv_heads, head_size,
            dtype=dtype, pin_memory=pin,
        )
        self.count = 0
        self.data_ready = (
            torch.cuda.Event() if device.type == "cuda" else None
        )


class OverflowKVBuffers:
    """Per-layer pinned CPU overflow KV storage with on-demand H2D slicing.

    Thread-safe: ``_LayerBuffer`` creation and count updates are locked.
    """

    def __init__(
        self,
        max_tokens_per_layer: int = 4096,
        num_kv_heads: int = 8,
        head_size: int = 128,
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
    ):
        self.max_tokens = max_tokens_per_layer
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.dtype = dtype
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self._buffers: dict[int, _LayerBuffer] = {}
        self._lock = threading.Lock()

        logger.info(
            "OverflowKVBuffers: %d tokens/layer × %d kv_heads × %d head (%s) ≈ %.1f MB/layer",
            max_tokens_per_layer, num_kv_heads, head_size, dtype,
            (max_tokens_per_layer * num_kv_heads * head_size
             * dtype.itemsize * 2 / 1024 / 1024),
        )

    # ── Lazily get or create per-layer buffer ─────────────────────

    def _get(self, layer_idx: int) -> _LayerBuffer:
        with self._lock:
            buf = self._buffers.get(layer_idx)
            if buf is None:
                buf = _LayerBuffer(
                    self.max_tokens, self.num_kv_heads, self.head_size,
                    self.dtype, self.device,
                )
                self._buffers[layer_idx] = buf
            return buf

    # ── Append (CPU-only) ─────────────────────────────────────────

    def append_from_gpu(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Copy one decode step's K/V from GPU to the pinned CPU buffer.

        GPU → pinned CPU (async via ``non_blocking``).  No GPU-resident copy
        is made — call ``h2d_slice`` later to load specific chunks.
        """
        buf = self._get(layer_idx)
        idx = buf.count
        assert idx < self.max_tokens, (
            f"Overflow buffer full for layer {layer_idx} "
            f"({idx}/{self.max_tokens})"
        )
        num_new = key.shape[0]
        new_end = idx + num_new
        assert new_end <= self.max_tokens

        k_det = key.detach()
        v_det = value.detach()

        # GPU → pinned CPU (async).
        buf.cpu_k[idx:new_end].copy_(k_det, non_blocking=True)
        buf.cpu_v[idx:new_end].copy_(v_det, non_blocking=True)
        if buf.data_ready is not None:
            buf.data_ready.record(
                stream=stream or torch.cuda.current_stream(self.device)
            )

        buf.count = new_end

    # ── On-demand H2D slice ───────────────────────────────────────

    def h2d_slice(
        self,
        layer_idx: int,
        start: int,
        end: int,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """H2D copy of ``cpu[start:end]`` into pre-allocated GPU *dst* tensors.

        Args:
            layer_idx: model layer.
            start, end: token range (Python ints, end exclusive).
            dst_k: GPU tensor, shape ``[end-start, num_kv_heads, head_size]``.
            dst_v: same shape as ``dst_k``.
            stream: optional CUDA stream for async copy.
        """
        buf = self._get(layer_idx)
        n = end - start
        assert n > 0
        if stream is not None:
            if buf.data_ready is not None:
                stream.wait_event(buf.data_ready)
            with torch.cuda.stream(stream):
                dst_k.copy_(buf.cpu_k[start:end], non_blocking=True)
                dst_v.copy_(buf.cpu_v[start:end], non_blocking=True)
        else:
            if buf.data_ready is not None:
                torch.cuda.current_stream(self.device).wait_event(
                    buf.data_ready
                )
            dst_k.copy_(buf.cpu_k[start:end], non_blocking=True)
            dst_v.copy_(buf.cpu_v[start:end], non_blocking=True)

    # ── Accessors ─────────────────────────────────────────────────

    def num_tokens(self, layer_idx: int) -> int:
        """Number of overflow tokens accumulated for this layer."""
        with self._lock:
            buf = self._buffers.get(layer_idx)
            return buf.count if buf is not None else 0

    def num_tokens_all(self) -> dict[int, int]:
        with self._lock:
            return {k: buf.count for k, buf in self._buffers.items()}

    # ── Management ─────────────────────────────────────────────────

    def reset(self) -> None:
        with self._lock:
            for buf in self._buffers.values():
                buf.count = 0

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(buf.count for buf in self._buffers.values())
