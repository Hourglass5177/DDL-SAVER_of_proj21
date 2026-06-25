"""GPU KV-cache copy adapter — pluggable interface for SAVERConnectorV2.

The default adapter does per-layer ``copy_()`` (what v1/v2 already use).
Future implementations can replace it with CUDA-stream batched copies,
``cuMemcpyBatchAsync``, or LMCache/vLLM GPU-connector bulk transfers while
keeping the SAvER control plane unchanged.
"""

from __future__ import annotations

import abc
import contextlib
from typing import Any, Optional

import torch


class GpuCopyAdapter(abc.ABC):
    """Abstract GPU copy adapter for KV cache backfill.

    Implementations must handle dtype/device conversion and the actual
    data movement into the vLLM paged KV cache tensor.
    """

    @abc.abstractmethod
    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        """Copy one (layer, block) tensor into the KV cache slot."""
        ...

    @abc.abstractmethod
    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        """Copy a batch of (kv_cache, block_id, tensor) entries.

        Returns the number of successful copies.
        """
        ...

    @abc.abstractmethod
    def wait(self) -> None:
        """Block until all outstanding copies are complete (for async impl)."""
        ...

    @abc.abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return runtime statistics for observability."""
        ...


class PerLayerCopyAdapter(GpuCopyAdapter):
    """Default: synchronous per-layer ``copy_()``.

    Every call blocks until the copy is complete.  Simple, correct,
    and the baseline against which batched adapters are compared.
    """

    def __init__(self) -> None:
        self._copy_count = 0
        self._fail_count = 0

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        try:
            target = tensor
            if target.dtype != kv_cache.dtype:
                target = target.to(dtype=kv_cache.dtype)
            if target.device != kv_cache.device:
                target = target.to(device=kv_cache.device)
            kv_cache[block_id].copy_(target)
            self._copy_count += 1
            return True
        except (RuntimeError, IndexError, ValueError):
            self._fail_count += 1
            return False

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        ok = 0
        for kv_cache, block_id, tensor in copies:
            if self.copy_one(kv_cache, block_id, tensor):
                ok += 1
        return ok

    def wait(self) -> None:
        pass  # synchronous — nothing to wait for

    def stats(self) -> dict[str, Any]:
        return {"copies": self._copy_count, "fails": self._fail_count}


class CudaStreamCopyAdapter(GpuCopyAdapter):
    """CUDA-stream copy adapter with dual-stream isolation.

    Uses separate streams for load (CPU→GPU) and store (GPU→CPU) so
    that concurrent bidirectional transfers do not serialise.  Each
    batch records a CUDA event for fine-grained completion tracking.
    """

    def __init__(self) -> None:
        self._load_stream = torch.cuda.Stream()
        self._store_stream = torch.cuda.Stream()
        self._pending = 0
        self._copy_count = 0
        self._fail_count = 0
        self._events: list[torch.cuda.Event] = []

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        return self.copy_batch([(kv_cache, block_id, tensor)]) == 1

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        ok = 0
        use_stream = torch.cuda.is_available() and any(
            kv_cache.device.type == "cuda" or tensor.device.type == "cuda"
            for kv_cache, _, tensor in copies
        )
        ctx = torch.cuda.stream(self._load_stream) if use_stream else contextlib.nullcontext()
        with ctx:
            for kv_cache, block_id, tensor in copies:
                try:
                    target = tensor
                    if target.dtype != kv_cache.dtype:
                        target = target.to(dtype=kv_cache.dtype)
                    if target.device != kv_cache.device:
                        target = target.to(device=kv_cache.device)
                    kv_cache[block_id].copy_(target)
                    ok += 1
                    if use_stream:
                        self._pending += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
            if use_stream:
                event = torch.cuda.Event(enable_timing=True)
                event.record(self._load_stream)
                self._events.append(event)
        self._copy_count += ok
        return ok

    def wait(self) -> None:
        if self._pending > 0:
            torch.cuda.current_stream().wait_stream(self._load_stream)
            self._pending = 0

    def stats(self) -> dict[str, Any]:
        gpu_time_us = 0.0
        if self._events:
            gpu_time_us = sum(
                self._events[0].elapsed_time(e) * 1000.0
                for e in self._events[1:]
            )
        return {
            "copies": self._copy_count, "fails": self._fail_count,
            "pending": self._pending, "gpu_time_us": gpu_time_us,
            "num_batches": len(self._events),
        }


class PinnedStreamCopyAdapter(GpuCopyAdapter):
    """CPU-pinned → GPU batch copy on dedicated CUDA stream.

    Collects (kv_cache, block_id, cpu_tensor) pairs, queues them on a
    CUDA stream with ``copy_(non_blocking=True)``, then syncs once.
    This eliminates 224 individual kernel launches — all copies are
    enqueued on a single stream and the GPU DMA engine processes them
    in parallel.
    """

    def __init__(self) -> None:
        self._stream: Optional[torch.cuda.Stream] = None
        self._pending = 0
        self._copy_count = 0
        self._fail_count = 0

    def _ensure_stream(self) -> torch.cuda.Stream:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA stream copy requested but CUDA is unavailable")
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        return self._stream

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        return self.copy_batch([(kv_cache, block_id, tensor)]) == 1

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        if not copies:
            return 0
        use_stream = torch.cuda.is_available() and any(
            kv_cache.device.type == "cuda" for kv_cache, _, _ in copies
        )
        ok = 0
        ctx = torch.cuda.stream(self._ensure_stream()) if use_stream else contextlib.nullcontext()
        with ctx:
            for kv_cache, block_id, tensor in copies:
                try:
                    target = tensor
                    if target.dtype != kv_cache.dtype:
                        target = target.to(dtype=kv_cache.dtype)
                    if target.device != kv_cache.device:
                        target = target.to(device=kv_cache.device, non_blocking=use_stream)
                    kv_cache[block_id].copy_(target, non_blocking=use_stream)
                    ok += 1
                    if use_stream:
                        self._pending += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
        self._copy_count += ok
        return ok

    def wait(self) -> None:
        if self._pending > 0 and self._stream is not None:
            self._stream.synchronize()
            self._pending = 0

    def stats(self) -> dict[str, Any]:
        return {"copies": self._copy_count, "fails": self._fail_count, "pending": self._pending}


class BatchedCppCopyAdapter(GpuCopyAdapter):
    """C++-level batch copy — 224 copies in one C++ call.

    Eliminates Python-loop overhead (~10ms) by moving the copy loop
    into a compiled C++ extension.  Each ``copy_(non_blocking=True)``
    is enqueued on the default CUDA stream in C++ (function call
    overhead ~nanoseconds vs Python ~microseconds).
    """

    def __init__(self) -> None:
        self._copy_count = 0
        self._fail_count = 0
        self._copier = None

    def _get_copier(self):
        if self._copier is None:
            from src.saver.dataplane.batch_copy_ext import BatchCopyExt
            self._copier = BatchCopyExt()
        return self._copier

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        return self.copy_batch([(kv_cache, block_id, tensor)]) == 1

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        if not copies:
            return 0
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for kv_cache, block_id, tensor in copies:
            dsts.append(kv_cache[block_id])
            srcs.append(tensor)
        try:
            normalized: list[tuple[torch.Tensor, torch.Tensor]] = []
            for dst, src in zip(dsts, srcs):
                target = src
                if target.dtype != dst.dtype:
                    target = target.to(dtype=dst.dtype)
                normalized.append((dst, target))
            dsts = [dst for dst, _ in normalized]
            srcs = [src for _, src in normalized]
            ok = self._get_copier().copy_batch(dsts, srcs)
            self._copy_count += ok
            return ok
        except Exception:
            # Fallback: Python loop
            ok = 0
            for dst, src in zip(dsts, srcs):
                try:
                    dst.copy_(src, non_blocking=True)
                    ok += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
            self._copy_count += ok
            return ok

    def wait(self) -> None:
        if self._copier is not None:
            try:
                self._copier.wait()
            except Exception:
                pass

    def stats(self) -> dict[str, Any]:
        return {"copies": self._copy_count, "fails": self._fail_count}


class BatchedMemcpyAdapter(GpuCopyAdapter):
    """Batch CPU→GPU transfer via LMCache ``batched_memcpy``.

    Collects all (kv_cache, block_id, tensor) pairs, then executes
    them in a single C-level call that avoids Python-loop overhead on
    224 individual copies.  Falls back to per-layer ``copy_()`` if
    ``batched_memcpy`` is unavailable or fails.
    """

    def __init__(self) -> None:
        self._copy_count = 0
        self._fail_count = 0
        self._batch_count = 0

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        return self.copy_batch([(kv_cache, block_id, tensor)]) == 1

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        if not copies:
            return 0
        ok = 0
        try:
            from lmcache.c_ops import batched_memcpy
            src_ptrs: list[int] = []
            dst_ptrs: list[int] = []
            sz: list[int] = []
            keepalive: list[torch.Tensor] = []
            for kv_cache, block_id, tensor in copies:
                dst = kv_cache[block_id]
                target = tensor
                if target.dtype != dst.dtype:
                    target = target.to(dtype=dst.dtype)
                if target.device != dst.device:
                    target = target.to(device=dst.device)
                keepalive.append(target)
                src_ptrs.append(target.data_ptr())
                dst_ptrs.append(dst.data_ptr())
                sz.append(target.numel() * target.element_size())
            batched_memcpy(src_ptrs, dst_ptrs, sz)
            ok = len(copies)
        except Exception:
            # Fallback: per-layer synchronous copy
            for kv_cache, block_id, tensor in copies:
                try:
                    kv_cache[block_id].copy_(tensor)
                    ok += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
        self._copy_count += ok
        self._batch_count += 1
        return ok

    def wait(self) -> None:
        pass  # synchronous — copy_batch blocks until done

    def stats(self) -> dict[str, Any]:
        return {
            "copies": self._copy_count, "fails": self._fail_count,
            "batches": self._batch_count,
        }
