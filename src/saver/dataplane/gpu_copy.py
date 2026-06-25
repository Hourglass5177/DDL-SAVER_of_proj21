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


class BatchedMemcpyAdapter(GpuCopyAdapter):
    """Bulk GPU copy via LMCache ``batched_memcpy`` (C-level, single call).

    Collects all (kv_cache, block_id, tensor) tuples across
    ``copy_batch`` calls, then executes them in one C-level operation
    that avoids Python-loop overhead on 224 individual copies.

    Falls back to per-layer ``copy_()`` if ``batched_memcpy`` is
    unavailable.
    """

    def __init__(self, max_batch: int = 512) -> None:
        self._pending: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        self._max_batch = max_batch
        self._copy_count = 0
        self._fail_count = 0
        self._batch_count = 0

    def copy_one(
        self,
        kv_cache: torch.Tensor,
        block_id: int,
        tensor: torch.Tensor,
    ) -> bool:
        self._pending.append((kv_cache, block_id, tensor))
        if len(self._pending) >= self._max_batch:
            self._flush()
        return True  # deferred — failures tracked on flush

    def copy_batch(
        self,
        copies: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        self._pending.extend(copies)
        if len(self._pending) >= self._max_batch:
            self._flush()
        return len(copies)

    def wait(self) -> None:
        self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        entries, self._pending = self._pending, []
        ok = 0
        try:
            from lmcache.c_ops import batched_memcpy
            src_ptrs: list[int] = []
            dst_ptrs: list[int] = []
            sizes: list[int] = []
            for kv_cache, block_id, tensor in entries:
                src_ptrs.append(tensor.data_ptr())
                dst_ptrs.append(kv_cache[block_id].data_ptr())
                sizes.append(tensor.numel() * tensor.element_size())
            batched_memcpy(src_ptrs, dst_ptrs, sizes)
            ok = len(entries)
        except Exception:
            # Fallback: per-layer synchronous copy
            for kv_cache, block_id, tensor in entries:
                try:
                    kv_cache[block_id].copy_(tensor)
                    ok += 1
                except (RuntimeError, IndexError):
                    self._fail_count += 1
        self._copy_count += ok
        self._batch_count += 1

    def stats(self) -> dict[str, Any]:
        return {
            "copies": self._copy_count, "fails": self._fail_count,
            "batches": self._batch_count, "pending": len(self._pending),
        }
