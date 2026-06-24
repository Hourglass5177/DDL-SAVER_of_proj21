"""GPU KV-cache copy adapter — pluggable interface for SAVERConnectorV2.

The default adapter does per-layer ``copy_()`` (what v1/v2 already use).
Future implementations can replace it with CUDA-stream batched copies,
``cuMemcpyBatchAsync``, or LMCache/vLLM GPU-connector bulk transfers while
keeping the SAvER control plane unchanged.
"""

from __future__ import annotations

import abc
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
    """CUDA-stream batched copy adapter.

    Copies each tensor to GPU on a dedicated CUDA stream so that GPU
    transfers can overlap with CPU work in the next layer iteration.
    ``wait()`` must be called before the forward pass reads the KV
    cache slots.
    """

    def __init__(self, copy_stream: Optional[torch.cuda.Stream] = None) -> None:
        self._stream = copy_stream or torch.cuda.Stream()
        self._pending = 0
        self._copy_count = 0
        self._fail_count = 0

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
        with torch.cuda.stream(self._stream):
            for kv_cache, block_id, tensor in copies:
                try:
                    target = tensor
                    if target.dtype != kv_cache.dtype:
                        target = target.to(dtype=kv_cache.dtype)
                    if target.device != kv_cache.device:
                        target = target.to(device=kv_cache.device)
                    kv_cache[block_id].copy_(target)
                    ok += 1
                    self._pending += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
        self._copy_count += ok
        return ok

    def wait(self) -> None:
        if self._pending > 0:
            torch.cuda.current_stream().wait_stream(self._stream)
            self._pending = 0

    def stats(self) -> dict[str, Any]:
        return {"copies": self._copy_count, "fails": self._fail_count, "pending": self._pending}
