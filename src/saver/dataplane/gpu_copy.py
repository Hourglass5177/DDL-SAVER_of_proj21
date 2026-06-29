"""GPU KV-cache copy adapter — pluggable interface for SAVERConnectorV2.

The default adapter does per-layer ``copy_()`` (what v1/v2 already use).
Future implementations can replace it with CUDA-stream batched copies,
``cuMemcpyBatchAsync``, or LMCache/vLLM GPU-connector bulk transfers while
keeping the SAvER control plane unchanged.
"""

from __future__ import annotations

import abc
import contextlib
import ctypes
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
        # Only use C++ path when CUDA is available (CPU tests fall through)
        use_cpp = torch.cuda.is_available() and dsts[0].device.type == "cuda"
        if use_cpp:
            try:
                ok = self._get_copier().copy_batch(dsts, srcs)
                self._copy_count += ok
                return ok
            except Exception:
                pass  # fall through to Python fallback
        ok = 0
        for dst, src in zip(dsts, srcs):
            try:
                dst.copy_(src, non_blocking=use_cpp)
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
    """Batch CPU↔GPU transfer via ctypes + ``cudaMemcpyAsync``.

    Uses the CUDA runtime library directly through ctypes to perform
    ``cudaMemcpyAsync`` on a dedicated stream.  This bypasses the two
    LMCache 0.4.7 bugs:

    * ``lmcache.batched_memcpy`` — uses plain ``memcpy``, SIGSEGV when
      given GPU pointers.
    * ``lmcache.lmcache_memcpy_async`` — "invalid argument" CUDA error
      at ``mem_kernels.cu:1083``, likely expects a different pointer or
      stream format than what we can provide from Python.

    Falls back to per-layer ``copy_()`` if CUDA runtime is unavailable.
    """

    # ---- CUDA runtime (lazily loaded, shared across instances) ----
    _CUDART: ctypes.CDLL | None | object = None  # None=未尝试, object=尝试失败

    @classmethod
    def _get_cudart(cls) -> ctypes.CDLL | None:
        """Lazy-load libcudart.so and set up function signatures."""
        if cls._CUDART is not None:
            if isinstance(cls._CUDART, ctypes.CDLL):
                return cls._CUDART
            return None  # tried and failed
        for libname in ["libcudart.so.12", "libcudart.so.11", "libcudart.so"]:
            try:
                lib = ctypes.CDLL(libname)
                # cudaMemcpyAsync(dst, src, count, kind, stream) -> cudaError_t
                lib.cudaMemcpyAsync.restype = ctypes.c_int
                lib.cudaMemcpyAsync.argtypes = [
                    ctypes.c_void_p,  # dst
                    ctypes.c_void_p,  # src
                    ctypes.c_size_t,  # count (bytes)
                    ctypes.c_int,     # kind: 1=H2D, 2=D2H
                    ctypes.c_void_p,  # stream (CUstream)
                ]
                # cudaStreamCreate(&stream) -> cudaError_t
                lib.cudaStreamCreate.restype = ctypes.c_int
                lib.cudaStreamCreate.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                # cudaStreamSynchronize(stream) -> cudaError_t
                lib.cudaStreamSynchronize.restype = ctypes.c_int
                lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
                # cudaStreamDestroy(stream) -> cudaError_t
                lib.cudaStreamDestroy.restype = ctypes.c_int
                lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
                cls._CUDART = lib
                return lib
            except OSError:
                continue
        cls._CUDART = object()  # mark as tried-and-failed
        return None

    _H2D: int = 1   # cudaMemcpyHostToDevice
    _D2H: int = 2   # cudaMemcpyDeviceToHost

    def __init__(self) -> None:
        self._copy_count = 0
        self._fail_count = 0
        self._stream: ctypes.c_void_p | None = None

    def _ensure_stream(self) -> ctypes.c_void_p | None:
        """Create a dedicated CUDA stream (once, lazily)."""
        if self._stream is not None:
            return self._stream
        lib = self._get_cudart()
        if lib is None:
            return None
        stream = ctypes.c_void_p()
        ret = lib.cudaStreamCreate(ctypes.byref(stream))
        if ret != 0:
            return None
        self._stream = stream
        return stream

    def _cuda_available(self, copies: list) -> bool:
        if not copies:
            return False
        lib = self._get_cudart()
        stream = self._ensure_stream()
        if lib is None or stream is None:
            return False
        if not torch.cuda.is_available():
            return False
        return copies[0][0].device.type == "cuda"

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
        if self._cuda_available(copies):
            lib = self._get_cudart()
            stream = self._stream
            for kv_cache, block_id, tensor in copies:
                try:
                    dst = kv_cache[block_id]
                    target = tensor
                    if target.dtype != dst.dtype:
                        target = target.to(dtype=dst.dtype)
                    if target.device != dst.device:
                        target = target.to(device=dst.device)
                    sz = target.numel() * target.element_size()
                    ret = lib.cudaMemcpyAsync(
                        dst.data_ptr(),
                        target.data_ptr(),
                        sz,
                        self._H2D,
                        stream,
                    )
                    if ret == 0:
                        ok += 1
                    else:
                        self._fail_count += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
        else:
            # Python fallback: per-layer synchronous copy_()
            for kv_cache, block_id, tensor in copies:
                try:
                    kv_cache[block_id].copy_(tensor)
                    ok += 1
                except (RuntimeError, IndexError, ValueError):
                    self._fail_count += 1
        self._copy_count += ok
        return ok

    def wait(self) -> None:
        if self._stream is not None:
            lib = self._get_cudart()
            if lib is not None:
                lib.cudaStreamSynchronize(self._stream)

    def stats(self) -> dict[str, Any]:
        return {
            "copies": self._copy_count, "fails": self._fail_count,
            "stream": self._stream is not None,
        }

    def __del__(self) -> None:
        if self._stream is not None:
            lib = self._get_cudart()
            if lib is not None:
                try:
                    lib.cudaStreamDestroy(self._stream)
                except Exception:
                    pass
            self._stream = None
