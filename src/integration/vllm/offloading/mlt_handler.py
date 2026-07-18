"""Capability-gated LMCache multi-layer transfer handlers for vLLM offload."""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from vllm.v1.kv_cache_interface import AttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.kv_offload.base import CanonicalKVCaches, GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.worker.worker import (
    OffloadingHandler,
    TransferResult,
    TransferSpec,
)

logger = logging.getLogger(__name__)

_MLT_AUTO_MAX_SLOWDOWN = 1.25


def _mlt_performance_gate(mlt_us: float, native_us: float) -> tuple[bool, float]:
    if mlt_us <= 0 or native_us <= 0:
        raise ValueError("MLT performance timings must be positive")
    ratio = float(mlt_us) / float(native_us)
    return ratio <= _MLT_AUTO_MAX_SLOWDOWN, ratio

from .metrics import OffloadMetrics


@dataclass(frozen=True)
class _StagingLease:
    tensor: torch.Tensor
    pooled: bool
    pool_hit: bool
    acquire_us: float


class _PinnedStagingPool:
    """Exact-shape pinned buffers returned only after CUDA completion."""

    def __init__(
        self,
        *,
        num_layers: int,
        block_size: int,
        flat_dim: int,
        dtype: torch.dtype,
        max_bytes: int,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("MLT staging pool bytes cannot be negative")
        self.num_layers = int(num_layers)
        self.block_size = int(block_size)
        self.flat_dim = int(flat_dim)
        self.dtype = dtype
        self.max_bytes = int(max_bytes)
        self._allocated_bytes = 0
        self._free: dict[int, list[torch.Tensor]] = {}
        self._lock = threading.Lock()

    def _shape(self, num_blocks: int) -> tuple[int, int, int, int]:
        return (
            2,
            self.num_layers,
            int(num_blocks) * self.block_size,
            self.flat_dim,
        )

    def acquire(self, num_blocks: int) -> _StagingLease:
        started = time.perf_counter_ns()
        with self._lock:
            available = self._free.get(int(num_blocks), [])
            if available:
                tensor = available.pop()
                return _StagingLease(
                    tensor=tensor,
                    pooled=True,
                    pool_hit=True,
                    acquire_us=(time.perf_counter_ns() - started) / 1_000.0,
                )
            shape = self._shape(num_blocks)
            requested_bytes = 1
            for size in shape:
                requested_bytes *= size
            requested_bytes *= self.dtype.itemsize
            pooled = self._allocated_bytes + requested_bytes <= self.max_bytes
            if pooled:
                self._allocated_bytes += requested_bytes
        try:
            tensor = torch.empty(
                shape,
                dtype=self.dtype,
                device="cpu",
                pin_memory=True,
            )
        except Exception:
            if pooled:
                with self._lock:
                    self._allocated_bytes -= requested_bytes
            raise
        return _StagingLease(
            tensor=tensor,
            pooled=pooled,
            pool_hit=False,
            acquire_us=(time.perf_counter_ns() - started) / 1_000.0,
        )

    def release(self, lease: _StagingLease) -> None:
        if not lease.pooled:
            return
        with self._lock:
            self._free.setdefault(
                lease.tensor.shape[2] // self.block_size, []
            ).append(lease.tensor)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_bytes": self.max_bytes,
                "allocated_bytes": self._allocated_bytes,
                "free_buffers": sum(len(buffers) for buffers in self._free.values()),
            }


@dataclass
class _Pending:
    job_id: int
    event: torch.cuda.Event
    staging: torch.Tensor
    cpu_blocks: list[int]
    start_ns: int
    buffers: tuple[torch.Tensor, ...]
    staging_lease: _StagingLease
    phases_us: dict[str, float]
    host_page_engine: str
    completed: bool = False
    success: bool = False


class _MLTContext:
    def __init__(self, native: Any, kv_caches: CanonicalKVCaches, spec: Any) -> None:
        if len(kv_caches.group_data_refs) != 1:
            raise ValueError("MLT requires exactly one KV cache group")
        if spec.block_size_factor != 1:
            raise ValueError("MLT requires block_size_factor=1")
        if int(spec.vllm_config.parallel_config.world_size) != 1:
            raise ValueError("MLT is currently qualified only for world_size=1")

        refs = list(kv_caches.group_data_refs[0])
        group = spec.kv_cache_config.kv_cache_groups[0]
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
            logical_specs = [
                group.kv_cache_spec.kv_cache_specs[layer_name]
                for layer_name in group.layer_names
            ]
        else:
            logical_specs = [group.kv_cache_spec for _ in group.layer_names]
        if len(refs) != len(logical_specs):
            raise ValueError("MLT requires one canonical reference per attention layer")
        if not all(isinstance(layer_spec, AttentionSpec) for layer_spec in logical_specs):
            raise ValueError("MLT currently supports attention KV cache specs only")
        tensor_ids = [ref.tensor_idx for ref in refs]
        if len(set(tensor_ids)) != len(tensor_ids):
            raise ValueError("MLT requires one canonical tensor per layer")
        canonical_layers = [kv_caches.tensors[idx] for idx in tensor_ids]
        self.cpu_layers = [native.gpu_to_cpu_handler.dst_tensors[idx] for idx in tensor_ids]
        self.page_sizes = [int(ref.page_size_bytes) for ref in refs]
        if not canonical_layers:
            raise ValueError("MLT received no KV layers")
        dtype = logical_specs[0].dtype
        if dtype not in {torch.float16, torch.bfloat16, torch.float32}:
            raise ValueError(f"MLT does not support logical KV dtype {dtype}")
        if any(layer_spec.dtype != dtype for layer_spec in logical_specs):
            raise ValueError("MLT requires homogeneous KV dtypes")
        if any(getattr(layer_spec.kv_quant_mode, "value", 0) != 0 for layer_spec in logical_specs):
            raise ValueError("MLT does not support quantized KV cache modes")
        if any(
            layer_spec.page_size_padded is not None
            or getattr(layer_spec, "head_size_v", layer_spec.head_size)
            not in {None, layer_spec.head_size}
            for layer_spec in logical_specs
        ):
            raise ValueError("MLT does not support padded or asymmetric KV pages")
        if any(layer.tensor.device.type != "cuda" for layer in canonical_layers):
            raise ValueError("MLT requires CUDA KV tensors")
        if any(layer.tensor.dtype != torch.int8 or layer.tensor.ndim != 2 for layer in canonical_layers):
            raise ValueError("MLT requires vLLM canonical int8 byte pages")

        from vllm.v1.attention.backends.utils import get_kv_cache_layout

        self.layout = str(get_kv_cache_layout())
        if self.layout not in {"NHD", "HND"}:
            raise ValueError(f"MLT received unsupported KV layout {self.layout!r}")
        self.dtype = dtype
        self.storage_dtype = canonical_layers[0].tensor.dtype
        self.quant_mode = str(logical_specs[0].kv_quant_mode)
        self.gpu_layers = [
            self._logical_view(canonical, layer_spec, ref)
            for canonical, layer_spec, ref in zip(
                canonical_layers, logical_specs, refs
            )
        ]
        self.block_size, self.flat_dim = self._geometry(self.gpu_layers[0])
        self.num_heads = int(logical_specs[0].num_kv_heads)
        self.head_size = int(logical_specs[0].head_size)
        for layer, page_size in zip(self.gpu_layers, self.page_sizes):
            block_size, flat_dim = self._geometry(layer)
            if (block_size, flat_dim) != (self.block_size, self.flat_dim):
                raise ValueError("MLT requires homogeneous per-layer geometry")
            expected = layer[0].numel() * layer.element_size()
            if expected != page_size:
                raise ValueError("MLT canonical page size does not match raw layer")

        self.device = self.gpu_layers[0].device
        self._native = native
        self.stream = torch.cuda.Stream(device=self.device)
        self._slot_offsets = torch.arange(
            self.block_size,
            dtype=torch.int64,
            device=self.device,
        )
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self._cached_kv_format: Any | None = None
        self._cached_normalized: list[torch.Tensor] | None = None
        self._cached_num_gpu_blocks: int | None = None
        self._cached_head_size: int | None = None
        self._cached_kv_ptrs: torch.Tensor | None = None
        native_mode = str(spec.extra_config.get("native_cpu_ops", "auto")).lower()
        if native_mode not in {"auto", "on", "off"}:
            raise ValueError("native_cpu_ops must be auto, on, or off")
        self._native_cpu_ops_mode = native_mode
        self._native_cpu_ops = None
        if native_mode != "off":
            from src.saver.dataplane.native_cpu_ops import (
                NativeCpuOpsError,
                NativeCpuPageOps,
            )

            try:
                self._native_cpu_ops = NativeCpuPageOps(
                    self.cpu_layers,
                    page_sizes=self.page_sizes,
                    block_size=self.block_size,
                    num_heads=self.num_heads,
                    head_size=self.head_size,
                    dtype=self.dtype,
                    layout=self.layout,
                    mode=native_mode,
                )
            except NativeCpuOpsError:
                if native_mode == "on":
                    raise
                logger.warning(
                    "SAVER native CPU page ops unavailable; using Python pack/unpack",
                    exc_info=True,
                )
        self.host_page_engine = (
            "native-cpp" if self._native_cpu_ops is not None else "python"
        )
        self.staging_pool = _PinnedStagingPool(
            num_layers=len(self.gpu_layers),
            block_size=self.block_size,
            flat_dim=self.flat_dim,
            dtype=self.dtype,
            max_bytes=int(
                spec.extra_config.get("mlt_staging_pool_bytes", 64 * 1024 * 1024)
            ),
        )

    def _logical_view(
        self, canonical: Any, layer_spec: AttentionSpec, ref: Any
    ) -> torch.Tensor:
        raw = canonical.tensor
        page_size = int(canonical.page_size_bytes)
        real_page_size = int(layer_spec.real_page_size_bytes)
        if page_size != int(layer_spec.page_size_bytes) or int(ref.page_size_bytes) != real_page_size:
            raise ValueError("MLT canonical page geometry does not match AttentionSpec")
        if raw.shape[1] != page_size or page_size % layer_spec.dtype.itemsize:
            raise ValueError("MLT canonical byte page cannot be viewed as logical KV dtype")
        if self.layout == "NHD":
            shape = (
                raw.shape[0],
                2,
                int(layer_spec.block_size),
                int(layer_spec.num_kv_heads),
                int(layer_spec.head_size),
            )
        else:
            shape = (
                raw.shape[0],
                2,
                int(layer_spec.num_kv_heads),
                int(layer_spec.block_size),
                int(layer_spec.head_size),
            )
        logical = raw.view(layer_spec.dtype)
        expected = 1
        for size in shape:
            expected *= int(size)
        if logical.numel() != expected:
            raise ValueError("MLT logical KV shape does not cover the canonical page")
        return logical.view(shape)

    def _geometry(self, layer: torch.Tensor) -> tuple[int, int]:
        if self.layout == "NHD":
            _, _, block_size, heads, head_size = layer.shape
        else:
            _, _, heads, block_size, head_size = layer.shape
        return int(block_size), int(heads * head_size)

    def allocate_staging(self, num_blocks: int) -> torch.Tensor:
        return torch.empty(
            (2, len(self.gpu_layers), num_blocks * self.block_size, self.flat_dim),
            dtype=self.dtype,
            device="cpu",
            pin_memory=True,
        )

    def acquire_staging(self, num_blocks: int) -> _StagingLease:
        return self.staging_pool.acquire(num_blocks)

    def release_staging(self, lease: _StagingLease) -> None:
        self.staging_pool.release(lease)

    def _disable_native_after_error(self) -> None:
        if self._native_cpu_ops_mode == "on":
            raise RuntimeError("strict native CPU page operation failed")
        logger.exception(
            "SAVER native CPU page operation failed; disabling it for this worker"
        )
        self._native_cpu_ops = None
        self.host_page_engine = "python"

    def gather_cpu(
        self, staging: torch.Tensor, cpu_blocks: list[int]
    ) -> tuple[str, float]:
        started = time.perf_counter_ns()
        if self._native_cpu_ops is not None:
            try:
                self._native_cpu_ops.pack(staging, cpu_blocks)
                return "native-cpp", (time.perf_counter_ns() - started) / 1_000.0
            except Exception:
                self._disable_native_after_error()
        for block_offset, cpu_id in enumerate(cpu_blocks):
            start = block_offset * self.block_size
            end = start + self.block_size
            for layer_idx, (cpu, gpu) in enumerate(zip(self.cpu_layers, self.gpu_layers)):
                raw = cpu[cpu_id, : self.page_sizes[layer_idx]].view(self.dtype)
                raw = raw.view(tuple(gpu.shape[1:]))
                if self.layout == "HND":
                    raw = raw.permute(0, 2, 1, 3)
                staging[:, layer_idx, start:end].copy_(
                    raw.reshape(2, self.block_size, self.flat_dim)
                )
        return "python", (time.perf_counter_ns() - started) / 1_000.0

    def scatter_cpu(
        self, staging: torch.Tensor, cpu_blocks: list[int]
    ) -> tuple[str, float]:
        started = time.perf_counter_ns()
        if self._native_cpu_ops is not None:
            try:
                self._native_cpu_ops.unpack(staging, cpu_blocks)
                return "native-cpp", (time.perf_counter_ns() - started) / 1_000.0
            except Exception:
                self._disable_native_after_error()
        for block_offset, cpu_id in enumerate(cpu_blocks):
            start = block_offset * self.block_size
            end = start + self.block_size
            for layer_idx, (cpu, gpu) in enumerate(zip(self.cpu_layers, self.gpu_layers)):
                raw = staging[:, layer_idx, start:end]
                if self.layout == "NHD":
                    target = raw.reshape(tuple(gpu.shape[1:]))
                else:
                    _, _, heads, _, head_size = gpu.shape
                    target = raw.view(2, self.block_size, heads, head_size).permute(
                        0, 2, 1, 3
                    )
                cpu[cpu_id, : self.page_sizes[layer_idx]].view(self.dtype).copy_(
                    target.contiguous().view(-1)
                )
        return "python", (time.perf_counter_ns() - started) / 1_000.0

    def launch(
        self,
        staging: torch.Tensor,
        gpu_blocks: list[int],
        *,
        gpu_to_cpu: bool,
        gpu_layers: list[torch.Tensor] | None = None,
    ) -> tuple[torch.cuda.Event, tuple[torch.Tensor, ...], float, float]:
        import lmcache.c_ops as lmc_ops
        from lmcache.utils import EngineType
        from lmcache.v1.gpu_connector.utils import (
            get_block_size,
            get_head_size,
            get_num_blocks,
            normalize_kv_and_discover_format,
        )

        cache_static_geometry = gpu_layers is None
        if cache_static_geometry and self._cached_normalized is not None:
            kv_format = self._cached_kv_format
            normalized = self._cached_normalized
            num_gpu_blocks = int(self._cached_num_gpu_blocks or 0)
            head_size = int(self._cached_head_size or 0)
        else:
            layers = gpu_layers or self.gpu_layers
            kv_format, discovered = normalize_kv_and_discover_format(
                layers,
                EngineType.VLLM,
                layout_hints={"kv_layout": self.layout},
            )
            normalized = list(discovered)
            real_block_size = int(get_block_size(normalized, kv_format))
            if real_block_size != self.block_size:
                raise ValueError(
                    "MLT block size mismatch: "
                    f"expected {self.block_size}, got {real_block_size}"
                )
            num_gpu_blocks = int(get_num_blocks(normalized, kv_format))
            head_size = int(get_head_size(normalized, kv_format))
            if cache_static_geometry:
                self._cached_kv_format = kv_format
                self._cached_normalized = normalized
                self._cached_num_gpu_blocks = num_gpu_blocks
                self._cached_head_size = head_size
        num_tokens = len(gpu_blocks) * self.block_size
        if staging.shape[2] != num_tokens:
            raise ValueError("MLT staging token count mismatch")
        if any(block < 0 or block >= num_gpu_blocks for block in gpu_blocks):
            raise ValueError("MLT GPU block id is out of range")
        if not staging.is_contiguous() or not staging.is_pinned():
            raise ValueError("MLT staging buffer must be contiguous pinned memory")

        mapping_started = time.perf_counter_ns()
        current = torch.cuda.current_stream(self.device)
        if gpu_to_cpu:
            self.stream.wait_stream(current)
        block_ids_host = torch.tensor(
            gpu_blocks,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        with torch.cuda.stream(self.stream):
            kv_ptrs = self._cached_kv_ptrs if cache_static_geometry else None
            if kv_ptrs is None:
                kv_ptrs = torch.tensor(
                    [tensor.data_ptr() for tensor in normalized],
                    dtype=torch.int64,
                    device=self.device,
                )
                if cache_static_geometry:
                    self._cached_kv_ptrs = kv_ptrs
            block_tensor = block_ids_host.to(
                self.device,
                non_blocking=True,
            )
            slot_mapping = (
                block_tensor[:, None] * self.block_size + self._slot_offsets
            ).reshape(-1)
        mapping_prepare_us = (time.perf_counter_ns() - mapping_started) / 1_000.0

        submit_started = time.perf_counter_ns()
        with torch.cuda.stream(self.stream):
            lmc_ops.multi_layer_kv_transfer(
                staging,
                kv_ptrs,
                slot_mapping,
                self.device,
                num_gpu_blocks * self.block_size,
                (
                    lmc_ops.TransferDirection.D2H
                    if gpu_to_cpu
                    else lmc_ops.TransferDirection.H2D
                ),
                kv_format,
                block_size=self.block_size,
                head_size=head_size,
            )
            done = torch.cuda.Event()
            done.record(self.stream)
        if not gpu_to_cpu:
            current.wait_event(done)
        submit_us = (time.perf_counter_ns() - submit_started) / 1_000.0
        return (
            done,
            (
                staging,
                kv_ptrs,
                slot_mapping,
                block_tensor,
                block_ids_host,
                self._slot_offsets,
            ),
            mapping_prepare_us,
            submit_us,
        )

    def self_test(self) -> None:
        scratch: list[torch.Tensor] = []
        for layer_idx, layer in enumerate(self.gpu_layers):
            shape = (3, *layer.shape[1:])
            tensor = torch.empty(shape, dtype=layer.dtype, device=layer.device)
            values = torch.arange(tensor[0].numel(), device=layer.device)
            values = ((values + layer_idx * 17) % 251).to(layer.dtype)
            tensor[0].copy_(values.view_as(tensor[0]))
            tensor[1].zero_()
            tensor[2].fill_(7 + layer_idx % 5)
            scratch.append(tensor)
        guards = [tensor[2].clone() for tensor in scratch]
        staging = self.allocate_staging(1)
        event, _, _, _ = self.launch(
            staging, [0], gpu_to_cpu=True, gpu_layers=scratch
        )
        event.synchronize()
        event, _, _, _ = self.launch(
            staging, [1], gpu_to_cpu=False, gpu_layers=scratch
        )
        event.synchronize()
        for source, guard in zip(scratch, guards):
            if not torch.equal(source[0], source[1]):
                raise RuntimeError("MLT startup self-test roundtrip mismatch")
            if not torch.equal(source[2], guard):
                raise RuntimeError("MLT startup self-test modified a guard block")

    @staticmethod
    def _require_native_result(handler: Any, job_id: int) -> None:
        handler.wait({job_id})
        result = next(
            (item for item in handler.get_finished() if item.job_id == job_id),
            None,
        )
        if result is None or not result.success:
            raise RuntimeError("native transfer benchmark failed")

    def _benchmark_native_roundtrip(
        self, gpu_blocks: list[int], cpu_blocks: list[int], iteration: int
    ) -> float:
        gpu_spec = GPULoadStoreSpec(
            gpu_blocks,
            [len(gpu_blocks)],
            [0],
        )
        cpu_spec = CPULoadStoreSpec(cpu_blocks)
        d2h_job = -10_000 - iteration * 2
        h2d_job = d2h_job - 1
        started = time.perf_counter_ns()
        if not self._native.gpu_to_cpu_handler.transfer_async(
            d2h_job, (gpu_spec, cpu_spec)
        ):
            raise RuntimeError("native D2H benchmark submission failed")
        self._require_native_result(self._native.gpu_to_cpu_handler, d2h_job)
        if not self._native.cpu_to_gpu_handler.transfer_async(
            h2d_job, (cpu_spec, gpu_spec)
        ):
            raise RuntimeError("native H2D benchmark submission failed")
        self._require_native_result(self._native.cpu_to_gpu_handler, h2d_job)
        return (time.perf_counter_ns() - started) / 1_000.0

    def _benchmark_mlt_roundtrip(
        self, gpu_blocks: list[int], cpu_blocks: list[int]
    ) -> float:
        lease = self.acquire_staging(len(gpu_blocks))
        started = time.perf_counter_ns()
        try:
            event, buffers, _, _ = self.launch(
                lease.tensor,
                gpu_blocks,
                gpu_to_cpu=True,
            )
            event.synchronize()
            self.scatter_cpu(lease.tensor, cpu_blocks)
            self.gather_cpu(lease.tensor, cpu_blocks)
            event, buffers, _, _ = self.launch(
                lease.tensor,
                gpu_blocks,
                gpu_to_cpu=False,
            )
            event.synchronize()
            del buffers
            return (time.perf_counter_ns() - started) / 1_000.0
        finally:
            self.release_staging(lease)

    def benchmark_against_native(self) -> dict[str, float | int | bool]:
        """Compare startup roundtrip costs without publishing cache state."""

        num_blocks = min(
            4,
            int(self.gpu_layers[0].shape[0]),
            int(self.cpu_layers[0].shape[0]),
        )
        if num_blocks <= 0:
            raise RuntimeError("MLT performance benchmark has no cache blocks")
        gpu_blocks = list(range(num_blocks))
        cpu_blocks = list(range(num_blocks))

        # Warm both allocators and transfer implementations before measuring.
        self._benchmark_mlt_roundtrip(gpu_blocks, cpu_blocks)
        self._benchmark_native_roundtrip(gpu_blocks, cpu_blocks, 0)
        mlt_samples: list[float] = []
        native_samples: list[float] = []
        for iteration in range(1, 4):
            if iteration % 2:
                native_samples.append(
                    self._benchmark_native_roundtrip(
                        gpu_blocks, cpu_blocks, iteration
                    )
                )
                mlt_samples.append(
                    self._benchmark_mlt_roundtrip(gpu_blocks, cpu_blocks)
                )
            else:
                mlt_samples.append(
                    self._benchmark_mlt_roundtrip(gpu_blocks, cpu_blocks)
                )
                native_samples.append(
                    self._benchmark_native_roundtrip(
                        gpu_blocks, cpu_blocks, iteration
                    )
                )
        mlt_us = float(statistics.median(mlt_samples))
        native_us = float(statistics.median(native_samples))
        try:
            accepted, ratio = _mlt_performance_gate(mlt_us, native_us)
        except ValueError as exc:
            raise RuntimeError(
                "MLT performance benchmark returned invalid timing"
            ) from exc
        return {
            "performance_benchmark_blocks": num_blocks,
            "performance_benchmark_repeats": len(mlt_samples),
            "mlt_roundtrip_us": mlt_us,
            "native_roundtrip_us": native_us,
            "mlt_native_ratio": ratio,
            "performance_gate_max_slowdown": _MLT_AUTO_MAX_SLOWDOWN,
            "performance_gate_passed": accepted,
        }


class _MLTHandler(OffloadingHandler):
    def __init__(self, context: _MLTContext, *, gpu_to_cpu: bool, metrics: OffloadMetrics) -> None:
        self.context = context
        self.gpu_to_cpu = gpu_to_cpu
        self._pending: deque[_Pending] = deque()
        self._max_pending = 32
        self._metrics = metrics

    def transfer_async(self, job_id: int, spec: TransferSpec) -> bool:
        if len(self._pending) >= self._max_pending:
            return False
        # Task latency starts when the handler accepts work, rather than after
        # staging and CUDA mapping preparation.  The phase fields below remain
        # diagnostic detail, while latency_s is the user-visible task cost.
        started_ns = time.monotonic_ns()
        src, dst = spec
        gpu_spec = src if self.gpu_to_cpu else dst
        cpu_spec = dst if self.gpu_to_cpu else src
        if not isinstance(gpu_spec, GPULoadStoreSpec) or not isinstance(
            cpu_spec, CPULoadStoreSpec
        ):
            return False
        if len(gpu_spec.group_sizes) != 1 or gpu_spec.group_sizes[0] != len(
            gpu_spec.block_ids
        ):
            return False
        gpu_blocks = [int(value) for value in gpu_spec.block_ids]
        cpu_blocks = [int(value) for value in cpu_spec.block_ids]
        if len(gpu_blocks) != len(cpu_blocks) or not gpu_blocks:
            return False
        lease = self.context.acquire_staging(len(gpu_blocks))
        staging = lease.tensor
        phases_us = {
            "staging_acquire_us": lease.acquire_us,
            "host_pack_us": 0.0,
            "mapping_prepare_us": 0.0,
            "kernel_submit_us": 0.0,
            "host_unpack_us": 0.0,
        }
        host_page_engine = self.context.host_page_engine
        try:
            if not self.gpu_to_cpu:
                host_page_engine, phases_us["host_pack_us"] = (
                    self.context.gather_cpu(staging, cpu_blocks)
                )
            event, buffers, mapping_prepare_us, submit_us = self.context.launch(
                staging, gpu_blocks, gpu_to_cpu=self.gpu_to_cpu
            )
            phases_us["mapping_prepare_us"] = mapping_prepare_us
            phases_us["kernel_submit_us"] = submit_us
        except Exception:
            self.context.release_staging(lease)
            logger.exception("MLT transfer submission failed")
            return False
        self._pending.append(
            _Pending(
                job_id,
                event,
                staging,
                cpu_blocks,
                started_ns,
                buffers,
                lease,
                phases_us,
                host_page_engine,
            )
        )
        return True

    def _finish_head(self, *, wait: bool) -> TransferResult | None:
        if not self._pending:
            return None
        pending = self._pending[0]
        if not pending.completed:
            try:
                if wait:
                    pending.event.synchronize()
                elif not pending.event.query():
                    return None
                if self.gpu_to_cpu:
                    (
                        pending.host_page_engine,
                        pending.phases_us["host_unpack_us"],
                    ) = self.context.scatter_cpu(
                        pending.staging, pending.cpu_blocks
                    )
                pending.success = True
            except Exception:
                logger.exception("MLT transfer completion failed")
                pending.success = False
            pending.completed = True
        self._pending.popleft()
        elapsed = (time.monotonic_ns() - pending.start_ns) / 1e9
        transfer_bytes = pending.staging.numel() * pending.staging.element_size()
        try:
            self._metrics.record(
                "gpu_to_cpu_complete" if self.gpu_to_cpu else "cpu_to_gpu_complete",
                success=pending.success,
                bytes=transfer_bytes,
                blocks=len(pending.cpu_blocks),
                tokens=len(pending.cpu_blocks) * self.context.block_size,
                engine="mlt",
                host_page_engine=pending.host_page_engine,
                staging_pool_hit=pending.staging_lease.pool_hit,
                **pending.phases_us,
                latency_s=elapsed,
            )
        finally:
            self.context.release_staging(pending.staging_lease)
        return TransferResult(
            job_id=pending.job_id,
            success=pending.success,
            transfer_size=transfer_bytes,
            transfer_time=elapsed,
            transfer_type=("GPU", "CPU") if self.gpu_to_cpu else ("CPU", "GPU"),
        )

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while True:
            result = self._finish_head(wait=False)
            if result is None:
                break
            results.append(result)
        return results

    def wait(self, job_ids: set[int]) -> None:
        for pending in self._pending:
            if pending.job_id not in job_ids or pending.completed:
                continue
            try:
                pending.event.synchronize()
                if self.gpu_to_cpu:
                    (
                        pending.host_page_engine,
                        pending.phases_us["host_unpack_us"],
                    ) = self.context.scatter_cpu(
                        pending.staging, pending.cpu_blocks
                    )
                pending.success = True
            except Exception:
                logger.exception("MLT transfer wait failed")
                pending.success = False
            pending.completed = True

    def shutdown(self) -> None:
        while self._pending:
            self._finish_head(wait=True)


class _SafeCanonicalHandler(OffloadingHandler):
    """Synchronous WSL fallback that never dereferences unpinned host pointers."""

    def __init__(
        self,
        native_handler: OffloadingHandler,
        *,
        gpu_to_cpu: bool,
        group_refs: list[list[Any]],
        metrics: OffloadMetrics,
        tokens_per_block: int,
    ) -> None:
        self._native = native_handler
        self._gpu_to_cpu = gpu_to_cpu
        self._group_refs = group_refs
        self._metrics = metrics
        self._tokens_per_block = int(tokens_per_block)
        self._finished: deque[TransferResult] = deque()

    def transfer_async(self, job_id: int, spec: TransferSpec) -> bool:
        src_spec, dst_spec = spec
        gpu_spec = src_spec if self._gpu_to_cpu else dst_spec
        cpu_spec = dst_spec if self._gpu_to_cpu else src_spec
        if not isinstance(gpu_spec, GPULoadStoreSpec) or not isinstance(
            cpu_spec, CPULoadStoreSpec
        ):
            return False
        if len(gpu_spec.group_sizes) != len(self._group_refs):
            return False
        gpu_blocks = [int(value) for value in gpu_spec.block_ids]
        cpu_blocks = [int(value) for value in cpu_spec.block_ids]
        if len(gpu_blocks) != len(cpu_blocks):
            return False

        source_tensors = self._native.src_tensors
        target_tensors = self._native.dst_tensors
        copied = 0
        block_offset = 0
        start = time.monotonic()
        try:
            for group_size, refs in zip(gpu_spec.group_sizes, self._group_refs):
                group_size = int(group_size)
                for local_idx in range(group_size):
                    gpu_id = gpu_blocks[block_offset + local_idx]
                    cpu_id = cpu_blocks[block_offset + local_idx]
                    src_id = gpu_id if self._gpu_to_cpu else cpu_id
                    dst_id = cpu_id if self._gpu_to_cpu else gpu_id
                    for ref in refs:
                        size = int(ref.page_size_bytes)
                        tensor_idx = int(ref.tensor_idx)
                        target_tensors[tensor_idx][dst_id, :size].copy_(
                            source_tensors[tensor_idx][src_id, :size],
                            non_blocking=False,
                        )
                        copied += size
                block_offset += group_size
            torch.cuda.synchronize()
            success = block_offset == len(gpu_blocks)
        except Exception:
            logger.exception("WSL safe canonical transfer failed")
            success = False
        elapsed = time.monotonic() - start
        self._metrics.record(
            "gpu_to_cpu_complete" if self._gpu_to_cpu else "cpu_to_gpu_complete",
            success=success,
            bytes=copied,
            blocks=len(cpu_blocks),
            tokens=len(cpu_blocks) * self._tokens_per_block,
            engine="wsl-safe-copy",
            latency_s=elapsed,
        )
        self._finished.append(
            TransferResult(
                job_id=job_id,
                success=success,
                transfer_size=copied,
                transfer_time=elapsed,
                transfer_type=("GPU", "CPU") if self._gpu_to_cpu else ("CPU", "GPU"),
            )
        )
        return True

    def get_finished(self) -> list[TransferResult]:
        results = list(self._finished)
        self._finished.clear()
        return results

    def wait(self, job_ids: set[int]) -> None:
        return None

    def shutdown(self) -> None:
        self._native.shutdown()


def _wsl_safe_handlers(
    native: Any,
    kv_caches: CanonicalKVCaches,
    metrics: OffloadMetrics,
    tokens_per_block: int,
) -> Any:
    return SimpleNamespace(
        gpu_to_cpu_handler=_SafeCanonicalHandler(
            native.gpu_to_cpu_handler,
            gpu_to_cpu=True,
            group_refs=kv_caches.group_data_refs,
            metrics=metrics,
            tokens_per_block=tokens_per_block,
        ),
        cpu_to_gpu_handler=_SafeCanonicalHandler(
            native.cpu_to_gpu_handler,
            gpu_to_cpu=False,
            group_refs=kv_caches.group_data_refs,
            metrics=metrics,
            tokens_per_block=tokens_per_block,
        ),
    )


class _TelemetryHandler(OffloadingHandler):
    def __init__(
        self,
        native: OffloadingHandler,
        *,
        gpu_to_cpu: bool,
        metrics: OffloadMetrics,
        tokens_per_block: int,
    ) -> None:
        self._native = native
        self._gpu_to_cpu = gpu_to_cpu
        self._metrics = metrics
        self._tokens_per_block = int(tokens_per_block)
        self._blocks: dict[int, int] = {}

    def transfer_async(self, job_id: int, spec: TransferSpec) -> bool:
        gpu_spec = spec[0] if self._gpu_to_cpu else spec[1]
        blocks = len(gpu_spec.block_ids) if isinstance(gpu_spec, GPULoadStoreSpec) else 0
        accepted = self._native.transfer_async(job_id, spec)
        if accepted:
            self._blocks[job_id] = blocks
        return accepted

    def get_finished(self) -> list[TransferResult]:
        results = self._native.get_finished()
        for result in results:
            blocks = self._blocks.pop(result.job_id, 0)
            self._metrics.record(
                "gpu_to_cpu_complete" if self._gpu_to_cpu else "cpu_to_gpu_complete",
                success=result.success,
                bytes=int(result.transfer_size or 0),
                blocks=blocks,
                tokens=blocks * self._tokens_per_block,
                engine="vllm-native",
                latency_s=float(result.transfer_time or 0.0),
            )
        return results

    def wait(self, job_ids: set[int]) -> None:
        self._native.wait(job_ids)

    def shutdown(self) -> None:
        self._native.shutdown()


def wrap_native_with_metrics(
    *,
    native: Any,
    spec: Any,
    requested: str,
    reason: str = "",
    qualification_details: dict[str, Any] | None = None,
) -> Any:
    metrics = OffloadMetrics(
        str(spec.extra_config.get("metrics_dir", "tmp/saver_offload_metrics")),
        str(spec.extra_config.get("metrics_run_id", "unscoped")),
        f"worker-r{torch.accelerator.current_device_index()}",
        mode=str(spec.extra_config.get("metrics_mode", "diagnostic")),
    )
    metrics.record(
        "mlt_qualification",
        requested=requested,
        effective="native",
        reason=reason,
        **(qualification_details or {}),
    )
    tokens = int(spec.gpu_block_size[0])
    return SimpleNamespace(
        gpu_to_cpu_handler=_TelemetryHandler(
            native.gpu_to_cpu_handler,
            gpu_to_cpu=True,
            metrics=metrics,
            tokens_per_block=tokens,
        ),
        cpu_to_gpu_handler=_TelemetryHandler(
            native.cpu_to_gpu_handler,
            gpu_to_cpu=False,
            metrics=metrics,
            tokens_per_block=tokens,
        ),
    )


def maybe_wrap_with_mlt(
    *,
    native: Any,
    kv_caches: CanonicalKVCaches,
    spec: Any,
    mode: str,
    is_wsl: bool,
) -> Any:
    """Return MLT handlers after capability checks and a real startup self-test."""

    try:
        metrics = OffloadMetrics(
            str(spec.extra_config.get("metrics_dir", "tmp/saver_offload_metrics")),
            str(spec.extra_config.get("metrics_run_id", "unscoped")),
            f"worker-r{torch.accelerator.current_device_index()}",
            mode=str(spec.extra_config.get("metrics_mode", "diagnostic")),
        )
        if is_wsl:
            raise ValueError("MLT auto mode is disabled on WSL")
        context = _MLTContext(native, kv_caches, spec)
        context.self_test()
        performance = context.benchmark_against_native()
        if mode == "auto" and not performance["performance_gate_passed"]:
            reason = (
                "MLT auto performance gate rejected startup candidate: "
                f"ratio={performance['mlt_native_ratio']:.3f} exceeds "
                f"{performance['performance_gate_max_slowdown']:.3f}"
            )
            logger.warning("%s; using native batch transfer", reason)
            return wrap_native_with_metrics(
                native=native,
                spec=spec,
                requested=mode,
                reason=reason,
                qualification_details=performance,
            )
        metrics.record(
            "mlt_qualification",
            requested=mode,
            effective="mlt",
            storage_dtype=str(context.storage_dtype),
            logical_dtype=str(context.dtype),
            layout=context.layout,
            quant_mode=context.quant_mode,
            block_size=context.block_size,
            host_page_engine=context.host_page_engine,
            staging_pool_max_bytes=context.staging_pool.max_bytes,
            **performance,
        )
        logger.info(
            "SAVER MLT startup self-test passed; enabling H2D and D2H "
            "(host_page_engine=%s, staging_pool_bytes=%d)",
            context.host_page_engine,
            context.staging_pool.max_bytes,
        )
        return SimpleNamespace(
            gpu_to_cpu_handler=_MLTHandler(context, gpu_to_cpu=True, metrics=metrics),
            cpu_to_gpu_handler=_MLTHandler(context, gpu_to_cpu=False, metrics=metrics),
        )
    except Exception as exc:
        if mode == "on":
            raise RuntimeError(f"MLT was required but qualification failed: {exc}") from exc
        if is_wsl:
            try:
                metrics.record(
                    "mlt_qualification",
                    requested=mode,
                    effective="wsl-safe-copy",
                    reason=str(exc),
                )
            except UnboundLocalError:
                pass
        logger.warning("SAVER MLT unavailable; using native batch transfer: %s", exc)
        return (
            _wsl_safe_handlers(
                native,
                kv_caches,
                metrics,
                int(spec.gpu_block_size[0]),
            )
            if is_wsl
            else wrap_native_with_metrics(
                native=native, spec=spec, requested=mode, reason=str(exc)
            )
        )
