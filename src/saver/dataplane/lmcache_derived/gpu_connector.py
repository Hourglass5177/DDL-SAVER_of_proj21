"""LMCache-derived GPU connector for SAVER v2.

Uses LMCache's ``multi_layer_kv_transfer`` C++/CUDA kernel to do
CPU↔GPU KV cache transfer in a single operation, eliminating the
Python-loop overhead of 224 individual ``copy_()`` calls.

The memory layout follows LMCache's ``KV_2LTD`` format:
``[2, num_layers, num_tokens, num_heads * head_dim]`` where the
first dimension interleaves K and V.

Apache-2.0 LMCache-derived.  See ``lmcache_derived/__init__.py``.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

import lmcache.c_ops as lmc_ops  # noqa: E402

logger = logging.getLogger(__name__)

# Lazily-initialised dedicated CUDA streams (one per device).
# Using dedicated streams avoids deadlocks with vLLM's default stream
# on WSL2 where the WDDM driver has limited concurrent-kernel support.
_transfer_streams: dict[int, torch.cuda.Stream] = {}
_pending_h2d_buffers: list[tuple[tuple[torch.Tensor, ...], torch.cuda.Event]] = []


def _get_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else 0
    if idx not in _transfer_streams:
        _transfer_streams[idx] = torch.cuda.Stream(device=device)
    return _transfer_streams[idx]


def load_contiguous_to_gpu(
    cpu_buffer: torch.Tensor,
    kv_caches: dict[str, torch.Tensor],
    block_ids: list[int],
    block_size: int = 16,
    skip_prefix_n_tokens: int = 0,
    synchronize: bool = True,
) -> int:
    """Copy one contiguous CPU buffer into the paged GPU KV cache.

    Args:
        cpu_buffer:  Contiguous CPU tensor in KV_2LTD format
                     ``[2, num_layers, num_tokens, num_heads*head_dim]``.
                     Must be backed by pinned (page-locked) memory.
        kv_caches:   Dict of ``layer_name -> gpu_cache_tensor`` as
                     returned by vLLM's ``register_kv_caches``.
        block_ids:   Ordered list of physical block IDs to write into.
        block_size:  Tokens per KV block (vLLM default: 16).
        skip_prefix_n_tokens: Number of prefix tokens already cached
                     by vLLM (skip these slots to avoid corrupting
                     memory vLLM has not allocated for us).

    Returns:
        Number of tokens transferred.
    """
    num_tokens = len(block_ids) * block_size
    if num_tokens == 0:
        return 0

    # 1. Normalise KV caches and discover GPU format.
    #    No silent fallback — wrong format causes GPU hangs (WSL2) or
    #    silent data corruption (native Linux).
    layer_names = sorted(kv_caches)
    kv_cache_list = [kv_caches[name] for name in layer_names]
    gpu_kv_format, normalized = _normalize_vllm_kv_caches(
        kv_cache_list, expected_block_size=block_size
    )
    device = normalized[0].device

    # 2. Set CUDA device context (LMCache does this in CreateGPUConnector).
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # 3. Build kv_ptrs on GPU.
    kv_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in normalized],
        dtype=torch.int64, device=device,
    )

    real_block_size = _get_block_size(normalized, gpu_kv_format)
    if real_block_size != block_size:
        raise ValueError(
            f"MLT block size mismatch: requested {block_size}, detected {real_block_size}"
        )
    page_buffer_size = _get_num_blocks(normalized, gpu_kv_format) * block_size
    head_size = _get_head_size(normalized, gpu_kv_format)
    flat_dim = int(normalized[0][0].numel()) // (2 * block_size)
    _validate_cpu_buffer(cpu_buffer, normalized, num_tokens, flat_dim)

    # 4. Build slot_mapping on CPU, then upload in one shot.
    #    Element-by-element assignment on GPU creates 256 tiny kernel
    #    launches that can corrupt state on WSL2's paravirtualised GPU.
    slot_cpu = torch.empty(num_tokens, dtype=torch.int64)
    offset = 0
    for bid in block_ids:
        for j in range(block_size):
            slot_cpu[offset] = bid * block_size + j
            offset += 1
    slot_mapping = slot_cpu.to(device, non_blocking=True)

    # 5. Order after existing vLLM work, launch on the dedicated stream,
    #    then make the caller's current stream wait for completion.  This
    #    preserves GPU ordering without blocking the CPU on hot load paths.
    stream = _get_stream(device)
    consumer_stream = torch.cuda.current_stream(device)
    if device.type == "cuda":
        _order_evt = torch.cuda.Event()
        _order_evt.record(consumer_stream)
        stream.wait_event(_order_evt)

    with torch.cuda.stream(stream):
        lmc_ops.multi_layer_kv_transfer(
            cpu_buffer,
            kv_ptrs,
            slot_mapping,
            device,
            page_buffer_size,
            lmc_ops.TransferDirection.H2D,
            gpu_kv_format,
            block_size=block_size,
            head_size=head_size,
            skip_prefix_n_tokens=skip_prefix_n_tokens,
        )

    if device.type == "cuda":
        done_evt = torch.cuda.Event()
        done_evt.record(stream)
        consumer_stream.wait_event(done_evt)
        if synchronize:
            done_evt.synchronize()
        else:
            # Keep staging and kernel argument tensors alive until the async
            # H2D transfer is complete.  Without the old CPU-side synchronize,
            # these locals may otherwise be freed while the CUDA kernel still
            # references their device/host memory.
            _pending_h2d_buffers.append(((cpu_buffer, kv_ptrs, slot_mapping), done_evt))
            _release_completed_h2d_buffers()
    else:
        stream.synchronize()
    return num_tokens


def save_gpu_to_contiguous(
    cpu_buffer: torch.Tensor,
    kv_caches: dict[str, torch.Tensor],
    block_ids: list[int],
    block_size: int = 16,
) -> int:
    """Copy from paged GPU KV cache into a contiguous CPU buffer (D2H)."""
    num_tokens = len(block_ids) * block_size
    if num_tokens == 0:
        return 0

    layer_names = sorted(kv_caches)
    kv_cache_list = [kv_caches[name] for name in layer_names]
    gpu_kv_format, normalized = _normalize_vllm_kv_caches(
        kv_cache_list, expected_block_size=block_size
    )
    device = normalized[0].device

    if device.type == "cuda":
        torch.cuda.set_device(device)

    kv_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in normalized],
        dtype=torch.int64, device=device,
    )

    real_block_size = _get_block_size(normalized, gpu_kv_format)
    if real_block_size != block_size:
        raise ValueError(
            f"MLT block size mismatch: requested {block_size}, detected {real_block_size}"
        )
    page_buffer_size = _get_num_blocks(normalized, gpu_kv_format) * block_size
    head_size = _get_head_size(normalized, gpu_kv_format)
    flat_dim = int(normalized[0][0].numel()) // (2 * block_size)
    _validate_cpu_buffer(cpu_buffer, normalized, num_tokens, flat_dim)

    # CPU-built slot mapping
    slot_cpu = torch.empty(num_tokens, dtype=torch.int64)
    offset = 0
    for bid in block_ids:
        for j in range(block_size):
            slot_cpu[offset] = bid * block_size + j
            offset += 1
    slot_mapping = slot_cpu.to(device, non_blocking=True)

    stream = _get_stream(device)
    producer_stream = torch.cuda.current_stream(device)
    if device.type == "cuda":
        _order_evt = torch.cuda.Event()
        _order_evt.record(producer_stream)
        stream.wait_event(_order_evt)

    with torch.cuda.stream(stream):
        lmc_ops.multi_layer_kv_transfer(
            cpu_buffer,
            kv_ptrs,
            slot_mapping,
            device,
            page_buffer_size,
            lmc_ops.TransferDirection.D2H,
            gpu_kv_format,
            block_size=block_size,
            head_size=head_size,
        )

    stream.synchronize()
    return num_tokens


def _release_completed_h2d_buffers() -> None:
    """Drop async H2D staging buffers whose CUDA events have completed."""
    if not _pending_h2d_buffers:
        return
    keep: list[tuple[tuple[torch.Tensor, ...], torch.cuda.Event]] = []
    for tensors, event in _pending_h2d_buffers:
        try:
            if event.query():
                continue
        except Exception:
            continue
        keep.append((tensors, event))
    _pending_h2d_buffers[:] = keep


# ── Helpers ──────────────────────────────────────────────────────────


def _normalize_vllm_kv_caches(
    kv_caches: list[torch.Tensor],
    *,
    expected_block_size: int,
) -> tuple[Any, list[torch.Tensor]]:
    """Discover GPU KV format from real tensor shapes.

    Raises if detection fails — silently defaulting to a hardcoded
    format can cause CUDA hangs (WSL2) or silent data corruption.
    """
    from lmcache.utils import EngineType
    from lmcache.v1.gpu_connector.utils import normalize_kv_and_discover_format

    from vllm.v1.attention.backends.utils import get_kv_cache_layout

    try:
        layout = str(get_kv_cache_layout())
    except AssertionError:
        probe = kv_caches[0]
        if probe.ndim != 5 or probe.shape[1] != 2:
            raise ValueError(
                "Cannot infer vLLM KV layout outside an active vLLM config"
            ) from None
        nhd = int(probe.shape[2]) == expected_block_size
        hnd = int(probe.shape[3]) == expected_block_size
        if nhd == hnd:
            raise ValueError(
                "Ambiguous vLLM KV layout; an active vLLM config is required"
            ) from None
        layout = "NHD" if nhd else "HND"
    if layout not in {"NHD", "HND"}:
        raise ValueError(f"Unsupported vLLM KV cache layout: {layout!r}")
    gpu_kv_format, normalized = normalize_kv_and_discover_format(
        kv_caches,
        EngineType.VLLM,
        layout_hints={"kv_layout": layout},
    )
    logger.debug("Detected GPU KV format: %s, %d layers",
                 gpu_kv_format, len(normalized))
    return gpu_kv_format, list(normalized)


def _validate_cpu_buffer(
    cpu_buffer: torch.Tensor,
    kv_caches: list[torch.Tensor],
    num_tokens: int,
    flat_dim: int,
) -> None:
    """Reject unsafe MLT buffers before handing pointers to the CUDA kernel."""
    if cpu_buffer.device.type != "cpu":
        raise ValueError("MLT staging buffer must be a CPU tensor")
    if not cpu_buffer.is_contiguous() or not cpu_buffer.is_pinned():
        raise ValueError("MLT staging buffer must be contiguous pinned memory")
    if cpu_buffer.dtype != kv_caches[0].dtype:
        raise ValueError("MLT staging dtype does not match the KV cache")
    if cpu_buffer.ndim != 4:
        raise ValueError("MLT staging buffer must use [2, layers, tokens, hidden]")
    if tuple(cpu_buffer.shape[:3]) != (2, len(kv_caches), num_tokens):
        raise ValueError(
            "MLT staging geometry does not match the KV layers and requested tokens"
        )
    if int(cpu_buffer.shape[3]) != flat_dim:
        raise ValueError("MLT staging hidden dimension does not match the KV cache")


def _get_num_blocks(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    from lmcache.v1.gpu_connector.utils import get_num_blocks
    return int(get_num_blocks(kv_caches, gpu_kv_format))


def _get_block_size(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    from lmcache.v1.gpu_connector.utils import get_block_size
    return int(get_block_size(kv_caches, gpu_kv_format))


def _get_head_size(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    from lmcache.v1.gpu_connector.utils import get_head_size
    return int(get_head_size(kv_caches, gpu_kv_format))
