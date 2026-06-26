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

from typing import Any

import torch

import lmcache.c_ops as lmc_ops  # noqa: E402


def load_contiguous_to_gpu(
    cpu_buffer: torch.Tensor,
    kv_caches: dict[str, torch.Tensor],
    block_ids: list[int],
    block_size: int = 16,
) -> int:
    """Copy one contiguous CPU buffer into the paged GPU KV cache.

    Args:
        cpu_buffer:  Contiguous CPU tensor in KV_2LTD format
                     ``[2, num_layers, num_tokens, num_heads*head_dim]``.
                     Must be backed by pinned (page-locked) memory
                     (e.g. from ``PinMemoryAllocator``).
        kv_caches:   Dict of ``layer_name -> gpu_cache_tensor`` as
                     returned by vLLM's ``register_kv_caches``.
        block_ids:   Ordered list of physical block IDs to write into.
        block_size:  Tokens per KV block (vLLM default: 16).

    Returns:
        Number of tokens transferred (= ``len(block_ids) * block_size``).
    """
    num_tokens = len(block_ids) * block_size
    if num_tokens == 0:
        return 0

    # Match LMCache's own VLLMPagedMemGPUConnector path: normalize first,
    # then discover the real physical GPU KV layout and dimensions.  Hardcoding
    # GPUKVFormat works for some vLLM builds but silently corrupts others.
    layer_names = sorted(kv_caches)
    kv_cache_list = [kv_caches[name] for name in layer_names]
    gpu_kv_format, normalized = _normalize_vllm_kv_caches(kv_cache_list)

    kv_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in normalized],
        dtype=torch.int64,
        device=normalized[0].device,
    )
    device = normalized[0].device
    real_block_size = _get_block_size(normalized, gpu_kv_format)
    page_buffer_size = _get_num_blocks(normalized, gpu_kv_format) * real_block_size
    head_size = _get_head_size(normalized, gpu_kv_format)
    if real_block_size != block_size:
        block_size = real_block_size
        num_tokens = len(block_ids) * block_size

    # Build slot_mapping on GPU
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    offset = 0
    for bid in block_ids:
        for j in range(block_size):
            slot_mapping[offset] = bid * block_size + j
            offset += 1

    # Single C++/CUDA kernel launch — all 28 layers × N blocks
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
    )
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
    gpu_kv_format, normalized = _normalize_vllm_kv_caches(kv_cache_list)
    kv_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in normalized],
        dtype=torch.int64, device=normalized[0].device,
    )
    device = normalized[0].device
    real_block_size = _get_block_size(normalized, gpu_kv_format)
    page_buffer_size = _get_num_blocks(normalized, gpu_kv_format) * real_block_size
    head_size = _get_head_size(normalized, gpu_kv_format)
    if real_block_size != block_size:
        block_size = real_block_size
        num_tokens = len(block_ids) * block_size

    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    offset = 0
    for bid in block_ids:
        for j in range(block_size):
            slot_mapping[offset] = bid * block_size + j
            offset += 1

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
    return num_tokens


def _normalize_vllm_kv_caches(
    kv_caches: list[torch.Tensor],
) -> tuple[Any, list[torch.Tensor]]:
    try:
        from lmcache.utils import EngineType
        from lmcache.v1.gpu_connector.utils import normalize_kv_and_discover_format

        gpu_kv_format, normalized = normalize_kv_and_discover_format(
            kv_caches,
            EngineType.VLLM,
        )
        return gpu_kv_format, list(normalized)
    except Exception:
        return lmc_ops.GPUKVFormat(2), kv_caches


def _get_num_blocks(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    try:
        from lmcache.v1.gpu_connector.utils import get_num_blocks

        return int(get_num_blocks(kv_caches, gpu_kv_format))
    except Exception:
        return int(kv_caches[0].shape[0])


def _get_block_size(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    try:
        from lmcache.v1.gpu_connector.utils import get_block_size

        return int(get_block_size(kv_caches, gpu_kv_format))
    except Exception:
        return int(kv_caches[0].shape[2])


def _get_head_size(kv_caches: list[torch.Tensor], gpu_kv_format: Any) -> int:
    try:
        from lmcache.v1.gpu_connector.utils import get_head_size

        return int(get_head_size(kv_caches, gpu_kv_format))
    except Exception:
        return int(kv_caches[0].shape[-1])
