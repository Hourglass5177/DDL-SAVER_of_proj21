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

    # Build per-layer KV cache pointer array (GPU-side)
    layer_names = sorted(kv_caches)
    kv_ptrs = torch.tensor(
        [kv_caches[name].data_ptr() for name in layer_names],
        dtype=torch.int64,
        device="cuda",
    )
    device = kv_caches[layer_names[0]].device
    # Total slots in the paged buffer
    page_buffer_size = kv_caches[layer_names[0]].shape[0] * block_size
    # Head size = last dim of the paged KV tensor
    # Shape is [num_blocks, 2, block_size, num_heads, head_dim]
    head_size = kv_caches[layer_names[0]].shape[-1]
    # Number of KV heads
    num_kv_heads = kv_caches[layer_names[0]].shape[-2]

    # Build slot_mapping on GPU
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device="cuda")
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
        lmc_ops.GPUKVFormat(2)  # NL_X_NB_TWO_BS_NH_HS — [NB,2,BS,NH,HS],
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
    kv_ptrs = torch.tensor(
        [kv_caches[name].data_ptr() for name in layer_names],
        dtype=torch.int64, device="cuda",
    )
    device = kv_caches[layer_names[0]].device
    page_buffer_size = kv_caches[layer_names[0]].shape[0] * block_size
    head_size = kv_caches[layer_names[0]].shape[-1]

    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device="cuda")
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
        lmc_ops.GPUKVFormat(2)  # NL_X_NB_TWO_BS_NH_HS — [NB,2,BS,NH,HS],
        block_size=block_size,
        head_size=head_size,
    )
    return num_tokens
