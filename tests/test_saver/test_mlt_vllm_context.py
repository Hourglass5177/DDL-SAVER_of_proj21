"""Diagnostic: test multi_layer_kv_transfer in a REAL vLLM-like context.

This reproduces the exact conditions under which the kernel hangs:
- vLLM V1 paged KV cache tensors (real shapes from Qwen3-1.7B)
- PinMemoryAllocator-backed CPU buffer (same as _save_direct_packed_layer)
- Same normalize/discover/transfer pipeline as connector_v2
"""

from __future__ import annotations

import pytest
import torch

from src.saver.dataplane.lmcache_derived.gpu_connector import (
    load_contiguous_to_gpu,
    save_gpu_to_contiguous,
)


@pytest.fixture
def real_vllm_kv_caches():
    """Mimic real vLLM V1 paged KV cache from Qwen3-1.7B (28 layers).

    Real vLLM shape per layer: [num_blocks, 2, block_size, num_kv_heads, head_dim]
    Qwen3-1.7B: 28 layers, 12 KV heads, 128 head_dim, block_size=16
    """
    nb = 64          # number of blocks (typical for gpu=0.65 on 8GB)
    bs = 16          # block size
    nh = 12          # num_kv_heads (Qwen3-1.7B)
    hs = 128         # head_dim
    nl = 28          # num layers

    torch.manual_seed(42)
    kv = {}
    for i in range(nl):
        kv[f"model.layers.{i}.self_attn.kv_cache"] = torch.randn(
            nb, 2, bs, nh, hs, dtype=torch.bfloat16, device="cuda"
        )
    return kv, bs


def _alloc_pinned(num_tokens, num_layers, num_heads, head_dim, dtype):
    """Allocate pinned CPU buffer in KV_2LTD format using PinMemoryAllocator."""
    shape = (2, num_layers, num_tokens, num_heads * head_dim)
    try:
        from lmcache.v1.memory_management import PinMemoryAllocator, MemoryFormat
        allocator = PinMemoryAllocator(
            size=int(torch.empty(shape, dtype=dtype).numel() * dtype.itemsize * 2)
        )
        mem = allocator.allocate(torch.Size(shape), dtype, MemoryFormat.KV_2LTD)
        if mem is not None:
            return mem.tensor
    except Exception:
        pass
    return torch.empty(shape, dtype=dtype, pin_memory=True)


class TestMLTinVLLMContext:
    """Round-trip tests using real vLLM shapes and PinMemoryAllocator."""

    def test_single_block_roundtrip_vllm_shape(self, real_vllm_kv_caches):
        """Step 1: basic round-trip with real vLLM shapes."""
        kv, bs = real_vllm_kv_caches
        block_ids = [0]
        num_tokens = len(block_ids) * bs
        nl = len(kv)
        nh, hs = 12, 128
        dtype = kv[list(kv.keys())[0]].dtype

        cpu_buf = _alloc_pinned(num_tokens, nl, nh, hs, dtype)
        expected = {name: t[block_ids].clone().cpu() for name, t in kv.items()}

        # D2H: GPU → CPU buffer
        n = save_gpu_to_contiguous(cpu_buf, kv, block_ids, bs)
        assert n == num_tokens, f"D2H failed: {n} vs {num_tokens}"

        # Zero out GPU cache
        for t in kv.values():
            t.zero_()

        # H2D: CPU buffer → GPU
        n2 = load_contiguous_to_gpu(cpu_buf, kv, block_ids, bs)
        assert n2 == num_tokens, f"H2D failed: {n2} vs {num_tokens}"

        torch.cuda.synchronize()
        for name, ref in expected.items():
            actual = kv[name][block_ids].cpu()
            assert torch.allclose(ref.float(), actual.float(), atol=0), f"{name} mismatch"

    def test_multi_block_roundtrip_vllm_shape(self, real_vllm_kv_caches):
        """Step 2: multi-block round-trip with non-contiguous blocks."""
        kv, bs = real_vllm_kv_caches
        block_ids = [0, 7, 15, 31, 63]  # scattered, non-contiguous
        num_tokens = len(block_ids) * bs
        nl = len(kv)
        nh, hs = 12, 128
        dtype = kv[list(kv.keys())[0]].dtype

        cpu_buf = _alloc_pinned(num_tokens, nl, nh, hs, dtype)
        expected = {name: t[block_ids].clone().cpu() for name, t in kv.items()}

        n = save_gpu_to_contiguous(cpu_buf, kv, block_ids, bs)
        assert n == num_tokens

        for t in kv.values():
            t.zero_()

        n2 = load_contiguous_to_gpu(cpu_buf, kv, block_ids, bs)
        assert n2 == num_tokens

        torch.cuda.synchronize()
        for name, ref in expected.items():
            actual = kv[name][block_ids].cpu()
            assert torch.allclose(ref.float(), actual.float(), atol=0), f"{name} mismatch"

    def test_h2d_only_no_d2h(self, real_vllm_kv_caches):
        """Step 3: H2D only — simulate the real load path where D2H was done
        much earlier by _save_direct_packed_layer using PinMemoryAllocator."""
        kv, bs = real_vllm_kv_caches
        block_ids = [0, 3, 7]
        num_tokens = len(block_ids) * bs
        nl = len(kv)
        nh, hs = 12, 128
        dtype = kv[list(kv.keys())[0]].dtype

        # Simulate: PinMemoryAllocator buffer filled elsewhere
        cpu_buf = _alloc_pinned(num_tokens, nl, nh, hs, dtype)
        # Fill with random data (simulating saved packed buffer)
        cpu_buf.normal_()

        # Zero out GPU cache (simulating fresh allocation for new request)
        for t in kv.values():
            t.zero_()

        # H2D only — this is the real v2 load path
        print(f"\n[H2D] buffer shape={cpu_buf.shape}, dtype={cpu_buf.dtype}")
        print(f"[H2D] kv_caches: {len(kv)} layers, shape={list(kv.values())[0].shape}")
        print(f"[H2D] block_ids={block_ids}, block_size={bs}")
        n = load_contiguous_to_gpu(cpu_buf, kv, block_ids, bs)
        assert n == num_tokens
        torch.cuda.synchronize()
        print("[H2D] OK — no hang")
