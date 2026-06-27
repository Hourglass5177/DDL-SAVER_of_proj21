"""Standalone CUDA round-trip test for multi_layer_kv_transfer.

Verifies that save_gpu_to_contiguous + load_contiguous_to_gpu correctly
preserves KV cache data byte-for-byte.  This is the gate for enabling
multi_layer_kv_transfer as the default GPU transfer path.
"""

from __future__ import annotations

import pytest
import torch

from src.saver.dataplane.lmcache_derived.gpu_connector import (
    load_contiguous_to_gpu,
    save_gpu_to_contiguous,
)


@pytest.fixture
def fake_kv_caches():
    """Mimic vLLM V1 paged KV cache: [NB, 2, BS, NH, HS] per layer."""
    nb = 16          # number of blocks
    bs = 16          # block size (tokens)
    nh = 8           # num_kv_heads
    hs = 128         # head_dim
    nl = 4           # num layers (small for fast test)

    torch.manual_seed(42)
    kv = {}
    for i in range(nl):
        kv[f"layer.{i}"] = torch.randn(
            nb, 2, bs, nh, hs, dtype=torch.float16, device="cuda"
        )
    return kv, bs


def _alloc_pinned(num_tokens, num_layers, num_heads, head_dim, dtype):
    """Allocate pinned CPU buffer in KV_2LTD format."""
    shape = (2, num_layers, num_tokens, num_heads * head_dim)
    return torch.empty(shape, dtype=dtype, pin_memory=True)


class TestMultiLayerRoundTrip:
    """Byte-exact round-trip: GPU → CPU → GPU."""

    def test_single_block_roundtrip(self, fake_kv_caches):
        kv, bs = fake_kv_caches
        block_ids = [0]
        num_tokens = len(block_ids) * bs
        nl = len(kv)

        # Allocate contiguous pinned buffer
        _, nh, hs = kv["layer.0"].shape[-3], kv["layer.0"].shape[-2], kv["layer.0"].shape[-1]
        dtype = kv["layer.0"].dtype
        cpu_buf = _alloc_pinned(num_tokens, nl, nh, hs, dtype)

        # Save original GPU values
        expected = {}
        for name, t in kv.items():
            expected[name] = t[block_ids].clone().cpu()

        # D2H: GPU → CPU buffer
        n = save_gpu_to_contiguous(cpu_buf, kv, block_ids, bs)
        assert n == num_tokens, f"save returned {n}, expected {num_tokens}"

        # Zero out GPU cache
        for t in kv.values():
            t.zero_()

        # H2D: CPU buffer → GPU
        n2 = load_contiguous_to_gpu(cpu_buf, kv, block_ids, bs)
        assert n2 == num_tokens, f"load returned {n2}, expected {num_tokens}"

        # Verify byte-exact match
        torch.cuda.synchronize()
        for name, ref in expected.items():
            actual = kv[name][block_ids].cpu()
            if not torch.allclose(ref, actual, atol=0):
                mismatch = (ref != actual).sum().item()
                total = ref.numel()
                raise AssertionError(
                    f"{name}: {mismatch}/{total} elements differ "
                    f"({100*mismatch/total:.2f}%)"
                )
        assert True

    def test_multi_block_roundtrip(self, fake_kv_caches):
        kv, bs = fake_kv_caches
        block_ids = [0, 3, 7, 11]
        num_tokens = len(block_ids) * bs
        nl = len(kv)
        _, nh, hs = kv["layer.0"].shape[-3], kv["layer.0"].shape[-2], kv["layer.0"].shape[-1]
        dtype = kv["layer.0"].dtype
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
            assert torch.allclose(ref, actual, atol=0), f"{name} mismatch"
        assert True

    def test_dtype_preservation(self, fake_kv_caches):
        kv, bs = fake_kv_caches
        block_ids = [0]
        num_tokens = len(block_ids) * bs
        nl = len(kv)
        _, nh, hs = kv["layer.0"].shape[-3], kv["layer.0"].shape[-2], kv["layer.0"].shape[-1]
        dtype = kv["layer.0"].dtype
        cpu_buf = _alloc_pinned(num_tokens, nl, nh, hs, dtype)

        n = save_gpu_to_contiguous(cpu_buf, kv, block_ids, bs)
        assert n == num_tokens

        # CPU buffer should contain valid float16 values
        assert cpu_buf.dtype == dtype, f"dtype mismatch: {cpu_buf.dtype} vs {dtype}"
        assert not cpu_buf.isnan().all(), "CPU buffer is all NaN after D2H"
        assert cpu_buf.abs().sum() > 0, "CPU buffer is empty after D2H"
