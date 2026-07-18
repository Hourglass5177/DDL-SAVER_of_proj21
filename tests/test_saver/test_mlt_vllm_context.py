"""Diagnostic: test multi_layer_kv_transfer in a REAL vLLM-like context.

This reproduces the exact conditions under which the kernel hangs:
- vLLM V1 paged KV cache tensors (real shapes from Qwen3-1.7B)
- PinMemoryAllocator-backed CPU buffer (same as _save_direct_packed_layer)
- Same normalize/discover/transfer pipeline as connector_v2
"""

from __future__ import annotations

from collections import deque

import pytest
import torch
from types import SimpleNamespace

from src.saver.dataplane.lmcache_derived.gpu_connector import (
    load_contiguous_to_gpu,
    save_gpu_to_contiguous,
)


def test_mlt_task_latency_starts_before_staging_and_mapping(monkeypatch):
    """Total transfer latency must include all handler-side preparation."""
    from src.integration.vllm.offloading.mlt_handler import (
        _MLTHandler,
        _StagingLease,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

    clock = {"ns": 10}

    class _Context:
        host_page_engine = "test"

        def acquire_staging(self, _blocks):
            # Simulate an expensive allocation/mapping interval after the task
            # has been accepted by the handler.
            clock["ns"] = 50_010
            return _StagingLease(
                tensor=object(), pooled=False, pool_hit=False, acquire_us=50.0
            )

        def launch(self, _staging, _gpu_blocks, *, gpu_to_cpu):
            assert gpu_to_cpu is True
            clock["ns"] = 150_010
            return object(), (), 100.0, 10.0

        def release_staging(self, _lease):
            raise AssertionError("release is not expected before completion")

    monkeypatch.setattr(
        "src.integration.vllm.offloading.mlt_handler.time.monotonic_ns",
        lambda: clock["ns"],
    )
    handler = _MLTHandler(
        _Context(),
        gpu_to_cpu=True,
        metrics=SimpleNamespace(record=lambda *_args, **_kwargs: None),
    )
    assert isinstance(handler._pending, deque)

    gpu = GPULoadStoreSpec([0], [1], [0])
    cpu = CPULoadStoreSpec([0])
    assert handler.transfer_async(1, (gpu, cpu))

    assert handler._pending[0].start_ns == 10


def test_mlt_auto_performance_threshold_is_bounded():
    from src.integration.vllm.offloading.mlt_handler import (
        _MLT_AUTO_MAX_SLOWDOWN,
        _mlt_performance_gate,
    )

    assert 1.0 <= _MLT_AUTO_MAX_SLOWDOWN <= 1.5
    assert _mlt_performance_gate(1_200.0, 1_000.0) == (True, 1.2)
    assert _mlt_performance_gate(1_500.0, 1_000.0) == (False, 1.5)
    with pytest.raises(ValueError, match="must be positive"):
        _mlt_performance_gate(0.0, 1_000.0)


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

    def test_offloading_handler_selftest_and_async_roundtrip(self, tmp_path):
        """Exercise the exact OffloadingHandler API used by vLLM 0.23."""
        from vllm.v1.attention.backends.utils import set_kv_cache_layout
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        from vllm.v1.kv_offload.base import (
            CanonicalKVCaches,
            CanonicalKVCacheRef,
            CanonicalKVCacheTensor,
            GPULoadStoreSpec,
        )
        from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.gpu_worker import CpuGpuOffloadingHandlers
        from src.integration.vllm.offloading.mlt_handler import maybe_wrap_with_mlt

        set_kv_cache_layout("NHD")
        backing_layers = [
            torch.zeros((4, 2, 16, 2, 8), dtype=torch.float16, device="cuda")
            for _ in range(3)
        ]
        page_bytes = backing_layers[0][0].numel() * backing_layers[0].element_size()
        canonical_layers = [
            torch.empty(0, dtype=torch.int8, device="cuda")
            .set_(layer.untyped_storage())
            .view(4, page_bytes)
            for layer in backing_layers
        ]
        caches = CanonicalKVCaches(
            [CanonicalKVCacheTensor(layer, page_bytes) for layer in canonical_layers],
            [[CanonicalKVCacheRef(i, page_bytes) for i in range(len(canonical_layers))]],
        )
        native = CpuGpuOffloadingHandlers(caches, block_size_factor=1, num_cpu_blocks=4)
        layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(3)]
        attention_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=8,
            dtype=torch.float16,
        )
        spec = SimpleNamespace(
            block_size_factor=1,
            gpu_block_size=(16,),
            kv_cache_config=SimpleNamespace(
                kv_cache_groups=[
                    SimpleNamespace(
                        layer_names=layer_names,
                        kv_cache_spec=attention_spec,
                    )
                ]
            ),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(world_size=1)
            ),
            extra_config={
                "metrics_dir": str(tmp_path),
                "metrics_run_id": "handler-test",
            },
        )
        wrapped = maybe_wrap_with_mlt(
            native=native,
            kv_caches=caches,
            spec=spec,
            mode="on",
            is_wsl=False,
        )
        for layer_idx, layer in enumerate(backing_layers):
            values = torch.arange(layer[0].numel(), device="cuda", dtype=torch.float16)
            layer[0].copy_((values + layer_idx).view_as(layer[0]))
        expected = [layer[0].clone() for layer in backing_layers]

        gpu_source = GPULoadStoreSpec([0], [1], [0])
        cpu_block = CPULoadStoreSpec([0])
        assert wrapped.gpu_to_cpu_handler.transfer_async(1, (gpu_source, cpu_block))
        block_ids_host = wrapped.gpu_to_cpu_handler._pending[0].buffers[-2]
        assert block_ids_host.device.type == "cpu"
        assert block_ids_host.is_pinned()
        wrapped.gpu_to_cpu_handler.wait({1})
        assert wrapped.gpu_to_cpu_handler.get_finished()[0].success
        context = wrapped.gpu_to_cpu_handler.context
        assert context._slot_offsets.device.type == "cuda"
        assert context._cached_kv_ptrs is not None
        cached_pointer = context._cached_kv_ptrs.data_ptr()

        for layer in backing_layers:
            layer[1].zero_()
        gpu_target = GPULoadStoreSpec([1], [1], [0])
        assert wrapped.cpu_to_gpu_handler.transfer_async(2, (cpu_block, gpu_target))
        wrapped.cpu_to_gpu_handler.wait({2})
        assert wrapped.cpu_to_gpu_handler.get_finished()[0].success
        assert context._cached_kv_ptrs.data_ptr() == cached_pointer
        assert all(
            torch.equal(reference, layer[1])
            for reference, layer in zip(expected, backing_layers)
        )
        events = [
            __import__("json").loads(line)
            for path in tmp_path.glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        qualification = [
            event for event in events if event["event"] == "mlt_qualification"
        ][-1]
        assert qualification["effective"] == "mlt"
        assert qualification["storage_dtype"] == "torch.int8"
        assert qualification["logical_dtype"] == "torch.float16"
        assert qualification["host_page_engine"] == "native-cpp"
        assert qualification["staging_pool_max_bytes"] == 64 * 1024 * 1024
        assert qualification["performance_benchmark_blocks"] == 4
        assert qualification["performance_benchmark_repeats"] == 3
        assert qualification["mlt_roundtrip_us"] > 0
        assert qualification["native_roundtrip_us"] > 0
        assert qualification["mlt_native_ratio"] > 0
        transfers = [
            event
            for event in events
            if event["event"] in {"gpu_to_cpu_complete", "cpu_to_gpu_complete"}
        ]
        assert len(transfers) == 2
        assert all(event["host_page_engine"] == "native-cpp" for event in transfers)
        assert all(event["staging_acquire_us"] >= 0 for event in transfers)
        assert transfers[1]["staging_pool_hit"] is True

        wrapped.gpu_to_cpu_handler.shutdown()
        wrapped.cpu_to_gpu_handler.shutdown()
        native.gpu_to_cpu_handler.shutdown()
        native.cpu_to_gpu_handler.shutdown()
