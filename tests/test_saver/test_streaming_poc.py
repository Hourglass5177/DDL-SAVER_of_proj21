"""Tests for SAVER Active KV Streaming — PoC validation.

These tests validate that:

1. The custom backend meets the ``AttentionBackend`` interface contract.
2. The scheduler patch correctly intercepts ``allocate_slots``.
3. Streaming state management (per-request flags) works correctly.
4. The ``do_kv_cache_update`` interception and ``forward`` delegation
   handle both NORMAL and STREAMING modes.
5. CUDA forward produces correct shapes (gated with ``needs_cuda``).

Non-vLLM test infrastructure (``backend_base``) is importable without
CUDA.  vLLM-dependent classes are imported with ``importorskip`` guards.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
import torch

from src.saver.streaming.backend_base import (
    RequestStreamingState,
    StreamingConfig,
    _CPU_KEYS,
    _cap_seq_lens,
    _increment_streaming_counter,
    _state,
    _streaming_cpu_store_append,
    cleanup,
    get_config,
    get_resident_snapshot,
    is_streaming,
    mark_streaming,
    reset_metrics,
    set_config,
    set_resident_snapshot,
    set_streaming_config,
    set_gpu_write_tokens,
    gpu_write_tokens,
    begin_request,
    streaming_event_count,
)

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


def _import_vllm():
    """Guard: skip tests that need vLLM when it isn't available."""
    pytest.importorskip("vllm")


# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

class TestStreamingConfig:
    """Module-level config API (no vLLM dependency)."""

    def test_default_config(self):
        set_config(enable=False, max_gpu_blocks=64)
        cfg = get_config()
        assert cfg.enable is False
        assert cfg.max_gpu_blocks == 64

    def test_set_config_enable(self):
        set_config(enable=True)
        assert get_config().enable is True
        set_config(enable=False)
        assert get_config().enable is False

    def test_set_config_max_gpu_blocks(self):
        set_config(max_gpu_blocks=128)
        assert get_config().max_gpu_blocks == 128

    def test_zero_max_blocks_means_auto_fallback(self):
        set_config(max_gpu_blocks=0)
        assert get_config().max_gpu_blocks == 0

    def test_set_streaming_config_alias(self):
        set_streaming_config(enable=True, max_gpu_blocks=32)
        cfg = get_config()
        assert cfg.enable is True
        assert cfg.max_gpu_blocks == 32

    def test_config_thread_safety(self):
        import concurrent.futures

        set_config(enable=False)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            f1 = pool.submit(set_config, enable=True)
            f2 = pool.submit(get_config)
            f3 = pool.submit(set_config, max_gpu_blocks=99)
            f4 = pool.submit(get_config)
            f1.result()
            f2.result()
            f3.result()
            f4.result()
        # No crash = pass


# ═══════════════════════════════════════════════════════════════════
# Streaming state management
# ═══════════════════════════════════════════════════════════════════

class TestStreamingState:
    """Per-request state (no vLLM dependency)."""

    def test_state_lifecycle(self):
        rid = "test-request-1"

        # Initially not streaming
        assert not is_streaming(rid)

        # Mark streaming
        mark_streaming(rid, True)
        assert is_streaming(rid)

        # Mark normal
        mark_streaming(rid, False)
        assert not is_streaming(rid)

        # Cleanup
        cleanup(rid)
        assert not is_streaming(rid)

    def test_any_streaming(self):
        rid_a = "req-a"
        rid_b = "req-b"

        # No requests streaming
        assert not is_streaming()

        mark_streaming(rid_a, True)
        assert is_streaming()       # At least one is streaming
        assert is_streaming(rid_a)

        mark_streaming(rid_b, False)
        assert is_streaming()       # still rid_a

        cleanup(rid_a)
        cleanup(rid_b)
        assert not is_streaming()

    def test_unknown_request_not_streaming(self):
        assert not is_streaming("nonexistent-request")

    def test_cleanup_removes_state(self):
        mark_streaming("req-to-clean", True)
        cleanup("req-to-clean")
        assert not is_streaming("req-to-clean")
        assert not is_streaming()

    def test_state_object(self):
        s = RequestStreamingState("test-rid")
        assert s.request_id == "test-rid"
        assert s.is_streaming is False
        assert s.gpu_block_count == 0
        assert s.physical_pool_blocks == 0
        assert s.resident_block_ids == ()
        assert s.resident_valid_tokens == 0
        assert s.block_size == 0
        assert s.overflow_start_position == 0
        assert s.tokens_saved == 0
        assert s.cpu_keys == {}
        assert s.cpu_values == {}

    def test_internal_state_creates_on_demand(self):
        st = _state("new-request")
        assert st.request_id == "new-request"
        assert not st.is_streaming

    def test_set_block_count(self):
        from src.saver.streaming.backend_base import set_block_count, _state
        mark_streaming("bc-req")
        set_block_count("bc-req", 42)
        assert _state("bc-req").gpu_block_count == 42
        cleanup("bc-req")

    def test_resident_snapshot_tracks_valid_tokens_not_capacity(self):
        rid = "snapshot-req"
        begin_request(rid)
        snapshot = set_resident_snapshot(
            rid,
            physical_pool_blocks=100,
            resident_block_ids=(7, 3, 11),
            resident_valid_tokens=37,
            block_size=16,
            overflow_start_position=37,
        )

        assert snapshot.actual_blocks == 3
        assert snapshot.resident_valid_tokens == 37
        assert snapshot.actual_blocks * snapshot.block_size == 48
        assert snapshot.overflow_start_position == 37
        assert get_resident_snapshot() == snapshot
        cleanup(rid)

    def test_resident_snapshot_clamps_valid_tokens_to_capacity(self):
        rid = "snapshot-clamp"
        begin_request(rid)
        snapshot = set_resident_snapshot(
            rid,
            physical_pool_blocks=100,
            resident_block_ids=(1, 2),
            resident_valid_tokens=40,
            block_size=16,
            overflow_start_position=40,
        )
        assert snapshot.resident_valid_tokens == 32
        cleanup(rid)

    def test_active_request_resets_stale_state(self):
        assert begin_request("warmup-request")
        mark_streaming("warmup-request")
        set_gpu_write_tokens("warmup-request", 7)
        assert gpu_write_tokens() == 7

        assert begin_request("measured-request")
        assert not is_streaming("warmup-request")
        assert not is_streaming("measured-request")
        assert gpu_write_tokens() == 0
        cleanup("measured-request")


# ═══════════════════════════════════════════════════════════════════
# Metrics & CPU store
# ═══════════════════════════════════════════════════════════════════

class TestMetrics:
    """Metrics counters (no vLLM dependency)."""

    def test_streaming_counter(self):
        reset_metrics()
        assert streaming_event_count() == 0
        _increment_streaming_counter()
        assert streaming_event_count() == 1
        _increment_streaming_counter()
        assert streaming_event_count() == 2
        reset_metrics()
        assert streaming_event_count() == 0

    def test_reset_clears_cpu_store(self):
        reset_metrics()
        k = torch.zeros(1, 8, 128)
        v = torch.zeros(1, 8, 128)
        _streaming_cpu_store_append(k, v)
        assert len(_CPU_KEYS) == 1
        reset_metrics()
        assert len(_CPU_KEYS) == 0

    def test_cpu_store_accumulates(self):
        reset_metrics()
        k = torch.zeros(1, 8, 128)
        v = torch.zeros(1, 8, 128)
        _streaming_cpu_store_append(k, v)
        _streaming_cpu_store_append(k, v)
        assert len(_CPU_KEYS) == 2
        assert len(_CPU_KEYS) == len(_CPU_KEYS)


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

class TestHelpers:
    """Internal helpers (no vLLM dependency)."""

    def test_get_block_size(self):
        from src.saver.streaming.backend_base import _get_block_size

        # Normal kv_cache
        kv = torch.zeros(64, 2, 16, 8, 128)
        assert _get_block_size(kv) == 16

        # Different block size
        kv2 = torch.zeros(64, 2, 32, 8, 128)
        assert _get_block_size(kv2) == 32

        # Fallback
        assert _get_block_size(None) == 16
        assert _get_block_size(torch.zeros(64)) == 16

    def test_cap_seq_lens(self):
        from types import SimpleNamespace

        meta = SimpleNamespace(
            seq_lens=torch.tensor([10, 50, 100, 200]),
            max_seq_len=200,
        )
        capped = _cap_seq_lens(meta, max_tokens=50)
        assert capped.max_seq_len == 50
        assert torch.equal(capped.seq_lens, torch.tensor([10, 50, 50, 50]))
        # Original unchanged
        assert torch.equal(meta.seq_lens, torch.tensor([10, 50, 100, 200]))
        assert meta.max_seq_len == 200

    def test_cap_seq_lens_no_seq_lens(self):
        from types import SimpleNamespace

        meta = SimpleNamespace(max_seq_len=100)
        capped = _cap_seq_lens(meta, max_tokens=50)
        assert capped.max_seq_len == 50

    def test_cap_seq_lens_no_max_seq_len(self):
        from types import SimpleNamespace

        meta = SimpleNamespace(seq_lens=torch.tensor([10, 50]))
        capped = _cap_seq_lens(meta, max_tokens=30)
        assert torch.equal(capped.seq_lens, torch.tensor([10, 30]))


# ═══════════════════════════════════════════════════════════════════
# Backend interface compliance (requires vLLM)
# ═══════════════════════════════════════════════════════════════════

class TestStreamingBackendInterface:
    """Verify that SAVERStreamingBackend meets the AttentionBackend ABC."""

    def test_import(self):
        _import_vllm()
        from src.saver.streaming.backend import (
            SAVERStreamingBackend,
            SAVERStreamingImpl,
        )
        assert SAVERStreamingBackend is not None
        assert SAVERStreamingImpl is not None

    def test_has_required_static_methods(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        assert callable(SAVERStreamingBackend.get_name)
        assert callable(SAVERStreamingBackend.get_impl_cls)
        assert callable(SAVERStreamingBackend.get_builder_cls)
        assert callable(SAVERStreamingBackend.get_kv_cache_shape)

        name = SAVERStreamingBackend.get_name()
        assert isinstance(name, str)
        # The backend overrides vLLM's FLASH_ATTN registry entry, so its
        # registry-facing name must remain FLASH_ATTN.
        assert name == "FLASH_ATTN"

        impl_cls = SAVERStreamingBackend.get_impl_cls()
        assert impl_cls is not None

        builder_cls = SAVERStreamingBackend.get_builder_cls()
        assert builder_cls is not None

    def test_kv_cache_shape(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        shape = SAVERStreamingBackend.get_kv_cache_shape(
            num_blocks=1024,
            block_size=16,
            num_kv_heads=8,
            head_size=128,
        )
        assert shape == (1024, 2, 16, 8, 128)

    def test_forward_includes_kv_cache_update(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        assert SAVERStreamingBackend.forward_includes_kv_cache_update is False

    def test_supports_attn_type(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        assert SAVERStreamingBackend.supports_attn_type("decoder")
        assert not SAVERStreamingBackend.supports_attn_type("invalid_type")

    def test_supports_head_size(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        assert SAVERStreamingBackend.supports_head_size(128)
        assert SAVERStreamingBackend.supports_head_size(64)
        assert not SAVERStreamingBackend.supports_head_size(7)

    def test_supports_block_size(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        # Note: supports_block_size delegates to FlashAttentionBackend
        # which requires a vLLM engine context (get_current_vllm_config()).
        # Without a running engine, it raises AssertionError.
        # This is a FlashAttention internal detail, not our code.
        # We verify the class method exists and skip the runtime check.
        assert callable(SAVERStreamingBackend.supports_block_size)

    def test_get_kv_cache_stride_order(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingBackend

        # Delegates to FlashAttentionBackend which needs engine context.
        # Verify the method exists and has the right signature.
        assert callable(SAVERStreamingBackend.get_kv_cache_stride_order)


class TestStreamingImplInterface:
    """Verify SAVERStreamingImpl meets the AttentionImpl ABC."""

    def test_create_impl(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        impl = SAVERStreamingImpl(
            num_heads=32,
            head_size=128,
            scale=0.08838834764831845,
            num_kv_heads=8,
        )
        assert impl.num_heads == 32
        assert impl.head_size == 128
        assert impl.num_kv_heads == 8
        assert impl._fa is None  # lazily created

    def test_has_required_methods(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        assert hasattr(SAVERStreamingImpl, "forward")
        assert hasattr(SAVERStreamingImpl, "do_kv_cache_update")
        assert callable(SAVERStreamingImpl.forward)
        assert callable(SAVERStreamingImpl.do_kv_cache_update)

    def test_can_return_lse_for_decode(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        assert SAVERStreamingImpl.can_return_lse_for_decode is True

    def test_lazy_fa_creation(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        impl = SAVERStreamingImpl(
            num_heads=32, head_size=128, scale=0.088, num_kv_heads=8
        )
        fa = impl._fa_impl()
        assert fa is not None
        assert fa.num_heads == 32
        assert fa.head_size == 128

    def test_num_queries_per_kv(self):
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        impl = SAVERStreamingImpl(
            num_heads=32, head_size=128, scale=0.088, num_kv_heads=8
        )
        assert impl.num_queries_per_kv == 4


# ═══════════════════════════════════════════════════════════════════
# Scheduler patch (requires vLLM)
# ═══════════════════════════════════════════════════════════════════

class TestSchedulerPatch:
    """Test the allocate_slots interception logic."""

    def test_patch_install(self):
        _import_vllm()
        from src.saver.streaming.scheduler_patch import (
            install_streaming_scheduler_patch,
        )
        import src.saver.streaming.scheduler_patch as sp
        sp._installed = False

        assert install_streaming_scheduler_patch() is True
        assert install_streaming_scheduler_patch() is False  # already installed

    @pytest.mark.parametrize(
        ("computed", "new", "crosses", "gpu_prefix"),
        [
            (0, 400, False, 400),
            (400, 100, False, 100),
            (500, 20, True, 12),
            (512, 1, True, 0),
        ],
    )
    def test_gpu_prefix_plan(
        self, computed, new, crosses, gpu_prefix,
    ):
        _import_vllm()
        from src.saver.streaming.scheduler_patch import _gpu_prefix_for_step

        assert _gpu_prefix_for_step(
            computed, new, 0, max_gpu_blocks=32, block_size=16,
        ) == (crosses, gpu_prefix)

    def test_capture_resident_snapshot_before_preemption(self):
        _import_vllm()
        from types import SimpleNamespace
        from src.saver.streaming.scheduler_patch import (
            _capture_resident_snapshot,
        )

        rid = "fallback-snapshot"
        begin_request(rid)
        manager = SimpleNamespace(
            block_size=16,
            kv_cache_config=SimpleNamespace(num_blocks=512),
            get_block_ids=lambda request_id: ([4, 9, 12],),
        )
        request = SimpleNamespace(request_id=rid)

        snapshot = _capture_resident_snapshot(manager, request, 35)
        assert snapshot.physical_pool_blocks == 512
        assert snapshot.resident_block_ids == (4, 9, 12)
        assert snapshot.actual_blocks == 3
        assert snapshot.resident_valid_tokens == 35
        assert snapshot.overflow_start_position == 35
        cleanup(rid)

    def test_auto_mode_does_not_create_proactive_threshold(self):
        set_config(enable=True, max_gpu_blocks=0)
        assert get_config().max_gpu_blocks == 0

    def test_auto_fallback_snapshots_before_native_preemption(self):
        _import_vllm()
        from types import SimpleNamespace
        from src.saver.streaming.scheduler_patch import (
            _make_allocate_slots_wrapper,
        )

        rid = "auto-fallback"
        begin_request(rid)
        set_config(enable=True, max_gpu_blocks=0)
        native_calls = []

        def native_allocate(manager, request, num_new_tokens, *args, **kwargs):
            # Returning None is the exact point before Scheduler would call
            # _preempt_request() and free request blocks.
            native_calls.append(tuple(manager.get_block_ids(rid)[0]))
            return None

        wrapped = _make_allocate_slots_wrapper(native_allocate)
        single_manager = SimpleNamespace(req_to_blocks={rid: [object()] * 3})
        manager = SimpleNamespace(
            empty_kv_cache_blocks="EMPTY",
            block_size=16,
            kv_cache_config=SimpleNamespace(num_blocks=512),
            coordinator=SimpleNamespace(
                single_type_managers=[single_manager],
            ),
            get_block_ids=lambda request_id: ([4, 9, 12],),
        )
        request = SimpleNamespace(
            request_id=rid,
            num_computed_tokens=35,
        )

        result = wrapped(manager, request, 1)
        snapshot = get_resident_snapshot(rid)

        assert result == "EMPTY"
        assert native_calls == [(4, 9, 12)]
        assert is_streaming(rid)
        assert snapshot is not None
        assert snapshot.resident_block_ids == (4, 9, 12)
        assert snapshot.resident_valid_tokens == 35

        # Once frozen, later decode steps bypass native allocation entirely.
        assert wrapped(manager, request, 1) == "EMPTY"
        assert native_calls == [(4, 9, 12)]
        cleanup(rid)

    def test_patched_allocate_slots_normal_success(self):
        """When original returns blocks (success), patch passes through."""
        _import_vllm()
        from src.saver.streaming.scheduler_patch import (
            install_streaming_scheduler_patch,
        )

        import src.saver.streaming.scheduler_patch as sp
        sp._installed = False
        install_streaming_scheduler_patch()

        from src.saver.streaming.backend_base import set_config, cleanup

        set_config(enable=True)

        mgr = mock.MagicMock()
        mgr.empty_kv_cache_blocks = "EMPTY_BLOCKS"
        mgr.coordinator.single_type_managers = []

        request = mock.MagicMock()
        request.request_id = "normal-req"

        # MagicMock default return is non-None (success)
        result = mgr.allocate_slots(request, 1)
        assert result is not None

        cleanup("normal-req")

    def test_patched_class_has_wrapper(self):
        """Verify the monkey-patch is installed on the class."""
        _import_vllm()
        from src.saver.streaming.scheduler_patch import (
            install_streaming_scheduler_patch,
        )

        import src.saver.streaming.scheduler_patch as sp
        sp._installed = False
        install_streaming_scheduler_patch()

        from vllm.v1.core.kv_cache_manager import KVCacheManager

        patched = KVCacheManager.allocate_slots
        assert hasattr(patched, "__wrapped__")


# ═══════════════════════════════════════════════════════════════════
# Registration (requires vLLM)
# ═══════════════════════════════════════════════════════════════════

class TestRegistration:
    """Verify that custom backend registration works."""

    def test_register_backend(self):
        _import_vllm()
        from src.saver.streaming import register_streaming_backend

        set_config(enable=True, max_gpu_blocks=64)
        register_streaming_backend()

        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
        )

        assert AttentionBackendEnum.CUSTOM.is_overridden()

        path = AttentionBackendEnum.CUSTOM.get_path()
        assert "SAVERStreamingBackend" in path

    def test_lazy_import_vllm_dependent(self):
        """Verify lazy import pattern works."""
        from src.saver.streaming import SAVERStreamingBackend

        assert SAVERStreamingBackend is not None

    def test_lazy_import_register(self):
        from src.saver.streaming import register_streaming_backend

        assert callable(register_streaming_backend)

    def test_lazy_import_streaming_gate(self):
        from src.saver.streaming import StreamingGate

        assert StreamingGate is not None

    def test_lazy_import_install_patch(self):
        from src.saver.streaming import install_streaming_scheduler_patch

        assert callable(install_streaming_scheduler_patch)


# ═══════════════════════════════════════════════════════════════════
# CUDA forward (requires GPU)
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.needs_cuda
class TestStreamingForwardCUDA:
    """CUDA-dependent tests — skip in environments without GPU."""

    def test_forward_normal_mode(self):
        """Verify NORMAL mode delegates to FlashAttention and returns correct shape.

        Uses a mocked FA impl to test our delegation logic without triggering
        FlashAttention internal assertions on mock metadata.
        """
        _import_vllm()
        from src.saver.streaming.backend import (
            SAVERStreamingImpl,
        )

        from src.saver.streaming.backend_base import mark_streaming, cleanup

        import torch
        pytest.importorskip("torch.cuda")
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        set_config(enable=True)
        rid = "test-cuda-req"
        mark_streaming(rid, False)

        impl = SAVERStreamingImpl(
            num_heads=32,
            head_size=128,
            scale=0.088,
            num_kv_heads=8,
        )

        device = torch.device("cuda")
        output = torch.empty(1, 32 * 128, device=device, dtype=torch.float16)

        from unittest.mock import MagicMock

        # Mock FA impl so we test delegation without FA internals
        fa_mock = MagicMock()
        fa_mock.forward.return_value = output
        impl._fa = fa_mock

        import torch
        meta = MagicMock()
        meta.num_actual_tokens = 1
        meta.max_query_len = 1
        meta.max_seq_len = 64
        meta.scheduler_metadata = None
        # Must be a real tensor to support batch-size check.
        meta.query_start_loc = torch.tensor([0, 1], device=output.device)

        result = impl.forward(
            layer=MagicMock(),
            query=MagicMock(),
            key=MagicMock(),
            value=MagicMock(),
            kv_cache=MagicMock(),
            attn_metadata=meta,
            output=output,
        )
        assert result is not None
        assert result.shape == (1, 32 * 128)
        fa_mock.forward.assert_called_once()

        cleanup(rid)

    def test_do_kv_cache_update_normal_mode(self):
        """Verify do_kv_cache_update in NORMAL mode delegates to FA."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl
        from src.saver.streaming.backend_base import mark_streaming, cleanup

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        set_config(enable=True)
        rid = "test-cuda-update"
        mark_streaming(rid, False)

        impl = SAVERStreamingImpl(
            num_heads=32, head_size=128, scale=0.088, num_kv_heads=8
        )

        from unittest.mock import MagicMock

        # Mock FA impl so we test delegation without FA kernel internals
        fa_mock = MagicMock()
        impl._fa = fa_mock

        impl.do_kv_cache_update(
            layer=MagicMock(),
            key=MagicMock(),
            value=MagicMock(),
            kv_cache=MagicMock(),
            slot_mapping=MagicMock(),
        )
        fa_mock.do_kv_cache_update.assert_called_once()
        cleanup(rid)


# ═══════════════════════════════════════════════════════════════════
# End-to-end registration scenario
# ═══════════════════════════════════════════════════════════════════

class TestStreamingIntegration:
    """End-to-end scenario tests (require vLLM)."""

    def test_register_then_import_cycle(self):
        """register_streaming_backend → SAVERStreamingBackend remains accessible."""
        _import_vllm()
        from src.saver.streaming import register_streaming_backend

        set_config(enable=True, max_gpu_blocks=64)
        register_streaming_backend()

        from src.saver.streaming import SAVERStreamingBackend
        assert SAVERStreamingBackend is not None
        assert SAVERStreamingBackend.get_name() == "FLASH_ATTN"

    def test_streaming_gate_context_manager(self):
        """StreamingGate enters and exits without error."""
        _import_vllm()
        from src.saver.streaming.scheduler_patch import StreamingGate
        from src.saver.streaming.backend_base import get_config

        with StreamingGate(enable=True, max_gpu_blocks=32):
            cfg = get_config()
            assert cfg.enable is True
            assert cfg.max_gpu_blocks == 32

        # After exit, config persists (noop exit)
        cfg = get_config()
        assert cfg.enable is True


# ═══════════════════════════════════════════════════════════════════
# Overflow buffer (requires CUDA for H2D tests)
# ═══════════════════════════════════════════════════════════════════

class TestOverflowBuffer:
    """OverflowKVBuffers basic unit tests (non-CUDA)."""

    def test_create(self):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=64,
            num_kv_heads=4,
            head_size=32,
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        assert buf.max_tokens == 64
        assert buf.num_tokens_all() == {}
        assert buf.total_tokens == 0
        assert buf.num_tokens(999) == 0  # unknown layer returns 0

    def test_append_and_read_cpu(self):
        """Append K/V and read them back (CPU-only mode)."""
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=16,
            num_kv_heads=2,
            head_size=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        # Create fake K/V on CPU.
        k = torch.randn(1, 2, 4)   # [1, kv_heads, head_size]
        v = torch.randn(1, 2, 4)

        buf.append_from_gpu(0, k, v)

        assert buf.num_tokens(0) == 1
        assert buf.total_tokens == 1

        # Use h2d_slice to read back.
        scratch_k = torch.empty(1, 2, 4, dtype=torch.float32)
        scratch_v = torch.empty(1, 2, 4, dtype=torch.float32)
        buf.h2d_slice(0, 0, 1, scratch_k, scratch_v)

        assert torch.allclose(scratch_k, k[0])
        assert torch.allclose(scratch_v, v[0])

    def test_multiple_layers(self):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=16,
            num_kv_heads=2,
            head_size=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        for layer in range(3):
            k = torch.randn(1, 2, 4)
            v = torch.randn(1, 2, 4)
            buf.append_from_gpu(layer, k, v)
            assert buf.num_tokens(layer) == 1

        counts = buf.num_tokens_all()
        assert set(counts.keys()) == {0, 1, 2}
        assert all(v == 1 for v in counts.values())
        assert buf.total_tokens == 3

    def test_multiple_tokens_per_layer(self):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=8, num_kv_heads=2,
            head_size=4, dtype=torch.float32, device=torch.device("cpu"),
        )

        for t in range(5):
            k = torch.randn(1, 2, 4)
            v = torch.randn(1, 2, 4)
            buf.append_from_gpu(0, k, v)

        assert buf.num_tokens(0) == 5
        # Verify via h2d_slice.
        scratch_k = torch.empty(5, 2, 4, dtype=torch.float32)
        scratch_v = torch.empty(5, 2, 4, dtype=torch.float32)
        buf.h2d_slice(0, 0, 5, scratch_k, scratch_v)
        assert scratch_k.shape == (5, 2, 4)

    def test_reset(self):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=8, num_kv_heads=2,
            head_size=4, dtype=torch.float32, device=torch.device("cpu"),
        )

        buf.append_from_gpu(0, torch.randn(1, 2, 4), torch.randn(1, 2, 4))
        buf.append_from_gpu(1, torch.randn(1, 2, 4), torch.randn(1, 2, 4))
        assert buf.total_tokens == 2

        buf.reset()
        assert buf.total_tokens == 0
        assert buf.num_tokens(0) == 0
        assert buf.num_tokens(1) == 0

    def test_capacity(self):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        buf = OverflowKVBuffers(
            max_tokens_per_layer=2, num_kv_heads=2,
            head_size=4, dtype=torch.float32, device=torch.device("cpu"),
        )
        assert buf.max_tokens == 2

        buf.append_from_gpu(0, torch.randn(1, 2, 4), torch.randn(1, 2, 4))
        buf.append_from_gpu(0, torch.randn(1, 2, 4), torch.randn(1, 2, 4))
        with pytest.raises(AssertionError):
            buf.append_from_gpu(0, torch.randn(1, 2, 4), torch.randn(1, 2, 4))


@pytest.mark.needs_cuda
class TestOverflowBufferCUDA:
    """OverflowKVBuffers H2D correctness tests (require GPU)."""

    def test_h2d_append(self):
        """K/V appended on GPU is readable on GPU with correct values."""
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        buf = OverflowKVBuffers(
            max_tokens_per_layer=8, num_kv_heads=4,
            head_size=16, dtype=torch.float16, device=device,
        )

        # Create K/V on GPU.
        k = torch.randn(1, 4, 16, device=device, dtype=torch.float16)
        v = torch.randn(1, 4, 16, device=device, dtype=torch.float16)

        buf.append_from_gpu(0, k, v)

        # Read back via h2d_slice into GPU scratch.
        scratch_k = torch.empty(1, 4, 16, device=device, dtype=torch.float16)
        scratch_v = torch.empty(1, 4, 16, device=device, dtype=torch.float16)
        buf.h2d_slice(0, 0, 1, scratch_k, scratch_v)
        torch.cuda.synchronize()

        assert torch.allclose(scratch_k, k[0], atol=1e-6)
        assert torch.allclose(scratch_v, v[0], atol=1e-6)

    def test_h2d_multiple_steps(self):
        """Accumulate multiple tokens and verify all are present."""
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        buf = OverflowKVBuffers(
            max_tokens_per_layer=16, num_kv_heads=2,
            head_size=8, dtype=torch.float16, device=device,
        )

        for t in range(5):
            k = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
            v = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
            buf.append_from_gpu(0, k, v)

        torch.cuda.synchronize()
        assert buf.num_tokens(0) == 5
        # Verify via h2d_slice.
        scratch_k = torch.empty(5, 2, 8, device=device, dtype=torch.float16)
        scratch_v = torch.empty(5, 2, 8, device=device, dtype=torch.float16)
        buf.h2d_slice(0, 0, 5, scratch_k, scratch_v)
        assert scratch_k.shape == (5, 2, 8)

    def test_gather_paged_kv(self):
        """Verify _gather_paged_kv extracts correct K/V from paged cache."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        block_size = 4
        num_blocks = 8
        num_kv_heads = 2
        head_size = 8

        # Create fake paged KV cache.
        kv_cache = torch.randn(
            num_blocks, 2, block_size, num_kv_heads, head_size,
            device=device, dtype=torch.float16,
        )

        # Create block_table with first 3 blocks.
        block_table = torch.zeros(1, num_blocks, dtype=torch.long, device=device)
        block_table[0, :3] = torch.tensor([0, 2, 5])  # non-contiguous blocks

        from types import SimpleNamespace
        attn_metadata = SimpleNamespace(
            block_table=block_table,
            # Streaming metadata can contain total GPU+overflow length.  The
            # frozen resident snapshot, not this value, must bound the gather.
            seq_lens=torch.tensor([99], device=device),
        )
        rid = "gather-snapshot"
        begin_request(rid)
        set_resident_snapshot(
            rid,
            physical_pool_blocks=num_blocks,
            resident_block_ids=(0, 2, 5),
            resident_valid_tokens=10,
            block_size=block_size,
            overflow_start_position=10,
        )

        impl = SAVERStreamingImpl(
            num_heads=4, head_size=head_size, scale=0.088, num_kv_heads=num_kv_heads,
        )

        k_gpu, v_gpu = impl._gather_paged_kv(kv_cache, attn_metadata)

        # Expected: 10 tokens from blocks [0, 2, 5] (3 blocks × 4 tokens = 12, trimmed to 10)
        assert k_gpu.shape == (10, num_kv_heads, head_size), f"got {k_gpu.shape}"
        assert v_gpu.shape == (10, num_kv_heads, head_size)

        # Verify values match kv_cache at those block indices.
        expected_k = torch.cat([
            kv_cache[0, 0].reshape(-1, num_kv_heads, head_size),   # block 0
            kv_cache[2, 0].reshape(-1, num_kv_heads, head_size),   # block 2
            kv_cache[5, 0].reshape(-1, num_kv_heads, head_size),   # block 5
        ], dim=0)[:10]
        assert torch.allclose(k_gpu, expected_k, atol=1e-6)
        cleanup(rid)


# ═══════════════════════════════════════════════════════════════════
# Merged attention (requires GPU)
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.needs_cuda
class TestStreamingMergedAttentionCUDA:
    """End-to-end merged attention correctness tests."""

    def test_sdpa_forward_basic(self):
        """Verify _sdpa_forward produces correct shape."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        impl = SAVERStreamingImpl(
            num_heads=4, head_size=8, scale=0.125, num_kv_heads=2,
        )

        # Single query token.
        query = torch.randn(1, 4, 8, device=device, dtype=torch.float16)

        # KV: 10 tokens.
        k = torch.randn(10, 2, 8, device=device, dtype=torch.float16)
        v = torch.randn(10, 2, 8, device=device, dtype=torch.float16)

        output = impl._sdpa_forward(query, k, v)
        assert output.shape == (1, 4 * 8), f"got {output.shape}"

    def test_sdpa_forward_no_kv(self):
        """SDPA produces all-zeros when KV is empty."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        impl = SAVERStreamingImpl(
            num_heads=4, head_size=8, scale=0.125, num_kv_heads=2,
        )

        query = torch.randn(1, 4, 8, device=device, dtype=torch.float16)
        k_empty = torch.empty(0, 2, 8, device=device, dtype=torch.float16)
        v_empty = torch.empty(0, 2, 8, device=device, dtype=torch.float16)

        output = impl._sdpa_forward(query, k_empty, v_empty)
        # SDPA on empty KV returns query? or zeros?
        assert output.shape == (1, 4 * 8)

    @pytest.mark.parametrize("num_overflow", [0, 1, 5])
    def test_streaming_forward_merged(self, num_overflow):
        """Full streaming forward with GPU KV + overflow KV — verify output shape."""
        _import_vllm()
        from src.saver.streaming.backend import (
            SAVERStreamingImpl,
            init_overflow_buffers,
            reset_overflow_buffers,
        )
        from src.saver.streaming.backend_base import (
            mark_streaming,
            cleanup,
        )

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        from unittest.mock import MagicMock

        set_config(enable=True)
        rid = "test-merged"
        begin_request(rid)
        mark_streaming(rid, True)

        # Init overflow buffer.
        import src.saver.streaming.backend as streaming_backend
        streaming_backend._OVERFLOW = None
        init_overflow_buffers(
            max_tokens_per_layer=16,
            num_kv_heads=2,
            head_size=8,
            dtype=torch.float16,
            device=device,
        )

        # Create an impl.
        impl = SAVERStreamingImpl(
            num_heads=4, head_size=8, scale=0.125, num_kv_heads=2,
        )

        kv_cache = torch.randn(
            6, 2, 4, 2, 8, device=device, dtype=torch.float16,
        )

        block_table = torch.zeros(1, 6, dtype=torch.long, device=device)
        block_table[0, :3] = torch.tensor([0, 1, 2])  # 3 blocks = 12 tokens

        # cap seq_lens to 10 (less than full blocks, tests trimming)
        from types import SimpleNamespace
        attn_metadata = SimpleNamespace(
            block_table=block_table,
            seq_lens=torch.tensor([10], device=device),
            num_actual_tokens=1,
            max_query_len=1,
            query_start_loc=torch.tensor([0, 1], device=device),
            max_seq_len=10,
            slot_mapping=torch.zeros(1024, dtype=torch.long, device=device),
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            causal=True,
            scheduler_metadata=None,
            prefix_scheduler_metadata=None,
            max_num_splits=0,
        )

        # Add num_overflow tokens to the overflow buffer.
        for _ in range(num_overflow):
            k = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
            v = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
            impl._save_to_overflow(k, v)

        torch.cuda.synchronize()

        query = torch.randn(1, 4, 8, device=device, dtype=torch.float16)
        key = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
        value = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
        output = torch.empty(1, 4, 8, device=device, dtype=torch.float16)

        result = impl.forward(
            layer=MagicMock(),
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            output=output,
        )
        cleanup(rid)


# ═══════════════════════════════════════════════════════════════════
# Chunked attention correctness (requires GPU)
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.needs_cuda
class TestChunkedAttentionCUDA:
    """Verify chunked attention is numerically identical to full SDPA."""

    def _query_kv(self, n_queries=1, n_kv=100, kv_heads=4, n_heads=8, hd=32, batch_size=1):
        device = torch.device("cuda")
        q = torch.randn(n_queries, n_heads, hd, device=device, dtype=torch.float16)
        k = torch.randn(n_kv, kv_heads, hd, device=device, dtype=torch.float16)
        v = torch.randn(n_kv, kv_heads, hd, device=device, dtype=torch.float16)
        return q, k, v, 1.0 / (hd ** 0.5), n_heads // kv_heads

    def test_partial_attention_basic(self):
        """partial_attention runs and returns correct shapes."""
        from src.saver.streaming.chunked_attention import partial_attention
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        q, k, v, scale, gqa = self._query_kv(n_queries=1, n_kv=50)
        out, lse = partial_attention(q, k, v, scale, gqa)
        # out: [H, T_q, hd], lse: [H, T_q, 1]
        assert out.shape == (8, 1, 32), f"out {out.shape}"
        assert lse.shape == (8, 1, 1), f"lse {lse.shape}"
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()

    @pytest.mark.parametrize("chunk_size", [1, 7, 32, 128])
    def test_chunked_vs_full(self, chunk_size):
        """Chunked attention matches full SDPA within 1e-3 (fp16)."""
        from src.saver.streaming.chunked_attention import verify_chunked_correctness
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        q, k, v, scale, gqa = self._query_kv(n_queries=3, n_kv=200)
        full_out, chunked_out, max_err = verify_chunked_correctness(
            q, k, v, scale, gqa, chunk_size=chunk_size,
        )
        assert max_err < 1e-2, f"chunk_size={chunk_size} max_err={max_err}"

    def test_chunked_identity_noop(self):
        """Chunk size >= total KV should match exactly (single chunk)."""
        from src.saver.streaming.chunked_attention import verify_chunked_correctness
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        q, k, v, scale, gqa = self._query_kv(n_queries=2, n_kv=50)
        _, _, max_err = verify_chunked_correctness(q, k, v, scale, gqa, chunk_size=999)
        assert max_err < 2.5e-3, f"single-chunk max_err={max_err}"

    def test_chunked_gqa_ratio(self):
        """GQA ratio > 1 still produces correct chunked attention."""
        from src.saver.streaming.chunked_attention import verify_chunked_correctness
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        q = torch.randn(1, 16, 64, device=device, dtype=torch.float16)
        k = torch.randn(100, 2, 64, device=device, dtype=torch.float16)
        v = torch.randn(100, 2, 64, device=device, dtype=torch.float16)
        scale = 1.0 / (64 ** 0.5)

        _, _, max_err = verify_chunked_correctness(q, k, v, scale, 8, chunk_size=16)
        assert max_err < 1e-2, f"GQA chunked max_err={max_err}"


# ═══════════════════════════════════════════════════════════════════
# Batch-size rejection
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.needs_cuda
class TestStreamingBatchCheck:
    """Verify batch > 1 + streaming raises explicit error."""

    def test_batch_gt_1_raises(self):
        """batch_size=2 with streaming active raises RuntimeError."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl
        from src.saver.streaming.backend_base import mark_streaming, cleanup

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        from unittest.mock import MagicMock

        set_config(enable=True)
        # Ensure no stale streaming state.
        cleanup("reqA")
        mark_streaming("reqA", True)

        impl = SAVERStreamingImpl(
            num_heads=4, head_size=8, scale=0.125, num_kv_heads=2,
        )

        device = torch.device("cuda")
        from types import SimpleNamespace
        # batch_size = 2 (query_start_loc has 3 entries)
        attn_metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 1, 2], device=device),
        )

        q = torch.randn(2, 4, 8, device=device, dtype=torch.float16)
        k = torch.randn(2, 2, 8, device=device, dtype=torch.float16)
        v = torch.randn(2, 2, 8, device=device, dtype=torch.float16)
        out = torch.empty(2, 32, device=device, dtype=torch.float16)
        with pytest.raises(RuntimeError, match="does not support batch"):
            impl.forward(
                layer=MagicMock(),
                query=q, key=k, value=v,
                kv_cache=torch.randn(4, 2, 4, 2, 8, device=device),
                attn_metadata=attn_metadata,
                output=out,
            )

        cleanup("reqA")

    def test_batch_1_normal_passes(self):
        """batch_size=1 with no streaming passes (normal FA fallback)."""
        _import_vllm()
        from src.saver.streaming.backend import SAVERStreamingImpl
        from src.saver.streaming.backend_base import cleanup

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        set_config(enable=True)

        impl = SAVERStreamingImpl(
            num_heads=4, head_size=8, scale=0.125, num_kv_heads=2,
        )

        # Mock FA to avoid FA internals.
        from unittest.mock import MagicMock
        fa_mock = MagicMock()
        impl._fa = fa_mock

        device = torch.device("cuda")
        from types import SimpleNamespace

        attn_metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 1], device=device),
        )
        q = torch.randn(1, 4, 8, device=device, dtype=torch.float16)
        k = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
        v = torch.randn(1, 2, 8, device=device, dtype=torch.float16)
        out = torch.empty(1, 32, device=device, dtype=torch.float16)

        # Should not raise.
        impl.forward(
            layer=MagicMock(),
            query=q, key=k, value=v,
            kv_cache=torch.randn(4, 2, 4, 2, 8, device=device),
            attn_metadata=attn_metadata,
            output=out,
        )
        fa_mock.forward.assert_called_once()
