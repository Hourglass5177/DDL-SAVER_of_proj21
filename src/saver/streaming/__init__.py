"""SAVER Active KV Streaming — PoC module.

Always-available exports (no vLLM / CUDA dependency)::

    set_config / set_streaming_config, get_config / get_streaming_config
    mark_streaming, is_streaming, cleanup, set_block_count
    StreamingConfig, RequestStreamingState, ResidentSnapshot
    streaming_event_count, reset_metrics

vLLM-dependent exports (require vLLM + CUDA)::

    SAVERStreamingBackend, SAVERStreamingImpl
    install_streaming_scheduler_patch, StreamingGate
    register_streaming_backend

Overflow buffer exports (require CUDA)::

    OverflowKVBuffers
    init_overflow_buffers, get_overflow_buffers, reset_overflow_buffers

Usage (PoC)::

    # In entrypoint, BEFORE engine init:
    from src.saver.streaming import (
        register_streaming_backend,
        set_streaming_config,
        init_overflow_buffers,
    )
    set_streaming_config(enable=True, max_gpu_blocks=0)  # auto fallback
    register_streaming_backend()

    # After model loading (known num_layers, num_kv_heads, head_size):
    init_overflow_buffers(
        num_layers=28,
        max_tokens=4096,
        num_kv_heads=12,
        head_size=128,
    )

    # Then launch vLLM with:
    #   --attention-backend CUSTOM
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from src.saver.streaming.backend_base import (
    RequestStreamingState,
    ResidentSnapshot,
    StreamingConfig,
    cleanup,
    get_config,
    get_streaming_config,
    get_resident_snapshot,
    is_streaming,
    mark_streaming,
    reset_metrics,
    set_block_count,
    set_resident_snapshot,
    set_config,
    set_streaming_config,
    streaming_event_count,
)

logger = logging.getLogger(__name__)

__all__ = [
    # Always-available
    "StreamingConfig",
    "RequestStreamingState",
    "ResidentSnapshot",
    "set_config",
    "set_streaming_config",
    "get_config",
    "get_streaming_config",
    "get_resident_snapshot",
    "mark_streaming",
    "is_streaming",
    "cleanup",
    "set_block_count",
    "set_resident_snapshot",
    "streaming_event_count",
    "reset_metrics",
    # Overflow buffer
    "OverflowKVBuffers",
    "init_overflow_buffers",
    "get_overflow_buffers",
    "reset_overflow_buffers",
    # vLLM-dependent (lazy)
    "SAVERStreamingBackend",
    "SAVERStreamingImpl",
    "install_streaming_scheduler_patch",
    "StreamingGate",
    "register_streaming_backend",
]


def __getattr__(name: str) -> Any:
    """Lazy-import vLLM-dependent symbols."""
    # Overflow buffer is in its own module — always available (no vLLM dep).
    if name in ("OverflowKVBuffers",):
        from src.saver.streaming.overflow_buffer import OverflowKVBuffers  # noqa: F401
        return OverflowKVBuffers

    if name in ("init_overflow_buffers", "get_overflow_buffers", "reset_overflow_buffers"):
        mod = importlib.import_module("src.saver.streaming.backend")
        return getattr(mod, name)

    _vllm_dependent = {
        "SAVERStreamingBackend",
        "SAVERStreamingImpl",
        "install_streaming_scheduler_patch",
        "StreamingGate",
        "register_streaming_backend",
    }
    if name in _vllm_dependent:
        mod = importlib.import_module("src.saver.streaming.backend")
        val = getattr(mod, name, None)
        if val is not None:
            return val
        mod = importlib.import_module("src.saver.streaming.scheduler_patch")
        val = getattr(mod, name, None)
        if val is not None:
            return val
        raise AttributeError(
            f"vLLM-dependent symbol {name!r} is not available "
            f"(vLLM may not be installed or CUDA is unavailable)"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_streaming_backend() -> None:
    """Register the CUSTOM attention backend + install scheduler patch.

    Must be called once before vLLM engine initialisation.
    Effects:
      1. Registers ``SAVERStreamingBackend`` at ``AttentionBackendEnum.CUSTOM``
      2. Patches ``KVCacheManager.allocate_slots`` to enforce GPU block cap
    """
    from src.saver.streaming.backend import SAVERStreamingBackend  # noqa: F401
    from src.saver.streaming.scheduler_patch import (
        install_streaming_scheduler_patch,
    )
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    register_backend(
        AttentionBackendEnum.CUSTOM,
        "src.saver.streaming.backend.SAVERStreamingBackend",
    )
    install_streaming_scheduler_patch()
