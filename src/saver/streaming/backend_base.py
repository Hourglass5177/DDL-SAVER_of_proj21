"""SAVER Active KV Streaming — non-vLLM-dependent core.

Contains config, per-request streaming state, CPU backing store, helpers,
and metrics — all without importing vLLM or CUDA.

Split from ``backend.py`` so tests can import these utilities without
triggering CUDA library load.
"""

from __future__ import annotations

import copy
import dataclasses
import threading

import torch


# ═══════════════════════════════════════════════════════════════════
# Module-level config
# ═══════════════════════════════════════════════════════════════════

@dataclasses.dataclass
class StreamingConfig:
    enable: bool = False
    """Master switch — streaming only activates when True."""
    max_gpu_blocks: int = 0
    """Experimental proactive cap.  Zero means production ``auto`` fallback."""


_CONFIG = StreamingConfig()
_CONFIG_LOCK = threading.Lock()


def set_config(enable: bool | None = None, max_gpu_blocks: int | None = None) -> None:
    with _CONFIG_LOCK:
        if enable is not None:
            _CONFIG.enable = enable
        if max_gpu_blocks is not None:
            _CONFIG.max_gpu_blocks = max_gpu_blocks


# Public alias for entrypoint scripts
set_streaming_config = set_config


def get_config() -> StreamingConfig:
    with _CONFIG_LOCK:
        return dataclasses.replace(_CONFIG)


get_streaming_config = get_config


# ═══════════════════════════════════════════════════════════════════
# Per-request streaming state (module-level, shared across layers)
# ═══════════════════════════════════════════════════════════════════

class RequestStreamingState:
    """Tracks streaming state for one request."""

    __slots__ = (
        "request_id", "is_streaming", "gpu_block_count",
        "physical_pool_blocks", "resident_block_ids",
        "resident_valid_tokens", "block_size", "overflow_start_position",
        "tokens_saved", "cpu_keys", "cpu_values",
    )

    def __init__(self, request_id: str) -> None:
        self.request_id: str = request_id
        self.is_streaming: bool = False
        self.gpu_block_count: int = 0
        self.physical_pool_blocks: int = 0
        self.resident_block_ids: tuple[int, ...] = ()
        self.resident_valid_tokens: int = 0
        self.block_size: int = 0
        self.overflow_start_position: int = 0
        self.tokens_saved: int = 0
        self.cpu_keys: dict[int, torch.Tensor] = {}
        self.cpu_values: dict[int, torch.Tensor] = {}


@dataclasses.dataclass(frozen=True)
class ResidentSnapshot:
    """Immutable GPU-resident KV state captured before native preemption."""

    actual_blocks: int
    physical_pool_blocks: int
    resident_block_ids: tuple[int, ...]
    resident_valid_tokens: int
    block_size: int
    overflow_start_position: int


_STATES: dict[str, RequestStreamingState] = {}
_STATES_LOCK = threading.Lock()
_ACTIVE_REQUEST_ID: str | None = None


def _state(request_id: str) -> RequestStreamingState:
    with _STATES_LOCK:
        s = _STATES.get(request_id)
        if s is None:
            s = RequestStreamingState(request_id)
            _STATES[request_id] = s
        return s


def mark_streaming(request_id: str, streaming: bool = True) -> None:
    _state(request_id).is_streaming = streaming


def set_block_count(request_id: str, n: int) -> None:
    _state(request_id).gpu_block_count = n


def set_resident_snapshot(
    request_id: str,
    *,
    physical_pool_blocks: int,
    resident_block_ids: tuple[int, ...],
    resident_valid_tokens: int,
    block_size: int,
    overflow_start_position: int,
) -> ResidentSnapshot:
    """Capture the resident KV boundary before vLLM can preempt the request."""
    ids = tuple(int(block_id) for block_id in resident_block_ids)
    actual_blocks = len(ids)
    block_size = max(0, int(block_size))
    valid_tokens = min(
        max(0, int(resident_valid_tokens)),
        actual_blocks * block_size,
    )
    overflow_start = max(0, int(overflow_start_position))

    with _STATES_LOCK:
        state = _STATES.get(request_id)
        if state is None:
            state = RequestStreamingState(request_id)
            _STATES[request_id] = state
        state.gpu_block_count = actual_blocks
        state.physical_pool_blocks = max(0, int(physical_pool_blocks))
        state.resident_block_ids = ids
        state.resident_valid_tokens = valid_tokens
        state.block_size = block_size
        state.overflow_start_position = overflow_start

    return ResidentSnapshot(
        actual_blocks=actual_blocks,
        physical_pool_blocks=max(0, int(physical_pool_blocks)),
        resident_block_ids=ids,
        resident_valid_tokens=valid_tokens,
        block_size=block_size,
        overflow_start_position=overflow_start,
    )


def get_resident_snapshot(
    request_id: str | None = None,
) -> ResidentSnapshot | None:
    """Return the active request's frozen resident state, if available."""
    with _STATES_LOCK:
        rid = request_id if request_id is not None else _ACTIVE_REQUEST_ID
        state = _STATES.get(rid) if rid is not None else None
        if state is None or state.block_size <= 0:
            return None
        return ResidentSnapshot(
            actual_blocks=state.gpu_block_count,
            physical_pool_blocks=state.physical_pool_blocks,
            resident_block_ids=state.resident_block_ids,
            resident_valid_tokens=state.resident_valid_tokens,
            block_size=state.block_size,
            overflow_start_position=state.overflow_start_position,
        )


def set_gpu_write_tokens(request_id: str, n: int) -> None:
    """Set how many tokens from the current scheduler step still go to GPU.

    The value is shared by all attention layers for the active request; it is
    deliberately not decremented by a layer because every layer sees the same
    token batch.
    """
    global _ACTIVE_REQUEST_ID
    s = _state(request_id)
    s.tokens_saved = max(0, int(n))
    with _STATES_LOCK:
        _ACTIVE_REQUEST_ID = request_id


def gpu_write_tokens() -> int:
    """Return the GPU-prefix length for the active streaming step."""
    with _STATES_LOCK:
        if _ACTIVE_REQUEST_ID is None:
            return 0
        s = _STATES.get(_ACTIVE_REQUEST_ID)
        return s.tokens_saved if s is not None else 0


def begin_request(request_id: str) -> bool:
    """Select a new single-request stream and discard stale request state.

    Returns True when the active request changed.  SAVER currently supports
    one active sequence, so retaining state from a completed warmup request is
    always incorrect.
    """
    global _ACTIVE_REQUEST_ID
    with _STATES_LOCK:
        changed = _ACTIVE_REQUEST_ID != request_id
        if changed:
            _STATES.clear()
            _ACTIVE_REQUEST_ID = request_id
            _STATES[request_id] = RequestStreamingState(request_id)
        return changed


def is_streaming(request_id: str | None = None) -> bool:
    """True if the given (or any) request is streaming."""
    with _STATES_LOCK:
        if request_id is not None:
            s = _STATES.get(request_id)
            return s is not None and s.is_streaming
        return any(s.is_streaming for s in _STATES.values())


def cleanup(request_id: str) -> None:
    global _ACTIVE_REQUEST_ID
    with _STATES_LOCK:
        _STATES.pop(request_id, None)
        if _ACTIVE_REQUEST_ID == request_id:
            _ACTIVE_REQUEST_ID = None


# ═══════════════════════════════════════════════════════════════════
# CPU backing store (simple append-only for PoC)
# ═══════════════════════════════════════════════════════════════════

_CPU_KEYS: list[torch.Tensor] = []
_CPU_VALUES: list[torch.Tensor] = []
_CPU_STORE_LOCK = threading.Lock()


def _streaming_cpu_store_append(key: torch.Tensor, value: torch.Tensor) -> None:
    with _CPU_STORE_LOCK:
        _CPU_KEYS.append(key)
        _CPU_VALUES.append(value)


def _get_block_size(kv_cache: torch.Tensor) -> int:
    if kv_cache is not None and kv_cache.ndim >= 3:
        return kv_cache.shape[2]
    return 16


def _cap_seq_lens(meta, max_tokens: int):
    """Return a shallow copy of metadata with seq_lens capped.

    Ensures the FA kernel never tries to read beyond the GPU persistent
    region's block table entries.
    """
    new = copy.copy(meta)
    if hasattr(new, "seq_lens") and new.seq_lens is not None:
        new.seq_lens = new.seq_lens.clone()
        # Cap at max_tokens (exclusive of current token if not in cache)
        new.seq_lens[:] = torch.clamp(new.seq_lens, max=max_tokens)
    if hasattr(new, "max_seq_len"):
        new.max_seq_len = min(new.max_seq_len, max_tokens)
    return new


# ═══════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════

_STREAMING_COUNTER = 0
_COUNTER_LOCK = threading.Lock()


def _increment_streaming_counter() -> None:
    global _STREAMING_COUNTER
    with _COUNTER_LOCK:
        _STREAMING_COUNTER += 1


def streaming_event_count() -> int:
    with _COUNTER_LOCK:
        return _STREAMING_COUNTER


def reset_metrics() -> None:
    global _STREAMING_COUNTER
    with _COUNTER_LOCK:
        _STREAMING_COUNTER = 0
    with _CPU_STORE_LOCK:
        _CPU_KEYS.clear()
        _CPU_VALUES.clear()
