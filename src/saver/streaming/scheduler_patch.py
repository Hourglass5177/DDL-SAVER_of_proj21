"""Scheduler patch for Active KV Streaming — intercept native preemption.

How it works
------------
In production ``auto`` mode, the patch calls the original
``KVCacheManager.allocate_slots()`` first.  Only when it returns ``None``
(allocation failure — native scheduling would preempt a request) does SAVER:

1. Snapshot the request's still-resident block IDs and valid-token boundary.
2. Mark the request as streaming.
3. Return ``empty_kv_cache_blocks`` instead of ``None``.

The scheduler interprets this as "allocation succeeded with zero new blocks".
The request continues in the running queue without preemption.

A positive ``max_gpu_blocks`` retains the old proactive cap strictly as an
experimental mode.  It is not the production trigger.

Downstream effects
------------------
* ``block_table`` stays at its current size — no new GPU blocks are added.
* ``slot_mapping`` is computed from the static block_table.  Positions beyond
  the capped range produce stale slot IDs — this is harmless because our
  custom ``do_kv_cache_update`` skips the GPU write for streaming requests.
* ``append_block_ids`` in the model runner receives empty new block lists
  and becomes a no-op.

Installation
------------
Call ``install_streaming_scheduler_patch()`` once before engine init.
Already called by ``register_streaming_backend()``.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from typing import Any

from vllm.v1.core.kv_cache_manager import KVCacheManager

from src.saver.streaming.backend_base import (
    begin_request,
    get_config,
    is_streaming,
    mark_streaming,
    set_gpu_write_tokens,
    set_resident_snapshot,
)

logger = logging.getLogger(__name__)

# Patch state
_installed = False
_install_lock = threading.Lock()
_audited_declines: set[str] = set()


def _audit(message: str) -> None:
    """Append scheduler decisions to the benchmark marker when requested."""
    path = os.environ.get("SAVER_BACKEND_MARKER_FILE")
    if not path:
        return
    try:
        with open(path, "a") as marker:
            marker.write(f"scheduler {message}\n")
    except OSError:
        pass


def _gpu_prefix_for_step(
    computed_tokens: int,
    num_new_tokens: int,
    num_lookahead_tokens: int,
    max_gpu_blocks: int,
    block_size: int,
) -> tuple[bool, int]:
    """Return ``(crosses_cap, new-token GPU prefix length)``."""
    capacity = max_gpu_blocks * block_size
    projected = computed_tokens + num_new_tokens + num_lookahead_tokens
    return projected > capacity, min(
        num_new_tokens, max(0, capacity - computed_tokens),
    )


def _capture_resident_snapshot(
    manager: Any,
    request: Any,
    resident_valid_tokens: int,
):
    """Snapshot blocks immediately after allocation failure, before free."""
    block_groups = manager.get_block_ids(request.request_id)
    block_ids = tuple(block_groups[0]) if block_groups else ()
    block_size = int(getattr(manager, "block_size", 16))
    kv_config = getattr(manager, "kv_cache_config", None)
    physical_blocks = int(getattr(kv_config, "num_blocks", 0) or 0)
    snapshot = set_resident_snapshot(
        request.request_id,
        physical_pool_blocks=physical_blocks,
        resident_block_ids=block_ids,
        resident_valid_tokens=resident_valid_tokens,
        block_size=block_size,
        overflow_start_position=resident_valid_tokens,
    )
    logger.info(
        "SAVER resident snapshot: request=%s physical_pool=%d "
        "actual=%d valid_tokens=%d block_size=%d overflow_start=%d",
        request.request_id,
        snapshot.physical_pool_blocks,
        snapshot.actual_blocks,
        snapshot.resident_valid_tokens,
        snapshot.block_size,
        snapshot.overflow_start_position,
    )
    _audit(
        f"snapshot request={request.request_id} "
        f"physical={snapshot.physical_pool_blocks} "
        f"actual={snapshot.actual_blocks} "
        f"valid={snapshot.resident_valid_tokens} "
        f"block_size={snapshot.block_size} "
        f"overflow_start={snapshot.overflow_start_position}"
    )
    return snapshot


def _has_single_resident_request(manager: Any, request_id: str) -> bool:
    """Production streaming currently supports one resident request."""
    request_ids: set[str] = set()
    coordinator = getattr(manager, "coordinator", None)
    for single_manager in getattr(
        coordinator, "single_type_managers", ()
    ):
        request_ids.update(single_manager.req_to_blocks)
    return not request_ids or request_ids == {request_id}


def install_streaming_scheduler_patch() -> bool:
    """Patch ``KVCacheManager.allocate_slots`` to support streaming mode.

    Returns True if the patch was applied, False if it was already installed.
    """
    global _installed
    with _install_lock:
        if _installed:
            return False
        _patch_allocate_slots()
        _installed = True
        _audit("patch_installed")
        logger.info("Streaming scheduler patch installed on KVCacheManager.allocate_slots")
        return True


def _make_allocate_slots_wrapper(original):
    """Build the wrapper separately so failure ordering can be unit-tested."""
    @functools.wraps(original)
    def patched_allocate_slots(
        self,
        request: Any,
        num_new_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        config = get_config()
        request_id = request.request_id

        # Once the request is streaming, never ask native allocation again:
        # doing so could mutate or free the resident set before we consume it.
        if config.enable and is_streaming(request_id):
            set_gpu_write_tokens(request_id, 0)
            return self.empty_kv_cache_blocks

        experimental_resident_tokens: int | None = None
        experimental_gpu_prefix = 0

        # Experimental mode only: proactively cap GPU blocks.
        if config.enable and config.max_gpu_blocks > 0:
            try:
                # Block size from the KVCacheManager (typically 16).
                bs = getattr(self, 'block_size', 16)
                num_new_computed = (
                    args[0] if args else kwargs.get(
                        "num_new_computed_tokens", 0
                    )
                )
                num_external = kwargs.get(
                    "num_external_computed_tokens", 0
                )
                num_lookahead = (
                    args[2] if len(args) > 2
                    else kwargs.get("num_lookahead_tokens", 0)
                )
                if len(args) > 3:
                    num_external = args[3]
                computed = (
                    int(getattr(request, "num_computed_tokens", 0))
                    + int(num_new_computed)
                    + int(num_external)
                )
                crosses_cap, gpu_prefix_tokens = _gpu_prefix_for_step(
                    computed,
                    num_new_tokens,
                    int(num_lookahead),
                    config.max_gpu_blocks,
                    bs,
                )

                if crosses_cap:
                    if gpu_prefix_tokens <= 0:
                        if begin_request(request_id):
                            from src.saver.streaming.backend import (
                                reset_overflow_buffers,
                            )
                            reset_overflow_buffers()
                        snapshot = _capture_resident_snapshot(
                            self, request, computed,
                        )
                        if snapshot.actual_blocks <= 0:
                            return None
                        mark_streaming(request_id)
                        set_gpu_write_tokens(request_id, 0)
                        logger.info(
                            "Request %s entered experimental capped STREAMING "
                            "(limit=%d blocks, actual=%d)",
                            request_id, config.max_gpu_blocks,
                            snapshot.actual_blocks,
                        )
                        return self.empty_kv_cache_blocks
                    else:
                        # Partial allocation: limit num_new_tokens so the
                        # original allocates exactly up to the cap.  The
                        # remaining tokens will trigger streaming on the
                        # next call (current == max_gpu_blocks).
                        num_new_tokens = gpu_prefix_tokens
                        experimental_gpu_prefix = gpu_prefix_tokens
                        experimental_resident_tokens = (
                            computed + gpu_prefix_tokens
                        )
                else:
                    set_gpu_write_tokens(request_id, num_new_tokens)
            except Exception:
                logger.exception(
                    "Failed to enforce streaming block cap for request %s",
                    request_id,
                )
                raise

        # Production auto mode always reaches the original allocator first.
        result = original(self, request, num_new_tokens, *args, **kwargs)

        # Experimental partial-boundary allocation succeeded.  Freeze the
        # post-allocation resident set; this step's prefix will be written to it
        # before attention runs.
        if result is not None:
            if experimental_resident_tokens is not None:
                if begin_request(request_id):
                    from src.saver.streaming.backend import reset_overflow_buffers
                    reset_overflow_buffers()
                _capture_resident_snapshot(
                    self, request, experimental_resident_tokens,
                )
                mark_streaming(request_id)
                set_gpu_write_tokens(
                    request_id, experimental_gpu_prefix,
                )
            return result

        # Native allocation failed.  Returning None would make Scheduler call
        # _preempt_request(), which immediately frees these blocks.  Snapshot
        # and take over before returning to Scheduler.
        if not config.enable:
            _audit(f"allocation_none request={request_id} enabled=0")
            return None  # normal preemption

        # Exact streaming currently supports one request and decode Tq=1.
        # If either condition is false, preserve native preemption semantics.
        resident_valid_tokens = int(
            getattr(request, "num_computed_tokens", 0)
        )
        single_request = _has_single_resident_request(self, request_id)
        if (
            num_new_tokens != 1
            or resident_valid_tokens <= 0
            or not single_request
        ):
            if request_id not in _audited_declines:
                _audited_declines.add(request_id)
                _audit(
                    f"allocation_none request={request_id} "
                    f"new_tokens={num_new_tokens} "
                    f"valid={resident_valid_tokens} "
                    f"single={int(single_request)}"
                )
                logger.warning(
                    "SAVER declined allocation fallback: request=%s "
                    "new_tokens=%d resident_valid_tokens=%d "
                    "single_request=%s",
                    request_id, num_new_tokens, resident_valid_tokens,
                    single_request,
                )
                _audit(f"fallback_declined request={request_id}")
            return None

        _audit(
            f"allocation_none request={request_id} "
            f"new_tokens={num_new_tokens} "
            f"valid={resident_valid_tokens} single=1"
        )
        if begin_request(request_id):
            from src.saver.streaming.backend import reset_overflow_buffers
            reset_overflow_buffers()
        snapshot = _capture_resident_snapshot(
            self, request, resident_valid_tokens,
        )
        if snapshot.actual_blocks <= 0 or snapshot.resident_valid_tokens <= 0:
            logger.warning(
                "SAVER declined allocation fallback without resident KV: %s",
                request_id,
            )
            return None

        mark_streaming(request_id)
        set_gpu_write_tokens(request_id, 0)
        _audit(f"fallback_accepted request={request_id}")
        logger.info(
            "Request %s entered STREAMING after native allocation failure",
            request_id,
        )

        return self.empty_kv_cache_blocks

    return patched_allocate_slots


def _patch_allocate_slots() -> None:
    """Replace ``allocate_slots`` with a streaming-aware version."""
    original = KVCacheManager.allocate_slots
    patched_allocate_slots = _make_allocate_slots_wrapper(original)
    KVCacheManager.allocate_slots = patched_allocate_slots


# ═══════════════════════════════════════════════════════════════════
# Streaming gate — convenience wrapper for entrypoints
# ═══════════════════════════════════════════════════════════════════

class StreamingGate:
    """Context manager that installs/removes the streaming patch.

    Usage::

        with StreamingGate(max_gpu_blocks=128) as gate:
            # vLLM engine runs here
            # Requests beyond 128 GPU blocks enter streaming mode
            pass

    ``gate.installed`` is True once entered.
    """

    def __init__(
        self,
        enable: bool = True,
        max_gpu_blocks: int = 0,
    ):
        self.enable = enable
        self.max_gpu_blocks = max_gpu_blocks
        self.installed = False

    def __enter__(self) -> StreamingGate:
        from src.saver.streaming.backend_base import set_config
        set_config(enable=self.enable, max_gpu_blocks=self.max_gpu_blocks)
        install_streaming_scheduler_patch()
        self.installed = True
        return self

    def __exit__(self, *exc_info: Any) -> None:
        pass
