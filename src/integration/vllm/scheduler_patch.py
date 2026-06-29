"""Scheduler monkey-patch for SAVER request gating.

vLLM V1 calls the KV connector *after* APC (Automatic Prefix Caching).
When both APC and the connector have the same prefix blocks, APC wins
and the connector returns 0 new tokens, eliminating any TTFT benefit.

This module swaps the evaluation order by patching
``KVCacheManager.get_computed_blocks`` so that when the connector
reports externally-available tokens for a request, APC is suppressed
for those tokens.

The patch is auto-installed when the module is imported — it patches
``Scheduler.__init__`` to register every new scheduler instance.
"""

from __future__ import annotations

import functools
import os
import threading
import weakref
from typing import Any

# Per-scheduler connector reference.  Uses weak references so that dead
# schedulers are automatically cleaned up and id() reuse cannot silently
# disable gating for later scheduler instances.
_registry: dict[int, weakref.ref] = {}
_lock = threading.Lock()
_initialised = False

# When set, SAVER is queried BEFORE vLLM APC.  This exercises the SAVER
# load path (CPU→GPU transfer) on every warm request instead of letting
# APC (GPU-internal copy) always win.  Only use for verification — the
# default APC-first strategy is faster and correct for competition.
_SAVER_LOAD_VERIFY = os.environ.get("SAVER_LOAD_VERIFY", "") == "1"


def _get_connector(scheduler_id: int) -> Any | None:
    """Thread-safe weak reference dereference with dead-entry cleanup."""
    with _lock:
        ref = _registry.get(scheduler_id)
        if ref is None:
            return None
        conn = ref()
        if conn is None:
            del _registry[scheduler_id]
        return conn


def _install_class_patch() -> None:
    """Patch ``Scheduler.__init__`` so every scheduler registers itself."""
    global _initialised
    if _initialised:
        return

    from vllm.v1.core.sched.scheduler import Scheduler

    _orig_init = Scheduler.__init__

    @functools.wraps(_orig_init)
    def _patched_init(self, *args: Any, **kwargs: Any) -> None:
        _orig_init(self, *args, **kwargs)
        # After initialisation the scheduler has ``self.kv_cache_manager``
        # and (optionally) ``self.connector``.  Install gating if this
        # scheduler was created with a SAVERConnector.
        _try_install_on_scheduler(self)

    Scheduler.__init__ = _patched_init  # type: ignore[assignment]
    _initialised = True


def _try_install_on_scheduler(scheduler: Any) -> bool:
    """Install connector-first gating on *scheduler* if eligible."""
    conn = getattr(scheduler, "connector", None)
    if conn is None:
        return False
    # Lazy import (connector.py also imports this module; the
    # SAVERConnector class is guaranteed to be available because
    # the scheduler is only created after connectors are loaded).
    try:
        from src.integration.vllm.connector import SAVERConnector  # noqa: F811
    except Exception:
        return False
    if not isinstance(conn, SAVERConnector):
        return False
    return _enable_gating(scheduler, conn)


def _enable_gating(scheduler: Any, connector: Any) -> bool:
    """Patch ``get_computed_blocks`` on the scheduler's KV cache manager."""
    scheduler_id = id(scheduler)
    with _lock:
        if scheduler_id in _registry:
            return False
        _registry[scheduler_id] = weakref.ref(connector)

    mgr = scheduler.kv_cache_manager
    original = mgr.get_computed_blocks  # type: ignore[attr-defined]

    @functools.wraps(original)
    def _patched_get_computed_blocks(
        request: Any,
    ) -> tuple[Any, int]:
        conn = _get_connector(id(scheduler))
        if conn is not None and request.num_computed_tokens == 0:
            if _SAVER_LOAD_VERIFY:
                # ── Verification mode: SAVER first ──
                # When SAVER_LOAD_VERIFY=1, query SAVER BEFORE APC so the
                # SAVER load path (CPU→GPU transfer, MLT H2D kernel) is
                # exercised on every request that has CPU-side blocks.
                # APC serves as fallback when SAVER has nothing.
                try:
                    ext_tokens, _ = conn.get_num_new_matched_tokens(request, 0)
                    if ext_tokens and ext_tokens > 0:
                        return (mgr.empty_kv_cache_blocks, 0)
                except Exception:
                    pass
                return original(request)

            # ── Production mode: APC first ──
            # APC uses GPU-internal copies and is always faster than
            # SAVER's CPU-to-GPU transfer path.
            apc_result = original(request)
            apc_blocks, apc_tokens = apc_result
            if apc_tokens > 0:
                return apc_result
            # APC has nothing — fall back to SAVER.
            try:
                ext_tokens, _ = conn.get_num_new_matched_tokens(request, 0)
                if ext_tokens and ext_tokens > 0:
                    # SAVER has external blocks — suppress APC so these
                    # tokens are treated as externally-loaded (reducing
                    # local prefill computation).
                    return (mgr.empty_kv_cache_blocks, 0)
            except Exception:
                pass  # fall through to original
            return apc_result
        return original(request)

    mgr.get_computed_blocks = _patched_get_computed_blocks  # type: ignore[attr-defined]
    return True


# Auto-install the class-level patch on import.
try:
    _install_class_patch()
except Exception:
    # vLLM not available (e.g. in test/stub environments).  The patch
    # is a no-op when the scheduler class cannot be imported.
    pass
