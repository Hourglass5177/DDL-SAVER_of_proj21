"""Auto-imported by Python at startup.

Handles cross-process registration for SAVER components.
vLLM V1 engine core runs in a ``spawn`` subprocess that does NOT inherit
module-level ``register_backend()`` calls from the parent.  ``sitecustomize.py``
runs at Python startup in EVERY process, so it's the right place to set up a
hook that registers the backend when the env var is active.

Usage::

    # Minimal — just override the attention backend (streaming disabled)
    PROJ21_PRELOAD_STREAMING_BACKEND=1 python ...

    # Full — streaming enabled with overflow buffers
    PROJ21_PRELOAD_STREAMING_BACKEND=1 \\
        PROJ21_STREAMING_ENABLE=1 \\
        PROJ21_STREAMING_MAX_BLOCKS=auto \\
        PROJ21_OVERFLOW_LAYERS=24 \\
        PROJ21_OVERFLOW_TOKENS=4096 \\
        PROJ21_OVERFLOW_KV_HEADS=2 \\
        PROJ21_OVERFLOW_HEAD_SIZE=64 \\
        python ...

The hook is always installed but only activates when the env var is set
at the moment vLLM is first imported.  This lets different worker processes
in the same test suite make different choices.
"""

import builtins as _builtins
import os as _os
import sys as _sys
import traceback as _traceback

# ── Streaming backend registration hook ─────────────────────────────────────
# Installed unconditionally but only fires when the env var is set.

_orig_import = _builtins.__import__
_registered: list[bool] = [False]
_undersized_kv_patched: list[bool] = [False]

# Re-entrancy guard — _register_saver_backend triggers further "vllm"
# sub-imports, which would re-fire the hook and cause infinite recursion
# if we only checked _registered[0].
_in_register: list[bool] = [False]

# Cache env-var config so we read them once per process.
_ENABLE = None
_MAX_BLOCKS = None
_OVERFLOW_TOKENS = None
_OVERFLOW_KV_HEADS = None
_OVERFLOW_HEAD_SIZE = None


def _maybe_patch_undersized_kv_validation():
    """Allow a deliberately tiny physical KV pool for extreme validation.

    vLLM normally requires its KV pool to fit one ``max_model_len`` request.
    Active KV Streaming needs an explicit test-only escape hatch to exercise
    the real ``allocate_slots() -> None`` fallback with a single request.
    """
    if _undersized_kv_patched[0]:
        return
    if _os.environ.get("PROJ21_STREAMING_TEST_UNDERSIZED_KV") != "1":
        return
    module = _sys.modules.get("vllm.v1.core.kv_cache_utils")
    if module is None or not hasattr(module, "_check_enough_kv_cache_memory"):
        return

    original = module._check_enough_kv_cache_memory

    def allow_undersized_pool(
        available_memory,
        get_needed_memory,
        max_model_len,
        estimate_max_model_len,
    ):
        try:
            return original(
                available_memory,
                get_needed_memory,
                max_model_len,
                estimate_max_model_len,
            )
        except ValueError as exc:
            if (
                available_memory > 0
                and "To serve at least one request" in str(exc)
            ):
                print(
                    "[SAVER TEST ONLY] allowing undersized vLLM KV pool; "
                    "Active KV Streaming must handle allocation failure.",
                    file=_sys.stderr,
                    flush=True,
                )
                return None
            raise

    module._check_enough_kv_cache_memory = allow_undersized_pool
    _undersized_kv_patched[0] = True


def _read_streaming_config():
    """Read streaming config from env vars (cached per process)."""
    global _ENABLE, _MAX_BLOCKS, _OVERFLOW_TOKENS, _OVERFLOW_KV_HEADS, _OVERFLOW_HEAD_SIZE
    if _ENABLE is not None:
        return
    _ENABLE = _os.environ.get("PROJ21_STREAMING_ENABLE", "0") == "1"
    raw_max_blocks = _os.environ.get(
        "PROJ21_STREAMING_MAX_BLOCKS", "auto"
    ).strip().lower()
    _MAX_BLOCKS = 0 if raw_max_blocks == "auto" else int(raw_max_blocks)
    _OVERFLOW_TOKENS = int(_os.environ.get("PROJ21_OVERFLOW_TOKENS", "4096"))
    _OVERFLOW_KV_HEADS = int(_os.environ.get("PROJ21_OVERFLOW_KV_HEADS", "2"))
    _OVERFLOW_HEAD_SIZE = int(_os.environ.get("PROJ21_OVERFLOW_HEAD_SIZE", "64"))


def _register_saver_backend():
    """Register SAVER streaming backend and apply config from env vars."""
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        "src.saver.streaming.backend.SAVERStreamingBackend",
    )
    marker = _os.environ.get("SAVER_BACKEND_MARKER_FILE")
    if marker:
        _os.makedirs(_os.path.dirname(marker), exist_ok=True)
        with open(marker, "a") as f:
            f.write(f"registered pid={_os.getpid()}\n")

    # Apply lightweight config here.  Importing the full backend while vLLM
    # itself is still initialising creates circular imports; the backend
    # lazily creates overflow buffers when its first layer is constructed.
    from src.saver.streaming.backend_base import set_config
    _read_streaming_config()
    set_config(enable=_ENABLE, max_gpu_blocks=_MAX_BLOCKS)


def _saver_import_hook(name, *args, **kwargs):
    """Register SAVER backend on first vLLM import if env var is set.

    Re-entrancy guard: ``_in_register`` prevents infinite recursion when
    ``_register_saver_backend()`` triggers further ``vllm.*`` sub-imports.
    """
    mod = _orig_import(name, *args, **kwargs)
    _maybe_patch_undersized_kv_validation()
    # Do not register merely because an arbitrary vLLM module has started
    # importing: registry.py itself imports vllm.logger, and registering at
    # that point sees a partially initialised package.  Wait until the
    # registry module has completed and exposes register_backend.
    registry = _sys.modules.get(
        "vllm.v1.attention.backends.registry"
    )
    registry_ready = (
        registry is not None
        and hasattr(registry, "register_backend")
        and hasattr(registry, "AttentionBackendEnum")
    )
    if not _registered[0] and not _in_register[0] and registry_ready:
        if _os.environ.get("PROJ21_PRELOAD_STREAMING_BACKEND") == "1":
            _in_register[0] = True
            try:
                _register_saver_backend()
                _registered[0] = True
            except Exception:
                # Registration failures must be visible; silently falling
                # back to native attention invalidates benchmark results.
                _traceback.print_exc()
            finally:
                _in_register[0] = False
    return mod


_builtins.__import__ = _saver_import_hook

# Preserve the pre-existing offload-spec preload path.  Streaming registration
# is opt-in and must not disable the repository's original startup behavior.
if _os.environ.get("PROJ21_PRELOAD_OFFLOAD_SPEC") == "1":
    import src.runtime.proj21_offload_spec  # noqa: F401
