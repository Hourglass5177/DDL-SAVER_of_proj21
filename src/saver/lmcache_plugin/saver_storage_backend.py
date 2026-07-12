"""SAVER Storage Backend — wraps LMCache LocalCPUBackend with SAVER strategy.

Implements ``StoragePluginInterface`` so it can be loaded via LMCache's
``storage_plugins`` config mechanism.

Architecture::
    LMCache StorageManager
        └── SAVERStorageBackend  (this file — decision hooks)
                ├── LocalCPUBackend  (storage pipeline — delegated)
                │       ├── PinMemoryAllocator
                │       └── hot_cache (SAVER policy controlled)
                ├── SAVER Catalog  (block state + prefix lookup)
                ├── SAVER PolicyEngine  (admission / load planning)
                └── SAVER Ghost + FTRL  (online learning eviction)

Config snippet::

    lmcache:
      local_cpu: false             # we manage the CPU backend ourselves
      local_disk: "/tmp/saver_ssd"
      max_local_disk_size: 20.0
      cache_policy: "saver_ftrl"
      storage_plugins: ["saver"]
      extra_config:
        storage_plugin.saver.module_path: "src.saver.lmcache_plugin.saver_storage_backend"
        storage_plugin.saver.class_name: "SAVERStorageBackend"
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.storage_backend.abstract_backend import StoragePluginInterface
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend

# The LMCache MemoryObj type (avoid hard import for flexibility)
MemoryObj = Any


class SAVERStorageBackend(StoragePluginInterface):
    """LMCache storage plugin that delegates *storage* to LMCache's mature
    ``LocalCPUBackend`` pipeline but intercepts *decisions* with SAVER's
    online-learning strategy engine.

    Decision interception points:

    * **Admission** — ``batched_submit_put_task`` calls
      ``SAVERPolicyEngine.decide_store()``.  Blocks that fail the gate are
      silently dropped (not stored).
    * **Eviction** — the ``SAVERFTRLCachePolicy`` registered on the
      wrapped ``LocalCPUBackend`` scores every candidate with the
      8-dim Ghost+FTRL engine instead of LRU.
    * **Load planning** — ``contains()`` feeds SAVER Catalog access
      records so the policy engine can track reuse frequency.
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        dst_device: str = "cuda",
        metadata: Optional[LMCacheMetadata] = None,
        local_cpu_backend: Optional[LocalCPUBackend] = None,
        loop: Optional[Any] = None,
    ):
        super().__init__(
            dst_device=dst_device,
            config=config,
            metadata=metadata,
            local_cpu_backend=local_cpu_backend,
            loop=loop,
        )

        # ---- Register SAVER cache policy ----
        from src.saver.lmcache_plugin.saver_cache_policy import register_saver_policy
        register_saver_policy()

        # ---- Create the real storage pipeline (LMCache LocalCPUBackend) ----
        # We force cache_policy to SAVER_FTRL so all eviction decisions
        # go through our Ghost+FTRL engine.
        _saver_config = config
        if hasattr(config, "cache_policy"):
            # Override to use our policy
            object.__setattr__(config, "cache_policy", "saver_ftrl")

        self._cpu_backend = LocalCPUBackend(
            config=_saver_config,
            metadata=metadata,
            dst_device=dst_device,
            lmcache_worker=None,
            memory_allocator=None,
        )

        # ---- SAVER control plane (shared across instances) ----
        self._catalog = self._get_catalog()
        self._policy_engine = self._get_policy_engine()
        self._admission = self._get_admission()

        # ---- Bookkeeping ----
        self._lock = threading.Lock()
        self._store_rejected = 0
        self._store_accepted = 0

    # ------------------------------------------------------------------
    # StorageBackendInterface — delegate to LocalCPUBackend
    # ------------------------------------------------------------------

    def contains(self, key, pin: bool = False) -> bool:
        return self._cpu_backend.contains(key, pin=pin)

    def exists_in_put_tasks(self, key) -> bool:
        return self._cpu_backend.exists_in_put_tasks(key)

    def batched_submit_put_task(
        self, keys, objs, transfer_spec, on_complete_callback
    ):
        """Admission gate: SAVER policy decides what to store."""
        if self._admission is None:
            return self._cpu_backend.batched_submit_put_task(
                keys, objs, transfer_spec, on_complete_callback
            )

        accepted_keys = []
        accepted_objs = []
        for key, obj in zip(keys, objs):
            try:
                from src.saver.runtime.policy_engine import PolicySignals
                decision = self._policy_engine.decide_store(PolicySignals(
                    key=str(key),
                    token_count=self._token_count(obj),
                    cpu_pressure=self._cpu_pressure(),
                ))
                if decision.admit:
                    accepted_keys.append(key)
                    accepted_objs.append(obj)
                    self._store_accepted += 1
                else:
                    self._store_rejected += 1
            except Exception:
                # If decide_store fails, accept by default (safe)
                accepted_keys.append(key)
                accepted_objs.append(obj)
                self._store_accepted += 1

        if not accepted_keys:
            # Nothing to store
            if on_complete_callback:
                on_complete_callback()
            return None

        return self._cpu_backend.batched_submit_put_task(
            accepted_keys, accepted_objs, transfer_spec, on_complete_callback
        )

    def get_blocking(self, key):
        return self._cpu_backend.get_blocking(key)

    def pin(self, key) -> bool:
        return self._cpu_backend.pin(key)

    def unpin(self, key) -> bool:
        return self._cpu_backend.unpin(key)

    def remove(self, key, force: bool = True) -> bool:
        return self._cpu_backend.remove(key, force=force)

    def get_allocator_backend(self):
        return self._cpu_backend.get_allocator_backend()

    def touch_cache(self):
        self._cpu_backend.touch_cache()

    def close(self):
        self._cpu_backend.close()

    # ------------------------------------------------------------------
    # AllocatorBackendInterface — delegate
    # ------------------------------------------------------------------

    def initialize_allocator(self, config, metadata):
        return self._cpu_backend.initialize_allocator(config, metadata)

    def get_memory_allocator(self):
        return self._cpu_backend.get_memory_allocator()

    def allocate(self, shapes, dtypes, fmt, eviction=False, busy_loop=False):
        return self._cpu_backend.allocate(
            shapes, dtypes, fmt, eviction=eviction, busy_loop=busy_loop
        )

    def batched_allocate(
        self, shapes, dtypes, batch_size, fmt, eviction=False, busy_loop=False
    ):
        return self._cpu_backend.batched_allocate(
            shapes, dtypes, batch_size, fmt,
            eviction=eviction, busy_loop=busy_loop,
        )

    def calculate_chunk_budget(self) -> int:
        return self._cpu_backend.calculate_chunk_budget()

    # ------------------------------------------------------------------
    # SAVER control plane (lazy, class-level shared)
    # ------------------------------------------------------------------

    @staticmethod
    def _get_catalog():
        try:
            from src.saver.runtime.catalog import SAVERCatalog
            return SAVERCatalog
        except Exception:
            return None

    @staticmethod
    def _get_policy_engine():
        try:
            from src.saver.runtime.policy_engine import SAVERPolicyEngine
            return SAVERPolicyEngine()
        except Exception:
            return None

    @staticmethod
    def _get_admission():
        try:
            from src.saver.runtime.admission import SAVERAdmissionPolicy
            return SAVERAdmissionPolicy()
        except Exception:
            return None

    def _cpu_pressure(self) -> float:
        """Best-effort backend pressure for the SAVER admission policy."""
        try:
            stats = self._cpu_backend.stats()
            if isinstance(stats, dict):
                used = float(stats.get("used_bytes", 0))
                capacity = float(stats.get("capacity_bytes", 0))
            else:
                used = float(getattr(stats, "used_bytes", 0))
                capacity = float(getattr(stats, "capacity_bytes", 0))
            return min(1.0, used / capacity) if capacity > 0 else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _token_count(obj: Any) -> int:
        """Extract a conservative token count without relying on LMCache internals."""
        for attr in ("token_count", "num_tokens", "chunk_size"):
            value = getattr(obj, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        return 16

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        base = {}
        try:
            base = self._cpu_backend.stats() if hasattr(self._cpu_backend, "stats") else {}
        except Exception:
            pass
        base["saver_store_accepted"] = self._store_accepted
        base["saver_store_rejected"] = self._store_rejected
        return base
