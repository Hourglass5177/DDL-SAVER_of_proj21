"""vLLM KV connector — SAVER three-tier storage system.

Plugs into vLLM V1 via KVConnectorBase_V1 (out-of-tree, zero source modification).
Observes GPU block lifecycle, manages CPU/SSD storage, content-hash prefix tracking.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import os
import threading
import time
from typing import Any, Optional

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole,
)
from vllm.logger import init_logger

from src.saver.storage.cpu_tier import CpuTier
from src.saver.storage.ssd_tier import SsdTier
from src.saver.storage.gpu_tier import GpuTier
from src.saver.storage.base import Tier
from src.saver.storage.tiered_manager import TieredStorageManager
from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.coordinator import SAVERCoordinator
from src.saver.runtime import SAVERRuntime
from src.saver.runtime.catalog import SAVERObjectState
from src.integration.vllm.block_planner import (
    BlockGeometry,
    BlockKey,
    StoreCursor,
    block_ids_to_block_keys,
    block_keys_for_request,
    flatten_block_ids,
    pending_load_plan,
    pending_store_plan,
)
from src.integration.vllm.payload_store import FilePayloadStore
from src.integration.vllm.async_saver import AsyncSaver

# Auto-install scheduler gating (connector-first APC suppression).
# Safe to import at module level — it only patches Scheduler.__init__
# and activates when a SAVERConnector is detected.
import src.integration.vllm.scheduler_patch  # noqa: F401

logger = init_logger(__name__)


def _compute_cpu_pressure(payload_store: Any, fallback_cpu_tier: Any = None) -> float:
    """Compute CPU payload store pressure as fraction of capacity used.

    Uses the same two-path pattern as ``_maybe_demote_to_ssd``:
    1. CpuTensorPayloadStore (v2) — has a ``stats()`` classmethod.
    2. FilePayloadStore (v1) — falls back to TieredStorageManager CPU tier.
    Returns 0.0 when neither path has capacity tracking.
    """
    try:
        if hasattr(type(payload_store), 'stats'):
            payload_stats = type(payload_store).stats()
            cpu_used = payload_stats.get("used_bytes", 0)
            cpu_cap = payload_stats.get("capacity_bytes", 1)
            if cpu_cap > 0:
                return min(1.0, cpu_used / cpu_cap)
        if fallback_cpu_tier is not None:
            cpu_stats = fallback_cpu_tier.get_stats()
            if cpu_stats.capacity_bytes > 0:
                return min(1.0, cpu_stats.used_bytes / cpu_stats.capacity_bytes)
        return 0.0
    except Exception:
        return 0.0


@dataclass
class SAVERRequestMeta:
    req_id: str
    block_ids: list[int]
    storage_keys: list[str]
    is_store: bool
    num_external_tokens: int = 0


@dataclass
class SAVERConnectorMetadata(KVConnectorMetadata):
    requests: list[SAVERRequestMeta] = field(default_factory=list)


class SAVERConnector(KVConnectorBase_V1):
    """SAVER three-tier KV cache connector with block lifecycle tracking."""

    def __init__(self, vllm_config: Any, role: KVConnectorRole,
                 kv_cache_config: Optional[Any] = None):
        extra: dict = {}
        if (hasattr(vllm_config, 'kv_transfer_config')
                and vllm_config.kv_transfer_config is not None):
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        multiprocessing_mode = os.environ.get(
            "VLLM_ENABLE_V1_MULTIPROCESSING", "1"
        ).strip().lower()
        if multiprocessing_mode not in {"0", "false", "no", "off"}:
            raise RuntimeError(
                "SAVERConnector requires VLLM_ENABLE_V1_MULTIPROCESSING=0: "
                "its catalog and in-memory payload store are process-local."
            )
        try:
            super().__init__(vllm_config, role, kv_cache_config)
        except (TypeError, ValueError, AttributeError):
            logger.debug("super().__init__ failed — using manual init", exc_info=True)
            self._connector_metadata = None
            self._vllm_config = vllm_config
            self._kv_cache_config = kv_cache_config
            self._role = role

        cpu_bytes = int(extra.get("cpu_capacity_bytes", 256 * 1024 * 1024))
        ssd_bytes = int(extra.get("ssd_capacity_bytes", 1024 * 1024 * 1024))
        enable_ssd = bool(extra.get("enable_ssd", True))
        ssd_data_path = str(extra.get("ssd_data_path", "tmp/saver_ssd/data.bin"))
        ssd_index_path = str(extra.get("ssd_index_path", "tmp/saver_ssd/index.json"))

        self._gpu_tier = GpuTier()
        self._cpu_tier = CpuTier(cpu_bytes)
        self._ssd_tier = (SsdTier(ssd_bytes, ssd_data_path, ssd_index_path)
                          if enable_ssd else None)
        self._storage = TieredStorageManager(self._gpu_tier, self._cpu_tier, self._ssd_tier)
        # ── Strategy engine parameters (all configurable, no hardcoding) ──
        eviction_kwargs = {
            "sample_size": int(extra.get("eviction_sample_size", 64)),
            "update_interval": int(extra.get("eviction_update_interval", 5)),
            "cold_start_steps": int(extra.get("eviction_cold_start_steps", 100)),
            "exploration_rate": float(extra.get("eviction_exploration_rate", 0.15)),
            "ftrl_eta": float(extra.get("ftrl_eta", 0.10)),
            "ftrl_num_groups": int(extra.get("ftrl_num_groups", 3)),
            "ghost_max_registry": int(extra.get("ghost_max_registry", 512)),
            "ghost_blame_top_k": int(extra.get("ghost_blame_top_k", 3)),
        }
        # Compute GPU utilization early for coordinator (used by LRU fallback).
        _gpu_util = float(getattr(vllm_config, 'gpu_memory_utilization', 0.45))
        coordinator_kwargs = {
            "cpu_pressure_blocks": int(extra.get("cpu_pressure_blocks", 10)),
            "force_eviction_interval": int(extra.get("force_eviction_interval", 0)),
            "force_eviction_ratio": float(extra.get("force_eviction_ratio", 0.50)),
            "protection_steps": int(extra.get("protection_steps", 1)),
            "gpu_memory_utilization": _gpu_util,
        }
        # Allow per-model CPU pressure override: larger models need higher threshold
        if extra.get("cpu_pressure_blocks_auto"):
            model_params_mib = int(extra.get("model_params_mib", 3500))
            scale = max(1.0, model_params_mib / 3500.0)
            coordinator_kwargs["cpu_pressure_blocks"] = max(10, int(10 * scale))

        self._eviction = SAVEREvictionEngine(**eviction_kwargs)
        self._coordinator = SAVERCoordinator(self._eviction, **coordinator_kwargs)

        # ── Ablation controls (triggers that don't need _runtime) ──
        # no_ghost_ftrl: disable Ghost+FTRL online learning
        if extra.get("no_ghost_ftrl"):
            self._eviction.ghosts.clear()
            self._eviction.exploration_rate = 0.0
            self._eviction.disable_ftrl_updates()
        # no_force_eviction: disable periodic forced eviction
        if extra.get("no_force_eviction"):
            self._coordinator._force_eviction_interval = 1_000_000

        # Store gpu_memory_utilization for admission pressure signal
        self._gpu_memory_utilization = float(
            getattr(vllm_config, 'gpu_memory_utilization', 0.45)
        )

        self._step_count = 0
        self._geometry = BlockGeometry(
            model_id=str(extra.get("model_id", self._infer_model_id(vllm_config))),
            tokenizer_hash=str(extra.get("tokenizer_hash", "unknown")),
            block_size=int(extra.get("block_size", 16)),
            dtype=str(extra.get("dtype", "unknown")),
        )
        self._request_keys: dict[str, tuple[BlockKey, ...]] = {}
        self._request_block_ids: dict[str, tuple[int, ...]] = {}
        self._request_block_id_to_key: dict[str, dict[int, BlockKey]] = {}
        self._store_cursors: dict[str, StoreCursor] = {}
        # A key enters this set only after every KV layer has persisted.
        # It gates warm-request save skipping, so treating a first-layer write
        # as a complete block would make all following layers disappear.
        self._stored_block_keys: set[str] = set()
        self._pending_loads: dict[str, SAVERRequestMeta] = {}
        self._kv_caches: dict[str, torch.Tensor] = {}
        self._payload_store = FilePayloadStore(
            str(extra.get("payload_store_path", "tmp/saver_payload_store"))
        )
        self._enable_positive_hits = bool(extra.get("enable_positive_hits", True))
        self._stored_payload_count = 0
        self._persisted_payload_keys: set[str] = set()
        self._load_plan_count = 0
        self._loaded_payload_count = 0
        self._last_hit_cache: OrderedDict[str, tuple[int, bool]] = OrderedDict()
        self._async_saver = AsyncSaver(max_workers=2)
        self._last_stored_token_ids: list[int] | None = None
        self._runtime = SAVERRuntime(block_size=self._geometry.block_size)
        self._coordinator._demote_callback = self._demote_payload_block_to_ssd
        # ── Ablation controls that need _runtime ──
        # no_admission: disable admission gating (accept all)
        if extra.get("no_admission"):
            pol = self._runtime.policy.admission
            pol.min_store_tokens = 0
            pol.min_ssd_saved_tokens = 0
            pol.min_reuse_probability = 0.0
        # AsyncSaver invokes persistence callbacks from two worker threads.
        # The catalog, coordinator, migration queue, and publication state
        # must advance as one control-plane transaction per saved layer.
        self._control_plane_lock = threading.RLock()
        self._enable_packed_payload = bool(extra.get("enable_packed_payload", False))
        self._dirty_pack_keys: set[str] = set()  # blocks needing try_pack_contiguous
        self._skip_save_request_ids: set[str] = set()  # fully-cached requests, skip save_kv_layer
        # MLT bulk D2H save: defer per-block .cpu() calls to wait_for_save,
        # where a single multi_layer_kv_transfer kernel handles all layers.
        self._enable_mlt_save: bool = bool(extra.get("enable_multi_layer_transfer", False))
        self._deferred_saves: dict[str, dict] = {}

    # ── Scheduler-side ────────────────────────────────────────────

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_tier.bind(gpu_block_pool)
        logger.info("SAVER: GPU block pool bound (%d blocks)",
                     getattr(gpu_block_pool, 'num_gpu_blocks', 0))

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int
                                   ) -> tuple[Optional[int], bool]:
        """Return a positive hit only for a complete file-backed prefix."""
        if not self._enable_positive_hits:
            return (0, False)

        # Dedup: the scheduler gating patch may call us from
        # get_computed_blocks wrapper AND from the normal schedule
        # path within the same step.  Cache the last result per
        # request to avoid double ghost-hit tracking.
        rid = self._request_id(request) or ""
        cache_key = f"{rid}|{num_computed_tokens}"
        cached = self._last_hit_cache.get(cache_key)
        if cached is not None:
            self._last_hit_cache.move_to_end(cache_key)
            return cached
        if len(self._last_hit_cache) >= 64:
            self._last_hit_cache.popitem(last=False)

        keys = self._remember_request_keys(request)

        # Try request-based keys via the v2 catalog first,
        # falling back to store-based check (catalog is authoritative
        # per-instance but not yet shared across scheduler/worker).
        available_blocks = 0
        lookup_keys: list[str] = []
        payload_keys = keys
        if keys:
            lookup_keys = [k.storage_key() for k in keys]
            available_blocks = self._lookup_prefix_via_catalog(lookup_keys)
        if available_blocks == 0:
            alt_keys = self._alt_block_keys_from_stored(request)
            if alt_keys:
                payload_keys = alt_keys
                lookup_keys = [k.storage_key() for k in alt_keys]
                available_blocks = self._lookup_prefix_via_catalog(lookup_keys)

        # Always cross-check with the payload store.  The catalog may
        # report blocks as loadable (CPU_READY) before their packed
        # buffers are fully written, causing the load path to serve
        # incomplete data.  _count_complete_prefix_blocks checks the
        # actual packed buffer layer_shapes and only returns blocks that
        # have all layers physically present.
        if payload_keys:
            payload_blocks = self._count_complete_prefix_blocks(payload_keys)
            if available_blocks > payload_blocks:
                available_blocks = payload_blocks
            elif available_blocks == 0:
                available_blocks = payload_blocks

        if available_blocks == 0:
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.record_external_lookup(False)
            except Exception:
                pass
            # Check ghost hits even on catalog miss — evicted blocks that
            # are re-accessed generate counterfactual regret for FTRL.
            for sk in (lookup_keys or []):
                self._coordinator.on_block_accessed(sk)
            self._last_hit_cache[cache_key] = (0, False)
            return (0, False)

        available_tokens = available_blocks * self._geometry.block_size
        new_tokens = max(0, available_tokens - num_computed_tokens)

        # Safety caps:
        # 1) Never exceed the request's total tokens.
        # 2) Keep external tokens block-aligned.
        # 3) Reserve at least one full block for local computation so
        #    the scheduler always has a non-empty batch.
        req_total = getattr(request, "num_tokens",
                            getattr(request, "num_prompt_tokens", None))
        if req_total is not None and req_total > 0:
            bs = self._geometry.block_size
            max_external = max(0, (req_total - bs) // bs * bs)
            new_tokens = min(new_tokens, max_external)

        result = (new_tokens, False)
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_external_lookup(new_tokens > 0)
        except Exception:
            pass
        self._last_hit_cache[cache_key] = result
        # V2 policy feedback: found blocks → signal reuse to online learner
        if available_blocks > 0 and lookup_keys:
            for sk in lookup_keys[:available_blocks]:
                try:
                    self._runtime.policy.record_feedback(sk, reused=True)
                except Exception:
                    pass
        self._step_ftrl()
        return result

    def _lookup_prefix_via_catalog(self, storage_keys: list[str]) -> int:
        """Prefix lookup through the shared catalog.

        SAVERCatalog uses class-level state, so scheduler and worker
        instances (created in the same vLLM process) see the same records.
        """
        return self._runtime.lookup_prefix(storage_keys).complete_blocks

    def _count_complete_prefix_blocks(self, keys: tuple) -> int:
        available_blocks = 0
        for key in keys:
            sk = key.storage_key()
            # Ghost-hit check: was this block previously evicted?
            # Must fire BEFORE the has_complete_block check because
            # force-evicted blocks are dropped from the payload store
            # and would be skipped entirely — missing the ghost signal.
            self._coordinator.on_block_accessed(sk)
            if not self._has_complete_payload(sk):
                break
            available_blocks += 1
        return available_blocks

    def _has_complete_payload(self, storage_key: str) -> bool:
        """Check CPU payload first, then a fully materialized SSD block."""
        try:
            if self._payload_store.has_complete_block(storage_key):
                return True
        except Exception:
            pass
        # A shared manifest contains readiness metadata, not tensor bytes.
        # It may help regenerate compatibility keys, but must never advertise
        # a hit when this process has no readable CPU/SSD payload.
        return self._has_complete_ssd_block(storage_key)

    def _storage_layer_names(self) -> list[str]:
        known_layers = getattr(self._payload_store, "known_layers", None)
        layers = list(known_layers()) if callable(known_layers) else []
        return layers or list(self._kv_caches)

    def _has_complete_ssd_block(self, storage_key: str) -> bool:
        if self._ssd_tier is None:
            return False
        layer_names = self._storage_layer_names()
        if not layer_names:
            return False
        for layer_name in layer_names:
            layer_key = f"{storage_key}|{layer_name}"
            if self._storage.get_tier(layer_key) != Tier.SSD:
                return False
            if self._storage.read_payload(layer_key) is None:
                return False
        return True

    def _alt_block_keys_from_stored(self, request: Any | None = None) -> tuple:
        """Generate BlockKeys from the last stored token_ids (from
        ``build_connector_meta``) only for the identical request token stream.

        The manifest stores one compatibility token sequence, not a mapping
        for every request. Reusing it for a different request can load valid
        but unrelated KV tensors and silently corrupt generation.
        """
        stored = self._last_stored_token_ids
        if not stored:
            stored = self._payload_store.get_stored_token_ids()
        if not stored:
            shared_manifest = getattr(self, "_shared_manifest", None)
            if shared_manifest is not None:
                try:
                    stored = shared_manifest.get_stored_token_ids()
                except Exception:
                    stored = None
        if not stored:
            return ()
        if request is None:
            return ()
        request_tokens = (
            getattr(request, "prompt_token_ids", None)
            or getattr(request, "token_ids", None)
        )
        if request_tokens is None or list(request_tokens) != list(stored):
            return ()
        req = type("_R", (), {"prompt_token_ids": stored})()
        return block_keys_for_request(req, self._geometry)

    def update_state_after_alloc(self, request: Any, blocks: Any,
                                 num_external_tokens: int) -> None:
        rid = self._request_id(request)
        if rid is None:
            return
        keys = self._remember_request_keys(request)
        block_ids = self._extract_block_ids(blocks)
        if not keys or not block_ids:
            return
        self._request_block_ids[rid] = block_ids
        mapping = block_ids_to_block_keys(block_ids, keys)
        self._request_block_id_to_key[rid] = mapping
        if num_external_tokens > 0:
            num_blocks = (num_external_tokens + self._geometry.block_size - 1) // self._geometry.block_size
            load_block_ids = list(block_ids[:num_blocks])
            # V2: run load admission through the runtime policy engine.
            # Returns pinned keys if admitted, empty lookup if rejected.
            key_strs = [k.storage_key() for k in keys]
            plan, load_decision = self._runtime.evaluate_load(
                key_strs,
                apc_tokens=0,
                recompute_cost_us=float(num_external_tokens * 130),
                load_cost_us=float(num_external_tokens * 40),
            )
            if plan.complete_blocks > 0 and plan.keys:
                load_keys = list(plan.keys[:num_blocks])
            elif load_decision is not None and not load_decision.admit:
                # An explicit policy rejection is authoritative. Compatibility
                # key regeneration is only valid when the catalog had no plan.
                return
            else:
                # Fallback: use stored token_ids for key generation.
                alt_keys = self._alt_block_keys_from_stored(request)
                if alt_keys and len(alt_keys) >= len(load_block_ids):
                    alt_mapping = block_ids_to_block_keys(load_block_ids, alt_keys)
                    load_keys = [alt_mapping[bid].storage_key() for bid in load_block_ids if bid in alt_mapping]
                else:
                    load_keys = [mapping[bid].storage_key() for bid in load_block_ids if bid in mapping]
            self._pending_loads[rid] = SAVERRequestMeta(
                req_id=rid,
                block_ids=load_block_ids[:len(load_keys)],
                storage_keys=load_keys,
                is_store=False,
                num_external_tokens=num_external_tokens,
            )
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.record_load_metadata(received=False)
            except Exception:
                pass

    def on_new_request(self, request: Any) -> None:
        self._remember_request_keys(request)

    def request_finished(self, request: Any, block_ids: list[int]
                         ) -> tuple[bool, Any]:
        rid = str(getattr(request, 'request_id', '') or '')
        self._skip_save_request_ids.discard(rid)  # Fix 1C: cleanup
        mapping = {}
        if rid:
            # V2: request finish only releases request-local pins/bookkeeping.
            # Logical KV objects remain loadable while their CPU/SSD payloads
            # still exist; actual payload eviction updates the catalog separately.
            mapping = self._request_block_id_to_key.pop(rid, {})
            self._request_keys.pop(rid, None)
            self._request_block_ids.pop(rid, None)
            # Clean store cursors for finished request
            for cursor_key in list(self._store_cursors):
                if cursor_key.startswith(f"{rid}|"):
                    del self._store_cursors[cursor_key]
            for bid in (block_ids or []):
                key = mapping.get(bid)
                if key is not None:
                    sk = key.storage_key()
                    self._runtime.catalog.unpin(sk)
                    # V2: release data-plane pin (no-op for FilePayloadStore)
                    _unpin_ps = getattr(self._payload_store, 'unpin', None)
                    if callable(_unpin_ps):
                        _unpin_ps(sk)
        self._step_count += 1

        # Dump SAVERMetrics to file for cross-process access by benchmark
        if self._step_count % 5 == 0:
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.dump_to_file()
            except Exception:
                pass

        # Run coordinator step for eviction at a reduced cadence
        if self._step_count % 4 == 0:
            self._coordinator.step()

        # V2 MovementScheduler: drain ready jobs from the async queue
        # and execute them through the tiered storage manager.
        self._drain_movement_queue()

        # Drive FTRL learning every step so it gets regular updates even
        # when tier pressure is low (fixes P1-2).
        self._step_ftrl()
        return (False, None)

    def _maybe_demote_to_ssd(self, storage_key: str) -> None:
        """If CPU pressure warrants, enqueue a CPU→SSD demotion job."""
        with self._control_plane_lock:
            self._maybe_demote_to_ssd_locked(storage_key)

    def _maybe_demote_to_ssd_locked(self, storage_key: str) -> None:
        """Enqueue a demotion while the control-plane transaction is held."""
        # v2 uses CpuTensorPayloadStore with class-level stats;
        # v1 falls back to TieredStorageManager
        if hasattr(type(self._payload_store), 'stats'):
            payload_stats = type(self._payload_store).stats()
            cpu_used = payload_stats.get("used_bytes", 0)
            cpu_cap = payload_stats.get("capacity_bytes", 1)
            if cpu_cap <= 0:
                return
            cpu_usage = cpu_used / cpu_cap
        else:
            cpu_stats = self._storage.cpu.get_stats()
            if cpu_stats.capacity_bytes <= 0:
                return
            cpu_usage = cpu_stats.used_bytes / cpu_stats.capacity_bytes
        if cpu_usage < 0.85 or self._ssd_tier is None:
            return
        record = self._runtime.catalog.get(storage_key)
        if record is not None and record.state in {
            SAVERObjectState.DEMOTING_TO_SSD,
            SAVERObjectState.SSD_READY,
        }:
            return
        layer_names = self._storage_layer_names()
        layer_keys = [f"{storage_key}|{layer}" for layer in layer_names]
        if not layer_keys or any(self._storage.get_ledger(key) is None for key in layer_keys):
            return
        byte_size = sum(
            ledger.size_bytes
            for key in layer_keys
            if (ledger := self._storage.get_ledger(key)) is not None
        )
        if byte_size:
            self._runtime.catalog.ensure(storage_key, byte_size=byte_size)
        self._runtime.enqueue_transition(
            storage_key,
            source_tier=Tier.CPU,
            target_tier=Tier.SSD,
            state=SAVERObjectState.DEMOTING_TO_SSD,
            priority=0.5,
            metadata={"layer_keys": layer_keys, "catalog_key": storage_key},
            reason=f"cpu_pressure={cpu_usage:.1%}",
        )

    def _demote_payload_block_to_ssd(self, storage_key: str) -> int:
        """Synchronously demote one complete logical block to SSD.

        The coordinator can only make a policy decision.  This callback binds
        that decision to the real tier manager so an SSD_READY catalog record
        always has corresponding per-layer bytes on disk.
        """
        if self._ssd_tier is None:
            return 0
        record = self._runtime.catalog.get(storage_key)
        if record is not None and record.pin_count > 0:
            return 0

        load_many = getattr(self._payload_store, "load_block_layers", None)
        if callable(load_many) and hasattr(type(self._payload_store), "stats"):
            return self._demote_tensor_payload_block_to_ssd(storage_key, load_many)

        layer_keys = [
            f"{storage_key}|{layer_name}"
            for layer_name in self._storage_layer_names()
        ]
        if not layer_keys:
            return 0
        ledgers = [self._storage.get_ledger(layer_key) for layer_key in layer_keys]
        if any(ledger is None for ledger in ledgers):
            return 0

        moved_bytes = 0
        migrated: list[str] = []
        for layer_key, ledger in zip(layer_keys, ledgers):
            assert ledger is not None
            if ledger.current_tier == Tier.SSD:
                moved_bytes += ledger.size_bytes
                continue
            if ledger.current_tier != Tier.CPU:
                break
            if not self._storage.migrate_block(layer_key, Tier.SSD):
                break
            migrated.append(layer_key)
            moved_bytes += ledger.size_bytes
        else:
            self._runtime.catalog.mark_ready(storage_key, Tier.SSD)
            drop_block = getattr(type(self._payload_store), "_drop_block", None)
            if callable(drop_block):
                drop_block(storage_key)
            return moved_bytes

        # Restore the already-moved layers when a whole-block demotion fails.
        for layer_key in migrated:
            self._storage.migrate_block(layer_key, Tier.CPU)
        return 0

    def _demote_tensor_payload_block_to_ssd(
        self,
        storage_key: str,
        load_many: Any,
    ) -> int:
        """Publish the sole V2 CPU representation directly to SSD."""
        layer_names = self._storage_layer_names()
        tensors = load_many(storage_key, layer_names, keep_cpu=True)
        if not layer_names or set(tensors) != set(layer_names):
            return 0

        payloads: dict[str, bytes] = {}
        for layer_name in layer_names:
            payload = self._serialize_kv_block(layer_name, tensors[layer_name])
            if not payload:
                return 0
            payloads[layer_name] = payload

        registered: list[str] = []
        for layer_name in layer_names:
            layer_key = f"{storage_key}|{layer_name}"
            if self._storage.get_ledger(layer_key) is not None:
                self._storage.unregister_block(layer_key)
            payload = payloads[layer_name]
            if not self._storage.register_block(
                layer_key, len(payload), preferred_tier=Tier.SSD,
            ) or not self._storage.write_payload(layer_key, payload):
                for registered_key in registered:
                    self._storage.unregister_block(registered_key)
                self._storage.unregister_block(layer_key)
                return 0
            registered.append(layer_key)

        moved_bytes = sum(len(payload) for payload in payloads.values())
        self._runtime.catalog.ensure(storage_key, byte_size=moved_bytes)
        self._runtime.catalog.mark_ready(storage_key, Tier.SSD)
        drop_block = getattr(type(self._payload_store), "_drop_block", None)
        if callable(drop_block):
            drop_block(storage_key)
        return moved_bytes

    def _promote_ssd_block_to_cpu(
        self,
        storage_key: str,
        tensors: dict[str, torch.Tensor],
    ) -> int:
        """Restore a complete SSD block to CPU storage after a successful read."""
        layer_names = self._storage_layer_names()
        if not layer_names or any(name not in tensors for name in layer_names):
            return 0


        if hasattr(type(self._payload_store), "stats"):
            return self._promote_tensor_payload_block_to_cpu(
                storage_key, tensors, layer_names,
            )

        moved_bytes = 0
        migrated: list[str] = []
        for layer_name in layer_names:
            layer_key = f"{storage_key}|{layer_name}"
            ledger = self._storage.get_ledger(layer_key)
            if ledger is None:
                return 0
            if ledger.current_tier == Tier.SSD:
                if not self._storage.migrate_block(layer_key, Tier.CPU):
                    for moved_key in migrated:
                        self._storage.migrate_block(moved_key, Tier.SSD)
                    return 0
                migrated.append(layer_key)
                moved_bytes += ledger.size_bytes

        for layer_name, tensor in tensors.items():
            if not self._payload_store.save_block_layer(storage_key, layer_name, tensor):
                drop_block = getattr(type(self._payload_store), "_drop_block", None)
                if callable(drop_block):
                    drop_block(storage_key)
                for moved_key in reversed(migrated):
                    self._storage.migrate_block(moved_key, Tier.SSD)
                self._runtime.catalog.mark_ready(storage_key, Tier.SSD)
                return 0
        self._runtime.catalog.mark_ready(storage_key, Tier.CPU)
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_promote("CPU", moved_bytes)
        except Exception:
            pass
        return moved_bytes

    def _promote_tensor_payload_block_to_cpu(
        self,
        storage_key: str,
        tensors: dict[str, torch.Tensor],
        layer_names: list[str],
    ) -> int:
        """Restore V2 to its sole CPU owner, retaining SSD on failure."""
        ledgers = [
            self._storage.get_ledger(f"{storage_key}|{name}")
            for name in layer_names
        ]
        if any(ledger is None or ledger.current_tier != Tier.SSD for ledger in ledgers):
            return 0
        moved_bytes = sum(ledger.size_bytes for ledger in ledgers if ledger is not None)
        reserve_capacity = getattr(type(self._payload_store), "reserve_capacity", None)
        tensor_bytes = sum(
            int(tensor.numel() * tensor.element_size())
            for tensor in tensors.values()
        )
        if callable(reserve_capacity) and not reserve_capacity(
            storage_key, tensor_bytes, allow_drop=True,
        ):
            return 0
        for layer_name in layer_names:
            if not self._payload_store.save_block_layer(
                storage_key, layer_name, tensors[layer_name]
            ):
                drop_block = getattr(type(self._payload_store), "_drop_block", None)
                if callable(drop_block):
                    drop_block(storage_key)
                self._runtime.catalog.mark_ready(storage_key, Tier.SSD)
                return 0
        for layer_name in layer_names:
            self._storage.unregister_block(f"{storage_key}|{layer_name}")
        self._runtime.catalog.mark_ready(storage_key, Tier.CPU)
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_promote("CPU", moved_bytes)
        except Exception:
            pass
        return moved_bytes

    def _drain_movement_queue(self) -> None:
        """Pop ready movement jobs and execute them synchronously."""
        while True:
            job = self._runtime.movement.pop_ready()
            self._runtime.reconcile_expired_transitions()
            if job is None:
                break
            migrated: list[str] = []
            try:
                layer_keys = tuple(job.metadata.get("layer_keys", ()) or ())
                if layer_keys:
                    ok = True
                    for layer_key in layer_keys:
                        current_tier = self._storage.get_tier(layer_key)
                        if current_tier == job.target_tier:
                            continue
                        if not self._storage.migrate_block(layer_key, job.target_tier):
                            ok = False
                            break
                        migrated.append(layer_key)
                    if not ok:
                        for layer_key in migrated:
                            self._storage.migrate_block(layer_key, job.source_tier)
                else:
                    ok = self._storage.migrate_block(job.key, job.target_tier)
                    if ok:
                        migrated.append(job.key)
                if ok:
                    committed = self._runtime.complete_transition(job.job_id)
                    if not committed:
                        for migrated_key in reversed(migrated):
                            self._storage.migrate_block(migrated_key, job.source_tier)
                        continue
                    catalog_key = str(job.metadata.get("catalog_key", job.key))
                    if job.target_tier == Tier.SSD:
                        drop_block = getattr(type(self._payload_store), "_drop_block", None)
                        if callable(drop_block):
                            drop_block(catalog_key)
                        try:
                            from src.saver.telemetry.metrics_collector import SAVERMetrics
                            SAVERMetrics.record_demote("CPU", job.byte_size)
                        except Exception:
                            pass
                else:
                    for migrated_key in reversed(migrated):
                        self._storage.migrate_block(migrated_key, job.source_tier)
                    self._runtime.fail_transition(job.job_id, "migrate_block returned False")
            except Exception as exc:
                for migrated_key in reversed(migrated):
                    try:
                        self._storage.migrate_block(migrated_key, job.source_tier)
                    except Exception:
                        pass
                self._runtime.fail_transition(job.job_id, str(exc))

    def _step_ftrl(self) -> None:
        """Trigger FTRL weight updates based on accumulated ghost signals.

        Unlike the coordinator step, this path does not require tier
        pressure to reach 90 % — it fires every ``request_finished`` and
        also after a positive KV hit is observed.
        """
        self._eviction.maybe_update_ftrl()

    def build_connector_meta(self, scheduler_output: Any
                             ) -> KVConnectorMetadata:
        meta = SAVERConnectorMetadata(requests=list(self._pending_loads.values()))
        pending_load_ids = set(self._pending_loads)
        self._pending_loads.clear()

        for new_req in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
            req_id = str(getattr(new_req, "req_id", getattr(new_req, "request_id", "")))
            if not req_id or req_id in pending_load_ids:
                continue
            block_ids = self._extract_block_ids(getattr(new_req, "block_ids", None))
            token_ids = getattr(new_req, "prompt_token_ids", None) or []
            keys = block_keys_for_request(
                type("_Req", (), {"prompt_token_ids": token_ids})(),
                self._geometry,
            )
            mapping = block_ids_to_block_keys(block_ids, keys)
            storage_keys = [mapping[bid].storage_key() for bid in block_ids if bid in mapping]
            if block_ids and storage_keys:
                # Persist token_ids so later lookups can regenerate
                # matching block keys — in-memory (fast path) and
                # file (cross-process fallback).
                token_list = list(token_ids)
                self._last_stored_token_ids = token_list
                self._payload_store.set_stored_token_ids(token_list)
                shared_manifest = getattr(self, "_shared_manifest", None)
                if shared_manifest is not None:
                    try:
                        shared_manifest.set_stored_token_ids(token_list)
                    except Exception:
                        pass
                meta.requests.append(SAVERRequestMeta(
                    req_id=req_id,
                    block_ids=list(block_ids[:len(storage_keys)]),
                    storage_keys=storage_keys,
                    is_store=True,
                ))
        return meta

    # ── Worker-side ────────────────────────────────────────────────

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        self._kv_caches = dict(kv_caches)
        self._payload_store.set_known_layers(list(self._kv_caches))
        self._runtime.set_known_layers(list(self._kv_caches))

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        loaded = 0
        load_request_count = 0
        if self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            if isinstance(metadata, SAVERConnectorMetadata):
                for request in metadata.requests:
                    if request.is_store:
                        continue
                    load_request_count += 1
                    try:
                        from src.saver.telemetry.metrics_collector import SAVERMetrics
                        SAVERMetrics.record_load_metadata(received=True)
                    except Exception:
                        pass
                    try:
                        loaded += self._load_request_blocks(request)
                    except Exception:
                        logger.exception(
                            "SAVER: _load_request_blocks failed — "
                            "block_ids=%s, storage_keys=%s",
                            getattr(request, "block_ids", [])[:5],
                            getattr(request, "storage_keys", [])[:3],
                        )
                if load_request_count > 0 and loaded == 0:
                    logger.warning(
                        "SAVER: %d load request(s) returned zero blocks — "
                        "scheduler will fall back to recompute",
                        load_request_count,
                    )

        rid = kwargs.get("request_id") or self._request_id(forward_context)
        if rid is None:
            self._loaded_payload_count += loaded
            return
        rid = str(rid)
        block_ids = (
            self._extract_block_ids(kwargs.get("block_ids"))
            or self._extract_block_ids(getattr(forward_context, "block_ids", None))
            or self._request_block_ids.get(rid, ())
        )
        mapping = self._request_block_id_to_key.get(rid, {})
        num_external_tokens = int(kwargs.get("num_external_tokens", 0) or 0)
        num_computed_tokens = int(kwargs.get("num_computed_tokens", 0) or 0)
        plan = pending_load_plan(
            block_id_to_key=mapping,
            block_ids=block_ids,
            num_external_tokens=num_external_tokens,
            block_size=self._geometry.block_size,
            num_computed_tokens=num_computed_tokens,
        )
        self._load_plan_count += sum(
            1 for entry in plan
            if entry.block_key.storage_key() in self._stored_block_keys
        )
        self._loaded_payload_count += loaded

        # Fix 1C: Detect requests whose blocks are all already stored.
        # Mark them so save_kv_layer can skip the entire per-layer
        # extraction loop, avoiding 288 GPU syncs during the forward pass.
        if block_ids and mapping:
            all_stored = True
            for bid in block_ids:
                key = mapping.get(bid)
                if key is None:
                    all_stored = False
                    break
                if key.storage_key() not in self._stored_block_keys:
                    all_stored = False
                    break
            if all_stored:
                self._skip_save_request_ids.add(rid)

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: Any, **kwargs) -> None:
        # Fix 1C: Skip save entirely for fully-cached requests.
        # Their KV is already in the CPU store — no need to re-extract
        # and re-save, which would trigger expensive GPU synchronization.
        rid = kwargs.get("request_id") or self._request_id(attn_metadata)
        if rid is not None and str(rid) in self._skip_save_request_ids:
            return

        metadata_entries = self._metadata_store_entries(layer_name)
        if metadata_entries:
            payload_entries = metadata_entries
        else:
            payload_entries = []
            rid = kwargs.get("request_id") or self._request_id(attn_metadata)
            if rid is None:
                return
            rid = str(rid)
            block_ids = (
                self._extract_block_ids(kwargs.get("block_ids"))
                or self._extract_block_ids(getattr(attn_metadata, "block_ids", None))
                or self._request_block_ids.get(rid, ())
            )
            mapping = self._request_block_id_to_key.get(rid, {})
            if not block_ids or not mapping:
                return

            cursor = self._store_cursors.setdefault(f"{rid}|{layer_name}", StoreCursor())
            plan = pending_store_plan(
                block_id_to_key=mapping,
                block_ids=block_ids,
                cursor=cursor,
            )
            payload_entries = [
                (entry.block_id, entry.block_key.storage_key(), entry.block_index)
                for entry in plan
            ]

        if not payload_entries:
            return

        # V2 store admission: in single-process mode (VLLM_ENABLE_V1_MULTIPROCESSING=0),
        # the connector runs as WORKER and must make its own admission decisions.
        # In multi-process mode the scheduler handles admission and workers save
        # unconditionally.
        store_entries = payload_entries
        import os as _os
        _single_process = _os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "0") == "0"
        if _single_process or self._role != KVConnectorRole.WORKER:
            # Compute real pressure signals instead of hardcoded zeros.
            # CPU pressure = fraction of CPU payload store capacity used.
            cpu_pressure = _compute_cpu_pressure(self._payload_store, self._storage.cpu)
            # GPU pressure = fraction of GPU memory used (from vLLM's
            # perspective: gpu_memory_utilization setting).
            gpu_pressure = getattr(self, '_gpu_memory_utilization', 0.45)

            admitted: list[tuple[int, str, int]] = []
            for block_id, storage_key_base, block_index in payload_entries:
                from src.saver.runtime.policy_engine import PolicySignals
                signals = PolicySignals(
                    key=storage_key_base,
                    token_start=block_index * self._geometry.block_size,
                    token_count=self._geometry.block_size,
                    cpu_pressure=cpu_pressure,
                    gpu_pressure=gpu_pressure,
                )
                decision = self._runtime.policy.decide_store(signals)
                if decision.admit:
                    admitted.append((block_id, storage_key_base, block_index))
                # Record admission decision for observability
                try:
                    from src.saver.telemetry.metrics_collector import SAVERMetrics
                    SAVERMetrics.record_admission(accepted=decision.admit)
                except Exception:
                    pass
            if not admitted:
                return
            store_entries = admitted

        for block_id, storage_key_base, block_index in store_entries:
            # Skip only fully persisted blocks.  ``save_kv_layer`` is called
            # once per model layer, so adding a key after layer 0 would skip
            # every remaining layer and leave an unloadable partial block.
            if storage_key_base in self._stored_block_keys:
                continue

            self._dirty_pack_keys.add(storage_key_base)

            if self._enable_mlt_save:
                # Defer GPU→CPU transfer to wait_for_save, where a single
                # multi_layer_kv_transfer D2H kernel handles all layers at
                # once — eliminating 36×N individual .cpu() GPU syncs.
                deferred = self._deferred_saves.setdefault(storage_key_base, {
                    'block_ids': set(),
                    'token_start': block_index * self._geometry.block_size,
                })
                deferred['block_ids'].add(block_id)
            else:
                # Per-layer synchronous GPU→CPU transfer (legacy path).
                block_tensor = self._extract_block_tensor(kv_layer, block_id)
                if block_tensor is None:
                    continue
                self._async_saver.submit(
                    block_tensor,
                    storage_key_base,
                    layer_name,
                    self._payload_store,
                    self._storage,
                    block_index * self._geometry.block_size,
                    self._record_async_persist_success,
                )

    def _record_async_persist_success(
        self,
        storage_key_base: str,
        layer_name: str,
        token_start: int,
    ) -> None:
        with self._control_plane_lock:
            block_id = token_start // max(1, self._geometry.block_size)
            self._runtime.record_layer_saved(
                storage_key_base,
                layer_name,
                block_id=block_id,
                tier=Tier.CPU,
            )
            # Wire block into coordinator for eviction tracking.
            block_key = f"{storage_key_base}|{layer_name}"
            meta = {"token_start": token_start, "block_id": block_id,
                    "layer_name": layer_name}
            self._coordinator.on_block_created(block_key, size_bytes=0,
                                               metadata=meta)
            self._coordinator.on_block_created(storage_key_base, size_bytes=0,
                                               metadata=meta)
            self._maybe_demote_to_ssd(storage_key_base)
            self._mark_block_persisted(storage_key_base)

    def _mark_block_persisted(self, storage_key_base: str) -> None:
        """Publish a block only after its payload store has every layer."""
        with self._control_plane_lock:
            if storage_key_base not in self._persisted_payload_keys:
                self._persisted_payload_keys.add(storage_key_base)
                self._stored_payload_count += 1
            if storage_key_base in self._stored_block_keys:
                return
            try:
                complete = self._payload_store.has_complete_block(storage_key_base)
            except Exception:
                complete = False
            if not complete:
                record = self._runtime.catalog.get(storage_key_base)
                # Legacy v1 tests and pre-registration call paths have no layer
                # manifest yet; the catalog then records the one observed layer.
                complete = bool(record and record.is_loadable)
            if complete:
                self._stored_block_keys.add(storage_key_base)
                shared_manifest = getattr(self, "_shared_manifest", None)
                if shared_manifest is not None:
                    try:
                        shared_manifest.mark_complete(storage_key_base)
                    except Exception:
                        pass

    def _metadata_store_entries(
        self, layer_name: str
    ) -> list[tuple[int, str, int]]:
        if not self.has_connector_metadata():
            return []
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, SAVERConnectorMetadata):
            return []
        entries: list[tuple[int, str, int]] = []
        for request in metadata.requests:
            if not request.is_store:
                continue
            cursor = self._store_cursors.setdefault(
                f"{request.req_id}|{layer_name}", StoreCursor()
            )
            end_index = max(0, len(request.block_ids) - 1)
            if end_index <= cursor.last_stored_block_index:
                continue
            for index in range(cursor.last_stored_block_index, end_index):
                if index < len(request.storage_keys):
                    entries.append((
                        request.block_ids[index],
                        request.storage_keys[index],
                        index,
                    ))
            cursor.last_stored_block_index = end_index
        return entries

    def _load_request_blocks(self, request: SAVERRequestMeta) -> int:
        t0 = time.perf_counter()
        loaded = 0
        expected_layers = len(self._kv_caches)
        loaded_layers: dict[tuple[int, str], set[str]] = {}
        loaded_bytes: dict[tuple[int, str], int] = {}
        metrics_cls = None
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_load_handler_attempt(len(request.block_ids))
            metrics_cls = SAVERMetrics
        except Exception:
            pass
        # Layer-major iteration: better GPU locality (same kv_cache tensor
        # stays hot for all block copies within one layer).
        for layer_name, kv_cache in self._kv_caches.items():
            for block_id, storage_key in zip(request.block_ids, request.storage_keys):
                tensor = self._payload_store.load_block_layer(
                    storage_key,
                    layer_name,
                    device=kv_cache.device,
                    dtype=kv_cache.dtype,
                )
                if tensor is None:
                    continue
                if block_id >= kv_cache.shape[0]:
                    continue
                try:
                    if tensor.dtype != kv_cache.dtype:
                        tensor = tensor.to(dtype=kv_cache.dtype)
                    if tensor.device != kv_cache.device:
                        tensor = tensor.to(device=kv_cache.device)
                    kv_cache[block_id].copy_(tensor)
                    loaded += 1
                    block_key = (block_id, storage_key)
                    loaded_layers.setdefault(block_key, set()).add(layer_name)
                    loaded_bytes[block_key] = (
                        loaded_bytes.get(block_key, 0)
                        + tensor.numel() * tensor.element_size()
                    )
                except RuntimeError:
                    logger.debug(
                        "layer %s block %d copy failed",
                        layer_name, block_id, exc_info=True,
                    )
        elapsed_us = (time.perf_counter() - t0) * 1_000_000
        attempted = [
            (block_id, storage_key)
            for block_id, storage_key in zip(request.block_ids, request.storage_keys)
            if block_id >= 0
        ]
        per_block_latency_us = elapsed_us / max(1, len(attempted))
        if metrics_cls is not None:
            for block_key in attempted:
                block_id, storage_key = block_key
                complete = (expected_layers > 0
                            and len(loaded_layers.get(block_key, set())) == expected_layers)
                metrics_cls.record_load(
                    storage_key,
                    "",
                    loaded_bytes.get(block_key, 0),
                    per_block_latency_us,
                    hit=complete,
                )
                if complete:
                    metrics_cls.record_external_hit(self._geometry.block_size)
        return loaded

    def _extract_block_tensor(self, kv_layer: torch.Tensor, block_id: int) -> torch.Tensor | None:
        try:
            if block_id < 0 or block_id >= kv_layer.shape[0]:
                return None
            return kv_layer[block_id].detach().cpu().contiguous()
        except (IndexError, RuntimeError) as exc:
            logger.debug("SAVER: extract_block_tensor failed for block %d: %s",
                         block_id, exc)
            return None

    def _serialize_kv_block(self, layer_name: str, block_tensor: torch.Tensor) -> bytes:
        try:
            try:
                body = block_tensor.numpy().tobytes()
            except TypeError:
                body = block_tensor.view(torch.uint8).numpy().tobytes()
            header = json.dumps(
                {
                    "schema_version": 2,
                    "layer": layer_name,
                    "dtype": str(block_tensor.dtype),
                    "shape": list(block_tensor.shape),
                    "body_bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8") + b"\n"
            return header + body
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.debug("SAVER: serialize failed for %s: %s", layer_name, exc)
            return b""

    def wait_for_save(self) -> None:
        # ── Phase 1: Bulk MLT D2H for deferred saves ──
        # All GPU KV-cache data is still valid at this point (called right
        # after model forward, before clear_connector_metadata).  We can
        # extract every layer for every dirty block in a single
        # multi_layer_kv_transfer kernel launch — replacing 36×N individual
        # .cpu() GPU syncs with one D2H transfer.
        if self._enable_mlt_save and self._deferred_saves:
            self._flush_deferred_mlt_saves()

        self._async_saver.wait_all()
        # ── Phase 2: Pack newly-completed blocks ──
        if self._enable_packed_payload and hasattr(self._payload_store, "try_pack_contiguous"):
            dirty = self._dirty_pack_keys
            self._dirty_pack_keys = set()
            for sk in dirty:
                try:
                    self._payload_store.try_pack_contiguous(sk)
                except Exception:
                    pass

    def _flush_deferred_mlt_saves(self) -> None:
        """Process deferred saves with a single MLT D2H kernel per block.

        Falls back to per-layer AsyncSaver path when MLT is unavailable
        or fails (e.g. in test environments without real GPU tensors).
        """
        try:
            from src.saver.dataplane.lmcache_derived.gpu_connector import save_gpu_to_contiguous
        except Exception:
            self._fallback_deferred_to_per_layer()
            return

        layer_names = sorted(self._kv_caches)
        nl = len(layer_names)
        if nl == 0:
            self._deferred_saves.clear()
            return

        # Infer head geometry from the active vLLM layout. Do not treat HND as
        # NHD: both are five-dimensional but swap the block/head axes.
        sample = next(iter(self._kv_caches.values()))
        if sample.ndim < 5:
            # Non-standard format (e.g. in tests) — skip MLT D2H.
            self._fallback_deferred_to_per_layer()
            return
        try:
            from vllm.v1.attention.backends.utils import get_kv_cache_layout

            kv_layout = str(get_kv_cache_layout())
        except Exception:
            self._fallback_deferred_to_per_layer()
            return
        if kv_layout == "NHD":
            nh = sample.shape[3]
        elif kv_layout == "HND":
            nh = sample.shape[2]
        else:
            self._fallback_deferred_to_per_layer()
            return
        hs = sample.shape[4]
        dtype = sample.dtype
        block_size = self._geometry.block_size

        for sk in self._dirty_pack_keys.copy():
            info = self._deferred_saves.get(sk)
            if info is None:
                continue
            candidate_ids = sorted(info['block_ids'])
            # A storage key names one content block. Multiple physical IDs are
            # allocator duplicates of that content, not a multi-block payload.
            block_ids = candidate_ids[:1]
            if not block_ids:
                continue

            nt = len(block_ids) * block_size
            shape = (2, nl, nt, nh * hs)
            try:
                cpu_buffer = torch.empty(shape, dtype=dtype, pin_memory=True)
            except Exception:
                # Pin-memory allocation failed (OOM or unsupported). Preserve
                # correctness by using the ordinary per-layer save path.
                self._fallback_deferred_block_to_per_layer(sk)
                continue

            try:
                n = save_gpu_to_contiguous(
                    cpu_buffer, self._kv_caches, block_ids, block_size,
                )
            except Exception:
                del cpu_buffer
                # MLT kernel failed — fall back to per-layer saves for this
                # block so data is not lost.
                self._fallback_deferred_block_to_per_layer(sk)
                continue

            if n == nt:
                stored_ok = False
                # Store the packed buffer directly (bypass per-layer writes).
                try:
                    stored_ok = self._payload_store.save_packed_block(
                        sk, cpu_buffer, layer_names,
                        num_heads=nh, head_dim=hs,
                    )
                except AttributeError:
                    # Fallback: unpack into per-layer entries + submit to
                    # AsyncSaver so the catalog gets populated.
                    self._fallback_unpack_and_submit(
                        sk, cpu_buffer, layer_names, block_ids,
                    )
                    stored_ok = True
                except Exception:
                    logger.warning("SAVER: save_packed_block failed for %s", sk, exc_info=True)
                    del cpu_buffer
                    self._fallback_deferred_block_to_per_layer(sk)
                    continue

                if stored_ok:
                    with self._control_plane_lock:
                        # Mark all layers in the catalog so the block reaches
                        # CPU_READY.  The scheduler's get_num_new_matched_tokens
                        # cross-checks with the payload store to ensure only
                        # blocks with real packed buffers are returned.
                        for layer_name in layer_names:
                            self._runtime.record_layer_saved(
                                sk, layer_name,
                                block_id=block_ids[0] if block_ids else 0,
                                byte_size=0,
                                tier=Tier.CPU,
                            )
                        try:
                            from src.saver.telemetry.metrics_collector import SAVERMetrics
                            for layer_index, layer_name in enumerate(layer_names):
                                SAVERMetrics.record_save(
                                    sk,
                                    layer_name,
                                    int(cpu_buffer[:, layer_index].numel()
                                        * cpu_buffer.element_size()),
                                )
                        except Exception:
                            pass
                        self._mark_block_persisted(sk)
                        self._maybe_demote_to_ssd(sk)
            else:
                del cpu_buffer
                self._fallback_deferred_block_to_per_layer(sk)
                continue

            self._dirty_pack_keys.discard(sk)
            self._deferred_saves.pop(sk, None)

    def _fallback_deferred_to_per_layer(self) -> None:
        """Immediately fall back all deferred saves to per-layer copies."""
        for sk in list(self._deferred_saves):
            self._fallback_deferred_block_to_per_layer(sk)

    def _fallback_deferred_block_to_per_layer(self, sk: str) -> None:
        """Fall back one deferred block without leaving a data-loss window."""
        info = self._deferred_saves.pop(sk, None)
        if info is None:
            return
        block_ids = sorted(info.get("block_ids", ()))
        if not block_ids:
            self._dirty_pack_keys.discard(sk)
            return
        block_id = block_ids[0]
        token_start = int(info.get("token_start", 0))
        submitted = 0
        for layer_name, kv_layer in self._kv_caches.items():
            block_tensor = self._extract_block_tensor(kv_layer, block_id)
            if block_tensor is None:
                break
            self._async_saver.submit(
                block_tensor,
                sk,
                layer_name,
                self._payload_store,
                self._storage,
                token_start,
                self._record_async_persist_success,
            )
            submitted += 1
        if submitted != len(self._kv_caches):
            self._dirty_pack_keys.discard(sk)

    def _fallback_unpack_and_submit(
        self, sk: str, cpu_buffer, layer_names: list[str], block_ids: list[int],
    ) -> None:
        """Unpack a contiguous KV_2LTD buffer into per-layer entries and submit
        to the AsyncSaver so the catalog state machine stays populated."""
        nl = len(layer_names)
        for li, layer_name in enumerate(layer_names):
            # KV_2LTD format: [2, num_layers, num_tokens, num_heads*head_dim]
            layer_tensor = cpu_buffer[:, li, :, :].clone()
            for bi, bid in enumerate(block_ids):
                bs = self._geometry.block_size
                block_tensor = layer_tensor[:, bi * bs:(bi + 1) * bs, :]
                self._async_saver.submit(
                    block_tensor, sk, layer_name,
                    self._payload_store, self._storage,
                    bid * bs,
                    self._record_async_persist_success,
                )

    # ── Helpers ───────────────────────────────────────────────────

    def _remember_request_keys(self, request: Any) -> tuple[BlockKey, ...]:
        rid = self._request_id(request)
        keys = block_keys_for_request(request, self._geometry)
        if rid is not None and keys:
            self._request_keys[str(rid)] = keys
        return keys

    def _request_id(self, obj: Any) -> Optional[str]:
        if obj is None:
            return None
        for attr in ("request_id", "req_id", "id"):
            value = getattr(obj, attr, None)
            if value is not None:
                return str(value)
        return None

    def _extract_block_ids(self, blocks: Any) -> tuple[int, ...]:
        if blocks is None:
            return ()
        for attr in ("block_ids", "computed_block_ids"):
            value = getattr(blocks, attr, None)
            ids = flatten_block_ids(value)
            if ids:
                return ids
        if hasattr(blocks, "get_block_ids"):
            try:
                ids = flatten_block_ids(blocks.get_block_ids())
                if ids:
                    return ids
            except (TypeError, AttributeError):
                return ()
        if isinstance(blocks, dict):
            for key in ("block_ids", "computed_block_ids"):
                ids = flatten_block_ids(blocks.get(key))
                if ids:
                    return ids
        try:
            return flatten_block_ids(blocks)
        except (TypeError, ValueError):
            return ()

    def _infer_model_id(self, vllm_config: Any) -> str:
        model_config = getattr(vllm_config, "model_config", None)
        for attr in ("model", "model_name", "served_model_name"):
            value = getattr(model_config, attr, None)
            if value is not None:
                return str(value)
        return "unknown"
