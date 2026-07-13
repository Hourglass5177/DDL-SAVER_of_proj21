"""SAVER coordinator — orchestrates storage, eviction, and migration across tiers.

Uses SAVERCatalog as the single source of truth for block state, and
CpuTensorPayloadStore for CPU usage tracking.  This eliminates the
dual-accounting problem where TieredStorageManager and CpuTensorPayloadStore
held independent views of the same blocks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

from src.saver.storage.base import Tier
from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.scoring.features import (
    TOKEN_T0_BOUNDARY,
    TOKEN_PREFIX_BOUNDARY,
    TOKEN_BODY_BOUNDARY,
)


class SAVERCoordinator:
    """Top-level coordinator for the SAVER multi-tier storage system.

    In v2, the coordinator reads block state directly from
    ``SAVERCatalog`` (class-level shared) and CPU usage from
    ``CpuTensorPayloadStore`` (class-level shared).  This avoids the
    dual-accounting problem where ``TieredStorageManager`` and
    ``CpuTensorPayloadStore`` held disconnected views.

    Orchestrates:
    - Forced periodic eviction (Ghost+FTRL feedback loop)
    - Pressure-driven eviction (when CPU pool nears capacity)
    - Statistics collection via SAVERMetrics
    """

    def __init__(self,
                 eviction: Optional[SAVEREvictionEngine] = None,
                 *,
                 cpu_pressure_blocks: int = 10,
                 force_eviction_interval: int = 0,
                 force_eviction_ratio: float = 0.50,
                 protection_steps: int = 1,
                 gpu_memory_utilization: float = 0.50,
                 demote_callback: Callable[[str], int] | None = None):
        self.eviction = eviction or SAVEREvictionEngine()

        # Pressure threshold (catalog block count, not bytes)
        self.cpu_pressure_blocks: int = cpu_pressure_blocks

        # Forced periodic eviction — keeps Ghost+FTRL feedback alive
        self._force_eviction_interval: int = force_eviction_interval
        self._force_eviction_ratio: float = force_eviction_ratio

        # Minimum steps a block must exist before being eviction-eligible
        self._protection_steps: int = protection_steps

        # At low GPU utilization, the CPU pool is under extreme pressure
        # and Ghost+FTRL has too many candidates to learn effectively.
        # Switch to deterministic LRU for reliable prefix-block protection.
        self._use_lru_eviction: bool = gpu_memory_utilization < 0.45
        # Tensor movement belongs to the connector/data plane.  The
        # coordinator may request a demotion, but must never manufacture an
        # SSD_READY state without a successful payload migration.
        self._demote_callback = demote_callback

        # State
        self._current_step: int = 0

        # Per-block metadata (token_start, block_id, etc.)
        self.block_meta: dict[Any, dict] = {}
    # ── Block lifecycle ───────────────────────────────────────────

    def on_block_created(self, block_id: Any, size_bytes: int = 0,
                         metadata: dict = None) -> None:
        """Record block metadata for eviction scoring."""
        if metadata:
            block_metadata = dict(metadata)
            block_metadata.setdefault("created_at_step", self._current_step)
            block_metadata.setdefault("access_count", 0)
            block_metadata.setdefault("last_access_step", self._current_step)
            self.block_meta[block_id] = block_metadata

    def on_block_accessed(self, block_id: Any) -> None:
        """Record a block access for eviction scoring."""
        self._current_step += 1
        meta = self.block_meta.get(block_id, {})
        meta["access_count"] = int(meta.get("access_count", 0)) + 1
        meta["last_access_step"] = self._current_step
        self.eviction.on_access(block_id, meta)

    # ── Periodic maintenance ──────────────────────────────────────

    def step(self) -> int:
        """Run one scheduler step. Returns number of blocks evicted.

        Two triggers:
        1. **Pressure-driven** — when CpuTensorPayloadStore usage exceeds
           ``cpu_high_watermark``, evict ~10% of CPU blocks.
        2. **Forced periodic** — every ``_force_eviction_interval`` steps,
           evict ``_force_eviction_ratio`` of blocks to ensure Ghost+FTRL
           feedback signals keep flowing.
        """
        self._current_step += 1
        evicted_total = 0

        # ── Pressure-driven: evict when enough blocks in catalog ──
        # Use catalog block count (synchronous) instead of payload store
        # bytes (asynchronous — may lag behind).
        catalog = _get_catalog()
        if catalog is not None:
            cpu_blocks = len(catalog.list_blocks_by_tier(Tier.CPU))
            if cpu_blocks >= self.cpu_pressure_blocks:
                evicted_total += self._evict_tier(Tier.CPU, forced=False)

        # ── Forced periodic eviction (Ghost+FTRL feedback) ──
        if (self._force_eviction_interval > 0
                and self._current_step % self._force_eviction_interval == 0):
            evicted_total += self._evict_tier(Tier.CPU, forced=True)

        return evicted_total

    def _evict_tier(self, tier: Tier, forced: bool) -> int:
        """Evict blocks from a tier using SAVER scoring."""
        catalog = _get_catalog()
        payload_store = _get_payload_store()
        if catalog is None:
            return 0

        # Collect evictable candidates from the catalog.
        # Group by _base key_ (strip |layer.N suffix) so eviction
        # decisions are per-block, not per-layer.  This means each
        # evicted block produces 1 ghost-hit opportunity, not 28.
        blocks_in_tier = catalog.list_blocks_by_tier(tier)
        if not blocks_in_tier:
            return 0

        # Catalog keys are BlockKey.storage_key() format (no |layer.N suffix).
        # They already represent whole blocks — no grouping needed.

        by_base: dict[str, list] = {}
        for block_key, record in blocks_in_tier:
            meta = self.block_meta.get(block_key, {})
            meta.setdefault('token_start', record.token_start or 0)
            created_at = meta.get('created_at_step', 0)
            token_start = meta.get('token_start', 0)

            # Graduated protection: t0 blocks (ts<64) are critical for
            # exact_match — they carry the prompt prefix that generates
            # the first output tokens.  5x protection makes them survive
            # the entire test.  Later prefix blocks (64-255) get 3x —
            # strong but may eventually be evicted, generating ghost
            # hits for FTRL learning.
            if token_start < TOKEN_T0_BOUNDARY:
                min_age = self._protection_steps * 5   # t0: virtually never evicted
            elif token_start < TOKEN_PREFIX_BOUNDARY:
                min_age = self._protection_steps * 3   # prefix: strong but ghost-capable
            elif token_start < TOKEN_BODY_BOUNDARY:
                min_age = self._protection_steps * 2   # body: moderate protection
            else:
                min_age = self._protection_steps       # decode: most evictable

            if self._current_step - created_at < min_age:
                continue
            by_base.setdefault(block_key, []).append((block_key, meta))

        if not by_base:
            return 0

        # Score each base key (use first layer's metadata)
        base_candidates = []
        for base, layer_entries in by_base.items():
            _, meta = layer_entries[0]
            meta.setdefault('token_count', 16)
            meta.setdefault('ref_count', 0)
            meta.setdefault('access_count', 0)
            base_candidates.append((base, meta))

        n_evict = max(1, int(len(base_candidates) * self._force_eviction_ratio))

        # Fix 2C: At low GPU utilization, use deterministic LRU instead of
        # Ghost+FTRL scoring.  The online learner has too many candidates
        # and too few steps to converge; LRU with graduated protection
        # (above) reliably preserves shared-prefix blocks.
        if self._use_lru_eviction:
            # Sort: decode (large token_start) first, then oldest first.
            base_candidates.sort(key=lambda x: (
                -(x[1].get('token_start', 0) or 0),
                -(x[1].get('created_at_step', 0) or 0),
            ))
            victims = [bc[0] for bc in base_candidates[:n_evict]]
        else:
            victims = self.eviction.select_victims(
                base_candidates, n_evict, tier,
                finished_ids=set(),
            )

        # Execute: demote/evict ALL layers of each victim base key
        evicted = 0
        successful: list[tuple[str, dict]] = []
        for base_key in victims:
            for block_key, _meta in by_base.get(base_key, []):
                moved_bytes = 0
                if self._demote_callback is not None:
                    try:
                        moved_bytes = self._demote_callback(block_key)
                    except Exception:
                        moved_bytes = 0
                if moved_bytes > 0:
                    evicted += 1
                    successful.append((base_key, _meta))
                    try:
                        from src.saver.telemetry.metrics_collector import SAVERMetrics
                        SAVERMetrics.record_demote("CPU", moved_bytes)
                    except Exception:
                        pass
                elif self._demote_callback is None and catalog.force_evict(block_key):
                    evicted += 1
                    successful.append((base_key, _meta))
                    if payload_store is not None:
                        _drop_payload_block(payload_store, block_key)
                    self.block_meta.pop(block_key, None)

        # Record only committed physical outcomes, once per logical block.
        if successful:
            for base, meta in successful:
                self.eviction.record_eviction(base, meta)
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                for base, meta in successful:
                    SAVERMetrics.record_eviction(base, forced=forced)
            except Exception:
                pass

        return evicted

    def get_stats(self) -> dict:
        return dict(
            step=self._current_step,
            eviction=self.eviction.get_stats(),
            block_meta_size=len(self.block_meta),
        )


# ═══════════════════════════════════════════════════════════════════
# Internal helpers — access class-level shared state
# ═══════════════════════════════════════════════════════════════════

def _get_catalog():
    try:
        from src.saver.runtime.catalog import SAVERCatalog
        return SAVERCatalog()  # instance needed for classmethod access
    except Exception:
        return None


def _get_payload_store():
    try:
        from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
        # Access class-level state via a dummy instance
        return CpuTensorPayloadStore()
    except Exception:
        return None


def _cpu_payload_usage() -> float:
    """Return CPU payload store usage ratio (0.0–1.0)."""
    try:
        store = _get_payload_store()
        if store is None:
            return 0.0
        stats = store.__class__.stats()
        cap = stats.get("capacity_bytes", 1)
        used = stats.get("used_bytes", 0)
        return used / max(1, cap)
    except Exception:
        return 0.0


def _drop_payload_block(store, block_key: str) -> None:
    """Remove a block from the CPU payload store."""
    try:
        store.__class__._drop_block(block_key)
    except Exception:
        pass
