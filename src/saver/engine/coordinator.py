"""SAVER coordinator — orchestrates storage, eviction, and migration across tiers.

Inspired by HotMigrate's async cache coordinator and Dogeheads' CacheCoordinator.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from src.saver.storage.base import Tier
from src.saver.storage.tiered_manager import TieredStorageManager, MigrationAction
from src.saver.engine.eviction import SAVEREvictionEngine


class SAVERCoordinator:
    """Top-level coordinator for the SAVER multi-tier storage system.

    Orchestrates:
    - Block admission (GPU → CPU → SSD cascade)
    - Migration scheduling (based on SAVER scoring and tier pressure)
    - Eviction (when any tier is near capacity)
    - Statistics collection
    """

    def __init__(self, storage: TieredStorageManager,
                 eviction: Optional[SAVEREvictionEngine] = None):
        self.storage = storage
        self.eviction = eviction or SAVEREvictionEngine()

        # Pressure thresholds (dual-watermark hysteresis)
        self.gpu_high_watermark: float = 0.90
        self.gpu_low_watermark: float = 0.70
        self.cpu_high_watermark: float = 0.90
        self.cpu_low_watermark: float = 0.70

        # State
        self._evicting_gpu: bool = False
        self._evicting_cpu: bool = False
        self._current_step: int = 0

        # Per-block metadata (token_start, request_phase, etc.)
        self._block_meta: dict[Any, dict] = {}

    # ── Block lifecycle ───────────────────────────────────────────

    def on_block_created(self, block_id: Any, size_bytes: int = 0,
                         metadata: dict = None) -> bool:
        """Admit a new block into the system."""
        if metadata:
            self._block_meta[block_id] = metadata
        return self.storage.register_block(block_id, size_bytes)

    def on_block_accessed(self, block_id: Any) -> None:
        """Record a block access for eviction scoring."""
        self._current_step += 1
        meta = self._block_meta.get(block_id, {})
        self.eviction.on_access(block_id, meta)

    def on_block_freed(self, block_id: Any) -> bool:
        """Remove a block from all tiers."""
        self._block_meta.pop(block_id, None)
        return self.storage.unregister_block(block_id)

    # ── Periodic maintenance ──────────────────────────────────────

    def step(self) -> list[MigrationAction]:
        """Run one scheduler step: check pressure, trigger eviction/migration."""
        self._current_step += 1
        actions: list[MigrationAction] = []

        # Check GPU pressure
        gpu_stats = self.storage.gpu.get_stats()
        if gpu_stats.capacity_bytes > 0:
            gpu_usage = gpu_stats.used_bytes / gpu_stats.capacity_bytes
            if gpu_usage > self.gpu_high_watermark and not self._evicting_gpu:
                self._evicting_gpu = True
                actions.extend(self._evict_tier(Tier.GPU))
            elif gpu_usage < self.gpu_low_watermark and self._evicting_gpu:
                self._evicting_gpu = False

        # Check CPU pressure
        cpu_stats = self.storage.cpu.get_stats()
        cpu_usage = cpu_stats.used_bytes / max(1, cpu_stats.capacity_bytes)
        if cpu_usage > self.cpu_high_watermark and not self._evicting_cpu:
            self._evicting_cpu = True
            actions.extend(self._evict_tier(Tier.CPU))
        elif cpu_usage < self.cpu_low_watermark and self._evicting_cpu:
            self._evicting_cpu = False

        return actions

    def _evict_tier(self, tier: Tier) -> list[MigrationAction]:
        """Evict blocks from a tier using SAVER scoring."""
        actions: list[MigrationAction] = []

        # Collect evictable candidates with metadata
        candidates = []
        for bid, ledger in self.storage._ledger.items():
            if ledger.current_tier != tier:
                continue
            meta = self._block_meta.get(bid, {})
            meta.setdefault('token_start', 0)
            meta.setdefault('token_count', 16)
            meta.setdefault('ref_count', 0)
            meta.setdefault('access_count', 0)
            meta.setdefault('request_id', '')
            candidates.append((bid, meta))

        if not candidates:
            return actions

        # Determine how many to evict
        tier_obj = self.storage._get_tier(tier)
        if tier_obj is None:
            return actions
        n_evict = max(1, len(candidates) // 8)  # evict ~12.5% of blocks

        victims = self.eviction.select_victims(
            candidates, n_evict, tier,
            finished_ids=set(),  # TODO: track finished request IDs
        )

        # Generate migration actions
        downgrade = (Tier.CPU if tier == Tier.GPU else Tier.SSD
                     if tier == Tier.CPU else None)
        if downgrade is None:
            return actions

        for bid in victims:
            score = self.eviction._score(bid,
                                         self._block_meta.get(bid, {}),
                                         set())
            actions.append(MigrationAction(
                block_id=bid,
                source_tier=tier,
                target_tier=downgrade,
                priority=score,
                utility=score,
            ))

        return actions

    def get_stats(self) -> dict:
        return dict(
            step=self._current_step,
            storage=self.storage.get_stats(),
            eviction=self.eviction.get_stats(),
            evicting_gpu=self._evicting_gpu,
            evicting_cpu=self._evicting_cpu,
        )
