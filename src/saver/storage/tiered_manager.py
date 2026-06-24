"""Three-tier storage manager — coordinates GPU/CPU/SSD allocation, migration, and eviction.

Inspired by Dogeheads' TieredStorageManager and HotMigrate's async cache coordinator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from .base import BlockLedger, StorageTier, Tier
from .gpu_tier import GpuTier
from .cpu_tier import CpuTier
from .ssd_tier import SsdTier


@dataclass
class MigrationAction:
    """A migration decision produced by the coordinator."""
    block_id: Any
    source_tier: Tier
    target_tier: Tier
    priority: float  # higher = more urgent
    utility: float   # expected benefit

    @property
    def direction(self) -> str:
        if self.source_tier == Tier.GPU and self.target_tier == Tier.CPU:
            return "GPU→CPU"
        elif self.source_tier == Tier.CPU and self.target_tier == Tier.GPU:
            return "CPU→GPU"
        elif self.source_tier == Tier.CPU and self.target_tier == Tier.SSD:
            return "CPU→SSD"
        elif self.source_tier == Tier.SSD and self.target_tier == Tier.CPU:
            return "SSD→CPU"
        return f"{self.source_tier}→{self.target_tier}"


class TieredStorageManager:
    """Coordinates three storage tiers with migration ledger.

    Admission policy:
      GPU (first-fit) → CPU (first-fit) → SSD (best-effort)
    """

    def __init__(self, gpu_tier: GpuTier, cpu_tier: CpuTier,
                 ssd_tier: Optional[SsdTier] = None):
        self.gpu = gpu_tier
        self.cpu = cpu_tier
        self.ssd = ssd_tier

        # Per-block migration ledger
        self._ledger: dict[Any, BlockLedger] = {}

        # Statistics
        self._total_migrations: int = 0
        self._total_bytes_moved: int = 0
        self._failed_migrations: int = 0

    # ── Block lifecycle ───────────────────────────────────────────

    def register_block(self, block_id: Any, size_bytes: int) -> bool:
        """Admit a new block into the storage system. GPU first, then CPU, then SSD."""
        if block_id in self._ledger:
            return True  # already registered

        ledger = BlockLedger(block_id=block_id, size_bytes=size_bytes,
                             registered_at_ns=time.monotonic_ns())

        # Try GPU first
        alloc = self.gpu.allocate(size_bytes, block_id)
        if alloc is not None:
            ledger.alloc_id = alloc.alloc_id
            ledger.current_tier = Tier.GPU
            self._ledger[block_id] = ledger
            return True

        # Try CPU
        alloc = self.cpu.allocate(size_bytes, block_id)
        if alloc is not None:
            ledger.alloc_id = alloc.alloc_id
            ledger.current_tier = Tier.CPU
            self._ledger[block_id] = ledger
            return True

        # Try SSD
        if self.ssd is not None:
            alloc = self.ssd.allocate(size_bytes, block_id)
            if alloc is not None:
                ledger.alloc_id = alloc.alloc_id
                ledger.current_tier = Tier.SSD
                ledger.ssd_has_payload = True
                self._ledger[block_id] = ledger
                return True

        return False

    def unregister_block(self, block_id: Any) -> bool:
        """Remove a block from all tiers."""
        ledger = self._ledger.pop(block_id, None)
        if ledger is None:
            return False

        if ledger.current_tier == Tier.GPU:
            self.gpu.free(ledger.alloc_id)
        elif ledger.current_tier == Tier.CPU:
            self.cpu.free(ledger.alloc_id)
        elif ledger.current_tier == Tier.SSD and self.ssd is not None:
            self.ssd.free(ledger.alloc_id)

        return True

    def get_tier(self, block_id: Any) -> Optional[Tier]:
        """Get the current tier of a block."""
        ledger = self._ledger.get(block_id)
        return ledger.current_tier if ledger else None

    # ── Migration ─────────────────────────────────────────────────

    def migrate_block(self, block_id: Any, target_tier: Tier) -> bool:
        """Move a block between tiers. Updates ledger atomically."""
        ledger = self._ledger.get(block_id)
        if ledger is None or ledger.current_tier == target_tier:
            return False

        source_tier = self._get_tier(ledger.current_tier)
        dest_tier = self._get_tier(target_tier)
        if source_tier is None or dest_tier is None:
            return False

        # Read data from source
        data: Optional[bytes] = None
        if ledger.current_tier == Tier.SSD and self.ssd is not None:
            data = self.ssd.read_data(ledger.alloc_id)
        # GPU/CPU data movement is handled by vLLM/LMCache at the connector level.
        # Here we only manage the storage bookkeeping.

        # Allocate at destination
        new_alloc = dest_tier.allocate(ledger.size_bytes, block_id)
        if new_alloc is None:
            self._failed_migrations += 1
            return False

        # Write data if available
        if data is not None and target_tier == Tier.SSD and self.ssd is not None:
            self.ssd.write_data(new_alloc.alloc_id, data)

        # Free source
        source_tier.free(ledger.alloc_id)

        # Update ledger
        ledger.alloc_id = new_alloc.alloc_id
        ledger.current_tier = target_tier
        ledger.last_migration_ns = time.monotonic_ns()
        ledger.migration_count += 1
        ledger.ssd_has_payload = (target_tier == Tier.SSD)

        self._total_migrations += 1
        self._total_bytes_moved += ledger.size_bytes
        return True

    def _get_tier(self, tier: Tier) -> Optional[StorageTier]:
        if tier == Tier.GPU:
            return self.gpu
        elif tier == Tier.CPU:
            return self.cpu
        elif tier == Tier.SSD:
            return self.ssd
        return None

    # ── Statistics ────────────────────────────────────────────────

    def get_stats(self) -> dict:
        return dict(
            total_blocks=len(self._ledger),
            total_migrations=self._total_migrations,
            total_bytes_moved=self._total_bytes_moved,
            failed_migrations=self._failed_migrations,
            gpu=self.gpu.get_stats().__dict__,
            cpu=self.cpu.get_stats().__dict__,
            ssd=self.ssd.get_stats().__dict__ if self.ssd else None,
        )
