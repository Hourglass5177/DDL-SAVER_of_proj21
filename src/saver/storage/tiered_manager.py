"""Three-tier storage manager — coordinates GPU/CPU/SSD allocation, migration, and eviction.

Inspired by tiered storage and async cache coordinator designs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from .base import BlockLedger, BlockResidencyState, StorageTier, Tier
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
        if self.ssd is not None:
            for alloc in self.ssd.list_allocations():
                self._ledger[alloc.block_id] = BlockLedger(
                    block_id=alloc.block_id,
                    alloc_id=alloc.alloc_id,
                    size_bytes=alloc.size,
                    current_tier=Tier.SSD,
                    ssd_has_payload=True,
                    registered_at_ns=time.monotonic_ns(),
                )

        # Statistics
        self._total_migrations: int = 0
        self._total_bytes_moved: int = 0
        self._failed_migrations: int = 0

    # ── Block lifecycle ───────────────────────────────────────────

    def register_block(
        self,
        block_id: Any,
        size_bytes: int,
        preferred_tier: Tier | None = None,
    ) -> bool:
        """Admit a new block into the storage system.

        By default admission cascades GPU → CPU → SSD. ``preferred_tier`` is
        used by connector-owned external payloads that should not allocate a
        vLLM GPU block.
        """
        if block_id in self._ledger:
            return True  # already registered

        ledger = BlockLedger(block_id=block_id, size_bytes=size_bytes,
                             registered_at_ns=time.monotonic_ns())

        if preferred_tier is not None:
            tier_obj = self._get_tier(preferred_tier)
            if tier_obj is None:
                return False
            alloc = tier_obj.allocate(size_bytes, block_id)
            if alloc is None:
                return False
            ledger.alloc_id = alloc.alloc_id
            ledger.current_tier = preferred_tier
            ledger.ssd_has_payload = preferred_tier == Tier.SSD
            self._ledger[block_id] = ledger
            return True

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
        if ledger.pending_transfer_id is not None:
            ledger.pending_transfer_id = None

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

    def get_ledger(self, block_id: Any) -> Optional[BlockLedger]:
        """Return the audit ledger for a block."""
        return self._ledger.get(block_id)

    def seal_block(self, block_id: Any) -> bool:
        """Mark a block immutable and eligible for migration."""
        ledger = self._ledger.get(block_id)
        if ledger is None:
            return False
        ledger.sealed = True
        ledger.writable_tail = False
        return True

    def mark_tail_block(self, block_id: Any) -> bool:
        """Mark a block as the open writable tail, making it non-migratable."""
        ledger = self._ledger.get(block_id)
        if ledger is None:
            return False
        ledger.sealed = False
        ledger.writable_tail = True
        return True

    def is_migratable(self, block_id: Any) -> bool:
        """Return whether a block is currently safe to move."""
        ledger = self._ledger.get(block_id)
        if ledger is None:
            return False
        return (
            ledger.residency_state == BlockResidencyState.RESIDENT
            and ledger.sealed
            and not ledger.writable_tail
            and ledger.pending_transfer_id is None
        )

    # ── Migration ─────────────────────────────────────────────────

    def migrate_block(self, block_id: Any, target_tier: Tier) -> bool:
        """Move a block between tiers. Updates ledger atomically."""
        ledger = self._ledger.get(block_id)
        if ledger is None or ledger.current_tier == target_tier:
            return False
        if not self.is_migratable(block_id):
            return False

        source_tier = self._get_tier(ledger.current_tier)
        dest_tier = self._get_tier(target_tier)
        if source_tier is None or dest_tier is None:
            return False

        source_alloc_id = ledger.alloc_id
        source_tier_id = ledger.current_tier
        previous_generation = ledger.generation
        payload = self.read_payload(block_id)
        transfer_id = previous_generation + 1

        if not dest_tier.reserve(ledger.size_bytes):
            self._failed_migrations += 1
            return False

        reservation_active = True
        new_alloc = None
        ledger.residency_state = (
            BlockResidencyState.IN_TRANSIT_UP
            if target_tier < source_tier_id
            else BlockResidencyState.IN_TRANSIT_DOWN
        )
        ledger.pending_transfer_id = transfer_id
        ledger.source_tier = source_tier_id
        ledger.target_tier = target_tier

        try:
            dest_tier.release_reservation(ledger.size_bytes)
            reservation_active = False
            new_alloc = dest_tier.allocate(ledger.size_bytes, block_id)
            if new_alloc is None:
                raise MemoryError(f"Unable to allocate {ledger.size_bytes} bytes in {target_tier}")

            if payload is not None and not self._write_payload_to_tier(
                target_tier, new_alloc.alloc_id, payload
            ):
                raise RuntimeError(f"Unable to write payload for block {block_id} to {target_tier}")

            source_tier.free(source_alloc_id)

            ledger.alloc_id = new_alloc.alloc_id
            ledger.current_tier = target_tier
            ledger.last_migration_ns = time.monotonic_ns()
            ledger.migration_count += 1
            ledger.generation = transfer_id
            ledger.ssd_has_payload = (target_tier == Tier.SSD and payload is not None)
            ledger.residency_state = BlockResidencyState.RESIDENT
            ledger.pending_transfer_id = None
            ledger.source_tier = None
            ledger.target_tier = None

            self._total_migrations += 1
            self._total_bytes_moved += ledger.size_bytes
            return True
        except Exception:
            if reservation_active:
                dest_tier.release_reservation(ledger.size_bytes)
            if new_alloc is not None:
                dest_tier.free(new_alloc.alloc_id)
            ledger.alloc_id = source_alloc_id
            ledger.current_tier = source_tier_id
            ledger.generation = previous_generation
            ledger.residency_state = BlockResidencyState.RESIDENT
            ledger.pending_transfer_id = None
            ledger.source_tier = None
            ledger.target_tier = None
            self._failed_migrations += 1
            return False

    def write_payload(self, block_id: Any, payload: bytes) -> bool:
        """Write bytes payload to the block's current tier."""
        ledger = self._ledger.get(block_id)
        if ledger is None:
            return False
        return self._write_payload_to_tier(ledger.current_tier, ledger.alloc_id, payload)

    def read_payload(self, block_id: Any) -> Optional[bytes]:
        """Read bytes payload from the block's current tier."""
        ledger = self._ledger.get(block_id)
        if ledger is None:
            return None
        tier = self._get_tier(ledger.current_tier)
        if tier is None or not hasattr(tier, "read_data"):
            return None
        return tier.read_data(ledger.alloc_id)  # type: ignore[attr-defined]

    def _write_payload_to_tier(self, tier_id: Tier, alloc_id: int, payload: bytes) -> bool:
        tier = self._get_tier(tier_id)
        if tier is None or not hasattr(tier, "write_data"):
            return False
        return bool(tier.write_data(alloc_id, bytes(payload)))  # type: ignore[attr-defined]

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
