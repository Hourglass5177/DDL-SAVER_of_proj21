"""Storage tier abstract base class — defines the interface for GPU/CPU/SSD tiers.

Inspired by Dogeheads/KVHC and HotMigrate designs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Optional


class Tier(IntEnum):
    GPU = 0
    CPU = 1
    SSD = 2


class BlockResidencyState(str, Enum):
    """Lifecycle state for a logical KV block."""

    RESIDENT = "resident"
    IN_TRANSIT_UP = "in_transit_up"
    IN_TRANSIT_DOWN = "in_transit_down"
    EVICTED = "evicted"


@dataclass
class AllocInfo:
    """Metadata for a single allocation within a storage tier."""
    alloc_id: int          # unique allocation id
    block_id: Any          # logical block identifier
    offset: int            # byte offset within the tier
    size: int              # allocated size in bytes
    tier: Tier             # which tier this allocation belongs to


@dataclass
class BlockLedger:
    """Complete migration audit trail for a single block.

    Inspired by Dogeheads' BlockLedger design.
    """
    block_id: Any
    alloc_id: int = -1
    size_bytes: int = 0
    current_tier: Tier = Tier.GPU
    gpu_device: int = 0
    ssd_has_payload: bool = False
    residency_state: BlockResidencyState = BlockResidencyState.RESIDENT
    sealed: bool = True
    writable_tail: bool = False
    generation: int = 0
    pending_transfer_id: int | None = None
    source_tier: Tier | None = None
    target_tier: Tier | None = None
    registered_at_ns: int = 0
    last_migration_ns: int = 0
    migration_count: int = 0


@dataclass
class TierStats:
    """Runtime statistics for a storage tier."""
    capacity_bytes: int = 0
    used_bytes: int = 0
    reserved_bytes: int = 0
    free_bytes: int = 0
    block_count: int = 0
    fragmentation_pct: float = 0.0
    allocation_failures: int = 0


class StorageTier(ABC):
    """Abstract base for all storage tiers.

    Each tier manages a contiguous memory region and provides
    allocate/free/compact operations. Inspired by Dogeheads' StorageTier ABC.
    """

    def __init__(self, capacity_bytes: int, tier: Tier):
        self.capacity_bytes = capacity_bytes
        self.tier = tier
        self._free_list: list[AllocInfo] = []
        self._allocations: dict[int, AllocInfo] = {}
        self._alloc_counter: int = 0
        self._allocation_failures: int = 0
        self._reserved_bytes: int = 0

    @abstractmethod
    def allocate(self, size_bytes: int, block_id: Any) -> Optional[AllocInfo]:
        """Allocate space for a block. Returns AllocInfo or None if full."""
        ...

    @abstractmethod
    def free(self, alloc_id: int) -> bool:
        """Free a previously allocated block."""
        ...

    @abstractmethod
    def compact(self) -> int:
        """Defragment the tier. Returns bytes freed/consolidated."""
        ...

    @property
    def used_bytes(self) -> int:
        return sum(a.size for a in self._allocations.values())

    @property
    def reserved_bytes(self) -> int:
        return self._reserved_bytes

    @property
    def free_bytes(self) -> int:
        return self.capacity_bytes - self.used_bytes - self._reserved_bytes

    def reserve(self, size_bytes: int) -> bool:
        """Reserve capacity for an in-flight migration target."""
        if size_bytes <= 0:
            return False
        if size_bytes > self.free_bytes:
            self._allocation_failures += 1
            return False
        self._reserved_bytes += size_bytes
        return True

    def release_reservation(self, size_bytes: int) -> None:
        """Release previously reserved capacity."""
        if size_bytes <= 0:
            return
        self._reserved_bytes = max(0, self._reserved_bytes - size_bytes)

    @property
    def fragmentation_pct(self) -> float:
        if not self._free_list:
            return 0.0
        largest = max(f.size for f in self._free_list)
        total_free = sum(f.size for f in self._free_list)
        return (1.0 - largest / max(1, total_free)) * 100.0

    def get_stats(self) -> TierStats:
        return TierStats(
            capacity_bytes=self.capacity_bytes,
            used_bytes=self.used_bytes,
            reserved_bytes=self._reserved_bytes,
            free_bytes=self.free_bytes,
            block_count=len(self._allocations),
            fragmentation_pct=self.fragmentation_pct,
            allocation_failures=self._allocation_failures,
        )

    def _merge_free_list(self) -> None:
        """Sort and merge adjacent free blocks."""
        if len(self._free_list) < 2:
            return
        self._free_list.sort(key=lambda a: a.offset)
        merged: list[AllocInfo] = [self._free_list[0]]
        for free in self._free_list[1:]:
            last = merged[-1]
            if last.offset + last.size == free.offset:
                last.size += free.size
            else:
                merged.append(free)
        self._free_list = merged
