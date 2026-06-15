"""A single storage tier with fixed capacity and access latency.

Uses OrderedDict to maintain LRU ordering: the leftmost entry is the
least-recently-used (candidate for eviction), the rightmost is the
most-recently-used.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock


@dataclass
class MemoryTier:
    """A fixed-capacity storage tier with per-access latency.

    Attributes:
        name: Human-readable tier name ("gpu", "cpu", "nvme").
        capacity_blocks: Maximum number of KV blocks this tier can hold.
        latency_us: Base access latency in microseconds.
        read_bw_gbps: Read bandwidth in GB/s (for migration cost modelling).
        write_bw_gbps: Write bandwidth in GB/s (for migration cost modelling).
    """

    name: str
    capacity_blocks: int
    latency_us: float
    read_bw_gbps: float = 16.0
    write_bw_gbps: float = 16.0

    # OrderedDict maps block_id -> None for LRU ordering.
    # The key order is the LRU order: leftmost = LRU, rightmost = MRU.
    lru_order: "OrderedDict[int, None]" = field(default_factory=OrderedDict)

    # Separate dict for full block metadata (not stored in OrderedDict values
    # so policies can iterate efficiently).
    blocks: Dict[int, "KVBlock"] = field(default_factory=dict)

    # ---- capacity queries ----

    @property
    def size(self) -> int:
        """Number of blocks currently resident."""
        return len(self.lru_order)

    @property
    def free(self) -> int:
        """Number of free block slots."""
        return max(0, self.capacity_blocks - len(self.lru_order))

    @property
    def is_full(self) -> bool:
        return len(self.lru_order) >= self.capacity_blocks

    # ---- core operations ----

    def contains(self, block_id: int) -> bool:
        return block_id in self.lru_order

    def touch(self, block_id: int) -> None:
        """Move *block_id* to the MRU end (most-recently-used)."""
        if block_id in self.lru_order:
            self.lru_order.move_to_end(block_id, last=True)

    def insert(self, block: "KVBlock") -> Optional["KVBlock"]:
        """Insert a block into this tier.

        If the tier is at capacity, the LRU block is evicted and returned.
        Otherwise returns None.

        The newly inserted block becomes the MRU entry.
        """
        # Remove stale entry if re-inserting (shouldn't happen in normal flow)
        self.lru_order.pop(block.block_id, None)
        self.blocks.pop(block.block_id, None)

        self.lru_order[block.block_id] = None
        self.blocks[block.block_id] = block

        if len(self.lru_order) > self.capacity_blocks:
            # Evict the LRU block (leftmost)
            evicted_id, _ = self.lru_order.popitem(last=False)
            evicted = self.blocks.pop(evicted_id, None)
            return evicted

        return None

    def remove(self, block_id: int) -> Optional["KVBlock"]:
        """Remove and return a block by id.  Returns None if not present."""
        self.lru_order.pop(block_id, None)
        return self.blocks.pop(block_id, None)

    def peek_lru(self) -> Optional[int]:
        """Return the block_id of the LRU entry without evicting it."""
        if not self.lru_order:
            return None
        return next(iter(self.lru_order))

    def peek_mru(self) -> Optional[int]:
        """Return the block_id of the MRU entry."""
        if not self.lru_order:
            return None
        return next(reversed(self.lru_order))

    def get_block(self, block_id: int) -> Optional["KVBlock"]:
        """Return block metadata without changing LRU order."""
        return self.blocks.get(block_id)

    # ---- migration cost ----

    def transfer_time_us(self, size_bytes: float, *, direction: str = "read") -> float:
        """Estimated time to transfer *size_bytes* into or out of this tier.

        Args:
            size_bytes: Number of bytes to transfer.
            direction: 'read' (from this tier) or 'write' (to this tier).

        Returns:
            Transfer time in microseconds.
        """
        bw = self.read_bw_gbps if direction == "read" else self.write_bw_gbps
        if bw <= 0:
            return float("inf")
        # GB/s → bytes/μs: 1 GB/s = 1000 bytes/μs
        return size_bytes / (bw * 1000.0)

    def __repr__(self) -> str:
        return (
            f"MemoryTier({self.name!r}, capacity={self.capacity_blocks}, "
            f"used={self.size}, latency={self.latency_us}us)"
        )
