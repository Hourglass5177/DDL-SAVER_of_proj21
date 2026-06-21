"""A single storage tier with fixed capacity and access latency.

Uses OrderedDict to maintain LRU ordering: the leftmost entry is the
least-recently-used (candidate for eviction), the rightmost is the
most-recently-used.

Supports two capacity modes:
  - Block-count mode (default): capacity_blocks determines how many
    blocks fit.  Backward-compatible with existing behavior.
  - Byte-capacity mode: capacity_bytes determines the total byte
    budget.  Compressed blocks consume fewer bytes, so more of them
    fit before eviction is triggered.  Enabled when capacity_bytes
    is set to a positive value.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.model.config import ModelConfig


@dataclass
class MemoryTier:
    """A fixed-capacity storage tier with per-access latency.

    Attributes:
        name: Human-readable tier name ("gpu", "cpu", "nvme").
        capacity_blocks: Maximum number of KV blocks this tier can hold
            (used when capacity_bytes is None).
        latency_us: Base access latency in microseconds.
        read_bw_gbps: Read bandwidth in GB/s (for migration cost modelling).
        write_bw_gbps: Write bandwidth in GB/s (for migration cost modelling).
        capacity_bytes: If set, capacity is measured in bytes instead of
            blocks.  Compressed blocks occupy fewer bytes, allowing more
            blocks to fit before eviction.
    """

    name: str
    capacity_blocks: int
    latency_us: float
    read_bw_gbps: float = 16.0
    write_bw_gbps: float = 16.0
    capacity_bytes: int | None = None  # None → block-count mode

    # OrderedDict maps block_id -> None for LRU ordering.
    # The key order is the LRU order: leftmost = LRU, rightmost = MRU.
    lru_order: "OrderedDict[int, None]" = field(default_factory=OrderedDict)

    # Separate dict for full block metadata (not stored in OrderedDict values
    # so policies can iterate efficiently).
    blocks: Dict[int, "KVBlock"] = field(default_factory=dict)

    # ── internal byte tracking ──
    _current_bytes: int = field(default=0, repr=False)
    _model_cfg: Optional["ModelConfig"] = field(default=None, repr=False)

    # ── model binding ──

    def set_model(self, model_cfg: "ModelConfig") -> None:
        """Bind a model configuration so byte sizes can be computed."""
        self._model_cfg = model_cfg

    @property
    def use_byte_capacity(self) -> bool:
        """Whether this tier uses byte-based capacity."""
        return self.capacity_bytes is not None and self.capacity_bytes > 0

    # ── capacity queries ──

    @property
    def size(self) -> int:
        """Number of blocks currently resident."""
        return len(self.lru_order)

    @property
    def size_bytes(self) -> int:
        """Total bytes currently consumed by resident blocks."""
        if self._model_cfg is not None:
            return sum(
                b.size_bytes(self._model_cfg) for b in self.blocks.values()
            )
        return self._current_bytes

    @property
    def free(self) -> int:
        """Number of free block slots (block-count mode) or free bytes (byte mode)."""
        if self.use_byte_capacity:
            return max(0, self.capacity_bytes - self.size_bytes)
        return max(0, self.capacity_blocks - len(self.lru_order))

    @property
    def free_blocks_equivalent(self) -> float:
        """Approximate number of uncompressed blocks that would still fit."""
        if not self.use_byte_capacity or self._model_cfg is None:
            return float(self.free)
        bytes_per_block = self._model_cfg.bytes_per_block
        if bytes_per_block <= 0:
            return 0.0
        return self.free / bytes_per_block

    @property
    def is_full(self) -> bool:
        """Whether the tier is at capacity.

        In byte mode, checks total bytes ≥ capacity_bytes.
        In block-count mode, checks block count ≥ capacity_blocks.
        """
        if self.use_byte_capacity:
            return self.size_bytes >= self.capacity_bytes
        return len(self.lru_order) >= self.capacity_blocks

    @property
    def utilization_pct(self) -> float:
        """Utilization percentage (0-100)."""
        if self.use_byte_capacity:
            if self.capacity_bytes <= 0:
                return 100.0
            return min(100.0, 100.0 * self.size_bytes / self.capacity_bytes)
        if self.capacity_blocks <= 0:
            return 100.0
        return min(100.0, 100.0 * len(self.lru_order) / self.capacity_blocks)

    # ── core operations ──

    def contains(self, block_id: int) -> bool:
        return block_id in self.lru_order

    def touch(self, block_id: int) -> None:
        """Move *block_id* to the MRU end (most-recently-used)."""
        if block_id in self.lru_order:
            self.lru_order.move_to_end(block_id, last=True)

    def _block_bytes(self, block: "KVBlock") -> int:
        """Compute byte footprint of *block* using bound model config."""
        if self._model_cfg is not None:
            return block.size_bytes(self._model_cfg)
        return 0

    def insert(self, block: "KVBlock") -> Optional["KVBlock"]:
        """Insert a block into this tier.

        If the tier is at capacity (blocks or bytes), the LRU block is
        evicted and returned.  Otherwise returns None.

        In byte-capacity mode, a compressed block occupies fewer bytes,
        so more blocks can fit before eviction triggers.
        """
        # Remove stale entry if re-inserting (shouldn't happen in normal flow)
        self.lru_order.pop(block.block_id, None)
        old = self.blocks.pop(block.block_id, None)
        if old is not None:
            self._current_bytes -= self._block_bytes(old)

        self.lru_order[block.block_id] = None
        self.blocks[block.block_id] = block
        self._current_bytes += self._block_bytes(block)

        if self.use_byte_capacity:
            # Byte-based: evict if total bytes exceed capacity
            if self.size_bytes > self.capacity_bytes and self.lru_order:
                evicted_id, _ = self.lru_order.popitem(last=False)
                evicted = self.blocks.pop(evicted_id, None)
                if evicted is not None:
                    self._current_bytes -= self._block_bytes(evicted)
                return evicted
        else:
            # Block-count-based: evict if over block limit
            if len(self.lru_order) > self.capacity_blocks:
                evicted_id, _ = self.lru_order.popitem(last=False)
                evicted = self.blocks.pop(evicted_id, None)
                if evicted is not None:
                    self._current_bytes -= self._block_bytes(evicted)
                return evicted

        return None

    def remove(self, block_id: int) -> Optional["KVBlock"]:
        """Remove and return a block by id.  Returns None if not present."""
        self.lru_order.pop(block_id, None)
        block = self.blocks.pop(block_id, None)
        if block is not None:
            self._current_bytes -= self._block_bytes(block)
        return block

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

    # ── migration cost ──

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
        if self.use_byte_capacity:
            return (
                f"MemoryTier({self.name!r}, capacity={self.capacity_bytes}B, "
                f"used={self.size_bytes}B ({self.size} blocks), "
                f"latency={self.latency_us}us)"
            )
        return (
            f"MemoryTier({self.name!r}, capacity={self.capacity_blocks} blocks, "
            f"used={self.size}, latency={self.latency_us}us)"
        )
