"""Three-tier memory hierarchy: GPU → CPU → NVMe.

Models the placement and movement of KV blocks across heterogeneous
storage tiers with bandwidth-constrained migration costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from src.simulator.memory.tier import MemoryTier

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.model.config import ModelConfig


# Tier indices
GPU = 0
CPU = 1
NVME = 2


def tier_name(index: int) -> str:
    """Return a human-readable name for a tier index."""
    return {GPU: "gpu", CPU: "cpu", NVME: "nvme"}.get(index, f"tier-{index}")


@dataclass
class MemoryHierarchy:
    """Three-tier storage hierarchy for KV Cache management.

    Tier 0 (GPU):  Fastest, smallest — HBM / VRAM.
    Tier 1 (CPU):  Medium — system DRAM.
    Tier 2 (NVMe): Slowest, largest — SSD storage.

    Tracks the location of every block and provides helpers for
    migration cost calculation.
    """

    tiers: List[MemoryTier] = field(default_factory=list)
    _block_location: Dict[int, int] = field(default_factory=dict)  # block_id → tier_idx
    _block_data: Dict[int, "KVBlock"] = field(default_factory=dict)  # all known blocks
    _model_cfg: Optional["ModelConfig"] = None

    def __post_init__(self) -> None:
        if not self.tiers:
            self.tiers = [
                MemoryTier(name="gpu", capacity_blocks=128, latency_us=1.0,
                           read_bw_gbps=1500.0, write_bw_gbps=1500.0),
                MemoryTier(name="cpu", capacity_blocks=1024, latency_us=20.0,
                           read_bw_gbps=16.0, write_bw_gbps=16.0),
                MemoryTier(name="nvme", capacity_blocks=4096, latency_us=200.0,
                           read_bw_gbps=4.0, write_bw_gbps=3.0),
            ]

    def set_model(self, model_cfg: "ModelConfig") -> None:
        """Bind a model configuration for byte-size calculations."""
        self._model_cfg = model_cfg
        # Propagate to tiers so they can compute per-block byte sizes
        for tier in self.tiers:
            tier.set_model(model_cfg)

    @property
    def bytes_per_block(self) -> float:
        """Bytes per cross-layer block for the current model."""
        if self._model_cfg is None:
            return 8.0 * 1024 * 1024  # ~8 MB default
        return float(self._model_cfg.bytes_per_block)

    # ---- location queries ----

    def locate(self, block_id: int) -> Optional[int]:
        """Return the tier index where *block_id* resides, or None."""
        return self._block_location.get(block_id)

    def get_block(self, block_id: int) -> Optional["KVBlock"]:
        """Return block metadata regardless of which tier it's in."""
        return self._block_data.get(block_id)

    def is_cached(self, block_id: int) -> bool:
        """Whether the block exists anywhere in the hierarchy."""
        return block_id in self._block_location

    # ---- placement ----

    def place(self, block: "KVBlock", target_tier: int) -> Optional["KVBlock"]:
        """Place a block into *target_tier*, cascading evictions downward.

        If the target tier is full, its LRU block is evicted and
        recursively placed in the next lower tier.  A block evicted
        from the lowest tier (NVMe) is lost (returned).

        Returns:
            The block that was evicted from the NVMe tier (lost), or None.
        """
        self._block_data[block.block_id] = block

        for idx in range(target_tier, len(self.tiers)):
            tier = self.tiers[idx]
            evicted = tier.insert(block)
            self._block_location[block.block_id] = idx

            if evicted is None:
                return None  # successfully placed, no cascade needed

            # Cascade: the evicted block goes down one level
            block = evicted

        # Fell off the bottom — block is lost
        self._block_location.pop(block.block_id, None)
        self._block_data.pop(block.block_id, None)
        return block

    def remove(self, block_id: int) -> Optional["KVBlock"]:
        """Remove a block from whichever tier it's in."""
        loc = self._block_location.pop(block_id, None)
        if loc is not None:
            self.tiers[loc].remove(block_id)
        return self._block_data.pop(block_id, None)

    # ---- migration cost ----

    def migration_cost_us(self, block_id: int, from_tier: int, to_tier: int) -> float:
        """Estimated time to migrate *block_id* between tiers.

        Cost is dominated by the slower of the two tiers' bandwidth.
        """
        block = self._block_data.get(block_id)
        if block is None:
            return 0.0

        size = block.size_bytes(self._model_cfg) if self._model_cfg else self.bytes_per_block

        # Read from source tier
        read_us = self.tiers[from_tier].transfer_time_us(size, direction="read")
        # Write to destination tier
        write_us = self.tiers[to_tier].transfer_time_us(size, direction="write")

        return read_us + write_us

    def access_latency_us(self, block_id: int) -> float:
        """Latency to access a block at its current location.

        Returns a large penalty (1000 μs) for uncached blocks.
        """
        loc = self.locate(block_id)
        if loc is None:
            return 1000.0  # uncached penalty
        return self.tiers[loc].latency_us

    # ---- snapshot ----

    def snapshot(self) -> Dict[str, object]:
        """Return a summary of the hierarchy state."""
        tiers_info = []
        for t in self.tiers:
            info: Dict[str, object] = {
                "name": t.name,
                "capacity": t.capacity_blocks,
                "used_blocks": t.size,
                "free_blocks": t.free if not t.use_byte_capacity else t.free_blocks_equivalent,
                "utilization_pct": round(t.utilization_pct, 1),
            }
            if t.use_byte_capacity:
                info["capacity_bytes"] = t.capacity_bytes
                info["used_bytes"] = t.size_bytes
                info["free_bytes"] = t.free
            tiers_info.append(info)
        return {
            "tiers": tiers_info,
            "total_blocks": len(self._block_data),
            "total_bytes": sum(
                b.size_bytes(self._model_cfg) if self._model_cfg else self.bytes_per_block
                for b in self._block_data.values()
            ),
        }
