"""SAVERCompressionPolicy — Heat-graded + layer-aware compression interface.

Reserved interface for future compression/sparse integration.
Hot blocks → no compression; warm → int8; cold → int4/int2.
Shallow layers → conservative; deep layers → aggressive.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.simulator.policy.base import CompressionPolicy

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.policy.saver_coordinator import SAVERCoordinator


class SAVERCompressionPolicy(CompressionPolicy):
    """SAVER compression — heat-graded, layer-aware, quality-constrained."""

    def __init__(self, coordinator=None,
                 hot_threshold=5, warm_threshold=2,
                 shallow_max_bits=8, deep_min_bits=4,
                 cosine_threshold=0.99, max_ratio=4.0):
        super().__init__()
        self.coordinator = coordinator
        self.hot_threshold = hot_threshold
        self.warm_threshold = warm_threshold
        self.shallow_max_bits = shallow_max_bits
        self.deep_min_bits = deep_min_bits
        self.cosine_threshold = cosine_threshold
        self.max_ratio = max_ratio
        self._block_heat: dict[int, int] = {}

    def should_compress(self, block, target_tier, current_step):
        if target_tier == 0:  # GPU — never compress in GPU
            return False
        heat = self._block_heat.get(block.block_id, 0)
        layer = getattr(block, 'layer_idx', 0)
        if heat >= self.hot_threshold:
            return False
        if layer <= 10 and heat >= self.warm_threshold:
            return False
        return True

    def compression_config(self, block, target_tier, current_step):
        heat = self._block_heat.get(block.block_id, 0)
        layer = getattr(block, 'layer_idx', 0)

        if heat >= self.hot_threshold:
            bits = self.shallow_max_bits
        elif heat >= self.warm_threshold:
            bits = max(self.deep_min_bits, 4)
        else:
            bits = self.deep_min_bits

        if layer <= 10:
            bits = max(bits, 6)
        elif layer > 20:
            bits = min(bits, 4)

        method = "kivi_asymmetric" if target_tier == 2 else "per_channel"
        return (method, bits)

    def on_access(self, block_id, tier, current_step):
        self._block_heat[block_id] = self._block_heat.get(block_id, 0) + 1
        if len(self._block_heat) > 2000:
            coldest = min(self._block_heat, key=self._block_heat.get)
            self._block_heat.pop(coldest, None)
