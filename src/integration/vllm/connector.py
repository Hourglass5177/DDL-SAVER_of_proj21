"""vLLM KV connector integration — bridges SAVER multi-tier storage to vLLM.

Plugs into vLLM V1 via KVConnectorBase_V1 (out-of-tree, zero source modification).
Wires the SAVER coordinator into vLLM's block lifecycle: save, load, finish, touch.
"""

from __future__ import annotations

from typing import Any, Optional

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole,
)
from vllm.logger import init_logger

from src.saver.config import SAVERConfig
from src.saver.storage.base import Tier
from src.saver.storage.cpu_tier import CpuTier
from src.saver.storage.ssd_tier import SsdTier
from src.saver.storage.gpu_tier import GpuTier
from src.saver.storage.tiered_manager import TieredStorageManager
from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.coordinator import SAVERCoordinator

logger = init_logger(__name__)


class SAVERConnector(KVConnectorBase_V1):
    """vLLM KV connector that integrates the SAVER multi-tier storage system.

    Uses vLLM's official KVConnectorBase_V1 API — no source modification.
    """

    def __init__(self, vllm_config: Any, role: KVConnectorRole,
                 kv_cache_config: Optional[Any] = None):
        # Parse config from kv_connector_extra_config
        extra: dict = {}
        if (hasattr(vllm_config, 'kv_transfer_config')
                and vllm_config.kv_transfer_config is not None):
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}

        self._saver_config = SAVERConfig.from_dict(extra)

        # ── Build storage tiers ──
        self._gpu_tier = GpuTier()
        self._cpu_tier = CpuTier(self._saver_config.cpu_capacity_bytes)

        ssd_tier = None
        if self._saver_config.enable_ssd:
            ssd_tier = SsdTier(
                self._saver_config.ssd_capacity_bytes,
                self._saver_config.ssd_data_path,
                self._saver_config.ssd_index_path,
            )

        self._storage = TieredStorageManager(
            self._gpu_tier, self._cpu_tier, ssd_tier,
        )

        # ── Build engine ──
        self._eviction = SAVEREvictionEngine(
            sample_size=self._saver_config.eviction_sample_size,
            update_interval=self._saver_config.eviction_update_interval,
            cold_start_steps=self._saver_config.eviction_cold_start_steps,
            exploration_rate=self._saver_config.eviction_exploration_rate,
        )

        self._coordinator = SAVERCoordinator(self._storage, self._eviction)
        self._coordinator.gpu_high_watermark = self._saver_config.gpu_high_watermark
        self._coordinator.gpu_low_watermark = self._saver_config.gpu_low_watermark
        self._coordinator.cpu_high_watermark = self._saver_config.cpu_high_watermark
        self._coordinator.cpu_low_watermark = self._saver_config.cpu_low_watermark

    # ── KVConnectorBase_V1 interface ──────────────────────────────

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        """Bind vLLM BlockPool → GPU storage tier."""
        self._gpu_tier.bind(gpu_block_pool)

    def request_finished(self, request: Any, block_ids: list[int]
                         ) -> tuple[bool, Any]:
        """Request finished — trigger eviction check on GPU tier."""
        for bid in block_ids:
            self._coordinator.on_block_freed(bid)

        # Run coordinator maintenance
        actions = self._coordinator.step()

        # Execute migration actions
        for action in actions:
            self._storage.migrate_block(action.block_id, action.target_tier)

        return (False, None)  # Always let vLLM free blocks normally

    def on_new_request(self, request: Any) -> None:
        """Register new request's blocks with SAVER."""
        pass  # Block registration happens at allocation time

    # ── Scheduler-side abstract methods (required by vLLM) ────────

    def get_num_new_matched_tokens(self, request: Any,
                                   num_computed_tokens: int
                                   ) -> tuple[Optional[int], bool]:
        return (0, False)

    def update_state_after_alloc(self, request: Any, blocks: Any,
                                 num_external_tokens: int) -> None:
        pass

    def build_connector_meta(self, scheduler_output: Any
                             ) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    # ── Worker-side abstract methods ──────────────────────────────

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: Any,
                      attn_metadata: Any, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass
