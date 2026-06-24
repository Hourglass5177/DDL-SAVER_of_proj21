"""vLLM KV connector — bridges SAVER multi-tier storage to vLLM V1.

Plugs into vLLM via KVConnectorBase_V1 (out-of-tree, zero source modification).
Current: pass-through mode (GPU block lifecycle is observed, storage tier is active).
Future: save/load data flow between GPU and CPU/SSD tiers.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole,
)
from vllm.logger import init_logger

from src.saver.storage.cpu_tier import CpuTier
from src.saver.storage.ssd_tier import SsdTier
from src.saver.storage.gpu_tier import GpuTier
from src.saver.storage.tiered_manager import TieredStorageManager
from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.coordinator import SAVERCoordinator

logger = init_logger(__name__)


class SAVERConnector(KVConnectorBase_V1):
    """vLLM KV connector with SAVER three-tier storage.

    Observes vLLM's block lifecycle (alloc, free, touch) and manages
    GPU/CPU/SSD placement through the SAVER coordinator.  GPU↔CPU data
    movement is deferred to a future iteration — current focus is on
    correct block-level bookkeeping and eviction decisions.
    """

    def __init__(self, vllm_config: Any, role: KVConnectorRole,
                 kv_cache_config: Optional[Any] = None):
        extra: dict = {}
        if (hasattr(vllm_config, 'kv_transfer_config')
                and vllm_config.kv_transfer_config is not None):
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}

        cpu_bytes = int(extra.get("cpu_capacity_bytes", 256 * 1024 * 1024))
        ssd_bytes = int(extra.get("ssd_capacity_bytes", 1024 * 1024 * 1024))
        enable_ssd = bool(extra.get("enable_ssd", True))

        # Build storage tiers
        self._gpu_tier = GpuTier()
        self._cpu_tier = CpuTier(cpu_bytes)
        self._ssd_tier = (SsdTier(ssd_bytes, "tmp/saver_ssd/data.bin",
                                  "tmp/saver_ssd/index.json")
                          if enable_ssd else None)
        self._storage = TieredStorageManager(self._gpu_tier, self._cpu_tier,
                                              self._ssd_tier)
        self._eviction = SAVEREvictionEngine()
        self._coordinator = SAVERCoordinator(self._storage, self._eviction)

        # Track active requests for lifecycle bookkeeping
        self._step_count: int = 0

    # ── Scheduler-side ────────────────────────────────────────────

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_tier.bind(gpu_block_pool)
        logger.info("SAVER: GPU block pool bound (%d blocks)",
                     getattr(gpu_block_pool, 'num_gpu_blocks', 0))

    def on_new_request(self, request: Any) -> None:
        rid = getattr(request, 'request_id', None)
        if rid is not None:
            # Register the request's expected blocks
            prompt_ids = getattr(request, 'prompt_token_ids', None)
            n_tokens = len(prompt_ids) if prompt_ids else 0
            n_blocks = max(1, n_tokens // 16)
            for i in range(n_blocks):
                bid = f"{rid}_{i}"
                self._coordinator.on_block_created(
                    bid, 16 * 114688,  # ~1.8MB per 16-token GPU block
                    {'token_start': i * 16, 'token_count': 16,
                     'ref_count': 0, 'access_count': 0,
                     'request_id': str(rid)},
                )

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int
                                   ) -> tuple[Optional[int], bool]:
        # Pass-through: let vLLM recompute (no external cache hits)
        return (0, False)

    def update_state_after_alloc(self, request: Any, blocks: Any,
                                 num_external_tokens: int) -> None:
        pass

    def request_finished(self, request: Any, block_ids: list[int]
                         ) -> tuple[bool, Any]:
        rid = getattr(request, 'request_id', None)
        if rid is not None:
            n_blocks = max(1, len(block_ids) if block_ids else 0)
            for i in range(n_blocks):
                self._coordinator.on_block_freed(f"{rid}_{i}")

        # Periodic maintenance
        self._step_count += 1
        if self._step_count % 4 == 0:
            actions = self._coordinator.step()
            for action in actions:
                try:
                    self._storage.migrate_block(action.block_id,
                                                action.target_tier)
                except Exception:
                    pass

        return (False, None)

    def build_connector_meta(self, scheduler_output: Any
                             ) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    # ── Worker-side (pass-through — no data movement yet) ──────────

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: Any, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass
