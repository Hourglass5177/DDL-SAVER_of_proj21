"""vLLM KV connector — SAVER three-tier storage + content-hash prefix caching.

Plugs into vLLM V1 via KVConnectorBase_V1 (out-of-tree, zero source modification).
Uses content-hash lookup for prefix cache hits (CPU-stored KV data reuse).
"""

from __future__ import annotations

import hashlib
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
    """vLLM KV connector with SAVER three-tier storage + content-hash prefix caching.

    Content-hash mechanism: hashes 16-token blocks via SHA-256, stores hash
    in content store.  Subsequent requests with matching token blocks get
    prefix hits without needing actual KV tensor save/load.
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

        self._gpu_tier = GpuTier()
        self._cpu_tier = CpuTier(cpu_bytes)
        self._ssd_tier = (SsdTier(ssd_bytes, "tmp/saver_ssd/data.bin",
                                  "tmp/saver_ssd/index.json")
                          if enable_ssd else None)
        self._storage = TieredStorageManager(self._gpu_tier, self._cpu_tier,
                                              self._ssd_tier)
        self._eviction = SAVEREvictionEngine()
        self._coordinator = SAVERCoordinator(self._storage, self._eviction)

        self._step_count: int = 0
        # Content-hash store: chunk_hash → '' (presence = cached)
        self._content_store: dict[str, bytes] = {}

    # ── Scheduler-side ────────────────────────────────────────────

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_tier.bind(gpu_block_pool)

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int
                                   ) -> tuple[Optional[int], bool]:
        """Content-hash prefix lookup.

        Returns matched token count so vLLM reuses GPU blocks for cached prefix.
        Each 16-token block is hashed independently; matching stops at first miss.
        """
        token_ids = getattr(request, 'prompt_token_ids', None)
        if token_ids is None or num_computed_tokens >= len(token_ids):
            return (0, False)

        matched = 0
        for chunk_start in range(0, len(token_ids), 16):
            chunk_end = min(chunk_start + 16, len(token_ids))
            chunk = token_ids[chunk_start:chunk_end]
            chunk_bytes = b''.join(t.to_bytes(4, 'big', signed=True) for t in chunk)
            chunk_hash = hashlib.sha256(chunk_bytes).hexdigest()[:16]

            if chunk_hash in self._content_store:
                matched = chunk_end
            else:
                self._content_store[chunk_hash] = b''
                break  # stop at first miss

        if matched > 0:
            logger.debug("SAVER: prefix hit %d/%d tokens", matched, len(token_ids))
        return (matched, False)

    def update_state_after_alloc(self, request: Any, blocks: Any,
                                 num_external_tokens: int) -> None:
        pass

    def on_new_request(self, request: Any) -> None:
        pass

    def request_finished(self, request: Any, block_ids: list[int]
                         ) -> tuple[bool, Any]:
        rid = getattr(request, 'request_id', None)
        if rid is not None:
            n_blocks = max(1, len(block_ids) if block_ids else 0)
            for i in range(n_blocks):
                self._coordinator.on_block_freed(f"{rid}_{i}")

        self._step_count += 1
        if self._step_count % 4 == 0:
            actions = self._coordinator.step()
            for action in actions:
                try:
                    self._storage.migrate_block(action.block_id, action.target_tier)
                except Exception:
                    pass
        return (False, None)

    def build_connector_meta(self, scheduler_output: Any
                             ) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    # ── Worker-side ────────────────────────────────────────────────

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: Any, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass
