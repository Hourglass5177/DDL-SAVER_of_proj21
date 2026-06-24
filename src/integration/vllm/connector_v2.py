"""SAVER-native v2 vLLM connector entrypoint.

The v2 entrypoint currently reuses the battle-tested v1 payload path while the
new SAVER runtime control plane is adopted underneath. Keeping a separate class
name lets benchmarks select ``SAVERConnectorV2`` without breaking the existing
``SAVERConnector`` baseline.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.logger import init_logger

from src.integration.vllm.connector import SAVERConnector, SAVERRequestMeta
from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore

logger = init_logger(__name__)


class SAVERConnectorV2(SAVERConnector):
    """Compatibility entrypoint for SAVER-native v2 experiments."""

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Optional[Any] = None,
    ):
        extra: dict = {}
        if (hasattr(vllm_config, "kv_transfer_config")
                and vllm_config.kv_transfer_config is not None):
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        super().__init__(vllm_config, role, kv_cache_config)
        self._connector_version = "saver-v2"
        self._payload_store = CpuTensorPayloadStore(
            capacity_bytes=int(extra.get("cpu_capacity_bytes", 0) or 0)
        )

    def _load_request_blocks(self, request: SAVERRequestMeta) -> int:
        """Block-major v2 load path.

        The v1 connector loads layer-major and asks the payload store once per
        (block, layer).  The v2 memory store can return all layers for a block
        in one lookup, which is the interface later LMCache-derived GPU
        connector batching will replace.
        """
        loaded = 0
        layer_names = list(self._kv_caches)
        load_many = getattr(self._payload_store, "load_block_layers", None)
        if not callable(load_many):
            return super()._load_request_blocks(request)

        for block_id, storage_key in zip(request.block_ids, request.storage_keys):
            if block_id < 0:
                continue
            tensors = load_many(storage_key, layer_names)
            if not tensors:
                continue
            for layer_name, tensor in tensors.items():
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None or block_id >= kv_cache.shape[0]:
                    continue
                try:
                    _copy_to_kv_cache(kv_cache, block_id, tensor)
                    loaded += 1
                except RuntimeError:
                    logger.debug(
                        "v2 layer %s block %d copy failed",
                        layer_name, block_id, exc_info=True,
                    )
        return loaded


def _copy_to_kv_cache(kv_cache: torch.Tensor, block_id: int, tensor: torch.Tensor) -> None:
    target = tensor
    if target.dtype != kv_cache.dtype:
        target = target.to(dtype=kv_cache.dtype)
    if target.device != kv_cache.device:
        target = target.to(device=kv_cache.device)
    kv_cache[block_id].copy_(target)
