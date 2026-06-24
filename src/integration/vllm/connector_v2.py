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
from src.saver.dataplane.gpu_copy import GpuCopyAdapter, PerLayerCopyAdapter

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

        cpu_capacity_bytes = int(extra.get("cpu_capacity_bytes", 0) or 0)
        allocator = _create_pin_memory_allocator(cpu_capacity_bytes)
        self._payload_store = CpuTensorPayloadStore(
            capacity_bytes=cpu_capacity_bytes,
            allocator=allocator,
        )
        self._gpu_copy: GpuCopyAdapter = PerLayerCopyAdapter()

    def _load_request_blocks(self, request: SAVERRequestMeta) -> int:
        """Block-major v2 load path via pluggable GPU copy adapter.

        The v1 connector loads layer-major and asks the payload store once per
        (block, layer).  The v2 memory store can return all layers for a block
        in one lookup; the copy adapter handles (optionally batched) GPU
        transfers.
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
                if self._gpu_copy.copy_one(kv_cache, block_id, tensor):
                    loaded += 1
        self._gpu_copy.wait()
        return loaded


def _create_pin_memory_allocator(cpu_capacity_bytes: int) -> object | None:
    """Create a LMCache PinMemoryAllocator for DMA-fast GPU transfers.

    Pinned (non-pageable) host memory allows PCIe DMA directly to GPU
    without an extra staging copy, unlike regular ``clone()``d tensors.
    Returns None if LMCache is unavailable or the pool size is zero.
    """
    if cpu_capacity_bytes <= 0:
        return None
    try:
        from lmcache.v1.memory_management import PinMemoryAllocator
        return PinMemoryAllocator(size=cpu_capacity_bytes)
    except Exception:
        logger.debug("PinMemoryAllocator unavailable — using clone() fallback")
        return None
