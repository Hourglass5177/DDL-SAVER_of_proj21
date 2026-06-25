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
from src.saver.dataplane.gpu_copy import GpuCopyAdapter, PinnedStreamCopyAdapter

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
        self._gpu_copy: GpuCopyAdapter = PinnedStreamCopyAdapter()

    def _load_from_ssd(
        self,
        storage_key: str,
        layer_names: list[str],
    ) -> dict[str, torch.Tensor]:
        """Try to load a block from SSD tier storage.

        Each layer is stored as raw bytes in the SSD segment log.  We
        read the payload, reconstruct the shape/dtype from the header,
        and convert back to a GPU tensor.
        """
        if self._ssd_tier is None:
            return {}
        result: dict[str, torch.Tensor] = {}
        for layer_name in layer_names:
            ssk = f"{storage_key}|{layer_name}"
            payload = self._storage.read_payload(ssk)
            if payload is None:
                continue
            tensor = _deserialize_kv_block(payload)
            if tensor is None:
                continue
            # Keep on CPU — the adapter handles GPU transfer in batch
            result[layer_name] = tensor
        return result

    def _load_request_blocks(self, request: SAVERRequestMeta) -> int:
        """Block-major v2 load — CPU tensors + single-stream GPU batch."""
        layer_names = list(self._kv_caches)
        load_many = getattr(self._payload_store, "load_block_layers", None)
        if not callable(load_many):
            return super()._load_request_blocks(request)

        pending: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        for block_id, storage_key in zip(request.block_ids, request.storage_keys):
            if block_id < 0:
                continue
            tensors = load_many(storage_key, layer_names, keep_cpu=True)
            if not tensors:
                tensors = self._load_from_ssd(storage_key, layer_names)
            if not tensors:
                continue
            for layer_name, cpu_tensor in tensors.items():
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None or block_id >= kv_cache.shape[0]:
                    continue
                if cpu_tensor.dtype != kv_cache.dtype:
                    cpu_tensor = cpu_tensor.to(dtype=kv_cache.dtype)
                pending.append((kv_cache, block_id, cpu_tensor))

        loaded = 0
        if pending:
            loaded = self._load_via_lmcache_transfer(pending)
            if loaded == 0:
                loaded = self._gpu_copy.copy_batch(pending)
        self._gpu_copy.wait()
        return loaded

    def _load_via_lmcache_transfer(
        self,
        pending: list[tuple[torch.Tensor, int, torch.Tensor]],
    ) -> int:
        """Single C++ call per block via LMCache multi_layer_kv_transfer."""
        try:
            from src.saver.dataplane.lmcache_derived.gpu_connector import load_contiguous_to_gpu
        except Exception:
            return 0
        import collections
        by_block: dict[int, dict[str, torch.Tensor]] = collections.defaultdict(dict)
        layer_to_name = {id(v): k for k, v in self._kv_caches.items()}
        for kv_cache, block_id, tensor in pending:
            name = layer_to_name.get(id(kv_cache))
            if name is None: return 0
            by_block[block_id][name] = tensor
        total = 0
        for block_id, layers in by_block.items():
            names = sorted(layers)
            if len(names) != len(self._kv_caches): continue
            sample = layers[names[0]]
            nl, bt, nh, hs = len(names), self._geometry.block_size, sample.shape[-2], sample.shape[-1]
            shape = (2, nl, bt, nh * hs)
            try:
                from lmcache.v1.memory_management import MemoryFormat, PinMemoryAllocator
                alloc = PinMemoryAllocator(size=sample.numel() * sample.element_size() * nl * 4)
                mem = alloc.allocate(torch.Size(shape), sample.dtype, MemoryFormat.KV_2LTD)
                buf = mem.tensor
                for li, name in enumerate(names):
                    buf[:, li, :, :] = layers[name].reshape(2, bt, nh * hs)
                n = load_contiguous_to_gpu(buf, self._kv_caches, [block_id], bt)
                total += n * nl
            except Exception:
                continue
        return total


def _deserialize_kv_block(payload: bytes) -> torch.Tensor | None:
    """Reconstruct a tensor from the SAVER serialisation format."""
    import re
    try:
        header_end = payload.index(b"\n")
        header = payload[:header_end].decode("utf-8")
        parts = header.split("|")
        if len(parts) < 3:
            return None
        shape = tuple(int(s) for s in re.findall(r"\d+", parts[2]))
        # dtype is in parts[1]; default to float32
        dtype_str = parts[1].split(".")[-1] if "." in parts[1] else parts[1]
        dtype = getattr(torch, dtype_str, torch.float32)
        body = payload[header_end + 1:]
        return torch.frombuffer(bytearray(body), dtype=dtype).reshape(shape)
    except Exception:
        return None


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
