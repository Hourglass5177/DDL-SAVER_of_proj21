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
from src.saver.dataplane.gpu_copy import GpuCopyAdapter, BatchedCppCopyAdapter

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
        compression_config = _create_compression_config(extra)
        self._payload_store = CpuTensorPayloadStore(
            capacity_bytes=cpu_capacity_bytes,
            allocator=allocator,
            compression_config=compression_config,
        )
        self._gpu_copy: GpuCopyAdapter = BatchedCppCopyAdapter()
        # Multi-layer transfer: enabled by default on native Linux,
        # disabled on WSL2 (WDDM driver causes CUDA deadlock).
        _on_wsl = _detect_wsl()
        self._enable_multi_layer_transfer = bool(
            extra.get("enable_multi_layer_transfer", not _on_wsl)
        )
        self._on_wsl = _on_wsl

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
        import time as _time
        layer_names = list(self._kv_caches)
        load_many = getattr(self._payload_store, "load_block_layers", None)
        if not callable(load_many):
            return super()._load_request_blocks(request)

        packed_loaded: set[str] = set()
        loaded = 0
        if self._enable_multi_layer_transfer:
            t0 = _time.time()
            loaded = self._load_packed_blocks_mlt(request, packed_loaded)
            _record_load_latency("packed_mlt", loaded, _time.time() - t0)
        if loaded == 0:
            # Fallback: unpack-to-per-layer + BatchedCppCopyAdapter
            loaded = self._load_packed_blocks_unpack(request, packed_loaded)

        pending: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        for block_id, storage_key in zip(request.block_ids, request.storage_keys):
            if block_id < 0:
                continue
            if storage_key in packed_loaded:
                continue
            t0 = _time.time()
            tensors = load_many(storage_key, layer_names, keep_cpu=True)
            hit = bool(tensors)
            if not tensors:
                tensors = self._load_from_ssd(storage_key, layer_names)
            if not tensors:
                _record_load_latency("miss", 0, _time.time() - t0)
                continue
            if hit:
                _record_load_latency("hit", len(tensors), _time.time() - t0)
            else:
                _record_load_latency("ssd", len(tensors), _time.time() - t0)
            for layer_name, cpu_tensor in tensors.items():
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None or block_id >= kv_cache.shape[0]:
                    continue
                if cpu_tensor.dtype != kv_cache.dtype:
                    cpu_tensor = cpu_tensor.to(dtype=kv_cache.dtype)
                pending.append((kv_cache, block_id, cpu_tensor))

        if pending:
            loaded += self._gpu_copy.copy_batch(pending)
        self._gpu_copy.wait()
        # Ghost tracking: notify coordinator of block accesses so it can
        # detect ghost hits (blocks evicted earlier that are now reloaded).
        _track_accesses(self, request)
        if loaded == 0 and request.block_ids:
            logger.debug(
                "SAVER V2: all phases failed for %d blocks (keys=%s)",
                len(request.block_ids),
                request.storage_keys[:3] if len(request.storage_keys) > 3 else request.storage_keys,
            )
        return loaded

    def _load_packed_blocks_mlt(
        self,
        request: SAVERRequestMeta,
        loaded_storage_keys: set[str],
    ) -> int:
        """Load packed blocks via LMCache multi_layer_kv_transfer CUDA kernel.

        Groups same-shape blocks and concatenates them along the token
        dimension so a single kernel launch handles the whole group
        (Li Jinxuan's batch-transfer optimisation).

        Requires ``enable_multi_layer_transfer=true`` (default on native
        Linux, disabled on WSL2).
        """
        try:
            from src.saver.dataplane.lmcache_derived.gpu_connector import load_contiguous_to_gpu
        except Exception:
            return 0
        if not hasattr(self._payload_store, "load_packed_block"):
            return 0

        block_to_sk = dict(zip(request.block_ids, request.storage_keys))
        total = 0

        # Group by compatible shape for batch transfer
        shape_groups: dict[tuple, list[tuple[torch.Tensor, int, str]]] = {}
        for block_id, sk in block_to_sk.items():
            if block_id < 0:
                continue
            packed = self._payload_store.load_packed_block(sk)
            if packed is None:
                continue
            shape_key = tuple(packed.shape)
            shape_groups.setdefault(shape_key, []).append((packed, block_id, sk))

        if not shape_groups:
            return 0

        for _shape, group in shape_groups.items():
            if len(group) == 1:
                packed, bid, sk = group[0]
                n = load_contiguous_to_gpu(
                    packed, self._kv_caches, [bid],
                    self._geometry.block_size,
                )
                if n > 0:
                    loaded_storage_keys.add(sk)
                    total += len(self._kv_caches)
            else:
                # Batch: torch.cat along token dim (dim=2 in KV_2LTD),
                # single kernel launch for all blocks
                buffers = [buf for buf, _, _ in group]
                bids = [bid for _, bid, _ in group]
                sks = [sk for _, _, sk in group]
                try:
                    cat_buffer = torch.cat(buffers, dim=2)
                    n = load_contiguous_to_gpu(
                        cat_buffer, self._kv_caches, bids,
                        self._geometry.block_size,
                    )
                    if n > 0:
                        for sk in sks:
                            loaded_storage_keys.add(sk)
                        total += len(self._kv_caches) * len(bids)
                except Exception:
                    # Fallback: per-block on concatenation failure
                    for buf, bid, sk in group:
                        n = load_contiguous_to_gpu(
                            buf, self._kv_caches, [bid],
                            self._geometry.block_size,
                        )
                        if n > 0:
                            loaded_storage_keys.add(sk)
                            total += len(self._kv_caches)

        if total > 0 and torch.cuda.is_available():
            torch.cuda.synchronize()
        return total

    def _load_packed_blocks_unpack(
        self,
        request: SAVERRequestMeta,
        loaded_storage_keys: set[str],
    ) -> int:
        """Unpack contiguous packed blocks into per-layer CPU tensors.

        The packed format (KV_2LTD: ``[2, NL, BT, NH*HS]``) is unpicked
        layer-by-layer and each per-layer slice is added to the pending
        GPU-transfer list handled by ``_gpu_copy`` (BatchedCppCopyAdapter).

        This deliberately avoids LMCache's ``multi_layer_kv_transfer``
        CUDA kernel which deadlocks on WSL2 when called from within
        vLLM's V1 engine context.  The replacement uses our proven
        ``BatchedCppCopyAdapter`` (cudaMemcpyAsync on dedicated stream)
        which has identical DMA throughput without the concurrency risk.
        Groups packed blocks by compatible shape and concatenates them along
        the token dimension so that a single CUDA kernel launch handles all
        blocks in each group.  Falls back to per-block transfer when
        concatenation fails.
        """
        if not hasattr(self._payload_store, "load_packed_block"):
            return 0

        layer_names = list(self._kv_caches)
        if not layer_names:
            return 0

        block_to_sk = dict(zip(request.block_ids, request.storage_keys))
        pending: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        total = 0


        # Phase 1: collect packed blocks, grouped by compatible shape
        shape_groups: dict[tuple, list[tuple[torch.Tensor, int, str]]] = {}
        for block_id, sk in block_to_sk.items():
            if block_id < 0:
                continue
            packed = self._payload_store.load_packed_block(sk)
            if packed is None:
                continue
            # packed shape: [2, NL, BT, NH*HS]
            bt = packed.shape[2]
            nh_hs = packed.shape[3]
            # Infer head_dim: packed is [2, NL, BT, NH*HS]
            # vLLM KV: [NB, 2, BS, NH, HS]
            for li, layer_name in enumerate(layer_names):
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None or block_id >= kv_cache.shape[0]:
                    continue
                nh = kv_cache.shape[-2]
                hs = kv_cache.shape[-1]
                if nh * hs != nh_hs:
                    continue
                # Extract layer slice from packed buffer.
                # MUST clone: packed[:, li, :, :] is non-contiguous (the
                # slice breaks the stride across the NL dimension), and
                # cudaMemcpyAsync requires contiguous source memory.
                layer_slice = packed[:, li, :, :].clone()  # [2, BT, NH*HS]
                cpu_tensor = layer_slice.reshape(2, bt, nh, hs)  # [2, BT, NH, HS]
                # Ensure contiguous for DMA
                if not cpu_tensor.is_contiguous():
                    cpu_tensor = cpu_tensor.contiguous()
                if cpu_tensor.dtype != kv_cache.dtype:
                    cpu_tensor = cpu_tensor.to(dtype=kv_cache.dtype)
                pending.append((kv_cache, block_id, cpu_tensor))
                total += 1
            loaded_storage_keys.add(sk)

        # Transfer via BatchedCppCopyAdapter
        if pending:
            self._gpu_copy.copy_batch(pending)
            self._gpu_copy.wait()
            shape_key = tuple(packed.shape)
            shape_groups.setdefault(shape_key, []).append((packed, block_id, sk))

        if not shape_groups:
            return 0

        total = 0
        # Phase 2: batch-transfer each shape group
        for _shape, group in shape_groups.items():
            if len(group) == 1:
                packed, block_id, sk = group[0]
                n = load_contiguous_to_gpu(
                    packed, self._kv_caches, [block_id], self._geometry.block_size,
                )
                if n > 0:
                    loaded_storage_keys.add(sk)
                    total += len(self._kv_caches)
            else:
                # Concatenate along token dimension (dim=2 for KV_2LTD:
                # [2, NL, BT, NH*HS]), then transfer once
                buffers = [buf for buf, _, _ in group]
                block_ids_batch = [bid for _, bid, _ in group]
                storage_keys_batch = [sk for _, _, sk in group]
                try:
                    cat_buffer = torch.cat(buffers, dim=2)
                    n = load_contiguous_to_gpu(
                        cat_buffer, self._kv_caches, block_ids_batch,
                        self._geometry.block_size,
                    )
                    if n > 0:
                        for sk in storage_keys_batch:
                            loaded_storage_keys.add(sk)
                        total += len(self._kv_caches) * len(block_ids_batch)
                except Exception:
                    # Fallback: per-block on concatenation failure
                    for packed, block_id, sk in group:
                        n = load_contiguous_to_gpu(
                            packed, self._kv_caches, [block_id],
                            self._geometry.block_size,
                        )
                        if n > 0:
                            loaded_storage_keys.add(sk)
                            total += len(self._kv_caches)

        # Phase 3: single GPU sync for the whole batch
        if total > 0 and torch.cuda.is_available():
            torch.cuda.synchronize()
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


def _track_accesses(connector, request) -> None:
    """Notify coordinator of block accesses for ghost detection.

    Ghost+FTRL online learning depends on tracking which evicted
    blocks are later re-accessed.  Each loaded storage_key maps to
    per-layer catalog entries that may have been evicted.
    """
    try:
        for storage_key in (request.storage_keys or []):
            if storage_key:
                connector._coordinator.on_block_accessed(storage_key)
    except Exception:
        pass


def _record_load_latency(kind: str, num_layers: int, elapsed_s: float) -> None:
    """Record load latency for observability (non-fatal)."""
    try:
        from src.saver.telemetry.metrics_collector import SAVERMetrics
        lat_us = elapsed_s * 1_000_000
        if kind == "hit":
            SAVERMetrics.record_load("", "", num_layers * 1024, lat_us, hit=True)
        elif kind == "ssd":
            SAVERMetrics.record_load("", "", num_layers * 1024, lat_us, hit=False)
        else:
            SAVERMetrics.record_load("", "", num_layers * 1024, lat_us, hit=False)
    except Exception:
        pass


def _detect_wsl() -> bool:
    """Return True if running under WSL2."""
    try:
        import platform
        return "microsoft" in platform.uname().release.lower()
    except Exception:
        return False


def _create_compression_config(extra: dict) -> object | None:
    """Create a CompressionConfig from kv_connector_extra_config, if present."""
    cc = extra.get("compression")
    if not cc or not isinstance(cc, dict):
        return None
    try:
        from src.saver.compression.quantize import CompressionConfig
        return CompressionConfig(
            method=cc.get("method", "per_tensor"),
            bits=int(cc.get("bits", 8)),
            symmetric=bool(cc.get("symmetric", False)),
            group_size=cc.get("group_size"),
            clip_quantile=float(cc.get("clip_quantile", 0.0)),
            seq_group_size=cc.get("seq_group_size"),
            residual_channels=int(cc.get("residual_channels", 0)),
        )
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
