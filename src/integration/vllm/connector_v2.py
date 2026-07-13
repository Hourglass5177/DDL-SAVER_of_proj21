"""SAVER-native v2 vLLM connector entrypoint.

The v2 entrypoint currently reuses the battle-tested v1 payload path while the
new SAVER runtime control plane is adopted underneath. Keeping a separate class
name lets benchmarks select ``SAVERConnectorV2`` without breaking the existing
``SAVERConnector`` baseline.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.logger import init_logger

from src.integration.vllm.connector import SAVERConnector, SAVERRequestMeta
from src.saver.dataplane.memory_payload_store import (
    CpuTensorPayloadStore,
    SharedPayloadManifest,
)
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
            enable_packed_payload=bool(extra.get("enable_packed_payload", True)),
        )
        manifest_root = str(extra.get(
            "v2_manifest_root",
            __import__("os").environ.get("SAVER_V2_MANIFEST_ROOT", "tmp/saver_v2_manifest"),
        ))
        self._shared_manifest = SharedPayloadManifest(manifest_root)
        CpuTensorPayloadStore.set_eviction_callback(
            self._demote_before_payload_eviction
        )
        CpuTensorPayloadStore.set_drop_callback(self._on_payload_store_drop)
        self._gpu_copy: GpuCopyAdapter = BatchedCppCopyAdapter()
        # MLT remains explicit opt-in until native correctness is proven for
        # the exact vLLM/LMCache/layout combination. The synchronous unpack
        # path is slower but has current exact-recovery evidence.
        _on_wsl = _detect_wsl()
        self._enable_multi_layer_transfer = bool(
            extra.get("enable_multi_layer_transfer", False)
        )
        # MLT D2H bulk save: opt-in via extra config (disabled by default
        # because it requires real GPU tensors — not available in tests).
        # Enable only through the runner's explicit native --enable-mlt gate.
        self._enable_mlt_save = bool(
            extra.get("enable_mlt_save", False)
        )
        # The default path keeps the LMCache-derived kernel synchronous for
        # correctness and diagnosability.  Async can be enabled explicitly for
        # ablation after the native-Linux benchmark is stable.
        self._async_multi_layer_transfer = bool(
            extra.get("async_multi_layer_transfer", False)
        )
        self._on_wsl = _on_wsl

    def _demote_before_payload_eviction(self, storage_key: str) -> bool:
        if self._has_complete_ssd_block(storage_key):
            return True
        moved_bytes = self._demote_payload_block_to_ssd(storage_key)
        if moved_bytes <= 0:
            return False
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_demote("CPU", moved_bytes)
        except Exception:
            pass
        return True

    def _on_payload_store_drop(self, storage_key: str) -> None:
        # A CPU LRU drop invalidates scheduler visibility unless the same block
        # has already been demoted to SSD and remains recoverable there.
        if not self._has_complete_ssd_block(storage_key):
            self._shared_manifest.remove(storage_key)
            self._coordinator.block_meta.pop(storage_key, None)
            self._stored_block_keys.discard(storage_key)
            self._persisted_payload_keys.discard(storage_key)
            self._runtime.catalog.force_evict(storage_key)

    def _has_complete_payload(self, storage_key: str) -> bool:
        """Publish an SSD hit only after it has been staged back to CPU."""
        try:
            if self._payload_store.has_complete_block(storage_key):
                return True
        except Exception:
            return False
        if not self._has_complete_ssd_block(storage_key):
            return False
        tensors = self._read_ssd_block(storage_key, self._storage_layer_names())
        if not tensors:
            return False
        if self._promote_ssd_block_to_cpu(storage_key, tensors) <= 0:
            return False
        return self._payload_store.has_complete_block(storage_key)

    def _read_ssd_block(
        self,
        storage_key: str,
        layer_names: list[str],
    ) -> dict[str, torch.Tensor]:
        if self._ssd_tier is None or not layer_names:
            return {}
        result: dict[str, torch.Tensor] = {}
        for layer_name in layer_names:
            payload = self._storage.read_payload(f"{storage_key}|{layer_name}")
            if payload is None:
                logger.warning("SAVER V2: SSD read failed for %s|%s", storage_key, layer_name)
                return {}
            tensor = _deserialize_kv_block(payload)
            if tensor is None:
                logger.warning("SAVER V2: SSD payload invalid for %s|%s", storage_key, layer_name)
                return {}
            result[layer_name] = tensor
        return result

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
        result = self._read_ssd_block(storage_key, layer_names)
        if not result:
            return result
        self._promote_ssd_block_to_cpu(storage_key, result)
        return result

    def _load_request_blocks(self, request: SAVERRequestMeta) -> int:
        """Block-major v2 load — CPU tensors + single-stream GPU batch."""
        import time as _time
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.record_load_handler_attempt(len(request.block_ids))
        except Exception:
            pass
        layer_names = list(self._kv_caches)
        load_many = getattr(self._payload_store, "load_block_layers", None)
        if not callable(load_many):
            return super()._load_request_blocks(request)

        packed_loaded: set[str] = set()
        # Try LMCache's multi_layer_kv_transfer CUDA kernel first (single
        # kernel call for all layers, same as LMCache-cpu uses).  Fall back
        # to per-layer unpack + cudaMemcpyAsync if the kernel is unavailable
        # or fails.  MLT was previously disabled due to a suspected CUDA
        # 13.0+r580 hang, but that turned out to be a network/tokenizer
        # issue — LMCache 0.4.7 smoke 22/22 and multi_round 106/106 on
        # this exact system confirm MLT works correctly.
        loaded = 0
        if self._enable_multi_layer_transfer:
            logger.warning("SAVER V2: attempting MLT H2D load — %d blocks, keys=%s",
                           len(request.block_ids),
                           request.storage_keys[:3] if len(request.storage_keys) > 3 else request.storage_keys)
            try:
                loaded = self._load_packed_blocks_mlt(request, packed_loaded)
                if loaded > 0:
                    logger.warning("SAVER V2: MLT H2D loaded %d layers", loaded)
                else:
                    logger.warning("SAVER V2: MLT H2D returned 0 — falling back to unpack")
            except Exception:
                logger.warning("SAVER V2: MLT packed load failed — falling back to unpack", exc_info=True)
        if loaded == 0:
            loaded = self._load_packed_blocks_unpack(request, packed_loaded)

        required_layers = set(layer_names)
        for block_id, storage_key in zip(request.block_ids, request.storage_keys):
            if block_id < 0:
                continue
            if storage_key in packed_loaded:
                continue
            t0 = _time.time()
            tensors = load_many(storage_key, layer_names, keep_cpu=True)
            source = "hit"
            if set(tensors) != required_layers:
                tensors = self._load_from_ssd(storage_key, layer_names)
                source = "ssd"
            if set(tensors) != required_layers:
                _record_load_latency("miss", 0, _time.time() - t0)
                continue

            block_copies: list[tuple[torch.Tensor, int, torch.Tensor]] = []
            valid = True
            for layer_name in layer_names:
                cpu_tensor = tensors[layer_name]
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None or block_id >= kv_cache.shape[0]:
                    valid = False
                    break
                if cpu_tensor.dtype != kv_cache.dtype:
                    cpu_tensor = cpu_tensor.to(dtype=kv_cache.dtype)
                if tuple(cpu_tensor.shape) != tuple(kv_cache[block_id].shape):
                    valid = False
                    break
                block_copies.append((kv_cache, block_id, cpu_tensor))
            if not valid or len(block_copies) != len(layer_names):
                logger.warning(
                    "SAVER V2: load shape/slot validation failed for %s block=%s",
                    storage_key, block_id,
                )
                _record_load_latency("miss", 0, _time.time() - t0)
                continue

            copied = self._gpu_copy.copy_batch(block_copies)
            self._gpu_copy.wait()
            if copied != len(block_copies):
                logger.warning(
                    "SAVER V2: GPU copy incomplete for %s: %d/%d",
                    storage_key, copied, len(block_copies),
                )
                _record_load_latency("miss", copied, _time.time() - t0)
                continue
            loaded += copied
            packed_loaded.add(storage_key)
            _record_load_latency(source, len(tensors), _time.time() - t0)
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.record_external_hit(self._geometry.block_size)
            except Exception:
                pass
        # Ghost tracking: notify coordinator of block accesses so it can
        # detect ghost hits (blocks evicted earlier that are now reloaded).
        _track_accesses(self, request, packed_loaded)
        # Immediately flush SAVERMetrics to file so the benchmark process
        # can read external_hit_tokens / load_hit_count cross-process.
        try:
            from src.saver.telemetry.metrics_collector import SAVERMetrics
            SAVERMetrics.dump_to_file()
        except Exception:
            pass
        if loaded == 0 and request.block_ids:
            logger.debug(
                "SAVER V2: all phases failed for %d blocks (keys=%s)",
                len(request.block_ids),
                request.storage_keys[:3] if len(request.storage_keys) > 3 else request.storage_keys,
            )
        return loaded

    def _max_cache_blocks(self) -> int | None:
        """Return the smallest registered paged-cache block count."""
        counts = [
            int(cache.shape[0])
            for cache in self._kv_caches.values()
            if getattr(cache, "ndim", 0) > 0
        ]
        if not counts:
            return None
        return min(counts)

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
        import time as _time

        try:
            from src.saver.dataplane.lmcache_derived.gpu_connector import load_contiguous_to_gpu
        except Exception:
            return 0
        if not hasattr(self._payload_store, "load_packed_block"):
            return 0

        block_to_sk = dict(zip(request.block_ids, request.storage_keys))
        max_blocks = self._max_cache_blocks()
        total = 0
        loaded_this_call: set[str] = set()
        t0 = _time.time()
        n_negative = 0
        n_exceed_max = 0
        n_no_packed = 0

        # Group by compatible shape for batch transfer
        shape_groups: dict[tuple, list[tuple[torch.Tensor, int, str]]] = {}
        for block_id, sk in block_to_sk.items():
            if block_id < 0:
                n_negative += 1
                continue
            if max_blocks is not None and block_id >= max_blocks:
                n_exceed_max += 1
                continue
            packed = self._payload_store.load_packed_block(sk)
            if packed is None:
                n_no_packed += 1
                continue
            shape_key = tuple(packed.shape)
            shape_groups.setdefault(shape_key, []).append((packed, block_id, sk))

        if not shape_groups:
            logger.warning(
                "SAVER V2: MLT H2D — no blocks to load "
                "(total=%d, negative=%d, exceed_max=%d, no_packed=%d, max_blocks=%s)",
                len(block_to_sk), n_negative, n_exceed_max, n_no_packed, max_blocks,
            )
            return 0

        for _shape, group in shape_groups.items():
            if len(group) == 1:
                packed, bid, sk = group[0]
                n = load_contiguous_to_gpu(
                    packed, self._kv_caches, [bid],
                    self._geometry.block_size,
                    synchronize=not self._async_multi_layer_transfer,
                )
                if n == self._geometry.block_size:
                    loaded_storage_keys.add(sk)
                    loaded_this_call.add(sk)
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
                        synchronize=not self._async_multi_layer_transfer,
                    )
                    if n == len(bids) * self._geometry.block_size:
                        for sk in sks:
                            loaded_storage_keys.add(sk)
                            loaded_this_call.add(sk)
                        total += len(self._kv_caches) * len(bids)
                except Exception:
                    # Fallback: per-block on concatenation failure
                    for buf, bid, sk in group:
                        n = load_contiguous_to_gpu(
                            buf, self._kv_caches, [bid],
                            self._geometry.block_size,
                            synchronize=not self._async_multi_layer_transfer,
                        )
                        if n == self._geometry.block_size:
                            loaded_storage_keys.add(sk)
                            loaded_this_call.add(sk)
                            total += len(self._kv_caches)

        _record_packed_loads(
            block_size=self._geometry.block_size,
            layer_count=len(self._kv_caches),
            block_count=len(loaded_this_call),
            elapsed_s=_time.time() - t0,
        )
        return total

    def _load_packed_blocks_unpack(
        self,
        request: SAVERRequestMeta,
        loaded_storage_keys: set[str],
    ) -> int:
        """Unpack packed blocks into GPU paged cache with bulk per-layer transfer.

        Loads all packed KV_2LTD blocks (``[2, NL, BT, NH*HS]``), groups them
        by compatible shape, then for each layer concatenates all blocks' slices
        into one contiguous tensor and transfers it to GPU in a single
        cudaMemcpy.  On-GPU scatter distributes the data to individual paged-
        cache slots.

        This replaces the old per-block×per-layer clone+cudaMemcpyAsync loop
        (B × NL kernel launches, where each transfer is only ~192 KB) with
        NL bulk transfers.  For a 36-layer model loading 8 blocks, this reduces
        GPU API calls from 288 to 36. It is the explicit fallback and the
        no-MLT ablation path; it does not depend on the MLT CUDA kernel.
        """
        import time as _time

        if not hasattr(self._payload_store, "load_packed_block"):
            return 0

        layer_names = list(self._kv_caches)
        if not layer_names:
            return 0

        # Build sorted→index mapping to match the save-side layer order.
        # _save_direct_packed_layer stores layers in sorted() alphabetical
        # order: [0, 1, 10, 11, ..., 19, 2, 20, ..., 9].  Dict-iteration
        # order (insertion order from vLLM) is numeric: [0, 1, 2, ..., 35].
        # These diverge when layer names have multi-digit numbers, causing
        # every layer >= 2 to receive wrong KV data.  See BUG 1.
        sorted_layers = sorted(layer_names)
        layer_to_packed_idx = {name: idx for idx, name in enumerate(sorted_layers)}

        block_to_sk = dict(zip(request.block_ids, request.storage_keys))
        max_blocks = self._max_cache_blocks()
        layer_hits_by_key: dict[str, int] = {}
        total = 0
        t0 = _time.time()

        # Phase 1: load all packed blocks and group by compatible shape.
        # Shape key = (NL, BT, NH*HS) — blocks with the same key can be
        # concatenated along the BT dimension for bulk transfer.
        shape_blocks: dict[tuple[int, int, int], list[tuple[int, str, torch.Tensor]]] = {}
        for block_id, sk in block_to_sk.items():
            if block_id < 0:
                continue
            if max_blocks is not None and block_id >= max_blocks:
                logger.debug(
                    "SAVER V2: skip packed unpack block %d >= cache blocks %d",
                    block_id, max_blocks,
                )
                continue
            packed = self._payload_store.load_packed_block(sk)
            if packed is None:
                continue
            shape = (packed.shape[1], packed.shape[2], packed.shape[3])
            shape_blocks.setdefault(shape, []).append((block_id, sk, packed))

        if not shape_blocks:
            return 0

        # Phase 2: per-layer concat + bulk GPU copy (B×NL → NL transfers).
        # Instead of cloning each block's layer slice and enqueuing B×NL
        # small cudaMemcpyAsync calls, we concatenate all blocks' slices for
        # each layer into one contiguous tensor and transfer it in one shot.
        # On-GPU scatter to individual paged-cache slots is near-free.
        for (nl_cached, bt_cached, nh_hs), blocks in shape_blocks.items():
            for layer_name in layer_names:
                li = layer_to_packed_idx.get(layer_name)
                if li is None or li >= nl_cached:
                    continue
                kv_cache = self._kv_caches.get(layer_name)
                if kv_cache is None:
                    continue
                nh = kv_cache.shape[-2]
                hs = kv_cache.shape[-1]
                if nh * hs != nh_hs:
                    continue

                # Collect all blocks' [2, BT, NH*HS] slices for this layer
                layer_slices: list[torch.Tensor] = []
                valid_blocks: list[tuple[int, str]] = []
                for block_id, sk, packed in blocks:
                    if block_id >= kv_cache.shape[0]:
                        continue
                    # View — not cloned yet; cat() will materialize
                    layer_slices.append(packed[:, li, :, :])
                    valid_blocks.append((block_id, sk))

                if not layer_slices:
                    continue

                # Concat into one contiguous [2, B*BT, NH*HS] CPU tensor
                concat = torch.cat(layer_slices, dim=1)  # dim=1 = BT axis
                concat = concat.reshape(2, len(valid_blocks) * bt_cached, nh, hs)

                if concat.dtype != kv_cache.dtype:
                    concat = concat.to(dtype=kv_cache.dtype)

                # Single async H2D transfer for this layer
                gpu_tensor = concat.to(kv_cache.device, non_blocking=True)

                # GPU-side scatter: write each block's slice into its
                # designated paged-cache slot.  Pure GPU memcpy, zero CPU
                # involvement.
                for i, (block_id, sk) in enumerate(valid_blocks):
                    start = i * bt_cached
                    end = start + bt_cached
                    kv_cache[block_id, :, :bt_cached, :] = gpu_tensor[:, start:end, :, :]
                    layer_hits_by_key[sk] = layer_hits_by_key.get(sk, 0) + 1

                total += len(valid_blocks)

        complete_layers = len(layer_names)
        loaded_this_call: set[str] = set()
        for sk, hit_layers in layer_hits_by_key.items():
            if hit_layers >= complete_layers:
                loaded_storage_keys.add(sk)
                loaded_this_call.add(sk)

        _record_packed_loads(
            block_size=self._geometry.block_size,
            layer_count=complete_layers,
            block_count=len(loaded_this_call),
            elapsed_s=_time.time() - t0,
        )
        return total


def _deserialize_kv_block(payload: bytes) -> torch.Tensor | None:
    """Reconstruct a tensor from the SAVER serialisation format."""
    import re
    try:
        header_end = payload.index(b"\n")
        header = payload[:header_end].decode("utf-8")
        body = payload[header_end + 1:]
        if header.startswith("{"):
            metadata = json.loads(header)
            if int(metadata.get("schema_version", 0)) != 2:
                return None
            shape = tuple(int(value) for value in metadata["shape"])
            dtype_value = str(metadata["dtype"])
            if int(metadata.get("body_bytes", -1)) != len(body):
                return None
            if hashlib.sha256(body).hexdigest() != metadata.get("sha256"):
                return None
        else:
            # Read-only compatibility with schema v1 payloads.
            parts = header.split("|")
            if len(parts) < 3:
                return None
            shape = tuple(int(s) for s in re.findall(r"\d+", parts[2]))
            dtype_value = parts[1]
        dtype_str = dtype_value.split(".")[-1] if "." in dtype_value else dtype_value
        dtype = getattr(torch, dtype_str, torch.float32)
        expected_bytes = int(torch.empty((), dtype=dtype).element_size())
        for dimension in shape:
            expected_bytes *= dimension
        if expected_bytes != len(body):
            return None
        return torch.frombuffer(bytearray(body), dtype=dtype).reshape(shape)
    except Exception:
        return None


def _track_accesses(connector, request, loaded_storage_keys: set[str]) -> None:
    """Notify coordinator of block accesses for ghost detection.

    Ghost+FTRL online learning depends on tracking which evicted
    blocks are later re-accessed.  Each loaded storage_key maps to
    per-layer catalog entries that may have been evicted.

    storage_keys from SAVERRequestMeta are BlockKey.storage_key()
    format (no |layer.N suffix), matching the base keys used by
    the coordinator's eviction logic.
    """
    try:
        for storage_key in (request.storage_keys or []):
            if storage_key and storage_key in loaded_storage_keys:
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
            SAVERMetrics.record_load("", "", num_layers * 1024, lat_us, hit=True)
        else:
            SAVERMetrics.record_load("", "", num_layers * 1024, lat_us, hit=False)
    except Exception:
        pass


def _record_packed_loads(
    *,
    block_size: int,
    layer_count: int,
    block_count: int,
    elapsed_s: float,
) -> None:
    """Record successful packed H2D loads with the same unit as unpack loads."""
    if block_count <= 0:
        return
    per_block_elapsed = elapsed_s / block_count
    for _ in range(block_count):
        _record_load_latency("hit", layer_count, per_block_elapsed)
    try:
        from src.saver.telemetry.metrics_collector import SAVERMetrics
        SAVERMetrics.record_external_hit(block_count * block_size)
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
