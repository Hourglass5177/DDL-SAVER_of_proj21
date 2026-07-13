"""In-process CPU tensor payload store for SAVERConnectorV2.

This is the first v2 data-plane step: avoid per-layer ``torch.save`` files on
the hot path while keeping the same small interface as ``FilePayloadStore``.
It targets the current single-process vLLM benchmark setup. Cross-process
durability still belongs to the v1 file store until the LMCache-derived
MemoryObj backend is wired in.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
from collections import defaultdict
from collections import OrderedDict

import torch


@dataclass
class _PackedPayload:
    memory_obj: object
    layer_order: tuple[str, ...]
    layer_shapes: dict[str, tuple[int, ...]]


class SharedPayloadManifest:
    """Small cross-process readiness manifest for v2 in-memory payloads.

    KV tensors remain in ``CpuTensorPayloadStore``.  The manifest only lets a
    scheduler process discover which content-addressed blocks were completed
    by the worker process and regenerate matching keys from stored tokens.
    """

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.ready_dir = self.root / "ready"
        self.tokens_path = self.root / "stored_token_ids.json"
        self.ready_dir.mkdir(parents=True, exist_ok=True)

    def mark_complete(self, storage_key: str) -> None:
        self._ready_path(storage_key).touch(exist_ok=True)

    def remove(self, storage_key: str) -> None:
        try:
            self._ready_path(storage_key).unlink(missing_ok=True)
        except OSError:
            pass

    def has_complete_block(self, storage_key: str) -> bool:
        return self._ready_path(storage_key).exists()

    def set_stored_token_ids(self, token_ids: list[int]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.tokens_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"token_ids": [int(token) for token in token_ids]}),
                       encoding="utf-8")
        os.replace(tmp, self.tokens_path)

    def get_stored_token_ids(self) -> list[int] | None:
        try:
            data = json.loads(self.tokens_path.read_text(encoding="utf-8"))
            token_ids = data.get("token_ids")
            if isinstance(token_ids, list):
                return [int(token) for token in token_ids]
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        return None

    def _ready_path(self, storage_key: str) -> Path:
        digest = hashlib.sha256(storage_key.encode("utf-8")).hexdigest()
        return self.ready_dir / f"{digest}.ready"


class CpuTensorPayloadStore:
    """Memory-first payload store with process-wide shared tensors."""

    _lock = threading.RLock()
    _layers: list[str] = []
    _payloads: dict[str, dict[str, object]] = defaultdict(dict)
    _sizes: dict[str, int] = defaultdict(int)
    _lru: OrderedDict[str, None] = OrderedDict()
    _capacity_bytes: int = 0
    _used_bytes: int = 0
    _version: int = 0
    _stored_token_ids: list[int] | None = None
    _allocator: object | None = None
    _pinned: set[str] = set()
    _compression_config: object | None = None  # set via __init__
    _enable_packed_payload: bool = True        # gate _save_direct_packed_layer
    _eviction_callback: object | None = None
    _drop_callback: object | None = None

    def __init__(
        self,
        root: str | None = None,
        *,
        capacity_bytes: int = 0,
        allocator: object | None = None,
        compression_config: object | None = None,
        enable_packed_payload: bool = True,
    ):
        self.root = root
        self._complete_cache: dict[str, bool] = {}
        self._cache_version = -1
        if allocator is not None:
            self.__class__._allocator = allocator
        if capacity_bytes > 0:
            with self._lock:
                self.__class__._capacity_bytes = int(capacity_bytes)
                self.__class__._evict_to_capacity()
        if compression_config is not None:
            self.__class__._compression_config = compression_config
        with self._lock:
            self.__class__._enable_packed_payload = bool(enable_packed_payload)

    def set_known_layers(self, layer_names: list[str]) -> None:
        with self._lock:
            self.__class__._layers = sorted(set(str(layer) for layer in layer_names))
            self.__class__._bump_version()

    def known_layers(self) -> list[str]:
        with self._lock:
            return list(self.__class__._layers)

    def save_block_layer(self, storage_key: str, layer_name: str, tensor: torch.Tensor) -> bool:
        try:
            cpu_tensor = tensor.detach().cpu().contiguous()
        except (RuntimeError, ValueError, TypeError):
            return False

        # Compression path (disabled by default — no CompressionConfig)
        compressed = _compress_kv(cpu_tensor)
        if compressed[0] is not None:
            with self._lock:
                payload_layers = self.__class__._payloads[storage_key]
                old_packed = payload_layers.get("_packed")
                old = payload_layers.get(layer_name)
                old_bytes = (
                    (_payload_nbytes(old_packed) if old_packed is not None else 0)
                    + (_payload_nbytes(old) if old is not None else 0)
                )
                nbytes = _payload_nbytes(compressed)
                new_block_size = (
                    self.__class__._sizes.get(storage_key, 0)
                    - old_bytes
                    + nbytes
                )
                if not self.__class__._ensure_capacity_for(
                    storage_key, new_block_size,
                ):
                    return False
                # Remove any existing packed entry (incompatible with compressed)
                old_packed = payload_layers.pop("_packed", None)
                if old_packed is not None:
                    packed_bytes = _payload_nbytes(old_packed)
                    self.__class__._used_bytes -= packed_bytes
                    self.__class__._sizes[storage_key] -= packed_bytes
                    _free_any(old_packed, self.__class__._allocator)
                # Remove old per-layer entry if present
                old = payload_layers.pop(layer_name, None)
                if old is not None:
                    layer_bytes = _payload_nbytes(old)
                    self.__class__._used_bytes -= layer_bytes
                    self.__class__._sizes[storage_key] -= layer_bytes
                    _free_if_allocator_backed(old, self.__class__._allocator)
                payload_layers[layer_name] = compressed
                self.__class__._sizes[storage_key] += nbytes
                self.__class__._used_bytes += nbytes
                self.__class__._touch(storage_key)
                self.__class__._evict_to_capacity(protected_key=storage_key)
                self.__class__._bump_version()
            return True

        if (self.__class__._enable_packed_payload
                and self.__class__._save_direct_packed_layer(storage_key, layer_name, cpu_tensor)):
            return True

        # Use LMCache PinMemoryAllocator when available (DMA-fast GPU xfer).
        # Otherwise fall back to clone() + TensorMemoryObj wrapping.
        alloc = self.__class__._allocator
        if alloc is not None and hasattr(alloc, "allocate"):
            try:
                shape = tuple(cpu_tensor.shape)
                dtype = cpu_tensor.dtype
                mem = alloc.allocate(shape, dtype)
                if mem is not None:
                    mem.tensor.copy_(cpu_tensor)
                    memory_obj = mem
                else:
                    memory_obj = _make_memory_obj(cpu_tensor.clone())
            except Exception:
                memory_obj = _make_memory_obj(cpu_tensor.clone())
        else:
            memory_obj = _make_memory_obj(cpu_tensor.clone())

        with self._lock:
            payload_layers = self.__class__._payloads[storage_key]
            # Do NOT destroy an existing packed buffer — layers already written
            # into it would be lost.  Keep partial packed buffers intact and
            # save the current layer as a per-layer entry alongside it.
            old = payload_layers.get(layer_name)
            old_bytes = _payload_nbytes(old) if old is not None else 0
            nbytes = _payload_nbytes(memory_obj)
            new_block_size = (
                self.__class__._sizes.get(storage_key, 0)
                - old_bytes
                + nbytes
            )
            if not self.__class__._ensure_capacity_for(storage_key, new_block_size):
                _free_any(memory_obj, alloc)
                return False
            if old is not None:
                self.__class__._used_bytes -= old_bytes
                self.__class__._sizes[storage_key] -= old_bytes
                # Free allocator-backed old payload
                _free_if_allocator_backed(old, alloc)
            payload_layers[layer_name] = memory_obj
            self.__class__._sizes[storage_key] += nbytes
            self.__class__._used_bytes += nbytes
            self.__class__._touch(storage_key)
            self.__class__._evict_to_capacity(protected_key=storage_key)
            self.__class__._bump_version()
        return True

    def load_block_layer(
        self,
        storage_key: str,
        layer_name: str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        with self._lock:
            tensor = self.__class__._payloads.get(storage_key, {}).get(layer_name)
            if tensor is None:
                packed = self.__class__._payloads.get(storage_key, {}).get("_packed")
                if isinstance(packed, _PackedPayload):
                    unpacked = _unpack_layers(packed, [layer_name]).get(layer_name)
                    if unpacked is None:
                        return None
                    result = unpacked.clone()
                else:
                    return None
            else:
                result = _payload_tensor(tensor).clone()  # safe: clone under lock
            self.__class__._touch(storage_key)
        if dtype is not None and result.dtype != dtype:
            result = result.to(dtype=dtype)
        if device is not None and result.device != torch.device(device):
            result = result.to(device=device)
        return result

    def load_block_layers(
        self,
        storage_key: str,
        layer_names: list[str],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        keep_cpu: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Load all requested layers for one block with a single store lookup.

        When ``keep_cpu=True`` and ``device`` is a GPU, the tensors stay on
        CPU so the caller can batch-transfer them to GPU later in one
        operation (e.g. via ``batched_memcpy``).
        """
        with self._lock:
            payload_layers = self.__class__._payloads.get(storage_key, {})
            if not payload_layers:
                return {}
            self.__class__._touch(storage_key)
            packed = payload_layers.get("_packed")
            if isinstance(packed, _PackedPayload):
                results = _unpack_layers(packed, layer_names)
            else:
                results = {}
            for layer_name in layer_names:
                if layer_name in results:
                    continue
                payload = payload_layers.get(layer_name)
                if payload is not None:
                    # Decompress if stored as compressed tuple
                    if isinstance(payload, tuple) and len(payload) == 2:
                        tensor = _decompress_kv(payload[0], payload[1])
                        if tensor is not None:
                            results[layer_name] = tensor
                    elif not isinstance(payload, tuple):
                        results[layer_name] = _payload_tensor(payload)
        # Only clone if we need to convert outside the lock
        if keep_cpu:
            return results
        # Safe path: clone under lock, convert outside
        with self._lock:
            results = {k: _payload_tensor(v).clone() for k, v in results.items()}
        converted: dict[str, torch.Tensor] = {}
        target_device = torch.device(device) if device is not None else None
        for layer_name, tensor in results.items():
            result = tensor
            if dtype is not None and result.dtype != dtype:
                result = result.to(dtype=dtype)
            if target_device is not None and result.device != target_device:
                result = result.to(device=target_device)
            converted[layer_name] = result
        return converted

    def has_complete_block(self, storage_key: str) -> bool:
        self._refresh_cache_if_stale()
        cached = self._complete_cache.get(storage_key)
        if cached is not None:
            return cached
        with self._lock:
            layers = list(self.__class__._layers)
            payload_layers = self.__class__._payloads.get(storage_key, {})
            packed = payload_layers.get("_packed")
            if isinstance(packed, _PackedPayload):
                ok = bool(layers) and all(
                    layer in packed.layer_shapes or layer in payload_layers
                    for layer in layers
                )
            else:
                ok = bool(layers) and all(layer in payload_layers for layer in layers)
        self._complete_cache[storage_key] = ok
        return ok

    def set_stored_token_ids(self, token_ids: list[int]) -> None:
        with self._lock:
            self.__class__._stored_token_ids = [int(token_id) for token_id in token_ids]
            self.__class__._bump_version()

    def get_stored_token_ids(self) -> list[int] | None:
        with self._lock:
            if self.__class__._stored_token_ids is None:
                return None
            return list(self.__class__._stored_token_ids)

    _MAX_PACKED_BLOCK_BYTES: int = 256 * 1024 * 1024  # 256 MiB safety cap

    def try_pack_contiguous(self, storage_key: str) -> bool:
        """Pack all layers of a complete block into one contiguous buffer.

        When all layers have been saved individually, this replaces them
        with a single [2, NL, BT, NH*HS] entry backed by PinMemoryAllocator.
        The load path can then use ``multi_layer_kv_transfer`` directly.
        """
        with self._lock:
            layers = self.__class__._payloads.get(storage_key, {})
            known = list(self.__class__._layers)
            existing = layers.get("_packed")
            if isinstance(existing, _PackedPayload) and known and all(
                layer in existing.layer_shapes for layer in known
            ):
                return True
            if not known or not all(layer in layers for layer in known):
                return False
            sample_tensor = _payload_tensor(layers[known[0]])
            if sample_tensor.ndim != 4:
                return False
            nl = len(known)
            # block_size from [2, BS, NH, HS] — shape[1] is BS
            bt = sample_tensor.shape[1]
            nh = sample_tensor.shape[-2]
            hs = sample_tensor.shape[-1]
            dtype = sample_tensor.dtype
            shape = (2, nl, bt, nh * hs)
            total_bytes = 2 * nl * bt * nh * hs * sample_tensor.element_size()
            if total_bytes > self._MAX_PACKED_BLOCK_BYTES:
                return False  # safety: refuse huge allocations
            alloc = self.__class__._allocator
            if alloc is None or not hasattr(alloc, "allocate"):
                return False
            try:
                from lmcache.v1.memory_management import MemoryFormat
                mem = alloc.allocate(torch.Size(shape), dtype, MemoryFormat.KV_2LTD)
                if mem is None:
                    return False
                buf = mem.tensor
                layer_order = tuple(sorted(known))
                layer_shapes = {}
                for li, name in enumerate(layer_order):
                    tensor = _payload_tensor(layers[name])
                    if tensor.shape[0] != 2 or tensor.shape[1] != bt:
                        return False
                    layer_shapes[name] = tuple(tensor.shape)
                    buf[:, li, :, :] = tensor.reshape(2, bt, nh * hs)
            except Exception:
                return False
            packed = _PackedPayload(mem, layer_order, layer_shapes)
            nbytes = _payload_nbytes(packed)
            # Remove per-layer entries to avoid double-counting:
            # the packed buffer replaces them; their sizes must be
            # subtracted before adding the packed buffer size.
            for name in layer_order:
                old = layers.pop(name, None)
                if old is not None:
                    old_bytes = _payload_nbytes(old)
                    self.__class__._sizes[storage_key] -= old_bytes
                    self.__class__._used_bytes -= old_bytes
                    _free_if_allocator_backed(old, self.__class__._allocator)
            self.__class__._payloads[storage_key]["_packed"] = packed
            self.__class__._sizes[storage_key] += nbytes
            self.__class__._used_bytes += nbytes
            self.__class__._bump_version()
            return True

    def load_packed_block(self, storage_key: str) -> torch.Tensor | None:
        """Return the packed contiguous buffer for a block, or None."""
        with self._lock:
            layers = self.__class__._payloads.get(storage_key, {})
            packed = layers.get("_packed")
            if packed is None:
                return None
            if isinstance(packed, _PackedPayload):
                known = list(self.__class__._layers)
                if not known or not all(layer in packed.layer_shapes for layer in known):
                    return None
            self.__class__._touch(storage_key)
            if isinstance(packed, _PackedPayload):
                return _payload_tensor(packed.memory_obj)
            return _payload_tensor(packed)

    @classmethod
    def save_packed_block(
        cls,
        storage_key: str,
        packed_buffer: torch.Tensor,
        layer_names: list[str],
        *,
        num_heads: int = 0,
        head_dim: int = 0,
    ) -> bool:
        """Store a complete KV_2LTD packed buffer for a block.

        Replaces any existing per-layer entries and the previous ``_packed``
        entry with the new buffer.  Used by the MLT D2H save path which
        extracts all layers from GPU in one kernel launch.

        Args:
            storage_key: Block-level storage key (no ``|layer.N`` suffix).
            packed_buffer: Contiguous CPU tensor in KV_2LTD format
                ``[2, num_layers, num_tokens, num_heads * head_dim]``.
            layer_names: Ordered list of layer names matching the second
                dimension of ``packed_buffer``.
            num_heads: Number of KV attention heads (needed for per-layer
                shape reconstruction).
            head_dim: Dimension per head.

        Returns:
            True if the buffer was stored successfully.
        """
        if packed_buffer is None or not layer_names:
            return False
        if (
            packed_buffer.ndim != 4
            or packed_buffer.shape[0] != 2
            or packed_buffer.shape[1] != len(layer_names)
            or len(set(layer_names)) != len(layer_names)
        ):
            return False
        alloc = cls._allocator
        if alloc is None:
            return False
        with cls._lock:
            layer_order = tuple(layer_names)
            nt = packed_buffer.shape[2]
            if num_heads > 0 and head_dim > 0:
                if packed_buffer.shape[-1] != num_heads * head_dim:
                    return False
                per_layer_shape = (2, nt, num_heads, head_dim)
            else:
                # Fallback: keep the flattened NH*HS as a single dim.
                per_layer_shape = (2, nt, packed_buffer.shape[-1])
            packed = _PackedPayload(
                memory_obj=packed_buffer,
                layer_order=layer_order,
                layer_shapes={name: per_layer_shape for name in layer_names},
            )
            nbytes = _payload_nbytes(packed)
            if cls._capacity_bytes > 0 and nbytes > cls._capacity_bytes:
                return False

            old_layers = cls._payloads.get(storage_key, {})
            old_size = cls._sizes.get(storage_key, 0)
            projected = cls._used_bytes - old_size + nbytes
            if cls._capacity_bytes > 0:
                # Evict eligible older blocks before replacing the current
                # value, so a failed admission leaves the old value intact.
                for victim in tuple(cls._lru):
                    if projected <= cls._capacity_bytes:
                        break
                    if victim == storage_key or victim in cls._pinned:
                        continue
                    victim_size = cls._sizes.get(victim, 0)
                    if not cls._prepare_eviction(victim):
                        continue
                    if victim in cls._payloads:
                        cls._drop_block(victim)
                    projected -= victim_size
                if projected > cls._capacity_bytes:
                    return False

            # Capacity is reserved; replace old per-layer/packed entries.
            cls._payloads.pop(storage_key, None)
            old_packed = old_layers.get("_packed")
            if old_packed is not None:
                _free_any(old_packed, alloc)
            for old_val in old_layers.values():
                if old_val is not old_packed:
                    _free_any(old_val, alloc)
            cls._payloads[storage_key] = {"_packed": packed}
            cls._sizes[storage_key] = nbytes
            cls._used_bytes = max(0, cls._used_bytes - old_size) + nbytes
            cls._touch(storage_key)
            cls._bump_version()
            return True

    @classmethod
    def stats(cls) -> dict[str, int]:
        with cls._lock:
            return {
                "capacity_bytes": cls._capacity_bytes,
                "used_bytes": cls._used_bytes,
                "num_blocks": len(cls._payloads),
                "num_layers": sum(len(layers) for layers in cls._payloads.values()),
                "version": cls._version,
            }

    @classmethod
    def pin(cls, storage_key: str) -> None:
        """Prevent LRU eviction of the given key."""
        with cls._lock:
            cls._pinned.add(storage_key)

    @classmethod
    def unpin(cls, storage_key: str) -> None:
        """Allow LRU eviction of the given key again."""
        with cls._lock:
            cls._pinned.discard(storage_key)

    @classmethod
    def set_drop_callback(cls, callback: object | None) -> None:
        with cls._lock:
            cls._drop_callback = callback

    @classmethod
    def set_eviction_callback(cls, callback: object | None) -> None:
        """Install a pre-drop callback used to hand a block to SSD.

        The callback returns true only after another durable/readable copy has
        been published. A false result preserves the CPU payload and makes the
        new admission fail instead of silently losing the older block.
        """
        with cls._lock:
            cls._eviction_callback = callback

    @classmethod
    def reserve_capacity(
        cls,
        storage_key: str,
        new_block_size: int,
        *,
        allow_drop: bool = False,
    ) -> bool:
        """Reserve room before a multi-layer write or SSD promotion."""
        with cls._lock:
            return cls._ensure_capacity_for(
                storage_key, new_block_size, allow_drop=allow_drop,
            )

    @classmethod
    def clear_global_state(cls) -> None:
        with cls._lock:
            cls._layers = []
            cls._payloads.clear()
            cls._sizes.clear()
            cls._lru.clear()
            cls._capacity_bytes = 0
            cls._used_bytes = 0
            cls._stored_token_ids = None
            cls._allocator = None
            cls._compression_config = None
            cls._enable_packed_payload = True
            cls._eviction_callback = None
            cls._drop_callback = None
            cls._pinned.clear()
            cls._bump_version()

    def _refresh_cache_if_stale(self) -> None:
        with self._lock:
            version = self.__class__._version
        if self._cache_version != version:
            self._complete_cache.clear()
            self._cache_version = version

    @classmethod
    def _touch(cls, storage_key: str) -> None:
        cls._lru.pop(storage_key, None)
        cls._lru[storage_key] = None

    @classmethod
    def _evict_to_capacity(cls, *, protected_key: str | None = None) -> None:
        if cls._capacity_bytes <= 0:
            return
        attempted: set[str] = set()
        while cls._used_bytes > cls._capacity_bytes and cls._lru:
            victim = next(
                (
                    key for key in cls._lru
                    if key != protected_key
                    and key not in cls._pinned
                    and key not in attempted
                ),
                None,
            )
            if victim is None:
                break
            attempted.add(victim)
            if not cls._prepare_eviction(victim):
                continue
            if victim in cls._payloads:
                cls._drop_block(victim)

    @classmethod
    def _prepare_eviction(cls, storage_key: str) -> bool:
        callback = cls._eviction_callback
        if not callable(callback):
            return True
        try:
            return bool(callback(storage_key))
        except Exception:
            return False

    @classmethod
    def _ensure_capacity_for(
        cls,
        storage_key: str,
        new_block_size: int,
        *,
        allow_drop: bool = False,
    ) -> bool:
        if cls._capacity_bytes <= 0:
            return True
        old_size = cls._sizes.get(storage_key, 0)
        projected = cls._used_bytes - old_size + max(0, new_block_size)
        for victim in tuple(cls._lru):
            if projected <= cls._capacity_bytes:
                break
            if victim == storage_key or victim in cls._pinned:
                continue
            victim_size = cls._sizes.get(victim, 0)
            if not cls._prepare_eviction(victim) and not allow_drop:
                continue
            if victim in cls._payloads:
                cls._drop_block(victim)
            projected -= victim_size
        return projected <= cls._capacity_bytes

    @classmethod
    def _drop_block(cls, storage_key: str) -> None:
        cls._lru.pop(storage_key, None)
        layers = cls._payloads.pop(storage_key, None) or {}
        # Free allocator-backed payloads through the class-level allocator
        alloc = cls._allocator
        for obj in layers.values():
            _free_any(obj, alloc)
        cls._used_bytes = max(0, cls._used_bytes - cls._sizes.pop(storage_key, 0))
        cls._bump_version()
        callback = cls._drop_callback
        if callable(callback):
            try:
                callback(storage_key)
            except Exception:
                pass

    @classmethod
    def _bump_version(cls) -> None:
        cls._version += 1

    @classmethod
    def _save_direct_packed_layer(
        cls,
        storage_key: str,
        layer_name: str,
        cpu_tensor: torch.Tensor,
    ) -> bool:
        """Save one layer directly into a KV_2LTD packed block buffer.

        This removes the expensive complete-block repack step from
        ``wait_for_save``.  The packed buffer is exposed to the load path only
        after every known layer has written its slice.
        """
        alloc = cls._allocator
        if alloc is None or not hasattr(alloc, "allocate"):
            return False
        if cpu_tensor.ndim != 4 or cpu_tensor.shape[0] != 2:
            return False

        with cls._lock:
            known = list(cls._layers)
            if not known or layer_name not in known:
                return False
            layer_order = tuple(sorted(known))
            layer_index = {name: idx for idx, name in enumerate(layer_order)}
            li = layer_index[layer_name]

            bt = int(cpu_tensor.shape[1])
            nh = int(cpu_tensor.shape[-2])
            hs = int(cpu_tensor.shape[-1])
            dtype = cpu_tensor.dtype
            shape = (2, len(layer_order), bt, nh * hs)
            total_bytes = 2 * len(layer_order) * bt * nh * hs * cpu_tensor.element_size()
            if total_bytes > cls._MAX_PACKED_BLOCK_BYTES:
                return False
            if not cls._ensure_capacity_for(storage_key, total_bytes):
                return False

            payload_layers = cls._payloads[storage_key]
            packed = payload_layers.get("_packed")
            packed_tensor: torch.Tensor | None = None
            if isinstance(packed, _PackedPayload):
                candidate = _payload_tensor(packed.memory_obj)
                if (
                    tuple(candidate.shape) == shape
                    and candidate.dtype == dtype
                    and packed.layer_order == layer_order
                ):
                    packed_tensor = candidate
                else:
                    packed_bytes = _payload_nbytes(packed)
                    cls._used_bytes -= packed_bytes
                    cls._sizes[storage_key] -= packed_bytes
                    _free_any(packed, alloc)
                    payload_layers.pop("_packed", None)
                    packed = None

            if packed_tensor is None:
                try:
                    from lmcache.v1.memory_management import MemoryFormat
                    mem = alloc.allocate(torch.Size(shape), dtype, MemoryFormat.KV_2LTD)
                except Exception:
                    return False
                if mem is None:
                    return False
                packed = _PackedPayload(mem, layer_order, {})
                payload_layers["_packed"] = packed
                packed_tensor = _payload_tensor(mem)
                nbytes = _payload_nbytes(packed)
                cls._sizes[storage_key] += nbytes
                cls._used_bytes += nbytes

            old = payload_layers.pop(layer_name, None)
            if old is not None:
                old_bytes = _payload_nbytes(old)
                cls._used_bytes -= old_bytes
                cls._sizes[storage_key] -= old_bytes
                _free_any(old, alloc)

            packed_tensor[:, li, :, :] = cpu_tensor.reshape(2, bt, nh * hs)
            assert isinstance(packed, _PackedPayload)
            packed.layer_shapes[layer_name] = tuple(cpu_tensor.shape)
            cls._touch(storage_key)
            cls._evict_to_capacity(protected_key=storage_key)
            cls._bump_version()
            return True


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _make_memory_obj(tensor: torch.Tensor) -> object:
    """Wrap tensor in LMCache TensorMemoryObj when available."""
    try:
        from lmcache.v1.memory_management import (
            MemoryFormat,
            MemoryObjMetadata,
            TensorMemoryObj,
        )

        meta = MemoryObjMetadata(
            shape=tensor.shape,
            dtype=tensor.dtype,
            address=int(tensor.data_ptr()),
            phy_size=_tensor_nbytes(tensor),
            ref_count=1,
            fmt=MemoryFormat.UNDEFINED,
            shapes=[tensor.shape],
            dtypes=[tensor.dtype],
        )
        return TensorMemoryObj(tensor, meta, parent_allocator=None)
    except Exception:
        return tensor


def _payload_tensor(payload: object) -> torch.Tensor:
    if isinstance(payload, _PackedPayload):
        return _payload_tensor(payload.memory_obj)
    # LMCache MemoryObj (PinMemoryAllocator) has .tensor
    raw = getattr(payload, "tensor", None)
    if raw is not None:
        return raw
    # LMCache TensorMemoryObj has .raw_data
    raw = getattr(payload, "raw_data", payload)
    if isinstance(raw, torch.Tensor):
        return raw
    raise TypeError("payload does not contain a tensor")


def _free_if_allocator_backed(payload: object, allocator: object | None) -> None:
    """Free allocator-backed payloads; no-op for clone()-based ones.

    Only frees through the payload's own parent_allocator.  Clone-backed
    TensorMemoryObj instances have ``parent_allocator=None`` and are
    garbage-collected by Python — passing them to a class-level
    PinMemoryAllocator would register heap addresses in the pinned
    AddressManager free list, corrupting it.
    """
    if allocator is None:
        return
    if hasattr(payload, "parent_allocator") and payload.parent_allocator is not None:
        try:
            payload.parent_allocator.free(payload)
        except Exception:
            pass


def _free_any(payload: object, class_allocator: object | None = None) -> None:
    """Try to free a payload through its parent allocator or class-level allocator.

    Only falls back to the class-level allocator when the payload's
    ``parent_allocator`` already points to it (confirms allocator ownership).
    Clone-backed TensorMemoryObj (``parent_allocator=None``) is safely skipped.
    """
    if isinstance(payload, _PackedPayload):
        payload = payload.memory_obj
    # First try the payload's own parent_allocator
    alloc = getattr(payload, "parent_allocator", None)
    if alloc is not None and callable(getattr(alloc, "free", None)):
        try:
            alloc.free(payload)
            return
        except Exception:
            pass
    # Fall back to class-level allocator ONLY when the payload
    # demonstrably belongs to it (parent_allocator is the class allocator).
    if (class_allocator is not None
            and callable(getattr(class_allocator, "free", None))
            and getattr(payload, "parent_allocator", None) is class_allocator):
        try:
            class_allocator.free(payload)
        except Exception:
            pass


def _payload_nbytes(payload: object) -> int:
    if isinstance(payload, _PackedPayload):
        return _payload_nbytes(payload.memory_obj)
    if isinstance(payload, tuple) and len(payload) == 2:
        # Compressed: (QuantizedTensor, QuantizedTensor) for K, V
        return payload[0].storage_bytes + payload[1].storage_bytes
    get_size = getattr(payload, "get_size", None)
    if callable(get_size):
        return int(get_size())
    return _tensor_nbytes(_payload_tensor(payload))


def _unpack_layers(packed: _PackedPayload, layer_names: list[str]) -> dict[str, torch.Tensor]:
    buffer = _payload_tensor(packed.memory_obj)
    order_index = {name: idx for idx, name in enumerate(packed.layer_order)}
    results: dict[str, torch.Tensor] = {}
    for layer_name in layer_names:
        idx = order_index.get(layer_name)
        shape = packed.layer_shapes.get(layer_name)
        if idx is None or shape is None:
            continue
        results[layer_name] = buffer[:, idx, :, :].reshape(shape).contiguous()
    return results


# ═══════════════════════════════════════════════════════════════════
# Compression helpers
# ═══════════════════════════════════════════════════════════════════

def _compress_kv(tensor: torch.Tensor) -> tuple:
    """Compress a single KV tensor ``[2, BT, NH, HS]``.

    Returns (qt_k, qt_v) tuple of QuantizedTensor, or (None, None)
    if compression is disabled or fails.
    """
    try:
        from src.saver.compression.quantize import compress_tensor
    except Exception:
        return (None, None)
    config = CpuTensorPayloadStore._compression_config
    if config is None:
        return (None, None)
    if tensor.ndim != 4 or tensor.shape[0] != 2:
        return (None, None)
    try:
        k = tensor[0]  # [BT, NH, HS]
        v = tensor[1]  # [BT, NH, HS]
        qt_k = compress_tensor(
            k, method=config.method.value, bits=config.bits,
            symmetric=config.symmetric, group_size=config.group_size,
            clip_quantile=config.clip_quantile,
            seq_group_size=config.seq_group_size,
            residual_channels=config.residual_channels,
        )
        # V uses same config except residual (not needed for V)
        qt_v = compress_tensor(
            v, method=config.method.value, bits=config.bits,
            symmetric=config.symmetric, group_size=config.group_size,
            clip_quantile=config.clip_quantile,
            seq_group_size=config.seq_group_size,
            residual_channels=0,
        )
        return (qt_k, qt_v)
    except Exception:
        return (None, None)


def _decompress_kv(qt_k, qt_v) -> torch.Tensor | None:
    """Decompress (qt_k, qt_v) back to ``[2, BT, NH, HS]``."""
    try:
        from src.saver.compression.quantize import decompress_tensor
    except Exception:
        return None
    try:
        k = decompress_tensor(qt_k)  # [BT, NH, HS]
        v = decompress_tensor(qt_v)  # [BT, NH, HS]
        return torch.stack([k, v], dim=0)  # [2, BT, NH, HS]
    except Exception:
        return None
