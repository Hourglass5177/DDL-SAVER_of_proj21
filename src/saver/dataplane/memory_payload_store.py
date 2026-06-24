"""In-process CPU tensor payload store for SAVERConnectorV2.

This is the first v2 data-plane step: avoid per-layer ``torch.save`` files on
the hot path while keeping the same small interface as ``FilePayloadStore``.
It targets the current single-process vLLM benchmark setup. Cross-process
durability still belongs to the v1 file store until the LMCache-derived
MemoryObj backend is wired in.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections import OrderedDict

import torch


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

    def __init__(self, root: str | None = None, *, capacity_bytes: int = 0):
        self.root = root
        self._complete_cache: dict[str, bool] = {}
        self._cache_version = -1
        if capacity_bytes > 0:
            with self._lock:
                self.__class__._capacity_bytes = int(capacity_bytes)
                self.__class__._evict_to_capacity()

    def set_known_layers(self, layer_names: list[str]) -> None:
        with self._lock:
            self.__class__._layers = sorted(set(str(layer) for layer in layer_names))
            self.__class__._bump_version()

    def known_layers(self) -> list[str]:
        with self._lock:
            return list(self.__class__._layers)

    def save_block_layer(self, storage_key: str, layer_name: str, tensor: torch.Tensor) -> bool:
        try:
            payload = tensor.detach().cpu().contiguous().clone()
        except (RuntimeError, ValueError, TypeError):
            return False
        with self._lock:
            old = self.__class__._payloads[storage_key].get(layer_name)
            if old is not None:
                old_bytes = _payload_nbytes(old)
                self.__class__._used_bytes -= old_bytes
                self.__class__._sizes[storage_key] -= old_bytes
            memory_obj = _make_memory_obj(payload)
            nbytes = _payload_nbytes(memory_obj)
            self.__class__._payloads[storage_key][layer_name] = memory_obj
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
                return None
            self.__class__._touch(storage_key)
            result = _payload_tensor(tensor)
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
    ) -> dict[str, torch.Tensor]:
        """Load all requested layers for one block with a single store lookup."""
        with self._lock:
            payload_layers = self.__class__._payloads.get(storage_key, {})
            if not payload_layers:
                return {}
            self.__class__._touch(storage_key)
            results = {
                layer_name: _payload_tensor(payload)
                for layer_name in layer_names
                if (payload := payload_layers.get(layer_name)) is not None
            }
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
    def clear_global_state(cls) -> None:
        with cls._lock:
            cls._layers = []
            cls._payloads.clear()
            cls._sizes.clear()
            cls._lru.clear()
            cls._capacity_bytes = 0
            cls._used_bytes = 0
            cls._stored_token_ids = None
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
        while cls._used_bytes > cls._capacity_bytes and cls._lru:
            victim, _ = next(iter(cls._lru.items()))
            if victim == protected_key and len(cls._lru) == 1:
                break
            if victim == protected_key:
                cls._lru.move_to_end(victim)
                continue
            cls._drop_block(victim)

    @classmethod
    def _drop_block(cls, storage_key: str) -> None:
        cls._lru.pop(storage_key, None)
        cls._payloads.pop(storage_key, None)
        cls._used_bytes = max(0, cls._used_bytes - cls._sizes.pop(storage_key, 0))
        cls._bump_version()

    @classmethod
    def _bump_version(cls) -> None:
        cls._version += 1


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
    raw = getattr(payload, "raw_data", payload)
    if not isinstance(raw, torch.Tensor):
        raise TypeError("payload does not contain a tensor")
    return raw


def _payload_nbytes(payload: object) -> int:
    get_size = getattr(payload, "get_size", None)
    if callable(get_size):
        return int(get_size())
    return _tensor_nbytes(_payload_tensor(payload))
