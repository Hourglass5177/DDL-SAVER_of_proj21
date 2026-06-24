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

import torch


class CpuTensorPayloadStore:
    """Memory-first payload store with process-wide shared tensors."""

    _lock = threading.RLock()
    _layers: list[str] = []
    _payloads: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    _stored_token_ids: list[int] | None = None

    def __init__(self, root: str | None = None):
        self.root = root
        self._complete_cache: dict[str, bool] = {}

    def set_known_layers(self, layer_names: list[str]) -> None:
        with self._lock:
            self.__class__._layers = sorted(set(str(layer) for layer in layer_names))
            self._complete_cache.clear()

    def known_layers(self) -> list[str]:
        with self._lock:
            return list(self.__class__._layers)

    def save_block_layer(self, storage_key: str, layer_name: str, tensor: torch.Tensor) -> bool:
        try:
            payload = tensor.detach().cpu().contiguous().clone()
        except (RuntimeError, ValueError, TypeError):
            return False
        with self._lock:
            self.__class__._payloads[storage_key][layer_name] = payload
            self._complete_cache.pop(storage_key, None)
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
            result = tensor
        if dtype is not None and result.dtype != dtype:
            result = result.to(dtype=dtype)
        if device is not None and result.device != torch.device(device):
            result = result.to(device=device)
        return result

    def has_complete_block(self, storage_key: str) -> bool:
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

    def get_stored_token_ids(self) -> list[int] | None:
        with self._lock:
            if self.__class__._stored_token_ids is None:
                return None
            return list(self.__class__._stored_token_ids)

    @classmethod
    def clear_global_state(cls) -> None:
        with cls._lock:
            cls._layers = []
            cls._payloads.clear()
            cls._stored_token_ids = None
