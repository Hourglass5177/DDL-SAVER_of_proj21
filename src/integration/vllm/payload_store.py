"""File-backed tensor payload store for SAVERConnector.

The store is intentionally simple and process-shared: worker processes write
per-block/per-layer tensors to files, while scheduler processes only inspect
manifests before claiming an external KV hit.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


def _safe_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class FilePayloadStore:
    """Persist KV block tensors in a shared directory."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._layers_path = self.root / "layers.json"
        # In-memory caches to avoid hot-path file I/O
        self._complete_cache: dict[str, bool] = {}
        self._layers_cache: list[str] | None = None

    def set_known_layers(self, layer_names: list[str]) -> None:
        """Publish the complete layer set expected for a full KV block."""
        unique = sorted(set(layer_names))
        self._atomic_write_json(self._layers_path, {"layers": unique})
        self._layers_cache = None  # invalidate cache
        self._complete_cache.clear()

    def known_layers(self) -> list[str]:
        if self._layers_cache is not None:
            return self._layers_cache
        try:
            data = json.loads(self._layers_path.read_text(encoding="utf-8"))
            layers = data.get("layers", [])
            if isinstance(layers, list):
                self._layers_cache = [str(layer) for layer in layers]
                return self._layers_cache
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def save_block_layer(self, storage_key: str, layer_name: str, tensor: torch.Tensor) -> bool:
        """Save one block slice for one layer."""
        block_dir = self._block_dir(storage_key)
        block_dir.mkdir(parents=True, exist_ok=True)
        layer_id = _safe_id(layer_name)
        target = block_dir / f"{layer_id}.pt"
        tmp = block_dir / f"{layer_id}.pt.tmp"
        payload = {
            "storage_key": storage_key,
            "layer_name": layer_name,
            "tensor": tensor.detach().cpu().contiguous(),
        }
        try:
            torch.save(payload, tmp)
            os.replace(tmp, target)
            self._update_block_manifest(block_dir, storage_key, layer_name, target.name)
            self._complete_cache.pop(storage_key, None)
            return True
        except (OSError, RuntimeError, ValueError) as exc:
            logger = __import__("logging").getLogger(__name__)
            logger.debug("save_block_layer failed for %s: %s", storage_key, exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False

    def load_block_layer(
        self,
        storage_key: str,
        layer_name: str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        manifest = self._read_block_manifest(storage_key)
        filename = manifest.get("layers", {}).get(layer_name)
        if not filename:
            return None
        path = self._block_dir(storage_key) / filename
        try:
            try:
                payload: dict[str, Any] = torch.load(
                    path,
                    map_location=device or "cpu",
                    weights_only=False,
                )
            except TypeError:
                payload = torch.load(path, map_location=device or "cpu")
            tensor = payload.get("tensor")
            if not isinstance(tensor, torch.Tensor):
                return None
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            if device is not None and tensor.device != torch.device(device):
                tensor = tensor.to(device=device)
            return tensor
        except (OSError, RuntimeError, ValueError, TypeError):
            return None

    def has_complete_block(self, storage_key: str) -> bool:
        """Return True only if all known layers exist for a block."""
        cached = self._complete_cache.get(storage_key)
        if cached is not None:
            return cached
        known_layers = self.known_layers()
        if not known_layers:
            self._complete_cache[storage_key] = False
            return False
        manifest = self._read_block_manifest(storage_key)
        layers = manifest.get("layers", {})
        if not isinstance(layers, dict):
            self._complete_cache[storage_key] = False
            return False
        block_dir = self._block_dir(storage_key)
        ok = all(layer in layers and (block_dir / layers[layer]).exists()
                 for layer in known_layers)
        self._complete_cache[storage_key] = ok
        return ok

    def _block_dir(self, storage_key: str) -> Path:
        return self.root / _safe_id(storage_key)

    def _read_block_manifest(self, storage_key: str) -> dict:
        path = self._block_dir(storage_key) / "manifest.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _update_block_manifest(
        self,
        block_dir: Path,
        storage_key: str,
        layer_name: str,
        filename: str,
    ) -> None:
        manifest_path = block_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                manifest = {}
        except (OSError, json.JSONDecodeError):
            manifest = {}
        manifest["storage_key"] = storage_key
        layers = manifest.setdefault("layers", {})
        layers[layer_name] = filename
        self._atomic_write_json(manifest_path, manifest)

    def _atomic_write_json(self, path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    # ── Token-ID side channel ─────────────────────────────────────
    # vLLM V1 may alter ``prompt_token_ids`` between the
    # ``Request`` object (seen by ``get_num_new_matched_tokens``) and
    # ``scheduled_new_reqs`` (seen by ``build_connector_meta``).
    # The registry below lets scheduler-side lookups regenerate
    # storage keys from the token_ids that the worker actually saved.

    def set_stored_token_ids(self, token_ids: list[int]) -> None:
        """Persist the token_ids that were used to generate storage keys
        for the most recent store plan."""
        self._atomic_write_json(
            self.root / "stored_token_ids.json",
            {"token_ids": [int(t) for t in token_ids]},
        )

    def get_stored_token_ids(self) -> list[int] | None:
        """Return the last persisted token_ids, or None."""
        path = self.root / "stored_token_ids.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ids = data.get("token_ids")
            if isinstance(ids, list):
                return [int(t) for t in ids]
        except (OSError, json.JSONDecodeError):
            pass
        return None
