"""SSD segment-log storage tier — append-only data file with JSON sidecar index.

Inspired by HotMigrate's SsdSegmentLog design.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path
from typing import Any, Optional

from .base import AllocInfo, StorageTier, Tier


class SsdTier(StorageTier):
    """Append-only segment-log SSD storage.

    Data file: sequential append of [header: alloc_id(int64)+size(int64)] [data]
    Index file: JSON sidecar mapping alloc_id → {offset, size}
    Lazy deletion: entries removed from index; garbage collection reclaims space.
    Graceful degradation: write failures → fall back to in-memory cache.
    """

    _HEADER_FMT = struct.Struct("!qq")  # alloc_id (int64), size (int64)
    _HEADER_SIZE = _HEADER_FMT.size

    def __init__(self, capacity_bytes: int = 1024 * 1024 * 1024,
                 data_path: str = "tmp/saver_ssd/data.bin",
                 index_path: str = "tmp/saver_ssd/index.json"):
        super().__init__(capacity_bytes, Tier.SSD)
        self._data_path = Path(data_path)
        self._index_path = Path(index_path)
        self._lock = threading.RLock()
        self._available = True

        # In-memory fallback cache (used when SSD I/O fails)
        self._mem_cache: dict[int, bytes] = {}

        # Index: alloc_id → {"offset": int, "size": int}
        self._index: dict[int, dict] = {}

        # Ensure directories exist
        self._data_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing index
        self._load_index()

        # Compute current usage from data file size
        if self._data_path.exists():
            self._current_size = self._data_path.stat().st_size
        else:
            self._current_size = 0

    def _load_index(self) -> None:
        if self._index_path.exists():
            try:
                with open(self._index_path, 'r') as f:
                    raw = json.load(f)
                    # Convert string keys back to int
                    self._index = {int(k): v for k, v in raw.items()}
            except (json.JSONDecodeError, KeyError):
                self._index = {}

    def _save_index(self) -> None:
        with open(self._index_path, 'w') as f:
            json.dump(self._index, f)

    def allocate(self, size_bytes: int, block_id: Any) -> Optional[AllocInfo]:
        with self._lock:
            total_needed = self._HEADER_SIZE + size_bytes
            if self._current_size + total_needed > self.capacity_bytes:
                self._allocation_failures += 1
                return None

            self._alloc_counter += 1
            alloc = AllocInfo(
                alloc_id=self._alloc_counter,
                block_id=block_id,
                offset=self._current_size,
                size=size_bytes,
                tier=Tier.SSD,
            )

            if not self._available:
                # Degraded mode: use memory cache
                self._mem_cache[alloc.alloc_id] = b'\x00' * size_bytes
                self._index[alloc.alloc_id] = {"offset": -1, "size": size_bytes}
            else:
                try:
                    # Write header + zero-filled data
                    with open(self._data_path, 'ab') as f:
                        header = self._HEADER_FMT.pack(alloc.alloc_id, size_bytes)
                        f.write(header)
                        f.write(b'\x00' * size_bytes)

                    self._index[alloc.alloc_id] = {
                        "offset": alloc.offset, "size": size_bytes,
                    }
                    self._current_size += total_needed
                except OSError:
                    self._available = False
                    self._mem_cache[alloc.alloc_id] = b'\x00' * size_bytes
                    self._index[alloc.alloc_id] = {"offset": -1, "size": size_bytes}

            self._allocations[alloc.alloc_id] = alloc
            self._save_index()
            return alloc

    def free(self, alloc_id: int) -> bool:
        with self._lock:
            alloc = self._allocations.pop(alloc_id, None)
            if alloc is None:
                return False

            self._index.pop(alloc_id, None)
            self._mem_cache.pop(alloc_id, None)
            self._save_index()
            return True

    def write_data(self, alloc_id: int, data: bytes) -> bool:
        """Write actual KV data to an allocated block."""
        with self._lock:
            if alloc_id not in self._index:
                return False
            if not self._available or self._index[alloc_id]["offset"] < 0:
                self._mem_cache[alloc_id] = data
                return True
            try:
                entry = self._index[alloc_id]
                with open(self._data_path, 'r+b') as f:
                    f.seek(entry["offset"] + self._HEADER_SIZE)
                    f.write(data[:entry["size"]])
                return True
            except OSError:
                self._available = False
                self._mem_cache[alloc_id] = data
                return True

    def read_data(self, alloc_id: int) -> Optional[bytes]:
        """Read KV data from an allocated block."""
        with self._lock:
            if alloc_id in self._mem_cache:
                return self._mem_cache[alloc_id]
            if alloc_id not in self._index:
                return None
            if not self._available:
                return None
            try:
                entry = self._index[alloc_id]
                with open(self._data_path, 'rb') as f:
                    f.seek(entry["offset"] + self._HEADER_SIZE)
                    return f.read(entry["size"])
            except OSError:
                return None

    def collect_garbage(self) -> int:
        """Remove dead blocks (in index but not in _allocations). Returns bytes freed."""
        with self._lock:
            dead = [aid for aid in self._index if aid not in self._allocations]
            for aid in dead:
                self._index.pop(aid, None)
            self._save_index()
            # Actual space reclamation would require compaction (deferred)
            return len(dead)

    def compact(self) -> int:
        """Garbage collect dead blocks. Full compaction deferred."""
        return self.collect_garbage()

    @property
    def is_available(self) -> bool:
        return self._available
