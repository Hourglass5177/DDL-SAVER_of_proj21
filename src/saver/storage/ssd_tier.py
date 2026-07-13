"""SSD segment-log storage tier — append-only data file with JSON sidecar index.

Inspired by SSD segment log design.
"""

from __future__ import annotations

import hashlib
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
    Lazy deletion: entries are removed from the index and compaction reclaims
    physical bytes. I/O failures fail closed; RAM is never reported as SSD.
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

        # Index: alloc_id → {"offset": int, "size": int, "block_id": JSON value}
        self._index: dict[int, dict] = {}

        # Ensure directories exist
        self._data_path.parent.mkdir(parents=True, exist_ok=True)
        self._index_path.parent.mkdir(parents=True, exist_ok=True)

        # Physical usage is independent of logical live bytes.
        self._current_size = (
            self._data_path.stat().st_size if self._data_path.exists() else 0
        )

        # Restore live allocations so a new manager can recover SSD payloads.
        self._load_index()

    def _load_index(self) -> None:
        if self._index_path.exists():
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                schema_version = int(raw.get("schema_version", 1)) if isinstance(raw, dict) else 1
                records = raw.get("allocations", raw) if isinstance(raw, dict) else {}
                for key, entry in records.items():
                    aid = int(key)
                    offset = int(entry["offset"])
                    size = int(entry["size"])
                    complete = bool(entry.get("complete", schema_version < 3))
                    if (not complete or offset < 0 or size < 0
                            or not self._entry_is_valid(aid, offset, size)):
                        continue
                    block_id = entry.get("block_id", f"recovered:{aid}")
                    alloc = AllocInfo(aid, block_id, offset, size, Tier.SSD)
                    self._index[aid] = {
                        "offset": offset,
                        "size": size,
                        "block_id": block_id,
                        "complete": True,
                        "checksum": entry.get("checksum"),
                    }
                    self._allocations[aid] = alloc
                    self._alloc_counter = max(self._alloc_counter, aid)
            except (OSError, TypeError, ValueError, json.JSONDecodeError, KeyError):
                self._index = {}
                self._allocations = {}

    def _entry_is_valid(self, alloc_id: int, offset: int, size: int) -> bool:
        if offset + self._HEADER_SIZE + size > self._current_size:
            return False
        try:
            with open(self._data_path, "rb") as data_file:
                data_file.seek(offset)
                header = data_file.read(self._HEADER_SIZE)
            return header == self._HEADER_FMT.pack(alloc_id, size)
        except OSError:
            return False

    def _save_index(self, index: dict[int, dict] | None = None) -> None:
        records = self._index if index is None else index
        payload = {"schema_version": 3, "allocations": records}
        temp_path = self._index_path.with_name(
            f"{self._index_path.name}.tmp.{os.getpid()}"
        )
        with open(temp_path, "w", encoding="utf-8") as index_file:
            json.dump(payload, index_file, sort_keys=True)
            index_file.flush()
            os.fsync(index_file.fileno())
        os.replace(temp_path, self._index_path)

    def allocate(self, size_bytes: int, block_id: Any) -> Optional[AllocInfo]:
        with self._lock:
            if size_bytes <= 0 or not self._available:
                self._allocation_failures += 1
                return None
            total_needed = self._HEADER_SIZE + size_bytes
            if self._current_size + total_needed > self.capacity_bytes:
                self.compact()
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

            try:
                with open(self._data_path, "ab") as data_file:
                    data_file.write(self._HEADER_FMT.pack(alloc.alloc_id, size_bytes))
                    data_file.write(b"\x00" * size_bytes)
                    data_file.flush()
                    os.fsync(data_file.fileno())
                self._current_size += total_needed
                self._index[alloc.alloc_id] = {
                    "offset": alloc.offset,
                    "size": size_bytes,
                    "block_id": self._json_block_id(block_id),
                    "complete": False,
                    "checksum": None,
                }
                self._allocations[alloc.alloc_id] = alloc
                self._save_index()
                return alloc
            except OSError:
                self._available = False
                self._index.pop(alloc.alloc_id, None)
                self._allocations.pop(alloc.alloc_id, None)
                try:
                    with open(self._data_path, "r+b") as data_file:
                        data_file.truncate(alloc.offset)
                    self._current_size = alloc.offset
                except OSError:
                    pass
                self._allocation_failures += 1
                return None

    def free(self, alloc_id: int) -> bool:
        with self._lock:
            alloc = self._allocations.pop(alloc_id, None)
            if alloc is None:
                return False

            entry = self._index.pop(alloc_id, None)
            try:
                self._save_index()
                return True
            except OSError:
                self._allocations[alloc_id] = alloc
                if entry is not None:
                    self._index[alloc_id] = entry
                self._available = False
                return False

    def write_data(self, alloc_id: int, data: bytes) -> bool:
        """Write actual KV data to an allocated block."""
        with self._lock:
            if alloc_id not in self._index:
                return False
            if not self._available:
                return False
            entry = self._index[alloc_id]
            if len(data) != entry["size"]:
                return False
            try:
                with open(self._data_path, "r+b") as data_file:
                    data_file.seek(entry["offset"] + self._HEADER_SIZE)
                    data_file.write(data)
                    data_file.flush()
                    os.fsync(data_file.fileno())
                entry["checksum"] = hashlib.sha256(data).hexdigest()
                entry["complete"] = True
                self._save_index()
                return True
            except OSError:
                entry["complete"] = False
                entry["checksum"] = None
                self._available = False
                return False

    def read_data(self, alloc_id: int) -> Optional[bytes]:
        """Read KV data from an allocated block."""
        with self._lock:
            if alloc_id not in self._index:
                return None
            if not self._available:
                return None
            try:
                entry = self._index[alloc_id]
                if not entry.get("complete", False):
                    return None
                with open(self._data_path, "rb") as data_file:
                    data_file.seek(entry["offset"] + self._HEADER_SIZE)
                    payload = data_file.read(entry["size"])
                if len(payload) != entry["size"]:
                    return None
                checksum = entry.get("checksum")
                if checksum and hashlib.sha256(payload).hexdigest() != checksum:
                    return None
                return payload
            except OSError:
                self._available = False
                return None

    def collect_garbage(self) -> int:
        """Compact the segment log and return reclaimed physical bytes."""
        return self.compact()

    def compact(self) -> int:
        """Rewrite live records into a dense segment and atomically publish it."""
        with self._lock:
            if not self._available:
                return 0
            old_size = self._current_size
            temp_data = self._data_path.with_name(
                f"{self._data_path.name}.compact.{os.getpid()}"
            )
            new_index: dict[int, dict] = {}
            new_offsets: dict[int, int] = {}
            offset = 0
            try:
                with open(temp_data, "wb") as output:
                    for alloc_id, alloc in sorted(
                        self._allocations.items(),
                        key=lambda item: item[1].offset,
                    ):
                        payload = self.read_data(alloc_id)
                        if payload is None or len(payload) != alloc.size:
                            raise OSError(f"unable to read live SSD allocation {alloc_id}")
                        output.write(self._HEADER_FMT.pack(alloc_id, alloc.size))
                        output.write(payload)
                        new_offsets[alloc_id] = offset
                        new_index[alloc_id] = {
                            "offset": offset,
                            "size": alloc.size,
                            "block_id": self._json_block_id(alloc.block_id),
                            "complete": True,
                            "checksum": hashlib.sha256(payload).hexdigest(),
                        }
                        offset += self._HEADER_SIZE + alloc.size
                    output.flush()
                    os.fsync(output.fileno())
                self._save_index(new_index)
                os.replace(temp_data, self._data_path)
            except OSError:
                try:
                    temp_data.unlink(missing_ok=True)
                except OSError:
                    pass
                self._available = False
                return 0

            self._index = new_index
            for alloc_id, new_offset in new_offsets.items():
                self._allocations[alloc_id].offset = new_offset
            self._current_size = offset
            return max(0, old_size - offset)

    def list_allocations(self) -> tuple[AllocInfo, ...]:
        """Return restored/live allocations for manager ledger recovery."""
        with self._lock:
            return tuple(self._allocations.values())

    @staticmethod
    def _json_block_id(block_id: Any) -> Any:
        if block_id is None or isinstance(block_id, (str, int, float, bool)):
            return block_id
        return repr(block_id)

    @property
    def is_available(self) -> bool:
        return self._available
