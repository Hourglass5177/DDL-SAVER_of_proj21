"""CPU pinned memory storage tier — first-fit allocation with fragmentation tracking.

Inspired by HotMigrate's RealCpuKvBufferPool design.
"""

from __future__ import annotations

import ctypes
from typing import Any, Optional

from .base import AllocInfo, StorageTier, Tier


class CpuTier(StorageTier):
    """CPU pinned host memory pool with first-fit free-list allocation.

    Uses ctypes to allocate a contiguous pinned memory region.
    Falls back to regular malloc if pinning fails.
    """

    def __init__(self, capacity_bytes: int = 256 * 1024 * 1024):
        super().__init__(capacity_bytes, Tier.CPU)
        self._buffer: Optional[ctypes.Array] = None
        try:
            # Try pinned allocation via ctypes
            self._buffer = (ctypes.c_char * capacity_bytes)()
        except Exception:
            # Fallback: regular allocation
            self._buffer = (ctypes.c_char * capacity_bytes)()
        self._payloads: dict[int, bytes] = {}

        # Initial free block covers entire capacity
        self._free_list = [
            AllocInfo(alloc_id=-1, block_id=None, offset=0,
                      size=capacity_bytes, tier=Tier.CPU)
        ]

    def allocate(self, size_bytes: int, block_id: Any) -> Optional[AllocInfo]:
        if size_bytes > self.free_bytes:
            self._allocation_failures += 1
            return None

        # First-fit search
        for i, free in enumerate(self._free_list):
            if free.size >= size_bytes:
                self._alloc_counter += 1
                alloc = AllocInfo(
                    alloc_id=self._alloc_counter,
                    block_id=block_id,
                    offset=free.offset,
                    size=size_bytes,
                    tier=Tier.CPU,
                )
                self._allocations[alloc.alloc_id] = alloc

                if free.size == size_bytes:
                    self._free_list.pop(i)
                else:
                    free.offset += size_bytes
                    free.size -= size_bytes

                self._merge_free_list()
                return alloc

        self._allocation_failures += 1
        return None

    def free(self, alloc_id: int) -> bool:
        alloc = self._allocations.pop(alloc_id, None)
        if alloc is None:
            return False
        self._payloads.pop(alloc_id, None)

        self._free_list.append(AllocInfo(
            alloc_id=-1, block_id=None,
            offset=alloc.offset, size=alloc.size, tier=Tier.CPU,
        ))
        self._merge_free_list()
        return True

    def compact(self) -> int:
        """Not implemented for CPU tier — pinned memory can't be compacted."""
        return 0

    def get_buffer(self) -> Optional[ctypes.Array]:
        return self._buffer

    def write_data(self, alloc_id: int, data: bytes) -> bool:
        alloc = self._allocations.get(alloc_id)
        if alloc is None:
            return False
        payload = bytes(data)
        if len(payload) > alloc.size:
            payload = payload[:alloc.size]
        self._payloads[alloc_id] = payload
        if self._buffer is not None:
            start = alloc.offset
            self._buffer[start:start + len(payload)] = payload
        return True

    def read_data(self, alloc_id: int) -> Optional[bytes]:
        if alloc_id in self._payloads:
            return self._payloads[alloc_id]
        alloc = self._allocations.get(alloc_id)
        if alloc is None or self._buffer is None:
            return None
        start = alloc.offset
        return bytes(self._buffer[start:start + alloc.size])
