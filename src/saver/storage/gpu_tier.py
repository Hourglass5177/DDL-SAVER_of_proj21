"""GPU storage tier — wraps vLLM BlockPool for SAVER-controlled allocation/eviction.

Uses bind_gpu_block_pool() to obtain the BlockPool reference from vLLM.
"""

from __future__ import annotations

from typing import Any, Optional

from .base import AllocInfo, StorageTier, Tier


class GpuTier(StorageTier):
    """GPU tier that wraps vLLM's BlockPool.

    Does NOT own the GPU memory — vLLM manages it. This tier provides
    the StorageTier interface for the SAVER coordinator, translating
    allocate/free into BlockPool operations (touch, free_blocks, etc.).
    """

    def __init__(self, capacity_bytes: int = 0):
        super().__init__(capacity_bytes, Tier.GPU)
        self._block_pool: Any = None  # Bound later via bind()
        self._block_map: dict[int, int] = {}  # alloc_id → block_id
        self._payloads: dict[int, bytes] = {}  # fake/test payload backing

    def bind(self, block_pool: Any) -> None:
        """Bind to vLLM's BlockPool (called from connector's bind_gpu_block_pool)."""
        self._block_pool = block_pool
        if block_pool is not None:
            # Estimate capacity from block count
            pool = block_pool
            num_blocks = getattr(pool, 'num_gpu_blocks', 0)
            block_size = 16 * 114688  # ~1.8 MB per block for Qwen3-1.7B
            if self.capacity_bytes == 0:
                self.capacity_bytes = num_blocks * block_size

    def allocate(self, size_bytes: int, block_id: Any) -> Optional[AllocInfo]:
        """Allocate via BlockPool. Returns AllocInfo on success."""
        if self._block_pool is None:
            if size_bytes > self.free_bytes:
                self._allocation_failures += 1
                return None
            self._alloc_counter += 1
            alloc = AllocInfo(
                alloc_id=self._alloc_counter,
                block_id=block_id,
                offset=self._alloc_counter,
                size=size_bytes,
                tier=Tier.GPU,
            )
            self._allocations[alloc.alloc_id] = alloc
            self._block_map[alloc.alloc_id] = alloc.offset
            return alloc

        try:
            pool = self._block_pool
            new_blocks = pool.get_new_blocks(1)
            if not new_blocks:
                self._allocation_failures += 1
                return None

            block = new_blocks[0]
            bid = block.block_id

            self._alloc_counter += 1
            alloc = AllocInfo(
                alloc_id=self._alloc_counter,
                block_id=block_id,
                offset=bid,
                size=size_bytes,
                tier=Tier.GPU,
            )
            self._allocations[alloc.alloc_id] = alloc
            self._block_map[alloc.alloc_id] = bid
            return alloc
        except Exception:
            self._allocation_failures += 1
            return None

    def free(self, alloc_id: int) -> bool:
        """Release block back to BlockPool."""
        alloc = self._allocations.pop(alloc_id, None)
        if alloc is None or self._block_pool is None:
            self._payloads.pop(alloc_id, None)
            return alloc is not None
        self._payloads.pop(alloc_id, None)

        bid = self._block_map.pop(alloc_id, None)
        if bid is not None:
            try:
                block = self._block_pool.blocks[bid]
                self._block_pool.free_blocks([block])
            except Exception:
                pass
        return True

    def compact(self) -> int:
        """GPU defragmentation not supported — delegate to vLLM."""
        return 0

    def protect(self, block_ids: list[int]) -> None:
        """Touch blocks to prevent eviction (increment ref_cnt)."""
        if self._block_pool is None:
            return
        try:
            blocks = [self._block_pool.blocks[bid] for bid in block_ids
                      if bid < len(self._block_pool.blocks)]
            if blocks:
                self._block_pool.touch(blocks)
        except Exception:
            pass

    def get_block_pool(self) -> Any:
        return self._block_pool

    def write_data(self, alloc_id: int, data: bytes) -> bool:
        alloc = self._allocations.get(alloc_id)
        if alloc is None:
            return False
        self._payloads[alloc_id] = bytes(data[:alloc.size])
        return True

    def read_data(self, alloc_id: int) -> Optional[bytes]:
        return self._payloads.get(alloc_id)
