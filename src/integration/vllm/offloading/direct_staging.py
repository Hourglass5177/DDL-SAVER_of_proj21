"""Shared host staging used by the direct SSD-to-GPU load path."""

from __future__ import annotations

from collections import deque

import torch
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
)
from vllm.v1.kv_offload.cpu.gpu_worker import (
    SingleDirectionOffloadingHandler,
    pin_mmap_region,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


class DirectStagingLoadStoreSpec(BlockIDsLoadStoreSpec):
    """Worker-visible source slots containing complete SSD KV pages."""

    @staticmethod
    def medium() -> str:
        return "SAVER_SSD_DIRECT_STAGING"


class DirectStagingPool:
    """Scheduler-side fixed-slot allocator for the direct staging mmap."""

    def __init__(self, region: SharedOffloadRegion, block_bytes: int) -> None:
        self._region = region
        self._rows = region.create_kv_memoryview()
        self.block_bytes = int(block_bytes)
        self.capacity_blocks = int(region.num_blocks)
        self.capacity_bytes = self.capacity_blocks * self.block_bytes
        self._free = deque(range(self.capacity_blocks))
        self._leases: dict[str, tuple[int, ...]] = {}

    @property
    def rows(self) -> memoryview:
        return self._rows

    @property
    def used_blocks(self) -> int:
        return self.capacity_blocks - len(self._free)

    def reserve(self, owner: str, count: int) -> tuple[int, ...] | None:
        if count > len(self._free):
            return None
        slots = tuple(self._free.popleft() for _ in range(count))
        self._leases[owner] = slots
        return slots

    def release(self, owner: str) -> tuple[int, ...]:
        slots = self._leases.pop(owner, ())
        self._free.extend(slots)
        return slots

    def shutdown(self) -> None:
        self._rows.release()
        self._region.cleanup()


def create_direct_staging_handler(
    kv_caches: CanonicalKVCaches,
    *,
    block_size_factor: int,
    mmap_region: SharedOffloadRegion,
) -> SingleDirectionOffloadingHandler:
    """Build the native vLLM CPU-to-GPU handler over direct staging rows."""
    pin_mmap_region(mmap_region)
    gpu_tensors: list[torch.Tensor] = []
    staging_tensors: list[torch.Tensor] = []
    for kv_cache_tensor in kv_caches.tensors:
        gpu_page_bytes = kv_cache_tensor.page_size_bytes
        gpu_tensors.append(
            kv_cache_tensor.tensor.view(torch.int8).view((-1, gpu_page_bytes))
        )
        staging_tensors.append(
            mmap_region.create_next_view(gpu_page_bytes * block_size_factor)
        )
    return SingleDirectionOffloadingHandler(
        gpu_tensors=gpu_tensors,
        cpu_tensors=staging_tensors,
        block_size_factor=block_size_factor,
        kv_cache_groups_data_refs=kv_caches.group_data_refs,
        gpu_to_cpu=False,
        mmap_region=mmap_region,
    )
