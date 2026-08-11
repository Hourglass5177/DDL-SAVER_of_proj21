"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId

    from .manager import SAVERTieringOffloadingManager


class SAVERGPUChainRetention:
    """Bridge completed GPU APC accesses into the existing chain engine."""

    admission_enabled = False
    victim_selection_enabled = False
    access_tracking_enabled = True

    def __init__(self, manager: SAVERTieringOffloadingManager) -> None:
        self._manager = manager

    def admit(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, BlockHashWithGroupId]],
    ) -> Sequence[bool]:
        del request_id
        return (True,) * len(candidates)

    def close_admission(
        self,
        request_id: str,
        admitted_keys: Sequence[BlockHashWithGroupId],
        bypassed_keys: Sequence[BlockHashWithGroupId],
    ) -> None:
        del request_id, admitted_keys, bypassed_keys

    def _stage(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, BlockHashWithGroupId]],
        *,
        reused: bool,
    ) -> None:
        self._manager.stage_gpu_apc_access(
            request_id,
            tuple((position, OffloadKey(key)) for position, key in candidates),
            reused=reused,
        )

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, BlockHashWithGroupId]],
    ) -> None:
        self._stage(request_id, candidates, reused=True)

    def stage_new_blocks(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, BlockHashWithGroupId]],
    ) -> None:
        self._stage(request_id, candidates, reused=False)

    def complete_access(self, request_id: str, completed_blocks: int) -> None:
        self._manager.complete_gpu_apc_access(request_id, completed_blocks)

    def prepare_native_victims(
        self,
        request_id: str,
        candidates: Sequence[
            tuple[int, int, BlockHashWithGroupId | None]
        ],
        native_handles: Sequence[int],
    ) -> tuple[Any, Sequence[int] | None]:
        del request_id, candidates, native_handles
        return None, None

    def close_native_victims(
        self,
        request_id: str,
        token: Any,
        selected: Sequence[tuple[int, int, BlockHashWithGroupId]],
        applied: Sequence[tuple[int, int, BlockHashWithGroupId]],
    ) -> None:
        del request_id, token
        self._manager.close_gpu_apc_eviction(
            tuple(OffloadKey(key) for _handle, _block_id, key in selected),
            tuple(OffloadKey(key) for _handle, _block_id, key in applied),
        )


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self._gpu_block_pool = gpu_block_pool
        manager = self.connector_scheduler.manager
        manager.record_cache_geometry(gpu_block_pool.num_gpu_blocks)
        gpu_block_pool.set_gpu_apc_hook(
            SAVERGPUChainRetention(manager)
            if manager.policy_mode == "chain"
            else None
        )
        if self.connector_scheduler.active_kv_streaming:
            scratch_ids = gpu_block_pool.reserve_active_kv_scratch(
                self.connector_scheduler.active_kv_scratch_blocks
            )
            manager.set_active_kv_scratch_block_ids(scratch_ids)
        if manager.ssd_last_copy_admission_enabled:
            manager.set_gpu_residency_probe(
                gpu_block_pool.is_gpu_apc_resident
            )

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        if self.connector_scheduler.active_kv_streaming:
            request.active_kv_streaming = True
            request.skip_reading_prefix_cache = True
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        if self.connector_scheduler.active_kv_streaming:
            group_config = self.connector_scheduler.config.kv_group_configs[0]
            manager = self.connector_scheduler.manager
            pool = self._gpu_block_pool
            if request.active_kv_streaming:
                required_blocks = cdiv(
                    request.num_prompt_tokens + request.max_tokens,
                    group_config.gpu_block_size,
                )
                if required_blocks <= pool.get_num_active_kv_resident_blocks():
                    if self.connector_scheduler.active_kv_scratch_in_use():
                        return None, False
                    pool.release_active_kv_scratch()
                    manager.set_active_kv_scratch_block_ids(())
                    request.active_kv_streaming = False
                    request.skip_reading_prefix_cache = False
                    return None, False
                elif not pool.active_kv_scratch_blocks:
                    scratch_blocks = (
                        self.connector_scheduler.active_kv_scratch_blocks
                    )
                    if pool.get_num_free_blocks() < scratch_blocks:
                        return None, False
                    scratch_ids = pool.reserve_active_kv_scratch(scratch_blocks)
                    manager.set_active_kv_scratch_block_ids(scratch_ids)
            manager.set_external_lookup_position_base(
                request.request_id,
                num_computed_tokens // group_config.offloaded_block_size,
            )
            return self.connector_scheduler.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        group_config = self.connector_scheduler.config.kv_group_configs[0]
        self.connector_scheduler.manager.set_external_lookup_position_base(
            request.request_id,
            num_computed_tokens // group_config.offloaded_block_size,
        )
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    @staticmethod
    def _clean_finish(request: Request) -> bool:
        return request.status in {
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        }

    def _finish_policy(
        self,
        request: Request,
        block_ids: Sequence[Sequence[int]] | None = None,
    ) -> None:
        assert self.connector_scheduler is not None
        clean = self._clean_finish(request)
        retention = self.connector_scheduler.manager.finish_request_policy(
            request.request_id,
            commit_allowed=clean,
        )
        if not clean or block_ids is None or not retention:
            return
        retained_ids: list[int] = []
        priorities: list[tuple[float, int]] = []
        for group, position, priority in retention:
            retained_ids.append(block_ids[group][position])
            priorities.append(priority)
        self._gpu_block_pool.set_soft_retention(retained_ids, priorities)
        self.connector_scheduler.manager.record_gpu_soft_retention(
            request.request_id,
            len(retained_ids),
        )

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ):
        self._finish_policy(request, (block_ids,))
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ):
        self._finish_policy(request, block_ids)
        return super().request_finished_all_groups(request, block_ids)


__all__ = ["SAVERGPUChainRetention", "SAVEROffloadingConnector"]
