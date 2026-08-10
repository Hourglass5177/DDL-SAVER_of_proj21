"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId

    from .policy import SAVERPolicyCoordinator


class SAVERLastCopyGPUAPCShadow:
    """Observe native GPU APC placement without changing allocator choices."""

    admission_enabled = False
    victim_selection_enabled = True
    access_tracking_enabled = True

    def __init__(self, coordinator: "SAVERPolicyCoordinator") -> None:
        self._coordinator = coordinator

    def admit(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> Sequence[bool]:
        del request_id
        return (True,) * len(candidates)

    def close_admission(
        self,
        request_id: str,
        admitted_keys: Sequence["BlockHashWithGroupId"],
        bypassed_keys: Sequence["BlockHashWithGroupId"],
    ) -> None:
        del request_id, admitted_keys, bypassed_keys

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> None:
        self._coordinator.observe_gpu_request(request_id)
        self._coordinator.mark_gpu_resident(key for _position, key in candidates)

    def stage_new_blocks(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> None:
        self.stage_hits(request_id, candidates)

    def complete_access(self, request_id: str, completed_blocks: int) -> None:
        del request_id, completed_blocks

    def prepare_native_victims(
        self,
        request_id: str,
        candidates: Sequence[
            tuple[int, int, "BlockHashWithGroupId | None"]
        ],
        native_handles: Sequence[int],
    ) -> tuple[Any, Sequence[int] | None]:
        del candidates, native_handles
        self._coordinator.observe_gpu_request(request_id)
        return None, None

    def close_native_victims(
        self,
        request_id: str,
        token: Any,
        selected: Sequence[tuple[int, int, "BlockHashWithGroupId"]],
        applied: Sequence[tuple[int, int, "BlockHashWithGroupId"]],
    ) -> None:
        del token
        self._coordinator.record_gpu_native_victims(
            request_id,
            (key for _handle, _block_id, key in selected),
            (key for _handle, _block_id, key in applied),
        )


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.manager.record_cache_geometry(
            gpu_block_pool.num_gpu_blocks
        )
        manager = self.connector_scheduler.manager
        hook = (
            SAVERLastCopyGPUAPCShadow(manager.coordinator)
            if manager.last_copy_shadow_enabled
            else None
        )
        gpu_block_pool.set_gpu_apc_hook(hook)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        group_config = self.connector_scheduler.config.kv_group_configs[0]
        self.connector_scheduler.manager.set_external_lookup_position_base(
            request.request_id,
            num_computed_tokens // group_config.offloaded_block_size,
        )
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def _finish_policy(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.manager.finish_request_policy(
            request.request_id,
            commit_allowed=request.status
            in {
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_REPETITION,
            },
        )

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ):
        self._finish_policy(request)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ):
        self._finish_policy(request)
        return super().request_finished_all_groups(request, block_ids)


__all__ = ["SAVERLastCopyGPUAPCShadow", "SAVEROffloadingConnector"]
