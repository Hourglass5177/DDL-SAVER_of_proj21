"""SAVER connector bindings for patched vLLM cache and scheduler hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool

    from ..preemption import InstrumentedRequestPreemptionHook


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's policies to vLLM's optional GPU and request hooks."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.manager.record_cache_geometry(
            gpu_block_pool.num_gpu_blocks
        )
        gpu_block_pool.set_gpu_apc_hook(None)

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

    def get_request_preemption_hook(self) -> "InstrumentedRequestPreemptionHook":
        """Expose policy selection without taking ownership of execution."""

        assert self.connector_scheduler is not None
        return self.connector_scheduler.manager.get_request_preemption_hook()


__all__ = ["SAVEROffloadingConnector"]
