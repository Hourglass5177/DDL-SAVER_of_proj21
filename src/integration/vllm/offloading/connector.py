"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self._gpu_block_pool = gpu_block_pool
        manager = self.connector_scheduler.manager
        manager.record_cache_geometry(gpu_block_pool.num_gpu_blocks)
        gpu_block_pool.set_gpu_apc_hook(None)
        if (
            self.connector_scheduler.active_kv_streaming
            and not getattr(
                self.connector_scheduler, "active_kv_layer_local", False
            )
        ):
            scratch_ids = gpu_block_pool.reserve_active_kv_scratch(
                self.connector_scheduler.active_kv_scratch_blocks
            )
            manager.set_active_kv_scratch_block_ids(scratch_ids)
        elif getattr(self.connector_scheduler, "active_kv_layer_local", False):
            manager.set_active_kv_scratch_block_ids(
                range(self.connector_scheduler.active_kv_scratch_blocks)
            )
        if manager.ssd_last_copy_admission_enabled:
            manager.set_gpu_residency_probe(
                gpu_block_pool.is_gpu_apc_resident
            )

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        if self.connector_scheduler.active_kv_streaming:
            request.active_kv_streaming = True
            request.active_kv_layer_local = getattr(
                self.connector_scheduler, "active_kv_layer_local", False
            )
            request.active_kv_resident_blocks = (
                self.connector_scheduler.active_kv_resident_blocks
            )
            request.active_kv_streamed_blocks = (
                self.connector_scheduler.active_kv_streamed_blocks
            )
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
                resident_capacity = (
                    pool.num_gpu_blocks - 1
                    if getattr(
                        self.connector_scheduler, "active_kv_layer_local", False
                    )
                    else pool.get_num_active_kv_resident_blocks()
                )
                if required_blocks <= resident_capacity:
                    if getattr(
                        self.connector_scheduler, "active_kv_layer_local", False
                    ):
                        request.active_kv_streaming = False
                        request.active_kv_layer_local = False
                        return self.connector_scheduler.get_num_new_matched_tokens(
                            request, num_computed_tokens
                        )
                    if self.connector_scheduler.active_kv_scratch_in_use():
                        return None, False
                    pool.release_active_kv_scratch()
                    manager.set_active_kv_scratch_block_ids(())
                    request.active_kv_streaming = False
                elif (
                    not getattr(
                        self.connector_scheduler, "active_kv_layer_local", False
                    )
                    and not pool.active_kv_scratch_blocks
                ):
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


__all__ = ["SAVEROffloadingConnector"]
