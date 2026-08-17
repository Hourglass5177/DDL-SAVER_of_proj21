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

    from ..preemption import InstrumentedRequestPreemptionHook


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        assert self.connector_scheduler is not None
        self._gpu_block_pool = gpu_block_pool
        self._active_kv_original_prefix_cache_flags: dict[str, bool] = {}
        manager = self.connector_scheduler.manager
        manager.record_cache_geometry(gpu_block_pool.num_gpu_blocks)
        gpu_block_pool.set_gpu_apc_hook(getattr(manager, "gpu_apc_hook", None))
        set_cpu_provider = getattr(
            manager, "set_request_preemption_cpu_provider", None
        )
        if callable(set_cpu_provider):
            set_cpu_provider(self.get_request_cpu_backed_prefix_stats)
        if manager.ssd_last_copy_admission_enabled:
            manager.set_gpu_residency_probe(
                gpu_block_pool.is_gpu_apc_resident
            )

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        request.active_kv_streaming = False
        self.connector_scheduler.on_new_request(request)

    def prepare_active_kv_request(
        self,
        request: Request,
        active_request_count: int,
    ) -> bool:
        """Reserve the streaming path only for one oversized request."""
        assert self.connector_scheduler is not None
        if request.active_kv_streaming:
            return True
        if (
            not self.connector_scheduler.active_kv_streaming
            or active_request_count != 1
        ):
            request.active_kv_streaming = False
            return False

        group_config = self.connector_scheduler.config.kv_group_configs[0]
        pool = self._gpu_block_pool
        required_blocks = cdiv(
            request.num_prompt_tokens + request.max_tokens,
            group_config.gpu_block_size,
        )
        if required_blocks <= pool.get_num_active_kv_resident_blocks():
            request.active_kv_streaming = False
            return False

        scratch_blocks = self.connector_scheduler.active_kv_scratch_blocks
        if not pool.active_kv_scratch_blocks:
            if pool.get_num_free_blocks() < scratch_blocks:
                return False
            scratch_ids = pool.reserve_active_kv_scratch(scratch_blocks)
            self.connector_scheduler.manager.set_active_kv_scratch_block_ids(
                scratch_ids
            )
        request.active_kv_streaming = True
        original_flags = getattr(
            self, "_active_kv_original_prefix_cache_flags", None
        )
        if original_flags is None:
            original_flags = self._active_kv_original_prefix_cache_flags = {}
        original_flags[request.request_id] = (
            request.skip_reading_prefix_cache
        )
        request.skip_reading_prefix_cache = True
        return True

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        # The scheduler calls this hook only while the request has no computed
        # tokens.  PrefillStats may be attached after an earlier lookup retry,
        # so preemption state is the stable initial-vs-resume discriminator.
        initial_prefill = request.num_preemptions == 0
        if getattr(request, "active_kv_streaming", False):
            group_config = self.connector_scheduler.config.kv_group_configs[0]
            manager = self.connector_scheduler.manager
            manager.set_external_lookup_position_base(
                request.request_id,
                num_computed_tokens // group_config.offloaded_block_size,
                initial_prefill=initial_prefill,
            )
            return self.connector_scheduler.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        group_config = self.connector_scheduler.config.kv_group_configs[0]
        self.connector_scheduler.manager.set_external_lookup_position_base(
            request.request_id,
            num_computed_tokens // group_config.offloaded_block_size,
            initial_prefill=initial_prefill,
        )
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def _release_active_kv_scratch(self, request: Request) -> None:
        if not request.active_kv_streaming:
            return
        pool = self._gpu_block_pool
        if pool.active_kv_scratch_blocks:
            pool.release_active_kv_scratch()
            self.connector_scheduler.manager.set_active_kv_scratch_block_ids(())
        request.active_kv_streaming = False
        request.skip_reading_prefix_cache = (
            self._active_kv_original_prefix_cache_flags.pop(
                request.request_id, False
            )
        )

    def get_request_cpu_backed_prefix_stats(
        self,
        request_id: str,
    ) -> tuple[int, int]:
        """Read complete CPU-ready request prefixes from scheduler state."""
        assert self.connector_scheduler is not None
        request_status = self.connector_scheduler._req_status[request_id]
        key_groups = tuple(
            tuple(group_state.offload_keys)
            for group_state in request_status.group_states
        )
        return self.connector_scheduler.manager.cpu_ready_prefix_stats(key_groups)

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
        try:
            return super().request_finished(request, block_ids)
        finally:
            self._release_active_kv_scratch(request)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ):
        self._finish_policy(request)
        try:
            return super().request_finished_all_groups(request, block_ids)
        finally:
            self._release_active_kv_scratch(request)

    def get_request_preemption_hook(self) -> InstrumentedRequestPreemptionHook:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.manager.get_request_preemption_hook()


__all__ = ["SAVEROffloadingConnector"]
