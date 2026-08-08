"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


@dataclass
class _PreforwardPending:
    keys: tuple
    pending_count: int


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self._preforward_job_id = -1
        self._preforward_pending: dict[int, _PreforwardPending] = {}

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.manager.record_cache_geometry(
            gpu_block_pool.num_gpu_blocks
        )
        hook = self.connector_scheduler.manager.get_gpu_apc_hook()
        if self.connector_scheduler.config.block_size_factor != 1:
            hook = None
        gpu_block_pool.set_gpu_apc_hook(hook)

    def build_connector_meta(self, scheduler_output) -> KVConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output)
        assert isinstance(metadata, OffloadingConnectorMetadata)
        assert self.connector_scheduler is not None
        batch = self.connector_scheduler.manager.take_gpu_demotion_batch()
        if batch is not None:
            job_id = self._preforward_job_id
            self._preforward_job_id -= 1
            metadata.preforward_store_jobs[job_id] = TransferJob(
                req_id=batch.req_context.req_id,
                transfer_spec=batch.transfer_spec,
            )
            self._preforward_pending[job_id] = _PreforwardPending(
                keys=batch.keys,
                pending_count=self.connector_scheduler.config.num_workers,
            )
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        worker_meta = connector_output.kv_connector_worker_meta
        if isinstance(worker_meta, OffloadingWorkerMetadata):
            for job_id in tuple(worker_meta.completed_jobs):
                pending = self._preforward_pending.get(job_id)
                if pending is None:
                    continue
                pending.pending_count -= worker_meta.completed_jobs.pop(job_id)
                if pending.pending_count == 0:
                    self.connector_scheduler.manager.complete_gpu_demotion(
                        pending.keys, True
                    )
                    del self._preforward_pending[job_id]
        return super().update_connector_output(connector_output)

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

    def _finish_gpu_policy(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        hook = self.connector_scheduler.manager.get_gpu_apc_hook()
        if hook is None:
            return
        hook.finish_request(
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
        self._finish_gpu_policy(request)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ):
        self._finish_gpu_policy(request)
        return super().request_finished_all_groups(request, block_ids)


__all__ = ["SAVEROffloadingConnector"]
