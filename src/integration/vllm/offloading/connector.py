"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId

    from .manager import SAVERTieringOffloadingManager


@dataclass(frozen=True)
class _GPUAccessIdentity:
    content_id: int
    first_request_id: str
    logical_position: int


class SAVERGPURestoreShadow:
    """Observe request-finish restore closure without changing GPU placement."""

    admission_enabled = False
    victim_selection_enabled = True
    access_tracking_enabled = True

    def __init__(
        self,
        manager: "SAVERTieringOffloadingManager",
        gpu_block_pool: "BlockPool",
    ) -> None:
        self._manager = manager
        self._gpu_block_pool = gpu_block_pool
        self._next_content_id = 1
        self._identities: dict["BlockHashWithGroupId", _GPUAccessIdentity] = {}
        self._applied: dict[
            str, list[tuple["BlockHashWithGroupId", int]]
        ] = {}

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

    def _stage(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> None:
        for logical_position, key in candidates:
            if key in self._identities:
                continue
            self._identities[key] = _GPUAccessIdentity(
                content_id=self._next_content_id,
                first_request_id=request_id,
                logical_position=int(logical_position),
            )
            self._next_content_id += 1

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> None:
        self._stage(request_id, candidates)

    def stage_new_blocks(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, "BlockHashWithGroupId"]],
    ) -> None:
        self._stage(request_id, candidates)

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
        del request_id, candidates, native_handles
        return None, None

    def close_native_victims(
        self,
        request_id: str,
        token: Any,
        selected: Sequence[tuple[int, int, "BlockHashWithGroupId"]],
        applied: Sequence[tuple[int, int, "BlockHashWithGroupId"]],
    ) -> None:
        del token, selected
        self._applied.setdefault(request_id, []).extend(
            (key, block_id) for _handle, block_id, key in applied
        )

    def finish_request(
        self,
        request_id: str,
        authoritative_block_ids: Sequence[int],
        *,
        clean: bool,
        preempted: bool = False,
    ) -> None:
        for old_key, block_id in self._applied.pop(request_id, ()):
            identity = self._identities[old_key]
            request_owned = False
            sole_owner = False
            incoming_complete = False
            cpu_ready = False
            if clean and not preempted:
                request_owned, sole_owner, incoming_complete = (
                    self._gpu_block_pool.inspect_gpu_restore_closure(
                        block_id, authoritative_block_ids
                    )
                )
                cpu_ready = self._manager.gpu_restore_shadow_cpu_ready(old_key)
            self._manager.record_gpu_restore_shadow(
                request_id=request_id,
                content_id=identity.content_id,
                first_request_id=identity.first_request_id,
                logical_position=identity.logical_position,
                block_id=block_id,
                clean=clean,
                preempted=preempted,
                cpu_ready=cpu_ready,
                request_owned=request_owned,
                sole_owner=sole_owner,
                incoming_complete=incoming_complete,
                closed=bool(
                    clean
                    and not preempted
                    and cpu_ready
                    and request_owned
                    and sole_owner
                    and incoming_complete
                ),
            )


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        manager = self.connector_scheduler.manager
        manager.record_cache_geometry(gpu_block_pool.num_gpu_blocks)
        self._gpu_restore_shadow = (
            SAVERGPURestoreShadow(manager, gpu_block_pool)
            if getattr(manager, "gpu_restore_shadow_enabled", False)
            else None
        )
        gpu_block_pool.set_gpu_apc_hook(self._gpu_restore_shadow)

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
            commit_allowed=self._clean_finish(request),
        )

    @staticmethod
    def _clean_finish(request: Request) -> bool:
        return request.status in {
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        }

    def _finish_gpu_restore_shadow(
        self,
        request: Request,
        block_ids: Sequence[int],
    ) -> None:
        hook = getattr(self, "_gpu_restore_shadow", None)
        if hook is not None:
            hook.finish_request(
                request.request_id,
                block_ids,
                clean=self._clean_finish(request),
                preempted=request.num_preemptions > 0,
            )

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ):
        self._finish_gpu_restore_shadow(request, block_ids)
        self._finish_policy(request)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ):
        self._finish_gpu_restore_shadow(
            request,
            tuple(block_id for group in block_ids for block_id in group),
        )
        self._finish_policy(request)
        return super().request_finished_all_groups(request, block_ids)


__all__ = ["SAVERGPURestoreShadow", "SAVEROffloadingConnector"]
