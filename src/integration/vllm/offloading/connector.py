"""SAVER connector binding for the patched vLLM GPU block pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


class SAVEROffloadingConnector(OffloadingConnector):
    """Bind SAVER's scheduler policy to vLLM's optional GPU APC hook."""

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        assert self.connector_scheduler is not None
        gpu_block_pool.set_gpu_apc_hook(
            self.connector_scheduler.manager.get_gpu_apc_hook()
        )


__all__ = ["SAVEROffloadingConnector"]
