"""proj21 minimal out-of-tree KV Connector — smoke-test skeleton.

This is a minimal ``KVConnectorBase_V1`` implementation that operates as a
**transparent pass-through**: it returns zero external tokens on every
lookup, performs no KV load/store, and emits no events.

It exists to validate that vLLM can dynamically load a custom Connector
from outside the vLLM source tree, using only ``kv_transfer_config``::

    kv_transfer_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
    }

This smoke test does NOT implement any eviction, loading, or compression
strategy — those will be added in later milestones.  It only proves the
out-of-tree loading path.

Verified with: vLLM 0.23.0, LMCache 0.4.7, Python 3.12, WSL2.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class Proj21Metadata(KVConnectorMetadata):
    """Opaque metadata blob sent from scheduler connector to worker connector.

    For the minimal smoke test this carries no data — every request is a
    cold miss and the worker performs no operations.
    """

    pass


class Proj21Connector(KVConnectorBase_V1):
    """Minimal out-of-tree KV Connector for proj21.

    **Scheduler side** — always returns zero external tokens (cold miss),
    so vLLM computes every token from scratch.  Builds an empty metadata
    blob for the worker.

    **Worker side** — no-op for all load/save operations.  The forward
    pass proceeds as if no connector were present.

    This class is intentionally minimal.  In later milestones it will be
    extended with eviction, loading, and compression strategy hooks.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        role_str = "SCHEDULER" if role == KVConnectorRole.SCHEDULER else "WORKER"
        logger.info(
            "Proj21Connector initialized (role=%s). "
            "This is the out-of-tree smoke-test connector.",
            role_str,
        )

    # ═══════════════════════════════════════════════════════
    #  Scheduler-side (abstract methods)
    # ═══════════════════════════════════════════════════════

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Always return zero — no external KV cache hits."""
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        """No-op — no external tokens to track."""
        pass

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        """Return an empty metadata blob."""
        return Proj21Metadata()

    # ═══════════════════════════════════════════════════════
    #  Worker-side (abstract methods)
    # ═══════════════════════════════════════════════════════

    def start_load_kv(
        self, forward_context: "ForwardContext", **kwargs: Any
    ) -> None:
        """No-op — nothing to load."""
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        """No-op — nothing was loaded."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """No-op — nothing to save."""
        pass

    def wait_for_save(self) -> None:
        """No-op — nothing was saved."""
        pass
