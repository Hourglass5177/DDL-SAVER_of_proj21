"""Proj21 OffloadingSpec — injects SAVER CachePolicy into vLLM offload pipeline.

Loaded by ``OffloadingSpecFactory`` via ``spec_module_path`` in
``kv_connector_extra_config``.  Registers ``Proj21SAVERCachePolicy``
with the CPU offloading manager's policy registry so it is used for
GPU→CPU eviction decisions — all without modifying vLLM source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingManager
from vllm.v1.kv_offload.cpu import manager as _cpu_mgr
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

from src.runtime.proj21_cache_policy import Proj21SAVERCachePolicy

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


class Proj21TieringOffloadingSpec(CPUOffloadingSpec):
    """CPUOffloadingSpec that injects Proj21SAVERCachePolicy.

    Usage: same as CPUOffloadingSpec but with ``eviction_policy: "proj21-saver"``.
    """

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig):
        # Register our policy BEFORE super().__init__ reads eviction_policy
        _cpu_mgr._CACHE_POLICIES.setdefault(
            "proj21-saver", Proj21SAVERCachePolicy)
        super().__init__(vllm_config, kv_cache_config)
        self.eviction_policy = "proj21-saver"

    @override
    def get_manager(self) -> OffloadingManager:
        # Re-register in case of module reload
        _cpu_mgr._CACHE_POLICIES["proj21-saver"] = Proj21SAVERCachePolicy
        self.eviction_policy = "proj21-saver"
        return super().get_manager()


# Register in vLLM's factory registry at import time (bypass spec_module_path)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
OffloadingSpecFactory._registry["Proj21TieringOffloadingSpec"] = (
    lambda: Proj21TieringOffloadingSpec)
