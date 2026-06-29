"""SAVER real-system policies — SuperAdaptiveVersatileEviction,Reloading,Reduction.

These policies are designed to work through the LMCache BaseCachePolicy
and Proj21Connector interfaces without modifying vLLM source code.

Registration:
    from src.policy.saver_eviction import SAVEREvictionPolicy
    from src.policy.saver_loading import SAVERLoadingPolicy
    from src.policy.saver_prefetch import SAVERPrefetchPolicy

    # Register into LMCache POLICY_MAPPING
    from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING
    POLICY_MAPPING["SAVER"] = SAVEREvictionPolicy
"""

from src.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase
from src.policy.saver_eviction import SAVEREvictionPolicy
from src.policy.saver_loading import SAVERLoadingPolicy
from src.policy.saver_prefetch import SAVERPrefetchPolicy

__all__ = [
    "SAVERCoordinator",
    "WorkloadPhase",
    "SAVEREvictionPolicy",
    "SAVERLoadingPolicy",
    "SAVERPrefetchPolicy",
]
