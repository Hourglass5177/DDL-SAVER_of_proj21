"""KV Cache management policies — pluggable strategies for placement, eviction,
migration, and prefetch."""

from src.simulator.policy.base import (
    PlacementPolicy,
    EvictionPolicy,
    MigrationPolicy,
    PrefetchPolicy,
)
from src.simulator.policy.eviction import (
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
)
from src.simulator.policy.placement import AlwaysGPUPlacement
from src.simulator.policy.migration import (
    NoMigration,
    PromoteOnAccess,
    LazyDemotion,
)
from src.simulator.policy.prefetch import (
    NoPrefetch,
    SequentialPrefetch,
    NextTokenPrefetch,
)

__all__ = [
    # interfaces
    "PlacementPolicy",
    "EvictionPolicy",
    "MigrationPolicy",
    "PrefetchPolicy",
    # eviction
    "LRUEviction",
    "LFUEviction",
    "FIFOEviction",
    "GreedyEviction",
    # placement
    "AlwaysGPUPlacement",
    # migration
    "NoMigration",
    "PromoteOnAccess",
    "LazyDemotion",
    # prefetch
    "NoPrefetch",
    "SequentialPrefetch",
    "NextTokenPrefetch",
]
