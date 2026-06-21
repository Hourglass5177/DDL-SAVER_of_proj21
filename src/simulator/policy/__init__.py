"""KV Cache management policies — pluggable strategies for placement, eviction,
migration, prefetch, and loading."""

from src.simulator.policy.base import (
    PlacementPolicy,
    EvictionPolicy,
    MigrationPolicy,
    PrefetchPolicy,
    LoadingPolicy,
)
from src.simulator.policy.eviction import (
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
    SharedAwareEviction,
    CompletionAwareEviction,
    PrefixChainEviction,
    HybridEviction,
    CLOCKEviction,
    SIEVEviction,
    HyperbolicEviction,
    GDSFEviction,
    LRU2Eviction,
    SLRUEviction,
    CacheLib2QEviction,
    ARCEviction,
    MQEviction,
    PhaseAwareEviction,
    CostAwareEviction,
    FreqGuardEviction,
    PinnedAwareWrapper,
    AdaptiveHybridEviction,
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
from src.simulator.policy.loading import (
    FixedChunkLoading,
    AdaptiveChunkLoading,
    LoadOrRecompute,
)

__all__ = [
    # interfaces
    "PlacementPolicy",
    "EvictionPolicy",
    "MigrationPolicy",
    "PrefetchPolicy",
    "LoadingPolicy",
    # eviction
    "LRUEviction",
    "LFUEviction",
    "FIFOEviction",
    "GreedyEviction",
    "SharedAwareEviction",
    "CompletionAwareEviction",
    "PrefixChainEviction",
    "HybridEviction",
    "CLOCKEviction",
    "SIEVEviction",
    "HyperbolicEviction",
    "GDSFEviction",
    "LRU2Eviction",
    "SLRUEviction",
    "CacheLib2QEviction",
    "ARCEviction",
    "MQEviction",
    "PhaseAwareEviction",
    "CostAwareEviction",
    "FreqGuardEviction",
    "PinnedAwareWrapper",
    "AdaptiveHybridEviction",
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
    # loading
    "FixedChunkLoading",
    "AdaptiveChunkLoading",
    "LoadOrRecompute",
]
