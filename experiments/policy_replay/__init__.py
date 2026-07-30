"""Deterministic, policy-isolated CPU replacement replay utilities.

This package deliberately models *logical* complete KV blocks only.  It does
not import or mutate the production offloading manager, SSD tier, payloads,
reference counts, or asynchronous state.
"""

from .contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    COST_PROFILE_SCHEMA_VERSION,
    DECISION_TRACE_SCHEMA_VERSION,
    ORACLE_LABELS_SCHEMA_VERSION,
    PHYSICAL_RECONCILIATION_SCHEMA_VERSION,
    ContractError,
)
from .materialize import materialize_v3_trace
from .artifacts import normalize_native_gpu_events
from .replay import (
    BeladyPolicy,
    LRUPolicy,
    ReplayConfig,
    decision_semantic_sha256,
    replay_access_stream,
)
from .policies import (
    ByteAwareARCPolicy,
    SIEVEPolicy,
    ValueDensityPolicy,
    create_policy,
)

__all__ = [
    "ACCESS_STREAM_SCHEMA_VERSION",
    "COST_PROFILE_SCHEMA_VERSION",
    "DECISION_TRACE_SCHEMA_VERSION",
    "ORACLE_LABELS_SCHEMA_VERSION",
    "PHYSICAL_RECONCILIATION_SCHEMA_VERSION",
    "BeladyPolicy",
    "ByteAwareARCPolicy",
    "ContractError",
    "LRUPolicy",
    "ReplayConfig",
    "SIEVEPolicy",
    "ValueDensityPolicy",
    "create_policy",
    "decision_semantic_sha256",
    "materialize_v3_trace",
    "normalize_native_gpu_events",
    "replay_access_stream",
]
