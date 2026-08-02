"""Deterministic, policy-isolated CPU replacement replay utilities.

This package deliberately models *logical* complete KV blocks only.  It does
not import or mutate the production offloading manager, SSD tier, payloads,
reference counts, or asynchronous state.
"""

from .contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    COST_PROFILE_SCHEMA_VERSION,
    DECISION_TRACE_SCHEMA_VERSION,
    NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION,
    ORACLE_LABELS_SCHEMA_VERSION,
    PHYSICAL_RECONCILIATION_SCHEMA_VERSION,
    POLICY_ALPHA_SELECTION_SCHEMA_VERSION,
    POLICY_COMPARISON_SCHEMA_VERSION,
    POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION,
    POLICY_WINDOW_COMPARISON_SCHEMA_VERSION,
    POLICY_EVALUATION_SCHEMA_VERSION,
    POLICY_EVAL_RUN_SCHEMA_VERSION,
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

__all__ = [
    "ACCESS_STREAM_SCHEMA_VERSION",
    "COST_PROFILE_SCHEMA_VERSION",
    "DECISION_TRACE_SCHEMA_VERSION",
    "NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION",
    "ORACLE_LABELS_SCHEMA_VERSION",
    "PHYSICAL_RECONCILIATION_SCHEMA_VERSION",
    "POLICY_ALPHA_SELECTION_SCHEMA_VERSION",
    "POLICY_COMPARISON_SCHEMA_VERSION",
    "POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION",
    "POLICY_WINDOW_COMPARISON_SCHEMA_VERSION",
    "POLICY_EVALUATION_SCHEMA_VERSION",
    "POLICY_EVAL_RUN_SCHEMA_VERSION",
    "BeladyPolicy",
    "ContractError",
    "LRUPolicy",
    "ReplayConfig",
    "decision_semantic_sha256",
    "materialize_v3_trace",
    "normalize_native_gpu_events",
    "replay_access_stream",
]
