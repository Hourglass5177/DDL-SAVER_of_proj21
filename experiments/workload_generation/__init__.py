"""Deterministic policy-discriminative workload generation."""

from .model import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from .scenarios import (
    build_capacity_point,
    build_native_workloads,
    build_regret2_extension_point,
    build_regret2_long_trace_point,
    build_regret2_mechanism_point,
    build_regret2_point,
    build_regret2_smoke_point,
    build_regret2_workloads,
)

__all__ = [
    "ContentNode",
    "RequestSpec",
    "ResourcePoolSpec",
    "WorkloadPointSpec",
    "build_capacity_point",
    "build_native_workloads",
    "build_regret2_extension_point",
    "build_regret2_long_trace_point",
    "build_regret2_mechanism_point",
    "build_regret2_point",
    "build_regret2_smoke_point",
    "build_regret2_workloads",
]
