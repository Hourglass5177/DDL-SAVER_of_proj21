"""Deterministic policy-discriminative workload generation."""

from .model import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from .scenarios import (
    build_capacity_point,
    build_agent_preemption_burst_point,
    build_native_workloads,
    build_rag_preemption_burst_point,
    build_request_preemption_stress_point,
)

__all__ = [
    "ContentNode",
    "RequestSpec",
    "ResourcePoolSpec",
    "WorkloadPointSpec",
    "build_capacity_point",
    "build_agent_preemption_burst_point",
    "build_native_workloads",
    "build_rag_preemption_burst_point",
    "build_request_preemption_stress_point",
]
