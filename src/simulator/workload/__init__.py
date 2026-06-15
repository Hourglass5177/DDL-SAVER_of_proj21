"""Synthetic workload generation and trace replay for KV Cache simulation."""

from src.simulator.workload.generator import (
    WorkloadConfig,
    WorkloadGenerator,
    generate_simple_workload,
)
from src.simulator.workload.trace import TraceWriter, TraceReader

__all__ = [
    "WorkloadConfig",
    "WorkloadGenerator",
    "generate_simple_workload",
    "TraceWriter",
    "TraceReader",
]
