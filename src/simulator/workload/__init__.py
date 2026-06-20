"""Synthetic workload generation and trace replay for KV Cache simulation."""

from src.events import KVEvent, RequestEnqueued
from src.simulator.workload.generator import (
    WorkloadConfig,
    WorkloadGenerator,
    generate_simple_workload,
)
from src.simulator.workload.trace import TraceWriter, TraceReader
from src.simulator.workload.traces import (
    TraceMeta,
    list_traces,
    get_trace_meta,
    generate_trace,
    records_to_requests,
    events_to_requests,  # backward-compatible alias
    write_trace_file,
    read_trace_file,
    compute_trace_stats,
)

__all__ = [
    "KVEvent",
    "RequestEnqueued",
    "WorkloadConfig",
    "WorkloadGenerator",
    "generate_simple_workload",
    "TraceWriter",
    "TraceReader",
    "TraceMeta",
    "list_traces",
    "get_trace_meta",
    "generate_trace",
    "records_to_requests",
    "events_to_requests",
    "write_trace_file",
    "read_trace_file",
    "compute_trace_stats",
]
