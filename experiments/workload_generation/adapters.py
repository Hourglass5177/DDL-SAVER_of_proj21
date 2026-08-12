"""Local-fixture adapters for external workload shapes.

The adapters intentionally consume caller-provided JSON only.  They do not
download or identify an upstream dataset; token LCP and event expansion stay
in the shared trace materializer.
"""

from src.runtime.adaptive_trace import (
    MooncakeAdapter,
    ShareGPTAdapter,
    TraceLabAdapter,
    adapt_trace_fixture,
    adapter_for,
    load_trace_fixture,
)

__all__ = [
    "MooncakeAdapter",
    "ShareGPTAdapter",
    "TraceLabAdapter",
    "adapt_trace_fixture",
    "adapter_for",
    "load_trace_fixture",
]
