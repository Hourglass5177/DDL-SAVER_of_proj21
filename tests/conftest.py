"""Conservative test classification for the P3 collection subsets.

The complete test suite remains the default.  Markers are attached during
collection from an explicit path table so a newly added test cannot be
silently classified by a broad filename or import heuristic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest


_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

# Paths are repository-relative and intentionally explicit.  These modules
# exercise the frozen connector/runtime/storage or compression data plane;
# they are not the current ``saver-offload`` OffloadingSpec path.
LEGACY_TEST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "tests/test_saver/test_compression_quantize.py",
        "tests/test_saver/test_connector_payload.py",
        "tests/test_saver/test_coordinator.py",
        "tests/test_saver/test_memory_payload_store.py",
        "tests/test_saver/test_gpu_copy.py",
        "tests/test_saver/test_storage_payload.py",
    }
)
LEGACY_TEST_NODE_PREFIXES: Final[tuple[str, ...]] = tuple(
    "tests/test_saver/test_runtime_control_plane.py::" + name
    for name in (
        "test_catalog_counts_only_complete_ready_prefix",
        "test_catalog_generation_rejects_stale_transition",
        "test_movement_scheduler_priority_and_expiry",
        "test_runtime_restores_catalog_when_movement_queue_rejects_job",
        "test_runtime_restores_catalog_when_movement_deadline_expires",
        "test_runtime_lookup_and_transition_lifecycle",
        "test_runtime_exposes_rejected_load_decision_without_pinning",
        "test_catalog_state_is_shared_and_clearable",
    )
)

# These tests exercise the optional native CPU page library or the vLLM/MLT
# transfer context.  Pure-Python offloading contract tests stay unmarked.
NATIVE_TOOLCHAIN_TEST_PATHS: Final[frozenset[str]] = frozenset(
    {
        "tests/test_saver/test_mlt_vllm_context.py",
        "tests/test_saver/test_multi_layer_roundtrip.py",
        "tests/test_saver/test_native_cpu_ops.py",
    }
)

# The whole multi-layer round-trip module allocates CUDA tensors.  In the MLT
# context module only the class contains CUDA-backed tests; the two top-level
# threshold/latency tests are deliberately left CPU-safe.
GPU_TEST_PATHS: Final[frozenset[str]] = frozenset(
    {"tests/test_saver/test_multi_layer_roundtrip.py"}
)
GPU_TEST_NODE_PREFIXES: Final[tuple[str, ...]] = (
    "tests/test_saver/test_mlt_vllm_context.py::TestMLTinVLLMContext",
)


def _relative_node_path(node: pytest.Item) -> str:
    """Return a stable repository-relative path for a collected item."""

    path = Path(str(node.fspath)).resolve()
    return path.relative_to(_REPO_ROOT).as_posix()


def markers_for_path(path: str, *, nodeid: str | None = None) -> frozenset[str]:
    """Resolve explicit marker names for a repository-relative test path.

    ``nodeid`` is used only for the MLT class exception described above.  No
    import/module-name or substring matching is performed.
    """

    markers: set[str] = set()
    if path in LEGACY_TEST_PATHS or (
        nodeid is not None
        and any(nodeid.startswith(prefix) for prefix in LEGACY_TEST_NODE_PREFIXES)
    ):
        markers.add("legacy")
    if path in NATIVE_TOOLCHAIN_TEST_PATHS:
        markers.add("native_toolchain")
    if path in GPU_TEST_PATHS or (
        nodeid is not None
        and any(nodeid.startswith(prefix) for prefix in GPU_TEST_NODE_PREFIXES)
    ):
        markers.add("gpu")
    return frozenset(markers)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Attach only the marker(s) listed in the explicit classification table."""

    del config
    for item in items:
        path = _relative_node_path(item)
        nodeid = item.nodeid
        for marker in markers_for_path(path, nodeid=nodeid):
            item.add_marker(getattr(pytest.mark, marker))
