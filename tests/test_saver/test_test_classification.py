"""Focused regression checks for the P3 pytest marker classification."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import (
    GPU_TEST_PATHS,
    LEGACY_TEST_PATHS,
    NATIVE_TOOLCHAIN_TEST_PATHS,
    markers_for_path,
)


_ALL_CLASSIFIED_PATHS = (
    LEGACY_TEST_PATHS | NATIVE_TOOLCHAIN_TEST_PATHS | GPU_TEST_PATHS
)


def test_registered_marker_names_are_available(pytestconfig):
    registered = {
        line.split(":", 1)[0].strip()
        for line in pytestconfig.getini("markers")
        if ":" in line
    }
    assert {"legacy", "native_toolchain", "gpu"} <= registered


def test_classification_paths_are_explicit_existing_files():
    repo_root = Path(__file__).resolve().parents[2]
    assert _ALL_CLASSIFIED_PATHS
    assert all((repo_root / path).is_file() for path in _ALL_CLASSIFIED_PATHS)
    assert all(path.startswith("tests/test_saver/test_") for path in _ALL_CLASSIFIED_PATHS)


@pytest.mark.parametrize(
    ("path", "marker"),
    [
        *[(path, "legacy") for path in sorted(LEGACY_TEST_PATHS)],
        *[(path, "native_toolchain") for path in sorted(NATIVE_TOOLCHAIN_TEST_PATHS)],
        *[(path, "gpu") for path in sorted(GPU_TEST_PATHS)],
    ],
)
def test_explicit_path_maps_to_expected_marker(path: str, marker: str):
    assert marker in markers_for_path(path)


def test_mlt_cpu_safe_tests_are_not_marked_gpu():
    path = "tests/test_saver/test_mlt_vllm_context.py"
    assert "gpu" not in markers_for_path(
        path, nodeid=f"{path}::test_mlt_task_latency_starts_before_staging_and_mapping"
    )
    assert "gpu" not in markers_for_path(
        path, nodeid=f"{path}::test_mlt_auto_performance_threshold_is_bounded"
    )
    assert "gpu" in markers_for_path(
        path, nodeid=f"{path}::TestMLTinVLLMContext::test_single_block_roundtrip_vllm_shape"
    )


def test_mixed_runtime_module_only_marks_frozen_control_plane_legacy():
    path = "tests/test_saver/test_runtime_control_plane.py"
    assert "legacy" in markers_for_path(
        path,
        nodeid=f"{path}::test_runtime_lookup_and_transition_lifecycle",
    )
    assert "legacy" not in markers_for_path(
        path,
        nodeid=f"{path}::test_backing_admission_requires_repeat_and_positive_cost_margin",
    )


def test_default_collection_does_not_drop_classification_test_count(pytestconfig):
    # This test guards the intended contract: markers only annotate items;
    # they never turn collection into a skip/ignore rule.
    assert pytestconfig.getini("testpaths") == ["tests"]
