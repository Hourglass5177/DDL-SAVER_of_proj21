"""Focused regression checks for the P3 pytest marker classification."""

from __future__ import annotations

from pathlib import Path

from conftest import (
    GPU_TEST_PATHS,
    NATIVE_TOOLCHAIN_TEST_PATHS,
    OFFLINE_ALGORITHM_TEST_PATHS,
    markers_for_path,
)


def test_registered_markers_and_default_collection_contract(pytestconfig):
    registered = {
        line.split(":", 1)[0].strip()
        for line in pytestconfig.getini("markers")
        if ":" in line
    }
    assert {"offline_algorithm", "native_toolchain", "gpu"} <= registered
    assert pytestconfig.getini("testpaths") == ["tests"]


def test_explicit_path_tables_exist_and_resolve_their_markers():
    repo_root = Path(__file__).resolve().parents[2]
    expected = {
        "offline_algorithm": OFFLINE_ALGORITHM_TEST_PATHS,
        "native_toolchain": NATIVE_TOOLCHAIN_TEST_PATHS,
        "gpu": GPU_TEST_PATHS,
    }
    assert any(expected.values())
    for marker, paths in expected.items():
        for path in paths:
            assert (repo_root / path).is_file()
            assert path.startswith("tests/test_saver/test_")
            assert marker in markers_for_path(path)


def test_node_level_exceptions_do_not_overclassify_cpu_safe_tests():
    mlt_path = "tests/test_saver/test_mlt_vllm_context.py"
    assert "gpu" not in markers_for_path(
        mlt_path, nodeid=f"{mlt_path}::test_mlt_task_latency_starts_before_staging_and_mapping"
    )
    assert "gpu" in markers_for_path(
        mlt_path, nodeid=f"{mlt_path}::TestMLTinVLLMContext::test_single_block_roundtrip_vllm_shape"
    )
    runtime_path = "tests/test_saver/test_runtime_control_plane.py"
    assert "offline_algorithm" not in markers_for_path(runtime_path)
