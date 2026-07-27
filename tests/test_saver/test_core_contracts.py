"""Compact public contracts that prevent silent benchmark invalidation."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_module_boundaries import boundary_violations, imported_modules, repository_boundary_violations
from scripts.check_repository_hygiene import hygiene_violations, tracked_paths
from src.integration.vllm.offloading.codec import IdentityCodec
from src.integration.vllm.offloading.spec import (
    _validate_diagnostic_force_ssd_backing,
    _validate_persistence_config,
    _validate_promotion_queue_config,
)
from src.integration.vllm import saver_workload
from src.runtime.artifacts import sha256_file, write_sha256_manifest


def test_codec_is_zero_copy_but_rejects_wrong_geometry_and_unknown_identity():
    codec, data = IdentityCodec(), b"abcd"
    assert codec.decode(codec.encode(data), logical_size=4) is data
    with pytest.raises(ValueError, match="geometry"):
        codec.decode(data, logical_size=3)
    with pytest.raises(ValueError, match="identity"):
        codec.validate_header({"codec_requested": "int4", "codec_effective": "int4", "codec_version": 1, "encoded_size": 4}, logical_size=4)


def test_restart_and_promotion_config_fail_closed_on_unsafe_values():
    assert _validate_persistence_config("restart", "7") == ("restart", "7")
    for args in [("restart", None), ("invalid", "7")]:
        with pytest.raises(ValueError):
            _validate_persistence_config(*args)
    with pytest.raises(ValueError):
        _validate_promotion_queue_config(0, 1, 1)


def test_forced_ssd_backing_is_limited_to_capacity_qualification():
    valid = {
        "diagnostic_gate_mode": "capacity-boundary-v1",
        "persistence_mode": "run",
        "backing_mode": "eager",
        "store_admission_mode": "all",
        "metrics_mode": "diagnostic",
        "ssd_bytes": 1,
    }
    assert _validate_diagnostic_force_ssd_backing(True, **valid) is True
    # When the flag is absent, regular restart/deferred operation retains its
    # established contract instead of inheriting diagnostic restrictions.
    assert _validate_diagnostic_force_ssd_backing(
        False,
        diagnostic_gate_mode=None,
        persistence_mode="restart",
        backing_mode="deferred",
        store_admission_mode="adaptive",
        metrics_mode="summary",
        ssd_bytes=0,
    ) is False
    for field, value in (
        ("diagnostic_gate_mode", "same-boundary-v1"),
        ("persistence_mode", "restart"),
        ("backing_mode", "deferred"),
        ("store_admission_mode", "adaptive"),
        ("metrics_mode", "summary"),
        ("ssd_bytes", 0),
    ):
        invalid = {**valid, field: value}
        with pytest.raises(ValueError, match="diagnostic_force_ssd_backing"):
            _validate_diagnostic_force_ssd_backing(True, **invalid)
    with pytest.raises(ValueError, match="boolean"):
        _validate_diagnostic_force_ssd_backing("true", **valid)


def test_working_set_uses_cacheable_geometry_and_rejects_impossible_ssd(
    monkeypatch,
):
    def exact_ids(source):
        base = 10_000 if "prefix=0]" in source else 20_000
        return [base + index for index in range(8192)]

    monkeypatch.setattr(saver_workload, "_require_exact_token_ids", exact_ids)
    workload = saver_workload.build_working_set_reuse_workload(
        context_tokens=4096,
        num_prefixes=2,
        bytes_per_token=147456,
        geometry_source="local_huggingface_config",
        geometry_dtype="bfloat16",
        ssd_capacity_bytes=4 * 1024**3,
    )
    assert workload.contract["cacheable_tokens_per_prefix"] == 4080
    assert workload.contract["working_set_cacheable_tokens"] == 8160
    assert workload.contract["minimum_kv_payload_bytes"] == 2 * 4080 * 147456
    assert workload.contract["ssd_minimum_payload_fits"] is True

    with pytest.raises(ValueError, match="cannot fit configured SSD capacity"):
        saver_workload.build_working_set_reuse_workload(
            context_tokens=4096,
            num_prefixes=8,
            bytes_per_token=147456,
            ssd_capacity_bytes=4 * 1024**3,
        )


@pytest.mark.parametrize("header", [
    {"codec_requested": "identity", "codec_effective": "identity", "codec_version": 1, "encoded_size": -1},
    {"codec_requested": "identity", "codec_effective": "identity", "codec_version": True, "encoded_size": 4},
    {"codec_requested": "identity", "codec_effective": "identity", "codec_version": 1, "encoded_size": 3},
])
def test_codec_header_metadata_fails_closed(header):
    with pytest.raises(ValueError):
        IdentityCodec().validate_header(header, logical_size=4)


@pytest.mark.parametrize("args", [(1, 0, 1), (1, 1, 0), (-1, 1, 1)])
def test_promotion_queue_limits_reject_every_nonpositive_bound(args):
    with pytest.raises(ValueError):
        _validate_promotion_queue_config(*args)


def test_module_boundary_rejects_production_policy_importing_payload_plane():
    violations = boundary_violations({Path("src/saver/runtime/policy_engine.py"): "from src.integration.vllm.offloading.ssd_tier import SAVERSSDSecondaryTier\n"})
    assert violations and "policy" in violations[0].rule
    assert imported_modules(Path("src/saver/runtime/policy_engine.py"), "from .admission import AdmissionSignals\n") == {"src.saver.runtime.admission"}


def test_hygiene_rejects_generated_outputs_but_allows_documented_placeholder():
    found = hygiene_violations(["tmp/run/server.log", "experiments/results/run.json", "experiments/results/.gitkeep"])
    assert found == ["experiments/results/run.json", "tmp/run/server.log"]


def test_current_repository_passes_real_boundary_and_hygiene_scans():
    assert repository_boundary_violations() == []
    assert hygiene_violations(tracked_paths()) == []


def test_artifact_manifest_is_deterministic_and_detects_payload_change(tmp_path):
    payload = tmp_path / "payload.bin"; payload.write_bytes(b"one")
    manifest = write_sha256_manifest(tmp_path)
    initial = manifest.read_text()
    payload.write_bytes(b"two")
    assert sha256_file(payload) not in initial
    assert write_sha256_manifest(tmp_path).read_text() != initial
