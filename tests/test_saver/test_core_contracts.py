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
from src.runtime.adaptive_trace import (
    FORMAL_V3_PHASES,
    FORMAL_V3_ROLES,
    FORMAL_V3_SCENARIOS,
    LAYOUT_VARIANT_POLICY_HELDOUT_V1,
    POLICY_HELDOUT_CONTENT_SALT,
    POLICY_HELDOUT_GENERATION,
    POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS,
    _SaltedTraceContentAdapter,
    _formal_v3_layout,
    _policy_heldout_v3_layout,
    generate_trace,
)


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

    canonical_layout = _formal_v3_layout()
    heldout_layout = _policy_heldout_v3_layout()
    assert len(canonical_layout) == len(heldout_layout) == 480
    for phase in FORMAL_V3_PHASES:
        phase_rows = [row for row in heldout_layout if row.phase == phase]
        offset = POLICY_HELDOUT_SCENARIO_ROTATION_OFFSETS[phase]
        expected_scenarios = (
            FORMAL_V3_SCENARIOS[offset:] + FORMAL_V3_SCENARIOS[:offset]
        )
        assert [
            phase_rows[index].scenario
            for index in range(0, len(phase_rows), len(FORMAL_V3_ROLES))
        ] == list(expected_scenarios)
        for start in range(0, len(phase_rows), len(FORMAL_V3_ROLES)):
            assert [
                row.workload_role
                for row in phase_rows[start : start + len(FORMAL_V3_ROLES)]
            ] == list(FORMAL_V3_ROLES)

    class BaseContent:
        def identity(self):
            return {"source": "test", "license": "project-authored"}

        def prefix_seed(self, scenario, group):
            return f"{scenario} {group}"

        def query_seed(self, scenario, query):
            return f"{scenario} {query}"

    salted = _SaltedTraceContentAdapter(
        BaseContent(),
        POLICY_HELDOUT_CONTENT_SALT,
    )
    assert salted.identity()["content_salt"] == POLICY_HELDOUT_CONTENT_SALT
    salted_prefix = salted.prefix_seed("rag", "a")
    salted_query = salted.query_seed("rag", "q")
    assert salted_prefix.startswith("rag a ")
    assert salted_query.startswith("rag q ")
    assert POLICY_HELDOUT_CONTENT_SALT not in salted_prefix
    assert salted_prefix != salted.query_seed("rag", "b")

    frozen = dict(POLICY_HELDOUT_GENERATION)
    with pytest.raises(ValueError, match="frozen synthetic content adapter"):
        generate_trace(
            object(),
            scenario="mixed",
            request_count=frozen["request_count"],
            context_len=frozen["context_len"],
            suffix_len=frozen["suffix_len"],
            output_len=frozen["output_len"],
            request_rate=frozen["request_rate"],
            seed=frozen["seed"],
            trace_version="v3",
            arrival_profile=frozen["arrival_profile"],
            content_adapter=BaseContent(),
            layout_variant=LAYOUT_VARIANT_POLICY_HELDOUT_V1,
        )
    for field, invalid in (
        ("context_len", 2048),
        ("suffix_len", 64),
        ("output_len", 16),
        ("arrival_profile", "poisson"),
        ("request_rate", 1.0),
        ("seed", 42),
    ):
        config = {**frozen, field: invalid}
        with pytest.raises(ValueError, match="parameters are frozen"):
            generate_trace(
                object(),
                scenario="mixed",
                request_count=config["request_count"],
                context_len=config["context_len"],
                suffix_len=config["suffix_len"],
                output_len=config["output_len"],
                request_rate=config["request_rate"],
                seed=config["seed"],
                trace_version="v3",
                arrival_profile=config["arrival_profile"],
                layout_variant=LAYOUT_VARIANT_POLICY_HELDOUT_V1,
            )
