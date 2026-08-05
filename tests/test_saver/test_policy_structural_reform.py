from __future__ import annotations

import copy

import pytest

from experiments.policy_replay.authority import (
    baseline_carry_forward_eligibility,
    benchmark_bundle_lock_sha256,
    build_baseline_carry_forward,
    build_benchmark_bundle_lock,
    validate_baseline_carry_forward,
)
from experiments.policy_replay.contracts import ContractError, sha256_json
from src.runtime.prefix_reuse_metrics import build_physical_prefix_reuse


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
PERFORMANCE_AUTHORITY = {
    "source_authority_sha256": (
        "97d063b691e848cf909ff9f573d354d937d3bbd35b8c4946df6738b8ba2f33f8"
    ),
    "cost_profile_sha256": (
        "ebd65d417b9880a3205b53525993bc2940b2e7e8a69ea30d39b2b1929b17da6a"
    ),
    "decision_total_wall_sum_ns": 55_131_961_296,
    "decision_total_wall_p95_ns": 1_295_734.0,
    "net_prefix_saved_us": 16_774_036.393659942,
}


def _ref(schema: str, payload: str = SHA_A, manifest: str = SHA_B):
    return {
        "schema_version": schema,
        "payload_sha256": payload,
        "manifest_sha256": manifest,
    }


def _bundle():
    argv = ["structural-signal", "--capacity-bytes", "1073479680"]
    resource = {
        "lane": "policy_replay",
        "capacity_bytes": 1_073_479_680,
        "replay_mode": "logical_production_bounded",
        "workload_gpu_blocks": None,
    }
    return build_benchmark_bundle_lock(
        producer_commit="1" * 40,
        producer_dirty=False,
        trace=_ref("saver.adaptive-trace.v3"),
        policy_access=_ref("saver.policy-access-stream.v1", SHA_B, SHA_C),
        oracle=_ref("saver.policy-oracle-labels.v1", SHA_C, SHA_A),
        workload={
            "model_id": "Qwen/Qwen3-4B",
            "model_revision": "revision",
            "tokenizer_sha256": SHA_A,
            "geometry_sha256": SHA_B,
            "arrival_sha256": SHA_C,
            "resource_sha256": sha256_json(resource),
            "lane": resource["lane"],
            "argv": argv,
            "argv_sha256": sha256_json(argv),
            "capacity_bytes": resource["capacity_bytes"],
            "replay_mode": resource["replay_mode"],
            "workload_gpu_blocks": resource["workload_gpu_blocks"],
        },
        metric_contracts=["saver.physical-prefix-reuse.v1"],
    )


def test_bundle_lock_keeps_oracle_analysis_only_and_stable():
    bundle = _bundle()
    assert bundle["oracle"]["analysis_only"] is True
    assert benchmark_bundle_lock_sha256(bundle) == benchmark_bundle_lock_sha256(
        copy.deepcopy(bundle)
    )
    bundle["oracle"]["analysis_only"] = False
    with pytest.raises(ContractError, match="analysis-only"):
        benchmark_bundle_lock_sha256(bundle)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda item: item["producer"].update(git_dirty=True),
        lambda item: item["policy_access"].update(schema_version="arbitrary"),
        lambda item: item.update(metric_contracts=["not-canonical"]),
        lambda item: item["workload"].update(capacity_bytes=456),
    ],
)
def test_bundle_lock_rejects_noncanonical_lane(mutate):
    bundle = _bundle()
    mutate(bundle)
    with pytest.raises(ContractError):
        benchmark_bundle_lock_sha256(bundle)


def test_lru_carry_forward_ignores_candidate_commit_but_not_lane_identity():
    authority = build_baseline_carry_forward(
        scope="semantic",
        bundle_lock_sha256=SHA_A,
        lru_policy_sha256=SHA_B,
        runner_sha256=SHA_C,
        metric_contracts_sha256=SHA_A,
        result_sha256=SHA_B,
    )
    current = copy.deepcopy(authority["identity"])
    assert baseline_carry_forward_eligibility(
        authority,
        current_identity=current,
        expected_scope="semantic",
    ) == {"eligible": True, "mismatches": [], "candidate_commit_ignored": True}
    current["bundle_lock_sha256"] = SHA_C
    result = baseline_carry_forward_eligibility(
        authority,
        current_identity=current,
        expected_scope="semantic",
    )
    assert result["eligible"] is False
    assert result["mismatches"] == ["bundle_lock_sha256"]
    crossed = baseline_carry_forward_eligibility(
        authority,
        current_identity=copy.deepcopy(authority["identity"]),
        expected_scope="performance",
    )
    assert crossed["eligible"] is False
    assert crossed["mismatches"] == ["scope"]


def test_performance_carry_forward_requires_explicit_total_wall_authority():
    authority = build_baseline_carry_forward(
        scope="performance",
        bundle_lock_sha256=SHA_A,
        lru_policy_sha256=SHA_B,
        runner_sha256=SHA_C,
        metric_contracts_sha256=SHA_A,
        result_sha256=SHA_B,
        environment_sha256=SHA_C,
        performance=PERFORMANCE_AUTHORITY,
    )
    assert authority["schema_version"] == "saver.baseline-carry-forward.v2"
    assert authority["performance"] == PERFORMANCE_AUTHORITY

    with pytest.raises(ContractError, match="performance authority"):
        build_baseline_carry_forward(
            scope="performance",
            bundle_lock_sha256=SHA_A,
            lru_policy_sha256=SHA_B,
            runner_sha256=SHA_C,
            metric_contracts_sha256=SHA_A,
            result_sha256=SHA_B,
            environment_sha256=SHA_C,
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda item: item["performance"].pop("source_authority_sha256"),
        lambda item: item["performance"].update(unexpected=1),
        lambda item: item["performance"].update(
            decision_total_wall_sum_ns=True
        ),
        lambda item: item["performance"].update(
            decision_total_wall_p95_ns=float("nan")
        ),
        lambda item: item["performance"].update(net_prefix_saved_us=0.0),
        lambda item: item["performance"].update(cost_profile_sha256="bad"),
    ],
)
def test_performance_carry_forward_rejects_wrong_shape_and_values(mutate):
    authority = build_baseline_carry_forward(
        scope="performance",
        bundle_lock_sha256=SHA_A,
        lru_policy_sha256=SHA_B,
        runner_sha256=SHA_C,
        metric_contracts_sha256=SHA_A,
        result_sha256=SHA_B,
        environment_sha256=SHA_C,
        performance=PERFORMANCE_AUTHORITY,
    )
    mutate(authority)
    with pytest.raises(ContractError):
        validate_baseline_carry_forward(authority)


def test_semantic_carry_forward_rejects_performance_contamination():
    authority = build_baseline_carry_forward(
        scope="semantic",
        bundle_lock_sha256=SHA_A,
        lru_policy_sha256=SHA_B,
        runner_sha256=SHA_C,
        metric_contracts_sha256=SHA_A,
        result_sha256=SHA_B,
    )
    authority["performance"] = dict(PERFORMANCE_AUTHORITY)
    with pytest.raises(ContractError, match="semantic baseline"):
        validate_baseline_carry_forward(authority)


def _request(request_id="r"):
    return {
        "request_id": request_id,
        "block_tokens": 16,
        "eligible_tokens": 64,
        "gpu_local_prefix_tokens": 16,
        "expected_kv_groups": 2,
        "output_correct": True,
    }


def _completion(request_id="r"):
    return {
        "request_id": request_id,
        "success": True,
        "payload_complete": True,
        "gpu_load_completed": True,
        "expected_kv_groups": 2,
        "key_position_pairs": [
            {
                "key_id": "k1:g0",
                "group_index": 0,
                "logical_position": 1,
                "source": "cpu_primary",
            },
            {
                "key_id": "k1:g1",
                "group_index": 1,
                "logical_position": 1,
                "source": "cpu_primary",
            },
            {
                "key_id": "k3:g0",
                "group_index": 0,
                "logical_position": 3,
                "source": "ssd_promotion",
            },
            {
                "key_id": "k3:g1",
                "group_index": 1,
                "logical_position": 3,
                "source": "ssd_promotion",
            },
        ],
    }


def test_physical_prefix_reuse_distinguishes_contiguous_and_scatter():
    result = build_physical_prefix_reuse(
        requests=[_request()], completions=[_completion()]
    )
    assert result["valid"] is True
    assert result["continuous_reused_tokens"] == 32
    assert result["ordinary_reused_tokens"] == 48
    assert result["per_request"][0]["first_gap_position"] == 2


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda item: item.update(gpu_load_completed=False), "gpu_load_not_completed"),
        (
            lambda item: item["key_position_pairs"].pop(),
            "incomplete_or_mixed_kv_group",
        ),
        (
            lambda item: item["key_position_pairs"][1].update(source="ssd_promotion"),
            "incomplete_or_mixed_kv_group",
        ),
        (
            lambda item: item["key_position_pairs"][0].update(source=[]),
            "key_position_pair_invalid",
        ),
    ],
)
def test_physical_prefix_reuse_fails_closed(mutate, reason):
    completion = _completion()
    mutate(completion)
    result = build_physical_prefix_reuse(
        requests=[_request()], completions=[completion]
    )
    assert result["valid"] is False
    assert result["continuous_reused_tokens"] is None
    assert result["invalid_reasons"] == [f"r:{reason}"]


@pytest.mark.parametrize(
    ("requests", "completions", "reason"),
    [
        ([None], [], ":request_not_object"),
        ([_request()], [None], "completion_not_object"),
        ([_request()], [{"request_id": ""}], "completion_request_id_invalid"),
    ],
)
def test_physical_prefix_reuse_malformed_rows_are_na_not_exceptions(
    requests, completions, reason
):
    result = build_physical_prefix_reuse(
        requests=requests,
        completions=completions,
    )
    assert result["valid"] is False
    assert result["continuous_reused_tokens"] is None
    assert reason in result["invalid_reasons"]
