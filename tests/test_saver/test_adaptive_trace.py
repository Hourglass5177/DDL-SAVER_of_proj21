from __future__ import annotations

import json

import pytest

from src.runtime.adaptive_trace import (
    FORMAL_MIXED_REQUEST_COUNT,
    FORMAL_MIXED_ROLES,
    MIXED_SCENARIOS,
    PHASES,
    SCENARIOS,
    build_manifest,
    formal_mixed_coverage,
    generate_trace,
    load_trace,
    validate_formal_mixed_trace,
    write_trace_bundle,
)


class CharacterTokenizer:
    name_or_path = "test-character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]

    def decode(
        self, token_ids: list[int], *, skip_special_tokens: bool = True
    ) -> str:
        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


def _trace(scenario: str = "rag", seed: int = 42):
    tokenizer = CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario=scenario,
        request_count=64,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=2.0,
        seed=seed,
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario=scenario,
        request_rate=2.0,
        seed=seed,
        generator_commit="abc123",
    )
    return tokenizer, requests, manifest


def _formal_mixed_trace(seed: int = 42):
    tokenizer = CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=FORMAL_MIXED_REQUEST_COUNT,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=2.0,
        seed=seed,
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario="mixed",
        request_rate=2.0,
        seed=seed,
        generator_commit="abc123",
    )
    return requests, manifest


def test_trace_is_deterministic_and_covers_all_phases():
    _, first, first_manifest = _trace()
    _, second, second_manifest = _trace()

    assert [request.to_dict() for request in first] == [
        request.to_dict() for request in second
    ]
    assert first_manifest["trace_sha256"] == second_manifest["trace_sha256"]
    assert set(request.phase for request in first) == set(PHASES)
    assert len({request.request_id for request in first}) == len(first)
    assert [request.arrival_offset_ms for request in first] == sorted(
        request.arrival_offset_ms for request in first
    )
    assert any(request.validation_role == "repeat_observation" for request in first)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_each_engineering_scenario_has_reuse_and_validation(scenario):
    _, requests, manifest = _trace(scenario)

    expected = set(SCENARIOS[:-1]) if scenario == "mixed" else {scenario}
    assert set(request.scenario for request in requests) == expected
    assert manifest["reuse_class_counts"]["shared_prefix"] > 0
    assert manifest["content"]["license"] == "project-authored"
    assert all(request.prefix_tokens == 224 for request in requests)
    assert all(request.suffix_tokens == 32 for request in requests)
    assert all(request.prompt_tokens == 256 for request in requests)
    assert all(
        request.prefix_tokens + request.suffix_tokens == request.prompt_tokens
        for request in requests
    )


def test_different_seed_changes_schedule_and_hash():
    _, first, first_manifest = _trace(seed=1)
    _, second, second_manifest = _trace(seed=2)

    assert [request.arrival_offset_ms for request in first] != [
        request.arrival_offset_ms for request in second
    ]
    assert first_manifest["trace_sha256"] != second_manifest["trace_sha256"]


def test_formal_mixed_trace_has_explicit_cell_coverage_and_tenant_isolation():
    first, first_manifest = _formal_mixed_trace()
    second, second_manifest = _formal_mixed_trace()

    assert [request.to_dict() for request in first] == [
        request.to_dict() for request in second
    ]
    assert first_manifest["trace_sha256"] == second_manifest["trace_sha256"]
    coverage = validate_formal_mixed_trace(
        first,
        prefix_catalog=first_manifest["prefix_catalog"],
        require_prefix_catalog=True,
    )
    assert first_manifest["coverage"] == coverage
    assert coverage["exact_validation_pair_count"] == len(PHASES) * len(MIXED_SCENARIOS)
    assert coverage["shared_prefix_different_tail_count"] == len(PHASES) * len(
        MIXED_SCENARIOS
    )
    assert coverage["cyclic_return_scenarios"] == list(MIXED_SCENARIOS)
    assert coverage["multi_tenant"]["cross_tenant_prefix_groups"] == []
    assert coverage["multi_tenant"]["cross_tenant_validation_groups"] == []
    assert coverage["multi_tenant"]["hot_set_owners"] == {
        "a_owner": "tenant-0",
        "b_owner": "tenant-1",
        "cold_learn_same_owner": True,
        "shift_adapt_same_owner": True,
        "a_and_b_are_isolated": True,
        "adapt_return_uses_a_owner": True,
    }

    cells = {}
    for request in first:
        cells.setdefault((request.phase, request.scenario), []).append(request)
    assert set(cells) == {
        (phase, scenario) for phase in PHASES for scenario in MIXED_SCENARIOS
    }
    for cell in cells.values():
        assert [request.workload_role for request in cell] == list(FORMAL_MIXED_ROLES)
        first_request, repeat, shared_tail, _control = cell
        assert first_request.prompt == repeat.prompt
        assert first_request.validation_group == repeat.validation_group
        assert first_request.prefix_group == shared_tail.prefix_group
        assert first_request.prompt != shared_tail.prompt
        assert first_request.tenant_id == repeat.tenant_id == shared_tail.tenant_id
        assert first_request.validation_role == "first_observation"
        assert repeat.validation_role == "repeat_observation"
        assert shared_tail.validation_role == "first_observation"
        assert _control.validation_role == "first_observation"

    for scenario in MIXED_SCENARIOS:
        cold = cells[("cold_start", scenario)][0]
        learn = cells[("learn", scenario)][0]
        shift = cells[("shift", scenario)][0]
        adapt = cells[("adapt", scenario)][0]
        return_control = cells[("adapt", scenario)][3]
        assert learn.prefix_group == cold.prefix_group
        assert shift.prefix_group != cold.prefix_group
        assert adapt.prefix_group == shift.prefix_group
        assert return_control.prefix_group == cold.prefix_group

    tenant_requests = [request for request in first if request.scenario == "multi_tenant"]
    prefix_owners = {}
    validation_owners = {}
    for request in tenant_requests:
        prefix_owners.setdefault(request.prefix_group, set()).add(request.tenant_id)
        validation_owners.setdefault(request.validation_group, set()).add(request.tenant_id)
    assert all(len(owners) == 1 for owners in prefix_owners.values())
    assert all(len(owners) == 1 for owners in validation_owners.values())


def test_legacy_mixed_trace_is_diagnostic_only_not_formal_coverage():
    tokenizer = CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=16,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=2.0,
        seed=42,
    )

    coverage = formal_mixed_coverage(requests)
    assert coverage["formal_mixed"] is False
    with pytest.raises(ValueError, match="requires 80 requests"):
        validate_formal_mixed_trace(requests)


def test_formal_mixed_coverage_rejects_role_tenant_and_schema_mutations():
    requests, _ = _formal_mixed_trace()

    role_mutation = [request.to_dict() for request in requests]
    for request in role_mutation:
        if request["workload_role"] == "validation_repeat":
            request["validation_role"] = "first_observation"
    with pytest.raises(ValueError, match="exact validation pair"):
        validate_formal_mixed_trace(role_mutation)

    singleton_role_mutation = [request.to_dict() for request in requests]
    for request in singleton_role_mutation:
        if request["workload_role"] == "phase_control":
            request["validation_role"] = "repeat_observation"
            break
    with pytest.raises(ValueError, match="phase control validation group"):
        validate_formal_mixed_trace(singleton_role_mutation)

    tenant_mutation = [request.to_dict() for request in requests]
    for request in tenant_mutation:
        if request["scenario"] == "multi_tenant":
            request["tenant_id"] = "tenant-1"
    with pytest.raises(ValueError, match="A and B hot sets use the same tenant"):
        validate_formal_mixed_trace(tenant_mutation)

    schema_mutation = [request.to_dict() for request in requests]
    schema_mutation[0].pop("workload_role")
    coverage = formal_mixed_coverage(schema_mutation)
    assert coverage["formal_mixed"] is False
    assert "lacks required fields: workload_role" in coverage["errors"][0]
    with pytest.raises(ValueError, match="lacks required fields: workload_role"):
        validate_formal_mixed_trace(schema_mutation)


def test_trace_bundle_detects_tampering(tmp_path):
    _, requests, manifest = _trace()
    trace_path, manifest_path = write_trace_bundle(tmp_path, requests, manifest)

    loaded, loaded_manifest = load_trace(trace_path, manifest_path)
    assert len(loaded) == 64
    assert loaded_manifest["trace_sha256"] == manifest["trace_sha256"]

    rows = trace_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[0])
    row["prompt"] += "tampered"
    rows[0] = json.dumps(row)
    trace_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        load_trace(trace_path, manifest_path)


def test_trace_rejects_too_few_requests():
    with pytest.raises(ValueError, match="two requests per phase"):
        generate_trace(
            CharacterTokenizer(),
            scenario="rag",
            request_count=7,
            context_len=256,
            suffix_len=32,
            output_len=8,
            request_rate=1.0,
            seed=42,
        )
