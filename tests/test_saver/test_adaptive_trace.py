from __future__ import annotations

import json

import pytest

from src.runtime.adaptive_trace import (
    FORMAL_V2_PHASES,
    FORMAL_V2_REQUEST_COUNT,
    FORMAL_V2_ROLES,
    FORMAL_V2_SCENARIOS,
    FORMAL_MIXED_REQUEST_COUNT,
    FORMAL_MIXED_ROLES,
    MIXED_SCENARIOS,
    PHASES,
    SCENARIOS,
    TraceRequest,
    build_manifest,
    _fit_suffix_to_prompt,
    _reconcile_prefix_token_accounting,
    formal_v2_coverage,
    formal_mixed_coverage,
    generate_trace,
    load_trace,
    validate_formal_mixed_trace,
    validate_formal_v2_trace,
    verify_formal_v2_token_lcp,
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


class BoundaryExpansionTokenizer(CharacterTokenizer):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        tokens = super().encode(text, add_special_tokens=add_special_tokens)
        if text.startswith("p") and "s" in text:
            tokens.append(0)
        return tokens


class BoundaryMergeTokenizer(CharacterTokenizer):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        index = 0
        while index < len(text):
            pair = text[index : index + 2]
            if pair in {"ps", "pt"}:
                tokens.append(1000 if pair == "ps" else 1001)
                index += 2
            else:
                tokens.append(ord(text[index]))
                index += 1
        return tokens


def test_suffix_fitting_measures_the_combined_token_boundary():
    suffix, prompt_tokens = _fit_suffix_to_prompt(
        BoundaryExpansionTokenizer(),
        "pppp",
        "s",
        10,
    )

    assert suffix == "sssss"
    assert prompt_tokens == 10


def test_prefix_accounting_caps_reported_tokens_at_group_prompt_lcp():
    def request(request_id: str, prompt: str) -> TraceRequest:
        return TraceRequest(
            request_id=request_id,
            scenario="rag",
            phase="learn",
            arrival_offset_ms=0.0,
            tenant_id="shared",
            session_id="shared-group",
            turn_index=0,
            prefix_group="group",
            prefix_tokens=4,
            suffix_tokens=1,
            prompt_tokens=5,
            output_tokens=1,
            prompt=prompt,
            expected_reuse_class="cold",
            validation_group=request_id,
            validation_role="first_observation",
            prefix_sha256="digest",
            prefix_text="pppp",
        )

    requests = [request("s", "pppps1"), request("t", "ppppt2")]

    _reconcile_prefix_token_accounting(BoundaryMergeTokenizer(), requests)

    assert [item.prefix_tokens for item in requests] == [3, 3]
    assert [item.suffix_tokens for item in requests] == [2, 2]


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


def _formal_v2_trace(seed: int = 42, arrival_profile: str = "poisson"):
    tokenizer = CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=FORMAL_V2_REQUEST_COUNT,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=2.0,
        seed=seed,
        trace_version="v2",
        arrival_profile=arrival_profile,
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario="mixed",
        request_rate=2.0,
        seed=seed,
        generator_commit="abc123",
        trace_version="v2",
        arrival_profile=arrival_profile,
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


def test_formal_v2_has_all_scenarios_phases_roles_and_manifest_identity():
    first, first_manifest = _formal_v2_trace()
    second, second_manifest = _formal_v2_trace()

    assert len(first) == FORMAL_V2_REQUEST_COUNT == 480
    assert [request.to_dict() for request in first] == [
        request.to_dict() for request in second
    ]
    assert first_manifest["trace_sha256"] == second_manifest["trace_sha256"]
    assert first_manifest["schema_version"] == "saver.adaptive-trace-manifest.v2"
    assert first_manifest["trace_schema_version"] == "saver.adaptive-trace.v2"
    assert first_manifest["arrival_profile"]["id"] == "poisson"
    assert len(first_manifest["arrival_profile"]["offsets_sha256"]) == 64
    assert first_manifest["content"]["adapter"] == "synthetic-engineering-v1"
    coverage = first_manifest["coverage"]
    assert coverage == validate_formal_v2_trace(
        first,
        prefix_catalog=first_manifest["prefix_catalog"],
        require_prefix_catalog=True,
    )
    assert coverage == validate_formal_mixed_trace(
        first,
        prefix_catalog=first_manifest["prefix_catalog"],
        require_prefix_catalog=True,
    )
    assert coverage["formal_mixed"] is True
    assert coverage["exact_validation_pair_count"] == 30
    assert coverage["singleton_validation_count"] == 420
    assert coverage["cold_noise_singleton_count"] == 60

    cells = {}
    for request in first:
        cells.setdefault((request.phase, request.scenario), []).append(request)
    assert set(cells) == {
        (phase, scenario)
        for phase in FORMAL_V2_PHASES
        for scenario in FORMAL_V2_SCENARIOS
    }
    for cell in cells.values():
        assert [request.workload_role for request in cell] == list(FORMAL_V2_ROLES)


def test_formal_v2_token_lcp_is_recomputed_with_runtime_tokenizer():
    requests, manifest = _formal_v2_trace()

    evidence = verify_formal_v2_token_lcp(
        requests,
        manifest,
        CharacterTokenizer(),
    )

    assert evidence["verified"] is True
    assert evidence["prefix_group_count"] == len(manifest["prefix_catalog"])

    wrong_tokenizer = json.loads(json.dumps(manifest))
    wrong_tokenizer["tokenizer"]["name_or_path"] = "different-tokenizer"
    with pytest.raises(ValueError, match="tokenizer identity"):
        verify_formal_v2_token_lcp(
            requests,
            wrong_tokenizer,
            CharacterTokenizer(),
        )

    tampered = json.loads(json.dumps(manifest))
    next(iter(tampered["prefix_catalog"].values()))[
        "prompt_lcp_token_ids_sha256"
    ] = "0" * 64
    with pytest.raises(ValueError, match="disagrees with tokenizer"):
        verify_formal_v2_token_lcp(
            requests,
            tampered,
            CharacterTokenizer(),
        )


def test_formal_v2_encodes_shift_recall_and_multi_tenant_isolation():
    requests, manifest = _formal_v2_trace()
    coverage = manifest["coverage"]
    for scenario in FORMAL_V2_SCENARIOS:
        transition = coverage["prefix_reuse"]["transition_scenarios"][scenario]
        groups = transition["primary_groups"]
        assert transition["valid"] is True
        assert groups["cold_start"] == groups["learn"] == groups["recall"]
        assert groups["shift"] == groups["adapt"]
        assert groups["cold_start"] != groups["shift"]

    tenant_requests = [
        request for request in requests if request.scenario == "multi_tenant"
    ]
    prefix_owners = {}
    validation_owners = {}
    for request in tenant_requests:
        prefix_owners.setdefault(request.prefix_group, set()).add(request.tenant_id)
        validation_owners.setdefault(request.validation_group, set()).add(
            request.tenant_id
        )
    assert all(len(owners) == 1 for owners in prefix_owners.values())
    assert all(len(owners) == 1 for owners in validation_owners.values())
    assert coverage["multi_tenant"]["cross_tenant_prefix_groups"] == []
    assert coverage["multi_tenant"]["cross_tenant_validation_groups"] == []


@pytest.mark.parametrize("arrival_profile", ["low_pressure", "poisson", "high_burst"])
def test_formal_v2_arrival_profiles_are_identified_and_round_trip(
    tmp_path, arrival_profile
):
    requests, manifest = _formal_v2_trace(arrival_profile=arrival_profile)
    trace_path, manifest_path = write_trace_bundle(tmp_path, requests, manifest)

    loaded, loaded_manifest = load_trace(trace_path, manifest_path)
    assert len(loaded) == FORMAL_V2_REQUEST_COUNT
    assert loaded_manifest["arrival_profile"]["id"] == arrival_profile
    assert loaded_manifest["coverage"]["formal_mixed"] is True


def test_formal_v2_rejects_role_noise_tenant_and_catalog_mutations():
    requests, manifest = _formal_v2_trace()

    role_mutation = [request.to_dict() for request in requests]
    role_mutation[0]["workload_role"] = "cold_noise_1"
    with pytest.raises(ValueError, match="exactly one"):
        validate_formal_v2_trace(role_mutation)

    noise_mutation = [request.to_dict() for request in requests]
    first_noise = next(
        request for request in noise_mutation if request["workload_role"] == "cold_noise_1"
    )
    second_noise = next(
        request for request in noise_mutation if request["workload_role"] == "cold_noise_2"
    )
    second_noise["prefix_group"] = first_noise["prefix_group"]
    second_noise["prefix_sha256"] = first_noise["prefix_sha256"]
    coverage = formal_v2_coverage(noise_mutation)
    assert coverage["formal_mixed"] is False
    assert any("not globally cold and unique" in error for error in coverage["errors"])

    tenant_mutation = [request.to_dict() for request in requests]
    tenant_row = next(
        request
        for request in tenant_mutation
        if request["scenario"] == "multi_tenant"
        and request["workload_role"] == "validation_repeat"
    )
    tenant_row["tenant_id"] = "tenant-crossed"
    with pytest.raises(ValueError, match="cross tenants"):
        validate_formal_v2_trace(tenant_mutation)

    catalog = json.loads(json.dumps(manifest["prefix_catalog"]))
    catalog.pop(next(iter(catalog)))
    with pytest.raises(ValueError, match="prefix catalog lacks group"):
        validate_formal_v2_trace(
            requests, prefix_catalog=catalog, require_prefix_catalog=True
        )

    lcp_catalog = json.loads(json.dumps(manifest["prefix_catalog"]))
    lcp_entry = next(iter(lcp_catalog.values()))
    lcp_entry["prompt_lcp_tokens"] = lcp_entry["reported_prefix_tokens"] - 1
    with pytest.raises(ValueError, match="token-LCP evidence mismatch"):
        validate_formal_v2_trace(
            requests,
            prefix_catalog=lcp_catalog,
            require_prefix_catalog=True,
        )

    reuse_mutation = [request.to_dict() for request in requests]
    reuse_mutation[0]["expected_reuse_class"] = "shared_prefix"
    with pytest.raises(ValueError, match="reuse classes disagree"):
        validate_formal_v2_trace(reuse_mutation)


def test_formal_v2_loader_rejects_arrival_identity_tampering(tmp_path):
    requests, manifest = _formal_v2_trace()
    trace_path, manifest_path = write_trace_bundle(tmp_path, requests, manifest)
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["arrival_profile"]["seed"] += 1
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="arrival profile identity is invalid"):
        load_trace(trace_path, manifest_path)


def test_formal_v2_loader_rejects_arrival_process_tampering(tmp_path):
    requests, manifest = _formal_v2_trace(arrival_profile="low_pressure")
    trace_path, manifest_path = write_trace_bundle(tmp_path, requests, manifest)
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["arrival_process"]["request_rate"] = 999.0
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="disagrees with arrival profile"):
        load_trace(trace_path, manifest_path)


def test_formal_v2_requires_exact_contract_size_and_mixed_scenario():
    with pytest.raises(ValueError, match="must use the mixed"):
        generate_trace(
            CharacterTokenizer(),
            scenario="rag",
            request_count=FORMAL_V2_REQUEST_COUNT,
            context_len=256,
            suffix_len=32,
            output_len=8,
            request_rate=1.0,
            seed=42,
            trace_version="v2",
        )
    with pytest.raises(ValueError, match="requires 480 requests"):
        generate_trace(
            CharacterTokenizer(),
            scenario="mixed",
            request_count=80,
            context_len=256,
            suffix_len=32,
            output_len=8,
            request_rate=1.0,
            seed=42,
            trace_version="v2",
        )
