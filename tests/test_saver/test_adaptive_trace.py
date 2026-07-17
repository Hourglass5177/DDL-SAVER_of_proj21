from __future__ import annotations

import json

import pytest

from src.runtime.adaptive_trace import (
    PHASES,
    SCENARIOS,
    build_manifest,
    generate_trace,
    load_trace,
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
