from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pytest

from experiments.workload_generation.business_catalog import (
    BUSINESS_SCENARIO_IDS,
    BUSINESS_WORKLOAD_CATALOG,
)
from experiments.workload_generation.business_compiler import build_business_workload
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
    write_canonical_bundle,
)
from src.runtime.adaptive_trace import (
    iter_event_stream,
    load_trace,
    summarize_event_stream,
)


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


class _CollapsedTokenizer(_CharacterTokenizer):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1] * len(text)


class _TerminalTokenTokenizer(_CharacterTokenizer):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens = [ord(character) for character in text]
        return [*tokens, 999] if tokens else []


def _lcp(left: list[int], right: list[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def _exhaustive_reuse_oracle(rows, tokenizer):
    token_ids = [list(row["prompt_token_ids"]) for row in rows]
    result = []
    for index, row in enumerate(rows):
        best_source = None
        best_lcp = 0
        root = row["content_path"][0]
        for prior_index in range(index):
            prior = rows[prior_index]
            if (
                prior["namespace"] != row["namespace"]
                or prior["model_route"] != row["model_route"]
                or prior["content_path"][0] != root
            ):
                continue
            candidate_lcp = _lcp(token_ids[prior_index], token_ids[index])
            if candidate_lcp > best_lcp:
                best_source = prior_index
                best_lcp = candidate_lcp
        result.append((best_source, best_lcp))
    return result, token_ids


@pytest.mark.parametrize("catalog_id", tuple(BUSINESS_WORKLOAD_CATALOG))
def test_trie_lcp_matches_independent_exhaustive_oracle(catalog_id):
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(catalog_id, trace_request_count=160)
    rows = materialize_canonical_rows(point, tokenizer)
    oracle, token_ids = _exhaustive_reuse_oracle(rows, tokenizer)

    first_block_owner = {}
    for index, (row, (source_index, token_lcp)) in enumerate(
        zip(rows, oracle, strict=True)
    ):
        expected_source_id = "" if source_index is None else rows[source_index]["request_id"]
        assert row["reuse_source_request_id"] == expected_source_id
        assert row["token_lcp_tokens"] == token_lcp
        assert row["eligible_reuse_tokens"] == token_lcp // point.block_tokens * point.block_tokens
        assert row["reuse_distance_requests"] == (
            None if source_index is None else index - source_index
        )
        if row["parent_request_id"]:
            parent_index = next(
                candidate
                for candidate, prior in enumerate(rows[:index])
                if prior["request_id"] == row["parent_request_id"]
            )
            assert row["parent_token_lcp_tokens"] == _lcp(
                token_ids[parent_index], token_ids[index]
            )
        first_block = tuple(token_ids[index][: point.block_tokens])
        owner = first_block_owner.setdefault(first_block, row["content_path"][0])
        assert owner == row["content_path"][0]


@pytest.mark.parametrize(
    "catalog_id", (*BUSINESS_SCENARIO_IDS, "guardrail-symmetric")
)
def test_output_probe_resolves_registered_semantic_request_and_real_reuse(catalog_id):
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(
        catalog_id,
        trace_request_count=800,
        context_limit=8192,
        working_set_blocks=576,
    )
    rows = materialize_canonical_rows(point, tokenizer)
    manifest = build_canonical_manifest(point, rows, tokenizer)
    probe = manifest["output_probe"]
    target_index = next(
        index
        for index, row in enumerate(rows)
        if row["request_id"] == probe["target_request_id"]
    )
    assert target_index > 0
    target = rows[target_index]
    labels = {
        item.request_id: dict(item.labels)
        for item in point.business_workload.analysis_mapping
    }
    assert labels[target["request_id"]]["output_probe_target"] == "true"
    assert target["score_window"] in point.score_phases
    assert probe["target_cached_tokens"] == target["eligible_reuse_tokens"]
    assert probe["target_cached_blocks"] == (
        target["eligible_reuse_tokens"] // point.block_tokens
    )
    source = next(
        row for row in rows
        if row["request_id"] == target["reuse_source_request_id"]
    )
    assert target_index > rows.index(source)
    assert _lcp(
        source["prompt_token_ids"],
        target["prompt_token_ids"],
    ) >= point.block_tokens


@pytest.mark.parametrize(
    ("catalog_id", "semantic_target"),
    (
        ("shared-prefix-fanout", "shared-prefix-old-to-new"),
        ("multi-turn-rag", "multi-turn-paused-return"),
    ),
)
def test_output_probe_manifest_uses_each_catalogs_natural_boundary(
    catalog_id, semantic_target
):
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(
        catalog_id,
        trace_request_count=800,
        context_limit=8192,
        working_set_blocks=576,
    )
    rows = materialize_canonical_rows(point, tokenizer)
    probe = build_canonical_manifest(point, rows, tokenizer)["output_probe"]
    expected_request_id = next(
        item.request_id
        for item in point.business_workload.analysis_mapping
        if dict(item.labels).get("semantic_target") == semantic_target
    )
    assert probe["target_request_id"] == expected_request_id
    assert probe["target_cached_blocks"] > 0
    assert probe["target_cached_tokens"] == (
        probe["target_cached_blocks"] * point.block_tokens
    )


def test_no_reuse_guard_has_no_output_reuse_probe():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(
        "guardrail-seeded-no-reuse", trace_request_count=160
    )
    rows = materialize_canonical_rows(point, tokenizer)
    probe = build_canonical_manifest(point, rows, tokenizer)["output_probe"]

    assert probe["required"] is False
    assert probe["target_request_id"] is None
    assert probe["target_cached_tokens"] is None
    assert probe["target_cached_blocks"] is None


def test_materialization_emits_authoritative_prompt_token_ids_for_execution():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload("multi-turn-rag", trace_request_count=160)
    rows = materialize_canonical_rows(point, tokenizer)
    assert all(
        row["prompt_token_ids"] == tokenizer.encode(row["prompt"])
        and len(row["prompt_token_ids"]) == row["prompt_tokens"]
        for row in rows
    )
    events = iter_event_stream(rows, tokenizer=tokenizer, block_tokens=point.block_tokens)
    first_event = next(events)
    assert first_event["token_source"] == "recorded"


def test_no_reuse_has_unique_prompt_footprint_and_strict_real_arrivals():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(
        "guardrail-seeded-no-reuse", trace_request_count=160
    )
    rows = materialize_canonical_rows(point, tokenizer)
    assert point.arrival_process.kind == "fixed"
    offsets = [row["arrival_offset_ms"] for row in rows]
    assert offsets == sorted(offsets)
    assert len(set(offsets)) == len(offsets)
    assert len({tuple(row["prompt_token_ids"]) for row in rows}) == len(rows)
    assert len({row["content_path"][0] for row in rows}) == len(rows)
    assert all(not row["parent_request_id"] and not row["depends_on_request_id"] for row in rows)


def test_root_isolation_rejects_a_complete_cross_root_block_collision():
    point = build_business_workload(
        "guardrail-seeded-no-reuse", trace_request_count=160
    )

    with pytest.raises(ValueError, match="independent content roots"):
        materialize_canonical_rows(point, _CollapsedTokenizer())


def test_event_iterator_is_repeatable_and_summary_is_single_pass():
    tokenizer = _CharacterTokenizer()
    point = build_business_workload("multi-turn-rag", trace_request_count=160)
    rows = materialize_canonical_rows(point, tokenizer)
    streamed = iter_event_stream(rows, tokenizer=tokenizer, block_tokens=point.block_tokens)
    assert iter(streamed) is streamed
    streamed_rows = list(streamed)
    list_rows = list(
        iter_event_stream(rows, tokenizer=tokenizer, block_tokens=point.block_tokens)
    )
    assert streamed_rows == list_rows
    assert summarize_event_stream(
        iter(list_rows), scored_phases=point.scored_window_phases
    ) == summarize_event_stream(
        list_rows, scored_phases=point.scored_window_phases
    )


def test_manifest_regeneration_detects_tokenizer_output_drift():
    point = build_business_workload("longdoc", trace_request_count=160)

    with pytest.raises(ValueError, match="canonical request|materialized prompt"):
        materialize_canonical_rows(point, _TerminalTokenTokenizer())


def test_loader_fails_closed_when_authoritative_offsets_are_tampered(tmp_path):
    point = build_business_workload("coding-repository-agent", trace_request_count=160)
    trace_path, manifest_path, _ = write_canonical_bundle(
        point, tmp_path, _CharacterTokenizer()
    )
    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    rows[2]["arrival_offset_ms"] += 1.0
    trace_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="authoritative arrival"):
        load_trace(trace_path, manifest_path)


def test_3000_request_materialization_is_near_linear_not_all_pairs():
    tokenizer = _CharacterTokenizer()

    def elapsed(trace_request_count: int) -> tuple[float, list[dict]]:
        point = build_business_workload(
            "longdoc",
            trace_request_count=trace_request_count,
            context_limit=8192,
            working_set_blocks=160,
        )
        started = perf_counter()
        rows = materialize_canonical_rows(point, tokenizer)
        return perf_counter() - started, rows

    small_elapsed, small_rows = elapsed(800)
    large_elapsed, large_rows = elapsed(3000)
    assert len(small_rows) == 800
    assert len(large_rows) == 3000
    assert large_elapsed < 8.0
    assert large_elapsed / max(small_elapsed, 0.01) < 8.0


def test_large_event_contract_can_be_consumed_without_materializing_event_list():
    tokenizer = _CharacterTokenizer()
    prompt = "x" * 8192
    rows = [
        {
            "request_id": f"r{index}",
            "arrival_offset_ms": float(index),
            "event_time_us": index * 1000,
            "prompt": prompt,
            "prompt_tokens": len(prompt),
            "block_tokens": 16,
            "phase": "score",
            "score_window": "score",
            "session_id": f"s{index % 8}",
            "namespace": "model-a",
            "model_route": "model-a",
        }
        for index in range(3000)
    ]
    summary = summarize_event_stream(
        iter_event_stream(rows, tokenizer=tokenizer, block_tokens=16),
        scored_phases=("score",),
    )

    assert summary["event_count"] == 1_536_000
    assert summary["request_count"] == 3000
    assert summary["scored_windows"][0]["request_ids"] == [
        f"r{index}" for index in range(3000)
    ]


def test_write_bundle_streams_a_large_profile_and_emits_loadable_v3_envelope(tmp_path):
    point = build_business_workload(
        "longdoc",
        tier_profile_id="tier-b16-g512-c1024-s2048",
        working_set_blocks=3840,
        context_limit=8192,
        trace_request_count=160,
    )
    trace_path, manifest_path, manifest = write_canonical_bundle(
        point, Path(tmp_path), _CharacterTokenizer()
    )
    rows, loaded_manifest = load_trace(trace_path, manifest_path)

    assert len(rows) == 160
    assert loaded_manifest == json.loads(json.dumps(manifest))
    assert manifest["business_workload"]["working_set_grid"][
        "cross_tier_profile_ratio_allowed"
    ] is False
    assert manifest["event_stream"]["event_count"] == sum(
        len(row["prompt_token_ids"]) // point.block_tokens
        for row in materialize_canonical_rows(point, _CharacterTokenizer())
    )
