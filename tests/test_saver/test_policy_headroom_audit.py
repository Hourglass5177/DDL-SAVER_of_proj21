from __future__ import annotations

from copy import deepcopy

import pytest

from experiments.policy_replay.contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    ContractError,
    jsonl_bytes,
    sha256_bytes,
    sha256_json,
)
from experiments.policy_replay.headroom_audit import (
    LMCACHE_LOOKUP_HASH_INPUT_CONTRACT,
    build_headroom_audit,
    build_lmcache_headroom_audit,
)


def _access_artifact(
    requests: list[tuple[str, tuple[str, ...], str, str]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    request_order: list[str] = []
    arrivals: list[dict[str, object]] = []
    for request_index, (request_id, content_ids, phase, scenario) in enumerate(
        requests
    ):
        request_order.append(request_id)
        arrivals.append(
            {
                "request_id": request_id,
                "arrival_offset_us": request_index,
            }
        )
        for position, content_id in enumerate(content_ids):
            rows.append(
                {
                    "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
                    "event_seq": len(rows),
                    "request_id": request_id,
                    "arrival_offset_us": request_index,
                    "logical_content_id": content_id,
                    "token_start": position * 16,
                    "token_count": 16,
                    "expected_group_indices": list(range(16)),
                    "logical_bytes": 64,
                    "access_kind": "request_logical_block",
                    "metadata": {"phase": phase, "scenario": scenario},
                }
            )
    tokenizer = {"name": "test-tokenizer"}
    manifest: dict[str, object] = {
        "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
        "trace_identity": {
            "trace_sha256": "test-trace",
            "trace_schema_version": "test-trace.v1",
            "tokenizer": tokenizer,
            "request_count": len(requests),
            "request_order_sha256": sha256_json(request_order),
            "arrival_identity_sha256": sha256_json(arrivals),
            "layout_variant": "canonical",
            "layout_contract_sha256": None,
            "content_salt": None,
        },
        "geometry": {
            "model": "test-model",
            "revision": "test-revision",
            "tokenizer": tokenizer,
            "logical_content_id_algorithm": (
                "saver.policy-content-chain-sha256.v1"
            ),
            "native_hash_algorithm": "test-native-hash",
            "namespace_identity": "test-namespace",
            "block_tokens": 16,
            "kv_group_count": 16,
            "row_bytes": 4,
            "logical_block_bytes": 64,
            "source": "test",
        },
        "event_count": len(rows),
        "access_stream_sha256": sha256_bytes(jsonl_bytes(rows)),
    }
    return rows, manifest


def test_small_stream_separates_lru_bounded_full_and_continuous_prefix():
    rows, manifest = _access_artifact(
        [
            ("fill-a", ("A",), "cold", "fill"),
            ("fill-b", ("B",), "cold", "fill"),
            ("fill-c", ("C",), "cold", "fill"),
            ("fill-d", ("D",), "cold", "fill"),
            ("fill-e", ("E",), "cold", "fill"),
            ("insert-f", ("F",), "shift", "insert"),
            ("reuse", ("A", "B", "C", "D", "F"), "recall", "reuse"),
        ]
    )
    report = build_headroom_audit(rows, manifest, capacity_bytes=5 * 64)

    lru = report["results"]["lru"]
    bounded = report["results"]["bounded_belady"]
    full = report["results"]["full_resident_belady"]
    assert (
        lru["decision_count"],
        bounded["decision_count"],
        full["decision_count"],
    ) == (
        5,
        2,
        1,
    )
    assert (
        lru["non_lru_victim_count"],
        bounded["non_lru_victim_count"],
        full["non_lru_victim_count"],
    ) == (
        0,
        2,
        1,
    )
    assert (
        lru["non_lru_decision_count"],
        bounded["non_lru_decision_count"],
        full["non_lru_decision_count"],
    ) == (
        0,
        2,
        1,
    )
    assert lru["candidate_window_truncated_decision_count"] == 5
    assert bounded["candidate_window_truncated_decision_count"] == 2
    assert lru["max_candidate_count"] == bounded["max_candidate_count"] == 4
    assert bounded["decision_resident_pressure"] == {
        "source": "decision_pre_insert_resident_bytes_over_capacity_bytes",
        "mean": 1.0,
        "min": 1.0,
        "max": 1.0,
    }
    assert lru["eviction_feedback"] == {
        "evicted_victim_count": 5,
        "recalled_eviction_count": 4,
        "prefix_break_recall_count": 1,
        "scatter_recall_count": 3,
        "unrecalled_active_count": 1,
        "prefix_break_per_evicted_victim": pytest.approx(0.2),
        "prefix_break_share_of_recalls": pytest.approx(0.25),
        "by_phase": {
            "recall": {
                "recalled_eviction_count": 4,
                "prefix_break_recall_count": 1,
                "scatter_recall_count": 3,
            }
        },
    }
    assert lru["metrics"]["overall"]["ordinary_hit_tokens"] == 16
    assert lru["metrics"]["overall"]["continuous_prefix_hit_tokens"] == 0
    assert bounded["metrics"]["overall"]["ordinary_hit_tokens"] == 64
    assert bounded["metrics"]["overall"]["continuous_prefix_hit_tokens"] == 48
    assert full["metrics"]["overall"]["ordinary_hit_tokens"] == 80
    assert full["metrics"]["overall"]["continuous_prefix_hit_tokens"] == 80
    assert bounded["metrics"]["by_phase"]["recall"][
        "continuous_prefix_hit_tokens"
    ] == 48

    bounded_delta = report["deltas_vs_lru"]["bounded_belady"]["overall"]
    full_delta = report["deltas_vs_lru"]["full_resident_belady"]["overall"]
    assert bounded_delta["ordinary_hit_tokens"] == 48
    assert bounded_delta["continuous_prefix_hit_tokens"] == 48
    assert bounded_delta["lru_miss_token_reduction_rate"] == pytest.approx(0.3)
    assert full_delta["ordinary_hit_tokens"] == 64
    assert full_delta["continuous_prefix_hit_tokens"] == 80
    assert full_delta["lru_miss_token_reduction_rate"] == pytest.approx(0.4)
    assert report["claim_boundary"] == {
        "analysis_only": True,
        "future_oracle": True,
        "oracle_objective": (
            "ordinary_hit_belady_next_use_and_"
            "bounded_future_request_prefix_position"
        ),
        "continuous_prefix_mathematical_upper_bound": False,
        "bounded_prefix_future_is_greedy_control": True,
        "oracle_passed_to_policy": False,
        "decision_trace_emitted": False,
        "native_performance": False,
    }


def test_bounded_matches_full_at_complete_logical_window_boundary():
    rows, manifest = _access_artifact(
        [
            ("fill-a", ("A",), "cold", "boundary"),
            ("fill-b", ("B",), "cold", "boundary"),
            ("fill-c", ("C",), "cold", "boundary"),
            ("fill-d", ("D",), "cold", "boundary"),
            ("insert-e", ("E",), "shift", "boundary"),
            ("reuse", ("A", "B", "C", "D", "E"), "recall", "boundary"),
        ]
    )
    report = build_headroom_audit(rows, manifest, capacity_bytes=4 * 64)

    bounded = report["results"]["bounded_belady"]
    full = report["results"]["full_resident_belady"]
    assert bounded["decision_count"] == full["decision_count"]
    assert bounded["non_lru_victim_count"] == full["non_lru_victim_count"]
    assert bounded["metrics"] == full["metrics"]
    assert report["deltas_vs_lru"]["bounded_belady"] == report[
        "deltas_vs_lru"
    ]["full_resident_belady"]


def test_headroom_rejects_capacity_and_geometry_mismatch():
    rows, manifest = _access_artifact(
        [("one", ("A",), "cold", "constraints")]
    )
    with pytest.raises(ContractError, match="exceeds headroom capacity"):
        build_headroom_audit(rows, manifest, capacity_bytes=63)

    invalid_manifest = deepcopy(manifest)
    invalid_manifest["geometry"]["row_bytes"] = 5
    invalid_manifest["geometry"]["logical_block_bytes"] = 80
    with pytest.raises(ContractError, match="logical_bytes differs"):
        build_headroom_audit(rows, invalid_manifest, capacity_bytes=64)


def test_lmcache_rag_shared_long_prefix_has_oracle_headroom():
    rows = [
        {
            "timestamp": 30,
            "request_id": "shared-recall",
            "chunk_size": 16,
            "prompt_tokens": 48,
            "chunk_hashes": ["A", "B", "C"],
        },
        {
            "timestamp": 10,
            "request_id": "shared-fill",
            "chunk_size": 16,
            "prompt_tokens": 48,
            "chunk_hashes": ["A", "B", "C"],
        },
        {
            "timestamp": 20,
            "request_id": "rag-document",
            "chunk_size": 16,
            "prompt_tokens": 16,
            "chunk_hashes": ["D"],
        },
    ]

    report = build_lmcache_headroom_audit(rows, capacity_blocks=3)

    assert report["input_contract"] == LMCACHE_LOOKUP_HASH_INPUT_CONTRACT
    assert report["uses_synthetic_chunk_identity"] is True
    assert report["claim_boundary"]["native_performance"] is False
    assert report["claim_boundary"]["decision_trace_emitted"] is False
    assert report["deltas_vs_lru"]["bounded_belady"]["overall"][
        "continuous_prefix_hit_tokens"
    ] == 32


def test_lmcache_ignores_decode_hashes_after_prompt_chunks():
    rows = [
        {
            "timestamp": 1,
            "request_id": "first",
            "chunk_size": 16,
            "seq_len": 16,
            "chunk_hashes": ["prompt-a", "shared-decode"],
        },
        {
            "timestamp": 2,
            "request_id": "second",
            "chunk_size": 16,
            "prompt_tokens": 16,
            "chunk_hashes": ["prompt-b", "shared-decode"],
        },
    ]

    report = build_lmcache_headroom_audit(rows, capacity_blocks=2)

    assert report["input"]["event_count"] == 2
    assert report["input"]["ignored_non_prompt_hash_count"] == 2
    assert report["results"]["lru"]["metrics"]["overall"][
        "ordinary_hit_tokens"
    ] == 0
