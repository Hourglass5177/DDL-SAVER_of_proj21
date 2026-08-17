from __future__ import annotations

import pytest

from src.runtime.workload_identity import (
    ResolvedModelCacheDomain,
    build_apc_prefixes,
    measure_tokenized_trace,
)


class Tokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        values = [int(value) for value in text.split()]
        return ([99] if add_special_tokens else []) + values


def _row(request_id: str, prompt: str, window: str = "score") -> dict:
    return {
        "request_id": request_id,
        "prompt": prompt,
        "prompt_tokens": len(prompt.split()),
        "block_tokens": 2,
        "model_route": "model-a",
        "cache_salt": "",
        "phase": window,
        "score_window": window,
    }


def _measure(rows: list[dict]):
    return measure_tokenized_trace(
        rows,
        Tokenizer(),
        block_tokens=2,
        add_special_tokens=False,
        request_ids_by_window={"score": [row["request_id"] for row in rows]},
        window_roles={"score": "score"},
        model_cache_domains={"model-a": ResolvedModelCacheDomain("engine-a")},
    )


def test_complete_prefixes_use_original_route_salt_and_tokens() -> None:
    domain = ResolvedModelCacheDomain("engine-a", "adapter-a")
    prefixes = build_apc_prefixes(
        [1, 2, 3, 4, 5],
        block_tokens=2,
        cache_domain=domain,
        cache_salt="tenant-a",
    )

    assert prefixes == (
        ("engine-a", "adapter-a", "tenant-a", (1, 2)),
        ("engine-a", "adapter-a", "tenant-a", (1, 2, 3, 4)),
    )


def test_measurement_counts_cross_request_prefix_reuse() -> None:
    measurement = _measure(
        [
            _row("a", "1 2 3 4"),
            _row("b", "1 2 3 4 5"),
            _row("c", "8 9"),
        ]
    )

    assert measurement.reusable_working_set_blocks == 2
    assert measurement.distinct_complete_blocks == 3
    assert measurement.complete_blocks_by_request == {"a": 2, "b": 2, "c": 1}


def test_equal_token_block_at_a_different_prefix_is_not_reuse() -> None:
    measurement = _measure(
        [
            _row("a", "1 2 3 4"),
            _row("b", "8 9 3 4"),
        ]
    )

    assert measurement.reusable_working_set_blocks == 0


def test_route_and_salt_separate_prefixes() -> None:
    rows = [_row("a", "1 2"), _row("b", "1 2")]
    rows[1]["cache_salt"] = "private"
    measurement = _measure(rows)
    assert measurement.reusable_working_set_blocks == 0

    rows[1]["cache_salt"] = ""
    measurement = measure_tokenized_trace(
        rows,
        Tokenizer(),
        block_tokens=2,
        add_special_tokens=False,
        request_ids_by_window={"score": ["a", "b"]},
        window_roles={"score": "score"},
        model_cache_domains={
            "model-a": ResolvedModelCacheDomain("engine-a", "adapter-a")
        },
    )
    assert measurement.reusable_working_set_blocks == 1


def test_warmup_is_bound_but_not_scored() -> None:
    rows = [_row("warm", "1 2", "warmup"), _row("score", "1 2")]
    measurement = measure_tokenized_trace(
        rows,
        Tokenizer(),
        block_tokens=2,
        add_special_tokens=False,
        request_ids_by_window={"warmup": ["warm"], "score": ["score"]},
        window_roles={"warmup": "warmup", "score": "score"},
        model_cache_domains={"model-a": ResolvedModelCacheDomain("engine-a")},
    )

    assert measurement.scored_request_count == 1
    assert measurement.reusable_working_set_blocks == 0


def test_loaded_prompt_length_and_window_order_are_checked_directly() -> None:
    rows = [_row("a", "1 2"), _row("b", "1 2")]
    rows[0]["prompt_tokens"] = 3
    with pytest.raises(ValueError, match="prompt length"):
        _measure(rows)

    rows[0]["prompt_tokens"] = 2
    with pytest.raises(ValueError, match="request order"):
        measure_tokenized_trace(
            rows,
            Tokenizer(),
            block_tokens=2,
            add_special_tokens=False,
            request_ids_by_window={"score": ["b", "a"]},
            window_roles={"score": "score"},
            model_cache_domains={"model-a": ResolvedModelCacheDomain("engine-a")},
        )
