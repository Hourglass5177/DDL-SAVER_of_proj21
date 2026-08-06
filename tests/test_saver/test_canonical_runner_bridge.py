from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from experiments.run_competition_metrics import (
    _parse_args,
    _prepare_trace,
    _saver_policy_identity,
    _validate_trace_contract,
)
from experiments.workload_generation.contracts import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from experiments.workload_generation.materialize import write_canonical_bundle
from src.runtime.adaptive_metrics import build_native_physical_prefix_reuse
from src.runtime.adaptive_trace import load_trace


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _canonical_point() -> WorkloadPointSpec:
    return WorkloadPointSpec(
        point_id="canonical-runner",
        role="calibration",
        block_tokens=2,
        nodes=(
            ContentNode("root", None, 2),
            ContentNode("child", "root", 2),
        ),
        requests=(
            RequestSpec("first", 0.0, "root", 1, 2, "learn", "micro"),
            RequestSpec("second", 1.0, "child", 1, 2, "recall", "micro"),
        ),
        resource_pool=ResourcePoolSpec("micro-pool", 16, ("model-a",)),
        description="canonical runner",
    )


def test_runner_loads_canonical_bundle_and_verifies_real_token_lcp(
    tmp_path, monkeypatch
):
    trace_path, _, manifest = write_canonical_bundle(
        _canonical_point(),
        tmp_path / "bundle",
        _CharacterTokenizer(),
        request_rate=3.0,
    )
    loaded, loaded_manifest = load_trace(trace_path)
    assert loaded_manifest == manifest
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: _CharacterTokenizer()
            )
        ),
    )
    args = SimpleNamespace(
        trace_path=str(trace_path),
        num_prompts=None,
        context_len=2048,
        suffix_len=128,
        output_len=32,
        model_path="unused-local-model",
    )

    prepared_path, prepared_manifest = _prepare_trace(args, tmp_path / "run")
    _validate_trace_contract(args, loaded, prepared_manifest)

    assert prepared_path == trace_path.resolve()
    assert args.num_prompts == 2
    assert args.context_len == max(row["prompt_tokens"] for row in loaded)
    assert args._trace_token_lcp_verification["verified"] is True
    assert args._trace_token_lcp_verification["shared_prefix_request_count"] == 1


def test_chain_policy_selector_is_public_and_persisted(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "model",
            "--output-root",
            str(tmp_path),
            "--saver-policy-mode",
            "chain",
        ],
    )
    parsed = _parse_args()
    identity = _saver_policy_identity(parsed, "saver-offload")

    assert parsed.saver_policy_mode == "chain"
    assert identity["policy_mode"] == "chain"
    assert identity["strategy_identity"] == "tiered-second-touch-exchange.v1"


def _signature(
    request_id: str,
    positions: list[tuple[int, str]],
) -> dict:
    key_sources = []
    for position, source in positions:
        for group_index in range(2):
            key_sources.append(
                {
                    "key_id": f"{request_id}:{position}:g{group_index}",
                    "logical_position": position,
                    "group_index": group_index,
                    "source": source,
                    **(
                        {"job_id": position, "flight_generation": 1}
                        if source == "ssd_promotion"
                        else {}
                    ),
                }
            )
    return {
        "request_id": request_id,
        "position_basis": "promotion_plan_prefix",
        "position_scope": "full_prefix",
        "blocks": len(positions),
        "tokens": len(positions) * 16,
        "logical_blocks": len(positions),
        "logical_tokens": len(positions) * 16,
        "physical_key_blocks": len(key_sources),
        "physical_key_tokens": len(key_sources) * 16,
        "block_tokens": 16,
        "expected_kv_groups": 2,
        "key_sources": key_sources,
    }


def test_native_physical_prefix_counts_gpu_cpu_and_ssd_but_not_scatter():
    requests = [
        {
            "request_id": "one",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "block_tokens": 16,
        },
        {
            "request_id": "two",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "block_tokens": 16,
        },
    ]
    raw = {
        # vLLM reports total cached prefix tokens (GPU-local + external).
        "cached_tokens": [48, 16],
        "errors": ["", ""],
        "input_lens": [64, 64],
        "output_lens": [2, 2],
    }
    saver = {
        "promotion_execution_funnel": {
            "external_gpu_source_attribution": {
                "available": True,
                "valid": True,
                "completed_request_signatures": [
                    _signature("one", [(1, "cpu_primary"), (2, "ssd_promotion")]),
                    _signature("two", [(2, "cpu_primary")]),
                ],
            }
        }
    }

    result = build_native_physical_prefix_reuse(raw, requests, saver)

    assert result["valid"] is True
    assert result["eligible_tokens"] == 128
    assert result["continuous_reused_tokens"] == 48
    assert result["ordinary_reused_tokens"] == 64
    assert result["per_request"][0]["gpu_local_prefix_tokens"] == 16
    assert result["per_request"][1]["first_gap_position"] == 0


def test_native_physical_prefix_offsets_completed_load_batch_after_gpu_prefix():
    signature = _signature("one", [(0, "cpu_primary")])
    signature["position_basis"] = "prepare_key_order"
    signature["position_scope"] = "load_batch_only"
    result = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [16],
            "errors": [""],
            "input_lens": [64],
            "output_lens": [2],
        },
        [
            {
                "request_id": "one",
                "prompt_tokens": 64,
                "output_tokens": 2,
                "block_tokens": 16,
            }
        ],
        {
            "promotion_execution_funnel": {
                "external_gpu_source_attribution": {
                    "available": True,
                    "valid": True,
                    "completed_request_signatures": [signature],
                }
            }
        },
    )

    assert result["valid"] is True
    assert result["continuous_reused_tokens"] == 16
    assert result["ordinary_reused_tokens"] == 16
