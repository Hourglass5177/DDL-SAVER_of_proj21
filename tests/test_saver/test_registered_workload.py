from __future__ import annotations

import json
from typing import ClassVar

import pytest

from experiments.workload_generation import (
    build_business_workload,
    write_canonical_bundle,
)
from src.runtime.native_inputs import (
    build_native_input_snapshot,
    read_native_input_files,
)
from src.runtime.native_profile import NativeModelRoute, NativeRunProfile
from src.runtime.registered_workload import regenerate_registered_workload


class _CharacterTokenizer:
    name_or_path = "registered-character-tokenizer"
    vocab_size = 256
    model_max_length = 1 << 20
    special_tokens_map: ClassVar[dict[str, str]] = {}
    all_special_ids: ClassVar[list[int]] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(value) % 256 for value in text]

    def get_vocab(self) -> dict[str, int]:
        return {chr(value): value for value in range(256)}


def _profile(*, block_tokens: int, max_model_len: int) -> NativeRunProfile:
    return NativeRunProfile(
        model_path="/models/fixture",
        repo_path="/repo",
        git_commit="fixture",
        git_dirty=False,
        vllm_version="0.23.0",
        gpu_blocks=160,
        cpu_bytes=1024,
        ssd_bytes=2048,
        logical_block_bytes=256,
        block_tokens=block_tokens,
        max_model_len=max_model_len,
        max_concurrency=16,
        worker_world_size=1,
        gpu_memory_utilization=0.8,
        resource_sample_interval_s=1.0,
        request_timeout_s=60.0,
        served_model_name="saver-model",
        model_routes=(
            NativeModelRoute(
                route="model-a",
                served_model_name="saver-model",
                engine_id="engine:model-a",
            ),
        ),
        store_admission_mode="adaptive",
        ssd_persistence_mode="run",
        ssd_backing_mode="deferred",
        ssd_last_copy_admission=True,
        promotion_destructive_threshold_blocks=0,
        active_kv_streaming=False,
        active_kv_scratch_blocks=0,
        allow_gpu_capacity_failure=False,
        regret2_hot_path_profiling=False,
    )


def test_registered_workload_regenerates_exact_rows_manifest_events(tmp_path):
    tokenizer = _CharacterTokenizer()
    point = build_business_workload(
        "longdoc",
        trace_request_count=160,
        working_set_blocks=352,
    )
    trace, manifest_path, manifest = write_canonical_bundle(
        point, tmp_path, tokenizer
    )
    registered = regenerate_registered_workload(manifest, tokenizer)
    profile = _profile(
        block_tokens=point.block_tokens,
        max_model_len=point.business_workload.tier_profile.max_model_len,
    )

    snapshot = build_native_input_snapshot(
        input_files=read_native_input_files(
            trace_path=trace,
            manifest_path=manifest_path,
            event_path=tmp_path / "events.jsonl",
        ),
        registered_workload=registered,
        arm_id="regret2_three",
        run_profile=profile,
        tokenizer=tokenizer,
    )

    assert snapshot.scenario_id == "longdoc"
    assert snapshot.point_id == point.point_id
    assert snapshot.event_count == manifest["event_stream"]["event_count"]


def test_registered_workload_rejects_noncanonical_axes_and_changed_manifest(tmp_path):
    tokenizer = _CharacterTokenizer()
    point = build_business_workload("longdoc", trace_request_count=160)
    trace, manifest_path, manifest = write_canonical_bundle(
        point, tmp_path, tokenizer
    )
    malformed = json.loads(json.dumps(manifest))
    malformed["business_workload"]["axis_selection"]["future_hint"] = True
    with pytest.raises(ValueError, match="axis selection"):
        regenerate_registered_workload(malformed, tokenizer)

    registered = regenerate_registered_workload(manifest, tokenizer)
    tampered = json.loads(json.dumps(manifest))
    tampered["description"] = "forged"
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    profile = _profile(
        block_tokens=point.block_tokens,
        max_model_len=point.business_workload.tier_profile.max_model_len,
    )
    with pytest.raises(ValueError, match="manifest differs"):
        build_native_input_snapshot(
            input_files=read_native_input_files(
                trace_path=trace,
                manifest_path=manifest_path,
                event_path=tmp_path / "events.jsonl",
            ),
            registered_workload=registered,
            arm_id="lru",
            run_profile=profile,
            tokenizer=tokenizer,
        )
