from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.runtime.native_inputs import (
    RegisteredWorkload,
    build_native_input_snapshot,
    read_native_input_files,
)
from src.runtime.native_profile import NativeModelRoute, NativeRunProfile


class Tokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return [int(value) for value in text.split()]


def _rows() -> list[dict]:
    return [
        {
            "request_id": "request-a",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "block_tokens": 2,
            "model_route": "model-a",
            "phase": "score",
            "score_window": "score",
        }
    ]


def _manifest() -> dict:
    return {
        "point_id": "point-a",
        "business_workload": {"catalog_id": "longdoc"},
    }


def _events() -> list[dict]:
    return [{"event": "request", "request_id": "request-a"}]


def _profile() -> NativeRunProfile:
    return NativeRunProfile(
        model_path="/models/a",
        repo_path="/repo",
        git_commit="commit-a",
        git_dirty=True,
        vllm_version="0.23.0",
        gpu_blocks=4,
        cpu_bytes=16,
        ssd_bytes=32,
        logical_block_bytes=8,
        block_tokens=2,
        max_model_len=128,
        max_concurrency=32,
        worker_world_size=1,
        gpu_memory_utilization=0.9,
        resource_sample_interval_s=1.0,
        request_timeout_s=600.0,
        served_model_name="model-a",
        model_routes=(NativeModelRoute("model-a", "model-a", "engine-a"),),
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


def _registered() -> RegisteredWorkload:
    return RegisteredWorkload(
        scenario_id="longdoc",
        point_id="point-a",
        block_tokens=2,
        request_ids_by_window=(("score", ("request-a",)),),
        window_roles=(("score", "score"),),
        rows=tuple(_rows()),
        manifest=_manifest(),
        events=tuple(_events()),
    )


def _write_inputs(root: Path) -> tuple[Path, Path, Path]:
    trace = root / "requests.jsonl"
    manifest = root / "manifest.json"
    events = root / "events.jsonl"
    trace.write_text(json.dumps(_rows()[0]) + "\n", encoding="utf-8")
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    events.write_text(json.dumps(_events()[0]) + "\n", encoding="utf-8")
    return trace, manifest, events


def test_snapshot_compares_regenerated_objects_and_executes_loaded_rows(
    tmp_path: Path,
) -> None:
    trace, manifest, events = _write_inputs(tmp_path)
    files = read_native_input_files(
        trace_path=trace, manifest_path=manifest, event_path=events
    )
    snapshot = build_native_input_snapshot(
        input_files=files,
        registered_workload=_registered(),
        arm_id="lru",
        run_profile=_profile(),
        tokenizer=Tokenizer(),
    )

    trace.write_text(json.dumps({**_rows()[0], "prompt": "8 9"}) + "\n")
    rows, loaded_manifest = snapshot.execution_inputs()
    assert rows == _rows()
    assert loaded_manifest == _manifest()
    assert snapshot.measurement.complete_blocks_by_request == {"request-a": 2}


@pytest.mark.parametrize("part", ("trace", "manifest", "events"))
def test_changed_loaded_object_is_rejected(tmp_path: Path, part: str) -> None:
    trace, manifest, events = _write_inputs(tmp_path)
    if part == "trace":
        trace.write_text(json.dumps({**_rows()[0], "prompt": "1 2"}) + "\n")
    elif part == "manifest":
        manifest.write_text(json.dumps({**_manifest(), "point_id": "other"}))
    else:
        events.write_text(json.dumps({"event": "other"}) + "\n")
    files = read_native_input_files(
        trace_path=trace, manifest_path=manifest, event_path=events
    )

    with pytest.raises(ValueError, match="differ"):
        build_native_input_snapshot(
            input_files=files,
            registered_workload=_registered(),
            arm_id="lru",
            run_profile=_profile(),
            tokenizer=Tokenizer(),
        )
