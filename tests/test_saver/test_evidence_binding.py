from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from src.runtime import evidence_binding as evidence_binding_module
from src.runtime.evidence_binding import (
    NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD,
    NATIVE_RESULT_CONTENT_SEAL_FIELD,
    NativeModelRoute,
    NativeRunProfile,
    RegisteredTraceBinding,
    build_native_input_snapshot,
    build_native_result_content_seal,
    canonical_json_rows_digest,
    model_artifact_digest,
    validate_resumed_evidence,
)
from src.runtime.workload_identity import canonical_digest


class _Tokenizer:
    model_max_length = 4096

    def __init__(self) -> None:
        self.special_tokens_map = {"bos_token": "<bos>"}
        self.all_special_ids = [250]

    def get_vocab(self) -> dict[str, int]:
        return {chr(value): value for value in range(32, 127)} | {"<bos>": 250}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        result = [ord(character) for character in text]
        return [250, *result] if add_special_tokens else result


def _rows() -> list[dict[str, object]]:
    return [
        {
            "request_id": request_id,
            "prompt": "abcdefgh",
            "prompt_tokens": 8,
            "output_tokens": 2,
            "block_tokens": 4,
            "phase": "score",
            "score_window": "score",
            "model_route": "model-a",
            "cache_salt": "",
            "eligible_reuse_tokens": eligible,
        }
        for request_id, eligible in (("r1", 0), ("r2", 8))
    ]


def _manifest() -> dict[str, object]:
    return {
        "point_id": "longdoc-medium",
        "business_workload": {"catalog_id": "longdoc"},
    }


def _events() -> list[dict[str, object]]:
    return [
        {"event_id": "e1", "request_id": "r1"},
        {"event_id": "e2", "request_id": "r2"},
    ]


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _files(tmp_path: Path) -> tuple[Path, Path, Path]:
    trace = tmp_path / "trace.jsonl"
    manifest = tmp_path / "manifest.json"
    events = tmp_path / "events.jsonl"
    _write_jsonl(trace, _rows())
    manifest.write_text(json.dumps(_manifest(), sort_keys=True), encoding="utf-8")
    _write_jsonl(events, _events())
    return trace, manifest, events


def _registered() -> RegisteredTraceBinding:
    return RegisteredTraceBinding(
        scenario_id="longdoc",
        point_id="longdoc-medium",
        block_tokens=4,
        request_ids_by_window=(("score", ("r1", "r2")),),
        window_roles=(("score", "score"),),
        trace_content_digest=canonical_json_rows_digest(_rows()),
        manifest_content_digest=canonical_digest(_manifest()),
        event_content_digest=canonical_json_rows_digest(_events()),
    )


def _profile() -> NativeRunProfile:
    return NativeRunProfile(
        model_artifact_digest="a" * 64,
        saver_build_digest="b" * 64,
        vllm_build_digest="c" * 64,
        resolved_server_config_digest="d" * 64,
        resolved_kv_cache_config_digest="e" * 64,
        runtime_environment_digest="f" * 64,
        ssd_filesystem_digest="1" * 64,
        client_contract_digest="2" * 64,
        vllm_version="0.23.0",
        request_rate=4.0,
        gpu_blocks=160,
        cpu_bytes=1024,
        ssd_bytes=2048,
        block_tokens=4,
        max_model_len=2048,
        max_concurrency=16,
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


def _snapshot(tmp_path: Path, *, arm_id: str = "regret2_two"):
    trace, manifest, events = _files(tmp_path)
    return build_native_input_snapshot(
        registered_trace=_registered(),
        arm_id=arm_id,
        run_profile=_profile(),
        trace_path=trace,
        manifest_path=manifest,
        event_path=events,
        tokenizer=_Tokenizer(),
    )


def _write_result(path: Path, result: dict[str, object]) -> None:
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sealed_result(
    output_dir: Path,
    binding,
    *,
    include_probe: bool = True,
    include_isolation: bool = True,
) -> tuple[Path, dict[str, object], str]:
    output_dir.mkdir()
    events = output_dir / "events"
    nested_events = events / "worker"
    nested_events.mkdir(parents=True)
    _write_jsonl(
        events / "native.scheduler.p1.jsonl",
        [{"event": "store", "sequence": 1}],
    )
    _write_jsonl(
        nested_events / "native.connector.p2.jsonl",
        [{"event": "load", "sequence": 2}],
    )
    _write_jsonl(
        output_dir / "requests.jsonl",
        [{"request_id": "r1", "success": True, "cached_tokens": 0}],
    )
    (output_dir / "server.log").write_bytes(b"server started\nserver stopped\n")
    if include_probe:
        (output_dir / "output-probe.json").write_text(
            '{"matches":true}\n', encoding="utf-8"
        )
    if include_isolation:
        (output_dir / "output-isolation.json").write_text(
            '{"valid":true}\n', encoding="utf-8"
        )

    result_path = output_dir / "result.json"
    result: dict[str, object] = {
        "schema_version": "saver.native-run.v1",
        "evidence_binding": binding.as_dict(),
        "evidence_binding_digest": binding.digest,
        "requests": {
            "request_throughput": 12.5,
            "successful": 1,
            "failed": 0,
        },
        "saver": {"stores": 1, "loads": 1},
        "artifacts": {
            "trace": str((output_dir / "inputs" / "requests.jsonl").resolve()),
            "manifest": str((output_dir / "inputs" / "manifest.json").resolve()),
            "requests": str((output_dir / "requests.jsonl").resolve()),
            "events": str(events.resolve()),
            "server_log": str((output_dir / "server.log").resolve()),
            "result": str(result_path.resolve()),
            "output_probe": (
                str((output_dir / "output-probe.json").resolve())
                if include_probe
                else None
            ),
            "output_isolation": (
                str((output_dir / "output-isolation.json").resolve())
                if include_isolation
                else None
            ),
        },
    }
    seal = build_native_result_content_seal(result, result_path=result_path)
    result[NATIVE_RESULT_CONTENT_SEAL_FIELD] = seal.as_dict()
    result[NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD] = seal.digest
    _write_result(result_path, result)
    return result_path, result, seal.digest


def test_snapshot_uses_file_contents_not_paths(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = _snapshot(first_dir)
    second = _snapshot(second_dir)

    assert first.binding == second.binding
    assert first.binding.digest == second.binding.digest
    assert first.binding.tokenized_identity_digest == first.tokenized_identity.digest


def test_snapshot_executes_bytes_read_before_files_change(tmp_path: Path) -> None:
    trace, manifest, events = _files(tmp_path)
    snapshot = build_native_input_snapshot(
        registered_trace=_registered(),
        arm_id="regret2_two",
        run_profile=_profile(),
        trace_path=trace,
        manifest_path=manifest,
        event_path=events,
        tokenizer=_Tokenizer(),
    )
    changed = _rows()
    changed[1]["eligible_reuse_tokens"] = 0
    _write_jsonl(trace, changed)

    execution_rows, execution_manifest = snapshot.execution_inputs()
    assert execution_rows == _rows()
    assert execution_manifest == _manifest()
    assert snapshot.event_count == len(_events())
    with pytest.raises(ValueError, match="code-regenerated point"):
        build_native_input_snapshot(
            registered_trace=_registered(),
            arm_id="regret2_two",
            run_profile=_profile(),
            trace_path=trace,
            manifest_path=manifest,
            event_path=events,
            tokenizer=_Tokenizer(),
        )


def test_manifest_event_or_registered_identity_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    trace, manifest, events = _files(tmp_path)
    manifest.write_text(
        json.dumps({**_manifest(), "point_id": "other"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="manifest differs"):
        build_native_input_snapshot(
            registered_trace=_registered(),
            arm_id="lru",
            run_profile=_profile(),
            trace_path=trace,
            manifest_path=manifest,
            event_path=events,
            tokenizer=_Tokenizer(),
        )

    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    changed_events = _events()
    changed_events[0]["event_id"] = "tampered"
    _write_jsonl(events, changed_events)
    with pytest.raises(ValueError, match="events differ"):
        build_native_input_snapshot(
            registered_trace=_registered(),
            arm_id="lru",
            run_profile=_profile(),
            trace_path=trace,
            manifest_path=manifest,
            event_path=events,
            tokenizer=_Tokenizer(),
        )


def test_arm_and_typed_profile_are_part_of_binding(tmp_path: Path) -> None:
    lru_dir = tmp_path / "lru"
    three_dir = tmp_path / "three"
    lru_dir.mkdir()
    three_dir.mkdir()
    lru = _snapshot(lru_dir, arm_id="lru")
    three = _snapshot(three_dir, arm_id="regret2_three")

    assert lru.binding.arm_digest != three.binding.arm_digest
    assert lru.binding.run_profile_digest == three.binding.run_profile_digest

    invalid = {**_profile().__dict__, "server_arguments": ("--trust-remote-code",)}
    with pytest.raises(ValueError, match="free-form"):
        NativeRunProfile(**invalid).validate()

    no_last_copy = {
        **_profile().__dict__,
        "ssd_last_copy_admission": False,
    }
    with pytest.raises(ValueError, match="last-copy"):
        NativeRunProfile(**no_last_copy).validate()

    wrong_vllm = {**_profile().__dict__, "vllm_version": "0.22.0"}
    with pytest.raises(ValueError, match="vLLM 0.23.0"):
        NativeRunProfile(**wrong_vllm).validate()

    with pytest.raises(ValueError, match="unknown benchmark arm"):
        build_native_input_snapshot(
            registered_trace=_registered(),
            arm_id="custom-three",
            run_profile=_profile(),
            trace_path=three_dir / "trace.jsonl",
            manifest_path=three_dir / "manifest.json",
            event_path=three_dir / "events.jsonl",
            tokenizer=_Tokenizer(),
        )


def test_resumed_result_requires_exact_binding_and_sealed_contents(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, seal_digest = _sealed_result(tmp_path / "output", expected)

    validate_resumed_evidence(
        expected,
        result,
        result_path=result_path,
        expected_content_seal_digest=seal_digest,
    )

    result["evidence_binding"] = {
        **expected.as_dict(),
        "point_id": "longdoc-other",
    }
    _write_result(result_path, result)
    with pytest.raises(ValueError, match="point_id"):
        validate_resumed_evidence(expected, result, result_path=result_path)


def test_copying_old_binding_and_seal_to_forged_metrics_fails(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(tmp_path / "output", expected)
    forged = copy.deepcopy(result)
    forged["requests"]["request_throughput"] = 9_999.0
    forged["saver"]["loads"] = 9_999
    _write_result(result_path, forged)

    with pytest.raises(ValueError, match="result_payload_digest"):
        validate_resumed_evidence(expected, forged, result_path=result_path)


@pytest.mark.parametrize(
    "relative_path",
    [
        "requests.jsonl",
        "events/native.scheduler.p1.jsonl",
        "events/worker/native.connector.p2.jsonl",
        "output-probe.json",
        "output-isolation.json",
        "server.log",
    ],
)
def test_modifying_any_native_result_artifact_fails_closed(
    tmp_path: Path,
    relative_path: str,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(tmp_path / "output", expected)
    artifact = result_path.parent / relative_path
    artifact.write_bytes(artifact.read_bytes() + b"tampered\n")

    with pytest.raises(ValueError, match="artifact_tree_digest"):
        validate_resumed_evidence(expected, result, result_path=result_path)


def test_absent_optional_probe_and_isolation_are_valid(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(
        tmp_path / "output",
        expected,
        include_probe=False,
        include_isolation=False,
    )

    validate_resumed_evidence(expected, result, result_path=result_path)


@pytest.mark.parametrize("operation", ["add", "delete"])
def test_event_tree_addition_or_deletion_fails_closed(
    tmp_path: Path,
    operation: str,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(tmp_path / "output", expected)
    events = result_path.parent / "events"
    if operation == "add":
        (events / "forged.jsonl").write_text("{}\n", encoding="utf-8")
    else:
        (events / "native.scheduler.p1.jsonl").unlink()

    with pytest.raises(ValueError, match="artifact_tree_digest|artifact_file_count"):
        validate_resumed_evidence(expected, result, result_path=result_path)


def test_missing_or_extra_result_artifact_fails_closed(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding

    missing_path, missing_result, _ = _sealed_result(tmp_path / "missing", expected)
    (missing_path.parent / "server.log").unlink()
    with pytest.raises(ValueError, match="missing.*server.log"):
        validate_resumed_evidence(
            expected,
            missing_result,
            result_path=missing_path,
        )

    extra_path, extra_result, _ = _sealed_result(tmp_path / "extra", expected)
    (extra_path.parent / "invented-artifact.bin").write_bytes(b"invented")
    with pytest.raises(
        ValueError,
        match="artifact_tree_digest|artifact_file_count|top_level_artifacts",
    ):
        validate_resumed_evidence(
            expected,
            extra_result,
            result_path=extra_path,
        )


def test_result_artifact_symlink_is_rejected(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(tmp_path / "output", expected)
    event = result_path.parent / "events" / "native.scheduler.p1.jsonl"
    target = tmp_path / "outside.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    event.unlink()
    event.symlink_to(target)

    with pytest.raises(ValueError, match="symlinks are forbidden"):
        validate_resumed_evidence(expected, result, result_path=result_path)


def test_artifact_mutation_during_scan_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, _ = _sealed_result(tmp_path / "output", expected)
    target = result_path.parent / "events" / "native.scheduler.p1.jsonl"
    original_read = evidence_binding_module.os.read
    mutated = False

    def racing_read(descriptor: int, size: int) -> bytes:
        nonlocal mutated
        chunk = original_read(descriptor, size)
        descriptor_path = Path(f"/proc/self/fd/{descriptor}")
        if (
            not mutated
            and descriptor_path.exists()
            and descriptor_path.resolve() == target
        ):
            mutated = True
            target.write_bytes(target.read_bytes() + b'{"race":true}\n')
        return chunk

    monkeypatch.setattr(evidence_binding_module.os, "read", racing_read)
    with pytest.raises(RuntimeError, match="changed while hashing"):
        validate_resumed_evidence(expected, result, result_path=result_path)
    assert mutated is True


def test_content_seal_digest_tampering_and_external_pin_fail(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    result_path, result, seal_digest = _sealed_result(tmp_path / "output", expected)

    with pytest.raises(ValueError, match="external record"):
        validate_resumed_evidence(
            expected,
            result,
            result_path=result_path,
            expected_content_seal_digest="0" * 64,
        )

    result[NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD] = "0" * 64
    _write_result(result_path, result)
    with pytest.raises(ValueError, match="content seal digest mismatch"):
        validate_resumed_evidence(
            expected,
            result,
            result_path=result_path,
            expected_content_seal_digest=seal_digest,
        )


def test_sealed_result_directory_can_be_relocated_without_rewriting_paths(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    original_path, original_result, seal_digest = _sealed_result(
        tmp_path / "original", expected
    )
    relocated = tmp_path / "relocated"
    shutil.copytree(original_path.parent, relocated)
    relocated_path = relocated / "result.json"
    relocated_result = json.loads(relocated_path.read_text(encoding="utf-8"))

    assert relocated_result["artifacts"] == original_result["artifacts"]
    validate_resumed_evidence(
        expected,
        relocated_result,
        result_path=relocated_path,
        expected_content_seal_digest=seal_digest,
    )


def test_resumed_validation_without_artifact_path_fails_closed(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    expected = _snapshot(inputs).binding
    _, result, _ = _sealed_result(tmp_path / "output", expected)

    with pytest.raises(ValueError, match="requires result_path"):
        validate_resumed_evidence(expected, result)


def test_missing_input_is_rejected_before_identity_construction(tmp_path: Path) -> None:
    trace, manifest, _ = _files(tmp_path)
    with pytest.raises(ValueError, match="not a file"):
        build_native_input_snapshot(
            registered_trace=_registered(),
            arm_id="lru",
            run_profile=_profile(),
            trace_path=trace,
            manifest_path=manifest,
            event_path=tmp_path / "missing.jsonl",
            tokenizer=_Tokenizer(),
        )


def test_model_artifact_digest_is_path_independent_and_content_exact(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for root in (first, second):
        (root / "config.json").write_text('{"model":"tiny"}', encoding="utf-8")
        (root / "weights.bin").write_bytes(b"weights")

    digest = model_artifact_digest(first)
    assert digest == model_artifact_digest(second)
    (second / "weights.bin").write_bytes(b"WeightS")
    assert digest != model_artifact_digest(second)


def test_model_artifact_digest_rejects_directory_symlinks(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    target_a = tmp_path / "target-a"
    target_b = tmp_path / "target-b"
    for path in (first, second, target_a, target_b):
        path.mkdir()
    (first / "config.json").write_text("same", encoding="utf-8")
    (second / "config.json").write_text("same", encoding="utf-8")
    (target_a / "weights.bin").write_bytes(b"AAAA")
    (target_b / "weights.bin").write_bytes(b"BBBB")
    (first / "shards").symlink_to(target_a, target_is_directory=True)
    (second / "shards").symlink_to(target_b, target_is_directory=True)

    with pytest.raises(ValueError, match="directory symlinks are forbidden"):
        model_artifact_digest(first)
    with pytest.raises(ValueError, match="directory symlinks are forbidden"):
        model_artifact_digest(second)


def test_model_artifact_digest_binds_file_entry_type(tmp_path: Path) -> None:
    regular = tmp_path / "regular"
    linked = tmp_path / "linked"
    target = tmp_path / "target.bin"
    regular.mkdir()
    linked.mkdir()
    target.write_bytes(b"same-content")
    (regular / "weights.bin").write_bytes(b"same-content")
    (linked / "weights.bin").symlink_to(target)

    assert model_artifact_digest(regular) != model_artifact_digest(linked)
