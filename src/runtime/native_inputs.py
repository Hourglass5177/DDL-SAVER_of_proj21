"""Load and compare registered native benchmark inputs directly."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .native_profile import NativeRunProfile
from .workload_identity import (
    TokenizedTraceMeasurement,
    TokenizerLike,
    measure_tokenized_trace,
)

REGISTERED_WORKLOAD_SCHEMA_VERSION = "saver.registered-native-workload.v1"


def _json_document(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{label} must contain one JSON object")
    return value


def _json_lines(payload: bytes, *, label: str) -> list[dict[str, Any]]:
    try:
        values = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSONL") from exc
    if not values or any(not isinstance(value, dict) for value in values):
        raise TypeError(f"{label} must contain JSON objects")
    return values


@dataclass(frozen=True)
class RegisteredWorkload:
    scenario_id: str
    point_id: str
    block_tokens: int
    request_ids_by_window: tuple[tuple[str, tuple[str, ...]], ...]
    window_roles: tuple[tuple[str, str], ...]
    rows: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    schema_version: str = REGISTERED_WORKLOAD_SCHEMA_VERSION

    def validate(self) -> None:
        if (
            self.schema_version != REGISTERED_WORKLOAD_SCHEMA_VERSION
            or not self.scenario_id
            or not self.point_id
            or type(self.block_tokens) is not int
            or self.block_tokens <= 0
            or not self.rows
            or not self.events
        ):
            raise ValueError("registered native workload is incomplete")
        request_ids = tuple(str(row.get("request_id") or "") for row in self.rows)
        declared = tuple(
            request_id
            for _, window_request_ids in self.request_ids_by_window
            for request_id in window_request_ids
        )
        if request_ids != declared or len(request_ids) != len(set(request_ids)):
            raise ValueError("registered native workload request order disagrees")
        if tuple(window for window, _ in self.request_ids_by_window) != tuple(
            window for window, _ in self.window_roles
        ):
            raise ValueError("registered native workload windows disagree")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "point_id": self.point_id,
            "block_tokens": self.block_tokens,
            "request_ids_by_window": {
                window: list(request_ids)
                for window, request_ids in self.request_ids_by_window
            },
            "window_roles": dict(self.window_roles),
        }


@dataclass(frozen=True)
class NativeInputFiles:
    trace_bytes: bytes
    manifest_bytes: bytes
    event_bytes: bytes

    def rows(self) -> list[dict[str, Any]]:
        return _json_lines(self.trace_bytes, label="native trace")

    def manifest(self) -> dict[str, Any]:
        return _json_document(self.manifest_bytes, label="native manifest")

    def events(self) -> list[dict[str, Any]]:
        return _json_lines(self.event_bytes, label="native events")


def read_native_input_files(
    *, trace_path: Path, manifest_path: Path, event_path: Path
) -> NativeInputFiles:
    return NativeInputFiles(
        trace_bytes=trace_path.read_bytes(),
        manifest_bytes=manifest_path.read_bytes(),
        event_bytes=event_path.read_bytes(),
    )


@dataclass(frozen=True)
class NativeInputSnapshot:
    trace_bytes: bytes
    manifest_bytes: bytes
    event_bytes: bytes
    rows: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    measurement: TokenizedTraceMeasurement
    scenario_id: str
    point_id: str
    arm_id: str

    @property
    def event_count(self) -> int:
        return len(self.events)

    def execution_inputs(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return list(self.rows), dict(self.manifest)


def build_native_input_snapshot(
    *,
    input_files: NativeInputFiles,
    registered_workload: RegisteredWorkload,
    arm_id: str,
    run_profile: NativeRunProfile,
    tokenizer: TokenizerLike,
) -> NativeInputSnapshot:
    """Compare loaded inputs with regenerated objects before execution."""

    registered_workload.validate()
    run_profile.validate()
    rows = input_files.rows()
    manifest = input_files.manifest()
    events = input_files.events()
    if rows != list(registered_workload.rows):
        raise ValueError("native trace differs from the registered workload")
    if manifest != registered_workload.manifest:
        raise ValueError("native manifest differs from the registered workload")
    if events != list(registered_workload.events):
        raise ValueError("native events differ from the registered workload")
    business = manifest.get("business_workload")
    if (
        manifest.get("point_id") != registered_workload.point_id
        or not isinstance(business, Mapping)
        or business.get("catalog_id") != registered_workload.scenario_id
        or registered_workload.block_tokens != run_profile.block_tokens
    ):
        raise ValueError("native inputs disagree with the selected workload point")
    measurement = measure_tokenized_trace(
        rows,
        tokenizer,
        block_tokens=registered_workload.block_tokens,
        add_special_tokens=run_profile.add_special_tokens,
        request_ids_by_window=dict(registered_workload.request_ids_by_window),
        window_roles=dict(registered_workload.window_roles),
        model_cache_domains=run_profile.cache_domains(),
    )
    return NativeInputSnapshot(
        trace_bytes=input_files.trace_bytes,
        manifest_bytes=input_files.manifest_bytes,
        event_bytes=input_files.event_bytes,
        rows=tuple(rows),
        manifest=manifest,
        events=tuple(events),
        measurement=measurement,
        scenario_id=registered_workload.scenario_id,
        point_id=registered_workload.point_id,
        arm_id=arm_id,
    )


__all__ = [
    "REGISTERED_WORKLOAD_SCHEMA_VERSION",
    "NativeInputFiles",
    "NativeInputSnapshot",
    "RegisteredWorkload",
    "build_native_input_snapshot",
    "read_native_input_files",
]
