"""Versioned, standard-library-only contracts for offline policy replay.

The validators intentionally fail closed.  In particular, access-stream
records cannot carry future/oracle fields and policy replay never consumes an
oracle sidecar implicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


ACCESS_STREAM_SCHEMA_VERSION = "saver.policy-access-stream.v1"
ORACLE_LABELS_SCHEMA_VERSION = "saver.policy-oracle-labels.v1"
DECISION_TRACE_SCHEMA_VERSION = "saver.policy-decision-trace.v1"
COST_PROFILE_SCHEMA_VERSION = "saver.policy-cost-profile.v1"
PHYSICAL_RECONCILIATION_SCHEMA_VERSION = "saver.policy-physical-reconciliation.v1"


class ContractError(ValueError):
    """Raised when an offline artifact is incomplete, ambiguous, or unsafe."""


def canonical_json_bytes(value: Any) -> bytes:
    """Encode one JSON value deterministically for identities and artifacts."""
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(dict(row)) for row in rows)


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    """Write canonical JSON and return the SHA256 of the emitted bytes."""
    payload = canonical_json_bytes(dict(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write canonical JSONL and return the SHA256 of the emitted bytes."""
    payload = jsonl_bytes(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"unable to load JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"JSON artifact must be an object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError(f"unable to load JSONL artifact {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ContractError(f"JSONL row must be an object at {path}:{line_number}")
        rows.append(row)
    return rows


def _require_object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _require_string(value: Any, label: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value):
        raise ContractError(f"{label} must be a{' non-empty' if nonempty else ''} string")
    return value


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{label} must be an integer >= {minimum}")
    return value


def _require_number_or_none(value: Any, label: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a number or null")
    return value


def _require_schema(value: Mapping[str, Any], expected: str, label: str) -> None:
    if value.get("schema_version") != expected:
        raise ContractError(f"{label} schema_version must be {expected}")


def _assert_exact_keys(
    value: Mapping[str, Any], *, required: set[str], allowed: set[str], label: str
) -> None:
    missing = required - set(value)
    extra = set(value) - allowed
    if missing:
        raise ContractError(f"{label} misses required fields: {sorted(missing)}")
    if extra:
        raise ContractError(f"{label} has unsupported fields: {sorted(extra)}")


# This exposes JSON-Schema-shaped metadata without adding a runtime dependency.
# Custom validators below enforce cross-field invariants that JSON Schema alone
# cannot express (hashes, ordering, and oracle isolation).
JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    ACCESS_STREAM_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "event_seq",
            "request_id",
            "arrival_offset_us",
            "logical_content_id",
            "token_start",
            "token_count",
            "expected_group_indices",
            "logical_bytes",
            "access_kind",
            "metadata",
        ],
        "additionalProperties": False,
    },
    ORACLE_LABELS_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "event_seq",
            "logical_content_id",
            "next_use_event_seq",
            "next_use_distance",
            "future_use_count",
        ],
        "additionalProperties": False,
    },
    DECISION_TRACE_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "decision_seq",
            "event_seq",
            "policy_id",
            "replay_mode",
            "required_free_bytes",
            "resident_set_hash",
            "eligible_candidate_count",
            "candidate_window_ids",
            "candidate_rows",
            "candidate_window_hash",
            "candidate_window_truncated",
            "selected_logical_ids",
            "candidate_scores",
            "reason",
            "fallback_reason",
            "policy_state_digest",
            "decision_cpu_ns",
        ],
        "additionalProperties": False,
    },
    COST_PROFILE_SCHEMA_VERSION: {
        "type": "object",
        "required": ["schema_version", "identity", "actions"],
        "additionalProperties": False,
    },
    PHYSICAL_RECONCILIATION_SCHEMA_VERSION: {
        "type": "object",
        "required": ["schema_version", "identity", "records", "summary"],
        "additionalProperties": False,
    },
}


_ACCESS_REQUIRED = set(JSON_SCHEMAS[ACCESS_STREAM_SCHEMA_VERSION]["required"])
_ACCESS_ALLOWED = set(_ACCESS_REQUIRED)
_ORACLE_REQUIRED = set(JSON_SCHEMAS[ORACLE_LABELS_SCHEMA_VERSION]["required"])
_ORACLE_ALLOWED = set(_ORACLE_REQUIRED)
_DECISION_REQUIRED = set(JSON_SCHEMAS[DECISION_TRACE_SCHEMA_VERSION]["required"])
_DECISION_ALLOWED = set(_DECISION_REQUIRED)

# Any occurrence of these keys in an online-access record is a future-data leak.
_ORACLE_FIELD_NAMES = frozenset(
    {
        "next_use_event_seq",
        "next_use_distance",
        "future_use_count",
        "future_fanout",
        "reuse_before_eviction",
        "belady_victim",
        "belady_rank",
        "oracle_regret",
        "avoidable_recompute_us",
    }
)


def _assert_no_oracle_fields(value: Any, label: str) -> None:
    if isinstance(value, Mapping):
        leaked = _ORACLE_FIELD_NAMES & set(value)
        if leaked:
            raise ContractError(f"{label} leaks oracle fields: {sorted(leaked)}")
        for field, child in value.items():
            _assert_no_oracle_fields(child, f"{label}.{field}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_oracle_fields(child, f"{label}[{index}]")


def validate_access_event(row: Mapping[str, Any]) -> None:
    row = _require_object(row, "access event")
    _assert_exact_keys(row, required=_ACCESS_REQUIRED, allowed=_ACCESS_ALLOWED, label="access event")
    _require_schema(row, ACCESS_STREAM_SCHEMA_VERSION, "access event")
    _require_int(row["event_seq"], "access event event_seq", minimum=0)
    _require_string(row["request_id"], "access event request_id")
    _require_int(row["arrival_offset_us"], "access event arrival_offset_us", minimum=0)
    _require_string(row["logical_content_id"], "access event logical_content_id")
    _require_int(row["token_start"], "access event token_start", minimum=0)
    _require_int(row["token_count"], "access event token_count", minimum=1)
    groups = row["expected_group_indices"]
    if not isinstance(groups, list) or not groups:
        raise ContractError("access event expected_group_indices must be a non-empty list")
    normalized_groups = [_require_int(value, "access event group index", minimum=0) for value in groups]
    if normalized_groups != sorted(set(normalized_groups)):
        raise ContractError("access event group indices must be unique and ascending")
    _require_int(row["logical_bytes"], "access event logical_bytes", minimum=1)
    if row["access_kind"] != "request_logical_block":
        raise ContractError("access event access_kind must be request_logical_block")
    metadata = _require_object(row["metadata"], "access event metadata")
    _assert_no_oracle_fields(metadata, "access event metadata")


def validate_access_stream(rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]) -> None:
    manifest = _require_object(manifest, "access stream manifest")
    _require_schema(manifest, ACCESS_STREAM_SCHEMA_VERSION, "access stream manifest")
    required = {
        "schema_version",
        "trace_identity",
        "geometry",
        "event_count",
        "access_stream_sha256",
    }
    _assert_exact_keys(
        manifest,
        required=required,
        allowed=required | {"generator", "input_manifest_sha256"},
        label="access stream manifest",
    )
    trace_identity = _require_object(manifest["trace_identity"], "trace_identity")
    for field in (
        "trace_sha256",
        "trace_schema_version",
        "tokenizer",
        "request_count",
        "request_order_sha256",
        "arrival_identity_sha256",
    ):
        if field not in trace_identity:
            raise ContractError(f"trace_identity misses {field}")
    _require_string(trace_identity["trace_sha256"], "trace_identity trace_sha256")
    _require_string(trace_identity["trace_schema_version"], "trace_identity trace_schema_version")
    _require_object(trace_identity["tokenizer"], "trace_identity tokenizer")
    _require_int(trace_identity["request_count"], "trace_identity request_count", minimum=0)
    _require_string(
        trace_identity["request_order_sha256"],
        "trace_identity request_order_sha256",
    )
    _require_string(
        trace_identity["arrival_identity_sha256"],
        "trace_identity arrival_identity_sha256",
    )
    geometry = _require_object(manifest["geometry"], "geometry")
    geometry_fields = {
        "model",
        "revision",
        "tokenizer",
        "logical_content_id_algorithm",
        "native_hash_algorithm",
        "namespace_identity",
        "block_tokens",
        "kv_group_count",
        "row_bytes",
        "logical_block_bytes",
        "source",
    }
    if set(geometry) != geometry_fields:
        raise ContractError("geometry identity has invalid or missing fields")
    for field in (
        "model",
        "revision",
        "logical_content_id_algorithm",
        "native_hash_algorithm",
        "namespace_identity",
        "source",
    ):
        _require_string(geometry[field], f"geometry {field}")
    _require_object(geometry["tokenizer"], "geometry tokenizer")
    for field in ("block_tokens", "logical_block_bytes", "kv_group_count", "row_bytes"):
        _require_int(geometry.get(field), f"geometry {field}", minimum=1)
    if geometry["logical_content_id_algorithm"] != "saver.policy-content-chain-sha256.v1":
        raise ContractError("geometry logical_content_id_algorithm is unsupported")
    if geometry["logical_block_bytes"] != geometry["row_bytes"] * geometry["kv_group_count"]:
        raise ContractError("logical_block_bytes must equal row_bytes times kv_group_count")
    if geometry["tokenizer"] != trace_identity["tokenizer"]:
        raise ContractError("geometry tokenizer must equal frozen trace tokenizer")
    _require_int(manifest["event_count"], "access stream event_count", minimum=0)
    if int(manifest["event_count"]) != len(rows):
        raise ContractError("access stream event_count does not match rows")
    payload = jsonl_bytes(rows)
    if manifest["access_stream_sha256"] != sha256_bytes(payload):
        raise ContractError("access stream SHA256 does not match rows")
    last_seq = -1
    last_arrival = -1
    seen_request_ids: set[str] = set()
    request_order: list[str] = []
    arrival_identity: list[dict[str, Any]] = []
    expected_token_start: dict[str, int] = {}
    request_arrivals: dict[str, int] = {}
    closed_request_ids: set[str] = set()
    current_request_id: str | None = None
    for row in rows:
        validate_access_event(row)
        if row["token_count"] != geometry["block_tokens"]:
            raise ContractError(
                "access event token_count differs from frozen geometry"
            )
        if row["token_start"] % geometry["block_tokens"]:
            raise ContractError(
                "access event token_start is not block aligned"
            )
        if row["expected_group_indices"] != list(
            range(geometry["kv_group_count"])
        ):
            raise ContractError(
                "access event KV groups differ from frozen geometry"
            )
        if row["logical_bytes"] != geometry["logical_block_bytes"]:
            raise ContractError(
                "access event logical_bytes differs from frozen geometry"
            )
        seq = int(row["event_seq"])
        arrival = int(row["arrival_offset_us"])
        if seq != last_seq + 1:
            raise ContractError("access event_seq must be contiguous from zero")
        if arrival < last_arrival:
            raise ContractError("access stream arrival offsets must be monotonic")
        last_seq = seq
        last_arrival = arrival
        request_id = str(row["request_id"])
        if request_id != current_request_id:
            if request_id in closed_request_ids:
                raise ContractError(
                    "access stream request rows must be contiguous"
                )
            if current_request_id is not None:
                closed_request_ids.add(current_request_id)
            current_request_id = request_id
        if request_id not in seen_request_ids:
            seen_request_ids.add(request_id)
            request_order.append(request_id)
            expected_token_start[request_id] = 0
            request_arrivals[request_id] = arrival
            arrival_identity.append(
                {
                    "request_id": request_id,
                    "arrival_offset_us": arrival,
                }
            )
        if arrival != request_arrivals[request_id]:
            raise ContractError(
                "access stream request arrival must be constant"
            )
        if row["token_start"] != expected_token_start[request_id]:
            raise ContractError(
                "access stream request token positions must start at zero "
                "and be contiguous"
            )
        expected_token_start[request_id] += geometry["block_tokens"]
    if len(request_order) != trace_identity["request_count"]:
        raise ContractError(
            "access stream request count differs from frozen trace identity"
        )
    if sha256_json(request_order) != trace_identity["request_order_sha256"]:
        raise ContractError("access stream request order SHA256 is invalid")
    if (
        sha256_json(arrival_identity)
        != trace_identity["arrival_identity_sha256"]
    ):
        raise ContractError("access stream arrival identity SHA256 is invalid")


def validate_oracle_label(row: Mapping[str, Any]) -> None:
    row = _require_object(row, "oracle label")
    _assert_exact_keys(row, required=_ORACLE_REQUIRED, allowed=_ORACLE_ALLOWED, label="oracle label")
    _require_schema(row, ORACLE_LABELS_SCHEMA_VERSION, "oracle label")
    _require_int(row["event_seq"], "oracle event_seq", minimum=0)
    _require_string(row["logical_content_id"], "oracle logical_content_id")
    for field in ("next_use_event_seq", "next_use_distance"):
        value = row[field]
        if value is not None:
            _require_int(value, f"oracle {field}", minimum=1)
    if (row["next_use_event_seq"] is None) != (row["next_use_distance"] is None):
        raise ContractError("oracle next-use fields must both be null or both be present")
    _require_int(row["future_use_count"], "oracle future_use_count", minimum=0)


def validate_oracle_sidecar(
    rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any], *, access_rows: Sequence[Mapping[str, Any]] | None = None
) -> None:
    manifest = _require_object(manifest, "oracle manifest")
    _require_schema(manifest, ORACLE_LABELS_SCHEMA_VERSION, "oracle manifest")
    required = {"schema_version", "access_stream_sha256", "label_count", "oracle_sha256"}
    _assert_exact_keys(manifest, required=required, allowed=required, label="oracle manifest")
    _require_int(manifest["label_count"], "oracle label_count", minimum=0)
    if int(manifest["label_count"]) != len(rows):
        raise ContractError("oracle label_count does not match rows")
    if manifest["oracle_sha256"] != sha256_bytes(jsonl_bytes(rows)):
        raise ContractError("oracle SHA256 does not match rows")
    seen: set[int] = set()
    for row in rows:
        validate_oracle_label(row)
        sequence = int(row["event_seq"])
        if sequence in seen:
            raise ContractError("oracle has duplicate event_seq")
        seen.add(sequence)
    if access_rows is not None:
        if len(access_rows) != len(rows):
            raise ContractError("oracle/access stream lengths differ")
        if manifest["access_stream_sha256"] != sha256_bytes(jsonl_bytes(access_rows)):
            raise ContractError("oracle manifest does not identify supplied access stream")
        for access, oracle in zip(access_rows, rows, strict=True):
            if (
                access["event_seq"] != oracle["event_seq"]
                or access["logical_content_id"] != oracle["logical_content_id"]
            ):
                raise ContractError("oracle row does not match access stream identity")
        expected_labels: list[dict[str, int | None]] = []
        next_use_by_content: dict[str, int] = {}
        future_count_by_content: dict[str, int] = {}
        for access in reversed(access_rows):
            content_id = str(access["logical_content_id"])
            event_seq = int(access["event_seq"])
            next_use_event_seq = next_use_by_content.get(content_id)
            expected_labels.append(
                {
                    "next_use_event_seq": next_use_event_seq,
                    "next_use_distance": (
                        next_use_event_seq - event_seq
                        if next_use_event_seq is not None
                        else None
                    ),
                    "future_use_count": future_count_by_content.get(
                        content_id,
                        0,
                    ),
                }
            )
            next_use_by_content[content_id] = event_seq
            future_count_by_content[content_id] = (
                future_count_by_content.get(content_id, 0) + 1
            )
        for oracle, expected in zip(
            rows,
            reversed(expected_labels),
            strict=True,
        ):
            if any(oracle[field] != value for field, value in expected.items()):
                raise ContractError(
                    "oracle future labels do not match the access stream"
                )


def validate_decision_trace(rows: Sequence[Mapping[str, Any]]) -> None:
    last_sequence = -1
    last_event_seq = -1
    frozen_policy_id: str | None = None
    frozen_replay_mode: str | None = None
    for row in rows:
        row = _require_object(row, "decision trace row")
        _assert_exact_keys(row, required=_DECISION_REQUIRED, allowed=_DECISION_ALLOWED, label="decision trace row")
        _require_schema(row, DECISION_TRACE_SCHEMA_VERSION, "decision trace row")
        sequence = _require_int(row["decision_seq"], "decision_seq", minimum=0)
        if sequence != last_sequence + 1:
            raise ContractError("decision_seq must be contiguous from zero")
        last_sequence = sequence
        event_seq = _require_int(
            row["event_seq"],
            "decision event_seq",
            minimum=0,
        )
        if event_seq <= last_event_seq:
            raise ContractError("decision event_seq must be strictly increasing")
        last_event_seq = event_seq
        policy_id = _require_string(row["policy_id"], "decision policy_id")
        if row["replay_mode"] not in {"logical_full_resident", "logical_production_bounded", "reference_snapshot"}:
            raise ContractError("decision replay_mode is unsupported")
        if frozen_policy_id is None:
            frozen_policy_id = policy_id
            frozen_replay_mode = str(row["replay_mode"])
        elif (
            policy_id != frozen_policy_id
            or row["replay_mode"] != frozen_replay_mode
        ):
            raise ContractError(
                "decision trace cannot mix policy IDs or replay modes"
            )
        _require_int(row["required_free_bytes"], "decision required_free_bytes", minimum=1)
        _require_string(row["resident_set_hash"], "decision resident_set_hash")
        eligible_candidate_count = _require_int(
            row["eligible_candidate_count"],
            "decision eligible_candidate_count",
            minimum=0,
        )
        ids = row["candidate_window_ids"]
        candidate_rows = row["candidate_rows"]
        selected = row["selected_logical_ids"]
        if (
            not isinstance(ids, list)
            or not isinstance(candidate_rows, list)
            or not isinstance(selected, list)
        ):
            raise ContractError(
                "decision candidate rows/IDs and selected IDs must be lists"
            )
        if len(ids) != len(set(ids)) or len(selected) != len(set(selected)):
            raise ContractError("decision IDs must be unique")
        expected_candidate_fields = {
            "logical_content_id",
            "logical_bytes",
            "token_count",
            "expected_group_indices",
            "last_access_event_seq",
            "access_count",
        }
        for candidate in candidate_rows:
            candidate = _require_object(candidate, "decision candidate")
            if set(candidate) != expected_candidate_fields:
                raise ContractError("decision candidate has invalid fields")
            _require_string(
                candidate["logical_content_id"],
                "decision candidate logical_content_id",
            )
            _require_int(
                candidate["logical_bytes"],
                "decision candidate logical_bytes",
                minimum=1,
            )
            _require_int(
                candidate["token_count"],
                "decision candidate token_count",
                minimum=1,
            )
            groups = candidate["expected_group_indices"]
            if not isinstance(groups, list) or not groups:
                raise ContractError(
                    "decision candidate groups must be a non-empty list"
                )
            normalized_groups = [
                _require_int(
                    group,
                    "decision candidate group index",
                    minimum=0,
                )
                for group in groups
            ]
            if normalized_groups != sorted(set(normalized_groups)):
                raise ContractError(
                    "decision candidate groups must be unique and ascending"
                )
            _require_int(
                candidate["last_access_event_seq"],
                "decision candidate last_access_event_seq",
                minimum=0,
            )
            if candidate["last_access_event_seq"] > row["event_seq"]:
                raise ContractError(
                    "decision candidate last access occurs after the decision"
                )
            _require_int(
                candidate["access_count"],
                "decision candidate access_count",
                minimum=1,
            )
        if [
            candidate["logical_content_id"] for candidate in candidate_rows
        ] != ids:
            raise ContractError(
                "decision candidate_rows order must match candidate_window_ids"
            )
        if not set(selected).issubset(ids):
            raise ContractError("decision selected IDs must belong to candidate window")
        if not selected:
            raise ContractError("decision must select at least one victim")
        candidate_by_id = {
            candidate["logical_content_id"]: candidate
            for candidate in candidate_rows
        }
        if (
            sum(
                candidate_by_id[content_id]["logical_bytes"]
                for content_id in selected
            )
            < row["required_free_bytes"]
        ):
            raise ContractError(
                "decision selected victims cannot free required bytes"
            )
        if row["candidate_window_hash"] != sha256_json(ids):
            raise ContractError("decision candidate_window_hash is invalid")
        if not isinstance(row["candidate_window_truncated"], bool):
            raise ContractError("decision candidate_window_truncated must be boolean")
        if eligible_candidate_count < len(ids):
            raise ContractError(
                "decision eligible candidate count is smaller than its window"
            )
        if row["candidate_window_truncated"] != (
            eligible_candidate_count > len(ids)
        ):
            raise ContractError(
                "decision candidate window truncation flag is inconsistent"
            )
        if not isinstance(row["candidate_scores"], dict):
            raise ContractError("decision candidate_scores must be an object")
        if not set(row["candidate_scores"]).issubset(ids):
            raise ContractError(
                "decision candidate_scores contain a non-candidate ID"
            )
        for content_id, score in row["candidate_scores"].items():
            _require_string(content_id, "decision score logical_content_id")
            number = _require_number_or_none(
                score,
                "decision candidate score",
            )
            if isinstance(number, float) and not math.isfinite(number):
                raise ContractError("decision candidate score must be finite")
        _require_string(row["reason"], "decision reason", nonempty=False)
        if row["fallback_reason"] is not None:
            _require_string(row["fallback_reason"], "decision fallback_reason")
        if row["policy_state_digest"] is not None:
            _require_string(row["policy_state_digest"], "decision policy_state_digest")
        _require_int(row["decision_cpu_ns"], "decision decision_cpu_ns", minimum=0)


def validate_cost_profile(profile: Mapping[str, Any]) -> None:
    profile = _require_object(profile, "cost profile")
    _require_schema(profile, COST_PROFILE_SCHEMA_VERSION, "cost profile")
    _assert_exact_keys(
        profile,
        required={"schema_version", "identity", "actions"},
        allowed={"schema_version", "identity", "actions"},
        label="cost profile",
    )
    identity = _require_object(profile["identity"], "cost profile identity")
    for field in ("commit", "model", "context", "resource"):
        if field not in identity:
            raise ContractError(f"cost profile identity misses {field}")
        if identity[field] is None:
            raise ContractError(f"cost profile identity {field} must be observed")
    actions = _require_object(profile["actions"], "cost profile actions")
    allowed_actions = {"recompute", "ssd_load", "ssd_store"}
    if set(actions) != allowed_actions:
        raise ContractError("cost profile actions must contain recompute, ssd_load, ssd_store")
    for action, summary in actions.items():
        summary = _require_object(summary, f"cost profile {action}")
        if set(summary) != {"unit", "sample_count", "p50_us", "p95_us"}:
            raise ContractError(f"cost profile {action} has invalid fields")
        if summary["unit"] != "physical_logical_block":
            raise ContractError(f"cost profile {action} unit must be physical_logical_block")
        count = _require_int(summary["sample_count"], f"cost profile {action} sample_count", minimum=0)
        p50 = _require_number_or_none(summary["p50_us"], f"cost profile {action} p50_us")
        p95 = _require_number_or_none(summary["p95_us"], f"cost profile {action} p95_us")
        if any(
            isinstance(value, float) and not math.isfinite(value)
            for value in (p50, p95)
        ):
            raise ContractError(
                f"cost profile {action} quantiles must be finite"
            )
        if count == 0 and (p50 is not None or p95 is not None):
            raise ContractError(f"cost profile {action} must use null quantiles with no samples")
        if count > 0 and (p50 is None or p95 is None):
            raise ContractError(f"cost profile {action} must report quantiles with samples")


def validate_physical_reconciliation(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "physical reconciliation")
    _require_schema(report, PHYSICAL_RECONCILIATION_SCHEMA_VERSION, "physical reconciliation")
    _assert_exact_keys(
        report,
        required={"schema_version", "identity", "records", "summary"},
        allowed={"schema_version", "identity", "records", "summary"},
        label="physical reconciliation",
    )
    identity = _require_object(
        report["identity"],
        "physical reconciliation identity",
    )
    if set(identity) != {
        "access_stream_sha256",
        "normalized_event_sha256",
        "normalized_event_count",
        "run_id",
        "git_commit",
        "git_dirty",
        "model_id",
    }:
        raise ContractError("physical reconciliation identity has invalid fields")
    _require_string(
        identity["access_stream_sha256"],
        "physical reconciliation access_stream_sha256",
    )
    _require_string(
        identity["normalized_event_sha256"],
        "physical reconciliation normalized_event_sha256",
    )
    _require_int(
        identity["normalized_event_count"],
        "physical reconciliation normalized_event_count",
        minimum=0,
    )
    for field in ("run_id", "git_commit", "model_id"):
        _require_string(
            identity[field],
            f"physical reconciliation {field}",
        )
    if identity["git_dirty"] is not False:
        raise ContractError(
            "physical reconciliation requires a clean git worktree"
        )
    records = report["records"]
    if not isinstance(records, list):
        raise ContractError("physical reconciliation records must be a list")
    expected_record_fields = {
        "request_id",
        "logical_content_id",
        "group_index",
        "token_start",
        "token_count",
        "source",
        "prepared",
        "completed",
        "job_id",
        "flight_generation",
        "physical_key",
        "status",
    }
    identities: set[tuple[str, str, int]] = set()
    for record in records:
        record = _require_object(record, "physical reconciliation record")
        if set(record) != expected_record_fields:
            raise ContractError("physical reconciliation record has invalid fields")
        request_id = _require_string(record["request_id"], "reconciliation request_id")
        content_id = _require_string(record["logical_content_id"], "reconciliation logical_content_id")
        group = _require_int(record["group_index"], "reconciliation group_index", minimum=0)
        identity = (request_id, content_id, group)
        if identity in identities:
            raise ContractError("physical reconciliation has duplicate logical group")
        identities.add(identity)
        _require_int(record["token_start"], "reconciliation token_start", minimum=0)
        _require_int(record["token_count"], "reconciliation token_count", minimum=1)
        if record["source"] not in {"cpu_primary", "ssd_promotion", None}:
            raise ContractError("reconciliation source is invalid")
        if not isinstance(record["prepared"], bool) or not isinstance(record["completed"], bool):
            raise ContractError("reconciliation prepared/completed must be boolean")
        if record["completed"] and not record["prepared"]:
            raise ContractError("GPU completion without prepared state is invalid")
        for field in ("physical_key", "status"):
            if record[field] is not None:
                _require_string(record[field], f"reconciliation {field}")
        if record["job_id"] is not None:
            _require_int(
                record["job_id"],
                "reconciliation job_id",
                minimum=0,
            )
        if record["flight_generation"] is not None:
            _require_int(
                record["flight_generation"],
                "reconciliation flight_generation",
                minimum=1,
            )
        if record["status"] == "completed":
            if (
                record["prepared"] is not True
                or record["completed"] is not True
                or record["source"] not in {"cpu_primary", "ssd_promotion"}
                or record["physical_key"] is None
            ):
                raise ContractError(
                    "completed reconciliation record lacks physical lifecycle identity"
                )
            if record["source"] == "ssd_promotion" and (
                record["job_id"] is None
                or record["flight_generation"] is None
            ):
                raise ContractError(
                    "completed SSD reconciliation record lacks flight identity"
                )
            if record["source"] == "cpu_primary" and (
                record["job_id"] is not None
                or record["flight_generation"] is not None
            ):
                raise ContractError(
                    "completed CPU reconciliation record has an SSD flight identity"
                )
    summary = _require_object(report["summary"], "physical reconciliation summary")
    expected_summary_fields = {
        "valid",
        "demand_groups",
        "prepared_groups",
        "completed_groups",
        "failed_groups",
        "longest_completed_external_prefix_tokens",
    }
    if set(summary) != expected_summary_fields:
        raise ContractError("physical reconciliation summary has invalid fields")
    if not isinstance(summary["valid"], bool):
        raise ContractError("physical reconciliation summary valid must be boolean")
    for field in (
        "demand_groups",
        "prepared_groups",
        "completed_groups",
        "failed_groups",
        "longest_completed_external_prefix_tokens",
    ):
        _require_int(summary.get(field), f"reconciliation summary {field}", minimum=0)
    completed = sum(record["status"] == "completed" for record in records)
    if (
        summary["demand_groups"] < summary["prepared_groups"]
        or summary["prepared_groups"] != len(records)
        or summary["completed_groups"] != completed
        or summary["failed_groups"] != len(records) - completed
        or summary["valid"] != (bool(records) and completed == len(records))
    ):
        raise ContractError("physical reconciliation summary does not close records")
