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
PACE_FEEDBACK_LEDGER_SCHEMA_VERSION = "saver.pace-feedback-ledger.v1"
COST_PROFILE_SCHEMA_VERSION_V1 = "saver.policy-cost-profile.v1"
COST_PROFILE_SCHEMA_VERSION = "saver.policy-cost-profile.v2"
PHYSICAL_RECONCILIATION_SCHEMA_VERSION = "saver.policy-physical-reconciliation.v1"
POLICY_EVAL_RUN_SCHEMA_VERSION = "saver.policy-eval-run.v1"
POLICY_EVALUATION_SCHEMA_VERSION = "saver.policy-evaluation.v1"
POLICY_COMPARISON_SCHEMA_VERSION = "saver.policy-comparison.v1"
POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION = "saver.policy-window-analysis.v1"
POLICY_WINDOW_COMPARISON_SCHEMA_VERSION = "saver.policy-window-comparison.v1"
POLICY_ALPHA_SELECTION_SCHEMA_VERSION = "saver.policy-alpha-selection.v1"
NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION = "saver.native-reference-snapshot.v1"
POLICY_HELDOUT_MODEL_ID = "Qwen/Qwen3-4B"
POLICY_HELDOUT_MODEL_REVISION = (
    "1cfa9a7208912126459214e8b04321603b3df60c"
)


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


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{label} must be boolean")
    return value


def _require_sha256(value: Any, label: str) -> str:
    digest = _require_string(value, label)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ContractError(f"{label} must be a lowercase SHA256")
    return digest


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
    PACE_FEEDBACK_LEDGER_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "event_seq",
            "logical_content_id",
            "eviction_event_seq",
            "age_steps",
            "eviction_pressure",
            "eviction_pressure_bin",
            "feedback_class",
            "feedback_weight",
            "feedback_class_scale",
            "feedback_scale",
            "censored",
            "expert_blame",
            "learner_updated",
        ],
        "additionalProperties": False,
    },
    COST_PROFILE_SCHEMA_VERSION_V1: {
        "type": "object",
        "required": ["schema_version", "identity", "actions"],
        "additionalProperties": False,
    },
    COST_PROFILE_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "samples_sha256",
            "actions",
        ],
        "additionalProperties": False,
    },
    PHYSICAL_RECONCILIATION_SCHEMA_VERSION: {
        "type": "object",
        "required": ["schema_version", "identity", "records", "summary"],
        "additionalProperties": False,
    },
    POLICY_EVAL_RUN_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "run_id",
            "trace_role",
            "created_at_utc",
            "argv",
            "environment",
            "repository",
            "inputs",
            "model",
            "geometry",
            "policy",
            "capacity_bytes",
            "replay_mode",
            "timing",
        ],
        "additionalProperties": False,
    },
    POLICY_EVALUATION_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "metrics",
            "qualification",
        ],
        "additionalProperties": False,
    },
    POLICY_COMPARISON_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "deltas",
            "gates",
            "warnings",
        ],
        "additionalProperties": False,
    },
    POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "decision_alignment",
            "bounded",
            "full",
        ],
        "additionalProperties": False,
    },
    POLICY_WINDOW_COMPARISON_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "overall",
            "by_phase",
            "by_scenario",
            "qualification",
            "warnings",
        ],
        "additionalProperties": False,
    },
    POLICY_ALPHA_SELECTION_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "ranking",
            "selected_alpha",
            "selection_rule",
        ],
        "additionalProperties": False,
    },
    NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION: {
        "type": "object",
        "required": [
            "schema_version",
            "identity",
            "decisions",
            "ghost_event_stream",
            "physical_reconciliation",
            "authority",
        ],
        "additionalProperties": False,
    },
}


_ACCESS_REQUIRED = set(JSON_SCHEMAS[ACCESS_STREAM_SCHEMA_VERSION]["required"])
_ACCESS_ALLOWED = set(_ACCESS_REQUIRED)
_ORACLE_REQUIRED = set(JSON_SCHEMAS[ORACLE_LABELS_SCHEMA_VERSION]["required"])
_ORACLE_ALLOWED = set(_ORACLE_REQUIRED)
_DECISION_REQUIRED = set(JSON_SCHEMAS[DECISION_TRACE_SCHEMA_VERSION]["required"])
_DECISION_ALLOWED = _DECISION_REQUIRED | {
    "pressure_snapshot",
    "candidate_window_contract",
    "candidate_table",
    "last_applied_prefix_break_feedback",
    "timing_ns",
}
_PACE_FEEDBACK_LEDGER_REQUIRED = set(
    JSON_SCHEMAS[PACE_FEEDBACK_LEDGER_SCHEMA_VERSION]["required"]
)
_PACE_FEEDBACK_SUMMARY_FIELDS = {
    "final_registry_entries",
    "total_evictions",
    "total_recalls",
    "true_recalls",
    "false_recalls",
    "unknown_recalls",
    "censored_recalls",
    "registry_overflow_evictions",
    "overwritten_evictions",
    "ledger_rows",
    "learner_updates",
}
_PACE_FEEDBACK_CLASSES = frozenset({"true", "false", "unknown"})
_PACE_FEEDBACK_EXPERTS = frozenset(
    {"recency", "reuse_density", "prefix_frontier"}
)
_PACE_PRESSURE_BINS = 16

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
    layout_variant = trace_identity.get("layout_variant", "canonical")
    layout_contract_sha256 = trace_identity.get("layout_contract_sha256")
    content_salt = trace_identity.get("content_salt")
    if layout_variant not in {
        "canonical",
        "policy-heldout-v1",
    }:
        raise ContractError("trace_identity layout_variant is unsupported")
    if layout_variant == "policy-heldout-v1":
        _require_sha256(
            layout_contract_sha256,
            "trace_identity layout_contract_sha256",
        )
        if content_salt != "ddl-saver-policy-heldout-v1":
            raise ContractError("held-out trace identity lacks its fixed content salt")
    elif (
        layout_contract_sha256 is not None
        or content_salt is not None
    ):
        raise ContractError("canonical trace identity cannot carry held-out layout fields")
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
    if layout_variant == "policy-heldout-v1" and (
        trace_identity["trace_schema_version"] != "saver.adaptive-trace.v3"
        or trace_identity["request_count"] != 480
        or geometry["model"] != POLICY_HELDOUT_MODEL_ID
        or geometry["revision"] != POLICY_HELDOUT_MODEL_REVISION
    ):
        raise ContractError(
            "policy held-out access identity requires frozen Qwen3-4B revision "
            "and 480-request v3 trace"
        )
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
    if layout_variant == "policy-heldout-v1" and any(
        token_count != 4096 for token_count in expected_token_start.values()
    ):
        raise ContractError(
            "policy held-out requests must contain exactly 4096 prompt tokens"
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


def validate_pace_feedback_ledger(
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    """Validate the bounded direct Ghost-PACE feedback diagnostic."""

    last_event_seq = -1
    class_counts = {
        feedback_class: 0 for feedback_class in _PACE_FEEDBACK_CLASSES
    }
    censored_recalls = 0
    learner_updates = 0
    for row in rows:
        row = _require_object(row, "PACE feedback ledger row")
        _assert_exact_keys(
            row,
            required=_PACE_FEEDBACK_LEDGER_REQUIRED,
            allowed=_PACE_FEEDBACK_LEDGER_REQUIRED,
            label="PACE feedback ledger row",
        )
        _require_schema(
            row,
            PACE_FEEDBACK_LEDGER_SCHEMA_VERSION,
            "PACE feedback ledger row",
        )
        event_seq = _require_int(
            row["event_seq"], "PACE feedback event_seq", minimum=0
        )
        if event_seq <= last_event_seq:
            raise ContractError(
                "PACE feedback event_seq must be strictly increasing"
            )
        last_event_seq = event_seq
        _require_string(
            row["logical_content_id"],
            "PACE feedback logical_content_id",
        )
        eviction_event_seq = _require_int(
            row["eviction_event_seq"],
            "PACE feedback eviction_event_seq",
            minimum=0,
        )
        age_steps = _require_int(
            row["age_steps"], "PACE feedback age_steps", minimum=0
        )
        if event_seq - eviction_event_seq != age_steps:
            raise ContractError(
                "PACE feedback age_steps must equal event_seq - eviction_event_seq"
            )
        pressure = _require_number_or_none(
            row["eviction_pressure"], "PACE feedback eviction_pressure"
        )
        if (
            pressure is None
            or not math.isfinite(float(pressure))
            or not 0.0 <= float(pressure) <= 1.0
        ):
            raise ContractError(
                "PACE feedback eviction_pressure must be finite and in [0, 1]"
            )
        pressure_bin = _require_int(
            row["eviction_pressure_bin"],
            "PACE feedback eviction_pressure_bin",
            minimum=0,
        )
        expected_pressure_bin = min(
            _PACE_PRESSURE_BINS,
            max(0, int(float(pressure) * _PACE_PRESSURE_BINS + 0.5)),
        )
        if pressure_bin != expected_pressure_bin:
            raise ContractError(
                "PACE feedback eviction_pressure_bin does not match pressure"
            )
        feedback_class = _require_string(
            row["feedback_class"], "PACE feedback feedback_class"
        )
        if feedback_class not in _PACE_FEEDBACK_CLASSES:
            raise ContractError("PACE feedback class is invalid")
        class_counts[feedback_class] += 1
        feedback_weight = _require_number_or_none(
            row["feedback_weight"], "PACE feedback feedback_weight"
        )
        if (
            feedback_weight is None
            or not math.isfinite(float(feedback_weight))
            or not 0.0 <= float(feedback_weight) <= 1.0
        ):
            raise ContractError(
                "PACE feedback weight must be finite and in [0, 1]"
            )
        class_scale = _require_number_or_none(
            row["feedback_class_scale"],
            "PACE feedback feedback_class_scale",
        )
        feedback_scale = _require_number_or_none(
            row["feedback_scale"], "PACE feedback feedback_scale"
        )
        expected_class_scale = {
            "true": 1.0,
            "false": 0.25,
            "unknown": None,
        }[feedback_class]
        if expected_class_scale is None:
            if class_scale is not None or feedback_scale is not None:
                raise ContractError(
                    "PACE unknown feedback must have null scales"
                )
        else:
            if (
                class_scale is None
                or not math.isclose(
                    float(class_scale),
                    expected_class_scale,
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
                or feedback_scale is None
                or not math.isfinite(float(feedback_scale))
                or not math.isclose(
                    float(feedback_scale),
                    expected_class_scale * float(feedback_weight),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ContractError(
                    "PACE feedback scale does not close class scale and decay"
                )
        censored = _require_bool(
            row["censored"], "PACE feedback censored"
        )
        if censored is not (float(feedback_weight) == 0.0):
            raise ContractError(
                "PACE feedback censored must match zero feedback weight"
            )
        censored_recalls += int(censored)
        blame = _require_object(
            row["expert_blame"], "PACE feedback expert_blame"
        )
        if set(blame) != _PACE_FEEDBACK_EXPERTS:
            raise ContractError("PACE feedback expert_blame has invalid fields")
        blame_values: list[float] = []
        for expert in sorted(_PACE_FEEDBACK_EXPERTS):
            value = _require_number_or_none(
                blame[expert], f"PACE feedback expert_blame {expert}"
            )
            if (
                value is None
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ContractError(
                    "PACE feedback expert blame must be finite and in [0, 1]"
                )
            blame_values.append(float(value))
        if not math.isclose(
            sum(blame_values), 1.0, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ContractError("PACE feedback expert blame must sum to one")
        learner_updated = _require_bool(
            row["learner_updated"], "PACE feedback learner_updated"
        )
        if learner_updated is not (
            feedback_scale is not None and float(feedback_scale) > 0.0
        ):
            raise ContractError(
                "PACE feedback learner_updated does not match applied scale"
            )
        learner_updates += int(learner_updated)

    summary = _require_object(summary, "PACE feedback summary")
    if set(summary) != _PACE_FEEDBACK_SUMMARY_FIELDS:
        raise ContractError("PACE feedback summary has invalid fields")
    counts = {
        field: _require_int(
            summary[field], f"PACE feedback summary {field}", minimum=0
        )
        for field in _PACE_FEEDBACK_SUMMARY_FIELDS
    }
    if counts["total_recalls"] != len(rows):
        raise ContractError("PACE feedback total recalls must equal ledger rows")
    if counts["ledger_rows"] != len(rows):
        raise ContractError("PACE feedback ledger row count does not close")
    if counts["true_recalls"] != class_counts["true"]:
        raise ContractError("PACE feedback true recall count does not close")
    if counts["false_recalls"] != class_counts["false"]:
        raise ContractError("PACE feedback false recall count does not close")
    if counts["unknown_recalls"] != class_counts["unknown"]:
        raise ContractError("PACE feedback unknown recall count does not close")
    if counts["total_recalls"] != (
        counts["true_recalls"]
        + counts["false_recalls"]
        + counts["unknown_recalls"]
    ):
        raise ContractError("PACE feedback recall classes do not close")
    if counts["censored_recalls"] != censored_recalls:
        raise ContractError("PACE feedback censored recall count does not close")
    if counts["learner_updates"] != learner_updates:
        raise ContractError("PACE feedback learner update count does not close")
    if counts["total_evictions"] != (
        counts["total_recalls"]
        + counts["registry_overflow_evictions"]
        + counts["overwritten_evictions"]
        + counts["final_registry_entries"]
    ):
        raise ContractError("PACE feedback eviction registry does not close")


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
        if "pressure_snapshot" in row:
            pressure = _require_object(
                row["pressure_snapshot"],
                "decision pressure_snapshot",
            )
            pressure_fields = {
                "cpu_pressure",
                "ssd_pressure",
                "pending_ssd_jobs",
                "pending_ssd_read_jobs",
                "pending_ssd_write_jobs",
                "pending_ssd_write_bytes",
                "max_pending_ssd_write_jobs",
                "max_pending_ssd_write_bytes",
                "resident_bytes",
                "capacity_bytes",
                "source",
                "scope",
            }
            if set(pressure) != pressure_fields:
                raise ContractError("decision pressure_snapshot has invalid fields")
            resident_bytes = _require_int(
                pressure["resident_bytes"],
                "decision pressure resident_bytes",
            )
            capacity_bytes = _require_int(
                pressure["capacity_bytes"],
                "decision pressure capacity_bytes",
                minimum=1,
            )
            cpu_pressure = _require_number_or_none(
                pressure["cpu_pressure"],
                "decision pressure cpu_pressure",
            )
            if (
                cpu_pressure is None
                or not math.isfinite(float(cpu_pressure))
                or not math.isclose(
                    float(cpu_pressure),
                    resident_bytes / capacity_bytes,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ContractError(
                    "decision cpu pressure must equal resident_bytes/capacity_bytes"
                )
            unknown_fields = pressure_fields - {
                "cpu_pressure",
                "resident_bytes",
                "capacity_bytes",
                "source",
                "scope",
            }
            if row["replay_mode"] in {
                "logical_full_resident",
                "logical_production_bounded",
            } and any(pressure[field] is not None for field in unknown_fields):
                raise ContractError(
                    "logical replay pressure_snapshot must keep non-CPU pressure unknown"
                )
            if (
                pressure["source"]
                != "logical_resident_bytes_over_capacity_bytes"
                or pressure["scope"]
                != "decision_pre_insert_logical_resident"
            ):
                raise ContractError(
                    "logical replay pressure_snapshot source/scope is invalid"
                )
        if "candidate_window_contract" in row:
            window_contract = _require_object(
                row["candidate_window_contract"],
                "decision candidate_window_contract",
            )
            window_fields = {
                "candidate_window_unit",
                "physical_candidate_limit",
                "logical_candidate_limit",
                "kv_group_count",
                "requested_physical_victims",
                "selection_rule",
                "scope",
            }
            if set(window_contract) != window_fields:
                raise ContractError(
                    "decision candidate_window_contract has invalid fields"
                )
            if window_contract["candidate_window_unit"] != "physical_key":
                raise ContractError(
                    "decision candidate window unit must be physical_key"
                )
            physical_limit = _require_int(
                window_contract["physical_candidate_limit"],
                "decision physical candidate limit",
                minimum=1,
            )
            logical_limit = _require_int(
                window_contract["logical_candidate_limit"],
                "decision logical candidate limit",
                minimum=1,
            )
            group_count = _require_int(
                window_contract["kv_group_count"],
                "decision KV group count",
                minimum=1,
            )
            requested = _require_int(
                window_contract["requested_physical_victims"],
                "decision requested physical victims",
                minimum=1,
            )
            if logical_limit != physical_limit // group_count:
                raise ContractError(
                    "decision logical candidate limit does not match physical units"
                )
            if any(
                len(candidate["expected_group_indices"]) != group_count
                for candidate in candidate_rows
            ):
                raise ContractError(
                    "decision candidate KV groups differ from window contract"
                )
            row_bytes_values = {
                candidate["logical_bytes"] // group_count
                for candidate in candidate_rows
                if candidate["logical_bytes"] % group_count == 0
            }
            if (
                len(row_bytes_values) != 1
                or any(
                    candidate["logical_bytes"] % group_count != 0
                    for candidate in candidate_rows
                )
            ):
                raise ContractError(
                    "decision candidate bytes do not share frozen physical rows"
                )
            row_bytes = next(iter(row_bytes_values))
            expected_requested = math.ceil(row["required_free_bytes"] / row_bytes)
            if requested != expected_requested:
                raise ContractError(
                    "decision requested physical victims differ from required bytes"
                )
            if row["replay_mode"] == "logical_production_bounded":
                if (
                    physical_limit != max(64, 4 * requested)
                    or window_contract["selection_rule"]
                    != "max(64,4*n)_physical_then_complete_logical_groups"
                ):
                    raise ContractError(
                        "bounded decision candidate window contract is inconsistent"
                    )
            elif row["replay_mode"] == "logical_full_resident":
                if (
                    physical_limit != eligible_candidate_count * group_count
                    or logical_limit != eligible_candidate_count
                    or window_contract["selection_rule"]
                    != "all_safe_logical_residents"
                ):
                    raise ContractError(
                        "full-resident decision candidate window contract is inconsistent"
                    )
            _require_string(
                window_contract["scope"],
                "decision candidate window scope",
            )
            if window_contract["scope"] != "logical_replay_complete_kv_groups":
                raise ContractError("decision candidate window scope is invalid")
            if len(ids) != min(eligible_candidate_count, logical_limit):
                raise ContractError(
                    "decision candidate count differs from logical window limit"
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
        if "candidate_table" in row:
            candidate_table = row["candidate_table"]
            if not isinstance(candidate_table, list):
                raise ContractError("decision candidate_table must be a list")
            if len(candidate_table) != len(ids):
                raise ContractError(
                    "decision candidate_table must cover the complete window"
                )
            reason = str(row["reason"])
            if reason.startswith(
                (
                    "ghost_pace_v7_two_expert_",
                    "ghost_pace_v8_two_expert_",
                    "ghost_pace_v9_two_expert_",
                    "ghost_pace_v10_two_expert_",
                    "ghost_pace_v11_two_expert_",
                    "ghost_pace_v12_two_expert_",
                )
            ):
                reason_version = (
                    "v12"
                    if "_v12_" in reason
                    else "v11"
                    if "_v11_" in reason
                    else "v10"
                    if "_v10_" in reason
                    else "v9"
                    if "_v9_" in reason
                    else "v8" if "_v8_" in reason else "v7"
                )
                reason_prefix = f"ghost_pace_{reason_version}_two_expert"
                v7_rows: list[Mapping[str, Any]] = []
                frequency_expert = (
                    "chain_anchor_recency"
                    if reason_version == "v12"
                    else "marginal_prefix_coverage"
                    if reason_version == "v11"
                    else "prefix_frequency"
                    if reason_version == "v10"
                    else "prefix_utility"
                )
                experts = {"recency", frequency_expert}
                rank_vectors = {expert: [] for expert in experts}
                proposal_ranks = {expert: [] for expert in experts}
                selected_experts: set[str] = set()
                for index, raw_table_row in enumerate(candidate_table):
                    table_row = _require_object(
                        raw_table_row, "decision v7 candidate table row"
                    )
                    value_field = (
                        "clocks" if reason_version == "v12" else "tiers"
                    )
                    fields = {
                        "logical_content_id",
                        "expert_ranks",
                        value_field,
                        "proposed_by",
                        "selected",
                        "selected_expert",
                        "responsible_expert",
                    }
                    _assert_exact_keys(
                        table_row,
                        required=fields,
                        allowed=fields,
                        label="decision v7 candidate table row",
                    )
                    content_id = _require_string(
                        table_row["logical_content_id"],
                        "decision v7 candidate logical_content_id",
                    )
                    expert_ranks = _require_object(
                        table_row["expert_ranks"],
                        "decision v7 candidate expert_ranks",
                    )
                    proposed_by = _require_object(
                        table_row["proposed_by"],
                        "decision v7 candidate proposed_by",
                    )
                    if set(expert_ranks) != experts or set(proposed_by) != experts:
                        raise ContractError(
                            "decision v7 candidate must contain both experts"
                        )
                    for expert in experts:
                        rank_vectors[expert].append(
                            _require_int(
                                expert_ranks[expert],
                                f"decision v7 {expert} rank",
                                minimum=1,
                            )
                        )
                        if not isinstance(proposed_by[expert], bool):
                            raise ContractError(
                                "decision v7 proposed_by values must be boolean"
                            )
                    if expert_ranks["recency"] != index + 1:
                        raise ContractError(
                            "decision v7 recency rank must match LRU input order"
                        )
                    tiers = _require_object(
                        table_row[value_field],
                        f"decision {reason_version} candidate {value_field}",
                    )
                    if set(tiers) != {frequency_expert}:
                        raise ContractError(
                            "decision v7 candidate utility tier is incomplete"
                        )
                    frequency_tier = _require_int(
                        tiers[frequency_expert],
                        "decision v7 prefix utility tier",
                        minimum=0,
                    )
                    maximum_value = (
                        (1 << 63) - 1 if reason_version == "v12" else 15
                    )
                    if frequency_tier > maximum_value:
                        raise ContractError(
                            f"decision {reason_version} candidate value exceeds bound"
                        )
                    selected = table_row["selected"]
                    if not isinstance(selected, bool):
                        raise ContractError(
                            "decision v7 selected must be boolean"
                        )
                    selected_expert = table_row["selected_expert"]
                    if selected_expert not in experts:
                        raise ContractError(
                            "decision v7 selected_expert is invalid"
                        )
                    selected_experts.add(str(selected_expert))
                    for expert in experts:
                        if proposed_by[expert]:
                            proposal_ranks[expert].append(
                                int(expert_ranks[expert])
                            )
                    alternative = (
                        frequency_expert
                        if selected_expert == "recency"
                        else "recency"
                    )
                    expected_responsible = (
                        selected_expert
                        if selected
                        and proposed_by[selected_expert]
                        and not proposed_by[alternative]
                        else None
                    )
                    if table_row["responsible_expert"] != expected_responsible:
                        raise ContractError(
                            "decision v7 responsibility does not close proposals"
                        )
                    total_tier = max(
                        0,
                        15
                        - (
                            (int(expert_ranks[selected_expert]) - 1)
                            * 16
                            // max(1, len(candidate_table))
                        ),
                    )
                    v7_rows.append(
                        {
                            "logical_content_id": content_id,
                            "rank": int(expert_ranks[selected_expert]),
                            "tiers": {
                                "recency": total_tier,
                                "reuse_density": 0,
                                "prefix_frontier": 0,
                            },
                            "weighted_contributions": {
                                "recency": total_tier * 256,
                                "reuse_density": 0,
                                "prefix_frontier": 0,
                            },
                            "total_integer_tier": total_tier,
                            "selected": selected,
                            "blame": (
                                {
                                    "recency": 1.0,
                                    "reuse_density": 0.0,
                                    "prefix_frontier": 0.0,
                                }
                                if selected
                                else None
                            ),
                        }
                    )
                expected_ranks = list(range(1, len(ids) + 1))
                if any(
                    sorted(rank_vectors[expert]) != expected_ranks
                    for expert in experts
                ):
                    raise ContractError(
                        "decision v7 expert ranks must each be a permutation"
                    )
                if len(selected_experts) != 1:
                    raise ContractError(
                        "decision v7 selected_expert must be uniform"
                    )
                (selected_expert,) = selected_experts
                valid_reasons = {
                    f"{reason_prefix}_{selected_expert}",
                    f"{reason_prefix}_{selected_expert}_bounded",
                }
                if selected_expert == "recency":
                    valid_reasons.update(
                        {
                            f"{reason_prefix}_low_pressure_recency",
                            f"{reason_prefix}_low_pressure_recency_bounded",
                        }
                    )
                if reason not in valid_reasons:
                    raise ContractError(
                        "decision v7 reason does not close selected expert"
                    )
                for expert, proposed_ranks in proposal_ranks.items():
                    if not proposed_ranks or sorted(proposed_ranks) != list(
                        range(1, len(proposed_ranks) + 1)
                    ):
                        raise ContractError(
                            f"decision v7 {expert} proposal must be a rank prefix"
                        )
                if any(
                    bool(table_row["selected"])
                    is not bool(table_row["proposed_by"][selected_expert])
                    for table_row in candidate_table
                ):
                    raise ContractError(
                        "decision v7 selection does not close selected proposal"
                    )
                utility_order = sorted(
                    range(len(candidate_table)),
                    key=lambda candidate_index: (
                        int(
                            candidate_table[candidate_index][value_field][
                                frequency_expert
                            ]
                        ),
                        candidate_index,
                    ),
                )
                expected_utility_ranks = [0] * len(candidate_table)
                for rank, candidate_index in enumerate(utility_order, start=1):
                    expected_utility_ranks[candidate_index] = rank
                if rank_vectors[frequency_expert] != expected_utility_ranks:
                    raise ContractError(
                        "decision v7 utility ranks do not close tiers"
                    )
                candidate_table = v7_rows
            elif reason.startswith("ghost_pace_v6_two_expert_"):
                v6_rows: list[Mapping[str, Any]] = []
                rank_vectors = {expert: [] for expert in ("recency", "chain_value")}
                proposal_ranks = {
                    expert: [] for expert in ("recency", "chain_value")
                }
                selected_experts: set[str] = set()
                for index, raw_table_row in enumerate(candidate_table):
                    table_row = _require_object(
                        raw_table_row, "decision v6 candidate table row"
                    )
                    fields = {
                        "logical_content_id",
                        "expert_ranks",
                        "tiers",
                        "proposed_by",
                        "selected",
                        "selected_expert",
                        "responsible_expert",
                    }
                    _assert_exact_keys(
                        table_row,
                        required=fields,
                        allowed=fields,
                        label="decision v6 candidate table row",
                    )
                    content_id = _require_string(
                        table_row["logical_content_id"],
                        "decision v6 candidate logical_content_id",
                    )
                    expert_ranks = _require_object(
                        table_row["expert_ranks"],
                        "decision v6 candidate expert_ranks",
                    )
                    proposed_by = _require_object(
                        table_row["proposed_by"],
                        "decision v6 candidate proposed_by",
                    )
                    experts = {"recency", "chain_value"}
                    if set(expert_ranks) != experts or set(proposed_by) != experts:
                        raise ContractError(
                            "decision v6 candidate must contain both experts"
                        )
                    for expert in experts:
                        rank_vectors[expert].append(
                            _require_int(
                                expert_ranks[expert],
                                f"decision v6 {expert} rank",
                                minimum=1,
                            )
                        )
                        if not isinstance(proposed_by[expert], bool):
                            raise ContractError(
                                "decision v6 proposed_by values must be boolean"
                            )
                    if expert_ranks["recency"] != index + 1:
                        raise ContractError(
                            "decision v6 recency rank must match LRU input order"
                        )
                    tiers = _require_object(
                        table_row["tiers"], "decision v6 candidate tiers"
                    )
                    tier_fields = {
                        "recency", "reuse_density", "prefix_frontier"
                    }
                    if set(tiers) != tier_fields:
                        raise ContractError(
                            "decision v6 candidate tiers are incomplete"
                        )
                    for tier_name in tier_fields:
                        tier = _require_int(
                            tiers[tier_name],
                            f"decision v6 {tier_name} tier",
                            minimum=0,
                        )
                        if tier > 15:
                            raise ContractError(
                                "decision v6 candidate tier exceeds 15"
                            )
                    selected = table_row["selected"]
                    if not isinstance(selected, bool):
                        raise ContractError(
                            "decision v6 selected must be boolean"
                        )
                    selected_expert = table_row["selected_expert"]
                    if selected_expert not in experts:
                        raise ContractError(
                            "decision v6 selected_expert is invalid"
                        )
                    selected_experts.add(str(selected_expert))
                    for expert in experts:
                        if proposed_by[expert]:
                            proposal_ranks[expert].append(
                                int(expert_ranks[expert])
                            )
                    responsible = table_row["responsible_expert"]
                    alternative = (
                        "chain_value"
                        if selected_expert == "recency"
                        else "recency"
                    )
                    expected_responsible = (
                        selected_expert
                        if selected
                        and proposed_by[selected_expert]
                        and not proposed_by[alternative]
                        else None
                    )
                    if responsible != expected_responsible:
                        raise ContractError(
                            "decision v6 responsibility does not close proposals"
                        )
                    total_tier = max(
                        0,
                        15
                        - (
                            (int(expert_ranks[selected_expert]) - 1)
                            * 16
                            // max(1, len(candidate_table))
                        ),
                    )
                    # Reuse the legacy common ID/selection closure below after
                    # v6's exact schema and causal responsibility are checked.
                    v6_rows.append(
                        {
                            "logical_content_id": content_id,
                            "rank": int(expert_ranks[selected_expert]),
                            "tiers": dict(tiers),
                            "weighted_contributions": {
                                "recency": total_tier * 256,
                                "reuse_density": 0,
                                "prefix_frontier": 0,
                            },
                            "total_integer_tier": total_tier,
                            "selected": selected,
                            "blame": (
                                {
                                    "recency": 1.0,
                                    "reuse_density": 0.0,
                                    "prefix_frontier": 0.0,
                                }
                                if selected
                                else None
                            ),
                        }
                    )
                expected_ranks = list(range(1, len(ids) + 1))
                if any(
                    sorted(rank_vectors[expert]) != expected_ranks
                    for expert in rank_vectors
                ):
                    raise ContractError(
                        "decision v6 expert ranks must each be a permutation"
                    )
                if len(selected_experts) != 1:
                    raise ContractError(
                        "decision v6 selected_expert must be uniform"
                    )
                (selected_expert,) = selected_experts
                valid_reasons = {
                    f"ghost_pace_v6_two_expert_{selected_expert}",
                    f"ghost_pace_v6_two_expert_{selected_expert}_bounded",
                }
                if selected_expert == "recency":
                    valid_reasons.update(
                        {
                            "ghost_pace_v6_two_expert_low_pressure_recency",
                            "ghost_pace_v6_two_expert_low_pressure_recency_bounded",
                        }
                    )
                if reason not in valid_reasons:
                    raise ContractError(
                        "decision v6 reason does not close selected expert"
                    )
                for expert, proposed_ranks in proposal_ranks.items():
                    if not proposed_ranks or sorted(proposed_ranks) != list(
                        range(1, len(proposed_ranks) + 1)
                    ):
                        raise ContractError(
                            f"decision v6 {expert} proposal must be a rank prefix"
                        )
                if any(
                    bool(table_row["selected"])
                    is not bool(table_row["proposed_by"][selected_expert])
                    for table_row in candidate_table
                ):
                    raise ContractError(
                        "decision v6 selection does not close selected proposal"
                    )
                chain_order = sorted(
                    range(len(candidate_table)),
                    key=lambda index: (
                        int(candidate_table[index]["tiers"]["prefix_frontier"]),
                        int(candidate_table[index]["tiers"]["reuse_density"]),
                        index,
                    ),
                )
                expected_chain_ranks = [0] * len(candidate_table)
                for rank, candidate_index in enumerate(chain_order, start=1):
                    expected_chain_ranks[candidate_index] = rank
                if rank_vectors["chain_value"] != expected_chain_ranks:
                    raise ContractError(
                        "decision v6 chain-value ranks do not close tiers"
                    )
                candidate_table = v6_rows
            table_ids: list[str] = []
            ranks: list[int] = []
            total_tiers: list[int] = []
            for table_row in candidate_table:
                table_row = _require_object(
                    table_row, "decision candidate table row"
                )
                fields = {
                    "logical_content_id",
                    "rank",
                    "tiers",
                    "weighted_contributions",
                    "total_integer_tier",
                    "selected",
                    "blame",
                }
                _assert_exact_keys(
                    table_row,
                    required=fields,
                    allowed=fields,
                    label="decision candidate table row",
                )
                content_id = _require_string(
                    table_row["logical_content_id"],
                    "decision candidate table logical_content_id",
                )
                table_ids.append(content_id)
                ranks.append(
                    _require_int(
                        table_row["rank"],
                        "decision candidate rank",
                        minimum=1,
                    )
                )
                tiers = _require_object(
                    table_row["tiers"], "decision candidate tiers"
                )
                contributions = _require_object(
                    table_row["weighted_contributions"],
                    "decision candidate weighted contributions",
                )
                experts = {
                    "recency", "reuse_density", "prefix_frontier"
                }
                if set(tiers) != experts or set(contributions) != experts:
                    raise ContractError(
                        "decision candidate table must contain all three experts"
                    )
                for expert in experts:
                    tier = _require_int(
                        tiers[expert],
                        f"decision candidate {expert} tier",
                        minimum=0,
                    )
                    if tier > 15:
                        raise ContractError("decision candidate tier exceeds 15")
                    _require_int(
                        contributions[expert],
                        f"decision candidate {expert} contribution",
                        minimum=0,
                    )
                total_tier = _require_int(
                    table_row["total_integer_tier"],
                    "decision candidate total integer tier",
                    minimum=0,
                )
                if total_tier > 15:
                    raise ContractError(
                        "decision candidate total integer tier exceeds 15"
                    )
                total_tiers.append(total_tier)
                expected_total = (
                    sum(int(contributions[expert]) for expert in experts) + 128
                ) >> 8
                if total_tier != expected_total:
                    raise ContractError(
                        "decision candidate total tier does not close contributions"
                    )
                selected = table_row["selected"]
                if not isinstance(selected, bool):
                    raise ContractError("decision candidate selected must be boolean")
                blame = table_row["blame"]
                if selected:
                    blame = _require_object(
                        blame, "decision selected candidate blame"
                    )
                    if set(blame) != experts:
                        raise ContractError(
                            "decision selected candidate blame is incomplete"
                        )
                    for expert in experts:
                        value = _require_number_or_none(
                            blame[expert],
                            f"decision candidate {expert} blame",
                        )
                        if value is None or not 0.0 <= float(value) <= 1.0:
                            raise ContractError(
                                "decision candidate blame must be in [0, 1]"
                            )
                    if not math.isclose(
                        sum(float(blame[expert]) for expert in experts),
                        1.0,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    ):
                        raise ContractError(
                            "decision selected candidate blame must sum to one"
                        )
                elif blame is not None:
                    raise ContractError(
                        "decision unselected candidate blame must be null"
                    )
            if table_ids != list(ids):
                raise ContractError(
                    "decision candidate_table order must match candidate window"
                )
            if sorted(ranks) != list(range(1, len(ids) + 1)):
                raise ContractError("decision candidate ranks must be a permutation")
            if reason.startswith(
                (
                    "ghost_pace_v4_low_pressure_lru_bypass",
                    "ghost_pace_v5_low_pressure_lru_bypass",
                )
            ):
                expected_ranks = list(range(1, len(ids) + 1))
            elif reason.startswith(
                (
                    "ghost_pace_v4_prefix_break_feedback",
                    "ghost_pace_v5_transactional_chain_credit",
                )
            ):
                ranked_indices = sorted(
                    range(len(ids)),
                    key=lambda index: (-total_tiers[index], index),
                )
                expected_ranks = [0] * len(ids)
                for rank, candidate_index in enumerate(ranked_indices, start=1):
                    expected_ranks[candidate_index] = rank
            elif reason.startswith(
                (
                    "ghost_pace_v6_two_expert_",
                    "ghost_pace_v7_two_expert_",
                    "ghost_pace_v8_two_expert_",
                    "ghost_pace_v9_two_expert_",
                    "ghost_pace_v10_two_expert_",
                    "ghost_pace_v11_two_expert_",
                    "ghost_pace_v12_two_expert_",
                )
            ):
                expected_ranks = ranks
            else:
                raise ContractError(
                    "decision candidate_table requires a supported Ghost-PACE reason"
                )
            if ranks != expected_ranks:
                raise ContractError(
                    "decision candidate ranks do not match selection semantics"
                )
            selected_from_table = {
                table_row["logical_content_id"]
                for table_row in candidate_table
                if table_row["selected"]
            }
            if selected_from_table != set(row["selected_logical_ids"]):
                raise ContractError(
                    "decision candidate_table selected flags do not close victims"
                )
        if "last_applied_prefix_break_feedback" in row:
            applied_feedback = row["last_applied_prefix_break_feedback"]
            if applied_feedback is not None:
                applied_feedback = _require_object(
                    applied_feedback,
                    "decision last applied prefix-break feedback",
                )
                fields = {"feedback_class", "feedback_scale"}
                if set(applied_feedback) != fields:
                    raise ContractError(
                        "decision last applied prefix-break feedback fields are invalid"
                    )
                if applied_feedback["feedback_class"] not in {"true", "false"}:
                    raise ContractError(
                        "decision applied prefix-break feedback class is invalid"
                    )
                applied_scale = _require_number_or_none(
                    applied_feedback["feedback_scale"],
                    "decision applied prefix-break feedback scale",
                )
                if applied_scale is None or not 0.0 < float(applied_scale) <= 1.0:
                    raise ContractError(
                        "decision applied prefix-break feedback scale must be in (0, 1]"
                    )
        _require_string(row["reason"], "decision reason", nonempty=False)
        if row["fallback_reason"] is not None:
            _require_string(row["fallback_reason"], "decision fallback_reason")
        if row["policy_state_digest"] is not None:
            _require_string(row["policy_state_digest"], "decision policy_state_digest")
        _require_int(row["decision_cpu_ns"], "decision decision_cpu_ns", minimum=0)
        if "timing_ns" in row:
            timing = _require_object(row["timing_ns"], "decision timing_ns")
            timing_fields = {
                "context_build_wall_ns",
                "select_wall_ns",
                "apply_wall_ns",
                "eviction_feedback_wall_ns",
                "decision_total_wall_ns",
            }
            if set(timing) != timing_fields:
                raise ContractError("decision timing_ns has invalid fields")
            normalized_timing = {
                field: _require_int(
                    timing[field],
                    f"decision timing {field}",
                )
                for field in timing_fields
            }
            if normalized_timing["select_wall_ns"] != row["decision_cpu_ns"]:
                raise ContractError(
                    "decision_cpu_ns must equal timing select_wall_ns"
                )
            components = sum(
                normalized_timing[field]
                for field in timing_fields
                if field != "decision_total_wall_ns"
            )
            if normalized_timing["decision_total_wall_ns"] < components:
                raise ContractError(
                    "decision total wall timing is smaller than its components"
                )


def validate_cost_profile(profile: Mapping[str, Any]) -> None:
    profile = _require_object(profile, "cost profile")
    schema_version = profile.get("schema_version")
    if schema_version not in {
        COST_PROFILE_SCHEMA_VERSION_V1,
        COST_PROFILE_SCHEMA_VERSION,
    }:
        raise ContractError("cost profile has unsupported schema_version")
    expected_fields = (
        {"schema_version", "identity", "actions"}
        if schema_version == COST_PROFILE_SCHEMA_VERSION_V1
        else {"schema_version", "identity", "samples_sha256", "actions"}
    )
    _assert_exact_keys(
        profile,
        required=expected_fields,
        allowed=expected_fields,
        label="cost profile",
    )
    if schema_version == COST_PROFILE_SCHEMA_VERSION:
        _require_sha256(
            profile["samples_sha256"],
            "cost profile samples_sha256",
        )
    identity = _require_object(profile["identity"], "cost profile identity")
    for field in ("commit", "model", "context", "resource"):
        if field not in identity:
            raise ContractError(f"cost profile identity misses {field}")
        if identity[field] is None:
            raise ContractError(f"cost profile identity {field} must be observed")
    actions = _require_object(profile["actions"], "cost profile actions")
    allowed_actions = (
        {"recompute", "ssd_load", "ssd_store"}
        if schema_version == COST_PROFILE_SCHEMA_VERSION_V1
        else {"recompute", "cpu_load", "ssd_load", "ssd_store"}
    )
    if set(actions) != allowed_actions:
        raise ContractError("cost profile actions differ from its schema")
    for action, summary in actions.items():
        summary = _require_object(summary, f"cost profile {action}")
        if set(summary) != {"unit", "sample_count", "p50_us", "p95_us"}:
            raise ContractError(f"cost profile {action} has invalid fields")
        if summary["unit"] != "physical_logical_block":
            raise ContractError(f"cost profile {action} unit must be physical_logical_block")
        count = _require_int(summary["sample_count"], f"cost profile {action} sample_count", minimum=0)
        p50 = _require_number_or_none(summary["p50_us"], f"cost profile {action} p50_us")
        p95 = _require_number_or_none(summary["p95_us"], f"cost profile {action} p95_us")
        if p50 is not None and float(p50) < 0:
            raise ContractError(f"cost profile {action} p50_us must be non-negative")
        if p95 is not None and float(p95) < 0:
            raise ContractError(f"cost profile {action} p95_us must be non-negative")
        if p50 is not None and p95 is not None and float(p95) < float(p50):
            raise ContractError(
                f"cost profile {action} p95_us must be at least p50_us"
            )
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


def validate_policy_eval_run(manifest: Mapping[str, Any]) -> None:
    """Validate one replay invocation and every identity used to interpret it."""
    manifest = _require_object(manifest, "policy eval run")
    _require_schema(manifest, POLICY_EVAL_RUN_SCHEMA_VERSION, "policy eval run")
    required = set(JSON_SCHEMAS[POLICY_EVAL_RUN_SCHEMA_VERSION]["required"])
    _assert_exact_keys(
        manifest,
        required=required,
        allowed=required,
        label="policy eval run",
    )
    _require_string(manifest["run_id"], "policy eval run run_id")
    if manifest["trace_role"] not in {"calibration", "heldout", "diagnostic"}:
        raise ContractError("policy eval run trace_role is unsupported")
    _require_string(manifest["created_at_utc"], "policy eval run created_at_utc")
    argv = manifest["argv"]
    if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise ContractError("policy eval run argv must be a list of strings")
    environment = _require_object(manifest["environment"], "policy eval run environment")
    if set(environment) != {"python", "implementation", "platform"}:
        raise ContractError("policy eval run environment has invalid fields")
    for field in environment:
        _require_string(environment[field], f"policy eval run environment {field}")
    repository = _require_object(manifest["repository"], "policy eval run repository")
    if set(repository) != {"commit", "dirty"}:
        raise ContractError("policy eval run repository has invalid fields")
    _require_string(repository["commit"], "policy eval run repository commit")
    _require_bool(repository["dirty"], "policy eval run repository dirty")
    inputs = _require_object(manifest["inputs"], "policy eval run inputs")
    if set(inputs) != {
        "access_stream_sha256",
        "access_manifest_sha256",
        "decision_trace_sha256",
        "trace_sha256",
        "layout_variant",
        "layout_contract_sha256",
        "oracle_sha256",
        "cost_profile_sha256",
    }:
        raise ContractError("policy eval run inputs have invalid fields")
    for field in ("access_stream_sha256", "access_manifest_sha256", "decision_trace_sha256"):
        _require_sha256(inputs[field], f"policy eval run inputs {field}")
    _require_sha256(inputs["trace_sha256"], "policy eval run inputs trace_sha256")
    if inputs["layout_variant"] not in {"canonical", "policy-heldout-v1"}:
        raise ContractError("policy eval run inputs layout_variant is unsupported")
    if inputs["layout_contract_sha256"] is not None:
        _require_sha256(
            inputs["layout_contract_sha256"],
            "policy eval run inputs layout_contract_sha256",
        )
    if manifest["trace_role"] == "heldout":
        if (
            inputs["layout_variant"] != "policy-heldout-v1"
            or inputs["layout_contract_sha256"] is None
        ):
            raise ContractError("heldout run must bind policy-heldout-v1")
    elif manifest["trace_role"] == "calibration" and (
        inputs["layout_variant"] != "canonical"
        or inputs["layout_contract_sha256"] is not None
    ):
        raise ContractError("calibration run must bind the canonical layout")
    for field in ("oracle_sha256", "cost_profile_sha256"):
        if inputs[field] is not None:
            _require_sha256(inputs[field], f"policy eval run inputs {field}")
    model = _require_object(manifest["model"], "policy eval run model")
    if set(model) != {"id", "revision", "tokenizer"}:
        raise ContractError("policy eval run model has invalid fields")
    _require_string(model["id"], "policy eval run model id")
    _require_string(model["revision"], "policy eval run model revision")
    _require_object(model["tokenizer"], "policy eval run model tokenizer")
    geometry = _require_object(manifest["geometry"], "policy eval run geometry")
    for field in ("block_tokens", "kv_group_count", "row_bytes", "logical_block_bytes"):
        _require_int(geometry.get(field), f"policy eval run geometry {field}", minimum=1)
    if geometry["logical_block_bytes"] != geometry["row_bytes"] * geometry["kv_group_count"]:
        raise ContractError("policy eval run geometry does not close logical block bytes")
    policy = _require_object(manifest["policy"], "policy eval run policy")
    if set(policy) != {"policy_id", "is_oracle", "adapter_source_sha256", "config"}:
        raise ContractError("policy eval run policy has invalid fields")
    _require_string(policy["policy_id"], "policy eval run policy id")
    _require_bool(policy["is_oracle"], "policy eval run policy is_oracle")
    _require_sha256(
        policy["adapter_source_sha256"],
        "policy eval run policy adapter_source_sha256",
    )
    _require_object(policy["config"], "policy eval run policy config")
    _require_int(manifest["capacity_bytes"], "policy eval run capacity_bytes", minimum=1)
    if manifest["replay_mode"] not in {
        "logical_full_resident",
        "logical_production_bounded",
        "reference_snapshot",
    }:
        raise ContractError("policy eval run replay_mode is unsupported")
    timing = _require_object(manifest["timing"], "policy eval run timing")
    if set(timing) != {
        "clock",
        "replay_started_ns",
        "replay_finished_ns",
        "replay_elapsed_ns",
    }:
        raise ContractError("policy eval run timing has invalid fields")
    if timing["clock"] != "perf_counter_ns":
        raise ContractError("policy eval run timing clock must be perf_counter_ns")
    started = _require_int(timing["replay_started_ns"], "policy eval run replay_started_ns")
    finished = _require_int(timing["replay_finished_ns"], "policy eval run replay_finished_ns")
    elapsed = _require_int(timing["replay_elapsed_ns"], "policy eval run replay_elapsed_ns")
    if finished < started or elapsed != finished - started:
        raise ContractError("policy eval run timing does not close")


def _validate_policy_segment(segment: Any, label: str) -> None:
    segment = _require_object(segment, label)
    required = {
        "request_count",
        "eligible_prefix_tokens",
        "ordinary_hit_tokens",
        "continuous_prefix_hit_tokens",
        "ordinary_hit_rate",
        "continuous_prefix_hit_rate",
    }
    if set(segment) != required:
        raise ContractError(f"{label} has invalid fields")
    _require_int(segment["request_count"], f"{label} request_count")
    denominator = _require_int(
        segment["eligible_prefix_tokens"],
        f"{label} eligible_prefix_tokens",
    )
    ordinary = _require_int(segment["ordinary_hit_tokens"], f"{label} ordinary_hit_tokens")
    continuous = _require_int(
        segment["continuous_prefix_hit_tokens"],
        f"{label} continuous_prefix_hit_tokens",
    )
    if continuous > ordinary or ordinary > denominator:
        raise ContractError(f"{label} hit tokens do not close against denominator")
    for field, numerator in (
        ("ordinary_hit_rate", ordinary),
        ("continuous_prefix_hit_rate", continuous),
    ):
        value = _require_number_or_none(segment[field], f"{label} {field}")
        expected = (numerator / denominator) if denominator else None
        if value is None:
            if expected is not None:
                raise ContractError(f"{label} {field} is unexpectedly null")
        elif not math.isfinite(float(value)) or expected is None or not math.isclose(
            float(value), expected, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ContractError(f"{label} {field} is inconsistent")


def validate_policy_evaluation(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "policy evaluation")
    _require_schema(report, POLICY_EVALUATION_SCHEMA_VERSION, "policy evaluation")
    required = set(JSON_SCHEMAS[POLICY_EVALUATION_SCHEMA_VERSION]["required"])
    _assert_exact_keys(report, required=required, allowed=required, label="policy evaluation")
    identity = _require_object(report["identity"], "policy evaluation identity")
    expected_identity = {
        "run_manifest_sha256",
        "access_stream_sha256",
        "decision_trace_sha256",
        "decision_semantic_sha256",
        "cost_profile_sha256",
        "policy_id",
        "trace_role",
        "replay_mode",
        "capacity_bytes",
        "geometry_sha256",
        "policy_config",
    }
    if set(identity) != expected_identity:
        raise ContractError("policy evaluation identity has invalid fields")
    for field in (
        "run_manifest_sha256",
        "access_stream_sha256",
        "decision_trace_sha256",
        "decision_semantic_sha256",
        "geometry_sha256",
    ):
        _require_sha256(identity[field], f"policy evaluation identity {field}")
    if identity["cost_profile_sha256"] is not None:
        _require_sha256(
            identity["cost_profile_sha256"],
            "policy evaluation identity cost_profile_sha256",
        )
    for field in ("policy_id", "trace_role", "replay_mode"):
        _require_string(identity[field], f"policy evaluation identity {field}")
    _require_int(identity["capacity_bytes"], "policy evaluation identity capacity_bytes", minimum=1)
    policy_config = _require_object(
        identity["policy_config"],
        "policy evaluation identity policy_config",
    )
    _assert_no_oracle_fields(policy_config, "policy evaluation identity policy_config")
    metrics = _require_object(report["metrics"], "policy evaluation metrics")
    legacy_metric_fields = {
        "overall",
        "by_phase",
        "by_scenario",
        "decision_cpu",
        "fallback_count",
        "truncated_decision_count",
        "cost",
    }
    current_metric_fields = legacy_metric_fields | {"decision_timing"}
    if set(metrics) not in {frozenset(legacy_metric_fields), frozenset(current_metric_fields)}:
        raise ContractError("policy evaluation metrics have invalid fields")
    _validate_policy_segment(metrics["overall"], "policy evaluation overall")
    for dimension in ("by_phase", "by_scenario"):
        segments = _require_object(metrics[dimension], f"policy evaluation {dimension}")
        for name, segment in segments.items():
            _require_string(name, f"policy evaluation {dimension} name")
            _validate_policy_segment(segment, f"policy evaluation {dimension} {name}")
    decision_cpu = _require_object(metrics["decision_cpu"], "policy evaluation decision_cpu")
    if set(decision_cpu) != {"count", "sum_ns", "mean_ns", "p50_ns", "p95_ns", "p99_ns"}:
        raise ContractError("policy evaluation decision_cpu has invalid fields")
    count = _require_int(decision_cpu["count"], "policy evaluation decision_cpu count")
    _require_int(decision_cpu["sum_ns"], "policy evaluation decision_cpu sum_ns")
    for field in ("mean_ns", "p50_ns", "p95_ns", "p99_ns"):
        value = _require_number_or_none(decision_cpu[field], f"policy evaluation decision_cpu {field}")
        if (count == 0) != (value is None):
            raise ContractError("policy evaluation decision quantiles must be null iff empty")
        if value is not None and (not math.isfinite(float(value)) or value < 0):
            raise ContractError("policy evaluation decision timing must be finite and non-negative")
    effective_timing = decision_cpu
    if "decision_timing" in metrics:
        decision_timing = _require_object(
            metrics["decision_timing"],
            "policy evaluation decision_timing",
        )
        if set(decision_timing) != {
            "scope",
            "count",
            "sum_ns",
            "mean_ns",
            "p50_ns",
            "p95_ns",
            "p99_ns",
        }:
            raise ContractError("policy evaluation decision_timing has invalid fields")
        if decision_timing["scope"] not in {
            "decision_total_wall",
            "select_wall_legacy_fallback",
            "mixed_total_wall_with_select_wall_legacy_fallback",
        }:
            raise ContractError("policy evaluation decision_timing scope is invalid")
        timing_count = _require_int(
            decision_timing["count"],
            "policy evaluation decision_timing count",
        )
        timing_sum = _require_int(
            decision_timing["sum_ns"],
            "policy evaluation decision_timing sum_ns",
        )
        for field in ("mean_ns", "p50_ns", "p95_ns", "p99_ns"):
            value = _require_number_or_none(
                decision_timing[field],
                f"policy evaluation decision_timing {field}",
            )
            if (timing_count == 0) != (value is None):
                raise ContractError(
                    "policy evaluation total-wall quantiles must be null iff empty"
                )
            if value is not None and (
                not math.isfinite(float(value)) or value < 0
            ):
                raise ContractError(
                    "policy evaluation total-wall timing must be finite and non-negative"
                )
        expected_timing_mean = timing_sum / timing_count if timing_count else None
        if (
            (expected_timing_mean is None) != (decision_timing["mean_ns"] is None)
            or expected_timing_mean is not None
            and not math.isclose(
                float(decision_timing["mean_ns"]),
                expected_timing_mean,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ContractError("policy evaluation decision total-wall mean does not close")
        if timing_count != count:
            raise ContractError("policy evaluation decision timing counts differ")
        effective_timing = decision_timing
    _require_int(metrics["fallback_count"], "policy evaluation fallback_count")
    _require_int(
        metrics["truncated_decision_count"],
        "policy evaluation truncated_decision_count",
    )
    cost = _require_object(metrics["cost"], "policy evaluation cost")
    legacy_cost_fields = {
        "available",
        "recompute_us_per_token",
        "cpu_load_us_per_token",
        "avoided_recompute_us",
        "cpu_load_us",
        "decision_cpu_us",
        "net_prefix_saved_us",
    }
    current_cost_fields = legacy_cost_fields | {
        "decision_wall_us",
        "decision_timing_scope",
    }
    scoped_cost_fields = current_cost_fields | {"scope"}
    if set(cost) not in {
        frozenset(legacy_cost_fields),
        frozenset(current_cost_fields),
        frozenset(scoped_cost_fields),
    }:
        raise ContractError("policy evaluation cost has invalid fields")
    if "scope" in cost and cost["scope"] != (
        "logical_replay_proxy_not_native_performance"
    ):
        raise ContractError("policy evaluation cost scope is invalid")
    available = _require_bool(cost["available"], "policy evaluation cost available")
    for field in (
        "recompute_us_per_token",
        "cpu_load_us_per_token",
        "avoided_recompute_us",
        "cpu_load_us",
        "net_prefix_saved_us",
    ):
        value = _require_number_or_none(cost[field], f"policy evaluation cost {field}")
        if available != (value is not None):
            raise ContractError("policy evaluation cost availability is inconsistent")
    decision_cpu_us = _require_number_or_none(
        cost["decision_cpu_us"],
        "policy evaluation cost decision_cpu_us",
    )
    if (
        decision_cpu_us is None
        or decision_cpu_us < 0
        or not math.isclose(
            float(decision_cpu_us),
            float(decision_cpu["sum_ns"]) / 1_000.0,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ContractError("policy evaluation decision_cpu_us must be non-negative")
    decision_penalty_us = float(decision_cpu_us)
    if "decision_wall_us" in cost:
        decision_wall_us = _require_number_or_none(
            cost["decision_wall_us"],
            "policy evaluation cost decision_wall_us",
        )
        if (
            decision_wall_us is None
            or decision_wall_us < 0
            or not math.isclose(
                float(decision_wall_us),
                float(effective_timing["sum_ns"]) / 1_000.0,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            or cost["decision_timing_scope"] != effective_timing.get(
                "scope",
                "select_wall_legacy_fallback",
            )
        ):
            raise ContractError("policy evaluation decision wall cost is inconsistent")
        decision_penalty_us = float(decision_wall_us)
    expected_mean = (
        float(decision_cpu["sum_ns"]) / count if count else None
    )
    if (
        (expected_mean is None) != (decision_cpu["mean_ns"] is None)
        or expected_mean is not None
        and not math.isclose(
            float(decision_cpu["mean_ns"]),
            expected_mean,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ContractError("policy evaluation decision CPU mean does not close")
    if available:
        expected_avoided = (
            float(cost["recompute_us_per_token"])
            * metrics["overall"]["continuous_prefix_hit_tokens"]
        )
        expected_cpu_load = (
            float(cost["cpu_load_us_per_token"])
            * metrics["overall"]["continuous_prefix_hit_tokens"]
        )
        if not math.isclose(
            float(cost["avoided_recompute_us"]),
            expected_avoided,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ) or not math.isclose(
            float(cost["cpu_load_us"]),
            expected_cpu_load,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ) or not math.isclose(
            float(cost["net_prefix_saved_us"]),
            expected_avoided
            - expected_cpu_load
            - decision_penalty_us,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ContractError("policy evaluation cost arithmetic does not close")
    qualification = _require_object(report["qualification"], "policy evaluation qualification")
    legacy_qualification_fields = {
        "oracle_policy",
        "repository_clean",
        "fallback_free",
        "cost_available",
        "semantic_stable",
        "native_candidate_eligible",
    }
    current_qualification_fields = legacy_qualification_fields | {
        "logical_replay_candidate_eligible"
    }
    if set(qualification) not in {
        frozenset(legacy_qualification_fields),
        frozenset(current_qualification_fields),
    }:
        raise ContractError("policy evaluation qualification has invalid fields")
    for field in qualification:
        _require_bool(qualification[field], f"policy evaluation qualification {field}")
    if qualification["fallback_free"] != (metrics["fallback_count"] == 0):
        raise ContractError("policy evaluation fallback qualification is inconsistent")
    if qualification["cost_available"] != available:
        raise ContractError("policy evaluation cost qualification is inconsistent")
    expected_eligible = (
        not qualification["oracle_policy"]
        and qualification["repository_clean"]
        and qualification["fallback_free"]
        and qualification["cost_available"]
        and qualification["semantic_stable"]
    )
    if (
        "logical_replay_candidate_eligible" in qualification
        and qualification["logical_replay_candidate_eligible"] != expected_eligible
    ):
        raise ContractError("policy evaluation logical replay eligibility is inconsistent")
    if qualification["native_candidate_eligible"]:
        raise ContractError(
            "policy evaluation cannot claim native eligibility without native completion"
        )


def validate_policy_comparison(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "policy comparison")
    _require_schema(report, POLICY_COMPARISON_SCHEMA_VERSION, "policy comparison")
    required = set(JSON_SCHEMAS[POLICY_COMPARISON_SCHEMA_VERSION]["required"])
    _assert_exact_keys(report, required=required, allowed=required, label="policy comparison")
    identity = _require_object(report["identity"], "policy comparison identity")
    legacy_identity_fields = {
        "baseline_evaluation_sha256",
        "candidate_evaluation_sha256",
        "bounded_belady_evaluation_sha256",
    }
    current_identity_fields = legacy_identity_fields | {"gate_contract"}
    source_explicit_identity_fields = current_identity_fields | {"trace_role"}
    deltas = _require_object(report["deltas"], "policy comparison deltas")
    legacy_delta_fields = {
        "ordinary_hit_tokens_vs_lru",
        "continuous_prefix_hit_tokens_vs_lru",
        "continuous_prefix_hit_tokens_below_belady_ordinary_ceiling",
        "decision_cpu_us_vs_lru",
        "net_prefix_saved_us_vs_lru",
    }
    current_delta_fields = legacy_delta_fields | {
        "decision_total_wall_us_vs_lru",
        "continuous_prefix_hit_rate_pp_vs_lru",
    }
    source_explicit_delta_fields = current_delta_fields | {
        "continuous_prefix_hit_tokens_below_belady_continuous",
    }
    gates = _require_object(report["gates"], "policy comparison gates")
    legacy_gates = {
        "identity_match",
        "heldout_trace",
        "primary_capacity_and_mode",
        "candidate_non_oracle",
        "repository_clean",
        "fallback_free",
        "semantic_stable",
        "cost_available",
        "continuous_prefix_above_lru",
        "net_prefix_saved_above_lru",
        "does_not_exceed_bounded_belady_ordinary_ceiling",
        "native_ab_qualified",
    }
    current_gates = legacy_gates | {
        "calibration_minimum_continuous_prefix_gain",
        "candidate_total_wall_p95_within_lru_3x",
        "logical_replay_candidate_eligible",
    }
    source_explicit_gates = (
        current_gates - {"heldout_trace"}
    ) | {"heldout_authority_satisfied_if_required"}
    artifact_shapes = {
        "legacy": (
            frozenset(legacy_identity_fields),
            frozenset(legacy_delta_fields),
            frozenset(legacy_gates),
        ),
        "current": (
            frozenset(current_identity_fields),
            frozenset(current_delta_fields),
            frozenset(current_gates),
        ),
        "source_explicit": (
            frozenset(source_explicit_identity_fields),
            frozenset(source_explicit_delta_fields),
            frozenset(source_explicit_gates),
        ),
    }
    actual_shape = (
        frozenset(identity),
        frozenset(deltas),
        frozenset(gates),
    )
    artifact_version = next(
        (
            version
            for version, expected_shape in artifact_shapes.items()
            if actual_shape == expected_shape
        ),
        None,
    )
    if artifact_version is None:
        raise ContractError("policy comparison mixes artifact version fields")
    for field in legacy_identity_fields:
        _require_sha256(identity[field], f"policy comparison identity {field}")
    if artifact_version != "legacy":
        gate_contract = _require_object(
            identity["gate_contract"],
            "policy comparison gate_contract",
        )
        if gate_contract != {
            "continuous_prefix_gain_min_pp": 0.25,
            "candidate_total_wall_p95_max_lru_ratio": 3.0,
            "scope": "frozen_calibration_thresholds_consumed_unchanged_by_heldout",
        }:
            raise ContractError("policy comparison gate contract is not frozen")
    if artifact_version == "source_explicit" and identity["trace_role"] not in {
        "calibration",
        "heldout",
        "diagnostic",
    }:
        raise ContractError("policy comparison trace_role is unsupported")
    for field, value in deltas.items():
        number = _require_number_or_none(value, f"policy comparison delta {field}")
        if number is not None and not math.isfinite(float(number)):
            raise ContractError("policy comparison deltas must be finite")
    for field in gates:
        _require_bool(gates[field], f"policy comparison gate {field}")
    if gates["native_ab_qualified"]:
        raise ContractError(
            "policy comparison cannot claim native A/B without native completion"
        )
    if "logical_replay_candidate_eligible" in gates:
        eligibility_fields = (
            source_explicit_gates
            if artifact_version == "source_explicit"
            else current_gates
        )
        expected_logical = all(
            gates[field]
            for field in eligibility_fields
            - {"logical_replay_candidate_eligible", "native_ab_qualified"}
        )
        if gates["logical_replay_candidate_eligible"] != expected_logical:
            raise ContractError(
                "policy comparison logical replay eligibility is inconsistent"
            )
    warnings = report["warnings"]
    if not isinstance(warnings, list) or not all(isinstance(value, str) and value for value in warnings):
        raise ContractError("policy comparison warnings must be non-empty strings")


def _validate_window_mode_stats(value: Any, label: str) -> None:
    value = _require_object(value, label)
    expected = {
        "decision_count",
        "candidate_count_min",
        "candidate_count_max",
        "truncated_decision_count",
        "fallback_count",
        "reason_counts",
    }
    if set(value) != expected:
        raise ContractError(f"{label} has invalid fields")
    decision_count = _require_int(value["decision_count"], f"{label} decision_count")
    for field in ("truncated_decision_count", "fallback_count"):
        count = _require_int(value[field], f"{label} {field}")
        if count > decision_count:
            raise ContractError(f"{label} {field} exceeds decision_count")
    minimum = value["candidate_count_min"]
    maximum = value["candidate_count_max"]
    if decision_count == 0:
        if minimum is not None or maximum is not None:
            raise ContractError(f"{label} empty candidate counts must be null")
    else:
        minimum = _require_int(minimum, f"{label} candidate_count_min", minimum=1)
        maximum = _require_int(maximum, f"{label} candidate_count_max", minimum=1)
        if minimum > maximum:
            raise ContractError(f"{label} candidate count range is inverted")
    reasons = _require_object(value["reason_counts"], f"{label} reason_counts")
    reason_total = 0
    for reason, count in reasons.items():
        _require_string(reason, f"{label} reason")
        reason_total += _require_int(count, f"{label} reason count", minimum=1)
    if reason_total != decision_count:
        raise ContractError(f"{label} reason counts do not close")


def validate_policy_window_analysis(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "policy window analysis")
    _require_schema(
        report,
        POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION,
        "policy window analysis",
    )
    required = set(JSON_SCHEMAS[POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION]["required"])
    _assert_exact_keys(
        report,
        required=required,
        allowed=required,
        label="policy window analysis",
    )
    identity = _require_object(report["identity"], "policy window analysis identity")
    expected_identity = {
        "access_stream_sha256",
        "bounded_decision_trace_sha256",
        "full_decision_trace_sha256",
        "bounded_evaluation_sha256",
        "full_evaluation_sha256",
        "bounded_run_manifest_sha256",
        "full_run_manifest_sha256",
        "geometry_sha256",
        "policy_id",
        "repository_commit",
        "capacity_bytes",
        "bounded_mode",
        "full_mode",
    }
    if set(identity) != expected_identity:
        raise ContractError("policy window analysis identity has invalid fields")
    for field in (
        "access_stream_sha256",
        "bounded_decision_trace_sha256",
        "full_decision_trace_sha256",
        "bounded_evaluation_sha256",
        "full_evaluation_sha256",
        "bounded_run_manifest_sha256",
        "full_run_manifest_sha256",
        "geometry_sha256",
    ):
        _require_sha256(identity[field], f"policy window analysis identity {field}")
    for field in ("policy_id", "repository_commit"):
        _require_string(identity[field], f"policy window analysis identity {field}")
    _require_int(identity["capacity_bytes"], "policy window analysis capacity_bytes", minimum=1)
    if identity["bounded_mode"] != "logical_production_bounded":
        raise ContractError("policy window analysis bounded mode is invalid")
    if identity["full_mode"] != "logical_full_resident":
        raise ContractError("policy window analysis full mode is invalid")

    alignment = _require_object(
        report["decision_alignment"],
        "policy window analysis decision alignment",
    )
    expected_alignment = {
        "common_decision_events",
        "same_victim_events",
        "different_victim_events",
        "bounded_only_events",
        "full_only_events",
        "first_divergence_event_seq",
        "different_victim_rate",
    }
    if set(alignment) != expected_alignment:
        raise ContractError("policy window analysis alignment has invalid fields")
    for field in (
        "common_decision_events",
        "same_victim_events",
        "different_victim_events",
        "bounded_only_events",
        "full_only_events",
    ):
        _require_int(alignment[field], f"policy window analysis {field}")
    if alignment["common_decision_events"] != (
        alignment["same_victim_events"] + alignment["different_victim_events"]
    ):
        raise ContractError("policy window analysis common decisions do not close")
    first_divergence = alignment["first_divergence_event_seq"]
    if first_divergence is not None:
        _require_int(first_divergence, "policy window analysis first divergence")
    rate = _require_number_or_none(
        alignment["different_victim_rate"],
        "policy window analysis different victim rate",
    )
    common = alignment["common_decision_events"]
    expected_rate = (
        alignment["different_victim_events"] / common if common else None
    )
    if (
        (rate is None) != (expected_rate is None)
        or rate is not None
        and (
            not math.isfinite(float(rate))
            or not 0.0 <= float(rate) <= 1.0
            or float(rate) != expected_rate
        )
    ):
        raise ContractError("policy window analysis different victim rate is invalid")
    has_divergence = bool(
        alignment["different_victim_events"]
        or alignment["bounded_only_events"]
        or alignment["full_only_events"]
    )
    if (first_divergence is not None) != has_divergence:
        raise ContractError("policy window analysis first divergence is inconsistent")
    _validate_window_mode_stats(report["bounded"], "policy window analysis bounded")
    _validate_window_mode_stats(report["full"], "policy window analysis full")
    if report["bounded"]["decision_count"] != (
        common + alignment["bounded_only_events"]
    ) or report["full"]["decision_count"] != (
        common + alignment["full_only_events"]
    ):
        raise ContractError("policy window analysis mode decision counts do not close")


def _validate_window_metric_snapshot(value: Any, label: str) -> None:
    value = _require_object(value, label)
    expected = {
        "eligible_prefix_tokens",
        "ordinary_hit_tokens",
        "ordinary_hit_rate",
        "continuous_prefix_hit_tokens",
        "continuous_prefix_hit_rate",
    }
    if set(value) != expected:
        raise ContractError(f"{label} has invalid fields")
    eligible = _require_int(value["eligible_prefix_tokens"], f"{label} eligible tokens")
    token_values: dict[str, int] = {}
    for field in ("ordinary_hit_tokens", "continuous_prefix_hit_tokens"):
        tokens = _require_int(value[field], f"{label} {field}")
        token_values[field] = tokens
        if tokens > eligible:
            raise ContractError(f"{label} {field} exceeds eligible tokens")
    if token_values["continuous_prefix_hit_tokens"] > token_values["ordinary_hit_tokens"]:
        raise ContractError(f"{label} continuous hits exceed ordinary hits")
    rate_token_fields = {
        "ordinary_hit_rate": "ordinary_hit_tokens",
        "continuous_prefix_hit_rate": "continuous_prefix_hit_tokens",
    }
    for field, token_field in rate_token_fields.items():
        rate = _require_number_or_none(value[field], f"{label} {field}")
        expected_rate = token_values[token_field] / eligible if eligible else None
        if (
            (rate is None) != (expected_rate is None)
            or rate is not None
            and (
                not math.isfinite(float(rate))
                or not 0.0 <= float(rate) <= 1.0
                or float(rate) != expected_rate
            )
        ):
            raise ContractError(f"{label} {field} is invalid")


def _validate_window_metric_comparison(value: Any, label: str) -> None:
    value = _require_object(value, label)
    if set(value) != {"bounded", "full", "deltas"}:
        raise ContractError(f"{label} has invalid fields")
    _validate_window_metric_snapshot(value["bounded"], f"{label} bounded")
    _validate_window_metric_snapshot(value["full"], f"{label} full")
    deltas = _require_object(value["deltas"], f"{label} deltas")
    expected_deltas = {
        "ordinary_hit_tokens",
        "ordinary_hit_rate",
        "continuous_prefix_hit_tokens",
        "continuous_prefix_hit_rate",
    }
    if set(deltas) != expected_deltas:
        raise ContractError(f"{label} deltas have invalid fields")
    for field, number in deltas.items():
        number = _require_number_or_none(number, f"{label} delta {field}")
        expected = (
            value["bounded"][field] - value["full"][field]
            if value["bounded"][field] is not None
            and value["full"][field] is not None
            else None
        )
        if (
            (number is None) != (expected is None)
            or number is not None
            and (not math.isfinite(float(number)) or number != expected)
        ):
            raise ContractError(f"{label} delta {field} is invalid")


def validate_policy_window_comparison(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "policy window comparison")
    _require_schema(
        report,
        POLICY_WINDOW_COMPARISON_SCHEMA_VERSION,
        "policy window comparison",
    )
    required = set(JSON_SCHEMAS[POLICY_WINDOW_COMPARISON_SCHEMA_VERSION]["required"])
    _assert_exact_keys(
        report,
        required=required,
        allowed=required,
        label="policy window comparison",
    )
    identity = _require_object(report["identity"], "policy window comparison identity")
    if set(identity) != {
        "window_analysis_sha256",
        "bounded_evaluation_sha256",
        "full_evaluation_sha256",
    }:
        raise ContractError("policy window comparison identity has invalid fields")
    for field in identity:
        _require_sha256(identity[field], f"policy window comparison identity {field}")
    _validate_window_metric_comparison(report["overall"], "policy window comparison overall")
    for dimension in ("by_phase", "by_scenario"):
        segments = _require_object(report[dimension], f"policy window comparison {dimension}")
        for name, comparison in segments.items():
            _require_string(name, f"policy window comparison {dimension} name")
            _validate_window_metric_comparison(
                comparison,
                f"policy window comparison {dimension}.{name}",
            )
    qualification = _require_object(
        report["qualification"],
        "policy window comparison qualification",
    )
    expected_qualification = {
        "same_authority",
        "cross_mode_diagnostic",
        "cost_available",
        "semantic_stable",
        "native_claim_eligible",
    }
    if set(qualification) != expected_qualification:
        raise ContractError("policy window comparison qualification has invalid fields")
    for field in qualification:
        _require_bool(qualification[field], f"policy window comparison {field}")
    if (
        not qualification["same_authority"]
        or not qualification["cross_mode_diagnostic"]
        or qualification["cost_available"]
        or qualification["native_claim_eligible"]
    ):
        raise ContractError(
            "cross-mode window comparison cannot qualify cost or a native claim"
        )
    warnings = report["warnings"]
    if not isinstance(warnings, list) or not all(
        isinstance(value, str) and value for value in warnings
    ):
        raise ContractError("policy window comparison warnings must be strings")


def validate_policy_alpha_selection(report: Mapping[str, Any]) -> None:
    report = _require_object(report, "policy alpha selection")
    _require_schema(
        report,
        POLICY_ALPHA_SELECTION_SCHEMA_VERSION,
        "policy alpha selection",
    )
    required = set(JSON_SCHEMAS[POLICY_ALPHA_SELECTION_SCHEMA_VERSION]["required"])
    _assert_exact_keys(
        report,
        required=required,
        allowed=required,
        label="policy alpha selection",
    )
    identity = _require_object(report["identity"], "policy alpha selection identity")
    if set(identity) != {
        "access_stream_sha256",
        "replay_mode",
        "capacity_bytes",
        "geometry_sha256",
        "evaluation_sha256_by_alpha",
        "repository_commit",
        "policy_id",
        "adapter_source_sha256",
        "selected_policy_config",
        "selected_run_manifest_sha256",
    }:
        raise ContractError("policy alpha selection identity has invalid fields")
    for field in (
        "access_stream_sha256",
        "geometry_sha256",
        "adapter_source_sha256",
        "selected_run_manifest_sha256",
    ):
        _require_sha256(identity[field], f"policy alpha selection identity {field}")
    for field in ("repository_commit", "policy_id"):
        _require_string(
            identity[field],
            f"policy alpha selection identity {field}",
        )
    _require_object(
        identity["selected_policy_config"],
        "policy alpha selection selected policy config",
    )
    if identity["replay_mode"] != "logical_production_bounded":
        raise ContractError("policy alpha selection requires bounded replay")
    _require_int(identity["capacity_bytes"], "policy alpha selection capacity_bytes", minimum=1)
    evaluation_shas = _require_object(
        identity["evaluation_sha256_by_alpha"],
        "policy alpha selection evaluation SHA map",
    )
    if set(evaluation_shas) != {"1", "2", "3"}:
        raise ContractError("policy alpha selection must bind alpha 1, 2, and 3")
    for alpha, digest in evaluation_shas.items():
        _require_sha256(digest, f"policy alpha selection alpha {alpha} SHA")
    ranking = report["ranking"]
    if not isinstance(ranking, list) or len(ranking) != 3:
        raise ContractError("policy alpha selection ranking must contain three rows")
    ranked_alphas: list[int] = []
    for row in ranking:
        row = _require_object(row, "policy alpha selection ranking row")
        if set(row) != {
            "alpha",
            "net_prefix_saved_us",
            "decision_cpu_p95_ns",
            "evaluation_sha256",
        }:
            raise ContractError("policy alpha selection ranking row has invalid fields")
        alpha = _require_int(row["alpha"], "policy alpha selection alpha", minimum=1)
        if alpha not in {1, 2, 3}:
            raise ContractError("policy alpha selection alpha is outside the frozen grid")
        ranked_alphas.append(alpha)
        for field in ("net_prefix_saved_us", "decision_cpu_p95_ns"):
            value = _require_number_or_none(row[field], f"policy alpha selection {field}")
            if value is None or not math.isfinite(float(value)):
                raise ContractError("policy alpha selection metrics must be finite")
        _require_sha256(
            row["evaluation_sha256"],
            "policy alpha selection evaluation SHA",
        )
        if row["evaluation_sha256"] != evaluation_shas[str(alpha)]:
            raise ContractError(
                "policy alpha selection ranking SHA differs from identity map"
            )
    if sorted(ranked_alphas) != [1, 2, 3]:
        raise ContractError("policy alpha selection ranking does not cover the grid")
    expected_ranking = sorted(
        ranking,
        key=lambda row: (
            -float(row["net_prefix_saved_us"]),
            float(row["decision_cpu_p95_ns"]),
            int(row["alpha"]),
        ),
    )
    if ranking != expected_ranking:
        raise ContractError(
            "policy alpha selection ranking does not follow the frozen rule"
        )
    selected_alpha = _require_int(
        report["selected_alpha"],
        "policy alpha selection selected_alpha",
        minimum=1,
    )
    if selected_alpha != ranking[0]["alpha"]:
        raise ContractError("policy alpha selection must select the first ranked alpha")
    if identity["selected_policy_config"].get("alpha") != selected_alpha:
        raise ContractError(
            "policy alpha selection config does not bind the selected alpha"
        )
    if report["selection_rule"] != (
        "max_net_prefix_saved_us_then_min_decision_cpu_p95_ns_then_min_alpha"
    ):
        raise ContractError("policy alpha selection rule is unsupported")


def validate_native_reference_snapshot(snapshot: Mapping[str, Any]) -> None:
    """Validate independent native decisions without admitting future outcomes."""
    snapshot = _require_object(snapshot, "native reference snapshot")
    _require_schema(
        snapshot,
        NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION,
        "native reference snapshot",
    )
    required = set(JSON_SCHEMAS[NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION]["required"])
    _assert_exact_keys(
        snapshot,
        required=required,
        allowed=required,
        label="native reference snapshot",
    )
    identity = _require_object(snapshot["identity"], "native reference snapshot identity")
    if set(identity) != {
        "run_id",
        "git_commit",
        "git_dirty",
        "model",
        "revision",
        "geometry",
        "capacity_blocks",
        "access_stream_sha256",
        "access_manifest_sha256",
        "native_events_sha256",
    }:
        raise ContractError("native reference snapshot identity has invalid fields")
    for field in ("run_id", "git_commit", "model", "revision"):
        _require_string(identity[field], f"native reference snapshot identity {field}")
    _require_bool(identity["git_dirty"], "native reference snapshot identity git_dirty")
    _require_object(identity["geometry"], "native reference snapshot identity geometry")
    _require_int(
        identity["capacity_blocks"],
        "native reference snapshot identity capacity_blocks",
        minimum=1,
    )
    for field in (
        "access_stream_sha256",
        "access_manifest_sha256",
        "native_events_sha256",
    ):
        _require_sha256(
            identity[field],
            f"native reference snapshot identity {field}",
        )
    authority = _require_object(
        snapshot["authority"],
        "native reference snapshot authority",
    )
    if set(authority) != {
        "model_revision_closed",
        "native_content_identity_closed",
        "native_ab_eligible",
        "missing_authorities",
    }:
        raise ContractError(
            "native reference snapshot authority has invalid fields"
        )
    for field in (
        "model_revision_closed",
        "native_content_identity_closed",
        "native_ab_eligible",
    ):
        _require_bool(
            authority[field],
            f"native reference snapshot authority {field}",
        )
    missing_authorities = authority["missing_authorities"]
    if (
        not isinstance(missing_authorities, list)
        or not missing_authorities
        or not all(
            isinstance(value, str) and value
            for value in missing_authorities
        )
        or authority["model_revision_closed"]
        or authority["native_content_identity_closed"]
        or authority["native_ab_eligible"]
    ):
        raise ContractError(
            "native reference snapshot must remain diagnostic until "
            "revision and native-content authorities are supplied"
        )
    decisions = snapshot["decisions"]
    if not isinstance(decisions, list) or not decisions:
        raise ContractError("native reference snapshot decisions must be a non-empty list")
    seen_ids: set[str] = set()
    last_seq = -1
    for decision in decisions:
        decision = _require_object(decision, "native reference decision")
        expected_fields = {
            "decision_id",
            "decision_seq",
            "step",
            "policy_mode",
            "required_free_blocks",
            "candidate_window_truncated",
            "resident_rows",
            "candidate_key_ids",
            "native_key_mapping",
            "policy_state",
            "proposed_key_ids",
            "selected_key_ids",
            "fallback_reason",
            "state_digest",
            "applied_key_ids",
        }
        if set(decision) != expected_fields:
            raise ContractError("native reference decision has invalid fields")
        decision_id = _require_string(decision["decision_id"], "native reference decision id")
        if decision_id in seen_ids:
            raise ContractError("native reference decision IDs must be unique")
        seen_ids.add(decision_id)
        sequence = _require_int(
            decision["decision_seq"],
            "native reference decision sequence",
        )
        if sequence != last_seq + 1:
            raise ContractError("native reference decision sequence must be contiguous")
        last_seq = sequence
        _require_int(decision["step"], "native reference decision step")
        _require_string(decision["policy_mode"], "native reference decision policy_mode")
        _require_int(
            decision["required_free_blocks"],
            "native reference decision required_free_blocks",
            minimum=1,
        )
        _require_bool(
            decision["candidate_window_truncated"],
            "native reference decision candidate_window_truncated",
        )
        resident_rows = decision["resident_rows"]
        if not isinstance(resident_rows, list) or not resident_rows:
            raise ContractError("native reference decision resident_rows must be non-empty")
        resident_ids: list[str] = []
        for resident in resident_rows:
            resident = _require_object(resident, "native reference resident")
            expected_resident_fields = {
                "native_key_id",
                "logical_content_id",
                "request_positions",
                "group_index",
                "logical_position",
                "logical_bytes",
                "token_count",
                "protected",
                "ref_count",
                "backing_tier",
                "in_flight",
                "eligible",
                "filter_reasons",
                "signals",
            }
            if set(resident) != expected_resident_fields:
                raise ContractError("native reference resident has invalid fields")
            native_key = _require_string(
                resident["native_key_id"],
                "native reference resident native_key_id",
            )
            resident_ids.append(native_key)
            if resident["logical_content_id"] is not None:
                _require_string(
                    resident["logical_content_id"],
                    "native reference resident logical_content_id",
                )
            positions = _require_object(
                resident["request_positions"],
                "native reference resident request_positions",
            )
            for request_id, position in positions.items():
                _require_string(request_id, "native reference resident request id")
                _require_int(position, "native reference resident request position")
            for field in ("group_index", "logical_position", "logical_bytes", "token_count"):
                if resident[field] is not None:
                    _require_int(
                        resident[field],
                        f"native reference resident {field}",
                    )
            _require_bool(resident["protected"], "native reference resident protected")
            _require_int(resident["ref_count"], "native reference resident ref_count")
            if resident["backing_tier"] is not None:
                _require_string(
                    resident["backing_tier"],
                    "native reference resident backing_tier",
                )
            _require_bool(resident["in_flight"], "native reference resident in_flight")
            _require_bool(resident["eligible"], "native reference resident eligible")
            reasons = resident["filter_reasons"]
            if not isinstance(reasons, list) or not all(
                isinstance(reason, str) and reason for reason in reasons
            ):
                raise ContractError("native reference resident filter_reasons are invalid")
            if resident["eligible"] == bool(reasons):
                raise ContractError("native reference resident eligibility and reasons disagree")
            _require_object(resident["signals"], "native reference resident signals")
        if len(resident_ids) != len(set(resident_ids)):
            raise ContractError("native reference resident keys must be unique")
        candidate_ids = decision["candidate_key_ids"]
        native_mapping = decision["native_key_mapping"]
        if not isinstance(native_mapping, list) or len(native_mapping) != len(resident_rows):
            raise ContractError("native reference key mapping must cover every resident")
        mapped_ids: list[str] = []
        mapping_by_id: dict[str, Mapping[str, Any]] = {}
        for mapping in native_mapping:
            mapping = _require_object(mapping, "native reference key mapping")
            if set(mapping) != {
                "native_key_id",
                "native_content_hash",
                "group_index",
                "request_positions",
                "last_request_binding",
                "logical_content_id",
                "mapping_status",
            }:
                raise ContractError("native reference key mapping has invalid fields")
            mapped_id = _require_string(
                mapping["native_key_id"],
                "native reference mapping native_key_id",
            )
            mapped_ids.append(mapped_id)
            mapping_by_id[mapped_id] = mapping
            _require_string(
                mapping["native_content_hash"],
                "native reference mapping native_content_hash",
            )
            _require_int(mapping["group_index"], "native reference mapping group_index")
            _require_object(
                mapping["request_positions"],
                "native reference mapping request_positions",
            )
            if mapping["last_request_binding"] is not None:
                binding = _require_object(
                    mapping["last_request_binding"],
                    "native reference mapping last_request_binding",
                )
                if set(binding) != {"request_id", "logical_position"}:
                    raise ContractError("native reference last_request_binding has invalid fields")
                _require_string(
                    binding["request_id"],
                    "native reference mapping request_id",
                )
                _require_int(
                    binding["logical_position"],
                    "native reference mapping logical_position",
                )
            _require_string(
                mapping["logical_content_id"],
                "native reference mapping logical_content_id",
            )
            if mapping["mapping_status"] != "resolved_from_access_stream":
                raise ContractError("native reference mapping must be resolved from access stream")
        if mapped_ids != resident_ids:
            raise ContractError("native reference key mapping order differs from residents")
        for resident in resident_rows:
            mapping = mapping_by_id[resident["native_key_id"]]
            if (
                resident["group_index"] != mapping["group_index"]
                or resident["logical_content_id"]
                != mapping["logical_content_id"]
                or dict(resident["request_positions"])
                != dict(mapping["request_positions"])
            ):
                raise ContractError(
                    "native reference resident differs from its access mapping authority"
                )
        proposed = decision["proposed_key_ids"]
        selected = decision["selected_key_ids"]
        applied = decision["applied_key_ids"]
        for label, values in (
            ("candidate", candidate_ids),
            ("proposed", proposed),
            ("selected", selected),
            ("applied", applied),
        ):
            if not isinstance(values, list) or len(values) != len(set(values)) or not all(
                isinstance(value, str) and value for value in values
            ):
                raise ContractError(f"native reference {label} keys are invalid")
        eligible_ids = [
            resident["native_key_id"]
            for resident in resident_rows
            if resident["eligible"]
        ]
        if candidate_ids != eligible_ids[: len(candidate_ids)]:
            raise ContractError("native reference candidate window does not preserve eligible order")
        if not set(proposed).issubset(candidate_ids) or not set(selected).issubset(candidate_ids):
            raise ContractError("native reference selected/proposed key is outside candidates")
        if len(selected) != decision["required_free_blocks"]:
            raise ContractError(
                "native reference selected count differs from required free blocks"
            )
        if decision["fallback_reason"] is None and proposed != selected:
            raise ContractError(
                "native reference fallback-free proposal differs from selection"
            )
        if applied != selected:
            raise ContractError("native reference decision does not close selected→applied")
        policy_state = _require_object(
            decision["policy_state"],
            "native reference decision policy_state",
        )
        if decision["fallback_reason"] is not None:
            _require_string(
                decision["fallback_reason"],
                "native reference decision fallback_reason",
            )
        state_digest = _require_sha256(
            decision["state_digest"],
            "native reference decision state_digest",
        )
        expected_state_digest = sha256_bytes(
            json.dumps(
                dict(policy_state),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if state_digest != expected_state_digest:
            raise ContractError("native reference decision state digest is invalid")
    ghost_stream = _require_object(
        snapshot["ghost_event_stream"],
        "native reference snapshot ghost_event_stream",
    )
    if set(ghost_stream) != {"sha256", "event_count", "audited_separately"}:
        raise ContractError("native reference ghost_event_stream has invalid fields")
    _require_sha256(ghost_stream["sha256"], "native reference ghost_event_stream sha256")
    _require_int(ghost_stream["event_count"], "native reference ghost_event_stream event_count")
    if ghost_stream["audited_separately"] is not True:
        raise ContractError("native reference ghost events must be audited separately")
    physical = _require_object(
        snapshot["physical_reconciliation"],
        "native reference snapshot physical_reconciliation",
    )
    if set(physical) != {"sha256", "policy_input"}:
        raise ContractError("native reference physical_reconciliation has invalid fields")
    if physical["sha256"] is not None:
        _require_sha256(
            physical["sha256"],
            "native reference physical_reconciliation sha256",
        )
    if physical["policy_input"] is not False:
        raise ContractError("future physical completion cannot be policy input")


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
