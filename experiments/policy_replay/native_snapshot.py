"""Normalize raw native decision telemetry and reproduce it independently."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.scoring.features import (
    SAVER_DIMS,
    TOKEN_BODY_BOUNDARY,
    TOKEN_PREFIX_BOUNDARY,
)
from src.saver.scoring.pace_learner import (
    pace_effective_pressure,
)
from src.saver.storage.base import Tier

from .contracts import (
    NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION,
    ContractError,
    jsonl_bytes,
    sha256_bytes,
    sha256_json,
    validate_access_stream,
    validate_native_reference_snapshot,
    validate_physical_reconciliation,
)


_DECISION_EVENT = "policy_eviction_decision"
_APPLIED_EVENT = "policy_eviction_applied"
_CLOSED_EVENT = "policy_eviction_decision_closed"
_GHOST_EVENTS = frozenset(
    {
        "ghost_hit",
        "ghost_feedback",
        "ftrl_update",
        "policy_ghost_feedback",
    }
)


def _state_digest(policy_state: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(policy_state),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def _frozen_process_identity(
    native_events: Sequence[Mapping[str, Any]],
) -> tuple[str, str, bool, str, int]:
    if not native_events:
        raise ContractError("native snapshot raw event stream is empty")
    if any(
        event.get("schema_version") != 4
        or not isinstance(event.get("run_id"), str)
        or not event["run_id"]
        or not isinstance(event.get("event"), str)
        or not event["event"]
        for event in native_events
    ):
        raise ContractError("native snapshot raw events lack the native envelope")
    run_ids = {
        str(event["run_id"])
        for event in native_events
        if isinstance(event.get("run_id"), str) and event["run_id"]
    }
    if len(run_ids) != 1:
        raise ContractError("native snapshot raw events must identify exactly one run")
    starts = [event for event in native_events if event.get("event") == "process_start"]
    if not starts:
        raise ContractError("native snapshot raw events lack process_start authority")
    if any(
        not isinstance(event.get("git_commit"), str)
        or not event["git_commit"]
        or not isinstance(event.get("git_dirty"), bool)
        or not isinstance(event.get("model_id"), str)
        or not event["model_id"]
        for event in starts
    ):
        raise ContractError("native process_start authority is incomplete")
    commits = {
        str(event["git_commit"])
        for event in starts
        if isinstance(event.get("git_commit"), str) and event["git_commit"]
    }
    models = {
        str(event["model_id"])
        for event in starts
        if isinstance(event.get("model_id"), str) and event["model_id"]
    }
    dirtiness = {
        bool(event["git_dirty"])
        for event in starts
        if isinstance(event.get("git_dirty"), bool)
    }
    if len(commits) != 1 or len(models) != 1 or dirtiness != {False}:
        raise ContractError(
            "native snapshot process authority requires one clean commit and model"
        )
    scheduler_starts = [
        event for event in starts if event.get("role") == "scheduler"
    ]
    scheduler_pids = {
        event.get("pid") for event in scheduler_starts
    }
    if (
        not scheduler_starts
        or len(scheduler_pids) != 1
        or isinstance(next(iter(scheduler_pids), None), bool)
        or not isinstance(next(iter(scheduler_pids), None), int)
        or next(iter(scheduler_pids)) <= 0
    ):
        raise ContractError(
            "native snapshot requires one scheduler process authority"
        )
    return (
        next(iter(run_ids)),
        next(iter(commits)),
        False,
        next(iter(models)),
        int(next(iter(scheduler_pids))),
    )


def _access_mapping(
    access_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    mapping: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in access_rows:
        key = (str(row["request_id"]), int(row["token_start"]))
        if key in mapping:
            raise ContractError("access stream duplicates request/token position")
        mapping[key] = row
    return mapping


def _resolve_native_mapping(
    mapping: Mapping[str, Any],
    *,
    access_by_position: Mapping[tuple[str, int], Mapping[str, Any]],
    block_tokens: int,
    row_bytes: int,
) -> tuple[dict[str, Any], str, int, int]:
    if not isinstance(mapping.get("native_key_id"), str) or not mapping["native_key_id"]:
        raise ContractError("native key mapping lacks native_key_id")
    group_index = mapping.get("group_index")
    if isinstance(group_index, bool) or not isinstance(group_index, int) or group_index < 0:
        raise ContractError("native key mapping has invalid group_index")
    positions = mapping.get("request_positions")
    if not isinstance(positions, Mapping):
        raise ContractError("native key mapping request_positions must be an object")
    if any(
        not isinstance(request_id, str)
        or not request_id
        or isinstance(position, bool)
        or not isinstance(position, int)
        or position < 0
        for request_id, position in positions.items()
    ):
        raise ContractError("native key mapping request_positions are invalid")
    native_content_hash = mapping.get("native_content_hash")
    if not isinstance(native_content_hash, str) or not native_content_hash:
        raise ContractError("native key mapping lacks native_content_hash")
    bindings = [
        (request_id, position)
        for request_id, position in positions.items()
        if isinstance(request_id, str)
        and request_id
        and isinstance(position, int)
        and not isinstance(position, bool)
        and position >= 0
    ]
    last_binding = mapping.get("last_request_binding")
    if not bindings and isinstance(last_binding, Mapping):
        request_id = last_binding.get("request_id")
        position = last_binding.get("logical_position")
        if (
            isinstance(request_id, str)
            and request_id
            and isinstance(position, int)
            and not isinstance(position, bool)
            and position >= 0
        ):
            bindings.append((request_id, position))
    if not bindings:
        raise ContractError("native key mapping has no request/position authority")
    matched_rows: list[Mapping[str, Any]] = []
    for request_id, logical_position in bindings:
        row = access_by_position.get(
            (request_id, logical_position * block_tokens)
        )
        if row is None:
            raise ContractError("native key mapping cannot join the frozen access stream")
        if group_index not in row["expected_group_indices"]:
            raise ContractError("native key mapping group is outside frozen geometry")
        matched_rows.append(row)
    logical_ids = {str(row["logical_content_id"]) for row in matched_rows}
    logical_positions = {
        int(row["token_start"]) // block_tokens for row in matched_rows
    }
    if len(logical_ids) != 1 or len(logical_positions) != 1:
        raise ContractError("native key mappings disagree on logical content identity")
    logical_content_id = next(iter(logical_ids))
    logical_position = next(iter(logical_positions))
    normalized = {
        "native_key_id": str(mapping["native_key_id"]),
        "native_content_hash": native_content_hash,
        "group_index": group_index,
        "request_positions": {
            str(request_id): int(position)
            for request_id, position in sorted(positions.items())
        },
        "last_request_binding": (
            {
                "request_id": str(last_binding["request_id"]),
                "logical_position": int(last_binding["logical_position"]),
            }
            if isinstance(last_binding, Mapping)
            else None
        ),
        "logical_content_id": logical_content_id,
        "mapping_status": "resolved_from_access_stream",
    }
    return normalized, logical_content_id, logical_position, row_bytes


def build_native_reference_snapshot(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    native_events: Sequence[Mapping[str, Any]],
    access_manifest_sha256: str,
    physical_reconciliation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Join raw scheduler telemetry to the frozen logical access authority."""
    validate_access_stream(access_rows, access_manifest)
    actual_access_manifest_sha256 = sha256_json(access_manifest)
    if access_manifest_sha256 != actual_access_manifest_sha256:
        raise ContractError(
            "native snapshot access manifest SHA differs from canonical authority"
        )
    (
        run_id,
        git_commit,
        git_dirty,
        model,
        scheduler_pid,
    ) = _frozen_process_identity(native_events)
    policy_events = [
        event
        for event in native_events
        if event.get("event")
        in {_DECISION_EVENT, _APPLIED_EVENT, _CLOSED_EVENT}
    ]
    if any(
        event.get("role") != "scheduler"
        or event.get("pid") != scheduler_pid
        for event in policy_events
    ):
        raise ContractError(
            "native policy decision lifecycle differs from scheduler authority"
        )
    geometry = dict(access_manifest["geometry"])
    if model != geometry["model"]:
        raise ContractError("native process model differs from access geometry")
    block_tokens = int(geometry["block_tokens"])
    row_bytes = int(geometry["row_bytes"])
    access_by_position = _access_mapping(access_rows)
    access_stream_sha256 = sha256_bytes(jsonl_bytes(access_rows))
    native_events_sha256 = sha256_bytes(jsonl_bytes(native_events))
    physical_reconciliation_sha256 = None
    if physical_reconciliation is not None:
        validate_physical_reconciliation(physical_reconciliation)
        physical_identity = physical_reconciliation["identity"]
        if (
            physical_reconciliation["summary"]["valid"] is not True
            or physical_identity["access_stream_sha256"]
            != access_stream_sha256
            or physical_identity["run_id"] != run_id
            or physical_identity["git_commit"] != git_commit
            or physical_identity["git_dirty"] != git_dirty
            or physical_identity["model_id"] != model
        ):
            raise ContractError(
                "physical reconciliation differs from native snapshot authority"
            )
        physical_reconciliation_sha256 = sha256_json(
            physical_reconciliation
        )

    decisions = [
        event for event in native_events if event.get("event") == _DECISION_EVENT
    ]
    closed_by_id: dict[str, Mapping[str, Any]] = {}
    applied_by_id: dict[str, list[Mapping[str, Any]]] = {}
    for event in native_events:
        if event.get("event") == _APPLIED_EVENT:
            decision_id = event.get("decision_id")
            if not isinstance(decision_id, str) or not decision_id:
                raise ContractError("native per-key applied event lacks decision_id")
            applied_by_id.setdefault(decision_id, []).append(event)
            continue
        if event.get("event") != _CLOSED_EVENT:
            continue
        decision_id = event.get("decision_id")
        if not isinstance(decision_id, str) or not decision_id:
            raise ContractError("native decision closure lacks decision_id")
        if decision_id in closed_by_id:
            raise ContractError("native decision has duplicate terminal closures")
        closed_by_id[decision_id] = event
    if not decisions:
        raise ContractError("native snapshot raw events contain no eviction decisions")

    normalized_decisions: list[dict[str, Any]] = []
    capacities: set[int] = set()
    seen_decision_ids: set[str] = set()
    for event in sorted(decisions, key=lambda row: int(row.get("decision_seq", -1))):
        if event.get("reference_snapshot_schema_version") != (
            NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION
        ):
            raise ContractError("native decision lacks reference snapshot schema")
        if event.get("future_gpu_or_ssd_completion_is_policy_input") is not False:
            raise ContractError("native decision admits future physical completion")
        failures = event.get("producer_invariant_failures")
        if not isinstance(failures, list) or failures:
            raise ContractError("native decision producer invariants did not pass")
        policy_state = event.get("policy_state")
        if not isinstance(policy_state, Mapping):
            raise ContractError("native decision lacks policy_state")
        if event.get("state_digest") != _state_digest(policy_state):
            raise ContractError("native decision state digest is invalid")
        producer_context = event.get("producer_context")
        if not isinstance(producer_context, Mapping):
            raise ContractError("native decision lacks producer context")
        if producer_context.get("run_id") not in {None, run_id}:
            raise ContractError("native decision producer run differs from raw authority")

        native_mapping = event.get("native_key_mapping")
        resident_rows = event.get("resident_rows")
        if not isinstance(native_mapping, list) or not isinstance(resident_rows, list):
            raise ContractError("native decision lacks resident mapping rows")
        if len(native_mapping) != len(resident_rows):
            raise ContractError("native decision resident and mapping lengths differ")
        normalized_mapping: list[dict[str, Any]] = []
        mapping_by_key: dict[str, tuple[str, int, int]] = {}
        for mapping in native_mapping:
            resolved, logical_id, logical_position, logical_bytes = _resolve_native_mapping(
                mapping,
                access_by_position=access_by_position,
                block_tokens=block_tokens,
                row_bytes=row_bytes,
            )
            key_id = resolved["native_key_id"]
            if key_id in mapping_by_key:
                raise ContractError("native decision maps one key more than once")
            mapping_by_key[key_id] = (
                logical_id,
                logical_position,
                logical_bytes,
            )
            normalized_mapping.append(resolved)

        normalized_residents: list[dict[str, Any]] = []
        for resident in resident_rows:
            if not isinstance(resident, Mapping):
                raise ContractError("native resident snapshot must be an object")
            key_id = resident.get("native_key_id")
            if key_id not in mapping_by_key:
                raise ContractError("native resident lacks a resolved mapping")
            logical_id, logical_position, logical_bytes = mapping_by_key[key_id]
            request_positions = resident.get("request_positions")
            filter_reasons = resident.get("filter_reasons")
            signals = resident.get("signals")
            if (
                not isinstance(request_positions, Mapping)
                or not isinstance(filter_reasons, list)
                or not all(isinstance(reason, str) and reason for reason in filter_reasons)
                or not isinstance(signals, Mapping)
                or not isinstance(resident.get("protected"), bool)
                or isinstance(resident.get("ref_count"), bool)
                or not isinstance(resident.get("ref_count"), int)
                or resident["ref_count"] < 0
                or not isinstance(resident.get("in_flight"), bool)
                or not isinstance(resident.get("eligible"), bool)
            ):
                raise ContractError("native resident snapshot has malformed evidence")
            normalized_residents.append(
                {
                    "native_key_id": str(key_id),
                    "logical_content_id": logical_id,
                    "request_positions": {
                        str(request_id): int(position)
                        for request_id, position in sorted(
                            dict(request_positions).items()
                        )
                    },
                    "group_index": int(resident["group_index"]),
                    "logical_position": logical_position,
                    "logical_bytes": logical_bytes,
                    "token_count": block_tokens,
                    "protected": bool(resident["protected"]),
                    "ref_count": int(resident["ref_count"]),
                    "backing_tier": resident["backing_tier"],
                    "in_flight": bool(resident["in_flight"]),
                    "eligible": bool(resident["eligible"]),
                    "filter_reasons": list(filter_reasons),
                    "signals": dict(signals),
                }
            )

        decision_id = str(event["decision_id"])
        if not decision_id or decision_id in seen_decision_ids:
            raise ContractError("native decisions must have unique non-empty IDs")
        seen_decision_ids.add(decision_id)
        closure = closed_by_id.pop(decision_id, None)
        if closure is None:
            raise ContractError("native decision lacks terminal applied closure")
        decision_timestamp = event.get("timestamp_ns")
        closure_timestamp = closure.get("timestamp_ns")
        if (
            isinstance(decision_timestamp, bool)
            or not isinstance(decision_timestamp, int)
            or isinstance(closure_timestamp, bool)
            or not isinstance(closure_timestamp, int)
            or closure_timestamp <= decision_timestamp
        ):
            raise ContractError(
                "native decision terminal closure must follow the decision"
            )
        if (
            closure.get("success") is not True
            or closure.get("application_status") != "closed"
            or closure.get("future_gpu_or_ssd_completion_is_policy_input") is not False
        ):
            raise ContractError("native decision terminal closure failed")
        selected_ids = list(event["selected_key_ids"])
        if list(closure.get("selected_key_ids", ())) != selected_ids:
            raise ContractError("native closure selected keys differ from decision")
        applied_ids = list(closure.get("applied_key_ids", ()))
        if applied_ids != selected_ids:
            raise ContractError("native closure does not preserve selected application order")
        applied_events = applied_by_id.pop(decision_id, [])
        if len(applied_events) != len(selected_ids):
            raise ContractError(
                "native decision lacks one per-key applied event for every selected key"
            )
        ordered_applied: list[tuple[int, Any]] = []
        seen_applied_indices: set[int] = set()
        for applied_event in applied_events:
            timestamp = applied_event.get("timestamp_ns")
            applied_index = applied_event.get("applied_index")
            applied_count = applied_event.get("expected_applied_count")
            if (
                applied_event.get("success") is not True
                or applied_event.get(
                    "future_gpu_or_ssd_completion_is_policy_input"
                )
                is not False
                or isinstance(timestamp, bool)
                or not isinstance(timestamp, int)
                or not decision_timestamp < timestamp < closure_timestamp
                or isinstance(applied_index, bool)
                or not isinstance(applied_index, int)
                or applied_index < 0
                or applied_index >= len(selected_ids)
                or applied_count != len(selected_ids)
            ):
                raise ContractError(
                    "native per-key applied event has invalid order or cardinality"
                )
            if applied_index in seen_applied_indices:
                raise ContractError("native per-key applied indices must be unique")
            seen_applied_indices.add(applied_index)
            ordered_applied.append((applied_index, applied_event.get("key_id")))
        ordered_applied_ids = [
            key_id
            for _index, key_id in sorted(ordered_applied)
            if isinstance(key_id, str) and key_id
        ]
        if (
            seen_applied_indices != set(range(len(selected_ids)))
            or ordered_applied_ids != selected_ids
        ):
            raise ContractError(
                "native per-key applied events do not close selected order"
            )
        capacity_blocks = int(event["capacity_blocks"])
        capacities.add(capacity_blocks)
        candidate_ids = event.get("candidate_key_ids")
        if not isinstance(candidate_ids, list):
            raise ContractError("native decision candidate IDs are malformed")
        expected_truncated = sum(
            bool(resident["eligible"]) for resident in normalized_residents
        ) > len(candidate_ids)
        if (
            not isinstance(event.get("candidate_window_truncated"), bool)
            or event["candidate_window_truncated"] != expected_truncated
            or event.get("eligible_candidate_count")
            != sum(bool(resident["eligible"]) for resident in normalized_residents)
        ):
            raise ContractError("native decision candidate truncation evidence is inconsistent")
        normalized_decisions.append(
            {
                "decision_id": decision_id,
                "decision_seq": int(event["decision_seq"]),
                "step": int(event["step"]),
                "policy_mode": str(event["policy_mode"]),
                "required_free_blocks": int(event["required_free_blocks"]),
                "candidate_window_truncated": bool(
                    event["candidate_window_truncated"]
                ),
                "resident_rows": normalized_residents,
                "candidate_key_ids": list(candidate_ids),
                "native_key_mapping": normalized_mapping,
                "policy_state": dict(policy_state),
                "proposed_key_ids": list(event["proposed_key_ids"]),
                "selected_key_ids": selected_ids,
                "fallback_reason": event["fallback_reason"],
                "state_digest": str(event["state_digest"]),
                "applied_key_ids": applied_ids,
            }
        )
    if closed_by_id:
        raise ContractError("native raw events contain an orphan decision closure")
    if applied_by_id:
        raise ContractError("native raw events contain orphan per-key applied events")
    if len(capacities) != 1:
        raise ContractError("native decisions disagree on capacity")

    ghost_events = sorted(
        [
            dict(event)
            for event in native_events
            if event.get("event") in _GHOST_EVENTS
            or "ghost" in str(event.get("feedback", "")).lower()
        ],
        key=lambda event: (
            int(event.get("timestamp_ns", 0)),
            int(event.get("pid", 0)),
            str(event.get("event", "")),
        ),
    )
    snapshot = {
        "schema_version": NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION,
        "identity": {
            "run_id": run_id,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "model": model,
            "revision": geometry["revision"],
            "geometry": geometry,
            "capacity_blocks": next(iter(capacities)),
            "access_stream_sha256": access_stream_sha256,
            "access_manifest_sha256": access_manifest_sha256,
            "native_events_sha256": native_events_sha256,
        },
        "decisions": normalized_decisions,
        "ghost_event_stream": {
            "sha256": sha256_bytes(jsonl_bytes(ghost_events)),
            "event_count": len(ghost_events),
            "audited_separately": True,
        },
        "physical_reconciliation": {
            "sha256": physical_reconciliation_sha256,
            "policy_input": False,
        },
        "authority": {
            "model_revision_closed": False,
            "native_content_identity_closed": False,
            "native_ab_eligible": False,
            "missing_authorities": [
                "runner/spec model revision and resolved config identity",
                "token-derived native content hash and namespace proof",
            ],
        },
    }
    validate_native_reference_snapshot(snapshot)
    return snapshot


def _restore_random_state(state: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        int(state["version"]),
        tuple(int(value) for value in state["internal_state"]),
        state["gauss_next"],
    )


def _reproduce_current_decision(decision: Mapping[str, Any]) -> list[str]:
    state = decision["policy_state"]
    if decision["policy_mode"] == "pace":
        return _reproduce_pace_decision(decision)
    if decision["policy_mode"] != "saver":
        raise ContractError("native reference replay has unsupported policy mode")
    engine_state = state.get("eviction_engine")
    ftrl_state = state.get("ftrl")
    if not isinstance(engine_state, Mapping) or not isinstance(ftrl_state, Mapping):
        raise ContractError("current SAVER snapshot lacks engine/FTRL state")
    if (
        state.get("selection_tier") != Tier.CPU.name
        or state.get("coordinator_step") != decision["step"]
        or ftrl_state.get("dimension_order") != list(SAVER_DIMS)
        or ftrl_state.get("group_boundaries")
        != {
            "prefix_end": TOKEN_PREFIX_BOUNDARY,
            "body_end": TOKEN_BODY_BOUNDARY,
        }
        or engine_state.get("requested_victims")
        != decision["required_free_blocks"]
        or engine_state.get("candidate_count")
        != len(decision["candidate_key_ids"])
    ):
        raise ContractError("native snapshot engine identity differs from replay code")
    ghost_state = state.get("ghost")
    if (
        not isinstance(ghost_state, Mapping)
        or ghost_state.get("registry_included") is not False
        or ghost_state.get("registry_required_for_current_decision") is not False
        or ghost_state.get("event_stream_audited_separately") is not True
    ):
        raise ContractError("native snapshot ghost-state boundary is invalid")
    engine = SAVEREvictionEngine(
        sample_size=int(engine_state["sample_size"]),
        update_interval=int(engine_state["update_interval"]),
        cold_start_steps=int(engine_state["cold_start_steps"]),
        exploration_rate=float(engine_state["exploration_rate"]),
        ftrl_eta=float(ftrl_state["eta"]),
        ftrl_num_groups=int(ftrl_state["num_groups"]),
        shared_state=False,
        random_seed=0,
    )
    engine.ftrl.uniform_prior = float(ftrl_state["uniform_prior"])
    engine.ftrl.min_weight = float(ftrl_state["min_weight"])
    engine.ftrl.prior_recovery_rate = float(ftrl_state["prior_recovery_rate"])
    for index in range(engine.ftrl.num_groups):
        weights = ftrl_state["weights"][f"group_{index}"]
        engine.ftrl.weights[index] = np.asarray(weights, dtype=float)
    engine._eviction_counter = int(engine_state["eviction_counter"])
    engine._current_step = int(engine_state["engine_current_step"])
    rng = state.get("rng")
    if isinstance(rng, Mapping) and rng.get("required") is True:
        random_state = rng.get("state")
        if not isinstance(random_state, Mapping):
            raise ContractError("native snapshot requires unavailable RNG state")
        engine._random = random.Random()
        engine._random.setstate(_restore_random_state(random_state))

    resident_by_id = {
        resident["native_key_id"]: resident for resident in decision["resident_rows"]
    }
    candidates: list[tuple[str, dict[str, Any]]] = []
    for key_id in decision["candidate_key_ids"]:
        signals = resident_by_id[key_id]["signals"]
        if not isinstance(signals, Mapping) or "token_start" not in signals:
            raise ContractError("native candidate lacks complete PolicySignals")
        step = int(decision["step"])
        recency = int(signals["recency_steps"])
        candidates.append(
            (
                key_id,
                {
                    "token_start": int(signals["token_start"]),
                    "token_count": int(signals["token_count"]),
                    "last_access_step": max(0, step - recency),
                    "access_count": int(signals["access_count"]),
                    "ref_count": int(signals["ref_count"]),
                    "shared_prefix_degree": int(signals["shared_prefix_degree"]),
                    "dependent_count": int(signals["dependent_count"]),
                    "is_complete": bool(signals["is_complete"]),
                },
            )
        )
    return engine.select_victims(
        candidates,
        int(decision["required_free_blocks"]),
        Tier.CPU,
        current_step=int(decision["step"]),
    )


def _reproduce_pace_decision(decision: Mapping[str, Any]) -> list[str]:
    """Reproduce one independent Ghost-PACE pre-decision snapshot."""

    state = decision["policy_state"]
    engine_state = state.get("eviction_engine")
    pace_state = state.get("pace")
    ghost_state = state.get("ghost")
    if not all(
        isinstance(value, Mapping)
        for value in (engine_state, pace_state, ghost_state)
    ):
        raise ContractError("native PACE snapshot lacks engine/learner state")
    if (
        state.get("policy_mode") != "pace"
        or state.get("selection_tier") != Tier.CPU.name
        or state.get("coordinator_step") != decision["step"]
        or state.get("ftrl") is not None
        or engine_state.get("snapshot_version")
        != PACEEvictionEngine.snapshot_version
        or engine_state.get("algorithm") != PACEEvictionEngine.algorithm
        or engine_state.get("selection_contract")
        != PACEEvictionEngine.selection_contract
        or engine_state.get("ghost_key_scope")
        != PACEEvictionEngine.ghost_key_scope
        or engine_state.get("scoring_contract")
        != PACEEvictionEngine.scoring_contract
        or engine_state.get("compiled_state_contract")
        != PACEEvictionEngine.compiled_state_contract
        or engine_state.get("requested_victims")
        != decision["required_free_blocks"]
        or engine_state.get("candidate_count")
        != len(decision["candidate_key_ids"])
        or ghost_state.get("registry_included") is not False
        or ghost_state.get("registry_required_for_current_decision") is not False
        or ghost_state.get("event_stream_audited_separately") is not True
    ):
        raise ContractError("native PACE snapshot identity differs from replay code")
    pressure_available = pace_state.get("pressure_available")
    pressure = pace_state.get("pressure")
    if not isinstance(pressure_available, bool) or not isinstance(
        pressure, (int, float)
    ) or isinstance(pressure, bool) or not np.isfinite(float(pressure)):
        raise ContractError("native PACE pressure snapshot is invalid")
    pressure_components = pace_state.get("pressure_components")
    expected_component_fields = {
        "cpu_pressure",
        "recent_cpu_miss_ewma",
        "sample_count",
        "incomplete_logical_observation_count",
        "pending_incomplete_logical_observation_count",
        "source",
    }
    if (
        not isinstance(pressure_components, Mapping)
        or set(pressure_components) != expected_component_fields
        or pressure_components.get("source")
        != (
            "complete_logical_cpu_miss_ewma_0.05_with_"
            "cpu_occupancy_floor_0.15"
        )
    ):
        raise ContractError("native PACE pressure components are invalid")

    def optional_unit(name: str) -> float | None:
        value = pressure_components[name]
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ContractError(f"native PACE {name} is invalid")
        return float(value)

    cpu_pressure = optional_unit("cpu_pressure")
    miss_pressure = optional_unit("recent_cpu_miss_ewma")
    for name in (
        "sample_count",
        "incomplete_logical_observation_count",
        "pending_incomplete_logical_observation_count",
    ):
        value = pressure_components[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractError(f"native PACE {name} is invalid")
    if (pressure_components["sample_count"] == 0) != (miss_pressure is None):
        raise ContractError("native PACE miss pressure availability is inconsistent")
    expected_pressure_available = cpu_pressure is not None or miss_pressure is not None
    expected_pressure = pace_effective_pressure(cpu_pressure, miss_pressure)
    if (
        pressure_available != expected_pressure_available
        or not np.isclose(
            float(pressure), expected_pressure, rtol=1e-12, atol=1e-12
        )
    ):
        raise ContractError("native PACE effective pressure does not close components")
    ghost_snapshot_fields = {
        "max_registry",
        "feedback_half_life_steps",
        "min_feedback_weight",
        "registry_entry_count",
        "total_evictions",
        "total_recalls",
        "censored_recalls",
        "registry_overflow_evictions",
        "overwritten_evictions",
        "last_feedback_weight",
    }
    if not ghost_snapshot_fields.issubset(ghost_state):
        raise ContractError("native PACE Ghost snapshot is incomplete")
    reconstructed_engine_snapshot = {
        "snapshot_version": engine_state.get("snapshot_version"),
        "algorithm": engine_state.get("algorithm"),
        "selection_contract": engine_state.get("selection_contract"),
        "ghost_key_scope": engine_state.get("ghost_key_scope"),
        "scoring_contract": engine_state.get("scoring_contract"),
        "compiled_state_contract": engine_state.get(
            "compiled_state_contract"
        ),
        "pressure_available": pressure_available,
        "pressure": float(pressure),
        "weights": pace_state.get("weights"),
        "compiled_weights": pace_state.get("compiled_weights"),
        "learner": pace_state.get("learner"),
        "pressure_episode": pace_state.get("pressure_episode"),
        "expert_selector": pace_state.get("expert_selector"),
        "chain_credit": pace_state.get("chain_credit"),
        "last_applied_prefix_break_feedback": pace_state.get(
            "last_applied_prefix_break_feedback"
        ),
        "lru_bypass_pressure": pace_state.get("lru_bypass_pressure"),
        "ghost": {
            name: ghost_state[name] for name in ghost_snapshot_fields
        },
        "selection_count": engine_state.get("selection_count"),
        "fallback_count": engine_state.get("fallback_count"),
        "lru_bypass_count": engine_state.get("lru_bypass_count"),
        "pending_proposal_count": engine_state.get(
            "pending_proposal_count"
        ),
        "current_step": engine_state.get("current_step"),
    }
    try:
        engine = PACEEvictionEngine.from_snapshot(
            reconstructed_engine_snapshot,
            selection_only=True,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("native PACE engine snapshot is invalid") from exc
    expected_kv_groups = state.get("expected_kv_groups", 1)
    if (
        isinstance(expected_kv_groups, bool)
        or not isinstance(expected_kv_groups, int)
        or expected_kv_groups <= 0
    ):
        raise ContractError("native PACE KV-group geometry is invalid")

    resident_by_id = {
        resident["native_key_id"]: resident
        for resident in decision["resident_rows"]
    }
    candidates: list[tuple[str, dict[str, Any]]] = []
    for key_id in decision["candidate_key_ids"]:
        resident = resident_by_id[key_id]
        signals = resident["signals"]
        if not isinstance(signals, Mapping) or "token_start" not in signals:
            raise ContractError("native PACE candidate lacks PolicySignals")
        logical_content_id = resident.get("logical_content_id")
        if logical_content_id is None:
            # Direct pre-materialization unit snapshots are single-group only.
            # Formal materialized snapshots always carry the access-authority
            # logical ID and are validated by the outer snapshot contract.
            if expected_kv_groups != 1:
                raise ContractError(
                    "native multi-group PACE candidate lacks logical identity"
                )
            logical_content_id = key_id
        if not isinstance(logical_content_id, str) or not logical_content_id:
            raise ContractError("native PACE logical identity is invalid")
        group_index = resident.get("group_index", 0)
        if (
            isinstance(group_index, bool)
            or not isinstance(group_index, int)
            or not 0 <= group_index < expected_kv_groups
        ):
            raise ContractError("native PACE physical group index is invalid")
        step = int(decision["step"])
        recency = signals.get("recency_steps")
        if type(recency) is not int or not 0 <= recency <= step:
            raise ContractError("native PACE recency signal is invalid")
        last_access_step = step - recency
        try:
            raw_state = signals["pace_compiled_raw_state"]
            expected_raw_fields = {
                "token_start",
                "token_count",
                "access_count",
                "reuse_count",
                "shared_prefix_degree",
                "dependent_count",
                "is_complete",
                "position_known",
            }
            if not isinstance(raw_state, Mapping) or set(raw_state) != (
                expected_raw_fields
            ):
                raise ValueError("compiled raw state fields are invalid")
            raw_protection = dict(raw_state)
            outer_raw_state = {
                "token_start": signals.get("token_start"),
                "token_count": signals.get("token_count"),
                "access_count": signals.get("access_count"),
                "reuse_count": signals.get("reuse_count"),
                "shared_prefix_degree": signals.get(
                    "shared_prefix_degree"
                ),
                "dependent_count": signals.get("dependent_count"),
                "is_complete": signals.get("is_complete"),
                "position_known": signals.get("pace_position_known"),
            }
            if any(
                type(raw_protection[name]) is not type(outer_raw_state[name])
                or raw_protection[name] != outer_raw_state[name]
                for name in expected_raw_fields
            ):
                raise ContractError(
                    "native PACE raw candidate state does not close outer "
                    "PolicySignals"
                )
            expected_compiled = engine.compile_candidate_state(raw_protection)
        except ContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(
                "native PACE raw candidate signals are invalid"
            ) from exc
        captured_compiled = {
            "pace_compiled_contract": signals.get(
                "pace_compiled_contract"
            ),
            "pace_compiled_only": signals.get("pace_compiled_only"),
            "pace_reuse_tier": signals.get("pace_reuse_tier"),
            "pace_frontier_tier": signals.get("pace_frontier_tier"),
        }
        if captured_compiled != expected_compiled:
            raise ContractError(
                "native PACE compiled candidate state does not close raw signals"
            )
        candidates.append(
            (
                key_id,
                {
                    "last_access_step": last_access_step,
                    "logical_content_id": logical_content_id,
                    "group_index": group_index,
                    "expected_kv_groups": expected_kv_groups,
                    **captured_compiled,
                },
            )
        )
    return engine.select_victims(
        candidates,
        int(decision["required_free_blocks"]),
        Tier.CPU,
        current_step=int(decision["step"]),
        pressure=(float(pressure) if pressure_available else None),
        compiled_weights=engine.compiled_weights(
            float(pressure) if pressure_available else None
        ),
    )


def reproduce_native_reference_snapshot(
    snapshot: Mapping[str, Any],
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    native_events: Sequence[Mapping[str, Any]],
    access_manifest_sha256: str,
    physical_reconciliation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reproduce every independent LRU/current-SAVER native selection."""
    validate_native_reference_snapshot(snapshot)
    expected_physical_sha = snapshot["physical_reconciliation"]["sha256"]
    if expected_physical_sha is None:
        if physical_reconciliation is not None:
            raise ContractError(
                "reference snapshot does not bind a physical reconciliation"
            )
    elif physical_reconciliation is None:
        raise ContractError(
            "reference replay requires the bound physical reconciliation"
        )
    elif sha256_json(physical_reconciliation) != expected_physical_sha:
        raise ContractError(
            "physical reconciliation differs from snapshot authority"
        )
    rebuilt = build_native_reference_snapshot(
        access_rows=access_rows,
        access_manifest=access_manifest,
        native_events=native_events,
        access_manifest_sha256=access_manifest_sha256,
        physical_reconciliation=physical_reconciliation,
    )
    if sha256_bytes(
        json.dumps(
            rebuilt,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ) != sha256_bytes(
        json.dumps(
            dict(snapshot),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ):
        raise ContractError(
            "native reference snapshot differs from raw/access authority"
        )
    records: list[dict[str, Any]] = []
    for decision in snapshot["decisions"]:
        if decision["fallback_reason"] is not None:
            raise ContractError("native reference replay does not accept fallback decisions")
        if decision["policy_mode"] == "lru":
            reproduced = list(
                decision["candidate_key_ids"][
                    : int(decision["required_free_blocks"])
                ]
            )
        else:
            reproduced = _reproduce_current_decision(decision)
        proposed = list(decision["proposed_key_ids"])
        selected = list(decision["selected_key_ids"])
        matched = reproduced == proposed == selected
        records.append(
            {
                "decision_id": decision["decision_id"],
                "reproduced_key_ids": reproduced,
                "proposed_key_ids": proposed,
                "selected_key_ids": selected,
                "matched": matched,
                "state_digest": decision["state_digest"],
            }
        )
    matched_count = sum(record["matched"] for record in records)
    return {
        "snapshot_schema_version": NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION,
        "decision_count": len(records),
        "matched_decision_count": matched_count,
        "match_rate": matched_count / len(records),
        "valid": matched_count == len(records),
        "authority_qualified": snapshot["authority"][
            "native_ab_eligible"
        ],
        "records": records,
    }
