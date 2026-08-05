"""Streaming, analysis-only replay for explicit incoming admission actions."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.saver.scoring.pace_learner import PrefixBreakOutcomeTracker
from src.saver.scoring.prefix_admission import (
    AdaptivePrefixAdmission,
    AdmissionCandidate,
    PREFIX_ADMISSION_CONTRACT,
    PREFIX_ADMISSION_POLICY_ID,
    PREFIX_ADMISSION_WINDOW,
)

from .admission_contract import (
    ADMISSION_BASELINE_REPLAY_MODE,
    ADMISSION_EVALUATION_SCHEMA_VERSION,
    ADMISSION_REPLAY_MODE,
    validate_admission_evaluation,
)
from .contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    ContractError,
    canonical_json_bytes,
    sha256_json,
)
from .replay import AccessEvent


LRU_ADMISSION_REFERENCE_POLICY_ID = "lru-reference.v1"
LRU_ADMISSION_REFERENCE_CONTRACT = "legacy-replacement-default-admit.v1"


@dataclass
class _ResidentBlock:
    logical_content_id: str
    logical_bytes: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    last_access_event_seq: int
    access_count: int

    def as_candidate(self) -> AdmissionCandidate:
        return AdmissionCandidate(
            content_id=self.logical_content_id,
            logical_bytes=self.logical_bytes,
            last_access_event_seq=self.last_access_event_seq,
            access_count=self.access_count,
        )


@dataclass
class _Segment:
    request_ids: set[str] = field(default_factory=set)
    eligible_prefix_tokens: int = 0
    ordinary_hit_tokens: int = 0
    continuous_prefix_hit_tokens: int = 0

    def add(
        self,
        *,
        request_id: str,
        token_count: int,
        hit: bool,
        continuous_hit: bool,
    ) -> None:
        self.request_ids.add(request_id)
        self.eligible_prefix_tokens += token_count
        if hit:
            self.ordinary_hit_tokens += token_count
        if continuous_hit:
            self.continuous_prefix_hit_tokens += token_count

    def as_row(self) -> dict[str, int | float | None]:
        eligible = self.eligible_prefix_tokens
        return {
            "request_count": len(self.request_ids),
            "eligible_prefix_tokens": eligible,
            "ordinary_hit_tokens": self.ordinary_hit_tokens,
            "continuous_prefix_hit_tokens": self.continuous_prefix_hit_tokens,
            "ordinary_hit_rate": (
                self.ordinary_hit_tokens / eligible if eligible else None
            ),
            "continuous_prefix_hit_rate": (
                self.continuous_prefix_hit_tokens / eligible
                if eligible
                else None
            ),
        }


def _percentile(values: Sequence[int], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _timing_row(values: Sequence[int], *, scope: str) -> dict[str, Any]:
    total = sum(values)
    return {
        "scope": scope,
        "count": len(values),
        "sum_ns": total,
        "mean_ns": total / len(values) if values else None,
        "p50_ns": _percentile(values, 0.50),
        "p95_ns": _percentile(values, 0.95),
        "p99_ns": _percentile(values, 0.99),
    }


class _AccessStreamAudit:
    """One-pass equivalent of the stable access-stream invariants."""

    def __init__(self, manifest: Mapping[str, Any]) -> None:
        if not isinstance(manifest, Mapping):
            raise ContractError("admission access manifest must be an object")
        required = {
            "schema_version",
            "trace_identity",
            "geometry",
            "event_count",
            "access_stream_sha256",
        }
        if not required <= set(manifest) or set(manifest) - (
            required | {"generator", "input_manifest_sha256"}
        ):
            raise ContractError("admission access manifest shape is invalid")
        if manifest["schema_version"] != ACCESS_STREAM_SCHEMA_VERSION:
            raise ContractError("admission access manifest schema is unsupported")
        geometry = manifest["geometry"]
        trace = manifest["trace_identity"]
        if not isinstance(geometry, Mapping) or not isinstance(trace, Mapping):
            raise ContractError("admission access identity is invalid")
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
            raise ContractError("admission geometry identity is invalid")
        if (
            type(geometry["block_tokens"]) is not int
            or type(geometry["kv_group_count"]) is not int
            or type(geometry["row_bytes"]) is not int
            or type(geometry["logical_block_bytes"]) is not int
            or min(
                geometry["block_tokens"],
                geometry["kv_group_count"],
                geometry["row_bytes"],
                geometry["logical_block_bytes"],
            )
            <= 0
            or geometry["logical_block_bytes"]
            != geometry["row_bytes"] * geometry["kv_group_count"]
            or geometry["logical_content_id_algorithm"]
            != "saver.policy-content-chain-sha256.v1"
            or geometry["tokenizer"] != trace.get("tokenizer")
        ):
            raise ContractError("admission geometry values are invalid")
        for field in (
            "trace_sha256",
            "trace_schema_version",
            "request_order_sha256",
            "arrival_identity_sha256",
        ):
            if not isinstance(trace.get(field), str) or not trace[field]:
                raise ContractError(f"admission trace identity {field} is invalid")
        if type(trace.get("request_count")) is not int or trace["request_count"] < 0:
            raise ContractError("admission trace request count is invalid")
        if type(manifest["event_count"]) is not int or manifest["event_count"] < 0:
            raise ContractError("admission manifest event count is invalid")

        self.manifest = manifest
        self.geometry = geometry
        self.trace = trace
        self._hasher = hashlib.sha256()
        self.event_count = 0
        self.last_arrival = -1
        self.current_request_id: str | None = None
        self.closed_request_ids: set[str] = set()
        self.request_order: list[str] = []
        self.request_arrivals: dict[str, int] = {}
        self.request_tokens: dict[str, int] = {}
        self.arrival_identity: list[dict[str, Any]] = []

    def observe(self, row: Mapping[str, Any]) -> AccessEvent:
        event = AccessEvent.from_row(row)
        geometry = self.geometry
        if (
            event.event_seq != self.event_count
            or event.arrival_offset_us < self.last_arrival
            or event.token_count != geometry["block_tokens"]
            or event.token_start % geometry["block_tokens"]
            or event.expected_group_indices
            != tuple(range(geometry["kv_group_count"]))
            or event.logical_bytes != geometry["logical_block_bytes"]
        ):
            raise ContractError("admission access stream differs from frozen geometry/order")
        request_id = event.request_id
        if request_id != self.current_request_id:
            if request_id in self.closed_request_ids:
                raise ContractError("admission request rows must remain contiguous")
            if self.current_request_id is not None:
                self.closed_request_ids.add(self.current_request_id)
            self.current_request_id = request_id
        if request_id not in self.request_arrivals:
            self.request_order.append(request_id)
            self.request_arrivals[request_id] = event.arrival_offset_us
            self.request_tokens[request_id] = 0
            self.arrival_identity.append(
                {
                    "request_id": request_id,
                    "arrival_offset_us": event.arrival_offset_us,
                }
            )
        if event.arrival_offset_us != self.request_arrivals[request_id]:
            raise ContractError("admission request arrival changes within a request")
        if event.token_start != self.request_tokens[request_id]:
            raise ContractError("admission request token positions are not contiguous")
        self.request_tokens[request_id] += event.token_count
        self._hasher.update(canonical_json_bytes(dict(row)))
        self.event_count += 1
        self.last_arrival = event.arrival_offset_us
        return event

    def finish(self) -> dict[str, Any]:
        if self.event_count != self.manifest["event_count"]:
            raise ContractError("admission access event count differs from manifest")
        access_sha = self._hasher.hexdigest()
        if access_sha != self.manifest["access_stream_sha256"]:
            raise ContractError("admission access SHA differs from manifest")
        if len(self.request_order) != self.trace["request_count"]:
            raise ContractError("admission request count differs from trace identity")
        if sha256_json(self.request_order) != self.trace["request_order_sha256"]:
            raise ContractError("admission request order differs from trace identity")
        if sha256_json(self.arrival_identity) != self.trace["arrival_identity_sha256"]:
            raise ContractError("admission arrival identity differs from trace identity")
        return {
            "access_stream_sha256": access_sha,
            "event_count": self.event_count,
            "request_count": len(self.request_order),
            "max_request_tokens": max(self.request_tokens.values(), default=0),
        }


def replay_admission_stream(
    access_rows: Iterable[Mapping[str, Any]],
    *,
    access_manifest: Mapping[str, Any],
    access_manifest_sha256: str,
    capacity_bytes: int,
    policy: AdaptivePrefixAdmission | None,
    policy_source_sha256: str,
    repository_clean: bool,
) -> dict[str, Any]:
    """Replay once and retain only bounded state, timings, and metric reducers."""
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("admission replay capacity must be positive")
    if not isinstance(repository_clean, bool):
        raise ContractError("admission repository cleanliness must be observed")
    if (
        not isinstance(policy_source_sha256, str)
        or len(policy_source_sha256) != 64
    ):
        raise ContractError("admission policy source SHA is invalid")

    audit = _AccessStreamAudit(access_manifest)
    resident: OrderedDict[str, _ResidentBlock] = OrderedDict()
    used_bytes = 0
    overall = _Segment()
    by_phase: dict[str, _Segment] = {}
    by_scenario: dict[str, _Segment] = {}
    prefix_tracker = PrefixBreakOutcomeTracker()
    current_request_id: str | None = None
    current_generation = -1
    current_prefix_open = True
    retired_request_ids: set[str] = set()
    last_event_seq = -1

    logical_hits = 0
    logical_misses = 0
    capacity_conflicts = 0
    admit_count = 0
    reject_count = 0
    conflict_admit_count = 0
    no_conflict_admit_count = 0
    adaptive_admit_count = 0
    adaptive_reject_count = 0
    evicted_bytes = 0
    max_candidate_window = 0
    reason_counts: Counter[str] = Counter()
    adaptive_by_scenario: Counter[str] = Counter()
    decision_timings: list[int] = []
    policy_timings: list[int] = []
    semantic_hasher = hashlib.sha256()

    def finish_request(event_seq: int) -> None:
        nonlocal current_request_id, current_generation
        if current_request_id is None:
            return
        finish = prefix_tracker.finish(
            current_request_id,
            generation=current_generation,
        )
        if policy is not None:
            started = time.perf_counter_ns()
            policy.finish_chain(
                current_generation,
                event_seq=event_seq,
                commit_allowed=finish.commit,
            )
            policy_timings.append(time.perf_counter_ns() - started)
        for aborted_generation, _reason in prefix_tracker.drain_aborted_generations():
            if aborted_generation != current_generation and policy is not None:
                raise ContractError(
                    "admission prefix tracker aborted an unknown generation"
                )
        retired_request_ids.add(current_request_id)

    for row in access_rows:
        event = audit.observe(row)
        last_event_seq = event.event_seq
        if event.logical_bytes > capacity_bytes:
            raise ContractError("admission incoming block exceeds replay capacity")
        if event.request_id != current_request_id:
            if event.request_id in retired_request_ids:
                raise ContractError("admission request rows are non-contiguous")
            finish_request(max(0, event.event_seq - 1))
            current_request_id = event.request_id
            current_generation = prefix_tracker.start(event.request_id)
            current_prefix_open = True

        metadata = event.metadata
        phase = str(metadata.get("phase", "unknown"))
        scenario = str(metadata.get("scenario", "unknown"))
        existing = resident.get(event.logical_content_id)
        hit = existing is not None
        continuous_hit = hit and current_prefix_open
        if not hit:
            current_prefix_open = False
        for segment in (
            overall,
            by_phase.setdefault(phase, _Segment()),
            by_scenario.setdefault(scenario, _Segment()),
        ):
            segment.add(
                request_id=event.request_id,
                token_count=event.token_count,
                hit=hit,
                continuous_hit=continuous_hit,
            )

        for group_index, _group in enumerate(event.expected_group_indices):
            prefix_tracker.observe_group_result(
                event.request_id,
                event.logical_content_id,
                generation=current_generation,
                logical_position=event.token_start // event.token_count,
                group_index=group_index,
                expected_groups=len(event.expected_group_indices),
                missed=not hit,
            )
        completed = prefix_tracker.consume_result(
            event.request_id,
            event.logical_content_id,
            generation=current_generation,
        )

        if hit:
            assert existing is not None
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.token_count != event.token_count
                or existing.expected_group_indices != event.expected_group_indices
            ):
                raise ContractError("admission resident geometry changed")
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            resident.move_to_end(event.logical_content_id)
            logical_hits += 1
            if policy is not None:
                started = time.perf_counter_ns()
                policy.commit_hit(event.logical_content_id, event_seq=event.event_seq)
                policy_timings.append(time.perf_counter_ns() - started)
        else:
            logical_misses += 1
            required_free = max(
                0,
                used_bytes + event.logical_bytes - capacity_bytes,
            )
            conflict = required_free > 0
            action_started = time.perf_counter_ns()
            candidates = tuple(
                block.as_candidate()
                for block in itertools.islice(
                    resident.values(), PREFIX_ADMISSION_WINDOW
                )
            )
            max_candidate_window = max(max_candidate_window, len(candidates))
            if policy is None:
                plan = None
                action = "admit"
                reason = (
                    "legacy_policy_default_admit_lru"
                    if conflict
                    else "no_capacity_conflict_admit"
                )
                incoming_frequency = victim_frequency = 0
                action_scores = (1.0, 0.0)
                victim_id = candidates[0].content_id if conflict else None
            else:
                plan = policy.plan_admission(
                    AdmissionCandidate(
                        content_id=event.logical_content_id,
                        logical_bytes=event.logical_bytes,
                        last_access_event_seq=event.event_seq,
                        access_count=1,
                    ),
                    candidates,
                    event_seq=event.event_seq,
                    capacity_conflict=conflict,
                    required_free_bytes=required_free,
                    cpu_pressure=used_bytes / capacity_bytes,
                )
                action = plan.action
                reason = plan.reason
                incoming_frequency = plan.incoming_frequency
                victim_frequency = plan.victim_frequency
                action_scores = plan.action_scores
                victim_id = plan.victim_id

            evicted_ids: tuple[str, ...] = ()
            inserted = action == "admit"
            if conflict and action == "admit":
                if victim_id is None or victim_id not in resident:
                    raise ContractError("admission LRU victim is unavailable")
                if resident[victim_id].logical_bytes < required_free:
                    raise ContractError("admission requires multiple LRU victims")
                evicted_ids = (victim_id,)
            if policy is not None:
                assert plan is not None
                policy.commit_admission(
                    plan,
                    action=action,
                    evicted_ids=evicted_ids,
                    inserted=inserted,
                    success=True,
                )
            if evicted_ids:
                victim = resident.pop(evicted_ids[0])
                used_bytes -= victim.logical_bytes
                evicted_bytes += victim.logical_bytes
            if inserted:
                resident[event.logical_content_id] = _ResidentBlock(
                    logical_content_id=event.logical_content_id,
                    logical_bytes=event.logical_bytes,
                    token_count=event.token_count,
                    expected_group_indices=event.expected_group_indices,
                    last_access_event_seq=event.event_seq,
                    access_count=1,
                )
                used_bytes += event.logical_bytes
            action_elapsed = time.perf_counter_ns() - action_started
            policy_timings.append(action_elapsed)
            if conflict:
                decision_timings.append(action_elapsed)
                capacity_conflicts += 1
            if action == "admit":
                admit_count += 1
                if conflict:
                    conflict_admit_count += 1
                else:
                    no_conflict_admit_count += 1
            else:
                reject_count += 1
            if reason.startswith("adaptive_"):
                adaptive_by_scenario[scenario] += 1
                if action == "admit":
                    adaptive_admit_count += 1
                else:
                    adaptive_reject_count += 1
            reason_counts[reason] += 1
            if used_bytes > capacity_bytes:
                raise ContractError("admission replay exceeded logical capacity")
            if conflict:
                semantic_hasher.update(
                    canonical_json_bytes(
                        {
                            "event_seq": event.event_seq,
                            "incoming_id": event.logical_content_id,
                            "victim_id": victim_id,
                            "action": action,
                            "reason": reason,
                            "incoming_frequency": incoming_frequency,
                            "victim_frequency": victim_frequency,
                            "action_scores": list(action_scores),
                            "candidate_window_count": len(candidates),
                        }
                    )
                )

        if policy is not None:
            started = time.perf_counter_ns()
            policy.stage_completed_access(
                current_generation,
                content_id=event.logical_content_id,
                event_seq=event.event_seq,
                access_role=completed.access_role,
                prefix_break_recall=completed.prefix_break_recall,
                missed=not hit,
            )
            policy_timings.append(time.perf_counter_ns() - started)

    if current_request_id is not None:
        finish_request(last_event_seq)
    access_summary = audit.finish()
    if used_bytes != sum(block.logical_bytes for block in resident.values()):
        raise ContractError("admission resident byte accounting does not close")

    if policy is None:
        policy_id = LRU_ADMISSION_REFERENCE_POLICY_ID
        scoring_contract = LRU_ADMISSION_REFERENCE_CONTRACT
        policy_state: dict[str, Any] = {
            "policy_id": policy_id,
            "scoring_contract": scoring_contract,
            "analysis_only": True,
            "resident_count": len(resident),
            "resident_cap": 455,
            "eviction_ghost_count": 0,
            "eviction_ghost_cap": 512,
            "rejection_ghost_count": 0,
            "rejection_ghost_cap": 512,
            "recent_history_count": 0,
            "recent_history_cap": 4096,
            "pending_observation_count": 0,
            "pending_generation_count": 0,
            "pending_cap": 2048,
            "pending_plan_id": None,
        }
    else:
        policy_id = PREFIX_ADMISSION_POLICY_ID
        scoring_contract = PREFIX_ADMISSION_CONTRACT
        policy_state = policy.snapshot()
        if policy_state["resident_count"] != len(resident):
            raise ContractError("admission core and evaluator resident counts differ")

    report = {
        "schema_version": ADMISSION_EVALUATION_SCHEMA_VERSION,
        "identity": {
            "access_stream_sha256": access_summary["access_stream_sha256"],
            "access_manifest_sha256": access_manifest_sha256,
            "geometry_sha256": sha256_json(access_manifest["geometry"]),
            "policy_source_sha256": policy_source_sha256,
            "decision_semantic_sha256": semantic_hasher.hexdigest(),
            "policy_id": policy_id,
            "scoring_contract": scoring_contract,
            "trace_role": "calibration",
            "admission_replay_mode": ADMISSION_REPLAY_MODE,
            "baseline_replay_mode": ADMISSION_BASELINE_REPLAY_MODE,
            "capacity_bytes": capacity_bytes,
        },
        "metrics": {
            "overall": overall.as_row(),
            "by_phase": {
                name: segment.as_row()
                for name, segment in sorted(by_phase.items())
            },
            "by_scenario": {
                name: segment.as_row()
                for name, segment in sorted(by_scenario.items())
            },
            "admission": {
                "event_count": access_summary["event_count"],
                "logical_hits": logical_hits,
                "logical_misses": logical_misses,
                "capacity_conflicts": capacity_conflicts,
                "admit_count": admit_count,
                "reject_count": reject_count,
                "conflict_admit_count": conflict_admit_count,
                "no_conflict_admit_count": no_conflict_admit_count,
                "adaptive_admit_count": adaptive_admit_count,
                "adaptive_reject_count": adaptive_reject_count,
                "fallback_count": 0,
                "evicted_bytes": evicted_bytes,
                "final_resident_bytes": used_bytes,
                "final_resident_count": len(resident),
                "max_candidate_window": max_candidate_window,
                "reason_counts": dict(sorted(reason_counts.items())),
                "adaptive_decisions_by_scenario": {
                    name: adaptive_by_scenario[name]
                    for name in sorted(by_scenario)
                },
                "max_request_tokens": access_summary["max_request_tokens"],
            },
            "decision_timing": _timing_row(
                decision_timings,
                scope="capacity_conflict_admission_total_wall",
            ),
            "policy_overhead": _timing_row(
                policy_timings,
                scope="all_admission_core_actions_and_terminal_feedback_wall",
            ),
        },
        "policy_state": policy_state,
        "qualification": {
            "analysis_only": True,
            "oracle_policy": False,
            "repository_clean": repository_clean,
            "fallback_free": True,
            "streaming_summary_only": True,
            "heldout_authorized": False,
            "native_ab_authorized": False,
        },
    }
    validate_admission_evaluation(report)
    return report


def iter_access_jsonl(path: Any) -> Iterable[dict[str, Any]]:
    """Yield access rows without materializing the artifact."""
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"cannot open admission access stream: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(
                    f"invalid admission access JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ContractError(
                    f"admission access row {line_number} must be an object"
                )
            yield row


__all__ = [
    "LRU_ADMISSION_REFERENCE_CONTRACT",
    "LRU_ADMISSION_REFERENCE_POLICY_ID",
    "iter_access_jsonl",
    "replay_admission_stream",
]
