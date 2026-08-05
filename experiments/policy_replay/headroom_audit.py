"""Compact analysis-only LRU versus Belady headroom audit.

The audit owns a summary-only resident loop.  Future next-use information is
used directly by the two oracle analyses and is never wrapped in or passed to
an eviction policy object.
"""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import ContractError, load_jsonl, validate_access_stream, write_json
from .materialize import load_access_artifact
from .replay import (
    FULL_RESIDENT,
    PRODUCTION_BOUNDED,
    AccessEvent,
    _ResidentBlock,
)


HEADROOM_AUDIT_SCHEMA_VERSION = "saver.analysis-policy-headroom.v2"
LMCACHE_LOOKUP_HASH_INPUT_CONTRACT = "analysis-only.lmcache-lookup-hash.v1"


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
                self.continuous_prefix_hit_tokens / eligible if eligible else None
            ),
        }


@dataclass
class _Metrics:
    overall: _Segment = field(default_factory=_Segment)
    by_phase: dict[str, _Segment] = field(default_factory=dict)
    by_scenario: dict[str, _Segment] = field(default_factory=dict)

    def add(self, event: AccessEvent, *, hit: bool, continuous_hit: bool) -> None:
        phase = str(event.metadata.get("phase", "unknown"))
        scenario = str(event.metadata.get("scenario", "unknown"))
        for segment in (
            self.overall,
            self.by_phase.setdefault(phase, _Segment()),
            self.by_scenario.setdefault(scenario, _Segment()),
        ):
            segment.add(
                request_id=event.request_id,
                token_count=event.token_count,
                hit=hit,
                continuous_hit=continuous_hit,
            )

    def as_row(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_row(),
            "by_phase": {
                name: segment.as_row()
                for name, segment in sorted(self.by_phase.items())
            },
            "by_scenario": {
                name: segment.as_row()
                for name, segment in sorted(self.by_scenario.items())
            },
        }


def _lru_victims(
    candidates: Sequence[_ResidentBlock],
    required_free_bytes: int,
) -> tuple[str, ...]:
    selected: list[str] = []
    released = 0
    for candidate in candidates:
        selected.append(candidate.logical_content_id)
        released += candidate.logical_bytes
        if released >= required_free_bytes:
            return tuple(selected)
    raise ContractError("headroom audit resident set cannot satisfy capacity")


def _belady_victims(
    candidates: Sequence[_ResidentBlock],
    required_free_bytes: int,
    next_use_by_content: Mapping[str, int | None],
) -> tuple[str, ...]:
    def rank(candidate: _ResidentBlock) -> tuple[float, str]:
        next_use = next_use_by_content.get(candidate.logical_content_id)
        return (
            -(next_use if next_use is not None else math.inf),
            candidate.logical_content_id,
        )

    ranked = sorted(
        candidates,
        key=rank,
    )
    if ranked and ranked[0].logical_bytes >= required_free_bytes:
        return (ranked[0].logical_content_id,)
    return _lru_victims(ranked, required_free_bytes)


def _prefix_future_victims(
    candidates: Sequence[_ResidentBlock],
    required_free_bytes: int,
    prefix_priority_by_content: Mapping[str, tuple[int, int] | None],
) -> tuple[str, ...]:
    """Use future request distance and prefix position inside the bounded window."""

    def rank(candidate: _ResidentBlock) -> tuple[int, int, int, str]:
        priority = prefix_priority_by_content.get(candidate.logical_content_id)
        if priority is None:
            return (0, 0, 0, candidate.logical_content_id)
        request_ordinal, token_start = priority
        return (1, -token_start, -request_ordinal, candidate.logical_content_id)

    ranked = sorted(candidates, key=rank)
    if ranked and ranked[0].logical_bytes >= required_free_bytes:
        return (ranked[0].logical_content_id,)
    return _lru_victims(ranked, required_free_bytes)


@dataclass
class _AuditState:
    method: str
    capacity_bytes: int
    resident: OrderedDict[str, _ResidentBlock] = field(default_factory=OrderedDict)
    used_bytes: int = 0
    decision_count: int = 0
    non_lru_decision_count: int = 0
    non_lru_victim_count: int = 0
    truncated_decision_count: int = 0
    max_candidate_count: int = 0
    decision_pressure_sum: float = 0.0
    decision_pressure_min: float | None = None
    decision_pressure_max: float | None = None
    access_count: int = 0
    hit_access_count: int = 0
    evicted_victim_count: int = 0
    recalled_eviction_count: int = 0
    prefix_break_recall_count: int = 0
    scatter_recall_count: int = 0
    recalled_evictions_by_phase: Counter[str] = field(default_factory=Counter)
    prefix_break_recalls_by_phase: Counter[str] = field(default_factory=Counter)
    scatter_recalls_by_phase: Counter[str] = field(default_factory=Counter)
    pending_eviction_content_ids: set[str] = field(default_factory=set)
    prefix_open_by_request: dict[str, bool] = field(default_factory=dict)
    metrics: _Metrics = field(default_factory=_Metrics)

    def _candidates(
        self,
        event: AccessEvent,
        required_free_bytes: int,
    ) -> tuple[Sequence[_ResidentBlock], bool]:
        if self.method == "full_resident_belady":
            return tuple(self.resident.values()), False

        all_residents = tuple(self.resident.values())
        group_count = len(event.expected_group_indices)
        row_bytes, remainder = divmod(event.logical_bytes, group_count)
        if remainder:
            raise ContractError(
                "logical block bytes are not divisible by frozen KV-group count"
            )
        requested_physical_victims = math.ceil(required_free_bytes / row_bytes)
        physical_candidate_limit = max(64, 4 * requested_physical_victims)
        logical_candidate_limit = physical_candidate_limit // group_count
        if logical_candidate_limit <= 0:
            raise ContractError(
                "physical candidate window cannot contain one complete logical KV group"
            )
        window = all_residents[:logical_candidate_limit]
        if sum(block.logical_bytes for block in window) < required_free_bytes:
            raise ContractError(
                "production physical-key candidate window cannot free required bytes"
            )
        return window, len(window) < len(all_residents)

    def observe(
        self,
        event: AccessEvent,
        *,
        next_use_by_content: Mapping[str, int | None],
        prefix_priority_by_content: Mapping[str, tuple[int, int] | None],
    ) -> None:
        prefix_open = self.prefix_open_by_request.setdefault(event.request_id, True)
        existing = self.resident.get(event.logical_content_id)
        hit = existing is not None
        self.access_count += 1
        self.hit_access_count += int(hit)
        if not hit and event.logical_content_id in self.pending_eviction_content_ids:
            self.pending_eviction_content_ids.remove(event.logical_content_id)
            self.recalled_eviction_count += 1
            phase = str(event.metadata.get("phase", "unknown"))
            self.recalled_evictions_by_phase[phase] += 1
            if prefix_open:
                self.prefix_break_recall_count += 1
                self.prefix_break_recalls_by_phase[phase] += 1
            else:
                self.scatter_recall_count += 1
                self.scatter_recalls_by_phase[phase] += 1
        self.metrics.add(
            event,
            hit=hit,
            continuous_hit=hit and prefix_open,
        )
        if not hit:
            self.prefix_open_by_request[event.request_id] = False
        if existing is not None:
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.token_count != event.token_count
                or existing.expected_group_indices != event.expected_group_indices
            ):
                raise ContractError(
                    "one logical content ID changes geometry during headroom audit"
                )
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            self.resident.move_to_end(event.logical_content_id)
            return

        required_free_bytes = max(
            0,
            self.used_bytes + event.logical_bytes - self.capacity_bytes,
        )
        if required_free_bytes:
            candidates, truncated = self._candidates(event, required_free_bytes)
            lru_selected = _lru_victims(candidates, required_free_bytes)
            if self.method == "lru":
                selected = lru_selected
            elif self.method == "bounded_prefix_future":
                selected = _prefix_future_victims(
                    candidates,
                    required_free_bytes,
                    prefix_priority_by_content,
                )
            else:
                selected = _belady_victims(
                    candidates,
                    required_free_bytes,
                    next_use_by_content,
                )
            lru_set = set(lru_selected)
            self.non_lru_decision_count += int(tuple(selected) != lru_selected)
            self.non_lru_victim_count += sum(
                content_id not in lru_set for content_id in selected
            )
            self.decision_count += 1
            self.truncated_decision_count += int(truncated)
            self.max_candidate_count = max(self.max_candidate_count, len(candidates))
            pressure = self.used_bytes / self.capacity_bytes
            self.decision_pressure_sum += pressure
            self.decision_pressure_min = (
                pressure
                if self.decision_pressure_min is None
                else min(self.decision_pressure_min, pressure)
            )
            self.decision_pressure_max = (
                pressure
                if self.decision_pressure_max is None
                else max(self.decision_pressure_max, pressure)
            )
            for content_id in selected:
                self.evicted_victim_count += 1
                self.pending_eviction_content_ids.add(content_id)
                self.used_bytes -= self.resident.pop(content_id).logical_bytes

        self.resident[event.logical_content_id] = _ResidentBlock(
            logical_content_id=event.logical_content_id,
            logical_bytes=event.logical_bytes,
            token_count=event.token_count,
            expected_group_indices=event.expected_group_indices,
            last_access_event_seq=event.event_seq,
            access_count=1,
        )
        self.used_bytes += event.logical_bytes
        if self.used_bytes > self.capacity_bytes:
            raise ContractError("headroom audit resident bytes exceed capacity")

    def as_row(
        self,
        *,
        uses_future_information: bool,
        replay_mode: str,
    ) -> dict[str, Any]:
        miss_access_count = self.access_count - self.hit_access_count
        return {
            "analysis_only": True,
            "uses_future_information": uses_future_information,
            "replay_mode": replay_mode,
            "access_count": self.access_count,
            "hit_access_count": self.hit_access_count,
            "miss_access_count": miss_access_count,
            "miss_access_rate": (
                miss_access_count / self.access_count if self.access_count else None
            ),
            "decision_count": self.decision_count,
            "decision_access_rate": (
                self.decision_count / self.access_count if self.access_count else None
            ),
            "non_lru_decision_count": self.non_lru_decision_count,
            "non_lru_victim_count": self.non_lru_victim_count,
            "candidate_window_truncated_decision_count": self.truncated_decision_count,
            "max_candidate_count": self.max_candidate_count,
            "decision_resident_pressure": {
                "source": "decision_pre_insert_resident_bytes_over_capacity_bytes",
                "mean": (
                    self.decision_pressure_sum / self.decision_count
                    if self.decision_count
                    else None
                ),
                "min": self.decision_pressure_min,
                "max": self.decision_pressure_max,
            },
            "eviction_feedback": {
                "evicted_victim_count": self.evicted_victim_count,
                "recalled_eviction_count": self.recalled_eviction_count,
                "prefix_break_recall_count": self.prefix_break_recall_count,
                "scatter_recall_count": self.scatter_recall_count,
                "unrecalled_active_count": len(self.pending_eviction_content_ids),
                "prefix_break_per_evicted_victim": (
                    self.prefix_break_recall_count / self.evicted_victim_count
                    if self.evicted_victim_count
                    else None
                ),
                "prefix_break_share_of_recalls": (
                    self.prefix_break_recall_count / self.recalled_eviction_count
                    if self.recalled_eviction_count
                    else None
                ),
                "by_phase": {
                    phase: {
                        "recalled_eviction_count": self.recalled_evictions_by_phase[
                            phase
                        ],
                        "prefix_break_recall_count": self.prefix_break_recalls_by_phase[
                            phase
                        ],
                        "scatter_recall_count": self.scatter_recalls_by_phase[phase],
                    }
                    for phase in sorted(self.recalled_evictions_by_phase)
                },
            },
            "metrics": self.metrics.as_row(),
        }


def _next_use_after(events: Sequence[AccessEvent]) -> list[int | None]:
    next_use: list[int | None] = [None] * len(events)
    next_event_by_content: dict[str, int] = {}
    for event in reversed(events):
        next_use[event.event_seq] = next_event_by_content.get(
            event.logical_content_id
        )
        next_event_by_content[event.logical_content_id] = event.event_seq
    return next_use


def _next_prefix_priority_after(
    events: Sequence[AccessEvent],
) -> list[tuple[int, int] | None]:
    request_ordinals: dict[str, int] = {}
    for event in events:
        request_ordinals.setdefault(event.request_id, len(request_ordinals))
    next_priority: list[tuple[int, int] | None] = [None] * len(events)
    next_by_content: dict[str, tuple[int, int]] = {}
    for event in reversed(events):
        next_priority[event.event_seq] = next_by_content.get(event.logical_content_id)
        next_by_content[event.logical_content_id] = (
            request_ordinals[event.request_id],
            event.token_start,
        )
    return next_priority


def _segment_delta(
    lru: Mapping[str, Any], oracle: Mapping[str, Any]
) -> dict[str, int | float | None]:
    ordinary_tokens = int(oracle["ordinary_hit_tokens"]) - int(
        lru["ordinary_hit_tokens"]
    )
    continuous_tokens = int(oracle["continuous_prefix_hit_tokens"]) - int(
        lru["continuous_prefix_hit_tokens"]
    )
    lru_miss_tokens = int(lru["eligible_prefix_tokens"]) - int(
        lru["ordinary_hit_tokens"]
    )
    lru_ordinary_rate = lru["ordinary_hit_rate"]
    oracle_ordinary_rate = oracle["ordinary_hit_rate"]
    lru_continuous_rate = lru["continuous_prefix_hit_rate"]
    oracle_continuous_rate = oracle["continuous_prefix_hit_rate"]
    return {
        "ordinary_hit_tokens": ordinary_tokens,
        "ordinary_hit_rate_pp": (
            None
            if lru_ordinary_rate is None or oracle_ordinary_rate is None
            else 100.0
            * (float(oracle_ordinary_rate) - float(lru_ordinary_rate))
        ),
        "continuous_prefix_hit_tokens": continuous_tokens,
        "continuous_prefix_hit_rate_pp": (
            None
            if lru_continuous_rate is None or oracle_continuous_rate is None
            else 100.0
            * (float(oracle_continuous_rate) - float(lru_continuous_rate))
        ),
        "lru_miss_tokens": lru_miss_tokens,
        "lru_miss_token_reduction_tokens": ordinary_tokens,
        "lru_miss_token_reduction_rate": (
            ordinary_tokens / lru_miss_tokens if lru_miss_tokens else None
        ),
    }


def _metric_deltas(
    lru_metrics: Mapping[str, Any], oracle_metrics: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "overall": _segment_delta(
            lru_metrics["overall"], oracle_metrics["overall"]
        )
    }
    for dimension in ("by_phase", "by_scenario"):
        lru_segments = lru_metrics[dimension]
        oracle_segments = oracle_metrics[dimension]
        if set(lru_segments) != set(oracle_segments):
            raise ContractError(f"headroom {dimension} keys differ between methods")
        result[dimension] = {
            name: _segment_delta(lru_segments[name], oracle_segments[name])
            for name in sorted(lru_segments)
        }
    return result


def _build_headroom_summary(
    events: Sequence[AccessEvent],
    *,
    capacity_bytes: int,
    input_summary: Mapping[str, Any],
    kv_group_count: int,
) -> dict[str, Any]:
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("headroom capacity_bytes must be a positive integer")

    for event in events:
        if event.logical_bytes > capacity_bytes:
            raise ContractError(
                f"event {event.event_seq} logical block exceeds headroom capacity"
            )

    next_use = _next_use_after(events)
    next_prefix_priority = _next_prefix_priority_after(events)
    next_use_by_content: dict[str, int | None] = {}
    prefix_priority_by_content: dict[str, tuple[int, int] | None] = {}
    states = {
        name: _AuditState(name, capacity_bytes)
        for name in (
            "lru",
            "bounded_belady",
            "bounded_prefix_future",
            "full_resident_belady",
        )
    }
    for event in events:
        next_use_by_content[event.logical_content_id] = next_use[event.event_seq]
        prefix_priority_by_content[event.logical_content_id] = next_prefix_priority[
            event.event_seq
        ]
        for state in states.values():
            state.observe(
                event,
                next_use_by_content=next_use_by_content,
                prefix_priority_by_content=prefix_priority_by_content,
            )

    results = {
        "lru": states["lru"].as_row(
            uses_future_information=False,
            replay_mode=PRODUCTION_BOUNDED,
        ),
        "bounded_belady": states["bounded_belady"].as_row(
            uses_future_information=True,
            replay_mode=PRODUCTION_BOUNDED,
        ),
        "bounded_prefix_future": states["bounded_prefix_future"].as_row(
            uses_future_information=True,
            replay_mode=PRODUCTION_BOUNDED,
        ),
        "full_resident_belady": states["full_resident_belady"].as_row(
            uses_future_information=True,
            replay_mode=FULL_RESIDENT,
        ),
    }
    lru_metrics = results["lru"]["metrics"]
    return {
        "schema_version": HEADROOM_AUDIT_SCHEMA_VERSION,
        "analysis_only": True,
        "input": dict(input_summary),
        "bounded_candidate_window": {
            "candidate_window_unit": "physical_key",
            "minimum_physical_candidate_limit": 64,
            "selection_rule": "max(64,4*n)_physical_then_complete_logical_groups",
            "kv_group_count": kv_group_count,
        },
        "results": results,
        "deltas_vs_lru": {
            name: _metric_deltas(lru_metrics, results[name]["metrics"])
            for name in (
                "bounded_belady",
                "bounded_prefix_future",
                "full_resident_belady",
            )
        },
        "claim_boundary": {
            "analysis_only": True,
            "future_oracle": True,
            "oracle_objective": (
                "ordinary_hit_belady_next_use_and_"
                "bounded_future_request_prefix_position"
            ),
            "continuous_prefix_mathematical_upper_bound": False,
            "bounded_prefix_future_is_greedy_control": True,
            "oracle_passed_to_policy": False,
            "decision_trace_emitted": False,
            "native_performance": False,
        },
    }


def build_headroom_audit(
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    *,
    capacity_bytes: int,
) -> dict[str, Any]:
    """Build one summary-only LRU/bounded/full Belady comparison."""
    validate_access_stream(access_rows, access_manifest)
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("headroom capacity_bytes must be a positive integer")
    events = [AccessEvent.from_row(row) for row in access_rows]
    geometry = access_manifest["geometry"]
    return _build_headroom_summary(
        events,
        capacity_bytes=capacity_bytes,
        input_summary={
            "access_schema_version": access_manifest["schema_version"],
            "trace_identity": access_manifest["trace_identity"],
            "event_count": len(events),
            "capacity_bytes": capacity_bytes,
            "geometry": {
                field: geometry[field]
                for field in (
                    "block_tokens",
                    "kv_group_count",
                    "row_bytes",
                    "logical_block_bytes",
                )
            },
        },
        kv_group_count=geometry["kv_group_count"],
    )


def adapt_lmcache_trace(
    trace_rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[AccessEvent, ...], dict[str, Any]]:
    """Adapt LMCache prompt lookup hashes to policy replay access events."""
    if not trace_rows:
        raise ContractError("LMCache lookup-hash trace must contain requests")

    try:
        requests = sorted(trace_rows, key=lambda row: row["timestamp"])
    except (KeyError, TypeError) as exc:
        raise ContractError("LMCache trace rows need sortable timestamps") from exc

    events: list[AccessEvent] = []
    ignored_non_prompt_hash_count = 0
    logical_bytes_by_content: dict[str, int] = {}
    observed_block_bytes: set[int] = set()
    observed_block_tokens: set[int] = set()
    for request_index, row in enumerate(requests):
        try:
            request_id = str(row["request_id"])
            chunk_size = int(row["chunk_size"])
            prompt_tokens = int(
                row["prompt_tokens"] if "prompt_tokens" in row else row["seq_len"]
            )
            chunk_hashes = row["chunk_hashes"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(
                f"LMCache trace request {request_index} misses a usable required field"
            ) from exc
        if not request_id or chunk_size <= 0 or prompt_tokens < 0:
            raise ContractError(
                f"LMCache trace request {request_index} has invalid request geometry"
            )
        if not isinstance(chunk_hashes, list):
            raise ContractError(
                f"LMCache trace request {request_index} chunk_hashes must be a list"
            )
        prompt_hashes = chunk_hashes[: prompt_tokens // chunk_size]
        if len(prompt_hashes) != prompt_tokens // chunk_size:
            raise ContractError(
                f"LMCache trace request {request_index} has fewer hashes than prompt chunks"
            )
        ignored_non_prompt_hash_count += len(chunk_hashes) - len(prompt_hashes)
        metadata = {
            field: row[field]
            for field in (
                "phase",
                "scenario",
                "tenant_id",
                "namespace",
                "model_route",
                "resource_pool",
            )
            if field in row
        }
        try:
            block_bytes = int(row.get("block_bytes", 1))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                f"LMCache trace request {request_index} has invalid block_bytes"
            ) from exc
        if block_bytes <= 0:
            raise ContractError(
                f"LMCache trace request {request_index} has invalid block_bytes"
            )
        observed_block_bytes.add(block_bytes)
        observed_block_tokens.add(chunk_size)
        for chunk_index, chunk_hash in enumerate(prompt_hashes):
            content_id = str(chunk_hash)
            previous_bytes = logical_bytes_by_content.setdefault(
                content_id, block_bytes
            )
            if previous_bytes != block_bytes:
                raise ContractError(
                    "one LMCache content ID changes logical block bytes"
                )
            events.append(
                AccessEvent(
                    event_seq=len(events),
                    request_id=request_id,
                    arrival_offset_us=request_index,
                    logical_content_id=content_id,
                    token_start=chunk_index * chunk_size,
                    token_count=chunk_size,
                    expected_group_indices=(0,),
                    logical_bytes=block_bytes,
                    metadata=metadata,
                )
            )

    return tuple(events), {
        "request_count": len(requests),
        "event_count": len(events),
        "request_order": "stable_timestamp",
        "prompt_hash_count": len(events),
        "ignored_non_prompt_hash_count": ignored_non_prompt_hash_count,
        "observed_logical_block_bytes": sorted(observed_block_bytes),
        "observed_block_tokens": sorted(observed_block_tokens),
    }


def build_lmcache_headroom_audit(
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    capacity_blocks: int,
) -> dict[str, Any]:
    """Adapt LMCache lookup hashes into the shared headroom summary core."""
    if type(capacity_blocks) is not int or capacity_blocks <= 0:
        raise ContractError("headroom capacity_blocks must be a positive integer")
    events, input_summary = adapt_lmcache_trace(trace_rows)
    report = _build_headroom_summary(
        events,
        capacity_bytes=capacity_blocks,
        input_summary={
            **input_summary,
            "capacity_blocks": capacity_blocks,
        },
        kv_group_count=1,
    )
    report["input_contract"] = LMCACHE_LOOKUP_HASH_INPUT_CONTRACT
    report["uses_synthetic_chunk_identity"] = True
    report["claim_boundary"]["uses_synthetic_chunk_identity"] = True
    return report


def write_headroom_audit(
    *,
    access_path: Path,
    access_manifest_path: Path,
    capacity_bytes: int,
    output_path: Path,
) -> dict[str, Any]:
    """Load one validated access artifact and write its compact audit JSON."""
    access_rows, access_manifest = load_access_artifact(
        access_path,
        access_manifest_path,
    )
    report = build_headroom_audit(
        access_rows,
        access_manifest,
        capacity_bytes=capacity_bytes,
    )
    write_json(output_path, report)
    return {
        "headroom_audit": str(output_path),
        "analysis_only": True,
        "event_count": report["input"]["event_count"],
        "bounded_belady": report["deltas_vs_lru"]["bounded_belady"][
            "overall"
        ],
        "bounded_prefix_future": report["deltas_vs_lru"][
            "bounded_prefix_future"
        ]["overall"],
        "full_resident_belady": report["deltas_vs_lru"][
            "full_resident_belady"
        ]["overall"],
    }


def write_lmcache_headroom_audit(
    *,
    trace_path: Path,
    capacity_blocks: int,
    output_path: Path,
) -> dict[str, Any]:
    """Load LMCache lookup-hash JSONL and write one compact audit JSON."""
    report = build_lmcache_headroom_audit(
        load_jsonl(trace_path),
        capacity_blocks=capacity_blocks,
    )
    write_json(output_path, report)
    return {
        "headroom_audit": str(output_path),
        "analysis_only": True,
        "input_contract": LMCACHE_LOOKUP_HASH_INPUT_CONTRACT,
        "uses_synthetic_chunk_identity": True,
        "native_performance": False,
        "decision_trace_emitted": False,
        "event_count": report["input"]["event_count"],
        "bounded_belady": report["deltas_vs_lru"]["bounded_belady"][
            "overall"
        ],
        "bounded_prefix_future": report["deltas_vs_lru"][
            "bounded_prefix_future"
        ]["overall"],
        "full_resident_belady": report["deltas_vs_lru"][
            "full_resident_belady"
        ]["overall"],
    }


__all__ = [
    "HEADROOM_AUDIT_SCHEMA_VERSION",
    "LMCACHE_LOOKUP_HASH_INPUT_CONTRACT",
    "adapt_lmcache_trace",
    "build_headroom_audit",
    "build_lmcache_headroom_audit",
    "write_headroom_audit",
    "write_lmcache_headroom_audit",
]
