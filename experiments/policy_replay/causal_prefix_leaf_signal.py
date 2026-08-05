"""Analysis-only causal prefix-leaf signal audit.

The audit deliberately owns a small replay loop instead of extending the
replacement-policy contracts.  It consumes access events only, learns direct
child-to-parent edges at clean request boundaries, and emits summary metrics;
it never consumes oracle labels or emits a decision trace.
"""

from __future__ import annotations

import math
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from .contracts import ContractError
from .replay import AccessEvent


SIGNAL_IDENTITY = "causal-prefix-leaf-signal.v1"
SIGNAL_SCHEMA_VERSION = "saver.analysis-causal-prefix-leaf-signal.v1"
BASELINE_POLICY_ID = "lru-reference.v1"
BASELINE_REPLAY_MODE = "logical_production_bounded"
MAX_CANDIDATE_WINDOW = 64
MAX_TOPOLOGY_EDGES = 65_536
HIGH_PRESSURE_PHASES = ("shift", "adapt", "recall")
EXPECTED_SCENARIO_COUNT = 6

OVERALL_GAIN_MIN_PP = 0.50
HIGH_PRESSURE_GAIN_MIN_PP = 1.00
SCENARIO_NONREGRESSION_MIN = 4
SCENARIO_MAX_LOSS_PP = 0.25
ADAPTIVE_LEAF_ACTION_MIN = 1_000


@dataclass(frozen=True)
class BlockGeometry:
    logical_bytes: int
    token_count: int
    expected_group_indices: tuple[int, ...]

    @classmethod
    def from_event(cls, event: AccessEvent) -> "BlockGeometry":
        return cls(
            logical_bytes=event.logical_bytes,
            token_count=event.token_count,
            expected_group_indices=event.expected_group_indices,
        )


@dataclass
class ResidentBlock:
    content_id: str
    geometry: BlockGeometry
    last_access_event_seq: int
    access_count: int = 1


@dataclass(frozen=True)
class LeafSelection:
    selected_content_id: str
    reason: str
    adaptive: bool
    window_size: int


class CausalPrefixTopology:
    """Bounded child-to-parent map populated only by committed requests."""

    def __init__(self, *, capacity: int = MAX_TOPOLOGY_EDGES) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ContractError("causal-prefix topology capacity must be positive")
        self.capacity = capacity
        self._parent_by_child: OrderedDict[str, str] = OrderedDict()
        self.edge_commit_count = 0
        self.edge_censor_count = 0
        self.edge_capacity_eviction_count = 0

    def parent_of(self, child_id: str) -> str | None:
        return self._parent_by_child.get(child_id)

    def commit_request(self, content_ids: Sequence[str]) -> None:
        """Atomically publish the direct edges of one finished request.

        The caller retains the request-local sequence until this method is
        called, so none of these edges can be observed by that request's own
        selections.
        """
        for parent_id, child_id in zip(content_ids, content_ids[1:]):
            previous_parent = self._parent_by_child.get(child_id)
            if child_id == parent_id or (
                previous_parent is not None and previous_parent != parent_id
            ):
                self.edge_censor_count += 1
                continue
            self.edge_commit_count += 1
            self._parent_by_child[child_id] = parent_id
            self._parent_by_child.move_to_end(child_id)
            while len(self._parent_by_child) > self.capacity:
                self._parent_by_child.popitem(last=False)
                self.edge_capacity_eviction_count += 1

    def snapshot(self) -> dict[str, int]:
        return {
            "edge_commit_count": self.edge_commit_count,
            "edge_censor_count": self.edge_censor_count,
            "edge_capacity_eviction_count": self.edge_capacity_eviction_count,
            "final_edge_count": len(self._parent_by_child),
            "edge_capacity": self.capacity,
        }


def select_causal_prefix_leaf(
    window: Sequence[ResidentBlock],
    *,
    topology: CausalPrefixTopology,
    incoming_geometry: BlockGeometry,
    required_free_bytes: int,
) -> LeafSelection:
    """Choose the oldest reachable leaf using one ``O(window)`` graph walk."""
    if not window:
        raise ContractError("causal-prefix selector requires an LRU head")
    if len(window) > MAX_CANDIDATE_WINDOW:
        raise ContractError("causal-prefix selector window exceeds 64")
    if type(required_free_bytes) is not int or required_free_bytes <= 0:
        raise ContractError("causal-prefix selector requires positive free bytes")

    head = window[0]
    if required_free_bytes > head.geometry.logical_bytes:
        return LeafSelection(
            head.content_id, "multiple_victims", False, len(window)
        )
    if any(block.geometry != incoming_geometry for block in window):
        return LeafSelection(
            head.content_id, "geometry_mismatch", False, len(window)
        )

    window_ids = {block.content_id for block in window}
    children_by_parent: dict[str, list[str]] = {}
    for block in window:
        parent_id = topology.parent_of(block.content_id)
        if parent_id is not None and parent_id in window_ids:
            children_by_parent.setdefault(parent_id, []).append(block.content_id)

    reachable: set[str] = {head.content_id}
    frontier = [head.content_id]
    while frontier:
        parent_id = frontier.pop()
        for child_id in children_by_parent.get(parent_id, ()):
            if child_id not in reachable:
                reachable.add(child_id)
                frontier.append(child_id)

    descendants = reachable - {head.content_id}
    if not descendants:
        return LeafSelection(
            head.content_id, "no_reachable_descendant", False, len(window)
        )

    leaves = {
        content_id
        for content_id in descendants
        if not any(
            child_id in reachable
            for child_id in children_by_parent.get(content_id, ())
        )
    }
    for block in window:
        if block.content_id in leaves:
            return LeafSelection(
                block.content_id,
                "reachable_descendant_leaf",
                True,
                len(window),
            )
    return LeafSelection(head.content_id, "no_leaf", False, len(window))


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


@dataclass
class _MetricSet:
    overall: _Segment = field(default_factory=_Segment)
    by_phase: dict[str, _Segment] = field(default_factory=dict)
    by_scenario: dict[str, _Segment] = field(default_factory=dict)

    def add(
        self,
        *,
        request_id: str,
        phase: str,
        scenario: str,
        token_count: int,
        hit: bool,
        continuous_hit: bool,
    ) -> None:
        for segment in (
            self.overall,
            self.by_phase.setdefault(phase, _Segment()),
            self.by_scenario.setdefault(scenario, _Segment()),
        ):
            segment.add(
                request_id=request_id,
                token_count=token_count,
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


def _touch_hit(
    resident: OrderedDict[str, ResidentBlock], event: AccessEvent
) -> None:
    block = resident[event.logical_content_id]
    if block.geometry != BlockGeometry.from_event(event):
        raise ContractError("causal-prefix resident geometry changed")
    block.last_access_event_seq = event.event_seq
    block.access_count += 1
    resident.move_to_end(event.logical_content_id)


def _insert_after_lru_eviction(
    resident: OrderedDict[str, ResidentBlock],
    *,
    event: AccessEvent,
    used_bytes: int,
    capacity_bytes: int,
) -> int:
    while used_bytes + event.logical_bytes > capacity_bytes:
        if not resident:
            raise ContractError("causal-prefix LRU cannot satisfy capacity")
        _content_id, victim = resident.popitem(last=False)
        used_bytes -= victim.geometry.logical_bytes
    resident[event.logical_content_id] = ResidentBlock(
        content_id=event.logical_content_id,
        geometry=BlockGeometry.from_event(event),
        last_access_event_seq=event.event_seq,
    )
    return used_bytes + event.logical_bytes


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


def replay_causal_prefix_leaf_signal(
    access_rows: Iterable[Mapping[str, Any]],
    *,
    capacity_bytes: int,
    topology_capacity: int = MAX_TOPOLOGY_EDGES,
) -> dict[str, Any]:
    """Stream once while independently rebuilding LRU and candidate state."""
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("causal-prefix replay capacity must be positive")

    topology = CausalPrefixTopology(capacity=topology_capacity)
    lru_resident: OrderedDict[str, ResidentBlock] = OrderedDict()
    candidate_resident: OrderedDict[str, ResidentBlock] = OrderedDict()
    lru_used_bytes = 0
    candidate_used_bytes = 0
    lru_metrics = _MetricSet()
    candidate_metrics = _MetricSet()
    lru_prefix_open = True
    candidate_prefix_open = True

    current_request_id: str | None = None
    current_arrival: int | None = None
    current_groups: tuple[int, ...] | None = None
    expected_token_start = 0
    current_content_ids: list[str] = []
    closed_request_ids: set[str] = set()
    expected_event_seq = 0
    last_arrival = -1

    capacity_decisions = 0
    adaptive_leaf_actions = 0
    fallback_actions = 0
    adaptive_reasons: Counter[str] = Counter()
    fallback_reasons: Counter[str] = Counter()
    selection_timings: list[int] = []
    window_min: int | None = None
    window_max: int | None = None

    for raw_row in access_rows:
        event = AccessEvent.from_row(raw_row)
        if event.event_seq != expected_event_seq:
            raise ContractError(
                "causal-prefix event_seq must be contiguous from zero"
            )
        if event.arrival_offset_us < last_arrival:
            raise ContractError(
                "causal-prefix arrival offsets must be monotonic"
            )
        expected_event_seq += 1
        last_arrival = event.arrival_offset_us

        if event.request_id != current_request_id:
            if event.request_id in closed_request_ids:
                raise ContractError("causal-prefix requests must not interleave")
            if current_request_id is not None:
                topology.commit_request(current_content_ids)
                closed_request_ids.add(current_request_id)
            if event.token_start != 0:
                raise ContractError(
                    "causal-prefix request token_start must begin at zero"
                )
            current_request_id = event.request_id
            current_arrival = event.arrival_offset_us
            current_groups = event.expected_group_indices
            expected_token_start = 0
            current_content_ids = []
            lru_prefix_open = True
            candidate_prefix_open = True
        if (
            event.arrival_offset_us != current_arrival
            or event.expected_group_indices != current_groups
        ):
            raise ContractError(
                "causal-prefix request arrival/groups must remain constant"
            )
        if event.token_start != expected_token_start:
            raise ContractError(
                "causal-prefix request token positions must be contiguous"
            )
        expected_token_start += event.token_count
        if event.logical_bytes > capacity_bytes:
            raise ContractError("causal-prefix block exceeds replay capacity")

        lru_hit = event.logical_content_id in lru_resident
        candidate_hit = event.logical_content_id in candidate_resident
        lru_continuous = lru_hit and lru_prefix_open
        candidate_continuous = candidate_hit and candidate_prefix_open

        if lru_hit:
            _touch_hit(lru_resident, event)
        else:
            lru_used_bytes = _insert_after_lru_eviction(
                lru_resident,
                event=event,
                used_bytes=lru_used_bytes,
                capacity_bytes=capacity_bytes,
            )

        if candidate_hit:
            _touch_hit(candidate_resident, event)
        else:
            required_free = max(
                0,
                candidate_used_bytes + event.logical_bytes - capacity_bytes,
            )
            if required_free:
                selection_started = time.perf_counter_ns()
                window = tuple(
                    islice(candidate_resident.values(), MAX_CANDIDATE_WINDOW)
                )
                selection = select_causal_prefix_leaf(
                    window,
                    topology=topology,
                    incoming_geometry=BlockGeometry.from_event(event),
                    required_free_bytes=required_free,
                )
                selection_timings.append(
                    time.perf_counter_ns() - selection_started
                )
                capacity_decisions += 1
                window_min = (
                    selection.window_size
                    if window_min is None
                    else min(window_min, selection.window_size)
                )
                window_max = (
                    selection.window_size
                    if window_max is None
                    else max(window_max, selection.window_size)
                )
                if selection.adaptive:
                    victim = candidate_resident.pop(
                        selection.selected_content_id
                    )
                    candidate_used_bytes -= victim.geometry.logical_bytes
                    adaptive_leaf_actions += 1
                    adaptive_reasons[selection.reason] += 1
                else:
                    fallback_actions += 1
                    fallback_reasons[selection.reason] += 1
            candidate_used_bytes = _insert_after_lru_eviction(
                candidate_resident,
                event=event,
                used_bytes=candidate_used_bytes,
                capacity_bytes=capacity_bytes,
            )

        # Metadata is consumed only after both cache actions have completed;
        # neither selector nor topology receives it.
        metadata = event.metadata
        phase = str(metadata.get("phase", "unknown"))
        scenario = str(metadata.get("scenario", "unknown"))
        lru_metrics.add(
            request_id=event.request_id,
            phase=phase,
            scenario=scenario,
            token_count=event.token_count,
            hit=lru_hit,
            continuous_hit=lru_continuous,
        )
        candidate_metrics.add(
            request_id=event.request_id,
            phase=phase,
            scenario=scenario,
            token_count=event.token_count,
            hit=candidate_hit,
            continuous_hit=candidate_continuous,
        )
        if not lru_hit:
            lru_prefix_open = False
        if not candidate_hit:
            candidate_prefix_open = False
        current_content_ids.append(event.logical_content_id)

        if lru_used_bytes > capacity_bytes or candidate_used_bytes > capacity_bytes:
            raise ContractError("causal-prefix replay exceeded capacity")

    if current_request_id is not None:
        topology.commit_request(current_content_ids)
    if lru_used_bytes != sum(
        block.geometry.logical_bytes for block in lru_resident.values()
    ):
        raise ContractError("causal-prefix LRU byte accounting does not close")
    if candidate_used_bytes != sum(
        block.geometry.logical_bytes for block in candidate_resident.values()
    ):
        raise ContractError(
            "causal-prefix candidate byte accounting does not close"
        )
    if capacity_decisions != adaptive_leaf_actions + fallback_actions:
        raise ContractError("causal-prefix selection actions do not close")

    timing_sum = sum(selection_timings)
    return {
        "metrics": {
            "lru": lru_metrics.as_row(),
            "candidate": candidate_metrics.as_row(),
        },
        "topology": topology.snapshot(),
        "selection": {
            "capacity_decision_count": capacity_decisions,
            "adaptive_leaf_action_count": adaptive_leaf_actions,
            "fallback_action_count": fallback_actions,
            "adaptive_reason_counts": dict(sorted(adaptive_reasons.items())),
            "fallback_reason_counts": dict(sorted(fallback_reasons.items())),
            "window_min": window_min,
            "window_max": window_max,
            "selection_timing": {
                "clock": "perf_counter_ns",
                "count": len(selection_timings),
                "sum_ns": timing_sum,
                "mean_ns": (
                    timing_sum / len(selection_timings)
                    if selection_timings
                    else None
                ),
                "p95_ns": _percentile(selection_timings, 0.95),
            },
        },
        "state": {
            "lru_resident_count": len(lru_resident),
            "candidate_resident_count": len(candidate_resident),
            "lru_resident_bytes": lru_used_bytes,
            "candidate_resident_bytes": candidate_used_bytes,
        },
    }


def _combined_segment(
    by_phase: Mapping[str, Mapping[str, Any]], phases: Sequence[str]
) -> dict[str, int | float | None] | None:
    if any(name not in by_phase for name in phases):
        return None
    eligible = sum(int(by_phase[name]["eligible_prefix_tokens"]) for name in phases)
    ordinary = sum(int(by_phase[name]["ordinary_hit_tokens"]) for name in phases)
    continuous = sum(
        int(by_phase[name]["continuous_prefix_hit_tokens"]) for name in phases
    )
    request_count = sum(int(by_phase[name]["request_count"]) for name in phases)
    return {
        "request_count": request_count,
        "eligible_prefix_tokens": eligible,
        "ordinary_hit_tokens": ordinary,
        "continuous_prefix_hit_tokens": continuous,
        "ordinary_hit_rate": ordinary / eligible if eligible else None,
        "continuous_prefix_hit_rate": continuous / eligible if eligible else None,
    }


def _segment_delta(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, int | float | None]:
    baseline_ordinary = baseline["ordinary_hit_rate"]
    candidate_ordinary = candidate["ordinary_hit_rate"]
    baseline_continuous = baseline["continuous_prefix_hit_rate"]
    candidate_continuous = candidate["continuous_prefix_hit_rate"]
    return {
        "ordinary_hit_tokens": int(candidate["ordinary_hit_tokens"])
        - int(baseline["ordinary_hit_tokens"]),
        "continuous_prefix_hit_tokens": int(
            candidate["continuous_prefix_hit_tokens"]
        )
        - int(baseline["continuous_prefix_hit_tokens"]),
        "ordinary_hit_rate_pp": (
            None
            if baseline_ordinary is None or candidate_ordinary is None
            else 100.0 * (float(candidate_ordinary) - float(baseline_ordinary))
        ),
        "continuous_prefix_hit_rate_pp": (
            None
            if baseline_continuous is None or candidate_continuous is None
            else 100.0
            * (float(candidate_continuous) - float(baseline_continuous))
        ),
    }


def _metric_deltas(
    baseline_metrics: Mapping[str, Any], candidate_metrics: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "overall": _segment_delta(
            baseline_metrics["overall"], candidate_metrics["overall"]
        )
    }
    for dimension in ("by_phase", "by_scenario"):
        baseline_segments = baseline_metrics[dimension]
        candidate_segments = candidate_metrics[dimension]
        if set(baseline_segments) != set(candidate_segments):
            raise ContractError(
                f"causal-prefix {dimension} keys differ between LRU and candidate"
            )
        result[dimension] = {
            name: _segment_delta(
                baseline_segments[name], candidate_segments[name]
            )
            for name in sorted(baseline_segments)
        }
    baseline_high = _combined_segment(
        baseline_metrics["by_phase"], HIGH_PRESSURE_PHASES
    )
    candidate_high = _combined_segment(
        candidate_metrics["by_phase"], HIGH_PRESSURE_PHASES
    )
    result["high_pressure"] = (
        None
        if baseline_high is None or candidate_high is None
        else _segment_delta(baseline_high, candidate_high)
    )
    return result


def build_signal_gate(
    *,
    baseline_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    adaptive_leaf_action_count: int,
    baseline_exact: bool,
) -> dict[str, Any]:
    """Apply the preregistered rolling signal gate without cost claims."""
    deltas = _metric_deltas(baseline_metrics, candidate_metrics)
    overall_gain = deltas["overall"]["continuous_prefix_hit_rate_pp"]
    high_delta = deltas["high_pressure"]
    high_gain = (
        None
        if high_delta is None
        else high_delta["continuous_prefix_hit_rate_pp"]
    )
    scenario_deltas = {
        name: row["continuous_prefix_hit_rate_pp"]
        for name, row in deltas["by_scenario"].items()
    }
    scenario_values = [
        float(value) for value in scenario_deltas.values() if value is not None
    ]
    six_scenarios = (
        len(scenario_deltas) == EXPECTED_SCENARIO_COUNT
        and len(scenario_values) == EXPECTED_SCENARIO_COUNT
    )
    nonregression_count = sum(value >= 0.0 for value in scenario_values)
    maximum_loss = (
        max(0.0, -min(scenario_values)) if scenario_values else None
    )
    checks = {
        "baseline_exact": baseline_exact,
        "overall_continuous_gain_at_least_0_50pp": (
            overall_gain is not None and overall_gain >= OVERALL_GAIN_MIN_PP
        ),
        "high_pressure_continuous_gain_at_least_1_00pp": (
            high_gain is not None and high_gain >= HIGH_PRESSURE_GAIN_MIN_PP
        ),
        "six_scenarios_present": six_scenarios,
        "at_least_4_of_6_scenarios_nonregressive": (
            six_scenarios
            and nonregression_count >= SCENARIO_NONREGRESSION_MIN
        ),
        "maximum_scenario_loss_at_most_0_25pp": (
            six_scenarios
            and maximum_loss is not None
            and maximum_loss <= SCENARIO_MAX_LOSS_PP
        ),
        "adaptive_leaf_actions_at_least_1000": (
            adaptive_leaf_action_count >= ADAPTIVE_LEAF_ACTION_MIN
        ),
    }
    return {
        "thresholds": {
            "overall_continuous_gain_min_pp": OVERALL_GAIN_MIN_PP,
            "high_pressure_continuous_gain_min_pp": HIGH_PRESSURE_GAIN_MIN_PP,
            "high_pressure_phases": list(HIGH_PRESSURE_PHASES),
            "scenario_count": EXPECTED_SCENARIO_COUNT,
            "scenario_nonregression_min": SCENARIO_NONREGRESSION_MIN,
            "scenario_max_loss_pp": SCENARIO_MAX_LOSS_PP,
            "adaptive_leaf_action_min": ADAPTIVE_LEAF_ACTION_MIN,
        },
        "measurements": {
            "overall_continuous_gain_pp": overall_gain,
            "high_pressure_continuous_gain_pp": high_gain,
            "scenario_continuous_deltas_pp": scenario_deltas,
            "nonregression_scenario_count": nonregression_count,
            "maximum_scenario_loss_pp": maximum_loss,
            "adaptive_leaf_action_count": adaptive_leaf_action_count,
        },
        "checks": checks,
        "signal_go": all(checks.values()),
    }


def build_causal_prefix_leaf_report(
    replay: Mapping[str, Any],
    *,
    baseline_evaluation: Mapping[str, Any],
    access_sha256: str,
    baseline_evaluation_sha256: str,
    capacity_bytes: int,
    repository_commit: str,
    repository_dirty: bool,
    argv: Sequence[str],
) -> dict[str, Any]:
    """Require exact reconstructed LRU metrics before adjudicating."""
    identity = baseline_evaluation.get("identity")
    baseline_metrics = baseline_evaluation.get("metrics")
    if not isinstance(identity, Mapping) or not isinstance(
        baseline_metrics, Mapping
    ):
        raise ContractError("causal-prefix frozen LRU evaluation is incomplete")
    if (
        identity.get("policy_id") != BASELINE_POLICY_ID
        or identity.get("trace_role") != "calibration"
        or identity.get("replay_mode") != BASELINE_REPLAY_MODE
        or identity.get("capacity_bytes") != capacity_bytes
        or identity.get("access_stream_sha256") != access_sha256
    ):
        raise ContractError("causal-prefix frozen LRU identity differs")

    reconstructed_lru = replay["metrics"]["lru"]
    expected_lru = {
        dimension: baseline_metrics.get(dimension)
        for dimension in ("overall", "by_phase", "by_scenario")
    }
    for dimension in ("overall", "by_phase", "by_scenario"):
        if reconstructed_lru[dimension] != expected_lru[dimension]:
            raise ContractError(
                "causal-prefix reconstructed LRU baseline mismatch: "
                + dimension
            )

    candidate_metrics = replay["metrics"]["candidate"]
    deltas = _metric_deltas(reconstructed_lru, candidate_metrics)
    gate = build_signal_gate(
        baseline_metrics=reconstructed_lru,
        candidate_metrics=candidate_metrics,
        adaptive_leaf_action_count=replay["selection"][
            "adaptive_leaf_action_count"
        ],
        baseline_exact=True,
    )
    baseline_high = _combined_segment(
        reconstructed_lru["by_phase"], HIGH_PRESSURE_PHASES
    )
    candidate_high = _combined_segment(
        candidate_metrics["by_phase"], HIGH_PRESSURE_PHASES
    )
    return {
        "schema_version": SIGNAL_SCHEMA_VERSION,
        "identity": {
            "signal_id": SIGNAL_IDENTITY,
            "analysis_only": True,
            "access_stream_sha256": access_sha256,
            "baseline_evaluation_sha256": baseline_evaluation_sha256,
            "baseline_policy_id": BASELINE_POLICY_ID,
            "baseline_replay_mode": BASELINE_REPLAY_MODE,
            "capacity_bytes": capacity_bytes,
        },
        "repository": {
            "commit": repository_commit,
            "dirty": repository_dirty,
        },
        "argv": list(argv),
        "metrics": {
            "lru": reconstructed_lru,
            "candidate": candidate_metrics,
            "high_pressure": {
                "phases": list(HIGH_PRESSURE_PHASES),
                "lru": baseline_high,
                "candidate": candidate_high,
            },
        },
        "deltas": deltas,
        "topology": dict(replay["topology"]),
        "selection": dict(replay["selection"]),
        "state": dict(replay["state"]),
        "gate": gate,
        "claim_boundary": {
            "analysis_only": True,
            "oracle_read": False,
            "decision_trace_emitted": False,
            "native_performance": False,
            "goodput_or_throughput": False,
            "net_saving": False,
            "heldout_authorized": False,
            "native_ab_authorized": False,
        },
    }


__all__ = [
    "ADAPTIVE_LEAF_ACTION_MIN",
    "BASELINE_REPLAY_MODE",
    "BlockGeometry",
    "CausalPrefixTopology",
    "HIGH_PRESSURE_PHASES",
    "LeafSelection",
    "MAX_CANDIDATE_WINDOW",
    "MAX_TOPOLOGY_EDGES",
    "ResidentBlock",
    "SIGNAL_IDENTITY",
    "SIGNAL_SCHEMA_VERSION",
    "build_causal_prefix_leaf_report",
    "build_signal_gate",
    "replay_causal_prefix_leaf_signal",
    "select_causal_prefix_leaf",
]
