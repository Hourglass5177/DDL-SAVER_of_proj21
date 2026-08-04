"""Source-bound, streaming comparison for full versus bounded replay modes."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

from .contracts import (
    ContractError,
    POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION,
    POLICY_WINDOW_COMPARISON_SCHEMA_VERSION,
    canonical_json_bytes,
    load_json,
    sha256_json,
    validate_decision_trace,
    validate_policy_eval_run,
    validate_policy_evaluation,
    validate_policy_window_analysis,
    validate_policy_window_comparison,
    write_json,
)
from .materialize import load_access_artifact
from .replay import (
    FULL_RESIDENT,
    PRODUCTION_BOUNDED,
    AccessEvent,
    ReplayError,
    _ResidentBlock,
    reconstruct_eviction_context,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(path: Path, value: Mapping[str, Any]) -> str:
    payload_sha = _file_sha256(path)
    if payload_sha != sha256_json(value):
        raise ContractError(f"JSON artifact is not canonical: {path}")
    return payload_sha


class _DecisionStats:
    def __init__(self) -> None:
        self.decision_count = 0
        self.candidate_count_min: int | None = None
        self.candidate_count_max: int | None = None
        self.truncated_decision_count = 0
        self.fallback_count = 0
        self.reason_counts: Counter[str] = Counter()
        self._semantic_hasher = hashlib.sha256(b"[")

    def observe(self, row: Mapping[str, Any]) -> None:
        candidates = row["candidate_window_ids"]
        selected = row["selected_logical_ids"]
        if not candidates or not selected:
            raise ContractError("window comparison decisions must have candidates and victims")
        if self.decision_count:
            self._semantic_hasher.update(b",")
        semantic_row = {
            key: value
            for key, value in row.items()
            if key not in {"decision_cpu_ns", "timing_ns"}
        }
        self._semantic_hasher.update(canonical_json_bytes(semantic_row)[:-1])
        candidate_count = len(candidates)
        self.decision_count += 1
        self.candidate_count_min = (
            candidate_count
            if self.candidate_count_min is None
            else min(self.candidate_count_min, candidate_count)
        )
        self.candidate_count_max = (
            candidate_count
            if self.candidate_count_max is None
            else max(self.candidate_count_max, candidate_count)
        )
        self.truncated_decision_count += int(row["candidate_window_truncated"])
        self.fallback_count += int(row["fallback_reason"] is not None)
        self.reason_counts[str(row["reason"])] += 1

    def semantic_sha256(self) -> str:
        digest = self._semantic_hasher.copy()
        digest.update(b"]\n")
        return digest.hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision_count": self.decision_count,
            "candidate_count_min": self.candidate_count_min,
            "candidate_count_max": self.candidate_count_max,
            "truncated_decision_count": self.truncated_decision_count,
            "fallback_count": self.fallback_count,
            "reason_counts": dict(sorted(self.reason_counts.items())),
        }


def _iter_decisions(
    path: Path,
    *,
    policy_id: str,
    replay_mode: str,
    stats: _DecisionStats,
) -> Iterator[dict[str, Any]]:
    last_decision_seq = -1
    last_event_seq = -1
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"unable to read decision trace {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(
                    f"decision JSONL contains a blank row at {path}:{line_number}"
                )
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(
                    f"invalid decision JSONL at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ContractError(
                    f"decision JSONL row must be an object at {path}:{line_number}"
                )
            if canonical_json_bytes(row).decode("utf-8") != line:
                raise ContractError(
                    f"decision JSONL row is not canonical at {path}:{line_number}"
                )
            validation_row = dict(row)
            validation_row["decision_seq"] = 0
            validate_decision_trace([validation_row])
            decision_seq = row["decision_seq"]
            event_seq = row["event_seq"]
            if decision_seq != last_decision_seq + 1:
                raise ContractError("window comparison decision_seq is not contiguous")
            if event_seq <= last_event_seq:
                raise ContractError("window comparison event_seq is not strictly increasing")
            if row["policy_id"] != policy_id or row["replay_mode"] != replay_mode:
                raise ContractError("window comparison decision identity is inconsistent")
            last_decision_seq = decision_seq
            last_event_seq = event_seq
            stats.observe(row)
            yield row


def _next_or_none(iterator: Iterator[dict[str, Any]]) -> dict[str, Any] | None:
    try:
        return next(iterator)
    except StopIteration:
        return None


@dataclass
class _MetricSegment:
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

    def as_dict(self) -> dict[str, int | float | None]:
        denominator = self.eligible_prefix_tokens
        return {
            "request_count": len(self.request_ids),
            "eligible_prefix_tokens": denominator,
            "ordinary_hit_tokens": self.ordinary_hit_tokens,
            "continuous_prefix_hit_tokens": self.continuous_prefix_hit_tokens,
            "ordinary_hit_rate": (
                self.ordinary_hit_tokens / denominator if denominator else None
            ),
            "continuous_prefix_hit_rate": (
                self.continuous_prefix_hit_tokens / denominator if denominator else None
            ),
        }


class _SourceReplay:
    """Reconstruct one mode directly from access authority and streamed decisions."""

    def __init__(
        self,
        *,
        decisions: Iterator[dict[str, Any]],
        capacity_bytes: int,
        replay_mode: str,
    ) -> None:
        self._decisions = decisions
        self._next_decision = _next_or_none(decisions)
        self._capacity_bytes = capacity_bytes
        self._replay_mode = replay_mode
        self._resident: OrderedDict[str, _ResidentBlock] = OrderedDict()
        self._used_bytes = 0
        self._decision_seq = 0
        self._prefix_open_by_request: dict[str, bool] = {}
        self._overall = _MetricSegment()
        self._by_phase: dict[str, _MetricSegment] = {}
        self._by_scenario: dict[str, _MetricSegment] = {}

    @staticmethod
    def _candidate_rows(context: Any) -> list[dict[str, Any]]:
        return [
            {
                "logical_content_id": candidate.logical_content_id,
                "logical_bytes": candidate.logical_bytes,
                "token_count": candidate.token_count,
                "expected_group_indices": list(candidate.expected_group_indices),
                "last_access_event_seq": candidate.last_access_event_seq,
                "access_count": candidate.access_count,
            }
            for candidate in context.candidates
        ]

    def process(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        event = AccessEvent.from_row(row)
        if self._next_decision is not None and self._next_decision["event_seq"] < event.event_seq:
            raise ContractError("decision trace has an event absent from source reconstruction")
        request_id = event.request_id
        if request_id not in self._prefix_open_by_request:
            if event.token_start != 0:
                raise ContractError("request prefix analysis must begin at token_start zero")
            self._prefix_open_by_request[request_id] = True
        hit = event.logical_content_id in self._resident
        continuous_hit = hit and self._prefix_open_by_request[request_id]
        if not hit:
            self._prefix_open_by_request[request_id] = False
        metadata = row["metadata"]
        phase = str(metadata.get("phase", "unknown"))
        scenario = str(metadata.get("scenario", "unknown"))
        for segment in (
            self._overall,
            self._by_phase.setdefault(phase, _MetricSegment()),
            self._by_scenario.setdefault(scenario, _MetricSegment()),
        ):
            segment.add(
                request_id=request_id,
                token_count=event.token_count,
                hit=hit,
                continuous_hit=continuous_hit,
            )

        decision = (
            self._next_decision
            if self._next_decision is not None
            and self._next_decision["event_seq"] == event.event_seq
            else None
        )
        if hit:
            if decision is not None:
                raise ContractError("decision trace records an eviction on a resident hit")
            existing = self._resident[event.logical_content_id]
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.expected_group_indices != event.expected_group_indices
                or existing.token_count != event.token_count
            ):
                raise ContractError("one logical content ID changes geometry during analysis")
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            self._resident.move_to_end(event.logical_content_id)
            return None

        required_free = max(
            0,
            self._used_bytes + event.logical_bytes - self._capacity_bytes,
        )
        if required_free:
            if decision is None:
                raise ContractError("decision trace misses a required eviction")
            try:
                context, all_residents = reconstruct_eviction_context(
                    self._resident,
                    event=event,
                    required_free_bytes=required_free,
                    capacity_bytes=self._capacity_bytes,
                    replay_mode=self._replay_mode,
                    decision_seq=self._decision_seq,
                )
            except ReplayError as exc:
                raise ContractError(f"decision context cannot be reconstructed: {exc}") from exc
            candidate_ids = [candidate.logical_content_id for candidate in context.candidates]
            if (
                decision["required_free_bytes"] != required_free
                or decision["decision_seq"] != context.decision_seq
                or decision["resident_set_hash"] != context.resident_set_hash
                or decision["eligible_candidate_count"] != len(all_residents)
                or decision["candidate_window_ids"] != candidate_ids
                or decision["candidate_rows"] != self._candidate_rows(context)
                or decision["candidate_window_truncated"]
                != context.candidate_window_truncated
            ):
                raise ContractError(
                    "decision candidate context differs from access-derived replay state"
                )
            for selected_id in decision["selected_logical_ids"]:
                if selected_id not in self._resident:
                    raise ContractError("decision selects a non-resident logical block")
                self._used_bytes -= self._resident.pop(selected_id).logical_bytes
            self._decision_seq += 1
            self._next_decision = _next_or_none(self._decisions)
        elif decision is not None:
            raise ContractError("decision trace contains an eviction without capacity pressure")

        self._resident[event.logical_content_id] = _ResidentBlock(
            logical_content_id=event.logical_content_id,
            logical_bytes=event.logical_bytes,
            token_count=event.token_count,
            expected_group_indices=event.expected_group_indices,
            last_access_event_seq=event.event_seq,
            access_count=1,
        )
        self._used_bytes += event.logical_bytes
        if self._used_bytes > self._capacity_bytes:
            raise ContractError("decision trace leaves reconstructed resident over capacity")
        return decision

    def finish(self) -> dict[str, Any]:
        if self._next_decision is not None:
            raise ContractError("decision trace has unconsumed decision rows")
        return {
            "overall": self._overall.as_dict(),
            "by_phase": {
                name: segment.as_dict() for name, segment in sorted(self._by_phase.items())
            },
            "by_scenario": {
                name: segment.as_dict()
                for name, segment in sorted(self._by_scenario.items())
            },
        }


def _config_without_repeat(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(config)
    normalized.pop("expected_semantic_sha256", None)
    return normalized


def _same_authority(
    bounded_run: Mapping[str, Any],
    full_run: Mapping[str, Any],
) -> bool:
    bounded_inputs = bounded_run["inputs"]
    full_inputs = full_run["inputs"]
    return (
        bounded_run["trace_role"] == full_run["trace_role"]
        and bounded_run["repository"] == full_run["repository"]
        and bounded_run["model"] == full_run["model"]
        and bounded_run["geometry"] == full_run["geometry"]
        and bounded_run["capacity_bytes"] == full_run["capacity_bytes"]
        and bounded_run["policy"]["policy_id"] == full_run["policy"]["policy_id"]
        and bounded_run["policy"]["is_oracle"] == full_run["policy"]["is_oracle"]
        and bounded_run["policy"]["adapter_source_sha256"]
        == full_run["policy"]["adapter_source_sha256"]
        and _config_without_repeat(bounded_run["policy"]["config"])
        == _config_without_repeat(full_run["policy"]["config"])
        and all(
            bounded_inputs[field] == full_inputs[field]
            for field in (
                "access_stream_sha256",
                "access_manifest_sha256",
                "trace_sha256",
                "layout_variant",
                "layout_contract_sha256",
                "oracle_sha256",
                "cost_profile_sha256",
            )
        )
    )


def _metric_snapshot(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "eligible_prefix_tokens": int(metrics["eligible_prefix_tokens"]),
        "ordinary_hit_tokens": int(metrics["ordinary_hit_tokens"]),
        "ordinary_hit_rate": metrics["ordinary_hit_rate"],
        "continuous_prefix_hit_tokens": int(metrics["continuous_prefix_hit_tokens"]),
        "continuous_prefix_hit_rate": metrics["continuous_prefix_hit_rate"],
    }


def _delta(bounded: Any, full: Any) -> float | int | None:
    if bounded is None or full is None:
        return None
    result = bounded - full
    if isinstance(result, float) and not math.isfinite(result):
        raise ContractError("window comparison produced a non-finite delta")
    return result


def _metric_comparison(
    bounded: Mapping[str, Any],
    full: Mapping[str, Any],
) -> dict[str, Any]:
    bounded_snapshot = _metric_snapshot(bounded)
    full_snapshot = _metric_snapshot(full)
    if bounded_snapshot["eligible_prefix_tokens"] != full_snapshot["eligible_prefix_tokens"]:
        raise ContractError("window comparison segment denominators differ")
    return {
        "bounded": bounded_snapshot,
        "full": full_snapshot,
        "deltas": {
            "ordinary_hit_tokens": _delta(
                bounded_snapshot["ordinary_hit_tokens"],
                full_snapshot["ordinary_hit_tokens"],
            ),
            "ordinary_hit_rate": _delta(
                bounded_snapshot["ordinary_hit_rate"],
                full_snapshot["ordinary_hit_rate"],
            ),
            "continuous_prefix_hit_tokens": _delta(
                bounded_snapshot["continuous_prefix_hit_tokens"],
                full_snapshot["continuous_prefix_hit_tokens"],
            ),
            "continuous_prefix_hit_rate": _delta(
                bounded_snapshot["continuous_prefix_hit_rate"],
                full_snapshot["continuous_prefix_hit_rate"],
            ),
        },
    }


def _segment_comparisons(
    bounded: Mapping[str, Any],
    full: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    if set(bounded) != set(full):
        raise ContractError(f"window comparison {label} segment sets differ")
    return {
        name: _metric_comparison(bounded[name], full[name]) for name in sorted(bounded)
    }


def _verify_evaluation(
    *,
    run: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    run_sha: str,
    decision_sha: str,
    access_sha: str,
    access_manifest_sha: str,
    access_manifest: Mapping[str, Any],
    source_metrics: Mapping[str, Any],
    semantic_sha: str,
) -> None:
    inputs = run["inputs"]
    identity = evaluation["identity"]
    trace_identity = access_manifest["trace_identity"]
    if (
        inputs["access_stream_sha256"] != access_sha
        or inputs["access_manifest_sha256"] != access_manifest_sha
        or inputs["decision_trace_sha256"] != decision_sha
        or inputs["trace_sha256"] != trace_identity["trace_sha256"]
        or inputs["layout_variant"]
        != trace_identity.get("layout_variant", "canonical")
        or inputs["layout_contract_sha256"]
        != trace_identity.get("layout_contract_sha256")
        or run["geometry"] != access_manifest["geometry"]
        or identity["run_manifest_sha256"] != run_sha
        or identity["access_stream_sha256"] != access_sha
        or identity["decision_trace_sha256"] != decision_sha
        or identity["decision_semantic_sha256"] != semantic_sha
        or identity["cost_profile_sha256"] != inputs["cost_profile_sha256"]
        or identity["policy_id"] != run["policy"]["policy_id"]
        or identity["trace_role"] != run["trace_role"]
        or identity["replay_mode"] != run["replay_mode"]
        or identity["capacity_bytes"] != run["capacity_bytes"]
        or identity["geometry_sha256"] != sha256_json(run["geometry"])
        or identity["policy_config"] != run["policy"]["config"]
    ):
        raise ContractError("window comparison evaluation is not bound to source artifacts")
    for field in ("overall", "by_phase", "by_scenario"):
        if evaluation["metrics"][field] != source_metrics[field]:
            raise ContractError(
                f"window comparison evaluation {field} differs from source reconstruction"
            )


def build_policy_window_reports(
    *,
    access_stream: Path,
    access_manifest: Path,
    bounded_decision_trace: Path,
    bounded_run_manifest: Path,
    bounded_evaluation: Path,
    full_decision_trace: Path,
    full_run_manifest: Path,
    full_evaluation: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build source-derived reports without loading either decision trace into memory."""

    access_rows, access_manifest_value = load_access_artifact(
        access_stream,
        access_manifest,
    )
    access_sha = _file_sha256(access_stream)
    access_manifest_sha = _file_sha256(access_manifest)
    bounded_run = load_json(bounded_run_manifest)
    full_run = load_json(full_run_manifest)
    bounded_eval = load_json(bounded_evaluation)
    full_eval = load_json(full_evaluation)
    validate_policy_eval_run(bounded_run)
    validate_policy_eval_run(full_run)
    validate_policy_evaluation(bounded_eval)
    validate_policy_evaluation(full_eval)
    bounded_run_sha = _json_sha256(bounded_run_manifest, bounded_run)
    full_run_sha = _json_sha256(full_run_manifest, full_run)
    bounded_eval_sha = _json_sha256(bounded_evaluation, bounded_eval)
    full_eval_sha = _json_sha256(full_evaluation, full_eval)
    bounded_decision_sha = _file_sha256(bounded_decision_trace)
    full_decision_sha = _file_sha256(full_decision_trace)

    if bounded_run["replay_mode"] != PRODUCTION_BOUNDED:
        raise ContractError("bounded window input must use logical_production_bounded")
    if full_run["replay_mode"] != FULL_RESIDENT:
        raise ContractError("full window input must use logical_full_resident")
    if not _same_authority(bounded_run, full_run):
        raise ContractError("full/bounded window inputs do not share one authority")

    policy_id = str(bounded_run["policy"]["policy_id"])
    bounded_stats = _DecisionStats()
    full_stats = _DecisionStats()
    bounded_source = _SourceReplay(
        decisions=_iter_decisions(
            bounded_decision_trace,
            policy_id=policy_id,
            replay_mode=PRODUCTION_BOUNDED,
            stats=bounded_stats,
        ),
        capacity_bytes=int(bounded_run["capacity_bytes"]),
        replay_mode=PRODUCTION_BOUNDED,
    )
    full_source = _SourceReplay(
        decisions=_iter_decisions(
            full_decision_trace,
            policy_id=policy_id,
            replay_mode=FULL_RESIDENT,
            stats=full_stats,
        ),
        capacity_bytes=int(full_run["capacity_bytes"]),
        replay_mode=FULL_RESIDENT,
    )
    common = 0
    same = 0
    different = 0
    bounded_only = 0
    full_only = 0
    first_divergence: int | None = None
    for access_row in access_rows:
        bounded_row = bounded_source.process(access_row)
        full_row = full_source.process(access_row)
        event_seq = int(access_row["event_seq"])
        if bounded_row is None and full_row is None:
            continue
        if bounded_row is None:
            full_only += 1
            first_divergence = event_seq if first_divergence is None else first_divergence
            continue
        if full_row is None:
            bounded_only += 1
            first_divergence = event_seq if first_divergence is None else first_divergence
            continue
        common += 1
        if bounded_row["selected_logical_ids"] == full_row["selected_logical_ids"]:
            same += 1
        else:
            different += 1
            first_divergence = event_seq if first_divergence is None else first_divergence

    bounded_metrics = bounded_source.finish()
    full_metrics = full_source.finish()
    bounded_semantic_sha = bounded_stats.semantic_sha256()
    full_semantic_sha = full_stats.semantic_sha256()
    _verify_evaluation(
        run=bounded_run,
        evaluation=bounded_eval,
        run_sha=bounded_run_sha,
        decision_sha=bounded_decision_sha,
        access_sha=access_sha,
        access_manifest_sha=access_manifest_sha,
        access_manifest=access_manifest_value,
        source_metrics=bounded_metrics,
        semantic_sha=bounded_semantic_sha,
    )
    _verify_evaluation(
        run=full_run,
        evaluation=full_eval,
        run_sha=full_run_sha,
        decision_sha=full_decision_sha,
        access_sha=access_sha,
        access_manifest_sha=access_manifest_sha,
        access_manifest=access_manifest_value,
        source_metrics=full_metrics,
        semantic_sha=full_semantic_sha,
    )

    geometry_sha = sha256_json(bounded_run["geometry"])
    window_analysis = {
        "schema_version": POLICY_WINDOW_ANALYSIS_SCHEMA_VERSION,
        "identity": {
            "access_stream_sha256": access_sha,
            "bounded_decision_trace_sha256": bounded_decision_sha,
            "full_decision_trace_sha256": full_decision_sha,
            "bounded_evaluation_sha256": bounded_eval_sha,
            "full_evaluation_sha256": full_eval_sha,
            "bounded_run_manifest_sha256": bounded_run_sha,
            "full_run_manifest_sha256": full_run_sha,
            "geometry_sha256": geometry_sha,
            "policy_id": policy_id,
            "repository_commit": bounded_run["repository"]["commit"],
            "capacity_bytes": bounded_run["capacity_bytes"],
            "bounded_mode": PRODUCTION_BOUNDED,
            "full_mode": FULL_RESIDENT,
        },
        "decision_alignment": {
            "common_decision_events": common,
            "same_victim_events": same,
            "different_victim_events": different,
            "bounded_only_events": bounded_only,
            "full_only_events": full_only,
            "first_divergence_event_seq": first_divergence,
            "different_victim_rate": different / common if common else None,
        },
        "bounded": bounded_stats.as_dict(),
        "full": full_stats.as_dict(),
    }
    validate_policy_window_analysis(window_analysis)
    window_analysis_sha = sha256_json(window_analysis)

    bounded_expected_semantic = bounded_run["policy"]["config"].get(
        "expected_semantic_sha256"
    )
    full_expected_semantic = full_run["policy"]["config"].get(
        "expected_semantic_sha256"
    )
    semantic_stable = bool(
        bounded_expected_semantic == bounded_semantic_sha
        and full_expected_semantic == full_semantic_sha
    )
    warnings = [
        "full/bounded使用不同回放模式；本报告仅用于窗口消融诊断，不能合并为正式策略资格。",
        "本命令未接收原始成本样本，成本资格固定为false，不能解释真实GPU净收益。",
    ]
    if not semantic_stable:
        warnings.append("至少一组未完成语义复跑冻结，结果不能升级为正式排名。")
    comparison = {
        "schema_version": POLICY_WINDOW_COMPARISON_SCHEMA_VERSION,
        "identity": {
            "window_analysis_sha256": window_analysis_sha,
            "bounded_evaluation_sha256": bounded_eval_sha,
            "full_evaluation_sha256": full_eval_sha,
        },
        "overall": _metric_comparison(
            bounded_metrics["overall"],
            full_metrics["overall"],
        ),
        "by_phase": _segment_comparisons(
            bounded_metrics["by_phase"],
            full_metrics["by_phase"],
            label="phase",
        ),
        "by_scenario": _segment_comparisons(
            bounded_metrics["by_scenario"],
            full_metrics["by_scenario"],
            label="scenario",
        ),
        "qualification": {
            "same_authority": True,
            "cross_mode_diagnostic": True,
            "cost_available": False,
            "semantic_stable": semantic_stable,
            "native_claim_eligible": False,
        },
        "warnings": warnings,
    }
    validate_policy_window_comparison(comparison)
    return window_analysis, comparison


def write_policy_window_reports(
    *,
    output_dir: Path,
    access_stream: Path,
    access_manifest: Path,
    bounded_decision_trace: Path,
    bounded_run_manifest: Path,
    bounded_evaluation: Path,
    full_decision_trace: Path,
    full_run_manifest: Path,
    full_evaluation: Path,
) -> dict[str, str]:
    window_analysis, comparison = build_policy_window_reports(
        access_stream=access_stream,
        access_manifest=access_manifest,
        bounded_decision_trace=bounded_decision_trace,
        bounded_run_manifest=bounded_run_manifest,
        bounded_evaluation=bounded_evaluation,
        full_decision_trace=full_decision_trace,
        full_run_manifest=full_run_manifest,
        full_evaluation=full_evaluation,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = output_dir / "window-analysis.json"
    comparison_path = output_dir / "comparison-summary.json"
    analysis_sha = write_json(analysis_path, window_analysis)
    comparison_sha = write_json(comparison_path, comparison)
    return {
        "window_analysis": str(analysis_path),
        "window_analysis_sha256": analysis_sha,
        "comparison_summary": str(comparison_path),
        "comparison_summary_sha256": comparison_sha,
    }


__all__ = ["build_policy_window_reports", "write_policy_window_reports"]
