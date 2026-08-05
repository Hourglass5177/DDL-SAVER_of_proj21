"""Analysis-only replay adapter for the prefix-survival structural candidate.

The adapter deliberately consumes only ``PolicyAccessEvent`` and bounded LRU
candidate windows.  Request outcomes are staged by opaque chain generation and
become learner state only after ``finish_chain(..., commit_allowed=True)``.
It is not a production policy registry entry and never receives oracle or
scenario labels.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

from src.saver.scoring.prefix_survival import (
    PrefixSurvivalRanker,
    SURVIVAL_FEATURES,
    SURVIVAL_GHOST_CAP,
    SURVIVAL_POLICY_ID,
    SURVIVAL_SCORING_CONTRACT,
    SURVIVAL_WINDOW,
    SurvivalCandidate,
    SurvivalRankPlan,
)

from .replay import (
    EvictionContext,
    PolicyAccessEvent,
    ReplayError,
    ReplayFeedback,
    VictimDecision,
)
from .contracts import sha256_json


STRUCTURAL_AUDIT_ADAPTER_ID = "causal-survival-audit.v1"
STRUCTURAL_AUDIT_PENDING_CAP = 2048


@dataclass(frozen=True)
class _CompletedObservation:
    content_id: str
    event_seq: int
    access_role: str
    prefix_break_recall: str
    missed: bool


class CausalSurvivalAuditPolicy:
    """Fail-closed causal adapter used only by rolling logical analysis."""

    policy_id = SURVIVAL_POLICY_ID
    adapter_id = STRUCTURAL_AUDIT_ADAPTER_ID
    is_oracle_policy = False
    analysis_only = True
    fail_closed = True

    def __init__(
        self,
        *,
        ranker: PrefixSurvivalRanker | None = None,
        pending_cap: int = STRUCTURAL_AUDIT_PENDING_CAP,
    ) -> None:
        if not 1 <= pending_cap <= STRUCTURAL_AUDIT_PENDING_CAP:
            raise ValueError("structural audit pending cap is invalid")
        self.ranker = ranker if ranker is not None else PrefixSurvivalRanker()
        self.pending_cap = int(pending_cap)
        self.policy_config = {
            "adapter_id": self.adapter_id,
            "analysis_only": True,
            "scoring_contract": SURVIVAL_SCORING_CONTRACT,
            "feature_names": list(SURVIVAL_FEATURES),
            "candidate_window": SURVIVAL_WINDOW,
            "content_cap": self.ranker.content_cap,
            "ghost_cap": self.ranker.ghost_cap,
            "pending_cap": self.pending_cap,
            "warmup_feedback": self.ranker.warmup_feedback,
            "low_pressure": self.ranker.low_pressure,
            "pressure_contract": "0.15*cpu+0.85*(0.75*miss_ewma_16+0.25*miss_ewma_256)",
            "maximum_supported_ghost_cap": SURVIVAL_GHOST_CAP,
        }
        self._pending_accesses: OrderedDict[int, PolicyAccessEvent] = OrderedDict()
        self._staged_by_generation: OrderedDict[
            int, list[_CompletedObservation]
        ] = OrderedDict()
        self._staged_count = 0
        self._pending_plan: SurvivalRankPlan | None = None
        self._fast_miss_pressure = 0.0
        self._slow_miss_pressure = 0.0
        self._pressure_updates = 0
        self._open_generation: int | None = None
        self._open_generation_max_event_seq = -1
        self._last_closed_generation = 0
        self._last_access_event_seq = -1
        self._state_version = 0
        self._state_digest = sha256_json({"policy_config": self.policy_config})

    def _record_mutation(self, kind: str, payload: dict[str, object]) -> None:
        self._state_version += 1
        self._state_digest = sha256_json(
            {
                "previous": self._state_digest,
                "version": self._state_version,
                "kind": kind,
                "payload": payload,
            }
        )

    def _policy_state_digest(self) -> str:
        return sha256_json(
            {
                "adapter_state_digest": self._state_digest,
                "ranker_state_digest": self.ranker.snapshot()["state_digest"],
                "fast_miss_pressure": self._fast_miss_pressure,
                "slow_miss_pressure": self._slow_miss_pressure,
                "pressure_updates": self._pressure_updates,
            }
        )

    def _effective_pressure(self, cpu_pressure: float) -> float:
        if not math.isfinite(cpu_pressure) or not 0.0 <= cpu_pressure <= 1.0:
            raise ReplayError("structural audit CPU pressure is invalid")
        miss_pressure = (
            0.75 * self._fast_miss_pressure
            + 0.25 * self._slow_miss_pressure
        )
        return min(1.0, max(0.0, 0.15 * cpu_pressure + 0.85 * miss_pressure))

    def on_access(self, event: PolicyAccessEvent) -> None:
        generation = event.chain_generation
        if generation is None:
            raise ReplayError("structural audit requires an opaque chain generation")
        if generation <= self._last_closed_generation:
            raise ReplayError("structural audit received a stale chain generation")
        if self._open_generation is not None and generation != self._open_generation:
            raise ReplayError("structural audit previous chain is still open")
        if event.event_seq <= self._last_access_event_seq:
            raise ReplayError("structural audit access sequence is non-monotonic")
        if event.event_seq in self._pending_accesses:
            raise ReplayError("structural audit received a duplicate pending access")
        if len(self._pending_accesses) + self._staged_count >= self.pending_cap:
            raise ReplayError("structural audit pending feedback cap is exhausted")
        if self._open_generation is None:
            self._open_generation = generation
            self._open_generation_max_event_seq = -1
        self._pending_accesses[event.event_seq] = event
        self._open_generation_max_event_seq = event.event_seq
        self._last_access_event_seq = event.event_seq
        self._record_mutation(
            "access_opened",
            {
                "generation": generation,
                "event_seq": event.event_seq,
                "content_id": event.logical_content_id,
            },
        )

    @staticmethod
    def _validate_context(context: EvictionContext) -> None:
        if context.replay_mode != "logical_production_bounded":
            raise ReplayError("structural audit requires production-bounded replay")
        pressure = context.pressure_snapshot
        if pressure is None:
            raise ReplayError("structural audit requires a causal pressure snapshot")
        if (
            pressure.source != "logical_resident_bytes_over_capacity_bytes"
            or pressure.scope != "decision_pre_insert_logical_resident"
            or pressure.capacity_bytes != context.capacity_bytes
            or pressure.resident_bytes < 0
            or pressure.resident_bytes > pressure.capacity_bytes
            or any(
                value is not None
                for value in (
                    pressure.ssd_pressure,
                    pressure.pending_ssd_jobs,
                    pressure.pending_ssd_read_jobs,
                    pressure.pending_ssd_write_jobs,
                    pressure.pending_ssd_write_bytes,
                    pressure.max_pending_ssd_write_jobs,
                    pressure.max_pending_ssd_write_bytes,
                )
            )
            or not math.isclose(
                pressure.cpu_pressure,
                pressure.resident_bytes / pressure.capacity_bytes,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ReplayError("structural audit pressure authority is invalid")
        window = context.candidate_window_contract
        if window is None:
            raise ReplayError("structural audit requires a candidate-window contract")
        if (
            window.candidate_window_unit != "physical_key"
            or window.scope != "logical_replay_complete_kv_groups"
            or window.selection_rule
            != "max(64,4*n)_physical_then_complete_logical_groups"
            or window.physical_candidate_limit < 1
            or window.logical_candidate_limit < 1
            or window.kv_group_count < 1
            or window.requested_physical_victims < 1
            or window.logical_candidate_limit
            != window.physical_candidate_limit // window.kv_group_count
            or len(context.candidates) > window.logical_candidate_limit
        ):
            raise ReplayError("structural audit candidate-window authority is invalid")

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        if self._pending_plan is not None:
            raise ReplayError("structural audit has an unclosed eviction plan")
        self._validate_context(context)
        assert context.pressure_snapshot is not None
        bounded = context.candidates[:SURVIVAL_WINDOW]
        if not bounded:
            raise ReplayError("structural audit candidate window is empty")
        plan = self.ranker.rank(
            tuple(
                SurvivalCandidate(
                    content_id=candidate.logical_content_id,
                    logical_bytes=candidate.logical_bytes,
                    last_access_event_seq=candidate.last_access_event_seq,
                    access_count=candidate.access_count,
                )
                for candidate in bounded
            ),
            required_free_bytes=context.required_free_bytes,
            event_seq=context.event_seq,
            pressure=self._effective_pressure(
                context.pressure_snapshot.cpu_pressure
            ),
        )
        self._pending_plan = plan
        self._record_mutation(
            "eviction_plan_opened",
            {"plan_id": plan.plan_id, "event_seq": plan.event_seq},
        )
        return VictimDecision(
            logical_content_ids=plan.selected_ids,
            candidate_scores={
                content_id: score
                for content_id, score in zip(plan.candidate_ids, plan.scores)
            },
            reason=plan.reason,
            policy_state_digest=self._policy_state_digest(),
        )

    def _finish_eviction(self, feedback: ReplayFeedback) -> None:
        plan = self._pending_plan
        self._pending_plan = None
        if plan is None:
            raise ReplayError("structural audit received eviction feedback without a plan")
        exact_success = (
            feedback.success
            and feedback.event_seq == plan.event_seq
            and feedback.logical_content_ids == plan.selected_ids
            and feedback.fallback_reason is None
            and feedback.outcome == "logical_applied"
        )
        self.ranker.commit_decision(
            plan,
            applied_ids=feedback.logical_content_ids,
            success=exact_success,
        )
        self._record_mutation(
            "eviction_plan_closed",
            {
                "plan_id": plan.plan_id,
                "event_seq": feedback.event_seq,
                "exact_success": exact_success,
            },
        )
        if not exact_success:
            raise ReplayError("structural audit eviction terminal closure is inconsistent")

    def _stage_access(self, feedback: ReplayFeedback) -> None:
        event = self._pending_accesses.get(feedback.event_seq)
        if event is None:
            raise ReplayError("structural audit access feedback has no matching event")
        if feedback.logical_content_ids != (event.logical_content_id,):
            raise ReplayError("structural audit access feedback identity differs")
        self._pending_accesses.pop(feedback.event_seq)
        if not feedback.success:
            self._record_mutation(
                "access_feedback_dropped",
                {"event_seq": feedback.event_seq},
            )
            return
        generation = event.chain_generation
        if generation is None:
            raise ReplayError("structural audit access lost its chain generation")
        observations = self._staged_by_generation.setdefault(generation, [])
        observations.append(
            _CompletedObservation(
                content_id=event.logical_content_id,
                event_seq=event.event_seq,
                access_role=(
                    feedback.access_role
                    if feedback.access_role is not None
                    else "unknown"
                ),
                prefix_break_recall=(
                    feedback.prefix_break_recall
                    if feedback.prefix_break_recall is not None
                    else "unknown"
                ),
                missed=feedback.action == "miss_insert",
            )
        )
        self._staged_count += 1
        self._record_mutation(
            "access_feedback_staged",
            {
                "generation": generation,
                "event_seq": feedback.event_seq,
                "content_id": event.logical_content_id,
            },
        )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if feedback.action == "evict":
            self._finish_eviction(feedback)
            return
        if feedback.action in {"hit", "miss_insert"}:
            self._stage_access(feedback)
            return
        raise ReplayError("structural audit feedback action is unsupported")

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        if generation != self._open_generation:
            raise ReplayError("structural audit chain close is unknown or duplicated")
        if event_seq < self._open_generation_max_event_seq:
            raise ReplayError("structural audit chain close precedes an observation")
        if any(
            event.chain_generation == generation
            for event in self._pending_accesses.values()
        ):
            raise ReplayError("structural audit chain closed before access feedback")
        observations = list(self._staged_by_generation.get(generation, []))
        if any(observation.event_seq > event_seq for observation in observations):
            raise ReplayError("structural audit chain close precedes staged feedback")
        if commit_allowed:
            try:
                self.ranker.validate_completed_accesses(
                    tuple(
                        (
                            observation.content_id,
                            observation.event_seq,
                            observation.access_role,
                            observation.prefix_break_recall,
                        )
                        for observation in observations
                    )
                )
            except ValueError as exc:
                raise ReplayError("structural audit staged feedback is invalid") from exc
        for observation in observations if commit_allowed else ():
            self.ranker.observe_completed_access(
                observation.content_id,
                event_seq=observation.event_seq,
                access_role=observation.access_role,
                prefix_break_recall=observation.prefix_break_recall,
            )
            target = 1.0 if observation.missed else 0.0
            self._fast_miss_pressure += (target - self._fast_miss_pressure) / 16.0
            self._slow_miss_pressure += (target - self._slow_miss_pressure) / 256.0
            self._pressure_updates += 1
        self._staged_by_generation.pop(generation, None)
        self._staged_count -= len(observations)
        self._last_closed_generation = generation
        self._open_generation = None
        self._open_generation_max_event_seq = -1
        self._record_mutation(
            "chain_closed",
            {
                "generation": generation,
                "event_seq": event_seq,
                "commit_allowed": commit_allowed,
                "observation_count": len(observations),
            },
        )

    def snapshot(self) -> dict[str, object]:
        return {
            "adapter_id": self.adapter_id,
            "analysis_only": self.analysis_only,
            "pending_accesses": len(self._pending_accesses),
            "pending_observations": self._staged_count,
            "pending_generations": len(self._staged_by_generation),
            "pending_eviction": self._pending_plan is not None,
            "open_generation": self._open_generation,
            "last_closed_generation": self._last_closed_generation,
            "state_version": self._state_version,
            "state_digest": self._state_digest,
            "pressure": {
                "fast_miss_ewma": self._fast_miss_pressure,
                "slow_miss_ewma": self._slow_miss_pressure,
                "updates": self._pressure_updates,
            },
            "ranker": self.ranker.snapshot(),
        }


__all__ = [
    "CausalSurvivalAuditPolicy",
    "STRUCTURAL_AUDIT_ADAPTER_ID",
    "STRUCTURAL_AUDIT_PENDING_CAP",
]
