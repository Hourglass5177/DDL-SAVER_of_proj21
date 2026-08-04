"""Pressure-adaptive continuous-prefix eviction engine.

The engine is intentionally scheduler-local.  Selection only records a
proposal; the delayed Ghost ledger is mutated by ``record_eviction`` after the
cache policy has actually removed a victim.  A later access supplies partial,
age-decayed loss to the experts that supported that eviction.
"""

from __future__ import annotations

import threading
from typing import Any

from src.saver.scoring.pace_learner import (
    PACECandidate,
    PACEGhostTracker,
    PACE_SCORING_CONTRACT,
    PressureAdaptiveExpertWeights,
    rank_candidates,
    select_required,
)
from src.saver.storage.base import Tier


class PACEEvictionEngine:
    """Bounded O(window) victim selection with transactional Ghost feedback."""

    algorithm = "pressure_conditioned_negative_entropy_multiplicative_weights"
    selection_contract = (
        "fixed_physical_window_logical_group_score_exact_physical_n"
    )
    ghost_key_scope = "logical_content"
    scoring_contract = PACE_SCORING_CONTRACT

    def __init__(
        self,
        *,
        ghost_max_registry: int = 512,
        ghost_feedback_half_life_steps: float = 64.0,
        ghost_min_feedback_weight: float = 0.01,
    ) -> None:
        self.learner = PressureAdaptiveExpertWeights()
        self.ghosts = PACEGhostTracker(
            max_registry=ghost_max_registry,
            feedback_half_life_steps=ghost_feedback_half_life_steps,
            min_feedback_weight=ghost_min_feedback_weight,
        )
        self._lock = threading.RLock()
        self._pending_evictions: dict[Any, dict[str, Any]] = {}
        self._committed_logical_evictions: set[Any] = set()
        self._selection_count = 0
        self._fallback_count = 0
        self._current_step = 0

    @staticmethod
    def _bounded_pressure(value: Any) -> float:
        if value is None:
            # Missing stays missing at the adapter boundary; the learner uses
            # an explicit neutral interpolation rather than inventing low
            # pressure.
            return 0.5
        try:
            pressure = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if pressure != pressure:
            return 0.0
        return min(1.0, max(0.0, pressure))

    @staticmethod
    def _candidate(
        key: Any,
        metadata: dict[str, Any],
        *,
        current_step: int,
    ) -> PACECandidate:
        last_access_step = max(0, int(metadata.get("last_access_step", 0) or 0))
        return PACECandidate(
            key=key,
            # Production eviction asks for physical blocks.  Every key is one
            # equally-sized selectable unit; replay adapters may use bytes.
            logical_bytes=1,
            token_start=max(0, int(metadata.get("token_start", 0) or 0)),
            token_count=max(1, int(metadata.get("token_count", 1) or 1)),
            age_steps=max(0, current_step - last_access_step),
            access_count=max(0, int(metadata.get("access_count", 0) or 0)),
            reuse_count=max(0, int(metadata.get("reuse_count", 0) or 0)),
            shared_prefix_degree=max(
                0, int(metadata.get("shared_prefix_degree", 0) or 0)
            ),
            dependent_count=max(
                0, int(metadata.get("dependent_count", 0) or 0)
            ),
            is_complete=bool(metadata.get("is_complete", False)),
        )

    @classmethod
    def _group_candidates(
        cls,
        candidates: list[tuple[Any, dict[str, Any]]],
        *,
        current_step: int,
    ) -> tuple[
        list[PACECandidate],
        dict[Any, list[Any]],
        dict[Any, int],
    ]:
        """Collapse only the supplied physical window into logical groups.

        The adapter never widens the window or reads another resident.  A
        logical group may therefore contain fewer than ``expected_kv_groups``
        physical keys at a truncated/safety-filtered boundary; selecting that
        group still returns only keys present in the original window.
        """

        physical_by_logical: dict[Any, list[Any]] = {}
        metadata_by_logical: dict[Any, list[dict[str, Any]]] = {}
        first_physical_index: dict[Any, int] = {}
        expected_by_logical: dict[Any, int] = {}
        groups_seen: dict[Any, set[int]] = {}
        for index, (physical_key, metadata) in enumerate(candidates):
            has_logical_identity = "logical_content_id" in metadata
            logical_key = (
                metadata["logical_content_id"]
                if has_logical_identity
                else physical_key
            )
            try:
                hash(logical_key)
            except TypeError as exc:
                raise ValueError("PACE logical_content_id must be hashable") from exc
            expected_groups = max(
                1, int(metadata.get("expected_kv_groups", 1) or 1)
            )
            group_index = int(metadata.get("group_index", 0) or 0)
            if group_index < 0 or group_index >= expected_groups:
                raise ValueError("PACE physical group index is outside geometry")
            if logical_key in expected_by_logical and (
                expected_by_logical[logical_key] != expected_groups
            ):
                raise ValueError("PACE logical group changes expected geometry")
            if group_index in groups_seen.setdefault(logical_key, set()):
                raise ValueError("PACE logical group repeats a physical group index")
            groups_seen[logical_key].add(group_index)
            expected_by_logical[logical_key] = expected_groups
            first_physical_index.setdefault(logical_key, index)
            physical_by_logical.setdefault(logical_key, []).append(physical_key)
            metadata_by_logical.setdefault(logical_key, []).append(metadata)

        normalized: list[PACECandidate] = []
        for logical_key, metadata_rows in metadata_by_logical.items():
            physical = [
                cls._candidate(logical_key, metadata, current_step=current_step)
                for metadata in metadata_rows
            ]
            normalized.append(
                PACECandidate(
                    key=logical_key,
                    # The selection threshold remains physical: this is the
                    # number of selectable keys from this logical group inside
                    # the fixed window, not the full resident group count.
                    logical_bytes=len(physical),
                    token_start=min(item.token_start for item in physical),
                    token_count=max(item.token_count for item in physical),
                    # Conservatively preserve a logical block when any
                    # supplied group has stronger observed reuse evidence.
                    age_steps=min(item.age_steps for item in physical),
                    access_count=max(item.access_count for item in physical),
                    reuse_count=max(item.reuse_count for item in physical),
                    shared_prefix_degree=max(
                        int(item.shared_prefix_degree or 0) for item in physical
                    ),
                    dependent_count=max(
                        int(item.dependent_count or 0) for item in physical
                    ),
                    is_complete=all(bool(item.is_complete) for item in physical),
                )
            )
        return normalized, physical_by_logical, first_physical_index

    def select_victims(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        tier: Tier,
        finished_ids: set[Any] | None = None,
        *,
        current_step: int | None = None,
        pressure: float | None = None,
    ) -> list[Any]:
        """Return exactly ``n`` proposed physical victims from one fixed window."""
        del tier, finished_ids
        step = max(0, int(current_step or 0))
        observed_pressure = self._bounded_pressure(pressure)
        with self._lock:
            self._current_step = max(self._current_step, step)
            # A proposal that was not committed before the next selection is
            # abandoned.  It must never leak into Ghost learning state.
            self._pending_evictions.clear()
            self._committed_logical_evictions.clear()
            if n <= 0:
                return []
            if len(candidates) < n:
                return []
            (
                normalized,
                physical_by_logical,
                first_physical_index,
            ) = self._group_candidates(candidates, current_step=step)
            ranking = rank_candidates(
                normalized,
                pressure=observed_pressure,
                learner=self.learner,
            )
            selected_logical = select_required(
                normalized,
                ranking,
                required_free_bytes=n,
            )
            selected_logical_set = set(selected_logical)
            if not selected_logical_set:
                self._fallback_count += 1
                return []
            # ``select_required`` returns every group above one deterministic
            # threshold.  Emit all strictly better groups, then only the
            # physical remainder needed from the threshold group.  This keeps
            # the returned cardinality exactly ``n`` without sorting.
            rank_key = {
                logical_key: (
                    -float(ranking.combined_evictability[logical_key]),
                    first_physical_index[logical_key],
                )
                for logical_key in selected_logical_set
            }
            threshold_logical = max(
                selected_logical_set,
                key=lambda logical_key: rank_key[logical_key],
            )
            better_logical = selected_logical_set - {threshold_logical}
            chosen = {
                physical_key
                for candidate in normalized
                if candidate.key in better_logical
                for physical_key in physical_by_logical[candidate.key]
            }
            needed = n - len(chosen)
            if needed > 0:
                chosen.update(
                    physical_by_logical[threshold_logical][:needed]
                )
            selected = [
                physical_key
                for physical_key, _metadata in candidates
                if physical_key in chosen
            ]
            if len(selected) != n:
                self._fallback_count += 1
                return []
            logical_by_physical = {
                physical_key: logical_key
                for logical_key, physical_keys in physical_by_logical.items()
                for physical_key in physical_keys
            }
            for physical_key in selected:
                logical_key = logical_by_physical[physical_key]
                self._pending_evictions[physical_key] = {
                    "logical_key": logical_key,
                    "pressure": ranking.pressure,
                    "expert_blame": dict(ranking.expert_blame[logical_key]),
                    "observation_step": step,
                }
            self._selection_count += 1
            return selected

    def record_eviction(
        self,
        block_id: Any,
        metadata: dict[str, Any] | None = None,
        *,
        observation_step: int | None = None,
    ) -> bool:
        """Commit Ghost state only for a successfully applied proposal."""
        del metadata
        with self._lock:
            proposal = self._pending_evictions.pop(block_id, None)
            if proposal is None:
                return False
            logical_key = proposal["logical_key"]
            if logical_key in self._committed_logical_evictions:
                return False
            self._committed_logical_evictions.add(logical_key)
            # A partial logical-group eviction may be followed by another
            # physical eviction before recall.  Preserve the first causal
            # decision instead of overwriting and over-weighting one loss.
            if logical_key in self.ghosts.evicted_registry:
                return False
            step = (
                max(0, int(observation_step))
                if observation_step is not None
                else int(proposal["observation_step"])
            )
            self.ghosts.record_eviction(
                logical_key,
                pressure=float(proposal["pressure"]),
                expert_blame=proposal["expert_blame"],
                observation_step=step,
            )
            return True

    def discard_pending_proposals(self) -> None:
        """Abort every uncommitted selection without creating Ghost state."""

        with self._lock:
            self._pending_evictions.clear()
            self._committed_logical_evictions.clear()

    def on_access(
        self,
        block_id: Any,
        metadata: dict[str, Any] | None = None,
        *,
        current_step: int | None = None,
    ) -> bool:
        """Apply delayed loss when a previously evicted key is observed again."""
        del metadata
        with self._lock:
            self._current_step += 1
            step = (
                max(0, int(current_step))
                if current_step is not None
                else self._current_step
            )
            recall = self.ghosts.recall(block_id, current_step=step)
            if recall is None:
                return False
            self.learner.update(
                recall["expert_blame"],
                pressure=float(recall["pressure"]),
                feedback_weight=float(recall["feedback_weight"]),
            )
            return True

    def weight_snapshot(self, pressure: float | None = None) -> dict[str, float]:
        with self._lock:
            return self.learner.weights(self._bounded_pressure(pressure))

    def snapshot(
        self,
        pressure: float | None = None,
        *,
        pressure_available: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            available = (
                pressure is not None
                if pressure_available is None
                else bool(pressure_available)
            )
            return {
                "algorithm": self.algorithm,
                "selection_contract": self.selection_contract,
                "ghost_key_scope": self.ghost_key_scope,
                "scoring_contract": self.scoring_contract,
                "pressure_available": available,
                "pressure": self._bounded_pressure(pressure),
                "weights": self.learner.weights(
                    self._bounded_pressure(pressure)
                ),
                "learner": self.learner.snapshot(),
                "ghost": {
                    "max_registry": self.ghosts.max_registry,
                    "feedback_half_life_steps": (
                        self.ghosts.feedback_half_life_steps
                    ),
                    "min_feedback_weight": self.ghosts.min_feedback_weight,
                    "registry_entry_count": len(self.ghosts.evicted_registry),
                    "total_evictions": self.ghosts.total_evictions,
                    "total_recalls": self.ghosts.total_recalls,
                    "censored_recalls": self.ghosts.censored_recalls,
                    "registry_overflow_evictions": (
                        self.ghosts.registry_overflow_evictions
                    ),
                    "overwritten_evictions": self.ghosts.overwritten_evictions,
                    "last_feedback_weight": self.ghosts.last_feedback_weight,
                },
                "selection_count": self._selection_count,
                "fallback_count": self._fallback_count,
                "pending_proposal_count": len(self._pending_evictions),
                "current_step": self._current_step,
            }

    def reset(self) -> None:
        with self._lock:
            self.learner = PressureAdaptiveExpertWeights()
            self.ghosts.clear()
            self._pending_evictions.clear()
            self._committed_logical_evictions.clear()
            self._selection_count = 0
            self._fallback_count = 0
            self._current_step = 0


__all__ = ["PACEEvictionEngine"]
