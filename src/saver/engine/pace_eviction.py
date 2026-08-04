"""Feedback-compiled pressure-adaptive prefix eviction engine.

Selection only records a proposal.  The Ghost ledger changes after a real
eviction; later real recalls stage credit that updates the negative-entropy
multiplicative-weight learner only when its request chain closes cleanly.
Expired feedback remains censored.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Mapping, NamedTuple

from src.saver.scoring.pace_learner import (
    PACE_COMPILED_STATE_CONTRACT,
    PACE_EXPERTS,
    PACE_LRU_BYPASS_PRESSURE,
    PACE_PREFIX_BREAK_CLASSES,
    PACE_PREFIX_BREAK_UNKNOWN,
    PACE_SCORING_CONTRACT,
    PACE_TIER_MAX,
    PACEChainCreditLedger,
    PACECompiledWeights,
    PACEGhostTracker,
    PACEPressureEpisodeTracker,
    PACEProtection,
    PressureAdaptiveExpertWeights,
    compile_candidate_protection,
    compile_recency_tier,
    pace_evictability_tier,
    pace_expert_blame,
)
from src.saver.storage.base import Tier


class _PendingEviction(NamedTuple):
    logical_key: Any
    pressure: float
    expert_blame: tuple[float, float, float]
    observation_step: int
    episode_generation: int


class _GroupState:
    __slots__ = (
        "logical_key",
        "first_index",
        "physical_keys",
        "expected_groups",
        "seen_groups",
        "recency_tier",
        "reuse_tier",
        "frontier_tier",
        "evictability_tier",
    )

    def __init__(
        self,
        logical_key: Any,
        first_index: int,
        physical_key: Any,
        expected_groups: int,
        group_index: int,
        recency_tier: int,
        reuse_tier: int,
        frontier_tier: int,
    ) -> None:
        self.logical_key = logical_key
        self.first_index = first_index
        self.physical_keys = [physical_key]
        self.expected_groups = expected_groups
        self.seen_groups = 1 << group_index
        self.recency_tier = recency_tier
        self.reuse_tier = reuse_tier
        self.frontier_tier = frontier_tier
        self.evictability_tier = 0


class PACEEvictionEngine:
    """Bounded tier selection with transactional Ghost feedback."""

    algorithm = (
        "pressure_conditioned_transactional_chain_credit_"
        "negative_entropy_multiplicative_weights"
    )
    selection_contract = (
        "fixed_physical_window_feedback_compiled_tier_linear_exact_physical_n.v3"
    )
    ghost_key_scope = "logical_content"
    scoring_contract = PACE_SCORING_CONTRACT
    compiled_state_contract = PACE_COMPILED_STATE_CONTRACT
    snapshot_version = 3

    def __init__(
        self,
        *,
        ghost_max_registry: int = 512,
        ghost_feedback_half_life_steps: float = 64.0,
        ghost_min_feedback_weight: float = 0.01,
        lru_bypass_pressure: float = PACE_LRU_BYPASS_PRESSURE,
    ) -> None:
        if (
            not math.isfinite(lru_bypass_pressure)
            or not 0.0 <= lru_bypass_pressure <= 1.0
        ):
            raise ValueError("lru_bypass_pressure must be finite and in [0, 1]")
        self.learner = PressureAdaptiveExpertWeights()
        self.ghosts = PACEGhostTracker(
            max_registry=ghost_max_registry,
            feedback_half_life_steps=ghost_feedback_half_life_steps,
            min_feedback_weight=ghost_min_feedback_weight,
        )
        self.pressure_episodes = PACEPressureEpisodeTracker(
            high_threshold=lru_bypass_pressure
        )
        self.chain_credit = PACEChainCreditLedger(
            high_threshold=lru_bypass_pressure
        )
        self.lru_bypass_pressure = float(lru_bypass_pressure)
        self._lock = threading.RLock()
        self._pending_evictions: dict[Any, _PendingEviction] = {}
        self._committed_logical_evictions: set[Any] = set()
        self._selection_count = 0
        self._fallback_count = 0
        self._lru_bypass_count = 0
        self._current_step = 0
        self._last_applied_prefix_break_feedback: dict[str, Any] | None = None

    @staticmethod
    def _bounded_pressure(value: Any) -> float:
        if value is None:
            return 0.5
        try:
            pressure = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(pressure):
            return 0.0
        return min(1.0, max(0.0, pressure))

    @staticmethod
    def _strict_nonnegative_int(value: Any, name: str) -> int:
        if type(value) is not int:
            raise ValueError(f"PACE {name} must be an integer")
        if value < 0:
            raise ValueError(f"PACE {name} must be non-negative")
        return value

    @classmethod
    def _candidate_tiers(
        cls,
        metadata: Mapping[str, Any],
        *,
        current_step: int,
    ) -> tuple[int, int, int]:
        """Consume strict compiled tiers, or deterministically compile raw state."""

        compiled_fields = (
            "pace_compiled_contract",
            "pace_compiled_only",
            "pace_protection",
            "pace_recency_tier",
            "pace_reuse_tier",
            "pace_frontier_tier",
        )
        has_compiled_state = any(field in metadata for field in compiled_fields)
        protection_state = metadata.get("pace_protection")
        contract = metadata.get("pace_compiled_contract")
        if has_compiled_state:
            if contract != PACE_COMPILED_STATE_CONTRACT:
                raise ValueError("PACE compiled candidate identity is invalid")
            if protection_state is not None and (
                "pace_reuse_tier" in metadata or "pace_frontier_tier" in metadata
            ):
                raise ValueError("PACE candidate has duplicate compiled protection")
            compiled_only = metadata.get("pace_compiled_only", False)
            if not isinstance(compiled_only, bool):
                raise ValueError("PACE compiled-only marker is invalid")
            if protection_state is None:
                if not all(
                    field in metadata
                    for field in ("pace_reuse_tier", "pace_frontier_tier")
                ):
                    raise ValueError("PACE compiled candidate tiers are incomplete")
                reuse_tier = metadata["pace_reuse_tier"]
                frontier_tier = metadata["pace_frontier_tier"]
                for value, name in (
                    (reuse_tier, "reuse"),
                    (frontier_tier, "frontier"),
                ):
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or not 0 <= value <= PACE_TIER_MAX
                    ):
                        raise ValueError(f"PACE compiled {name} tier is invalid")
            elif isinstance(protection_state, PACEProtection):
                protection = protection_state
                # NamedTuple construction can be bypassed through tuple APIs;
                # revalidate before using external compiled state.
                PACEProtection.from_snapshot(protection.snapshot())
                reuse_tier = protection.reuse_tier
                frontier_tier = protection.frontier_tier
            elif isinstance(protection_state, Mapping):
                protection = PACEProtection.from_snapshot(protection_state)
                reuse_tier = protection.reuse_tier
                frontier_tier = protection.frontier_tier
            else:
                raise ValueError("PACE compiled protection state is invalid")
            recency_tier = compile_recency_tier(
                current_step=current_step,
                last_access_step=metadata.get("last_access_step", 0),
            )
            if "pace_recency_tier" in metadata:
                supplied_recency = metadata["pace_recency_tier"]
                if (
                    type(supplied_recency) is not int
                    or supplied_recency != recency_tier
                ):
                    raise ValueError("PACE compiled recency tier is stale")

            raw_mask = (
                (1 if "access_count" in metadata else 0)
                | (2 if "reuse_count" in metadata else 0)
                | (4 if "token_start" in metadata else 0)
                | (8 if "token_count" in metadata else 0)
            )
            has_raw_state = bool(raw_mask) or any(
                field in metadata
                for field in (
                    "shared_prefix_degree",
                    "dependent_count",
                    "is_complete",
                    "position_known",
                )
            )
            if compiled_only and has_raw_state:
                raise ValueError("PACE compiled-only candidate contains raw state")
            if has_raw_state:
                if raw_mask != 15:
                    raise ValueError("PACE raw protection state is incomplete")
                expected = compile_candidate_protection(
                    access_count=metadata["access_count"],
                    reuse_count=metadata["reuse_count"],
                    token_start=metadata["token_start"],
                    token_count=metadata["token_count"],
                    shared_prefix_degree=metadata.get("shared_prefix_degree"),
                    dependent_count=metadata.get("dependent_count"),
                    is_complete=metadata.get("is_complete"),
                    position_known=metadata.get("position_known", True),
                )
                if (
                    reuse_tier != expected.reuse_tier
                    or frontier_tier != expected.frontier_tier
                ):
                    raise ValueError(
                        "PACE compiled protection does not close raw state"
                    )
            return recency_tier, reuse_tier, frontier_tier

        recency_tier = compile_recency_tier(
            current_step=current_step,
            last_access_step=metadata.get("last_access_step", 0),
        )
        protection = compile_candidate_protection(
            access_count=metadata.get("access_count", 0),
            reuse_count=metadata.get("reuse_count", 0),
            token_start=metadata.get("token_start", 0),
            token_count=metadata.get("token_count", 1),
            shared_prefix_degree=metadata.get("shared_prefix_degree"),
            dependent_count=metadata.get("dependent_count"),
            is_complete=metadata.get("is_complete"),
            position_known=metadata.get("position_known", True),
        )
        return recency_tier, protection.reuse_tier, protection.frontier_tier

    @classmethod
    def compile_candidate_state(
        cls,
        metadata: Mapping[str, Any],
        *,
        current_step: int | None = None,
    ) -> dict[str, Any]:
        """Compile only stable reuse/frontier state for a compact input row.

        The returned mapping is compiled-only and must not be merged with raw
        protection fields.  ``last_access_step`` remains a separate dynamic
        input so recency is recomputed for every decision.  ``current_step`` is
        accepted for adapter compatibility but intentionally not consumed.
        """

        del current_step
        protection = compile_candidate_protection(
            access_count=metadata.get("access_count", 0),
            reuse_count=metadata.get("reuse_count", 0),
            token_start=metadata.get("token_start", 0),
            token_count=metadata.get("token_count", 1),
            shared_prefix_degree=metadata.get("shared_prefix_degree"),
            dependent_count=metadata.get("dependent_count"),
            is_complete=metadata.get("is_complete"),
            position_known=metadata.get("position_known", True),
        )
        return {
            "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
            "pace_compiled_only": True,
            "pace_reuse_tier": protection.reuse_tier,
            "pace_frontier_tier": protection.frontier_tier,
        }

    def compiled_weights(self, pressure: float | None) -> PACECompiledWeights:
        """Public allocation-free interface for caller-precompiled expert weights."""

        with self._lock:
            return self.learner.compiled_weights(self._bounded_pressure(pressure))

    @staticmethod
    def _logical_geometry(
        physical_key: Any,
        metadata: Mapping[str, Any],
    ) -> tuple[Any, int, int]:
        logical_key = metadata.get("logical_content_id", physical_key)
        try:
            hash(logical_key)
            hash(physical_key)
        except TypeError as exc:
            raise ValueError("PACE physical/logical keys must be hashable") from exc
        expected_groups = PACEEvictionEngine._strict_nonnegative_int(
            metadata.get("expected_kv_groups", 1),
            "expected_kv_groups",
        )
        if expected_groups <= 0:
            raise ValueError("PACE expected_kv_groups must be positive")
        group_index = PACEEvictionEngine._strict_nonnegative_int(
            metadata.get("group_index", 0),
            "group_index",
        )
        if group_index >= expected_groups:
            raise ValueError("PACE physical group index is outside geometry")
        return logical_key, expected_groups, group_index

    def _record_proposal(
        self,
        physical_key: Any,
        logical_key: Any,
        *,
        pressure: float,
        blame: tuple[float, float, float],
        step: int,
    ) -> None:
        self._pending_evictions[physical_key] = _PendingEviction(
            logical_key,
            pressure,
            blame,
            step,
            self.pressure_episodes.current_generation,
        )

    def _select_lru_bypass(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        *,
        pressure: float,
        step: int,
    ) -> list[Any]:
        validated: list[tuple[Any, Any]] = []
        physical_seen: set[Any] = set()
        logical_geometry: dict[Any, tuple[int, int]] = {}
        for physical_key, metadata in candidates[:n]:
            logical_key, expected_groups, group_index = self._logical_geometry(
                physical_key, metadata
            )
            if physical_key in physical_seen:
                raise ValueError("PACE candidate window repeats a physical key")
            physical_seen.add(physical_key)
            prior_geometry = logical_geometry.get(logical_key)
            group_bit = 1 << group_index
            if prior_geometry is None:
                logical_geometry[logical_key] = (expected_groups, group_bit)
            else:
                prior_expected, seen_groups = prior_geometry
                if prior_expected != expected_groups:
                    raise ValueError("PACE logical group changes expected geometry")
                if seen_groups & group_bit:
                    raise ValueError(
                        "PACE logical group repeats a physical group index"
                    )
                logical_geometry[logical_key] = (
                    expected_groups,
                    seen_groups | group_bit,
                )
            self._candidate_tiers(metadata, current_step=step)
            validated.append((physical_key, logical_key))

        for physical_key, logical_key in validated:
            self._record_proposal(
                physical_key,
                logical_key,
                pressure=pressure,
                blame=(1.0, 0.0, 0.0),
                step=step,
            )
        self._lru_bypass_count += 1
        return [physical_key for physical_key, _logical_key in validated]

    def _select_single_group_one(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        *,
        compiled: PACECompiledWeights,
        pressure: float,
        step: int,
    ) -> list[Any] | None:
        """Common path: one scan, no per-candidate object or container."""

        first_metadata = candidates[0][1]
        if (
            first_metadata.get("pace_compiled_contract")
            == PACE_COMPILED_STATE_CONTRACT
            and first_metadata.get("pace_compiled_only") is True
            and "pace_reuse_tier" in first_metadata
            and "pace_frontier_tier" in first_metadata
        ):
            return self._select_compiled_single_group_one(
                candidates,
                compiled=compiled,
                pressure=pressure,
                step=step,
            )

        best_key: Any = None
        best_logical: Any = None
        best_tier = -1
        best_recency = 0
        best_reuse = 0
        best_frontier = 0
        combine_tier = pace_evictability_tier
        for physical_key, metadata in candidates:
            logical_key, expected_groups, group_index = self._logical_geometry(
                physical_key, metadata
            )
            if expected_groups != 1:
                return None
            if group_index != 0:
                raise ValueError("PACE single-group candidate has nonzero group index")
            recency, reuse_tier, frontier_tier = self._candidate_tiers(
                metadata, current_step=step
            )
            tier = combine_tier(
                recency, reuse_tier, frontier_tier, compiled
            )
            if tier > best_tier:
                best_key = physical_key
                best_logical = logical_key
                best_tier = tier
                best_recency = recency
                best_reuse = reuse_tier
                best_frontier = frontier_tier
        if best_tier < 0:
            return []
        self._record_proposal(
            best_key,
            best_logical,
            pressure=pressure,
            blame=pace_expert_blame(
                best_recency, best_reuse, best_frontier, compiled
            ),
            step=step,
        )
        return [best_key]

    def _select_compiled_single_group_one(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        *,
        compiled: PACECompiledWeights,
        pressure: float,
        step: int,
    ) -> list[Any] | None:
        """Allocation-free inner scan for caller-compiled single-group state."""

        best_key: Any = None
        best_logical: Any = None
        best_tier = -1
        best_recency = 0
        best_reuse = 0
        best_frontier = 0
        combine_tier = pace_evictability_tier
        for physical_key, metadata in candidates:
            expected_groups = metadata.get("expected_kv_groups", 1)
            group_index = metadata.get("group_index", 0)
            if type(expected_groups) is not int:
                raise ValueError("PACE expected_kv_groups must be an integer")
            if expected_groups != 1:
                return None
            if type(group_index) is not int or group_index != 0:
                raise ValueError("PACE single-group candidate has invalid geometry")
            if (
                metadata.get("pace_compiled_contract")
                != PACE_COMPILED_STATE_CONTRACT
                or metadata.get("pace_compiled_only") is not True
            ):
                raise ValueError("PACE compiled candidate identity is invalid")
            try:
                reuse_tier = metadata["pace_reuse_tier"]
                frontier_tier = metadata["pace_frontier_tier"]
            except KeyError as exc:
                raise ValueError("PACE compiled candidate tiers are incomplete") from exc
            last_access_step = metadata.get("last_access_step", 0)
            if type(last_access_step) is not int or last_access_step < 0:
                raise ValueError("PACE last_access_step must be an integer")
            age_steps = step - last_access_step
            recency = 0 if age_steps <= 0 else age_steps.bit_length()
            if recency > PACE_TIER_MAX:
                recency = PACE_TIER_MAX
            supplied_recency = metadata.get("pace_recency_tier")
            if supplied_recency is not None and (
                type(supplied_recency) is not int or supplied_recency != recency
            ):
                raise ValueError("PACE compiled recency tier is stale")
            if (
                type(reuse_tier) is not int
                or type(frontier_tier) is not int
                or not 0 <= reuse_tier <= PACE_TIER_MAX
                or not 0 <= frontier_tier <= PACE_TIER_MAX
            ):
                raise ValueError("PACE compiled candidate tiers are invalid")
            if (
                "access_count" in metadata
                or "reuse_count" in metadata
                or "token_start" in metadata
                or "token_count" in metadata
                or "shared_prefix_degree" in metadata
                or "dependent_count" in metadata
                or "is_complete" in metadata
                or "position_known" in metadata
                or "pace_protection" in metadata
            ):
                raise ValueError("PACE compiled-only candidate contains raw state")
            tier = combine_tier(
                recency, reuse_tier, frontier_tier, compiled
            )
            if tier > best_tier:
                logical_key = metadata.get("logical_content_id", physical_key)
                try:
                    hash(logical_key)
                    hash(physical_key)
                except TypeError as exc:
                    raise ValueError(
                        "PACE physical/logical keys must be hashable"
                    ) from exc
                best_key = physical_key
                best_logical = logical_key
                best_tier = tier
                best_recency = recency
                best_reuse = reuse_tier
                best_frontier = frontier_tier
        if best_tier < 0:
            return []
        self._record_proposal(
            best_key,
            best_logical,
            pressure=pressure,
            blame=pace_expert_blame(
                best_recency, best_reuse, best_frontier, compiled
            ),
            step=step,
        )
        return [best_key]

    def _select_grouped(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        *,
        compiled: PACECompiledWeights,
        pressure: float,
        step: int,
    ) -> list[Any]:
        groups: dict[Any, _GroupState] = {}
        physical_seen: set[Any] = set()
        for index, (physical_key, metadata) in enumerate(candidates):
            logical_key, expected_groups, group_index = self._logical_geometry(
                physical_key, metadata
            )
            if physical_key in physical_seen:
                raise ValueError("PACE candidate window repeats a physical key")
            physical_seen.add(physical_key)
            recency, reuse_tier, frontier_tier = self._candidate_tiers(
                metadata, current_step=step
            )
            group = groups.get(logical_key)
            if group is None:
                groups[logical_key] = _GroupState(
                    logical_key,
                    index,
                    physical_key,
                    expected_groups,
                    group_index,
                    recency,
                    reuse_tier,
                    frontier_tier,
                )
                continue
            if group.expected_groups != expected_groups:
                raise ValueError("PACE logical group changes expected geometry")
            group_bit = 1 << group_index
            if group.seen_groups & group_bit:
                raise ValueError("PACE logical group repeats a physical group index")
            group.seen_groups |= group_bit
            group.physical_keys.append(physical_key)
            group.recency_tier = min(group.recency_tier, recency)
            group.reuse_tier = max(group.reuse_tier, reuse_tier)
            group.frontier_tier = max(group.frontier_tier, frontier_tier)

        buckets: list[list[_GroupState]] = [
            [] for _tier in range(PACE_TIER_MAX + 1)
        ]
        for group in groups.values():
            group.evictability_tier = pace_evictability_tier(
                group.recency_tier,
                group.reuse_tier,
                group.frontier_tier,
                compiled,
            )
            buckets[group.evictability_tier].append(group)

        chosen: set[Any] = set()
        selected_groups: dict[Any, _GroupState] = {}
        remaining = n
        for tier in range(PACE_TIER_MAX, -1, -1):
            for group in buckets[tier]:
                take = min(remaining, len(group.physical_keys))
                if take <= 0:
                    break
                chosen.update(group.physical_keys[:take])
                selected_groups[group.logical_key] = group
                remaining -= take
                if remaining == 0:
                    break
            if remaining == 0:
                break
        if remaining != 0:
            return []

        selected: list[Any] = []
        for physical_key, metadata in candidates:
            if physical_key not in chosen:
                continue
            logical_key = metadata.get("logical_content_id", physical_key)
            group = selected_groups[logical_key]
            self._record_proposal(
                physical_key,
                logical_key,
                pressure=pressure,
                blame=pace_expert_blame(
                    group.recency_tier,
                    group.reuse_tier,
                    group.frontier_tier,
                    compiled,
                ),
                step=step,
            )
            selected.append(physical_key)
        return selected

    def select_victims(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        tier: Tier,
        finished_ids: set[Any] | None = None,
        *,
        current_step: int | None = None,
        pressure: float | None = None,
        compiled_weights: PACECompiledWeights | Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return exactly ``n`` physical proposals from the supplied LRU window."""

        del tier, finished_ids
        step = (
            0
            if current_step is None
            else self._strict_nonnegative_int(current_step, "current_step")
        )
        observed_pressure = self._bounded_pressure(pressure)
        with self._lock:
            self._current_step = max(self._current_step, step)
            self.pressure_episodes.observe(observed_pressure)
            self._pending_evictions.clear()
            self._committed_logical_evictions.clear()
            if n <= 0:
                return []
            if len(candidates) < n:
                return []
            if len(candidates) > max(64, 4 * n):
                raise ValueError("PACE candidate window exceeds max(64, 4*n)")
            if observed_pressure <= self.lru_bypass_pressure:
                selected = self._select_lru_bypass(
                    candidates,
                    n,
                    pressure=observed_pressure,
                    step=step,
                )
                self._selection_count += 1
                return selected

            if compiled_weights is None:
                compiled = self.learner.compiled_weights(observed_pressure)
            elif isinstance(compiled_weights, Mapping):
                compiled = PACECompiledWeights.from_snapshot(compiled_weights)
            else:
                compiled = compiled_weights
            expected_compiled = self.learner.compiled_weights(observed_pressure)
            if compiled is not expected_compiled:
                self.learner.validate_compiled_weights(
                    compiled, pressure=observed_pressure
                )
                if compiled != expected_compiled:
                    raise ValueError(
                        "PACE compiled weights do not close learner state"
                    )

            selected = None
            if n == 1:
                selected = self._select_single_group_one(
                    candidates,
                    compiled=compiled,
                    pressure=observed_pressure,
                    step=step,
                )
            if selected is None:
                selected = self._select_grouped(
                    candidates,
                    n,
                    compiled=compiled,
                    pressure=observed_pressure,
                    step=step,
                )
            if len(selected) != n:
                self._pending_evictions.clear()
                self._fallback_count += 1
                return []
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
            logical_key = proposal.logical_key
            if logical_key in self._committed_logical_evictions:
                return False
            self._committed_logical_evictions.add(logical_key)
            if logical_key in self.ghosts.evicted_registry:
                return False
            step = (
                max(0, int(observation_step))
                if observation_step is not None
                else proposal.observation_step
            )
            self.ghosts.record_eviction(
                logical_key,
                pressure=proposal.pressure,
                expert_blame=dict(
                    zip(
                        PACE_EXPERTS,
                        proposal.expert_blame,
                        strict=True,
                    )
                ),
                observation_step=step,
                episode_generation=proposal.episode_generation,
            )
            return True

    def discard_pending_proposals(self) -> None:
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
        """Stage chain credit only on a real recall of a committed Ghost."""

        feedback_class = (
            PACE_PREFIX_BREAK_UNKNOWN
            if metadata is None
            else metadata.get(
                "prefix_break_recall", PACE_PREFIX_BREAK_UNKNOWN
            )
        )
        if feedback_class not in PACE_PREFIX_BREAK_CLASSES:
            raise ValueError("PACE prefix-break recall class is invalid")
        with self._lock:
            if current_step is None:
                self._current_step += 1
                step = self._current_step
            else:
                step = max(0, int(current_step))
                self._current_step = max(self._current_step, step)
            is_ghost = block_id in self.ghosts.evicted_registry
            chain_generation = (
                None if metadata is None else metadata.get("pace_chain_generation")
            )
            missing_chain = (
                type(chain_generation) is not int or chain_generation <= 0
            )
            if (
                is_ghost
                and missing_chain
                and feedback_class != PACE_PREFIX_BREAK_UNKNOWN
            ):
                raise ValueError(
                    "PACE Ghost recall requires an opaque chain generation"
                )
            recall = self.ghosts.recall(
                block_id,
                current_step=step,
                prefix_break_recall=feedback_class,
            )
            if recall is None:
                return False
            if missing_chain:
                return True
            assert isinstance(chain_generation, int)
            self.chain_credit.stage(
                chain_generation,
                feedback_class=feedback_class,
                feedback_scale=recall["feedback_scale"],
                pressure=float(recall["pressure"]),
                expert_blame=recall["expert_blame"],
                eviction_episode_generation=int(
                    recall["eviction_episode_generation"]
                ),
            )
            return True

    def observe_pressure(self, pressure: float | None) -> int:
        """Advance the constant-state online episode from observed pressure."""

        observed = self._bounded_pressure(pressure)
        with self._lock:
            return self.pressure_episodes.observe(observed)

    def finish_feedback_chain(
        self,
        chain_generation: int,
        *,
        commit_allowed: bool,
        current_pressure: float | None,
    ) -> tuple[dict[str, Any], ...]:
        """Atomically commit or abort one opaque request-chain transaction."""

        observed = self._bounded_pressure(current_pressure)
        with self._lock:
            current_episode = self.pressure_episodes.observe(observed)
            regime = self.pressure_episodes.current_regime
            if regime is None:
                raise ValueError("PACE pressure episode is uninitialized")
            commits = self.chain_credit.finish(
                chain_generation,
                commit_allowed=commit_allowed,
                current_episode_generation=current_episode,
                current_regime=regime,
            )
            applied: list[dict[str, Any]] = []
            for commit in commits:
                losses = dict(zip(PACE_EXPERTS, commit.losses, strict=True))
                updated = self.learner.update(
                    losses,
                    pressure=commit.pressure,
                    feedback_weight=commit.feedback_weight,
                    update_fast=commit.update_fast,
                    update_slow=commit.update_slow,
                )
                if not updated:
                    continue
                self._last_applied_prefix_break_feedback = {
                    "feedback_class": commit.feedback_class,
                    "feedback_scale": commit.feedback_weight,
                }
                applied.append(
                    {
                        "feedback_class": commit.feedback_class,
                        "feedback_scale": commit.feedback_weight,
                        "update_fast": commit.update_fast,
                        "update_slow": commit.update_slow,
                        "source_count": commit.source_count,
                    }
                )
            return tuple(applied)

    def abort_feedback_chain(self, chain_generation: int, reason: str) -> bool:
        """Discard one incomplete chain without touching learner weights."""

        with self._lock:
            return self.chain_credit.abort(chain_generation, reason)

    def has_feedback_chain(self, chain_generation: int) -> bool:
        """Return whether request finish can consume staged chain state."""

        with self._lock:
            return self.chain_credit.contains(chain_generation)

    def last_applied_prefix_break_feedback(self) -> dict[str, Any] | None:
        with self._lock:
            return (
                None
                if self._last_applied_prefix_break_feedback is None
                else dict(self._last_applied_prefix_break_feedback)
            )

    def diagnostic_candidate_table(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        selected: list[Any],
        *,
        current_step: int,
        pressure: float | None,
    ) -> list[dict[str, Any]]:
        """Build the complete bounded table only for an explicit diagnostic."""

        step = self._strict_nonnegative_int(current_step, "current_step")
        observed_pressure = self._bounded_pressure(pressure)
        with self._lock:
            compiled = self.learner.compiled_weights(observed_pressure)
            physical_rows: list[tuple[int, Any, Any]] = []
            grouped_tiers: dict[Any, tuple[int, int, int]] = {}
            for index, (physical_key, metadata) in enumerate(candidates):
                logical_key, _expected_groups, _group_index = (
                    self._logical_geometry(physical_key, metadata)
                )
                tiers = self._candidate_tiers(metadata, current_step=step)
                prior = grouped_tiers.get(logical_key)
                grouped_tiers[logical_key] = (
                    tiers
                    if prior is None
                    else (
                        min(prior[0], tiers[0]),
                        max(prior[1], tiers[1]),
                        max(prior[2], tiers[2]),
                    )
                )
                physical_rows.append((index, physical_key, logical_key))
            scored: list[tuple[int, Any, tuple[int, int, int], int]] = []
            for index, physical_key, logical_key in physical_rows:
                tiers = grouped_tiers[logical_key]
                total = pace_evictability_tier(*tiers, compiled)
                scored.append((index, physical_key, tiers, total))
            if observed_pressure <= self.lru_bypass_pressure:
                ranked = list(range(len(scored)))
            else:
                ranked = sorted(
                    range(len(scored)),
                    key=lambda index: (-scored[index][3], scored[index][0]),
                )
            rank_by_index = {
                candidate_index: rank
                for rank, candidate_index in enumerate(ranked, start=1)
            }
            selected_set = set(selected)
            table: list[dict[str, Any]] = []
            for index, physical_key, tiers, total in scored:
                recency, reuse, frontier = tiers
                contributions = (
                    compiled.recency * recency,
                    compiled.reuse_density * (PACE_TIER_MAX - reuse),
                    compiled.prefix_frontier * (PACE_TIER_MAX - frontier),
                )
                proposal = self._pending_evictions.get(physical_key)
                table.append(
                    {
                        "key": physical_key,
                        "rank": rank_by_index[index],
                        "tiers": {
                            "recency": recency,
                            "reuse_density": reuse,
                            "prefix_frontier": frontier,
                        },
                        "weighted_contributions": dict(
                            zip(PACE_EXPERTS, contributions, strict=True)
                        ),
                        "total_integer_tier": total,
                        "selected": physical_key in selected_set,
                        "blame": (
                            dict(
                                zip(
                                    PACE_EXPERTS,
                                    proposal.expert_blame,
                                    strict=True,
                                )
                            )
                            if proposal is not None
                            else None
                        ),
                    }
                )
            return table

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
            bounded_pressure = self._bounded_pressure(pressure)
            return {
                "snapshot_version": self.snapshot_version,
                "algorithm": self.algorithm,
                "selection_contract": self.selection_contract,
                "ghost_key_scope": self.ghost_key_scope,
                "scoring_contract": self.scoring_contract,
                "compiled_state_contract": self.compiled_state_contract,
                "pressure_available": available,
                "pressure": bounded_pressure,
                "weights": self.learner.weights(bounded_pressure),
                "compiled_weights": self.learner.compiled_weights(
                    bounded_pressure
                ).snapshot(),
                "learner": self.learner.snapshot(),
                "lru_bypass_pressure": self.lru_bypass_pressure,
                "ghost": {
                    "max_registry": self.ghosts.max_registry,
                    "feedback_half_life_steps": self.ghosts.feedback_half_life_steps,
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
                    "last_feedback_class": self.ghosts.last_feedback_class,
                    "last_feedback_scale": self.ghosts.last_feedback_scale,
                    "prefix_break_recalls": self.ghosts.prefix_break_recalls,
                    "post_break_recalls": self.ghosts.post_break_recalls,
                    "unknown_recalls": self.ghosts.unknown_recalls,
                },
                "pressure_episode": self.pressure_episodes.snapshot(),
                "chain_credit": self.chain_credit.snapshot(),
                "selection_count": self._selection_count,
                "fallback_count": self._fallback_count,
                "lru_bypass_count": self._lru_bypass_count,
                "last_applied_prefix_break_feedback": (
                    self.last_applied_prefix_break_feedback()
                ),
                "pending_proposal_count": len(self._pending_evictions),
                "current_step": self._current_step,
            }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        selection_only: bool = False,
    ) -> "PACEEvictionEngine":
        """Restore strict pre-decision state.

        Ghost keys and pending proposals are intentionally absent from native
        decision snapshots.  A snapshot that reports either can only be used
        with explicit ``selection_only=True``; it is never silently treated as
        a complete feedback-state restore.
        """

        identities = {
            "snapshot_version": cls.snapshot_version,
            "algorithm": cls.algorithm,
            "selection_contract": cls.selection_contract,
            "ghost_key_scope": cls.ghost_key_scope,
            "scoring_contract": cls.scoring_contract,
            "compiled_state_contract": cls.compiled_state_contract,
        }
        if any(snapshot.get(name) != value for name, value in identities.items()):
            raise ValueError("PACE engine snapshot identity is invalid")
        pressure_available = snapshot.get("pressure_available")
        pressure = snapshot.get("pressure")
        if (
            not isinstance(pressure_available, bool)
            or isinstance(pressure, bool)
            or not isinstance(pressure, (int, float))
            or not math.isfinite(float(pressure))
            or not 0.0 <= float(pressure) <= 1.0
        ):
            raise ValueError("PACE engine pressure snapshot is invalid")
        learner_state = snapshot.get("learner")
        ghost = snapshot.get("ghost")
        episode_state = snapshot.get("pressure_episode")
        chain_state = snapshot.get("chain_credit")
        if not all(
            isinstance(value, Mapping)
            for value in (learner_state, ghost, episode_state, chain_state)
        ):
            raise ValueError("PACE engine snapshot state is invalid")
        assert isinstance(learner_state, Mapping)
        assert isinstance(ghost, Mapping)
        assert isinstance(episode_state, Mapping)
        assert isinstance(chain_state, Mapping)
        learner = PressureAdaptiveExpertWeights.from_snapshot(learner_state)
        compiled_state = snapshot.get("compiled_weights")
        if not isinstance(compiled_state, Mapping):
            raise ValueError("PACE engine compiled weights are missing")
        compiled = PACECompiledWeights.from_snapshot(compiled_state)
        learner.validate_compiled_weights(compiled, pressure=float(pressure))
        if compiled != learner.compiled_weights(float(pressure)):
            raise ValueError("PACE engine compiled weights do not close learner")
        captured_weights = snapshot.get("weights")
        expected_weights = learner.weights(float(pressure))
        if (
            not isinstance(captured_weights, Mapping)
            or set(captured_weights) != set(expected_weights)
            or any(
                isinstance(captured_weights[name], bool)
                or not math.isclose(
                    float(captured_weights[name]),
                    expected,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for name, expected in expected_weights.items()
            )
        ):
            raise ValueError("PACE engine weights do not close learner")

        def count(name: str, source: Mapping[str, Any] = snapshot) -> int:
            value = source.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"PACE engine {name} is invalid")
            return value

        registry_count = count("registry_entry_count", ghost)
        pending_count = count("pending_proposal_count")
        active_chain_count = count("active_chain_count", chain_state)
        if (registry_count or pending_count or active_chain_count) and not selection_only:
            raise ValueError("PACE snapshot omits required Ghost/proposal entries")
        lru_bypass_pressure = snapshot.get("lru_bypass_pressure")
        if (
            isinstance(lru_bypass_pressure, bool)
            or not isinstance(lru_bypass_pressure, (int, float))
            or not math.isfinite(float(lru_bypass_pressure))
            or not 0.0 <= float(lru_bypass_pressure) <= 1.0
        ):
            raise ValueError("PACE engine LRU bypass pressure is invalid")
        engine = cls(
            ghost_max_registry=count("max_registry", ghost),
            ghost_feedback_half_life_steps=float(
                ghost["feedback_half_life_steps"]
            ),
            ghost_min_feedback_weight=float(ghost["min_feedback_weight"]),
            lru_bypass_pressure=float(lru_bypass_pressure),
        )
        engine.learner = learner
        engine.pressure_episodes = PACEPressureEpisodeTracker.from_snapshot(
            episode_state
        )
        if not math.isclose(
            engine.pressure_episodes.high_threshold,
            engine.lru_bypass_pressure,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("PACE pressure episode threshold is inconsistent")
        high_threshold = chain_state.get("high_threshold")
        if (
            chain_state.get("snapshot_version")
            != PACEChainCreditLedger.snapshot_version
            or chain_state.get("contract")
            != "pace.transactional-chain-credit.v1"
            or count("max_chains", chain_state) != engine.chain_credit.max_chains
            or isinstance(high_threshold, bool)
            or not isinstance(high_threshold, (int, float))
            or not math.isclose(
                float(high_threshold),
                engine.chain_credit.high_threshold,
                rel_tol=0.0,
                abs_tol=0.0,
            )
        ):
            raise ValueError("PACE chain credit snapshot identity is invalid")
        fingerprint = chain_state.get("active_chain_fingerprint")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in fingerprint
            )
            or (active_chain_count == 0 and int(fingerprint, 16) != 0)
        ):
            raise ValueError("PACE chain credit fingerprint is invalid")
        for field in (
            "staged_recalls",
            "committed_chains",
            "aborted_chains",
            "capacity_aborts",
            "true_updates",
            "false_updates",
            "coalesced_false_recalls",
        ):
            setattr(engine.chain_credit, field, count(field, chain_state))
        engine._selection_count = count("selection_count")
        engine._fallback_count = count("fallback_count")
        engine._lru_bypass_count = count("lru_bypass_count")
        engine._current_step = count("current_step")
        last_applied = snapshot.get("last_applied_prefix_break_feedback")
        if last_applied is not None:
            if (
                not isinstance(last_applied, Mapping)
                or set(last_applied) != {"feedback_class", "feedback_scale"}
                or last_applied.get("feedback_class")
                not in PACE_PREFIX_BREAK_CLASSES - {PACE_PREFIX_BREAK_UNKNOWN}
            ):
                raise ValueError("PACE last applied prefix-break feedback is invalid")
            applied_scale = last_applied.get("feedback_scale")
            if (
                isinstance(applied_scale, bool)
                or not isinstance(applied_scale, (int, float))
                or not math.isfinite(float(applied_scale))
                or not 0.0 < float(applied_scale) <= 1.0
            ):
                raise ValueError("PACE last applied prefix-break scale is invalid")
            engine._last_applied_prefix_break_feedback = {
                "feedback_class": str(last_applied["feedback_class"]),
                "feedback_scale": float(applied_scale),
            }
        engine.ghosts.total_evictions = count("total_evictions", ghost)
        engine.ghosts.total_recalls = count("total_recalls", ghost)
        engine.ghosts.censored_recalls = count("censored_recalls", ghost)
        engine.ghosts.registry_overflow_evictions = count(
            "registry_overflow_evictions", ghost
        )
        engine.ghosts.overwritten_evictions = count("overwritten_evictions", ghost)
        last_feedback_weight = ghost.get("last_feedback_weight")
        if (
            isinstance(last_feedback_weight, bool)
            or not isinstance(last_feedback_weight, (int, float))
            or not math.isfinite(float(last_feedback_weight))
            or not 0.0 <= float(last_feedback_weight) <= 1.0
        ):
            raise ValueError("PACE engine last feedback weight is invalid")
        engine.ghosts.last_feedback_weight = float(last_feedback_weight)
        last_feedback_class = ghost.get(
            "last_feedback_class",
            PACE_PREFIX_BREAK_UNKNOWN if selection_only else None,
        )
        if last_feedback_class not in PACE_PREFIX_BREAK_CLASSES:
            raise ValueError("PACE engine last feedback class is invalid")
        last_feedback_scale = ghost.get("last_feedback_scale")
        if last_feedback_scale is not None and (
            isinstance(last_feedback_scale, bool)
            or not isinstance(last_feedback_scale, (int, float))
            or not math.isfinite(float(last_feedback_scale))
            or not 0.0 <= float(last_feedback_scale) <= 1.0
        ):
            raise ValueError("PACE engine last feedback scale is invalid")
        engine.ghosts.last_feedback_class = str(last_feedback_class)
        engine.ghosts.last_feedback_scale = (
            None
            if last_feedback_scale is None
            else float(last_feedback_scale)
        )
        for field in (
            "prefix_break_recalls",
            "post_break_recalls",
            "unknown_recalls",
        ):
            if field in ghost:
                setattr(engine.ghosts, field, count(field, ghost))
            elif not selection_only:
                raise ValueError(f"PACE engine {field} is invalid")
        return engine

    def reset(self) -> None:
        with self._lock:
            self.learner = PressureAdaptiveExpertWeights()
            self.ghosts.clear()
            self.pressure_episodes = PACEPressureEpisodeTracker(
                high_threshold=self.lru_bypass_pressure
            )
            self.chain_credit.clear()
            self._pending_evictions.clear()
            self._committed_logical_evictions.clear()
            self._selection_count = 0
            self._fallback_count = 0
            self._lru_bypass_count = 0
            self._current_step = 0
            self._last_applied_prefix_break_feedback = None


__all__ = ["PACEEvictionEngine"]
