"""Bounded Ghost-evidence-gated chain-survival replacement core.

The engine owns policy state only.  Callers retain ownership of physical
candidate filtering, payload movement, ref counts, and actual deletion.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID = (
    "ghost-chain-survival-evidence-gated-takeover.v1"
)
CHAIN_SURVIVAL_CONTENT_METADATA_CAPACITY = 4096
CHAIN_SURVIVAL_GHOST_CAPACITY = 1024
CHAIN_SURVIVAL_COHORT_CAPACITY = 256
CHAIN_SURVIVAL_PENDING_CHAIN_CAPACITY = 4096
CHAIN_SURVIVAL_CANDIDATE_WINDOW = 64
CHAIN_SURVIVAL_LRU_BYPASS_PRESSURE = 0.2
CHAIN_SURVIVAL_TAKEOVER_THRESHOLD = 1.0 / 64.0


@dataclass(frozen=True)
class ChainSurvivalCandidate:
    """One logical candidate projected from the caller's physical window."""

    logical_content_id: Hashable
    physical_keys: tuple[Any, ...]
    release_units: int
    expected_group_count: int = 1
    group_indices: tuple[int, ...] = (0,)
    finished_owners: int = 0
    logical_position: int | None = None

    @property
    def complete(self) -> bool:
        return (
            self.expected_group_count > 0
            and len(self.physical_keys) == self.expected_group_count
            and len(self.group_indices) == self.expected_group_count
            and set(self.group_indices) == set(range(self.expected_group_count))
            and len(set(self.physical_keys)) == len(self.physical_keys)
            and self.release_units > 0
        )


@dataclass(frozen=True)
class ChainSurvivalEvictionGroup:
    """A selected logical group presented at the physical terminal closure."""

    logical_content_id: Hashable
    physical_keys: tuple[Any, ...]
    release_units: int
    expected_group_count: int = 1
    group_indices: tuple[int, ...] = (0,)

    @property
    def complete(self) -> bool:
        return ChainSurvivalCandidate(
            self.logical_content_id,
            self.physical_keys,
            self.release_units,
            self.expected_group_count,
            self.group_indices,
        ).complete


@dataclass(frozen=True)
class ChainSurvivalDecision:
    logical_content_ids: tuple[Hashable, ...]
    physical_keys: tuple[Any, ...]
    reason: str
    lru_fallback: bool


@dataclass(frozen=True)
class _ContentMetadata:
    cohort_id: Hashable
    position: int


@dataclass
class _CohortState:
    fast: float
    slow: float
    generation: int


@dataclass
class _PendingChain:
    takeover_evidence: float = 0.0
    cohort_id: Hashable | None = None
    content_positions: OrderedDict[Hashable, int] = field(
        default_factory=OrderedDict
    )
    physical_blocks: dict[Hashable, int] = field(default_factory=dict)
    completed_contents: set[Hashable] = field(default_factory=set)
    completed_accesses: int = 0
    reused_accesses: int = 0
    evicted_physical_blocks: int = 0
    ghost_recalled_physical_blocks: int = 0


class EvidenceGatedChainSurvivalEngine:
    """Ghost evidence gate plus anonymous-cohort fast/slow EWMA ranking."""

    policy_id = EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID
    is_oracle_policy = False
    fail_closed = False

    _FAST_ALPHA = 0.5
    _SLOW_ALPHA = 0.125

    def __init__(
        self,
        *,
        content_metadata_capacity: int = (
            CHAIN_SURVIVAL_CONTENT_METADATA_CAPACITY
        ),
        ghost_capacity: int = CHAIN_SURVIVAL_GHOST_CAPACITY,
        cohort_capacity: int = CHAIN_SURVIVAL_COHORT_CAPACITY,
        pending_chain_capacity: int = CHAIN_SURVIVAL_PENDING_CHAIN_CAPACITY,
    ) -> None:
        if min(
            content_metadata_capacity,
            ghost_capacity,
            cohort_capacity,
            pending_chain_capacity,
        ) <= 0:
            raise ValueError("chain-survival state capacities must be positive")
        self._content_metadata_capacity = int(content_metadata_capacity)
        self._ghost_capacity = int(ghost_capacity)
        self._cohort_capacity = int(cohort_capacity)
        self._pending_chain_capacity = int(pending_chain_capacity)
        self._content_metadata: OrderedDict[
            Hashable, _ContentMetadata
        ] = OrderedDict()
        self._ghost: OrderedDict[Hashable, None] = OrderedDict()
        self._cohorts: OrderedDict[Hashable, _CohortState] = OrderedDict()
        self._pending_chains: OrderedDict[int, _PendingChain] = OrderedDict()
        self._latest_generation = 0
        self._committed_chain_count = 0
        self._aborted_chain_count = 0
        self._ghost_recall_count = 0
        self._actual_eviction_count = 0
        self._content_metadata_capacity_evictions = 0
        self._ghost_capacity_evictions = 0
        self._cohort_capacity_evictions = 0
        self._pending_chain_capacity_aborts = 0
        self._fast_recalled_blocks = 0.0
        self._fast_evicted_blocks = 0.0
        self._slow_recalled_blocks = 0.0
        self._slow_evicted_blocks = 0.0
        self._takeover_decision_count = 0
        self._evidence_bypass_decision_count = 0

    @property
    def policy_config(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "algorithm": "ghost_evidence_gated_chain_survival_ewma",
                "candidate_scope": "oldest_64_physical_candidates_only",
                "candidate_window": CHAIN_SURVIVAL_CANDIDATE_WINDOW,
                "fast_alpha": self._FAST_ALPHA,
                "slow_alpha": self._SLOW_ALPHA,
                "heat": "fast_plus_slow_over_4",
                "ordinary_victim_rank": (
                    "candidate_local_midrank_sum_of_lru_heat_"
                    "finished_owners_and_deep_position"
                ),
                "lru_bypass_pressure": CHAIN_SURVIVAL_LRU_BYPASS_PRESSURE,
                "takeover_evidence": (
                    "completed_ghost_recalled_physical_blocks_per_evicted_"
                    "physical_blocks"
                ),
                "takeover_evidence_threshold": (
                    CHAIN_SURVIVAL_TAKEOVER_THRESHOLD
                ),
                "takeover_threshold_basis": (
                    "one_recall_per_64_block_window"
                ),
                "content_metadata_capacity": self._content_metadata_capacity,
                "ghost_capacity": self._ghost_capacity,
                "cohort_capacity": self._cohort_capacity,
                "pending_chain_capacity": self._pending_chain_capacity,
            }
        )

    @staticmethod
    def _bounded_put(
        mapping: OrderedDict[Any, Any],
        key: Any,
        value: Any,
        capacity: int,
    ) -> bool:
        mapping[key] = value
        mapping.move_to_end(key)
        if len(mapping) <= capacity:
            return False
        mapping.popitem(last=False)
        return True

    def begin_chain(self, generation: int) -> bool:
        generation = int(generation)
        if generation < 0:
            raise ValueError("chain generation must be non-negative")
        if generation in self._pending_chains:
            self._pending_chains.move_to_end(generation)
            return False
        self._pending_chains[generation] = _PendingChain(
            takeover_evidence=self._takeover_evidence()
        )
        if len(self._pending_chains) > self._pending_chain_capacity:
            self._pending_chains.popitem(last=False)
            self._pending_chain_capacity_aborts += 1
            self._aborted_chain_count += 1
        self._latest_generation = max(self._latest_generation, generation)
        return True

    def stage_access(
        self,
        generation: int,
        logical_content_id: Hashable,
        position: int,
        physical_block_count: int,
    ) -> None:
        if position < 0:
            raise ValueError("chain-survival position must be non-negative")
        if physical_block_count <= 0:
            raise ValueError(
                "chain-survival physical_block_count must be positive"
            )
        self.begin_chain(generation)
        chain = self._pending_chains[generation]
        if chain.cohort_id is None:
            chain.cohort_id = logical_content_id
        prior_position = chain.content_positions.get(logical_content_id)
        if prior_position is not None and prior_position != position:
            raise ValueError(
                "one chain content has conflicting observed positions"
            )
        prior_blocks = chain.physical_blocks.get(logical_content_id)
        if prior_blocks is not None and prior_blocks != physical_block_count:
            raise ValueError(
                "one chain content has conflicting physical block counts"
            )
        chain.content_positions.setdefault(logical_content_id, int(position))
        chain.physical_blocks.setdefault(
            logical_content_id, int(physical_block_count)
        )

    def complete_access(
        self,
        generation: int,
        logical_content_id: Hashable,
        *,
        reused: bool,
    ) -> bool:
        chain = self._pending_chains.get(int(generation))
        if chain is None or logical_content_id not in chain.content_positions:
            raise ValueError("chain-survival ready feedback was not staged")
        if logical_content_id in chain.completed_contents:
            return False
        chain.completed_contents.add(logical_content_id)
        chain.completed_accesses += 1
        ghost_recalled = logical_content_id in self._ghost
        if reused or ghost_recalled:
            chain.reused_accesses += 1
        if ghost_recalled:
            self._ghost.pop(logical_content_id)
            chain.ghost_recalled_physical_blocks += chain.physical_blocks[
                logical_content_id
            ]
            self._ghost_recall_count += 1
        return ghost_recalled

    def _record_eviction(self, logical_content_id: Hashable) -> None:
        if self._bounded_put(
            self._ghost,
            logical_content_id,
            None,
            self._ghost_capacity,
        ):
            self._ghost_capacity_evictions += 1

    def close_eviction_decision(
        self,
        generation: int | None,
        selected: Sequence[ChainSurvivalEvictionGroup],
        applied_physical_keys: Sequence[Any],
        *,
        selected_physical_keys: Sequence[Any] | None = None,
    ) -> int:
        """Register Ghosts only for an exact selected-to-applied closure."""

        selected_groups = tuple(selected)
        grouped_physical = tuple(
            physical_key
            for group in selected_groups
            for physical_key in group.physical_keys
        )
        selected_physical = (
            grouped_physical
            if selected_physical_keys is None
            else tuple(selected_physical_keys)
        )
        applied = tuple(applied_physical_keys)
        exact = bool(
            selected_groups
            and all(group.complete for group in selected_groups)
            and len(
                {group.logical_content_id for group in selected_groups}
            )
            == len(selected_groups)
            and selected_physical == applied
            and len(grouped_physical) == len(selected_physical)
            and set(grouped_physical) == set(selected_physical)
            and len(set(applied)) == len(applied)
        )
        if not exact:
            return 0
        for group in selected_groups:
            self._record_eviction(group.logical_content_id)
        self._actual_eviction_count += len(selected_physical)
        if generation is not None:
            chain = self._pending_chains.get(int(generation))
            if chain is not None:
                chain.evicted_physical_blocks += len(selected_physical)
        return len(selected_groups)

    @staticmethod
    def _decayed(
        state: _CohortState, generation: int
    ) -> tuple[float, float]:
        elapsed = max(0, generation - state.generation)
        return (
            state.fast * (0.5**elapsed),
            state.slow * (0.875**elapsed),
        )

    def _heat(self, cohort_id: Hashable, generation: int) -> float:
        state = self._cohorts.get(cohort_id)
        if state is None:
            return 0.0
        fast, slow = self._decayed(state, generation)
        return fast + slow / 4.0

    @staticmethod
    def _ewma(previous: float, sample: int, alpha: float) -> float:
        return previous + alpha * (float(sample) - previous)

    def _commit_takeover_evidence(self, chain: _PendingChain) -> None:
        self._fast_recalled_blocks = self._ewma(
            self._fast_recalled_blocks,
            chain.ghost_recalled_physical_blocks,
            self._FAST_ALPHA,
        )
        self._fast_evicted_blocks = self._ewma(
            self._fast_evicted_blocks,
            chain.evicted_physical_blocks,
            self._FAST_ALPHA,
        )
        self._slow_recalled_blocks = self._ewma(
            self._slow_recalled_blocks,
            chain.ghost_recalled_physical_blocks,
            self._SLOW_ALPHA,
        )
        self._slow_evicted_blocks = self._ewma(
            self._slow_evicted_blocks,
            chain.evicted_physical_blocks,
            self._SLOW_ALPHA,
        )

    def finish_chain(self, generation: int, *, commit_allowed: bool) -> bool:
        generation = int(generation)
        chain = self._pending_chains.pop(generation, None)
        self._latest_generation = max(self._latest_generation, generation)
        if chain is None:
            if not commit_allowed:
                self._aborted_chain_count += 1
            return False
        if not commit_allowed:
            self._aborted_chain_count += 1
            return False
        if chain.cohort_id is None:
            self._committed_chain_count += 1
            return True
        for content_id, position in chain.content_positions.items():
            if content_id not in chain.completed_contents:
                continue
            if self._bounded_put(
                self._content_metadata,
                content_id,
                _ContentMetadata(chain.cohort_id, position),
                self._content_metadata_capacity,
            ):
                self._content_metadata_capacity_evictions += 1
        reuse_fraction = (
            chain.reused_accesses / chain.completed_accesses
            if chain.completed_accesses
            else 0.0
        )
        state = self._cohorts.get(chain.cohort_id)
        effective_generation = max(
            generation, state.generation if state is not None else generation
        )
        if state is None:
            fast = slow = 0.0
        else:
            fast, slow = self._decayed(state, effective_generation)
        updated = _CohortState(
            fast=fast + self._FAST_ALPHA * reuse_fraction,
            slow=slow + self._SLOW_ALPHA * reuse_fraction,
            generation=effective_generation,
        )
        if self._bounded_put(
            self._cohorts,
            chain.cohort_id,
            updated,
            self._cohort_capacity,
        ):
            self._cohort_capacity_evictions += 1
        self._commit_takeover_evidence(chain)
        self._committed_chain_count += 1
        return True

    def abort_chain(self, generation: int) -> bool:
        return self.finish_chain(generation, commit_allowed=False)

    def _takeover_evidence(self) -> float:
        recalled = (
            self._fast_recalled_blocks + self._slow_recalled_blocks / 4.0
        )
        evicted = self._fast_evicted_blocks + self._slow_evicted_blocks / 4.0
        return recalled / evicted if evicted > 0.0 else 0.0

    @staticmethod
    def _bounded_pressure(pressure: float | None) -> float:
        if pressure is None:
            return 0.0
        try:
            return min(1.0, max(0.0, float(pressure)))
        except (TypeError, ValueError, OverflowError):
            return 0.0

    def _rank_key(
        self,
        logical_content_id: Hashable,
        *,
        generation: int | None = None,
    ) -> tuple[float, int]:
        current_generation = (
            self._latest_generation if generation is None else int(generation)
        )
        pending_chain = self._pending_chains.get(current_generation)
        if (
            pending_chain is not None
            and pending_chain.cohort_id is not None
            and logical_content_id in pending_chain.content_positions
        ):
            return (
                self._heat(pending_chain.cohort_id, current_generation),
                -pending_chain.content_positions[logical_content_id],
            )
        metadata = self._content_metadata.get(logical_content_id)
        if metadata is None:
            return 0.0, 1
        return (
            self._heat(metadata.cohort_id, current_generation),
            -metadata.position,
        )

    def placement_takeover_active(
        self,
        *,
        pressure: float | None,
        generation: int | None = None,
    ) -> bool:
        """Return whether committed chain evidence may guide placement."""

        pending = (
            self._pending_chains.get(int(generation))
            if generation is not None
            else None
        )
        evidence = (
            pending.takeover_evidence
            if pending is not None
            else self._takeover_evidence()
        )
        return bool(
            self._bounded_pressure(pressure)
            > CHAIN_SURVIVAL_LRU_BYPASS_PRESSURE
            and evidence >= CHAIN_SURVIVAL_TAKEOVER_THRESHOLD
        )

    def placement_priority(
        self,
        logical_content_id: Hashable,
        *,
        pressure: float | None,
        generation: int | None = None,
    ) -> tuple[float, int] | None:
        """Expose the request-gated rank used by victim selection."""

        if not self.placement_takeover_active(
            pressure=pressure,
            generation=generation,
        ):
            return None
        return self._rank_key(logical_content_id, generation=generation)

    def preflight_lru_fallback_reason(
        self,
        *,
        pressure: float | None,
        generation: int | None = None,
    ) -> str | None:
        bounded_pressure = self._bounded_pressure(pressure)
        if bounded_pressure <= CHAIN_SURVIVAL_LRU_BYPASS_PRESSURE:
            return "chain_survival_low_pressure_hard_lru"
        if not self.placement_takeover_active(
            pressure=bounded_pressure,
            generation=generation,
        ):
            self._evidence_bypass_decision_count += 1
            return "chain_survival_insufficient_ghost_evidence_hard_lru"
        return None

    def select_victims(
        self,
        candidates: Sequence[ChainSurvivalCandidate],
        required_free_units: int,
        *,
        pressure: float | None,
        generation: int | None = None,
        candidate_local_rank_fusion: bool = True,
    ) -> ChainSurvivalDecision:
        if required_free_units <= 0:
            return ChainSurvivalDecision((), (), "no_eviction_required", False)
        window = tuple(candidates[:CHAIN_SURVIVAL_CANDIDATE_WINDOW])
        fallback_reason = self.preflight_lru_fallback_reason(
            pressure=pressure,
            generation=generation,
        )
        if fallback_reason is not None:
            return ChainSurvivalDecision((), (), fallback_reason, True)
        complete = tuple(candidate for candidate in window if candidate.complete)
        if sum(candidate.release_units for candidate in complete) < required_free_units:
            return ChainSurvivalDecision(
                (), (), "chain_survival_multi_victim_hard_lru", True
            )
        if candidate_local_rank_fusion:
            ranked = self._rank_candidate_window(
                complete,
                generation=generation,
            )
            reason = "candidate_local_midrank_fusion_then_lru"
        else:
            ranked = sorted(
                complete,
                key=lambda candidate: self._rank_key(
                    candidate.logical_content_id,
                    generation=generation,
                ),
            )
            reason = "lowest_chain_heat_then_deepest_position_then_lru"
        selected: list[ChainSurvivalCandidate] = []
        released = 0
        for candidate in ranked:
            selected.append(candidate)
            released += candidate.release_units
            if released >= required_free_units:
                break
        self._takeover_decision_count += 1
        return ChainSurvivalDecision(
            tuple(candidate.logical_content_id for candidate in selected),
            tuple(
                physical_key
                for candidate in selected
                for physical_key in candidate.physical_keys
            ),
            reason,
            False,
        )

    @staticmethod
    def _midranks(values: Sequence[float | int]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        ranks = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while (
                end < len(order)
                and values[order[end]] == values[order[start]]
            ):
                end += 1
            rank = (start + end - 1) / 2.0
            for offset in range(start, end):
                ranks[order[offset]] = rank
            start = end
        return ranks

    def _rank_candidate_window(
        self,
        candidates: Sequence[ChainSurvivalCandidate],
        *,
        generation: int | None,
    ) -> list[ChainSurvivalCandidate]:
        heats: list[float] = []
        finished_owners: list[int] = []
        deep_positions: list[int] = []
        for candidate in candidates:
            heat, metadata_position = self._rank_key(
                candidate.logical_content_id,
                generation=generation,
            )
            heats.append(heat)
            finished_owners.append(candidate.finished_owners)
            deep_positions.append(
                -candidate.logical_position
                if candidate.logical_position is not None
                else metadata_position
            )
        lru_ranks = list(range(len(candidates)))
        heat_ranks = self._midranks(heats)
        owner_ranks = self._midranks(finished_owners)
        position_ranks = self._midranks(deep_positions)
        scores = [
            lru_ranks[index]
            + heat_ranks[index]
            + owner_ranks[index]
            + position_ranks[index]
            for index in range(len(candidates))
        ]
        return [
            candidates[index]
            for index in sorted(
                range(len(candidates)),
                key=lambda index: (scores[index], lru_ranks[index]),
            )
        ]

    def state_summary(self) -> dict[str, Any]:
        heats = [
            self._heat(cohort_id, self._latest_generation)
            for cohort_id in self._cohorts
        ]
        evidence = self._takeover_evidence()
        return {
            "policy_id": self.policy_id,
            "content_metadata": {
                "count": len(self._content_metadata),
                "capacity": self._content_metadata_capacity,
                "capacity_evictions": (
                    self._content_metadata_capacity_evictions
                ),
            },
            "ghost": {
                "count": len(self._ghost),
                "capacity": self._ghost_capacity,
                "capacity_evictions": self._ghost_capacity_evictions,
                "successful_recall_count": self._ghost_recall_count,
                "actual_evicted_physical_blocks": self._actual_eviction_count,
            },
            "cohort": {
                "count": len(self._cohorts),
                "capacity": self._cohort_capacity,
                "capacity_evictions": self._cohort_capacity_evictions,
                "heat_min": min(heats) if heats else None,
                "heat_max": max(heats) if heats else None,
            },
            "pending_chain_count": len(self._pending_chains),
            "pending_chain_capacity": self._pending_chain_capacity,
            "pending_chain_capacity_aborts": (
                self._pending_chain_capacity_aborts
            ),
            "latest_generation": self._latest_generation,
            "committed_chain_count": self._committed_chain_count,
            "aborted_chain_count": self._aborted_chain_count,
            "takeover": {
                "evidence": evidence,
                "threshold": CHAIN_SURVIVAL_TAKEOVER_THRESHOLD,
                "active": evidence >= CHAIN_SURVIVAL_TAKEOVER_THRESHOLD,
                "decision_count": self._takeover_decision_count,
                "evidence_bypass_decision_count": (
                    self._evidence_bypass_decision_count
                ),
                "fast_recalled_physical_blocks": (
                    self._fast_recalled_blocks
                ),
                "fast_evicted_physical_blocks": self._fast_evicted_blocks,
                "slow_recalled_physical_blocks": (
                    self._slow_recalled_blocks
                ),
                "slow_evicted_physical_blocks": self._slow_evicted_blocks,
            },
        }

    def reset(self) -> None:
        self.__init__(
            content_metadata_capacity=self._content_metadata_capacity,
            ghost_capacity=self._ghost_capacity,
            cohort_capacity=self._cohort_capacity,
            pending_chain_capacity=self._pending_chain_capacity,
        )
