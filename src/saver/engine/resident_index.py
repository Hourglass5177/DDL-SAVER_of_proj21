"""Logical resident candidate index for tier policies.

The index stores opaque logical content and opaque physical keys.  It never
stores allocator slots or block IDs.  Expected-recovery indexing is opt-in;
online-recovery candidates are ranked from resident groups on demand.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from itertools import islice
from typing import Any


@dataclass(frozen=True)
class ResidentValue:
    access_count: int = 0
    reuse_count: int = 0
    request_seen_count: int = 0
    token_start: int = 0
    previous_access_step: int = 0
    last_access_step: int = 0


@dataclass(frozen=True)
class ResidentRecoveryMetadata:
    """Frozen clean-request evidence for expected-recovery ordering."""

    reuse_count: int = 0
    clean_seen_count: int = 0
    last_clean_serial: int = 0
    fallback_source: str | None = None
    fallback_cost: float | None = None

    def __post_init__(self) -> None:
        for name in ("reuse_count", "clean_seen_count", "last_clean_serial"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.reuse_count > self.clean_seen_count:
            raise ValueError("reuse_count must not exceed clean_seen_count")
        if self.fallback_source is not None:
            if not isinstance(self.fallback_source, str):
                raise TypeError("fallback_source must be a string or None")
            if not self.fallback_source:
                raise ValueError("fallback_source must not be empty")
            object.__setattr__(
                self, "fallback_source", self.fallback_source.lower()
            )
        if self.fallback_cost is not None:
            if isinstance(self.fallback_cost, bool) or not isinstance(
                self.fallback_cost, (int, float)
            ):
                raise TypeError("fallback_cost must be numeric or None")
            cost = float(self.fallback_cost)
            if not math.isfinite(cost) or not 0.0 <= cost <= 1.0:
                raise ValueError("fallback_cost must be in [0, 1] or None")
            object.__setattr__(self, "fallback_cost", cost)


@dataclass(frozen=True)
class ResidentCandidate:
    tier: str
    logical_content_id: Hashable
    physical_keys: tuple[Any, ...]
    release_units: int
    lru_event: int
    value: ResidentValue
    event_sequence: int
    residency_epoch: int
    recovery: ResidentRecoveryMetadata | None = None


@dataclass(frozen=True)
class ResidentCandidatePlan:
    expert: str
    candidates: tuple[ResidentCandidate, ...]

    @property
    def release_units(self) -> int:
        return sum(candidate.release_units for candidate in self.candidates)

    @property
    def logical_content_ids(self) -> tuple[Hashable, ...]:
        return tuple(
            candidate.logical_content_id for candidate in self.candidates
        )

    @property
    def physical_keys(self) -> tuple[Any, ...]:
        return tuple(
            key for candidate in self.candidates for key in candidate.physical_keys
        )


@dataclass
class _ResidentGroup:
    expected_group_count: int
    physical_keys: dict[int, Any] = field(default_factory=dict)
    values: dict[int, ResidentValue] = field(default_factory=dict)
    lru_event: int = 0
    version: int = 0
    residency_epoch: int = 0
    recovery: ResidentRecoveryMetadata | None = None
    recovery_version: int = 0

    @property
    def complete(self) -> bool:
        return (
            len(self.physical_keys) == self.expected_group_count
            and set(self.physical_keys) == set(range(self.expected_group_count))
        )

    def value(self) -> ResidentValue:
        return ResidentValue(
            access_count=max(
                (item.access_count for item in self.values.values()),
                default=0,
            ),
            reuse_count=sum(item.reuse_count for item in self.values.values()),
            request_seen_count=sum(
                item.request_seen_count for item in self.values.values()
            ),
            token_start=max(
                (item.token_start for item in self.values.values()),
                default=0,
            ),
            previous_access_step=max(
                (
                    item.previous_access_step
                    for item in self.values.values()
                ),
                default=0,
            ),
            last_access_step=max(
                (item.last_access_step for item in self.values.values()),
                default=0,
            ),
        )


class _PriorityQueue:
    """Mutable min-priority queue with one node per logical content."""

    def __init__(self) -> None:
        self._heap: list[tuple[Any, int, Hashable]] = []
        self._positions: dict[Hashable, int] = {}

    def __len__(self) -> int:
        return len(self._heap)

    def _swap(self, left: int, right: int) -> None:
        self._heap[left], self._heap[right] = (
            self._heap[right],
            self._heap[left],
        )
        self._positions[self._heap[left][2]] = left
        self._positions[self._heap[right][2]] = right

    def _sift_up(self, index: int) -> int:
        while index:
            parent = (index - 1) // 2
            if self._heap[parent] <= self._heap[index]:
                break
            self._swap(parent, index)
            index = parent
        return index

    def _sift_down(self, index: int) -> None:
        size = len(self._heap)
        while True:
            left = index * 2 + 1
            if left >= size:
                return
            right = left + 1
            child = (
                right
                if right < size and self._heap[right] < self._heap[left]
                else left
            )
            if self._heap[index] <= self._heap[child]:
                return
            self._swap(index, child)
            index = child

    def set(
        self, logical_content_id: Hashable, priority: Any, event: int
    ) -> None:
        item = (priority, int(event), logical_content_id)
        index = self._positions.get(logical_content_id)
        if index is None:
            self._positions[logical_content_id] = len(self._heap)
            self._heap.append(item)
            self._sift_up(len(self._heap) - 1)
            return
        self._heap[index] = item
        index = self._sift_up(index)
        self._sift_down(index)

    def remove(self, logical_content_id: Hashable) -> bool:
        index = self._positions.pop(logical_content_id, None)
        if index is None:
            return False
        last = self._heap.pop()
        if index == len(self._heap):
            return True
        self._heap[index] = last
        self._positions[last[2]] = index
        index = self._sift_up(index)
        self._sift_down(index)
        return True

    def pop(self) -> tuple[Any, int, Hashable] | None:
        if not self._heap:
            return None
        item = self._heap[0]
        self.remove(item[2])
        return item

    def iter_ordered(self) -> Iterable[tuple[Any, int, Hashable]]:
        """Yield entries in pop order without modifying the queue."""
        if not self._heap:
            return
        frontier = [(self._heap[0], 0)]
        while frontier:
            item, index = heapq.heappop(frontier)
            yield item
            left = index * 2 + 1
            right = left + 1
            if left < len(self._heap):
                heapq.heappush(frontier, (self._heap[left], left))
            if right < len(self._heap):
                heapq.heappush(frontier, (self._heap[right], right))


class ResidentCandidateIndex:
    """Policy-owned, per-tier resident candidate plans."""

    def __init__(
        self,
        tiers: Iterable[str] = ("cpu", "ssd"),
        *,
        enable_expected_recovery: bool = False,
    ) -> None:
        tier_names = tuple(str(tier).lower() for tier in tiers)
        self._groups: dict[str, dict[Hashable, _ResidentGroup]] = {
            tier: {} for tier in tier_names
        }
        self._lru_heaps: dict[str, _PriorityQueue] = {
            tier: _PriorityQueue() for tier in tier_names
        }
        self._value_heaps: dict[str, _PriorityQueue] = {
            tier: _PriorityQueue() for tier in tier_names
        }
        self._expected_recovery_enabled = bool(enable_expected_recovery)
        self._recovery_heaps: dict[str, _PriorityQueue] = (
            {tier: _PriorityQueue() for tier in tier_names}
            if self._expected_recovery_enabled
            else {}
        )
        self._event_sequence = 0
        self._residency_epoch_sequence = 0
        self._recovery_event_sequence = 0

    @property
    def event_sequence(self) -> int:
        return self._event_sequence

    @property
    def recovery_event_sequence(self) -> int:
        return self._recovery_event_sequence

    def _next_event(self) -> int:
        self._event_sequence += 1
        return self._event_sequence

    def _next_recovery_event(self) -> int:
        self._recovery_event_sequence += 1
        return self._recovery_event_sequence

    def _tier(self, tier: str) -> str:
        tier = str(tier).lower()
        if tier not in self._groups:
            self._groups[tier] = {}
            self._lru_heaps[tier] = _PriorityQueue()
            self._value_heaps[tier] = _PriorityQueue()
            if self._expected_recovery_enabled:
                self._recovery_heaps[tier] = _PriorityQueue()
        return tier

    @staticmethod
    def _stable_id(value: Hashable) -> tuple[str, str]:
        return type(value).__name__, repr(value)

    @staticmethod
    def _value_priority(
        group: _ResidentGroup,
    ) -> tuple[int, int, int, int, int]:
        value = group.value()
        return (
            value.reuse_count,
            value.request_seen_count,
            -value.token_start,
            value.last_access_step,
            group.lru_event,
        )

    @classmethod
    def _recovery_priority(
        cls,
        logical_content_id: Hashable,
        group: _ResidentGroup,
    ) -> tuple[Any, ...] | None:
        recovery = group.recovery
        if recovery is None or recovery.fallback_cost is None:
            return None
        value = group.value()
        log_p = (
            math.log2(
                (recovery.reuse_count + 1.0)
                / (recovery.clean_seen_count + 2.0)
            )
            + recovery.last_clean_serial / 64.0
        )
        # Keep this ordinal key equivalent to
        # ExpectedRecoveryPlanner.priority("expected_recovery_cost", ...).
        return (
            # At one decision point clean_age=current-last.  The omitted
            # -current/64 term is common to every candidate, so this is the
            # planner's log2(q) - clean_age/64 without refreshing untouched
            # residents on every clean request.
            log_p,
            recovery.fallback_cost,
            recovery.reuse_count,
            recovery.clean_seen_count,
            group.lru_event,
            -value.token_start,
            cls._stable_id(logical_content_id),
        )

    @classmethod
    def _online_recovery_priority(
        cls,
        logical_content_id: Hashable,
        group: _ResidentGroup,
    ) -> tuple[Any, ...]:
        """Return the online hit-risk key maintained from physical access state."""

        value = group.value()
        log_p = (
            math.log2(
                (value.reuse_count + 1.0)
                / (value.request_seen_count + 2.0)
            )
            + value.last_access_step / 64.0
        )
        return (
            log_p,
            value.reuse_count,
            value.request_seen_count,
            group.lru_event,
            -value.token_start,
            cls._stable_id(logical_content_id),
        )

    def _publish_priority(
        self, tier: str, logical_content_id: Hashable, group: _ResidentGroup
    ) -> None:
        if not group.complete:
            return
        self._lru_heaps[tier].set(
            logical_content_id,
            group.lru_event,
            group.version,
        )
        self._value_heaps[tier].set(
            logical_content_id,
            self._value_priority(group),
            group.version,
        )
        self._publish_recovery_priority(tier, logical_content_id, group)

    def _publish_recovery_priority(
        self, tier: str, logical_content_id: Hashable, group: _ResidentGroup
    ) -> None:
        if self._expected_recovery_enabled:
            recovery_priority = self._recovery_priority(
                logical_content_id, group
            )
            if recovery_priority is None:
                self._recovery_heaps[tier].remove(logical_content_id)
            else:
                self._recovery_heaps[tier].set(
                    logical_content_id,
                    recovery_priority,
                    group.recovery_version,
                )

    def update_recovery_metadata(
        self,
        tier: str,
        logical_content_id: Hashable,
        recovery: ResidentRecoveryMetadata | None,
    ) -> int | None:
        """Incrementally publish or clear one group's recovery evidence.

        Recovery updates use their own version clock and never advance the
        existing LRU/value event or residency clocks.
        """
        if not self._expected_recovery_enabled:
            raise RuntimeError("expected recovery resident index is disabled")
        if recovery is not None and not isinstance(
            recovery, ResidentRecoveryMetadata
        ):
            raise TypeError(
                "recovery must be ResidentRecoveryMetadata or None"
            )
        tier = self._tier(tier)
        group = self._groups[tier].get(logical_content_id)
        if group is None:
            return None
        event = self._next_recovery_event()
        group.recovery = recovery
        group.recovery_version = event
        if group.complete:
            self._publish_recovery_priority(tier, logical_content_id, group)
        else:
            self._recovery_heaps[tier].remove(logical_content_id)
        return event

    def publish_member(
        self,
        tier: str,
        logical_content_id: Hashable,
        group_index: int,
        physical_key: Any,
        expected_group_count: int,
        value: ResidentValue,
    ) -> int:
        tier = self._tier(tier)
        groups = self._groups[tier]
        group = groups.get(logical_content_id)
        if group is None:
            group = _ResidentGroup(int(expected_group_count))
            groups[logical_content_id] = group
        was_complete = group.complete
        group.physical_keys[int(group_index)] = physical_key
        group.values[int(group_index)] = value
        event = self._next_event()
        if not was_complete and group.complete:
            group.lru_event = event
            self._residency_epoch_sequence += 1
            group.residency_epoch = self._residency_epoch_sequence
        group.version = event
        self._publish_priority(tier, logical_content_id, group)
        return event

    def refresh_member(
        self,
        tier: str,
        logical_content_id: Hashable,
        group_index: int,
        value: ResidentValue,
    ) -> int | None:
        tier = self._tier(tier)
        group = self._groups[tier].get(logical_content_id)
        if group is None or int(group_index) not in group.physical_keys:
            return None
        group.values[int(group_index)] = value
        event = self._next_event()
        group.version = event
        self._publish_priority(tier, logical_content_id, group)
        return event

    def touch(self, tier: str, logical_content_id: Hashable) -> int | None:
        tier = self._tier(tier)
        group = self._groups[tier].get(logical_content_id)
        if group is None or not group.complete:
            return None
        event = self._next_event()
        group.lru_event = event
        group.version = event
        self._publish_priority(tier, logical_content_id, group)
        return event

    def retire_member(
        self,
        tier: str,
        logical_content_id: Hashable,
        group_index: int,
        physical_key: Any | None = None,
    ) -> int | None:
        tier = self._tier(tier)
        groups = self._groups[tier]
        group = groups.get(logical_content_id)
        index = int(group_index)
        if group is None or index not in group.physical_keys:
            return None
        if physical_key is not None and group.physical_keys[index] != physical_key:
            return None
        group.physical_keys.pop(index)
        group.values.pop(index, None)
        event = self._next_event()
        group.version = event
        if not group.physical_keys:
            groups.pop(logical_content_id, None)
        if not group.complete:
            self._lru_heaps[tier].remove(logical_content_id)
            self._value_heaps[tier].remove(logical_content_id)
            if self._expected_recovery_enabled:
                self._recovery_heaps[tier].remove(logical_content_id)
        return event

    def tiers_for(self, logical_content_id: Hashable) -> frozenset[str]:
        return frozenset(
            tier
            for tier, groups in self._groups.items()
            if (
                (group := groups.get(logical_content_id)) is not None
                and group.complete
            )
        )

    def residency_epoch(
        self, tier: str, logical_content_id: Hashable
    ) -> int | None:
        tier = self._tier(tier)
        group = self._groups[tier].get(logical_content_id)
        if group is None or not group.complete:
            return None
        return group.residency_epoch

    def _snapshot(
        self,
        tier: str,
        logical_content_id: Hashable,
        group: _ResidentGroup,
    ) -> ResidentCandidate:
        return ResidentCandidate(
            tier=tier,
            logical_content_id=logical_content_id,
            physical_keys=tuple(
                group.physical_keys[index]
                for index in range(group.expected_group_count)
            ),
            release_units=group.expected_group_count,
            lru_event=group.lru_event,
            value=group.value(),
            event_sequence=group.version,
            residency_epoch=group.residency_epoch,
            recovery=group.recovery,
        )

    def snapshot_legal(
        self,
        tier: str,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[ResidentCandidate, ...]:
        """Return every current complete candidate accepted by ``legal``.

        Candidates are returned in the LRU heap's non-mutating pop order, the
        same stable order used when the LRU expert scans candidates in
        :meth:`plan`.  Only entries whose heap version and priority still
        match the current group are considered.  This is a read-only snapshot:
        it does not create tiers or modify groups, queues, positions, or event
        clocks.
        """
        tier = str(tier).lower()
        groups = self._groups.get(tier)
        heap = self._lru_heaps.get(tier)
        if groups is None or heap is None:
            return ()

        candidates: list[ResidentCandidate] = []
        for item in heap.iter_ordered():
            logical_content_id = item[2]
            version = item[1]
            group = groups.get(logical_content_id)
            if (
                group is None
                or not group.complete
                or group.version != version
                or item[0] != group.lru_event
            ):
                continue
            candidate = self._snapshot(tier, logical_content_id, group)
            if legal(candidate):
                candidates.append(candidate)
        return tuple(candidates)

    def plan(
        self,
        tier: str,
        expert: str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
    ) -> ResidentCandidatePlan | None:
        tier = self._tier(tier)
        expert = str(expert).lower()
        if expert == "lru":
            heap = self._lru_heaps[tier]
        elif expert == "reuse_prefix":
            heap = self._value_heaps[tier]
        else:
            raise ValueError(f"unknown resident expert: {expert}")
        selected: list[ResidentCandidate] = []
        released = 0
        for item in heap.iter_ordered():
            if released >= required_units:
                break
            logical_content_id = item[2]
            version = item[1]
            group = self._groups[tier].get(logical_content_id)
            if (
                group is None
                or not group.complete
                or group.version != version
            ):
                continue
            expected_priority: Any = (
                group.lru_event
                if expert == "lru"
                else self._value_priority(group)
            )
            if item[0] != expected_priority:
                continue
            candidate = self._snapshot(tier, logical_content_id, group)
            if released + candidate.release_units > required_units:
                continue
            if not legal(candidate):
                continue
            selected.append(candidate)
            released += candidate.release_units
        if released != required_units:
            return None
        return ResidentCandidatePlan(str(expert), tuple(selected))

    def bounded_plan_heads(
        self,
        tier: str,
        legal: Callable[[ResidentCandidate], bool],
        limit: int,
    ) -> tuple[
        tuple[ResidentCandidate, ...],
        tuple[ResidentCandidate, ...],
    ]:
        """Read bounded legal heads from the two resident plan queues."""

        tier = str(tier).lower()
        groups = self._groups.get(tier)
        if groups is None:
            return (), ()
        heads: list[tuple[ResidentCandidate, ...]] = []
        for expert, heap in (
            ("lru", self._lru_heaps[tier]),
            ("reuse_prefix", self._value_heaps[tier]),
        ):
            candidates: list[ResidentCandidate] = []
            for item in islice(heap.iter_ordered(), limit):
                logical_content_id = item[2]
                group = groups.get(logical_content_id)
                if (
                    group is None
                    or not group.complete
                    or group.version != item[1]
                ):
                    continue
                expected_priority: Any = (
                    group.lru_event
                    if expert == "lru"
                    else self._value_priority(group)
                )
                if item[0] != expected_priority:
                    continue
                candidate = self._snapshot(tier, logical_content_id, group)
                if legal(candidate):
                    candidates.append(candidate)
            heads.append(tuple(candidates))
        return heads[0], heads[1]

    @staticmethod
    def _scan_lru2_frontier_priority(
        candidate: ResidentCandidate,
    ) -> tuple[int, ...]:
        if candidate.value.access_count <= 1:
            return 0, candidate.lru_event
        return (
            1,
            candidate.value.previous_access_step,
            candidate.lru_event,
        )

    def scan_lru2_frontier_plan(
        self,
        tier: str,
        lru: ResidentCandidatePlan,
        reuse: ResidentCandidatePlan,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
        frontier_limit: int,
    ) -> ResidentCandidatePlan | None:
        """Rank bounded queue heads plus both complete base plans."""

        if required_units == 0:
            return ResidentCandidatePlan("scan_lru2_frontier", ())
        lru_head, reuse_head = self.bounded_plan_heads(
            tier, legal, frontier_limit
        )
        candidates: dict[Hashable, ResidentCandidate] = {}
        for candidate in (
            *lru.candidates,
            *reuse.candidates,
            *lru_head,
            *reuse_head,
        ):
            candidates.setdefault(candidate.logical_content_id, candidate)
        ordered = sorted(
            candidates.values(), key=self._scan_lru2_frontier_priority
        )
        selected: list[ResidentCandidate] = []
        released = 0
        for candidate in ordered:
            if released + candidate.release_units > required_units:
                continue
            selected.append(candidate)
            released += candidate.release_units
            if released == required_units:
                return ResidentCandidatePlan(
                    "scan_lru2_frontier", tuple(selected)
                )
        return None

    def recovery_plan(
        self,
        tier: str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
    ) -> ResidentCandidatePlan | None:
        """Return the opt-in expected-recovery plan from its incremental heap."""
        if not self._expected_recovery_enabled:
            return None
        tier = self._tier(tier)
        heap = self._recovery_heaps[tier]
        # Missing recovery evidence must fail closed.  Queue sizes provide the
        # check incrementally, without scanning the resident group table.
        if len(heap) != len(self._lru_heaps[tier]):
            return None

        selected: list[ResidentCandidate] = []
        released = 0
        for item in heap.iter_ordered():
            if released >= required_units:
                break
            logical_content_id = item[2]
            version = item[1]
            group = self._groups[tier].get(logical_content_id)
            if (
                group is None
                or not group.complete
                or group.recovery_version != version
            ):
                continue
            expected_priority = self._recovery_priority(
                logical_content_id, group
            )
            if item[0] != expected_priority:
                continue
            candidate = self._snapshot(tier, logical_content_id, group)
            if released + candidate.release_units > required_units:
                continue
            if not legal(candidate):
                continue
            selected.append(candidate)
            released += candidate.release_units
        if released != required_units:
            return None
        return ResidentCandidatePlan(
            "expected_recovery_cost", tuple(selected)
        )

    def online_recovery_plan(
        self,
        tier: str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
    ) -> ResidentCandidatePlan | None:
        """Return an online probability-first plan without fallback probes."""

        tier = self._tier(tier)
        selected: list[ResidentCandidate] = []
        released = 0
        groups = self._online_recovery_groups(tier)
        for logical_content_id, group in heapq.nsmallest(
            len(groups),
            groups,
            key=lambda item: self._online_recovery_priority(*item),
        ):
            if released >= required_units:
                break
            candidate = self._snapshot(tier, logical_content_id, group)
            if released + candidate.release_units > required_units:
                continue
            if not legal(candidate):
                continue
            selected.append(candidate)
            released += candidate.release_units
        if released != required_units:
            return None
        return ResidentCandidatePlan(
            "expected_recovery_cost", tuple(selected)
        )

    def _online_recovery_groups(
        self, tier: str
    ) -> list[tuple[Hashable, _ResidentGroup]]:
        return [
            (logical_content_id, group)
            for logical_content_id, group in self._groups[tier].items()
            if group.complete
        ]

    def online_recovery_frontier(
        self,
        tier: str,
        selection_count: int,
        legal: Callable[[ResidentCandidate], bool],
        *,
        min_nodes: int = 24,
        max_nodes: int = 64,
    ) -> tuple[ResidentCandidate, ...]:
        """Return a bounded, non-mutating probability-first online frontier.

        By default the first ``Q=min(N, max(24, 4*m+8), 64)`` complete groups
        are selected by priority before caller-owned legal filtering.  Callers
        can tighten both bounds for cheaper planners.
        """

        if (
            isinstance(selection_count, bool)
            or not isinstance(selection_count, int)
            or selection_count < 1
            or isinstance(min_nodes, bool)
            or not isinstance(min_nodes, int)
            or min_nodes < 1
            or isinstance(max_nodes, bool)
            or not isinstance(max_nodes, int)
            or max_nodes < 1
        ):
            return ()
        tier = self._tier(tier)
        groups = self._online_recovery_groups(tier)
        limit = min(
            len(groups), max(min_nodes, 4 * selection_count + 8), max_nodes
        )
        candidates: list[ResidentCandidate] = []
        frontier = heapq.nsmallest(
            limit,
            groups,
            key=lambda item: self._online_recovery_priority(*item),
        )
        for logical_content_id, group in frontier:
            candidate = self._snapshot(tier, logical_content_id, group)
            if legal(candidate):
                candidates.append(candidate)
        return tuple(candidates)

    def plans(
        self,
        tier: str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[ResidentCandidatePlan, ResidentCandidatePlan] | None:
        lru = self.plan(tier, "lru", required_units, legal)
        if lru is None:
            return None
        value = self.plan(tier, "reuse_prefix", required_units, legal)
        if value is None:
            return None
        return lru, value

    def clear(self) -> None:
        tiers = tuple(self._groups)
        self.__init__(
            tiers,
            enable_expected_recovery=self._expected_recovery_enabled,
        )

    def state_summary(self) -> dict[str, Any]:
        summary = {
            "event_sequence": self._event_sequence,
            "residency_epoch_sequence": self._residency_epoch_sequence,
            "tiers": {
                tier: {
                    "member_groups": len(groups),
                    "complete_groups": sum(
                        group.complete for group in groups.values()
                    ),
                    "lru_queue_entries": len(self._lru_heaps[tier]),
                    "value_queue_entries": len(self._value_heaps[tier]),
                }
                for tier, groups in self._groups.items()
            },
        }
        if self._expected_recovery_enabled:
            summary["recovery_event_sequence"] = (
                self._recovery_event_sequence
            )
            for tier, tier_summary in summary["tiers"].items():
                tier_summary["recovery_queue_entries"] = len(
                    self._recovery_heaps[tier]
                )
        return summary


__all__ = [
    "ResidentCandidate",
    "ResidentCandidateIndex",
    "ResidentCandidatePlan",
    "ResidentRecoveryMetadata",
    "ResidentValue",
]
