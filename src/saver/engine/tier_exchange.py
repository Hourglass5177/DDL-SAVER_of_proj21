"""Second-touch CPU/SSD placement for one primary store callback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


EVIDENCE_RANKED_PROTECTED_TIER_EXCHANGE_IDENTITY = (
    "evidence-ranked-protected-tier-exchange.v1"
)


@dataclass(frozen=True)
class TierExchangeIncomingGroup:
    """One complete incoming logical KV group in prefix order."""

    keys: tuple[Any, ...]
    new_keys: tuple[Any, ...]
    protected: bool
    placement_priority: tuple[float, int]


@dataclass(frozen=True)
class TierExchangeResidentGroup:
    """One complete, currently evictable CPU group in LRU order."""

    keys: tuple[Any, ...]
    protected: bool
    ssd_backed: bool
    safety_class: str
    backing_schedulable: bool
    placement_priority: tuple[float, int]


@dataclass(frozen=True)
class TierExchangePlan:
    """Leading store frontier and the tier action funding it."""

    accepted_keys: tuple[Any, ...]
    rejected_keys: tuple[Any, ...]
    victim_keys: tuple[Any, ...]
    demote_pending_keys: tuple[Any, ...]
    accepted_group_count: int
    drop_incoming_group_count: int
    drop_resident_group_count: int
    demote_applied_group_count: int
    demote_pending_group_count: int
    evidence_ranked_comparisons: int
    incoming_rank_rejections: int
    ranked_victim_groups: int

    @property
    def required_victims(self) -> int:
        return len(self.victim_keys)


def plan_tier_exchange_store(
    *,
    incoming: tuple[TierExchangeIncomingGroup, ...],
    residents_lru: tuple[TierExchangeResidentGroup, ...],
    free_blocks: int,
    expected_group_size: int,
) -> TierExchangePlan:
    """Place second-touch content without letting first-touch scans displace it.

    A protected incoming group first replaces the oldest probation resident,
    then the coldest safe protected resident when the incoming priority is at
    least equal.  If only unsafe protected residents remain, the oldest one
    that can schedule backing is staged and the incoming frontier stops.
    """

    group_size = expected_group_size
    free_groups = free_blocks // group_size
    probation = [group for group in residents_lru if not group.protected]
    safe_protected = sorted(
        (
            group
            for group in residents_lru
            if group.protected and group.safety_class != "unsafe"
        ),
        key=lambda group: group.placement_priority,
    )
    schedulable_unsafe = [
        group
        for group in residents_lru
        if group.protected
        and group.safety_class == "unsafe"
        and group.backing_schedulable
    ]

    probation_index = 0
    safe_index = 0
    accepted_groups = 0
    victims: list[Any] = []
    demote_pending: tuple[Any, ...] = ()
    dropped_residents = 0
    demoted_residents = 0
    ranked_comparisons = 0
    incoming_rank_rejections = 0
    ranked_victims = 0

    for group in incoming:
        if not group.new_keys:
            accepted_groups += 1
            continue
        if free_groups:
            free_groups -= 1
            accepted_groups += 1
            continue
        if not group.protected:
            break

        victim: TierExchangeResidentGroup | None = None
        if probation_index < len(probation):
            victim = probation[probation_index]
            probation_index += 1
        elif safe_index < len(safe_protected):
            victim = safe_protected[safe_index]
            ranked_comparisons += 1
            if group.placement_priority < victim.placement_priority:
                incoming_rank_rejections += 1
                break
            safe_index += 1
            ranked_victims += 1
        elif schedulable_unsafe:
            demote_pending = schedulable_unsafe[0].keys
            break
        else:
            break

        victims.extend(victim.keys)
        if victim.ssd_backed:
            demoted_residents += 1
        else:
            dropped_residents += 1
        accepted_groups += 1

    accepted = tuple(
        key for group in incoming[:accepted_groups] for key in group.keys
    )
    rejected_groups = incoming[accepted_groups:]
    rejected = tuple(key for group in rejected_groups for key in group.keys)
    return TierExchangePlan(
        accepted_keys=accepted,
        rejected_keys=rejected,
        victim_keys=tuple(victims),
        demote_pending_keys=demote_pending,
        accepted_group_count=accepted_groups,
        drop_incoming_group_count=sum(
            bool(group.new_keys) for group in rejected_groups
        ),
        drop_resident_group_count=dropped_residents,
        demote_applied_group_count=demoted_residents,
        demote_pending_group_count=int(bool(demote_pending)),
        evidence_ranked_comparisons=ranked_comparisons,
        incoming_rank_rejections=incoming_rank_rejections,
        ranked_victim_groups=ranked_victims,
    )


__all__ = [
    "EVIDENCE_RANKED_PROTECTED_TIER_EXCHANGE_IDENTITY",
    "TierExchangeIncomingGroup",
    "TierExchangePlan",
    "TierExchangeResidentGroup",
    "plan_tier_exchange_store",
]
