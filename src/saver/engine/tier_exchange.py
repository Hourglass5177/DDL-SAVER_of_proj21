"""Second-touch CPU/SSD placement for one primary store callback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY = "tiered-second-touch-exchange.v1"


@dataclass(frozen=True)
class TierExchangeIncomingGroup:
    """One complete incoming logical KV group in prefix order."""

    keys: tuple[Any, ...]
    new_keys: tuple[Any, ...]
    protected: bool


@dataclass(frozen=True)
class TierExchangeResidentGroup:
    """One complete, currently evictable CPU group in LRU order."""

    keys: tuple[Any, ...]
    protected: bool
    ssd_backed: bool
    triple_duplicate: bool = False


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
    triple_candidate_group_count: int
    triple_victim_group_count: int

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

    A protected incoming group first replaces the oldest resident already
    duplicated in GPU and SSD, then the oldest probation resident, then an
    already SSD-backed protected resident. If only unbacked protected residents
    remain, the oldest one is staged for deferred backing and the incoming
    frontier stops. Equal first-touch content never churns a full CPU tier.
    """

    group_size = expected_group_size
    free_groups = free_blocks // group_size
    triple_duplicates = [
        group for group in residents_lru if group.triple_duplicate
    ]
    probation = [
        group
        for group in residents_lru
        if not group.triple_duplicate and not group.protected
    ]
    backed_protected = [
        group
        for group in residents_lru
        if not group.triple_duplicate and group.protected and group.ssd_backed
    ]
    unbacked_protected = [
        group
        for group in residents_lru
        if not group.triple_duplicate and group.protected and not group.ssd_backed
    ]

    triple_index = 0
    probation_index = 0
    backed_index = 0
    accepted_groups = 0
    victims: list[Any] = []
    demote_pending: tuple[Any, ...] = ()
    dropped_residents = 0
    demoted_residents = 0
    triple_victims = 0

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
        if triple_index < len(triple_duplicates):
            victim = triple_duplicates[triple_index]
            triple_index += 1
            triple_victims += 1
        elif probation_index < len(probation):
            victim = probation[probation_index]
            probation_index += 1
        elif backed_index < len(backed_protected):
            victim = backed_protected[backed_index]
            backed_index += 1
        elif unbacked_protected:
            demote_pending = unbacked_protected[0].keys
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
        triple_candidate_group_count=len(triple_duplicates),
        triple_victim_group_count=triple_victims,
    )


__all__ = [
    "TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY",
    "TierExchangeIncomingGroup",
    "TierExchangePlan",
    "TierExchangeResidentGroup",
    "plan_tier_exchange_store",
]
