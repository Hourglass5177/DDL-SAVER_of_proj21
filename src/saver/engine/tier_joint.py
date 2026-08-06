"""Pure store-frontier and CPU-victim planning for one tier callback.

This module owns no cache state and moves no payload.  It only chooses a
leading, complete-group store prefix and the exact complete CPU groups whose
slots would fund that prefix.  The integration adapter remains responsible
for validating and applying the plan through vLLM's public allocator path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


TIER_JOINT_CHAIN_SURVIVAL_IDENTITY = "tier-joint-chain-survival.v1"


@dataclass(frozen=True, order=True)
class TierJointPriority:
    """Lexicographic retention evidence; larger values are retained first."""

    reuse_count: int
    request_seen_count: int
    access_count: int
    dependent_count: int


@dataclass(frozen=True)
class TierJointIncomingGroup:
    """One complete logical block offered by the store callback."""

    keys: tuple[Any, ...]
    new_keys: tuple[Any, ...]
    token_start: int
    priority: TierJointPriority


@dataclass(frozen=True)
class TierJointResidentGroup:
    """One complete CPU-resident logical block in LRU scan order."""

    keys: tuple[Any, ...]
    ref_counts: tuple[int, ...]
    protected: bool
    priority: TierJointPriority


@dataclass(frozen=True)
class TierJointPlan:
    """Advisory plan for exactly one upstream ``prepare_store`` callback."""

    accepted_keys: tuple[Any, ...]
    rejected_keys: tuple[Any, ...]
    victim_keys: tuple[Any, ...]

    @property
    def required_victims(self) -> int:
        return len(self.victim_keys)


def plan_tier_joint_store(
    *,
    incoming: tuple[TierJointIncomingGroup, ...],
    residents_lru: tuple[TierJointResidentGroup, ...],
    free_blocks: int,
    expected_group_size: int,
    block_tokens: int,
    candidate_window_blocks: int,
) -> TierJointPlan | None:
    """Choose a leading incoming prefix and exact lower-value CPU victims.

    ``None`` means the callback geometry cannot be represented safely.  Equal
    evidence favors the resident group, avoiding churn without a learned or
    configured score threshold.
    """

    group_size = int(expected_group_size)
    if (
        group_size <= 0
        or block_tokens <= 0
        or free_blocks < 0
        or candidate_window_blocks < group_size
    ):
        return None

    first_token_start = incoming[0].token_start if incoming else 0
    for index, group in enumerate(incoming):
        if (
            len(group.keys) != group_size
            or group.token_start != first_token_start + index * block_tokens
            or len(set(group.keys)) != group_size
            or (
                group.new_keys
                and set(group.new_keys) != set(group.keys)
            )
        ):
            return None

    candidates: list[tuple[int, TierJointResidentGroup]] = []
    candidate_blocks = 0
    for lru_index, group in enumerate(residents_lru):
        if (
            len(group.keys) != group_size
            or len(group.ref_counts) != group_size
            or len(set(group.keys)) != group_size
        ):
            continue
        if group.protected or any(ref_count != 0 for ref_count in group.ref_counts):
            continue
        if candidate_blocks + group_size > candidate_window_blocks:
            break
        candidates.append((lru_index, group))
        candidate_blocks += group_size

    candidates.sort(key=lambda item: (item[1].priority, item[0]))

    accepted_groups = 0
    new_blocks = 0
    selected_groups = 0
    for group in incoming:
        if not group.new_keys:
            accepted_groups += 1
            continue

        projected_new_blocks = new_blocks + group_size
        required_blocks = max(0, projected_new_blocks - free_blocks)
        if required_blocks % group_size:
            break
        required_groups = required_blocks // group_size
        if required_groups > len(candidates):
            break
        newly_required = candidates[selected_groups:required_groups]
        if any(group.priority <= victim.priority for _, victim in newly_required):
            break
        accepted_groups += 1
        new_blocks = projected_new_blocks
        selected_groups = required_groups

    accepted = tuple(
        key for group in incoming[:accepted_groups] for key in group.keys
    )
    rejected = tuple(
        key for group in incoming[accepted_groups:] for key in group.keys
    )
    victims = tuple(
        key
        for _, group in candidates[:selected_groups]
        for key in group.keys
    )
    return TierJointPlan(
        accepted_keys=accepted,
        rejected_keys=rejected,
        victim_keys=victims,
    )
