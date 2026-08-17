"""Recent committed-prefix index used by the two-expert policy.

The index keeps a small rolling window of clean request prefixes and mirrors
complete logical-block readiness in GPU, CPU, and SSD.  It owns metadata only;
allocator slots and payload lifetime remain owned by vLLM and the offloader.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

PREFIX_CLOSURE_CHAIN_CAPACITY = 256
PREFIX_CLOSURE_MEMBERSHIP_CAPACITY = 4096
PREFIX_CLOSURE_TIERS = ("gpu", "cpu", "ssd")

_TIER_INDEX = {tier: index for index, tier in enumerate(PREFIX_CLOSURE_TIERS)}
_NOT_READY_STATES = {
    "not_ready",
    "pending",
    "failed",
    "cancelled",
    "canceled",
}


def _non_negative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class PrefixGroup:
    content_id: Hashable
    position: int
    token_count: int | None
    byte_count: int | None
    expected_group_count: int = 1
    group_indices: tuple[int, ...] = (0,)

    @property
    def logical_content_id(self) -> Hashable:
        return self.content_id

    @property
    def complete(self) -> bool:
        if not _positive_integer(self.expected_group_count):
            return False
        indices = tuple(self.group_indices)
        return (
            len(indices) == self.expected_group_count
            and all(_non_negative_integer(index) for index in indices)
            and set(indices) == set(range(self.expected_group_count))
        )

    @property
    def geometry_valid(self) -> bool:
        return _positive_integer(self.token_count) and _positive_integer(
            self.byte_count
        )


@dataclass(frozen=True)
class PrefixCommitResult:
    committed: bool
    chain_id: int | None
    committed_groups: int
    deduplicated: bool
    truncated: bool
    reason: str

    @property
    def inserted(self) -> bool:
        return self.committed and not self.deduplicated


@dataclass(frozen=True)
class PrefixReadyUpdate:
    applied: bool
    updated_memberships: int
    ready: bool
    reason: str


@dataclass(frozen=True)
class PrefixChainDiagnostic:
    chain_id: int
    generation: int
    position: int
    prefix_length: int
    recoverable_prefix_length: int
    gpu_ready_mask: int
    cpu_ready_mask: int
    ssd_ready_mask: int
    available: bool
    successor_groups: int
    successor_tokens: int
    successor_bytes: int
    reason: str


@dataclass(frozen=True)
class PrefixClosureExternality:
    available: bool
    successor_groups: int
    successor_tokens: int
    successor_bytes: int
    diagnostics: tuple[PrefixChainDiagnostic, ...]
    reason: str

    @property
    def groups(self) -> int:
        return self.successor_groups

    @property
    def tokens(self) -> int:
        return self.successor_tokens

    @property
    def bytes(self) -> int:
        return self.successor_bytes


@dataclass(frozen=True)
class _Membership:
    chain_id: int
    position: int
    generation: int


@dataclass
class _ContentEntry:
    token_count: int
    byte_count: int
    expected_group_count: int
    memberships: list[_Membership] = field(default_factory=list)
    ready_tiers: int = 0
    ready_epochs: list[int] = field(default_factory=lambda: [-1, -1, -1])
    residency_versions: list[int] = field(default_factory=lambda: [-1, -1, -1])
    residency_states: list[str | None] = field(
        default_factory=lambda: [None, None, None]
    )


@dataclass
class _Chain:
    chain_id: int
    generation: int
    content_ids: tuple[Hashable, ...]
    token_prefix: tuple[int, ...]
    byte_prefix: tuple[int, ...]
    ready_bits: list[int]
    ready_epochs: list[int]


class CommittedPrefixIndex:
    """Bounded rolling index of recently committed complete prefixes."""

    chain_capacity = PREFIX_CLOSURE_CHAIN_CAPACITY
    membership_capacity = PREFIX_CLOSURE_MEMBERSHIP_CAPACITY
    tiers = PREFIX_CLOSURE_TIERS

    def __init__(self) -> None:
        self._chains: OrderedDict[int, _Chain] = OrderedDict()
        self._chain_ids: dict[tuple[Hashable, ...], int] = {}
        self._contents: dict[Hashable, _ContentEntry] = {}
        self._membership_count = 0
        self._next_chain_id = 0
        self._next_generation = 1
        self._tier_epochs = [0, 0, 0]
        self._tier_epoch_known = [True, True, True]
        self._diagnostics: Counter[str] = Counter()

    @property
    def chain_count(self) -> int:
        return len(self._chains)

    @property
    def membership_count(self) -> int:
        return self._membership_count

    @staticmethod
    def _tier(tier: str) -> int | None:
        return _TIER_INDEX.get(tier.lower()) if isinstance(tier, str) else None

    @staticmethod
    def _prefix_sum(values: Sequence[int]) -> tuple[int, ...]:
        result = [0]
        for value in values:
            result.append(result[-1] + value)
        return tuple(result)

    def _record(self, reason: str) -> None:
        self._diagnostics[reason] += 1

    def _parse_groups(
        self, groups: Sequence[PrefixGroup]
    ) -> tuple[tuple[PrefixGroup, ...], bool, str]:
        parsed: list[PrefixGroup] = []
        reason = "committed"
        for group in groups:
            if not isinstance(group, PrefixGroup):
                reason = "invalid_group"
                break
            if group.position != len(parsed):
                reason = "position_gap"
                break
            if not group.complete:
                reason = "incomplete_group"
                break
            if not group.geometry_valid:
                reason = "invalid_geometry"
                break
            parsed.append(group)
        return tuple(parsed), len(parsed) != len(groups), reason

    def _remove_oldest_chain(self) -> None:
        chain_id, chain = self._chains.popitem(last=False)
        self._chain_ids.pop(chain.content_ids, None)
        for position, content_id in enumerate(chain.content_ids):
            entry = self._contents[content_id]
            entry.memberships = [
                membership
                for membership in entry.memberships
                if not (
                    membership.chain_id == chain_id
                    and membership.position == position
                    and membership.generation == chain.generation
                )
            ]
            if not entry.memberships:
                del self._contents[content_id]
        self._membership_count -= len(chain.content_ids)
        self._record("evicted_oldest_chain")

    def commit_chain(
        self,
        groups: Sequence[PrefixGroup],
        *,
        clean: bool,
        committed: bool,
        request_id: Hashable | None = None,
        generation: int | None = None,
    ) -> PrefixCommitResult:
        del request_id, generation
        if not committed:
            return PrefixCommitResult(False, None, 0, False, False, "aborted")
        if not clean:
            return PrefixCommitResult(False, None, 0, False, False, "unclean")

        parsed, truncated, reason = self._parse_groups(groups)
        if not parsed or truncated:
            self._record(reason)
            return PrefixCommitResult(
                False, None, len(parsed), False, truncated, reason
            )
        content_ids = tuple(group.content_id for group in parsed)
        if len(set(content_ids)) != len(content_ids):
            self._record("duplicate_content")
            return PrefixCommitResult(
                False, None, len(parsed), False, False, "duplicate_content"
            )
        if len(parsed) > self.membership_capacity:
            self._record("membership_capacity")
            return PrefixCommitResult(
                False, None, len(parsed), False, False, "membership_capacity"
            )

        existing_id = self._chain_ids.get(content_ids)
        if existing_id is not None:
            self._chains.move_to_end(existing_id)
            self._record("deduplicated")
            return PrefixCommitResult(
                True, existing_id, len(parsed), True, False, "deduplicated"
            )

        for group in parsed:
            entry = self._contents.get(group.content_id)
            if entry is not None and (
                entry.token_count != group.token_count
                or entry.byte_count != group.byte_count
                or entry.expected_group_count != group.expected_group_count
            ):
                self._record("geometry_conflict")
                return PrefixCommitResult(
                    False,
                    None,
                    len(parsed),
                    False,
                    False,
                    "geometry_conflict",
                )

        while self._chains and (
            len(self._chains) >= self.chain_capacity
            or self._membership_count + len(parsed) > self.membership_capacity
        ):
            self._remove_oldest_chain()

        chain_id = self._next_chain_id
        chain_generation = self._next_generation
        self._next_chain_id += 1
        self._next_generation += 1
        chain = _Chain(
            chain_id=chain_id,
            generation=chain_generation,
            content_ids=content_ids,
            token_prefix=self._prefix_sum(
                [int(group.token_count) for group in parsed]
            ),
            byte_prefix=self._prefix_sum(
                [int(group.byte_count) for group in parsed]
            ),
            ready_bits=[0, 0, 0],
            ready_epochs=list(self._tier_epochs),
        )
        for position, group in enumerate(parsed):
            entry = self._contents.get(group.content_id)
            if entry is None:
                entry = _ContentEntry(
                    token_count=int(group.token_count),
                    byte_count=int(group.byte_count),
                    expected_group_count=group.expected_group_count,
                )
                self._contents[group.content_id] = entry
            entry.memberships.append(
                _Membership(chain_id, position, chain_generation)
            )
            for tier_index in range(len(self.tiers)):
                if (
                    entry.ready_epochs[tier_index]
                    == self._tier_epochs[tier_index]
                    and entry.ready_tiers & (1 << tier_index)
                ):
                    chain.ready_bits[tier_index] |= 1 << position

        self._chains[chain_id] = chain
        self._chain_ids[content_ids] = chain_id
        self._membership_count += len(parsed)
        self._record("committed")
        return PrefixCommitResult(
            True, chain_id, len(parsed), False, False, "committed"
        )

    def update_ready_state(
        self,
        tier: str,
        content_id: Hashable,
        *,
        content_residency_version: int,
        ready: bool | None = None,
        complete: bool = True,
        state: str | None = None,
    ) -> PrefixReadyUpdate:
        tier_index = self._tier(tier)
        if tier_index is None:
            return PrefixReadyUpdate(False, 0, False, "invalid_tier")
        entry = self._contents.get(content_id)
        if entry is None:
            return PrefixReadyUpdate(False, 0, False, "untracked_content")
        if not _non_negative_integer(content_residency_version):
            return PrefixReadyUpdate(False, 0, False, "invalid_version")

        normalized = state.lower() if isinstance(state, str) else None
        if normalized == "canceled":
            normalized = "cancelled"
        if normalized is not None and normalized not in _NOT_READY_STATES | {
            "ready"
        }:
            return PrefixReadyUpdate(False, 0, False, "invalid_ready_state")
        is_ready = bool(
            complete
            and (ready if normalized is None else normalized == "ready")
        )
        event_state = "ready" if is_ready else (normalized or "not_ready")
        previous_version = entry.residency_versions[tier_index]
        if content_residency_version < previous_version:
            return PrefixReadyUpdate(False, 0, is_ready, "stale_version")
        if content_residency_version == previous_version:
            if entry.residency_states[tier_index] == event_state:
                return PrefixReadyUpdate(True, 0, is_ready, "idempotent")
            return PrefixReadyUpdate(False, 0, False, "conflicting_version")

        entry.residency_versions[tier_index] = content_residency_version
        entry.residency_states[tier_index] = event_state
        entry.ready_epochs[tier_index] = self._tier_epochs[tier_index]
        if is_ready:
            entry.ready_tiers |= 1 << tier_index
        else:
            entry.ready_tiers &= ~(1 << tier_index)

        updated = 0
        for membership in entry.memberships:
            chain = self._chains[membership.chain_id]
            if chain.ready_epochs[tier_index] != self._tier_epochs[tier_index]:
                chain.ready_epochs[tier_index] = self._tier_epochs[tier_index]
                chain.ready_bits[tier_index] = 0
            bit = 1 << membership.position
            if is_ready:
                chain.ready_bits[tier_index] |= bit
            else:
                chain.ready_bits[tier_index] &= ~bit
            updated += 1
        self._record("ready" if is_ready else "not_ready")
        return PrefixReadyUpdate(
            True, updated, is_ready, "ready" if is_ready else "not_ready"
        )

    def mark_tier_epoch_unknown(self, tier: str) -> bool:
        tier_index = self._tier(tier)
        if tier_index is None:
            return False
        if self._tier_epoch_known[tier_index]:
            self._tier_epochs[tier_index] += 1
            self._tier_epoch_known[tier_index] = False
        return True

    def revalidate_tier_epoch(self, tier: str) -> bool:
        tier_index = self._tier(tier)
        if tier_index is None:
            return False
        self._tier_epoch_known[tier_index] = True
        return True

    def reset_tier_epoch(self, tier: str) -> bool:
        tier_index = self._tier(tier)
        if tier_index is None:
            return False
        self._tier_epochs[tier_index] += 1
        self._tier_epoch_known[tier_index] = True
        return True

    def _ready_masks(self, chain: _Chain) -> tuple[int, int, int]:
        return tuple(
            chain.ready_bits[index]
            if self._tier_epoch_known[index]
            and chain.ready_epochs[index] == self._tier_epochs[index]
            else 0
            for index in range(len(self.tiers))
        )  # type: ignore[return-value]

    @staticmethod
    def _first_zero(mask: int, length: int) -> int:
        missing = (~mask) & ((1 << length) - 1)
        return length if not missing else (missing & -missing).bit_length() - 1

    def closure_externality(
        self, content_id: Hashable, eviction_tier: str
    ) -> PrefixClosureExternality:
        target_tier = self._tier(eviction_tier)
        if target_tier is None:
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "invalid_tier"
            )
        entry = self._contents.get(content_id)
        if entry is None:
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "untracked_content"
            )
        if not self._tier_epoch_known[target_tier]:
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "unknown_target_epoch"
            )

        diagnostics: list[PrefixChainDiagnostic] = []
        maximum = (0, 0, 0)
        usable = 0
        for membership in entry.memberships:
            chain = self._chains.get(membership.chain_id)
            if chain is None or chain.generation != membership.generation:
                continue
            masks = self._ready_masks(chain)
            bit = 1 << membership.position
            recoverable_length = self._first_zero(
                masks[0] | masks[1] | masks[2], len(chain.content_ids)
            )
            available = bool(masks[target_tier] & bit)
            groups = tokens = byte_count = 0
            reason = "target_not_ready"
            if available:
                usable += 1
                if membership.position >= recoverable_length:
                    reason = "anchor_at_or_after_gap"
                elif any(
                    index != target_tier and masks[index] & bit
                    for index in range(len(self.tiers))
                ):
                    reason = "other_tier_copy"
                else:
                    groups = recoverable_length - membership.position - 1
                    tokens = (
                        chain.token_prefix[recoverable_length]
                        - chain.token_prefix[membership.position + 1]
                    )
                    byte_count = (
                        chain.byte_prefix[recoverable_length]
                        - chain.byte_prefix[membership.position + 1]
                    )
                    reason = (
                        "successors_depend_on_anchor"
                        if groups
                        else "no_successors"
                    )
                    maximum = max(
                        maximum,
                        (groups, tokens, byte_count),
                        key=lambda values: (values[1], values[0], values[2]),
                    )
            diagnostics.append(
                PrefixChainDiagnostic(
                    chain_id=chain.chain_id,
                    generation=chain.generation,
                    position=membership.position,
                    prefix_length=len(chain.content_ids),
                    recoverable_prefix_length=recoverable_length,
                    gpu_ready_mask=masks[0],
                    cpu_ready_mask=masks[1],
                    ssd_ready_mask=masks[2],
                    available=available,
                    successor_groups=groups,
                    successor_tokens=tokens,
                    successor_bytes=byte_count,
                    reason=reason,
                )
            )

        if not usable:
            self._record("no_ready_membership")
            return PrefixClosureExternality(
                False, 0, 0, 0, tuple(diagnostics), "no_ready_membership"
            )
        groups, tokens, byte_count = maximum
        reason = "closure_externality" if groups else "no_closure_externality"
        self._record(reason)
        return PrefixClosureExternality(
            True, groups, tokens, byte_count, tuple(diagnostics), reason
        )

    def state_summary(self) -> dict[str, Any]:
        return {
            "chains": {
                "count": len(self._chains),
                "capacity": self.chain_capacity,
            },
            "memberships": {
                "count": self._membership_count,
                "capacity": self.membership_capacity,
            },
            "tracked_contents": len(self._contents),
            "tiers": {
                tier: {
                    "epoch": self._tier_epochs[index],
                    "known": self._tier_epoch_known[index],
                }
                for index, tier in enumerate(self.tiers)
            },
            "diagnostics": dict(self._diagnostics),
        }

    def reset(self) -> None:
        self.__init__()


__all__ = [
    "CommittedPrefixIndex",
    "PrefixChainDiagnostic",
    "PrefixClosureExternality",
    "PrefixCommitResult",
    "PrefixGroup",
    "PrefixReadyUpdate",
]
