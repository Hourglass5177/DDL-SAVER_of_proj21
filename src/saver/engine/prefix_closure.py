"""Bounded committed-prefix closure index.

The index owns policy metadata only.  It retains neither request identity nor
request generation, and it never owns payloads or physical allocator state.
Callers publish clean committed content chains and complete logical readiness
for the three recovery tiers.  Queries then touch only the candidate's bounded
reverse memberships.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any


PREFIX_CLOSURE_CHAIN_CAPACITY = 256
PREFIX_CLOSURE_MEMBERSHIP_CAPACITY = 4096
PREFIX_CLOSURE_CONTENT_MEMBERSHIP_CAPACITY = 8
PREFIX_CLOSURE_TIERS = ("gpu", "cpu", "ssd")

_TIER_INDEX = {tier: index for index, tier in enumerate(PREFIX_CLOSURE_TIERS)}
_NOT_READY_STATES = frozenset(
    ("not_ready", "pending", "failed", "cancelled", "canceled")
)

_COVERAGE_TAINT = 1 << 0
_GEOMETRY_TAINT = 1 << 1
_DUPLICATE_CONTENT_TAINT = 1 << 2


def _strict_non_negative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _strict_positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class PrefixGroup:
    """One logical content group observed at a committed prefix position.

    ``token_count`` and ``byte_count`` are the geometry of this logical group,
    not cumulative values.  Missing or invalid geometry may be recorded, but
    any query depending on that chain fails closed.
    """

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
        if not _strict_positive_integer(self.expected_group_count):
            return False
        try:
            indices = tuple(self.group_indices)
            return bool(
                len(indices) == self.expected_group_count
                and all(_strict_non_negative_integer(index) for index in indices)
                and len(set(indices)) == self.expected_group_count
                and set(indices) == set(range(self.expected_group_count))
            )
        except (TypeError, ValueError):
            return False

    @property
    def geometry_valid(self) -> bool:
        return _strict_positive_integer(
            self.token_count
        ) and _strict_positive_integer(self.byte_count)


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
    """Successor-only closure externality for one logical candidate.

    The aggregate fields are component-wise maxima across the candidate's
    bounded chain memberships only when every known membership is calculable.
    Any coverage, epoch, readiness, geometry, or stale-membership ambiguity
    fails the whole query closed with zero aggregate values.  Candidate
    last-copy units are intentionally excluded.
    """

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
    token_count: int | None
    byte_count: int | None
    expected_group_count: int
    memberships: list[_Membership] = field(default_factory=list)
    ready_tiers: int = 0
    ready_epochs: list[int] = field(default_factory=lambda: [-1, -1, -1])
    last_residency_versions: list[int] = field(
        default_factory=lambda: [-1, -1, -1]
    )
    residency_states: list[str | None] = field(
        default_factory=lambda: [None, None, None]
    )


@dataclass
class _Chain:
    chain_id: int
    generation: int
    content_ids: tuple[Hashable, ...]
    token_counts: tuple[int | None, ...]
    byte_counts: tuple[int | None, ...]
    token_prefix: tuple[int, ...]
    byte_prefix: tuple[int, ...]
    missing_geometry_bits: int
    ready_bits: list[int]
    ready_epochs: list[int]


class CommittedPrefixIndex:
    """Independent bounded index for committed-prefix externality.

    The object is intended for the same single-threaded policy event loop as
    the other SAVER engine indexes.  Capacity failures are transactional for
    chains and reverse memberships; no partial publication is retained.  All
    parsed participants in a cap-rejected publication receive sticky coverage
    taint so bounded metadata cannot be mistaken for complete coverage.
    :meth:`reset` is the only operation that clears sticky taint.
    """

    chain_capacity = PREFIX_CLOSURE_CHAIN_CAPACITY
    membership_capacity = PREFIX_CLOSURE_MEMBERSHIP_CAPACITY
    content_membership_capacity = (
        PREFIX_CLOSURE_CONTENT_MEMBERSHIP_CAPACITY
    )
    tiers = PREFIX_CLOSURE_TIERS

    def __init__(self) -> None:
        self._chains: dict[int, _Chain] = {}
        self._chain_ids: dict[tuple[Hashable, ...], int] = {}
        self._contents: dict[Hashable, _ContentEntry] = {}
        self._membership_count = 0
        self._next_chain_id = 0
        self._next_chain_generation = 1
        self._tier_epochs = [0, 0, 0]
        self._tier_epoch_known = [True, True, True]
        self._content_taints: dict[Hashable, int] = {}
        self._global_taint_reason: str | None = None
        self._taint_counts: Counter[str] = Counter()
        self._diagnostic_counts: Counter[str] = Counter()

    @property
    def chain_count(self) -> int:
        return len(self._chains)

    @property
    def membership_count(self) -> int:
        return self._membership_count

    @staticmethod
    def _tier(tier: str) -> int | None:
        if not isinstance(tier, str):
            return None
        return _TIER_INDEX.get(tier.lower())

    def _record(self, reason: str) -> None:
        self._diagnostic_counts[reason] += 1

    def _taint_contents(
        self,
        content_ids: tuple[Hashable, ...],
        flag: int,
        category: str,
    ) -> None:
        """Sticky-taint parsed content without adding chain memberships."""

        if self._global_taint_reason is not None:
            return
        unique_content_ids = set(content_ids)
        new_content_ids = unique_content_ids - self._content_taints.keys()
        if (
            len(self._content_taints) + len(new_content_ids)
            > self.membership_capacity
        ):
            # Keep diagnostic state bounded.  Losing the exact taint set can
            # only broaden unavailability, never make an unsafe query usable.
            self._global_taint_reason = "global_coverage_tainted"
            self._taint_counts["overflow_events"] += 1
            self._record("taint_tracking_capacity")
            return
        for content_id in unique_content_ids:
            previous = self._content_taints.get(content_id, 0)
            if not previous & flag:
                self._taint_counts[category] += 1
            self._content_taints[content_id] = previous | flag

    def _content_taint_reason(self, content_id: Hashable) -> str | None:
        if self._global_taint_reason is not None:
            return self._global_taint_reason
        flags = self._content_taints.get(content_id, 0)
        if flags & _DUPLICATE_CONTENT_TAINT:
            return "duplicate_content_tainted"
        if flags & _GEOMETRY_TAINT:
            return "geometry_tainted"
        if flags & _COVERAGE_TAINT:
            return "coverage_tainted"
        return None

    @staticmethod
    def _prefix_sum(
        values: tuple[int | None, ...],
    ) -> tuple[int, ...]:
        result = [0]
        for value in values:
            result.append(
                result[-1]
                + (value if _strict_positive_integer(value) else 0)
            )
        return tuple(result)

    @staticmethod
    def _missing_geometry_bits(
        token_counts: tuple[int | None, ...],
        byte_counts: tuple[int | None, ...],
    ) -> int:
        result = 0
        for position, (token_count, byte_count) in enumerate(
            zip(token_counts, byte_counts)
        ):
            if token_count is None or byte_count is None:
                result |= 1 << position
        return result

    def _parse_dense_prefix(
        self, groups: Sequence[PrefixGroup]
    ) -> tuple[
        tuple[Hashable, ...],
        tuple[int | None, ...],
        tuple[int | None, ...],
        tuple[int, ...],
        bool,
        str,
    ]:
        content_ids: list[Hashable] = []
        token_counts: list[int | None] = []
        byte_counts: list[int | None] = []
        expected_group_counts: list[int] = []
        terminal_reason = "complete_dense_prefix"

        for group in groups:
            if not isinstance(group, PrefixGroup):
                terminal_reason = "invalid_group"
                break
            if not _strict_non_negative_integer(group.position):
                terminal_reason = "invalid_position"
                break
            if group.position != len(content_ids):
                terminal_reason = "position_gap"
                break
            if not group.complete:
                terminal_reason = "incomplete_group"
                break
            try:
                hash(group.content_id)
            except (TypeError, ValueError):
                terminal_reason = "invalid_content_id"
                break
            if len(content_ids) >= self.membership_capacity:
                return (
                    tuple(content_ids),
                    tuple(token_counts),
                    tuple(byte_counts),
                    tuple(expected_group_counts),
                    True,
                    "membership_capacity",
                )
            content_ids.append(group.content_id)
            token_counts.append(
                group.token_count
                if _strict_positive_integer(group.token_count)
                else None
            )
            byte_counts.append(
                group.byte_count
                if _strict_positive_integer(group.byte_count)
                else None
            )
            expected_group_counts.append(group.expected_group_count)

        truncated = terminal_reason != "complete_dense_prefix"
        return (
            tuple(content_ids),
            tuple(token_counts),
            tuple(byte_counts),
            tuple(expected_group_counts),
            truncated,
            terminal_reason,
        )

    def commit_chain(
        self,
        groups: Sequence[PrefixGroup],
        *,
        clean: bool,
        committed: bool,
        request_id: Hashable | None = None,
        generation: int | None = None,
    ) -> PrefixCommitResult:
        """Publish only the dense complete prefix of a clean commit.

        ``request_id`` and ``generation`` are accepted at the event boundary
        so callers need no side table, but are deliberately never retained or
        used for chain identity.
        """

        del request_id, generation
        if committed is not True:
            self._record("aborted")
            return PrefixCommitResult(False, None, 0, False, False, "aborted")
        if clean is not True:
            self._record("unclean")
            return PrefixCommitResult(False, None, 0, False, False, "unclean")
        if not isinstance(groups, Sequence):
            self._record("invalid_groups")
            return PrefixCommitResult(
                False, None, 0, False, False, "invalid_groups"
            )

        (
            content_ids,
            token_counts,
            byte_counts,
            expected_group_counts,
            truncated,
            terminal_reason,
        ) = self._parse_dense_prefix(groups)
        if terminal_reason == "membership_capacity":
            self._taint_contents(
                content_ids, _COVERAGE_TAINT, "coverage"
            )
            self._record(terminal_reason)
            return PrefixCommitResult(
                False,
                None,
                len(content_ids),
                False,
                True,
                terminal_reason,
            )
        if not content_ids:
            self._record(terminal_reason)
            return PrefixCommitResult(
                False, None, 0, False, truncated, terminal_reason
            )

        if len(set(content_ids)) != len(content_ids):
            self._taint_contents(
                content_ids,
                _DUPLICATE_CONTENT_TAINT,
                "duplicate_content",
            )
            self._record("duplicate_content")
            return PrefixCommitResult(
                False,
                None,
                len(content_ids),
                False,
                truncated,
                "duplicate_content",
            )

        existing_id = self._chain_ids.get(content_ids)
        geometry_conflict = False
        for content_id, token_count, byte_count, expected_group_count in zip(
            content_ids,
            token_counts,
            byte_counts,
            expected_group_counts,
        ):
            entry = self._contents.get(content_id)
            if entry is not None and (
                entry.token_count != token_count
                or entry.byte_count != byte_count
                or entry.expected_group_count != expected_group_count
            ):
                geometry_conflict = True
                break
        if geometry_conflict:
            # The whole publication is rejected, so every parsed participant
            # is tainted rather than leaving apparently complete coverage.
            self._taint_contents(
                content_ids, _GEOMETRY_TAINT, "geometry"
            )
            self._record("geometry_conflict")
            return PrefixCommitResult(
                False,
                existing_id,
                len(content_ids),
                False,
                truncated,
                "geometry_conflict",
            )

        if existing_id is not None:
            self._record("deduplicated")
            return PrefixCommitResult(
                True,
                existing_id,
                len(content_ids),
                True,
                truncated,
                "deduplicated",
            )

        if len(self._chains) >= self.chain_capacity:
            self._taint_contents(
                content_ids, _COVERAGE_TAINT, "coverage"
            )
            self._record("chain_capacity")
            return PrefixCommitResult(
                False,
                None,
                len(content_ids),
                False,
                truncated,
                "chain_capacity",
            )
        if self._membership_count + len(content_ids) > self.membership_capacity:
            self._taint_contents(
                content_ids, _COVERAGE_TAINT, "coverage"
            )
            self._record("membership_capacity")
            return PrefixCommitResult(
                False,
                None,
                len(content_ids),
                False,
                truncated,
                "membership_capacity",
            )

        additions = Counter(content_ids)
        for content_id, count in additions.items():
            existing = self._contents.get(content_id)
            existing_count = len(existing.memberships) if existing else 0
            if existing_count + count > self.content_membership_capacity:
                self._taint_contents(
                    content_ids, _COVERAGE_TAINT, "coverage"
                )
                self._record("content_membership_capacity")
                return PrefixCommitResult(
                    False,
                    None,
                    len(content_ids),
                    False,
                    truncated,
                    "content_membership_capacity",
                )

        chain_id = self._next_chain_id
        chain_generation = self._next_chain_generation
        self._next_chain_id += 1
        self._next_chain_generation += 1
        chain = _Chain(
            chain_id=chain_id,
            generation=chain_generation,
            content_ids=content_ids,
            token_counts=token_counts,
            byte_counts=byte_counts,
            token_prefix=self._prefix_sum(token_counts),
            byte_prefix=self._prefix_sum(byte_counts),
            missing_geometry_bits=self._missing_geometry_bits(
                token_counts, byte_counts
            ),
            ready_bits=[0, 0, 0],
            ready_epochs=list(self._tier_epochs),
        )

        for position, content_id in enumerate(content_ids):
            entry = self._contents.get(content_id)
            if entry is None:
                entry = _ContentEntry(
                    token_count=token_counts[position],
                    byte_count=byte_counts[position],
                    expected_group_count=expected_group_counts[position],
                )
                self._contents[content_id] = entry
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
        self._membership_count += len(content_ids)
        if truncated:
            self._record(terminal_reason)
        self._record("committed")
        return PrefixCommitResult(
            True,
            chain_id,
            len(content_ids),
            False,
            truncated,
            terminal_reason if truncated else "committed",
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
        """Version and replace one content group's complete tier readiness.

        ``content_residency_version`` is mandatory and monotonic for each
        tier/content pair.  Older events never mutate readiness.  Repeating
        the same version and normalized event state is idempotent;
        contradictory events at one version clear readiness and keep that
        version failed closed until a newer version is published.  SSD
        pending/failed/cancelled and every incomplete update are not ready.
        Events accepted during an unknown epoch become usable only after
        explicit epoch revalidation.
        """

        tier_index = self._tier(tier)
        if tier_index is None:
            self._record("invalid_tier")
            return PrefixReadyUpdate(False, 0, False, "invalid_tier")
        if not _strict_non_negative_integer(content_residency_version):
            self._record("invalid_content_residency_version")
            return PrefixReadyUpdate(
                False, 0, False, "invalid_content_residency_version"
            )
        if not isinstance(complete, bool):
            self._record("invalid_ready_state")
            return PrefixReadyUpdate(False, 0, False, "invalid_ready_state")

        normalized_state: str | None = None
        if state is not None:
            if not isinstance(state, str):
                self._record("invalid_ready_state")
                return PrefixReadyUpdate(
                    False, 0, False, "invalid_ready_state"
                )
            normalized_state = state.lower()
            if normalized_state not in _NOT_READY_STATES | {"ready"}:
                self._record("invalid_ready_state")
                return PrefixReadyUpdate(
                    False, 0, False, "invalid_ready_state"
                )
            if normalized_state == "canceled":
                normalized_state = "cancelled"
        if ready is not None and not isinstance(ready, bool):
            self._record("invalid_ready_state")
            return PrefixReadyUpdate(False, 0, False, "invalid_ready_state")
        if ready is None and normalized_state is None:
            self._record("invalid_ready_state")
            return PrefixReadyUpdate(False, 0, False, "invalid_ready_state")
        if (
            ready is not None
            and normalized_state is not None
            and ready != (normalized_state == "ready")
        ):
            self._record("conflicting_ready_state")
            return PrefixReadyUpdate(
                False, 0, False, "conflicting_ready_state"
            )

        is_ready = bool(
            complete
            and (
                ready
                if normalized_state is None
                else normalized_state == "ready"
            )
        )
        event_state = (
            "ready"
            if is_ready
            else (
                normalized_state
                if normalized_state is not None
                and normalized_state != "ready"
                else "not_ready"
            )
        )
        try:
            entry = self._contents.get(content_id)
        except (TypeError, ValueError):
            entry = None
        if entry is None:
            self._record("untracked_content")
            return PrefixReadyUpdate(False, 0, is_ready, "untracked_content")
        if len(entry.memberships) > self.content_membership_capacity:
            self._record("membership_bound_violation")
            return PrefixReadyUpdate(
                False, 0, False, "membership_bound_violation"
            )

        last_version = entry.last_residency_versions[tier_index]
        last_state = entry.residency_states[tier_index]
        if content_residency_version < last_version:
            self._record("stale_content_residency_version")
            return PrefixReadyUpdate(
                False, 0, is_ready, "stale_content_residency_version"
            )
        if content_residency_version == last_version:
            if last_state is not None and last_state == event_state:
                self._record("idempotent_ready_state")
                return PrefixReadyUpdate(
                    True, 0, is_ready, "idempotent_ready_state"
                )

            # Two outcomes for one operation version are ambiguous.  Clear
            # every bounded membership and remember the conflict so another
            # replay of that version cannot revive the content.
            entry.residency_states[tier_index] = None
            entry.ready_tiers &= ~(1 << tier_index)
            epoch = self._tier_epochs[tier_index]
            entry.ready_epochs[tier_index] = epoch
            updated = self._write_ready_memberships(
                entry,
                content_id,
                tier_index,
                epoch,
                is_ready=False,
            )
            self._record("conflicting_content_residency_version")
            return PrefixReadyUpdate(
                False,
                updated,
                False,
                "conflicting_content_residency_version",
            )

        epoch = self._tier_epochs[tier_index]
        entry.last_residency_versions[tier_index] = (
            content_residency_version
        )
        entry.residency_states[tier_index] = event_state
        entry.ready_epochs[tier_index] = epoch
        if is_ready:
            entry.ready_tiers |= 1 << tier_index
        else:
            entry.ready_tiers &= ~(1 << tier_index)

        updated = self._write_ready_memberships(
            entry,
            content_id,
            tier_index,
            epoch,
            is_ready=is_ready,
        )

        reason = "ready" if is_ready else "not_ready"
        self._record(reason)
        return PrefixReadyUpdate(True, updated, is_ready, reason)

    def _write_ready_memberships(
        self,
        entry: _ContentEntry,
        content_id: Hashable,
        tier_index: int,
        epoch: int,
        *,
        is_ready: bool,
    ) -> int:
        """Write at most one content's eight bounded reverse memberships."""

        updated = 0
        for membership in entry.memberships:
            chain = self._chains.get(membership.chain_id)
            if (
                chain is None
                or chain.generation != membership.generation
                or not 0 <= membership.position < len(chain.content_ids)
                or chain.content_ids[membership.position] != content_id
            ):
                self._record("stale_membership")
                continue
            if chain.ready_epochs[tier_index] != epoch:
                chain.ready_epochs[tier_index] = epoch
                chain.ready_bits[tier_index] = 0
            bit = 1 << membership.position
            if is_ready:
                chain.ready_bits[tier_index] |= bit
            else:
                chain.ready_bits[tier_index] &= ~bit
            updated += 1
        return updated

    def mark_tier_epoch_unknown(self, tier: str) -> bool:
        tier_index = self._tier(tier)
        if tier_index is None:
            self._record("invalid_tier")
            return False
        if self._tier_epoch_known[tier_index]:
            self._tier_epochs[tier_index] += 1
            self._tier_epoch_known[tier_index] = False
        self._record("epoch_unknown")
        return True

    def revalidate_tier_epoch(self, tier: str) -> bool:
        tier_index = self._tier(tier)
        if tier_index is None:
            self._record("invalid_tier")
            return False
        self._tier_epoch_known[tier_index] = True
        self._record("epoch_revalidated")
        return True

    def reset_tier_epoch(self, tier: str) -> bool:
        """Start a known empty epoch without scanning chains or contents."""

        tier_index = self._tier(tier)
        if tier_index is None:
            self._record("invalid_tier")
            return False
        self._tier_epochs[tier_index] += 1
        self._tier_epoch_known[tier_index] = True
        self._record("epoch_reset")
        return True

    def _current_ready_masks(self, chain: _Chain) -> tuple[int, int, int]:
        return tuple(
            chain.ready_bits[tier_index]
            if chain.ready_epochs[tier_index]
            == self._tier_epochs[tier_index]
            else 0
            for tier_index in range(len(self.tiers))
        )  # type: ignore[return-value]

    @staticmethod
    def _first_zero(mask: int, length: int) -> int:
        full_mask = (1 << length) - 1
        missing = (~mask) & full_mask
        if not missing:
            return length
        return (missing & -missing).bit_length() - 1

    @staticmethod
    def _diagnostic(
        membership: _Membership,
        chain: _Chain,
        masks: tuple[int, int, int],
        *,
        recoverable_prefix_length: int = 0,
        available: bool = False,
        successor_groups: int = 0,
        successor_tokens: int = 0,
        successor_bytes: int = 0,
        reason: str,
    ) -> PrefixChainDiagnostic:
        return PrefixChainDiagnostic(
            chain_id=chain.chain_id,
            generation=chain.generation,
            position=membership.position,
            prefix_length=len(chain.content_ids),
            recoverable_prefix_length=recoverable_prefix_length,
            gpu_ready_mask=masks[0],
            cpu_ready_mask=masks[1],
            ssd_ready_mask=masks[2],
            available=available,
            successor_groups=successor_groups,
            successor_tokens=successor_tokens,
            successor_bytes=successor_bytes,
            reason=reason,
        )

    @staticmethod
    def _stale_diagnostic(
        membership: _Membership,
    ) -> PrefixChainDiagnostic:
        return PrefixChainDiagnostic(
            chain_id=membership.chain_id,
            generation=membership.generation,
            position=membership.position,
            prefix_length=0,
            recoverable_prefix_length=0,
            gpu_ready_mask=0,
            cpu_ready_mask=0,
            ssd_ready_mask=0,
            available=False,
            successor_groups=0,
            successor_tokens=0,
            successor_bytes=0,
            reason="stale_membership",
        )

    @staticmethod
    def _position_range_bits(start: int, end: int) -> int:
        if start >= end:
            return 0
        return ((1 << end) - 1) ^ ((1 << start) - 1)

    def closure_externality(
        self, content_id: Hashable, eviction_tier: str
    ) -> PrefixClosureExternality:
        """Return a coverage-complete bounded successor externality.

        The query examines only the candidate's at-most-eight reverse
        memberships.  It never substitutes the maximum of a known subset: if
        one membership cannot be evaluated, the complete query is unavailable
        and all aggregate values are zero.
        """

        target_tier = self._tier(eviction_tier)
        if target_tier is None:
            self._record("invalid_tier")
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "invalid_tier"
            )
        try:
            taint_reason = self._content_taint_reason(content_id)
        except (TypeError, ValueError):
            taint_reason = None
        if taint_reason is not None:
            self._record(taint_reason)
            return PrefixClosureExternality(
                False, 0, 0, 0, (), taint_reason
            )
        try:
            entry = self._contents.get(content_id)
        except (TypeError, ValueError):
            entry = None
        if entry is None:
            self._record("untracked_content")
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "untracked_content"
            )
        if len(entry.memberships) > self.content_membership_capacity:
            self._record("membership_bound_violation")
            return PrefixClosureExternality(
                False, 0, 0, 0, (), "membership_bound_violation"
            )

        unknown_tiers = tuple(
            tier
            for tier, known in zip(self.tiers, self._tier_epoch_known)
            if not known
        )
        diagnostics: list[PrefixChainDiagnostic] = []
        maximum_groups = 0
        maximum_tokens = 0
        maximum_bytes = 0
        calculated_memberships = 0
        failure_reason: str | None = None

        for membership in entry.memberships:
            chain = self._chains.get(membership.chain_id)
            if (
                chain is None
                or chain.generation != membership.generation
                or not 0 <= membership.position < len(chain.content_ids)
                or chain.content_ids[membership.position] != content_id
            ):
                diagnostics.append(self._stale_diagnostic(membership))
                failure_reason = failure_reason or "stale_membership"
                continue
            masks = self._current_ready_masks(chain)
            if unknown_tiers:
                diagnostics.append(
                    self._diagnostic(
                        membership,
                        chain,
                        masks,
                        reason="unknown_tier_epoch:" + ",".join(unknown_tiers),
                    )
                )
                failure_reason = failure_reason or "unknown_tier_epoch"
                continue

            bit = 1 << membership.position
            recoverable_mask = masks[0] | masks[1] | masks[2]
            prefix_length = self._first_zero(
                recoverable_mask, len(chain.content_ids)
            )
            if not masks[target_tier] & bit:
                diagnostics.append(
                    self._diagnostic(
                        membership,
                        chain,
                        masks,
                        recoverable_prefix_length=prefix_length,
                        reason="target_not_ready",
                    )
                )
                failure_reason = failure_reason or "target_not_ready"
                continue

            if membership.position >= prefix_length:
                calculated_memberships += 1
                diagnostics.append(
                    self._diagnostic(
                        membership,
                        chain,
                        masks,
                        recoverable_prefix_length=prefix_length,
                        available=True,
                        reason="anchor_at_or_after_gap",
                    )
                )
                continue
            other_ready = any(
                tier_index != target_tier and masks[tier_index] & bit
                for tier_index in range(len(self.tiers))
            )
            if other_ready:
                calculated_memberships += 1
                diagnostics.append(
                    self._diagnostic(
                        membership,
                        chain,
                        masks,
                        recoverable_prefix_length=prefix_length,
                        available=True,
                        reason="other_tier_copy",
                    )
                )
                continue

            successor_groups = prefix_length - membership.position - 1
            required_geometry = self._position_range_bits(
                membership.position + 1, prefix_length
            )
            if chain.missing_geometry_bits & required_geometry:
                diagnostics.append(
                    self._diagnostic(
                        membership,
                        chain,
                        masks,
                        recoverable_prefix_length=prefix_length,
                        reason="missing_geometry",
                    )
                )
                failure_reason = failure_reason or "missing_geometry"
                continue

            successor_tokens = (
                chain.token_prefix[prefix_length]
                - chain.token_prefix[membership.position + 1]
            )
            successor_bytes = (
                chain.byte_prefix[prefix_length]
                - chain.byte_prefix[membership.position + 1]
            )
            maximum_groups = max(maximum_groups, successor_groups)
            maximum_tokens = max(maximum_tokens, successor_tokens)
            maximum_bytes = max(maximum_bytes, successor_bytes)
            calculated_memberships += 1
            diagnostics.append(
                self._diagnostic(
                    membership,
                    chain,
                    masks,
                    recoverable_prefix_length=prefix_length,
                    available=True,
                    successor_groups=successor_groups,
                    successor_tokens=successor_tokens,
                    successor_bytes=successor_bytes,
                    reason=(
                        "successors_depend_on_anchor"
                        if successor_groups
                        else "no_successors"
                    ),
                )
            )

        if failure_reason is not None:
            available = False
            maximum_groups = 0
            maximum_tokens = 0
            maximum_bytes = 0
            reason = failure_reason
        elif calculated_memberships == len(entry.memberships) and diagnostics:
            available = True
            reason = (
                "closure_externality"
                if maximum_groups or maximum_tokens or maximum_bytes
                else "no_closure_externality"
            )
        else:
            available = False
            reason = "stale_membership"
        self._record(reason)
        return PrefixClosureExternality(
            available,
            maximum_groups,
            maximum_tokens,
            maximum_bytes,
            tuple(diagnostics),
            reason,
        )

    def query_externality(
        self, content_id: Hashable, eviction_tier: str
    ) -> PrefixClosureExternality:
        """Compatibility spelling for :meth:`closure_externality`."""

        return self.closure_externality(content_id, eviction_tier)

    def state_summary(self) -> dict[str, Any]:
        return {
            "chains": {
                "count": len(self._chains),
                "capacity": self.chain_capacity,
            },
            "memberships": {
                "count": self._membership_count,
                "capacity": self.membership_capacity,
                "per_content_capacity": self.content_membership_capacity,
            },
            "tracked_contents": len(self._contents),
            "taints": {
                "contents": len(self._content_taints),
                "capacity": self.membership_capacity,
                "global": self._global_taint_reason,
                "coverage": self._taint_counts["coverage"],
                "geometry": self._taint_counts["geometry"],
                "duplicate_content": self._taint_counts[
                    "duplicate_content"
                ],
                "overflow_events": self._taint_counts[
                    "overflow_events"
                ],
            },
            "stale": {
                "readiness_updates": self._diagnostic_counts[
                    "stale_content_residency_version"
                ],
                "memberships": self._diagnostic_counts[
                    "stale_membership"
                ],
                "readiness_conflicts": self._diagnostic_counts[
                    "conflicting_content_residency_version"
                ],
            },
            "tiers": {
                tier: {
                    "epoch": self._tier_epochs[tier_index],
                    "known": self._tier_epoch_known[tier_index],
                }
                for tier_index, tier in enumerate(self.tiers)
            },
            "diagnostics": dict(self._diagnostic_counts),
        }

    def reset(self) -> None:
        self.__init__()
