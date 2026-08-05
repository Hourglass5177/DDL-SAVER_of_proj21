"""Deterministic offline-only replacement policies for policy replay.

The adapters in this module consume only the public replay policy surface.
They deliberately do not import the production offloading manager, SSD tier,
payload code, reference counts, or oracle labels.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.saver.scoring.pace_learner import (
    PACE_ACCESS_PREFIX_HIT,
    PACE_ACCESS_SCATTER_HIT,
    PACE_ACCESS_UNKNOWN,
    PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX,
    PACE_COMPILED_STATE_CONTRACT,
    PACE_EXPERTS,
    PACE_LRU_BYPASS_PRESSURE,
    PACE_MISS_EWMA_ALPHA,
    PACE_POLICY_ID,
    PACE_PREFIX_BREAK_UNKNOWN,
    PACE_SCORING_CONTRACT,
    PACE_WEIGHT_SCALE,
    PACEChainCreditLedger,
    PACEExpertProposals,
    PACEExpertSelector,
    PACEGhostTracker,
    PACEResidentShadowTracker,
    PACEProposalCandidate,
    PACEPressureEpisodeTracker,
    PACEChainAnchorRecencyTracker,
    PressureAdaptiveExpertWeights,
    build_expert_proposals,
    build_single_victim_expert_proposals,
    pace_effective_pressure,
)

from .chain_survival import (
    EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID,
    EvidenceGatedGhostChainSurvivalPolicy,
    GhostChainSurvivalPolicy,
)
from .contracts import (
    sha256_json,
    validate_cost_profile,
)
from .replay import (
    EvictionContext,
    FULL_RESIDENT,
    PolicyAccessEvent,
    PRODUCTION_BOUNDED,
    ReplayError,
    ReplayFeedback,
    ResidentCandidate,
    VictimDecision,
)


def _state_digest(value: Mapping[str, Any]) -> str:
    """Return a deterministic digest for policy-owned state."""

    return sha256_json(dict(value))


@dataclass(frozen=True)
class _SIEVEProjection:
    """A proposed SIEVE transition, committed only by successful feedback."""

    selected: tuple[str, ...]
    bounded: bool
    queue: tuple[str, ...] | None = None
    visited: Mapping[str, bool] | None = None
    sizes: Mapping[str, int] | None = None
    hand: int | None = None
    visited_updates: Mapping[str, bool] | None = None


class SIEVEPolicy:
    """Exact SIEVE in full mode and window-local SIEVE in bounded mode.

    Full replay follows FIFO queue/hand semantics exactly.  A truncated replay
    cannot safely advance a global hand through residents the policy was not
    given, so it evaluates only ``context.candidates`` in their frozen window
    order.  It neither scans nor mutates state for residents outside that
    window; the distinct reason code makes this fidelity boundary explicit.
    """

    policy_id = "sieve-exact.v1"
    is_oracle_policy = False
    fail_closed = False

    def __init__(self) -> None:
        self._queue: list[str] = []
        self._visited: dict[str, bool] = {}
        self._sizes: dict[str, int] = {}
        self._hand = 0
        self._pending_access: dict[str, PolicyAccessEvent] = {}
        self._pending_projection: _SIEVEProjection | None = None
        self.last_scan_steps = 0

    @property
    def policy_config(self) -> Mapping[str, bool | str]:
        """Immutable adapter identity/configuration for replay manifests."""

        return MappingProxyType({"mode": "full_exact_and_window_local_bounded"})

    def on_access(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        if content_id in self._visited:
            # SIEVE's access rule is intentionally immediate: a hit sets its
            # reference bit but does not change FIFO order.
            self._visited[content_id] = True
            return
        self._pending_access[content_id] = event

    @staticmethod
    def _normalize_hand(queue: list[str], hand: int) -> int:
        return 0 if not queue else hand % len(queue)

    def _project_full(
        self,
        context: EvictionContext,
    ) -> tuple[_SIEVEProjection, dict[str, int | None]]:
        """Project exact global SIEVE state without committing it."""

        queue = list(self._queue)
        visited = dict(self._visited)
        sizes = dict(self._sizes)
        hand = self._normalize_hand(queue, self._hand)
        candidate_by_id = {
            candidate.logical_content_id: candidate for candidate in context.candidates
        }
        eligible = set(candidate_by_id)
        selected: list[str] = []
        released = 0
        scan_steps = 0
        scan_rank: dict[str, int | None] = {
            candidate.logical_content_id: None for candidate in context.candidates
        }

        # Every resident can have its bit cleared once and can then be removed
        # once.  A full candidate window must contain the complete policy
        # resident state; a mismatch is safer as a replay failure than silently
        # turning this into bounded semantics.
        limit = max(1, len(queue) * 2)
        while released < context.required_free_bytes and queue:
            if scan_steps >= limit:
                raise ReplayError("SIEVE full scan could not satisfy the resident set")
            hand = self._normalize_hand(queue, hand)
            content_id = queue[hand]
            if content_id not in eligible:
                raise ReplayError("SIEVE full candidate window misses policy resident")
            scan_steps += 1
            if visited.get(content_id, False):
                visited[content_id] = False
                hand = self._normalize_hand(queue, hand + 1)
                continue
            scan_rank[content_id] = scan_steps
            selected.append(content_id)
            released += candidate_by_id[content_id].logical_bytes
            queue.pop(hand)
            visited.pop(content_id, None)
            sizes.pop(content_id, None)
            hand = self._normalize_hand(queue, hand)

        if released < context.required_free_bytes:
            raise ReplayError("SIEVE candidates cannot release the required bytes")
        self.last_scan_steps = scan_steps
        return (
            _SIEVEProjection(
                selected=tuple(selected),
                bounded=False,
                queue=tuple(queue),
                visited=visited,
                sizes=sizes,
                hand=hand,
            ),
            scan_rank,
        )

    def _project_bounded(
        self,
        context: EvictionContext,
    ) -> tuple[_SIEVEProjection, dict[str, int | None]]:
        """Project only the supplied candidate window.

        Deliberately do not iterate ``self._queue`` here.  The replay engine
        may have hidden residents after the safe candidate window, and even
        reading across them to advance the global SIEVE hand would create an
        unobservable, non-deployable decision dependency.
        """

        candidate_by_id = {
            candidate.logical_content_id: candidate for candidate in context.candidates
        }
        window_ids = tuple(candidate_by_id)
        visited_updates: dict[str, bool] = {}
        selected: list[str] = []
        released = 0
        scan_steps = 0
        scan_rank: dict[str, int | None] = {content_id: None for content_id in window_ids}

        # One window pass clears visible reference bits; the second chooses the
        # now-unvisited visible candidates.  Nothing outside ``window_ids`` is
        # inspected or changed.
        for content_id in window_ids:
            scan_steps += 1
            if self._visited.get(content_id, False):
                visited_updates[content_id] = False
                continue
            scan_rank[content_id] = scan_steps
            selected.append(content_id)
            released += candidate_by_id[content_id].logical_bytes
            if released >= context.required_free_bytes:
                break
        if released < context.required_free_bytes:
            for content_id in window_ids:
                if content_id in selected or content_id not in visited_updates:
                    continue
                scan_steps += 1
                scan_rank[content_id] = scan_steps
                selected.append(content_id)
                released += candidate_by_id[content_id].logical_bytes
                if released >= context.required_free_bytes:
                    break

        if released < context.required_free_bytes:
            raise ReplayError("SIEVE bounded candidates cannot release the required bytes")
        self.last_scan_steps = scan_steps
        return (
            _SIEVEProjection(
                selected=tuple(selected),
                bounded=True,
                visited_updates=visited_updates,
            ),
            scan_rank,
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        if context.candidate_window_truncated:
            projection, scan_rank = self._project_bounded(context)
            state = {
                "mode": "candidate_window_bounded",
                "selected": list(projection.selected),
                "visited_updates": [
                    [content_id, value]
                    for content_id, value in (projection.visited_updates or {}).items()
                ],
            }
            reason = "sieve_first_unvisited_candidate_window_bounded"
        else:
            projection, scan_rank = self._project_full(context)
            assert projection.queue is not None
            assert projection.sizes is not None
            assert projection.visited is not None
            assert projection.hand is not None
            state = {
                "hand": projection.hand,
                "mode": "full_resident_exact",
                "queue": [
                    [content_id, projection.sizes[content_id]]
                    for content_id in projection.queue
                ],
                "visited": [
                    [content_id, bool(projection.visited.get(content_id, False))]
                    for content_id in projection.queue
                ],
            }
            reason = "sieve_first_unvisited"
        self._pending_projection = projection
        return VictimDecision(
            projection.selected,
            candidate_scores=scan_rank,
            reason=reason,
            policy_state_digest=_state_digest(state),
        )

    def _remove_actual_victims(self, content_ids: tuple[str, ...]) -> None:
        victims = set(content_ids)
        if not victims:
            return
        original_hand_id = (
            self._queue[self._hand % len(self._queue)] if self._queue else None
        )
        self._queue = [content_id for content_id in self._queue if content_id not in victims]
        for content_id in victims:
            self._visited.pop(content_id, None)
            self._sizes.pop(content_id, None)
        if not self._queue:
            self._hand = 0
        elif original_hand_id in self._queue:
            self._hand = self._queue.index(original_hand_id)
        else:
            self._hand %= len(self._queue)

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            # Failed feedback has no resident transition.  Clear all transient
            # state so a failed miss/eviction cannot be replayed later.
            self._pending_projection = None
            self._pending_access.clear()
            return
        if feedback.action == "evict":
            projection = self._pending_projection
            exact_projection = (
                projection is not None
                and feedback.fallback_reason is None
                and feedback.logical_content_ids == projection.selected
            )
            if exact_projection and not projection.bounded:
                assert projection.queue is not None
                assert projection.visited is not None
                assert projection.sizes is not None
                assert projection.hand is not None
                self._queue = list(projection.queue)
                self._visited = dict(projection.visited)
                self._sizes = dict(projection.sizes)
                self._hand = projection.hand
            else:
                self._remove_actual_victims(feedback.logical_content_ids)
                if exact_projection:
                    # A bounded projection may only commit the visible bit
                    # clears.  The global hand remains unchanged.
                    for content_id, visited in (projection.visited_updates or {}).items():
                        if content_id in self._visited:
                            self._visited[content_id] = visited
            self._pending_projection = None
            return
        if feedback.action != "miss_insert":
            return
        for content_id in feedback.logical_content_ids:
            event = self._pending_access.pop(content_id, None)
            if event is None or content_id in self._visited:
                continue
            self._queue.append(content_id)
            self._visited[content_id] = False
            self._sizes[content_id] = event.logical_bytes
        self._hand = self._normalize_hand(self._queue, self._hand)


@dataclass(frozen=True)
class _ARCEvictionProjection:
    """The selection-time ARC transition awaiting successful feedback."""

    event_seq: int
    selected: tuple[str, ...]
    incoming_id: str | None
    inferred_capacity_bytes: int | None
    projected_p_bytes: int


class ByteAwareARCPolicy:
    """A deterministic byte-capacity ARC adaptation for logical KV blocks.

    T1/T2 contain resident IDs in LRU-to-MRU order.  B1/B2 retain only ghost
    metadata.  State changes caused by an eviction, hit, or insertion are
    committed only by that action's successful feedback.
    """

    policy_id = "arc-byte-aware.v1"
    is_oracle_policy = False
    fail_closed = False

    def __init__(self) -> None:
        self._t1: OrderedDict[str, int] = OrderedDict()
        self._t2: OrderedDict[str, int] = OrderedDict()
        self._b1: OrderedDict[str, int] = OrderedDict()
        self._b2: OrderedDict[str, int] = OrderedDict()
        self._p_bytes = 0
        self._capacity_bytes: int | None = None
        self._pending_access: OrderedDict[str, PolicyAccessEvent] = OrderedDict()
        self._pending_ghost_hit: dict[str, str] = {}
        self._pending_projection: _ARCEvictionProjection | None = None
        self._pending_insert_projection: dict[str, _ARCEvictionProjection] = {}

    @property
    def policy_config(self) -> Mapping[str, bool | str]:
        """Immutable adapter identity/configuration for replay manifests."""

        return MappingProxyType({"capacity_unit": "logical_bytes"})

    @staticmethod
    def _bytes(values: Mapping[str, int]) -> int:
        return sum(values.values())

    @staticmethod
    def _move_to_mru(values: OrderedDict[str, int], content_id: str) -> None:
        values.move_to_end(content_id)

    def on_access(self, event: PolicyAccessEvent) -> None:
        """Record an observed access without committing ARC list state."""

        content_id = event.logical_content_id
        self._pending_access.pop(content_id, None)
        self._pending_access[content_id] = event
        if content_id in self._t1 or content_id in self._t2:
            return
        if content_id in self._b1:
            self._pending_ghost_hit[content_id] = "b1"
        elif content_id in self._b2:
            self._pending_ghost_hit[content_id] = "b2"

    @staticmethod
    def _preferred_list(
        t1: Mapping[str, int],
        *,
        p_bytes: int,
        incoming_from_b2: bool,
    ) -> str:
        t1_bytes = sum(t1.values())
        if t1 and (t1_bytes > p_bytes or (incoming_from_b2 and t1_bytes == p_bytes)):
            return "t1"
        return "t2"

    @staticmethod
    def _first_eligible(values: Mapping[str, int], eligible: set[str]) -> str | None:
        return next((content_id for content_id in values if content_id in eligible), None)

    def _latest_pending_miss(self) -> tuple[str | None, PolicyAccessEvent | None]:
        for content_id in reversed(self._pending_access):
            if content_id not in self._t1 and content_id not in self._t2:
                return content_id, self._pending_access[content_id]
        return None, None

    def _project_p_bytes(
        self,
        *,
        incoming_id: str | None,
        incoming: PolicyAccessEvent | None,
        capacity_bytes: int | None,
    ) -> int:
        if incoming_id is None or incoming is None:
            return self._p_bytes
        ghost = self._pending_ghost_hit.get(incoming_id)
        if ghost is None:
            return self._p_bytes
        b1_bytes = max(1, self._bytes(self._b1))
        b2_bytes = max(1, self._bytes(self._b2))
        if ghost == "b1":
            delta = max(incoming.logical_bytes, incoming.logical_bytes * b2_bytes // b1_bytes)
            upper = capacity_bytes if capacity_bytes is not None else self._p_bytes + delta
            return min(upper, self._p_bytes + delta)
        delta = max(incoming.logical_bytes, incoming.logical_bytes * b1_bytes // b2_bytes)
        return max(0, self._p_bytes - delta)

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        candidate_by_id = {
            candidate.logical_content_id: candidate for candidate in context.candidates
        }
        eligible = set(candidate_by_id)
        incoming_id, incoming = self._latest_pending_miss()
        resident_bytes = self._bytes(self._t1) + self._bytes(self._t2)
        inferred_capacity = self._capacity_bytes
        if incoming is not None:
            candidate_capacity = resident_bytes + incoming.logical_bytes - context.required_free_bytes
            if candidate_capacity > 0:
                inferred_capacity = candidate_capacity
        projected_p = self._project_p_bytes(
            incoming_id=incoming_id,
            incoming=incoming,
            capacity_bytes=inferred_capacity,
        )

        t1 = OrderedDict(self._t1)
        t2 = OrderedDict(self._t2)
        selected: list[str] = []
        ranks: dict[str, int | None] = {
            candidate.logical_content_id: None for candidate in context.candidates
        }
        released = 0
        rank = 0
        preferred_first: str | None = None
        selected_from: list[str] = []
        incoming_from_b2 = (
            incoming_id is not None and self._pending_ghost_hit.get(incoming_id) == "b2"
        )
        while released < context.required_free_bytes:
            preferred = self._preferred_list(
                t1,
                p_bytes=projected_p,
                incoming_from_b2=incoming_from_b2,
            )
            if preferred_first is None:
                preferred_first = preferred
            primary = t1 if preferred == "t1" else t2
            secondary = t2 if preferred == "t1" else t1
            content_id = self._first_eligible(primary, eligible)
            selected_list = preferred
            if content_id is None:
                content_id = self._first_eligible(secondary, eligible)
                selected_list = "t2" if preferred == "t1" else "t1"
            if content_id is None:
                raise ReplayError("ARC candidates cannot release the required bytes")
            rank += 1
            ranks[content_id] = rank
            selected.append(content_id)
            selected_from.append(selected_list)
            released += candidate_by_id[content_id].logical_bytes
            eligible.remove(content_id)
            t1.pop(content_id, None)
            t2.pop(content_id, None)

        projection = _ARCEvictionProjection(
            event_seq=context.event_seq,
            selected=tuple(selected),
            incoming_id=incoming_id,
            inferred_capacity_bytes=inferred_capacity,
            projected_p_bytes=projected_p,
        )
        self._pending_projection = projection
        used_secondary = bool(
            preferred_first is not None and selected_from and selected_from[0] != preferred_first
        )
        reason = f"arc_byte_aware_{preferred_first or 'candidate'}"
        if used_secondary:
            reason += "_candidate_window_fallback"
        if context.candidate_window_truncated:
            reason += "_bounded"
        state = {
            "b1": [list(item) for item in self._b1.items()],
            "b2": [list(item) for item in self._b2.items()],
            "capacity_bytes": inferred_capacity,
            "p_bytes": projected_p,
            "selected": selected,
            "t1": [list(item) for item in t1.items()],
            "t2": [list(item) for item in t2.items()],
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=ranks,
            reason=reason,
            policy_state_digest=_state_digest(state),
        )

    def _trim_ghosts(self) -> None:
        if self._capacity_bytes is None:
            return
        while self._bytes(self._b1) + self._bytes(self._b2) > self._capacity_bytes:
            if self._b2 and (not self._b1 or self._bytes(self._b2) > self._p_bytes):
                self._b2.popitem(last=False)
            elif self._b1:
                self._b1.popitem(last=False)
            else:
                break

    def _apply_actual_evictions(self, content_ids: tuple[str, ...]) -> None:
        for content_id in content_ids:
            if content_id in self._t1:
                self._b1[content_id] = self._t1.pop(content_id)
            elif content_id in self._t2:
                self._b2[content_id] = self._t2.pop(content_id)

    def _clear_pending(self) -> None:
        self._pending_access.clear()
        self._pending_ghost_hit.clear()
        self._pending_projection = None
        self._pending_insert_projection.clear()

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            # A failed action must not leave an access, ghost adaptation, or
            # selection transition available for a later unrelated feedback.
            self._clear_pending()
            return
        if feedback.action == "hit":
            for content_id in feedback.logical_content_ids:
                self._pending_access.pop(content_id, None)
                self._pending_ghost_hit.pop(content_id, None)
                if content_id in self._t1:
                    size = self._t1.pop(content_id)
                    self._t2[content_id] = size
                elif content_id in self._t2:
                    self._move_to_mru(self._t2, content_id)
            return
        if feedback.action == "evict":
            projection = self._pending_projection
            exact_projection = (
                projection is not None
                and feedback.fallback_reason is None
                and feedback.logical_content_ids == projection.selected
            )
            if exact_projection and projection.inferred_capacity_bytes is not None:
                self._capacity_bytes = projection.inferred_capacity_bytes
            self._apply_actual_evictions(feedback.logical_content_ids)
            self._trim_ghosts()
            if exact_projection and projection.incoming_id is not None:
                self._pending_insert_projection[projection.incoming_id] = projection
            self._pending_projection = None
            return
        if feedback.action != "miss_insert":
            return
        for content_id in feedback.logical_content_ids:
            event = self._pending_access.pop(content_id, None)
            projection = self._pending_insert_projection.pop(content_id, None)
            if event is None:
                continue
            # A ghost recall can succeed while spare capacity means no eviction
            # was needed.  Its adaptive target still commits only now.
            standalone_projected_p = (
                self._project_p_bytes(
                    incoming_id=content_id,
                    incoming=event,
                    capacity_bytes=self._capacity_bytes,
                )
                if projection is None
                else None
            )
            ghost = self._pending_ghost_hit.pop(content_id, None)
            if projection is not None:
                if projection.inferred_capacity_bytes is not None:
                    self._capacity_bytes = projection.inferred_capacity_bytes
                self._p_bytes = projection.projected_p_bytes
            elif ghost is not None:
                assert standalone_projected_p is not None
                self._p_bytes = standalone_projected_p
            self._b1.pop(content_id, None)
            self._b2.pop(content_id, None)
            if ghost is None:
                self._t1[content_id] = event.logical_bytes
            else:
                self._t2[content_id] = event.logical_bytes
        self._trim_ghosts()


class ARCLRUWindowPolicy:
    """ARC-history target applied only inside the replay-provided LRU window.

    The bounded hot path performs one classification pass over
    ``EvictionContext.candidates`` and then consumes two window-local T1/T2
    partitions.  It never iterates, copies, or serializes a resident or ghost
    object outside that window.  Full mode remains an explicit diagnostic ARC
    projection and is not the deployable complexity claim.
    """

    policy_id = "arc-lru-window.v2"
    is_oracle_policy = False
    fail_closed = False
    _LIST_NAMES = ("t1", "t2", "b1", "b2")

    def __init__(self) -> None:
        self._t1: OrderedDict[str, int] = OrderedDict()
        self._t2: OrderedDict[str, int] = OrderedDict()
        self._b1: OrderedDict[str, int] = OrderedDict()
        self._b2: OrderedDict[str, int] = OrderedDict()
        self._list_bytes = {name: 0 for name in self._LIST_NAMES}
        self._list_fingerprints = {name: 0 for name in self._LIST_NAMES}
        self._p_bytes = 0
        self._capacity_bytes: int | None = None
        self._pending_access: OrderedDict[str, PolicyAccessEvent] = OrderedDict()
        self._pending_ghost_hit: dict[str, str] = {}
        self._pending_projection: _ARCEvictionProjection | None = None
        self._pending_insert_projection: dict[str, _ARCEvictionProjection] = {}
        self._fallback_insert_events: dict[str, int] = {}
        self.last_scan_steps = 0

    @property
    def policy_config(self) -> Mapping[str, bool | str]:
        """Immutable semantic identity recorded in every run manifest."""

        return MappingProxyType(
            {
                "bounded_mode": "arc_target_lru_window",
                "capacity_unit": "logical_bytes",
                "full_mode": "byte_arc_global_diagnostic",
                "transaction": "feedback_commit_v2",
            }
        )

    def _values(self, name: str) -> OrderedDict[str, int]:
        values = getattr(self, f"_{name}")
        assert isinstance(values, OrderedDict)
        return values

    @staticmethod
    def _entry_fingerprint(name: str, content_id: str, logical_bytes: int) -> int:
        return int(sha256_json(["arc-lru-window.v2", name, content_id, logical_bytes]), 16)

    def _add(self, name: str, content_id: str, logical_bytes: int) -> None:
        values = self._values(name)
        if content_id in values:
            raise ReplayError(f"ARC v2 duplicate {name} entry: {content_id}")
        values[content_id] = logical_bytes
        self._list_bytes[name] += logical_bytes
        self._list_fingerprints[name] ^= self._entry_fingerprint(
            name, content_id, logical_bytes
        )

    def _pop(self, name: str, content_id: str) -> int | None:
        values = self._values(name)
        logical_bytes = values.pop(content_id, None)
        if logical_bytes is None:
            return None
        self._list_bytes[name] -= logical_bytes
        self._list_fingerprints[name] ^= self._entry_fingerprint(
            name, content_id, logical_bytes
        )
        return logical_bytes

    def _pop_oldest(self, name: str) -> tuple[str, int] | None:
        values = self._values(name)
        if not values:
            return None
        content_id = next(iter(values))
        logical_bytes = self._pop(name, content_id)
        assert logical_bytes is not None
        return content_id, logical_bytes

    def _move_to_mru(self, name: str, content_id: str) -> None:
        values = self._values(name)
        if content_id not in values:
            return
        values.move_to_end(content_id)

    def _summary(self, name: str) -> Mapping[str, int | str | None]:
        values = self._values(name)
        return {
            "bytes": self._list_bytes[name],
            "count": len(values),
            "fingerprint_xor_sha256": f"{self._list_fingerprints[name]:064x}",
            "newest_content_id": next(reversed(values), None),
            "oldest_content_id": next(iter(values), None),
        }

    def on_access(self, event: PolicyAccessEvent) -> None:
        """Stage one observed access; committed ARC state changes await feedback."""

        content_id = event.logical_content_id
        self._pending_access.pop(content_id, None)
        self._pending_access[content_id] = event
        if content_id in self._t1 or content_id in self._t2:
            return
        if content_id in self._b1:
            self._pending_ghost_hit[content_id] = "b1"
        elif content_id in self._b2:
            self._pending_ghost_hit[content_id] = "b2"

    def _latest_pending_miss(self) -> tuple[str | None, PolicyAccessEvent | None]:
        if not self._pending_access:
            return None, None
        content_id = next(reversed(self._pending_access))
        if content_id in self._t1 or content_id in self._t2:
            return None, None
        return content_id, self._pending_access[content_id]

    def _project_p_bytes(
        self,
        *,
        incoming_id: str | None,
        incoming: PolicyAccessEvent | None,
        capacity_bytes: int,
    ) -> int:
        if incoming_id is None or incoming is None:
            return self._p_bytes
        ghost = self._pending_ghost_hit.get(incoming_id)
        if ghost is None:
            return self._p_bytes
        b1_bytes = max(1, self._list_bytes["b1"])
        b2_bytes = max(1, self._list_bytes["b2"])
        if ghost == "b1":
            delta = max(
                incoming.logical_bytes,
                incoming.logical_bytes * b2_bytes // b1_bytes,
            )
            return min(capacity_bytes, self._p_bytes + delta)
        delta = max(
            incoming.logical_bytes,
            incoming.logical_bytes * b1_bytes // b2_bytes,
        )
        return max(0, self._p_bytes - delta)

    @staticmethod
    def _preferred_list(
        t1_bytes: int,
        *,
        p_bytes: int,
        incoming_from_b2: bool,
    ) -> str:
        if t1_bytes > p_bytes or (
            t1_bytes > 0 and incoming_from_b2 and t1_bytes == p_bytes
        ):
            return "t1"
        return "t2"

    @staticmethod
    def _next_partition_candidate(
        partition: list[str],
        index: int,
    ) -> tuple[str | None, int]:
        if index >= len(partition):
            return None, index
        return partition[index], index + 1

    def _select_bounded(
        self,
        context: EvictionContext,
        *,
        incoming_id: str | None,
        incoming: PolicyAccessEvent | None,
        selection_p: int,
        projected_p: int,
    ) -> VictimDecision:
        candidate_by_id: dict[str, ResidentCandidate] = {}
        t1_candidates: list[str] = []
        t2_candidates: list[str] = []
        visible_t1_bytes = 0
        window_bytes = 0
        window_projection: list[list[str | int]] = []
        for candidate in context.candidates:
            content_id = candidate.logical_content_id
            if content_id in candidate_by_id:
                raise ReplayError("ARC v2 candidate window contains a duplicate ID")
            candidate_by_id[content_id] = candidate
            window_bytes += candidate.logical_bytes
            if content_id in self._t1:
                partition = "t1"
                t1_candidates.append(content_id)
                visible_t1_bytes += candidate.logical_bytes
            elif content_id in self._t2:
                partition = "t2"
                t2_candidates.append(content_id)
            else:
                raise ReplayError("ARC v2 candidate is absent from resident shadow state")
            window_projection.append([content_id, partition, candidate.logical_bytes])

        if window_bytes <= 0 or context.capacity_bytes <= 0:
            raise ReplayError("ARC v2 bounded window/capacity must be positive")
        p_window = min(
            window_bytes,
            selection_p * window_bytes // context.capacity_bytes,
        )
        selected: list[str] = []
        selected_from: list[str] = []
        ranks: dict[str, int | None] = {
            content_id: None for content_id in candidate_by_id
        }
        released = 0
        rank = 0
        t1_index = 0
        t2_index = 0
        preferred_first: str | None = None
        remaining_t1_bytes = visible_t1_bytes
        while released < context.required_free_bytes:
            preferred = self._preferred_list(
                remaining_t1_bytes,
                p_bytes=p_window,
                incoming_from_b2=False,
            )
            if preferred_first is None:
                preferred_first = preferred
            if preferred == "t1":
                content_id, t1_index = self._next_partition_candidate(
                    t1_candidates, t1_index
                )
                selected_partition = "t1"
                if content_id is None:
                    content_id, t2_index = self._next_partition_candidate(
                        t2_candidates, t2_index
                    )
                    selected_partition = "t2"
            else:
                content_id, t2_index = self._next_partition_candidate(
                    t2_candidates, t2_index
                )
                selected_partition = "t2"
                if content_id is None:
                    content_id, t1_index = self._next_partition_candidate(
                        t1_candidates, t1_index
                    )
                    selected_partition = "t1"
            if content_id is None:
                raise ReplayError("ARC v2 candidates cannot release the required bytes")
            candidate = candidate_by_id[content_id]
            if selected_partition == "t1":
                remaining_t1_bytes -= candidate.logical_bytes
            rank += 1
            ranks[content_id] = rank
            selected.append(content_id)
            selected_from.append(selected_partition)
            released += candidate.logical_bytes

        self.last_scan_steps = len(context.candidates) + len(selected)
        projection = _ARCEvictionProjection(
            event_seq=context.event_seq,
            selected=tuple(selected),
            incoming_id=incoming_id,
            inferred_capacity_bytes=context.capacity_bytes,
            projected_p_bytes=projected_p,
        )
        self._pending_projection = projection
        switched_partition = bool(
            preferred_first is not None
            and selected_from
            and selected_from[0] != preferred_first
        )
        reason = f"arc_lru_window_v2_{preferred_first or 'candidate'}"
        if switched_partition:
            reason += "_visible_partition_switch"
        state = {
            "capacity_bytes": context.capacity_bytes,
            "mode": "arc_target_lru_window",
            "p_bytes": selection_p,
            "p_window_bytes": p_window,
            "selected": selected,
            "window": window_projection,
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=ranks,
            reason=reason,
            policy_state_digest=_state_digest(state),
        )

    def _select_full(
        self,
        context: EvictionContext,
        *,
        incoming_id: str | None,
        incoming: PolicyAccessEvent | None,
        projected_p: int,
    ) -> VictimDecision:
        candidate_by_id = {
            candidate.logical_content_id: candidate for candidate in context.candidates
        }
        eligible = set(candidate_by_id)
        t1 = OrderedDict(self._t1)
        t2 = OrderedDict(self._t2)
        selected: list[str] = []
        selected_from: list[str] = []
        ranks: dict[str, int | None] = {
            content_id: None for content_id in candidate_by_id
        }
        released = 0
        rank = 0
        preferred_first: str | None = None
        remaining_t1_bytes = self._list_bytes["t1"]
        incoming_from_b2 = (
            incoming_id is not None and self._pending_ghost_hit.get(incoming_id) == "b2"
        )
        while released < context.required_free_bytes:
            preferred = self._preferred_list(
                remaining_t1_bytes,
                p_bytes=projected_p,
                incoming_from_b2=incoming_from_b2,
            )
            if preferred_first is None:
                preferred_first = preferred
            primary = t1 if preferred == "t1" else t2
            secondary = t2 if preferred == "t1" else t1
            content_id = next((value for value in primary if value in eligible), None)
            selected_partition = preferred
            if content_id is None:
                content_id = next(
                    (value for value in secondary if value in eligible), None
                )
                selected_partition = "t2" if preferred == "t1" else "t1"
            if content_id is None:
                raise ReplayError("ARC v2 full candidates cannot release required bytes")
            rank += 1
            ranks[content_id] = rank
            selected.append(content_id)
            selected_from.append(selected_partition)
            released += candidate_by_id[content_id].logical_bytes
            if selected_partition == "t1":
                remaining_t1_bytes -= candidate_by_id[content_id].logical_bytes
            eligible.remove(content_id)
            t1.pop(content_id, None)
            t2.pop(content_id, None)

        self.last_scan_steps = len(self._t1) + len(self._t2)
        projection = _ARCEvictionProjection(
            event_seq=context.event_seq,
            selected=tuple(selected),
            incoming_id=incoming_id,
            inferred_capacity_bytes=context.capacity_bytes,
            projected_p_bytes=projected_p,
        )
        self._pending_projection = projection
        switched_partition = bool(
            preferred_first is not None
            and selected_from
            and selected_from[0] != preferred_first
        )
        reason = f"arc_lru_window_v2_full_{preferred_first or 'candidate'}"
        if switched_partition:
            reason += "_partition_switch"
        state = {
            "b1": [list(item) for item in self._b1.items()],
            "b2": [list(item) for item in self._b2.items()],
            "capacity_bytes": context.capacity_bytes,
            "mode": "byte_arc_global_diagnostic",
            "p_bytes": projected_p,
            "selected": selected,
            "t1": [list(item) for item in t1.items()],
            "t2": [list(item) for item in t2.items()],
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=ranks,
            reason=reason,
            policy_state_digest=_state_digest(state),
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        if context.replay_mode not in {FULL_RESIDENT, PRODUCTION_BOUNDED}:
            raise ReplayError(f"unsupported ARC v2 replay mode: {context.replay_mode}")
        incoming_id, incoming = self._latest_pending_miss()
        projected_p = self._project_p_bytes(
            incoming_id=incoming_id,
            incoming=incoming,
            capacity_bytes=context.capacity_bytes,
        )
        if context.replay_mode == PRODUCTION_BOUNDED:
            return self._select_bounded(
                context,
                incoming_id=incoming_id,
                incoming=incoming,
                selection_p=self._p_bytes,
                projected_p=projected_p,
            )
        return self._select_full(
            context,
            incoming_id=incoming_id,
            incoming=incoming,
            projected_p=projected_p,
        )

    def _trim_ghosts(self) -> None:
        if self._capacity_bytes is None:
            return
        while (
            self._list_bytes["b1"] + self._list_bytes["b2"]
            > self._capacity_bytes
        ):
            if self._b2 and (
                not self._b1 or self._list_bytes["b2"] > self._p_bytes
            ):
                self._pop_oldest("b2")
            elif self._b1:
                self._pop_oldest("b1")
            else:
                break

    def _apply_actual_evictions(
        self,
        content_ids: tuple[str, ...],
        *,
        learn_ghosts: bool,
    ) -> None:
        for content_id in content_ids:
            logical_bytes = self._pop("t1", content_id)
            ghost_name = "b1"
            if logical_bytes is None:
                logical_bytes = self._pop("t2", content_id)
                ghost_name = "b2"
            if logical_bytes is not None and learn_ghosts:
                self._add(ghost_name, content_id, logical_bytes)

    def _pending_miss_for_event(
        self, event_seq: int
    ) -> tuple[str | None, PolicyAccessEvent | None]:
        for content_id in reversed(self._pending_access):
            event = self._pending_access[content_id]
            if event.event_seq != event_seq:
                continue
            if content_id not in self._t1 and content_id not in self._t2:
                return content_id, event
        return None, None

    def _clear_pending_event(self, event_seq: int) -> None:
        for content_id, event in tuple(self._pending_access.items()):
            if event.event_seq != event_seq:
                continue
            self._pending_access.pop(content_id, None)
            self._pending_ghost_hit.pop(content_id, None)
            projection = self._pending_insert_projection.get(content_id)
            if projection is not None and projection.event_seq == event_seq:
                self._pending_insert_projection.pop(content_id, None)
            if self._fallback_insert_events.get(content_id) == event_seq:
                self._fallback_insert_events.pop(content_id, None)
        if (
            self._pending_projection is not None
            and self._pending_projection.event_seq == event_seq
        ):
            self._pending_projection = None

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            self._clear_pending_event(feedback.event_seq)
            return
        if feedback.action == "hit":
            for content_id in feedback.logical_content_ids:
                event = self._pending_access.get(content_id)
                if event is None or event.event_seq != feedback.event_seq:
                    continue
                self._pending_access.pop(content_id, None)
                self._pending_ghost_hit.pop(content_id, None)
                logical_bytes = self._pop("t1", content_id)
                if logical_bytes is not None:
                    self._add("t2", content_id, logical_bytes)
                elif content_id in self._t2:
                    self._move_to_mru("t2", content_id)
            return
        if feedback.action == "evict":
            projection = self._pending_projection
            exact_projection = (
                projection is not None
                and projection.event_seq == feedback.event_seq
                and feedback.fallback_reason is None
                and feedback.logical_content_ids == projection.selected
            )
            incoming_id, _ = self._pending_miss_for_event(feedback.event_seq)
            fallback_projection = (
                feedback.fallback_reason is not None and incoming_id is not None
            )
            if not exact_projection and not fallback_projection:
                return
            self._apply_actual_evictions(
                feedback.logical_content_ids,
                learn_ghosts=exact_projection,
            )
            if exact_projection:
                assert projection is not None
                if projection.inferred_capacity_bytes is not None:
                    self._capacity_bytes = projection.inferred_capacity_bytes
                if projection.incoming_id is not None:
                    self._pending_insert_projection[projection.incoming_id] = projection
            else:
                assert incoming_id is not None
                self._pending_ghost_hit.pop(incoming_id, None)
                self._fallback_insert_events[incoming_id] = feedback.event_seq
            if projection is not None and projection.event_seq == feedback.event_seq:
                self._pending_projection = None
            self._trim_ghosts()
            return
        if feedback.action != "miss_insert":
            return
        for content_id in feedback.logical_content_ids:
            event = self._pending_access.get(content_id)
            if event is None or event.event_seq != feedback.event_seq:
                continue
            projection = self._pending_insert_projection.get(content_id)
            if projection is not None and projection.event_seq != feedback.event_seq:
                continue
            fallback_event = self._fallback_insert_events.get(content_id)
            if fallback_event is not None and fallback_event != feedback.event_seq:
                continue
            self._pending_access.pop(content_id, None)
            if projection is not None:
                self._pending_insert_projection.pop(content_id, None)
            fallback_insert = fallback_event == feedback.event_seq
            if fallback_insert:
                self._fallback_insert_events.pop(content_id, None)
            standalone_projected_p = (
                self._project_p_bytes(
                    incoming_id=content_id,
                    incoming=event,
                    capacity_bytes=self._capacity_bytes,
                )
                if projection is None
                and not fallback_insert
                and self._capacity_bytes is not None
                else None
            )
            ghost = None if fallback_insert else self._pending_ghost_hit.pop(content_id, None)
            if fallback_insert:
                self._pending_ghost_hit.pop(content_id, None)
            if projection is not None:
                if projection.inferred_capacity_bytes is not None:
                    self._capacity_bytes = projection.inferred_capacity_bytes
                self._p_bytes = projection.projected_p_bytes
            elif ghost is not None and standalone_projected_p is not None:
                self._p_bytes = standalone_projected_p
            self._pop("b1", content_id)
            self._pop("b2", content_id)
            if ghost is None:
                self._add("t1", content_id, event.logical_bytes)
            else:
                self._add("t2", content_id, event.logical_bytes)
        self._trim_ghosts()


class ValueDensityPolicy:
    """Deterministic LHD-inspired value density without future labels."""

    policy_id = "lhd-inspired-value-density.v2"
    is_oracle_policy = False
    fail_closed = False

    def __init__(
        self,
        cost_profile: Mapping[str, Any] | None = None,
        *,
        expected_model: str | None = None,
        max_history: int = 65_536,
        frequency_decay_power: float = 3.0,
    ) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        if frequency_decay_power <= 0:
            raise ValueError("frequency_decay_power must be positive")
        self._max_history = int(max_history)
        self._frequency_decay_power = float(frequency_decay_power)
        self._history: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._history_fingerprint = 0
        self._cost_profile: dict[str, Any] | None = None
        self._cost_profile_sha256: str | None = None
        self._recompute_p50_us: float | None = None
        if cost_profile is not None:
            validate_cost_profile(cost_profile)
            normalized = {
                "schema_version": cost_profile["schema_version"],
                "identity": dict(cost_profile["identity"]),
                "actions": {
                    action: dict(summary) for action, summary in cost_profile["actions"].items()
                },
            }
            model = str(normalized["identity"]["model"])
            if expected_model is not None and model != expected_model:
                raise ReplayError("value-density cost profile model does not match access geometry")
            self._cost_profile = normalized
            self._cost_profile_sha256 = sha256_json(normalized)
            value = normalized["actions"]["recompute"]["p50_us"]
            self._recompute_p50_us = None if value is None else float(value)

    @property
    def policy_config(self) -> Mapping[str, bool | float | int | str | None]:
        """Immutable value-density configuration for run identity manifests."""

        return MappingProxyType(
            {
                "cost_available": self._recompute_p50_us is not None,
                "cost_profile_sha256": self._cost_profile_sha256,
                "frequency_decay_power": self._frequency_decay_power,
                "max_history": self._max_history,
                "policy_version": "v2",
            }
        )

    @staticmethod
    def _history_entry_fingerprint(content_id: str, count: int, last_event_seq: int) -> int:
        return int(sha256_json([content_id, count, last_event_seq]), 16)

    def on_access(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        previous = self._history.pop(content_id, None)
        if previous is None:
            count = 0
        else:
            count, last_event_seq = previous
            self._history_fingerprint ^= self._history_entry_fingerprint(
                content_id, count, last_event_seq
            )
        current = (count + 1, event.event_seq)
        self._history[content_id] = current
        self._history_fingerprint ^= self._history_entry_fingerprint(
            content_id, current[0], current[1]
        )
        while len(self._history) > self._max_history:
            evicted_id, (evicted_count, evicted_last) = self._history.popitem(last=False)
            self._history_fingerprint ^= self._history_entry_fingerprint(
                evicted_id, evicted_count, evicted_last
            )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        del feedback

    def _decayed_frequency(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
    ) -> float:
        count, last_event_seq = self._history.get(
            candidate.logical_content_id,
            (candidate.access_count, candidate.last_access_event_seq),
        )
        age = max(0, event_seq - last_event_seq)
        return float(count) / ((age + 1.0) ** self._frequency_decay_power)

    def _score(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
        decayed_frequency: float,
        last_access_event_seq: int,
    ) -> float | None:
        if self._recompute_p50_us is None:
            return None
        age = max(1, event_seq - last_access_event_seq)
        reuse_probability = decayed_frequency / (decayed_frequency + 1.0)
        return reuse_probability * self._recompute_p50_us / (candidate.logical_bytes * float(age))

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        observed_history = {
            candidate.logical_content_id: self._history.get(
                candidate.logical_content_id,
                (candidate.access_count, candidate.last_access_event_seq),
            )
            for candidate in context.candidates
        }
        decayed_frequencies = {
            candidate.logical_content_id: float(
                observed_history[candidate.logical_content_id][0]
            )
            / (
                (float(max(0, context.event_seq - observed_history[candidate.logical_content_id][1])) + 1.0)
                ** self._frequency_decay_power
            )
            for candidate in context.candidates
        }
        if self._recompute_p50_us is None:
            # A missing cost must remain visible in the reason.  The exposed
            # values are the actual primary ordering key, not synthetic nulls.
            scores: dict[str, float | None] = dict(decayed_frequencies)
            ranked = sorted(
                context.candidates,
                key=lambda candidate: (
                    float(scores[candidate.logical_content_id]),
                    observed_history[candidate.logical_content_id][1],
                    candidate.logical_content_id,
                ),
            )
            reason = "value_density_cost_unavailable_decayed_frequency_recency"
        else:
            scores = {
                candidate.logical_content_id: self._score(
                    candidate,
                    event_seq=context.event_seq,
                    decayed_frequency=decayed_frequencies[candidate.logical_content_id],
                    last_access_event_seq=observed_history[candidate.logical_content_id][1],
                )
                for candidate in context.candidates
            }
            ranked = sorted(
                context.candidates,
                key=lambda candidate: (
                    float(scores[candidate.logical_content_id]),
                    observed_history[candidate.logical_content_id][1],
                    candidate.logical_content_id,
                ),
            )
            reason = "value_density_lowest_first"
        selected: list[str] = []
        released = 0
        for candidate in ranked:
            selected.append(candidate.logical_content_id)
            released += candidate.logical_bytes
            if released >= context.required_free_bytes:
                break
        if released < context.required_free_bytes:
            raise ReplayError("value-density candidates cannot release the required bytes")
        state = {
            "cost_profile_sha256": self._cost_profile_sha256,
            "frequency_decay_power": self._frequency_decay_power,
            "max_history": self._max_history,
            "history_summary": {
                "entry_count": len(self._history),
                "fingerprint_xor_sha256": f"{self._history_fingerprint:064x}",
                "oldest_content_id": next(iter(self._history), None),
                "newest_content_id": next(reversed(self._history), None),
            },
            "selected": selected,
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=scores,
            reason=reason + ("_bounded" if context.candidate_window_truncated else ""),
            policy_state_digest=_state_digest(state),
        )


@dataclass(frozen=True)
class _PrefixResident:
    token_count: int
    token_start: int
    parent_id: str | None
    requires_parent: bool


class PrefixDensityPolicy:
    """Bounded LHD-inspired prefix-density policy with no future labels.

    The frozen policy event deliberately excludes request IDs and explicit
    parent-chain edges.  Therefore this adapter learns a shadow predecessor
    only when two consecutive observed events have the same arrival offset,
    matching KV groups, and contiguous token positions.  A non-root resident
    without a presently resident learned predecessor is an orphan and receives
    eviction priority.  All resident, predecessor, and history metadata are
    bounded; losing metadata conservatively turns a candidate into an orphan.
    """

    policy_id = "lhd-inspired-prefix-density.v3"
    is_oracle_policy = False
    fail_closed = False

    def __init__(
        self,
        cost_profile: Mapping[str, Any] | None = None,
        *,
        expected_model: str | None = None,
        max_history: int = 65_536,
        alpha: float = 2.0,
    ) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        if alpha not in {1.0, 2.0, 3.0}:
            raise ValueError("alpha must be one of 1, 2, or 3")
        self._max_history = int(max_history)
        self._alpha = int(alpha)
        self._history: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._history_fingerprint = 0
        self._predecessors: OrderedDict[str, str] = OrderedDict()
        self._resident: OrderedDict[str, _PrefixResident] = OrderedDict()
        self._resident_children: dict[str, OrderedDict[str, None]] = {}
        self._spans: dict[str, int] = {}
        self._resident_fingerprint = 0
        self._pending_access: OrderedDict[str, PolicyAccessEvent] = OrderedDict()
        self._last_access: PolicyAccessEvent | None = None
        self._cost_profile_sha256: str | None = None
        self._recompute_p50_us: float | None = None
        if cost_profile is not None:
            validate_cost_profile(cost_profile)
            normalized = {
                "schema_version": cost_profile["schema_version"],
                "identity": dict(cost_profile["identity"]),
                "actions": {
                    action: dict(summary) for action, summary in cost_profile["actions"].items()
                },
            }
            model = str(normalized["identity"]["model"])
            if expected_model is not None and model != expected_model:
                raise ReplayError("prefix-density cost profile model does not match access geometry")
            self._cost_profile_sha256 = sha256_json(normalized)
            value = normalized["actions"]["recompute"]["p50_us"]
            self._recompute_p50_us = None if value is None else float(value)

    @property
    def policy_config(self) -> Mapping[str, bool | float | int | str | None]:
        """Immutable prefix-density configuration for run identity manifests."""

        return MappingProxyType(
            {
                "alpha": self._alpha,
                "cost_available": self._recompute_p50_us is not None,
                "cost_profile_sha256": self._cost_profile_sha256,
                "max_history": self._max_history,
                "policy_version": "v3",
            }
        )

    @staticmethod
    def _history_entry_fingerprint(content_id: str, count: int, last_event_seq: int) -> int:
        return int(sha256_json(["history", content_id, count, last_event_seq]), 16)

    @staticmethod
    def _resident_entry_fingerprint(
        content_id: str,
        resident: _PrefixResident,
        span_tokens: int,
    ) -> int:
        return int(
            sha256_json(
                [
                    "resident",
                    content_id,
                    resident.token_count,
                    resident.token_start,
                    resident.parent_id,
                    resident.requires_parent,
                    span_tokens,
                ]
            ),
            16,
        )

    def _record_history(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        previous = self._history.pop(content_id, None)
        if previous is None:
            count = 0
        else:
            count, last_event_seq = previous
            self._history_fingerprint ^= self._history_entry_fingerprint(
                content_id, count, last_event_seq
            )
        current = (count + 1, event.event_seq)
        self._history[content_id] = current
        self._history_fingerprint ^= self._history_entry_fingerprint(
            content_id, current[0], current[1]
        )
        while len(self._history) > self._max_history:
            evicted_id, (evicted_count, evicted_last) = self._history.popitem(last=False)
            self._history_fingerprint ^= self._history_entry_fingerprint(
                evicted_id, evicted_count, evicted_last
            )

    @staticmethod
    def _is_confirmed_predecessor(
        previous: PolicyAccessEvent | None,
        event: PolicyAccessEvent,
    ) -> bool:
        return (
            previous is not None
            and previous.event_seq + 1 == event.event_seq
            and previous.arrival_offset_us == event.arrival_offset_us
            and previous.expected_group_indices == event.expected_group_indices
            and previous.token_start + previous.token_count == event.token_start
        )

    def _learn_predecessor(self, event: PolicyAccessEvent) -> None:
        previous = self._last_access
        if not self._is_confirmed_predecessor(previous, event):
            return
        assert previous is not None
        content_id = event.logical_content_id
        parent_id = previous.logical_content_id
        existing = self._predecessors.get(content_id)
        if existing is not None and existing != parent_id:
            # The compact policy interface cannot disambiguate this observation
            # safely.  Retain the first confirmed edge rather than inventing a
            # replacement parent from an ambiguous arrival bucket.
            return
        self._predecessors.pop(content_id, None)
        self._predecessors[content_id] = parent_id
        while len(self._predecessors) > self._max_history:
            self._predecessors.popitem(last=False)

    def on_access(self, event: PolicyAccessEvent) -> None:
        self._record_history(event)
        self._learn_predecessor(event)
        self._pending_access.pop(event.logical_content_id, None)
        self._pending_access[event.logical_content_id] = event
        while len(self._pending_access) > self._max_history:
            self._pending_access.popitem(last=False)
        self._last_access = event

    def _set_span(self, content_id: str, span_tokens: int) -> None:
        resident = self._resident.get(content_id)
        if resident is None:
            return
        previous = self._spans.get(content_id)
        if previous == span_tokens:
            return
        if previous is not None:
            self._resident_fingerprint ^= self._resident_entry_fingerprint(
                content_id, resident, previous
            )
        self._spans[content_id] = span_tokens
        self._resident_fingerprint ^= self._resident_entry_fingerprint(
            content_id, resident, span_tokens
        )

    def _recompute_ancestor_spans(self, parent_id: str | None) -> None:
        """Maintain longest continuous resident descendant spans off hot path."""

        steps = 0
        while parent_id is not None and parent_id in self._resident:
            if steps >= self._max_history:
                raise ReplayError("prefix-density shadow predecessor graph exceeded bound")
            steps += 1
            children = self._resident_children.get(parent_id, {})
            descendant_span = max(
                (self._spans.get(child_id, 0) for child_id in children),
                default=0,
            )
            resident = self._resident[parent_id]
            next_span = resident.token_count + descendant_span
            previous_span = self._spans.get(parent_id)
            self._set_span(parent_id, next_span)
            if previous_span == next_span:
                break
            parent_id = resident.parent_id

    def _remove_resident_metadata(self, content_id: str) -> None:
        resident = self._resident.pop(content_id, None)
        if resident is None:
            return
        span = self._spans.pop(content_id, None)
        if span is not None:
            self._resident_fingerprint ^= self._resident_entry_fingerprint(
                content_id, resident, span
            )
        if resident.parent_id is not None:
            children = self._resident_children.get(resident.parent_id)
            if children is not None:
                children.pop(content_id, None)
                if not children:
                    self._resident_children.pop(resident.parent_id, None)
        # Descendants deliberately retain both their parent ID and the bounded
        # reverse index.  While the parent is absent they are orphans; if it is
        # reinserted, the same index restores its continuous descendant span
        # without scanning all resident metadata.
        self._recompute_ancestor_spans(resident.parent_id)

    def _insert_resident_metadata(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        if content_id in self._resident:
            self._resident.move_to_end(content_id)
            return
        parent_id = self._predecessors.get(content_id)
        resident = _PrefixResident(
            token_count=event.token_count,
            token_start=event.token_start,
            parent_id=parent_id,
            requires_parent=event.token_start > 0,
        )
        self._resident[content_id] = resident
        self._spans[content_id] = resident.token_count
        self._resident_fingerprint ^= self._resident_entry_fingerprint(
            content_id, resident, resident.token_count
        )
        if parent_id is not None:
            self._resident_children.setdefault(parent_id, OrderedDict())[content_id] = None
        if parent_id is not None and parent_id in self._resident:
            self._recompute_ancestor_spans(parent_id)
        # Existing children may have survived an interval where this parent
        # was absent.  Rebuild this node and its ancestors from the retained
        # bounded reverse index.
        if self._resident_children.get(content_id):
            self._recompute_ancestor_spans(content_id)
        while len(self._resident) > self._max_history:
            self._remove_resident_metadata(next(iter(self._resident)))

    def _candidate_history(self, candidate: ResidentCandidate) -> tuple[int, int]:
        return self._history.get(candidate.logical_content_id, (0, candidate.last_access_event_seq))

    def _is_orphan(self, candidate: ResidentCandidate) -> bool:
        resident = self._resident.get(candidate.logical_content_id)
        if resident is None:
            return True
        return resident.requires_parent and (
            resident.parent_id is None or resident.parent_id not in self._resident
        )

    def _candidate_score(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
    ) -> tuple[float, int]:
        historical_access_count, last_access_event_seq = self._candidate_history(candidate)
        event_age = max(0, event_seq - last_access_event_seq)
        span_tokens = self._spans.get(candidate.logical_content_id, candidate.token_count)
        if self._recompute_p50_us is None:
            recompute_us_per_token = 1.0
        else:
            recompute_us_per_token = self._recompute_p50_us / float(candidate.token_count)
        score = (
            float(historical_access_count)
            / ((float(event_age) + 1.0) ** self._alpha)
            * recompute_us_per_token
            * float(span_tokens)
            / float(candidate.logical_bytes)
        )
        return score, last_access_event_seq

    def _state_projection(self, selected: list[str]) -> Mapping[str, Any]:
        return {
            "alpha": self._alpha,
            "cost_profile_sha256": self._cost_profile_sha256,
            "history": {
                "entry_count": len(self._history),
                "fingerprint_xor_sha256": f"{self._history_fingerprint:064x}",
                "oldest_content_id": next(iter(self._history), None),
                "newest_content_id": next(reversed(self._history), None),
            },
            "max_history": self._max_history,
            "resident": {
                "entry_count": len(self._resident),
                "fingerprint_xor_sha256": f"{self._resident_fingerprint:064x}",
                "oldest_content_id": next(iter(self._resident), None),
                "newest_content_id": next(reversed(self._resident), None),
            },
            "selected": selected,
        }

    @staticmethod
    def _median_rank(
        ranks: list[tuple[int, float, int, str]],
    ) -> tuple[int, float, int, str]:
        """Return a deterministic median-of-medians pivot in linear time."""

        if len(ranks) <= 5:
            ordered = sorted(ranks)
            return ordered[len(ordered) // 2]
        medians = [
            sorted(ranks[index : index + 5])[len(ranks[index : index + 5]) // 2]
            for index in range(0, len(ranks), 5)
        ]
        return PrefixDensityPolicy._median_rank(medians)

    @classmethod
    def _rank_at_index(
        cls,
        scored: list[tuple[tuple[int, float, int, str], ResidentCandidate]],
        index: int,
    ) -> tuple[int, float, int, str]:
        """Select the zero-based rank without sorting the candidate window."""

        working = list(scored)
        target_index = index
        while True:
            pivot = cls._median_rank([rank for rank, _candidate in working])
            lower = [(rank, candidate) for rank, candidate in working if rank < pivot]
            equal = [(rank, candidate) for rank, candidate in working if rank == pivot]
            if target_index < len(lower):
                working = lower
                continue
            if target_index < len(lower) + len(equal):
                return pivot
            target_index -= len(lower) + len(equal)
            working = [(rank, candidate) for rank, candidate in working if rank > pivot]

    @classmethod
    def _weighted_rank_threshold(
        cls,
        scored: list[tuple[tuple[int, float, int, str], ResidentCandidate]],
        required_free_bytes: int,
    ) -> tuple[int, float, int, str]:
        """Find the inclusive lowest-rank byte threshold in O(window)."""

        working = list(scored)
        remaining_bytes = required_free_bytes
        while working:
            pivot = cls._median_rank([rank for rank, _candidate in working])
            lower = [(rank, candidate) for rank, candidate in working if rank < pivot]
            equal = [(rank, candidate) for rank, candidate in working if rank == pivot]
            lower_bytes = sum(candidate.logical_bytes for _rank, candidate in lower)
            equal_bytes = sum(candidate.logical_bytes for _rank, candidate in equal)
            if lower_bytes >= remaining_bytes:
                working = lower
                continue
            if lower_bytes + equal_bytes >= remaining_bytes:
                return pivot
            remaining_bytes -= lower_bytes + equal_bytes
            working = [(rank, candidate) for rank, candidate in working if rank > pivot]
        raise ReplayError("prefix-density candidates cannot release the required bytes")

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        """Choose lowest prefix-density victims without scanning shadow state.

        Span aggregation is maintained on feedback, so this method evaluates
        each candidate once.  Equal-size/single-victim selections use a linear
        minimum scan; all other selections use a deterministic linear-time
        weighted rank threshold rather than sorting the candidate window.
        """

        scored: list[tuple[tuple[int, float, int, str], ResidentCandidate]] = []
        scores: dict[str, float] = {}
        orphan_count = 0
        for candidate in context.candidates:
            score, last_access_event_seq = self._candidate_score(
                candidate, event_seq=context.event_seq
            )
            scores[candidate.logical_content_id] = score
            orphan = self._is_orphan(candidate)
            orphan_count += int(orphan)
            scored.append(
                (
                    (
                        0 if orphan else 1,
                        score,
                        last_access_event_seq,
                        candidate.logical_content_id,
                    ),
                    candidate,
                )
            )

        if not scored:
            raise ReplayError("prefix-density candidates cannot release the required bytes")
        candidate_sizes = {candidate.logical_bytes for _rank, candidate in scored}
        if len(candidate_sizes) == 1:
            common_size = next(iter(candidate_sizes))
            victim_count = (context.required_free_bytes + common_size - 1) // common_size
            if victim_count == 1:
                threshold, _candidate = min(scored, key=lambda item: item[0])
            else:
                threshold = self._rank_at_index(scored, victim_count - 1)
        elif all(
            candidate.logical_bytes >= context.required_free_bytes
            for _rank, candidate in scored
        ):
            threshold, _candidate = min(scored, key=lambda item: item[0])
        else:
            threshold = self._weighted_rank_threshold(scored, context.required_free_bytes)
        # Replacement applies this set atomically.  Retaining frozen candidate
        # window order avoids adding a post-selection sort to the hot path.
        selected = [
            candidate.logical_content_id
            for rank, candidate in scored
            if rank <= threshold
        ]
        released = sum(
            candidate.logical_bytes
            for rank, candidate in scored
            if rank <= threshold
        )
        if released < context.required_free_bytes:
            raise ReplayError("prefix-density candidates cannot release the required bytes")
        if self._recompute_p50_us is None:
            reason = "prefix_density_cost_unavailable_unit_cost_development"
        else:
            reason = "prefix_density_lowest_first"
        if orphan_count:
            reason += "_orphan_priority"
        if context.candidate_window_truncated:
            reason += "_bounded"
        return VictimDecision(
            tuple(selected),
            candidate_scores=scores,
            reason=reason,
            policy_state_digest=_state_digest(self._state_projection(selected)),
        )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            self._pending_access.clear()
            return
        if feedback.action == "evict":
            for content_id in feedback.logical_content_ids:
                self._remove_resident_metadata(content_id)
                self._pending_access.pop(content_id, None)
            return
        if feedback.action == "hit":
            for content_id in feedback.logical_content_ids:
                self._pending_access.pop(content_id, None)
                if content_id in self._resident:
                    self._resident.move_to_end(content_id)
            return
        if feedback.action == "miss_insert":
            for content_id in feedback.logical_content_ids:
                event = self._pending_access.pop(content_id, None)
                if event is not None:
                    self._insert_resident_metadata(event)


@dataclass(frozen=True)
class _PACEProjection:
    event_seq: int
    selected: tuple[str, ...]
    pressure: float
    episode_generation: int
    proposals: PACEExpertProposals
    selected_expert: str
    responsible_expert: Mapping[str, str | None]


class GhostPACEPolicy:
    """Pressure-adaptive continuous-prefix experts with delayed Ghost loss.

    Only past accesses, the current safe pressure snapshot, and the supplied
    candidate window are decision inputs.  Selection stages a projection;
    successful logical eviction feedback is the sole operation that creates a
    Ghost entry.  Absence of a recall is censored and never treated as reward.
    """

    policy_id = PACE_POLICY_ID
    is_oracle_policy = False
    fail_closed = False

    def __init__(
        self,
        *,
        max_history: int = 65_536,
        diagnostic: bool = False,
        diagnostic_event_seq: int | None = None,
        feedback_ledger: bool = False,
    ) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        if not isinstance(diagnostic, bool):
            raise ValueError("diagnostic must be boolean")
        if not isinstance(feedback_ledger, bool):
            raise ValueError("feedback_ledger must be boolean")
        if feedback_ledger:
            raise ValueError(
                "feedback_ledger is frozen with ghost-pace.v4 and unsupported by v12"
            )
        if diagnostic_event_seq is not None and (
            isinstance(diagnostic_event_seq, bool)
            or not isinstance(diagnostic_event_seq, int)
            or diagnostic_event_seq < 0
            or not diagnostic
        ):
            raise ValueError(
                "diagnostic_event_seq requires diagnostic mode and a "
                "nonnegative integer"
            )
        self._max_history = int(max_history)
        self._diagnostic = diagnostic
        self._diagnostic_event_seq = diagnostic_event_seq
        self._feedback_ledger = feedback_ledger
        self._learner = PressureAdaptiveExpertWeights()
        self._pressure_episodes = PACEPressureEpisodeTracker()
        self._chain_credit = PACEChainCreditLedger()
        self._selector = PACEExpertSelector()
        self._chain_anchor_recency = PACEChainAnchorRecencyTracker(
            max_entries=min(max_history, 65_536)
        )
        self._learner_state_sha256 = sha256_json(self._learner.snapshot())
        self._ghosts = PACEGhostTracker()
        self._shadows = PACEResidentShadowTracker()
        self._ghost_fingerprint = 0
        self._pending_projection: _PACEProjection | None = None
        self._pending_access_event: PolicyAccessEvent | None = None
        self._last_feedback: Mapping[str, Any] | None = None
        self._last_applied_prefix_break_feedback: Mapping[str, Any] | None = None
        self._last_feedback_sha256: str | None = None
        self._last_applied_prefix_break_feedback_sha256: str | None = None
        self._recent_miss_pressure: float | None = None
        self._last_cpu_pressure: float | None = None
        self._pressure_samples = 0
        self._last_pressure_event_seq = -1

    @property
    def policy_config(self) -> Mapping[str, bool | float | int | str]:
        return MappingProxyType(
            {
                "algorithm": (
                    "ghost_guided_negative_entropy_regularized_"
                    "multiplicative_weights_bilateral_resident_shadow_"
                    "chain_anchor_recency"
                ),
                "candidate_scope": "current_replay_window_only",
                "physical_grouping": "complete_logical_projection",
                "scoring_contract": PACE_SCORING_CONTRACT,
                "compiled_state_contract": PACE_COMPILED_STATE_CONTRACT,
                "chain_anchor_recency_clock_max": (
                    PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX
                ),
                "weight_scale": PACE_WEIGHT_SCALE,
                "feedback": (
                    "terminal_actual_ghost_plus_resident_shadow_"
                    "relative_chain_loss_unknown_abort"
                ),
                "selection": (
                    "recency_chain_anchor_recency_real_proposals_"
                    "deterministic_"
                    "weighted_fair"
                ),
                "lru_bypass_pressure": PACE_LRU_BYPASS_PRESSURE,
                "pressure": (
                    "observed_miss_ewma_0.05_with_cpu_occupancy_floor_0.15"
                ),
                "max_history": self._max_history,
                "chain_anchor_recency_max_entries": (
                    self._chain_anchor_recency.max_entries
                ),
                "chain_anchor_recency_clock_mode": (
                    self._chain_anchor_recency.clock_mode
                ),
                "chain_anchor_recency_anchor_horizon": (
                    self._chain_anchor_recency.anchor_horizon
                ),
                "chain_anchor_recency_value_mode": (
                    self._chain_anchor_recency.value_mode
                ),
                "policy_version": "v12",
                "diagnostic_candidate_table": self._diagnostic,
                "diagnostic_event_seq": self._diagnostic_event_seq,
                "feedback_ledger": self._feedback_ledger,
            }
        )

    def _observe_pressure(self, event_seq: int, *, missed: bool) -> None:
        if event_seq == self._last_pressure_event_seq:
            return
        sample = float(bool(missed))
        current = self._recent_miss_pressure
        self._recent_miss_pressure = (
            sample
            if current is None
            else (1.0 - PACE_MISS_EWMA_ALPHA) * current
            + PACE_MISS_EWMA_ALPHA * sample
        )
        self._pressure_samples += 1
        self._last_pressure_event_seq = event_seq

    @staticmethod
    def _ghost_entry_fingerprint(
        content_id: str,
        record: Mapping[str, Any],
    ) -> int:
        return int(
            sha256_json(
                [
                    "pace-ghost-v6",
                    content_id,
                    int(record["step"]),
                    float(record["pressure"]),
                    int(record["episode_generation"]),
                    str(record["selected_expert"]),
                ]
            ),
            16,
        )

    def _record_ghost(
        self,
        content_id: str,
        *,
        pressure: float,
        selected_expert: str,
        observation_step: int,
        episode_generation: int,
    ) -> bool:
        existing = self._ghosts.evicted_registry.get(content_id)
        if existing is not None:
            return False
        if len(self._ghosts.evicted_registry) >= self._ghosts.max_registry:
            overflow_id, overflow = next(
                iter(self._ghosts.evicted_registry.items())
            )
            self._ghost_fingerprint ^= self._ghost_entry_fingerprint(
                overflow_id, overflow
            )
        self._ghosts.record_eviction(
            content_id,
            pressure=pressure,
            selected_expert=selected_expert,
            observation_step=observation_step,
            episode_generation=episode_generation,
        )
        stored = self._ghosts.evicted_registry[content_id]
        self._ghost_fingerprint ^= self._ghost_entry_fingerprint(
            content_id, stored
        )
        return True

    def on_access(self, event: PolicyAccessEvent) -> None:
        # Logical demand is not yet a successful reuse.  Production consumes a
        # Ghost and increments access history only after the block is genuinely
        # ready; replay mirrors that boundary in successful hit/insert feedback.
        self._pending_access_event = event

    def _apply_ghost_recall(
        self,
        content_id: str,
        *,
        event_seq: int,
        prefix_break_recall: str,
        chain_generation: int,
    ) -> None:
        recorded = self._ghosts.evicted_registry.get(content_id)
        missing_chain = (
            type(chain_generation) is not int or chain_generation <= 0
        )
        if (
            recorded is not None
            and missing_chain
            and prefix_break_recall != PACE_PREFIX_BREAK_UNKNOWN
        ):
            raise ReplayError(
                "Ghost-PACE recall requires an opaque chain generation"
            )
        if recorded is not None:
            self._ghost_fingerprint ^= self._ghost_entry_fingerprint(
                content_id, recorded
            )
        recall = self._ghosts.recall(
            content_id,
            current_step=event_seq,
            prefix_break_recall=prefix_break_recall,
        )
        if recall is not None:
            if recorded is None:
                raise ReplayError(
                    "Ghost-PACE recall lost its matching eviction record"
                )
            feedback_scale = recall["feedback_scale"]
            if missing_chain:
                self._set_last_feedback({
                    "age_steps": int(recall["age_steps"]),
                    "censored": bool(recall["censored"]),
                    "feedback_weight": float(recall["feedback_weight"]),
                    "feedback_class": prefix_break_recall,
                    "feedback_scale": feedback_scale,
                    "learner_updated": False,
                    "transaction_staged": False,
                })
                return
            self._chain_credit.stage(
                chain_generation,
                feedback_class=prefix_break_recall,
                feedback_scale=feedback_scale,
                pressure=float(recall["pressure"]),
                expert_blame={
                    expert: float(expert == recall["selected_expert"])
                    for expert in PACE_EXPERTS
                },
                eviction_episode_generation=int(
                    recall["eviction_episode_generation"]
                ),
            )
            self._set_last_feedback({
                "age_steps": int(recall["age_steps"]),
                "censored": bool(recall["censored"]),
                "feedback_weight": float(recall["feedback_weight"]),
                "feedback_class": prefix_break_recall,
                "feedback_scale": feedback_scale,
                "learner_updated": False,
                "transaction_staged": True,
            })

    def _set_last_feedback(self, value: Mapping[str, Any]) -> None:
        self._last_feedback = value
        self._last_feedback_sha256 = sha256_json(dict(value))

    def _set_last_applied_prefix_break_feedback(
        self, value: Mapping[str, Any]
    ) -> None:
        self._last_applied_prefix_break_feedback = value
        self._last_applied_prefix_break_feedback_sha256 = sha256_json(
            dict(value)
        )

    def _candidate_anchor_recency_clock(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
    ) -> int:
        return self._chain_anchor_recency.recency_clock(
            candidate.logical_content_id, step=event_seq
        )

    def _trusted_single_victim_proposals(
        self,
        context: EvictionContext,
    ) -> PACEExpertProposals | None:
        """Scan replay-owned candidates once without row/wrapper allocation."""

        generation = self._chain_anchor_recency._current_generation(
            context.event_seq
        )
        recency_key: str | None = None
        anchor_key: str | None = None
        oldest_anchor_clock = PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX + 1
        for candidate in context.candidates:
            if candidate.logical_bytes < context.required_free_bytes:
                return None
            content_id = candidate.logical_content_id
            if recency_key is None:
                recency_key = content_id
            anchor_clock = (
                self._chain_anchor_recency._recency_clock_at_generation(
                    content_id, generation
                )
            )
            if anchor_clock < oldest_anchor_clock:
                anchor_key = content_id
                oldest_anchor_clock = anchor_clock
        if recency_key is None or anchor_key is None:
            raise ReplayError("Ghost-PACE received an empty candidate window")
        return PACEExpertProposals((recency_key,), (anchor_key,))

    def _state_projection(self, compiled: Any) -> dict[str, Any]:
        pending_access = self._pending_access_event
        access_projection = (
            None
            if pending_access is None
            else {
                "contract": "PolicyAccessEvent",
                "event_seq": pending_access.event_seq,
                "arrival_offset_us": pending_access.arrival_offset_us,
                "logical_content_id": pending_access.logical_content_id,
                "token_start": pending_access.token_start,
                "token_count": pending_access.token_count,
                "expected_group_indices": list(
                    pending_access.expected_group_indices
                ),
                "logical_bytes": pending_access.logical_bytes,
                "chain_generation": pending_access.chain_generation,
            }
        )
        pending_projection = self._pending_projection
        eviction_projection = (
            None
            if pending_projection is None
            else {
                "event_seq": pending_projection.event_seq,
                "selected": list(pending_projection.selected),
                "pressure": pending_projection.pressure,
                "episode_generation": pending_projection.episode_generation,
                "proposals": {
                    "recency": list(pending_projection.proposals.recency),
                    "chain_anchor_recency": list(
                        pending_projection.proposals.chain_anchor_recency
                    ),
                },
                "selected_expert": pending_projection.selected_expert,
                "responsible_expert": [
                    [
                        content_id,
                        pending_projection.responsible_expert[content_id],
                    ]
                    for content_id in pending_projection.selected
                ],
            }
        )
        return {
            "policy_id": self.policy_id,
            "scoring_contract": PACE_SCORING_CONTRACT,
            "pressure_bin": compiled.pressure_bin,
            "compiled_weights": list(compiled[2:]),
            "learner_update_count": compiled.learner_update_count,
            "learner_state_sha256": self._learner_state_sha256,
            "recent_miss_pressure": self._recent_miss_pressure,
            "pressure_sample_count": self._pressure_samples,
            "last_pressure_event_seq": self._last_pressure_event_seq,
            "last_cpu_pressure": self._last_cpu_pressure,
            "pressure_episode": self._pressure_episodes.snapshot(),
            "expert_selector": self._selector.snapshot(),
            "chain_credit": self._chain_credit.snapshot(),
            "chain_anchor_recency": (
                self._chain_anchor_recency.snapshot()
            ),
            "ghost_fingerprint": f"{self._ghost_fingerprint:064x}",
            "ghost_counts": [
                len(self._ghosts.evicted_registry),
                self._ghosts.total_evictions,
                self._ghosts.total_recalls,
                self._ghosts.censored_recalls,
                self._ghosts.registry_overflow_evictions,
            ],
            "resident_shadow": self._shadows.snapshot(),
            "last_feedback": self._last_feedback,
            "last_applied_prefix_break_feedback": (
                self._last_applied_prefix_break_feedback
            ),
            "pending_access_event": access_projection,
            "pending_eviction_projection": eviction_projection,
        }

    def _compact_state_digest(self, compiled: Any) -> str:
        """Bind O(1) fingerprints without serializing full policy JSON."""

        pending_access = self._pending_access_event
        pending_projection = self._pending_projection
        payload = (
            "ghost-pace-v12-state-v1",
            self.policy_id,
            PACE_SCORING_CONTRACT,
            tuple(compiled),
            self._learner_state_sha256,
            self._recent_miss_pressure,
            self._pressure_samples,
            self._last_pressure_event_seq,
            self._last_cpu_pressure,
            self._pressure_episodes.compact_digest(),
            self._selector.compact_digest(),
            self._chain_credit.compact_digest(),
            self._chain_anchor_recency.compact_digest(),
            self._ghost_fingerprint,
            self._shadows.compact_digest(),
            (
                len(self._ghosts.evicted_registry),
                self._ghosts.total_evictions,
                self._ghosts.total_recalls,
                self._ghosts.censored_recalls,
                self._ghosts.registry_overflow_evictions,
                self._ghosts.overwritten_evictions,
            ),
            self._last_feedback_sha256,
            self._last_applied_prefix_break_feedback_sha256,
            (
                None
                if pending_access is None
                else (
                    pending_access.event_seq,
                    pending_access.arrival_offset_us,
                    pending_access.logical_content_id,
                    pending_access.token_start,
                    pending_access.token_count,
                    pending_access.expected_group_indices,
                    pending_access.logical_bytes,
                    pending_access.chain_generation,
                )
            ),
            (
                None
                if pending_projection is None
                else (
                    pending_projection.event_seq,
                    pending_projection.selected,
                    pending_projection.pressure,
                    pending_projection.episode_generation,
                    pending_projection.proposals.recency,
                    pending_projection.proposals.chain_anchor_recency,
                    pending_projection.selected_expert,
                    tuple(pending_projection.responsible_expert.items()),
                )
            ),
        )
        return hashlib.sha256(
            repr(payload).encode("utf-8", "backslashreplace")
        ).hexdigest()

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        self._pending_projection = None
        if not context.candidates:
            raise ReplayError("Ghost-PACE received an empty candidate window")
        self._observe_pressure(context.event_seq, missed=True)
        cpu_pressure = (
            context.pressure_snapshot.cpu_pressure
            if context.pressure_snapshot is not None
            else None
        )
        pressure = pace_effective_pressure(
            cpu_pressure,
            self._recent_miss_pressure,
        )
        self._last_cpu_pressure = cpu_pressure
        episode_generation = self._pressure_episodes.observe(pressure)
        compiled = self._learner.compiled_weights(pressure)
        proposals = (
            self._trusted_single_victim_proposals(context)
            if not self._diagnostic
            else None
        )
        if proposals is None:
            try:
                proposals = build_single_victim_expert_proposals(
                (
                    (
                        candidate.logical_content_id,
                        self._candidate_anchor_recency_clock(
                            candidate, event_seq=context.event_seq
                        ),
                        candidate.logical_bytes,
                    )
                    for candidate in context.candidates
                ),
                    required_size=context.required_free_bytes,
                )
            except ValueError:
                try:
                    proposals = build_expert_proposals(
                        tuple(
                            PACEProposalCandidate(
                                candidate.logical_content_id,
                                candidate.logical_bytes,
                                self._candidate_anchor_recency_clock(
                                    candidate, event_seq=context.event_seq
                                ),
                            )
                            for candidate in context.candidates
                        ),
                        required_size=context.required_free_bytes,
                    )
                except ValueError as exc:
                    raise ReplayError(
                        "Ghost-PACE candidate window cannot release required bytes"
                    ) from exc
        selected_expert = self._selector.choose_compiled(
            proposals,
            pressure=pressure,
            compiled=compiled,
        )
        selected = proposals.for_expert(selected_expert)
        if not selected:
            raise ReplayError("Ghost-PACE could not release the required bytes")
        if len(selected) == 1 and len(proposals.recency) == len(
            proposals.chain_anchor_recency
        ) == 1:
            responsibility = (
                None
                if proposals.recency[0]
                == proposals.chain_anchor_recency[0]
                else selected_expert
            )
            responsible_expert = {selected[0]: responsibility}
        else:
            responsibility_by_id = proposals.responsibility(
                selected_expert=selected_expert
            )
            responsible_expert = {
                content_id: responsibility_by_id.get(content_id)
                for content_id in selected
            }
        self._pending_projection = _PACEProjection(
            event_seq=context.event_seq,
            selected=selected,
            pressure=pressure,
            episode_generation=episode_generation,
            proposals=proposals,
            selected_expert=selected_expert,
            responsible_expert=responsible_expert,
        )
        reason = (
            "ghost_pace_v12_two_expert_low_pressure_recency"
            if pressure <= PACE_LRU_BYPASS_PRESSURE
            else f"ghost_pace_v12_two_expert_{selected_expert}"
        )
        if context.candidate_window_truncated:
            reason += "_bounded"
        candidate_table: tuple[Mapping[str, Any], ...] | None = None
        if self._diagnostic and (
            self._diagnostic_event_seq is None
            or context.event_seq == self._diagnostic_event_seq
        ):
            candidate_rows = tuple(
                (
                    candidate,
                    self._candidate_anchor_recency_clock(
                        candidate, event_seq=context.event_seq
                    ),
                )
                for candidate in context.candidates
            )
            recency_rank = {
                candidate.logical_content_id: index + 1
                for index, (candidate, _utility) in enumerate(candidate_rows)
            }
            coverage_order = sorted(
                candidate_rows,
                key=lambda row: (
                    row[1],
                    recency_rank[row[0].logical_content_id],
                ),
            )
            coverage_rank = {
                candidate.logical_content_id: index + 1
                for index, (candidate, _clock) in enumerate(coverage_order)
            }
            recency_plan = set(proposals.recency)
            coverage_plan = set(proposals.chain_anchor_recency)
            selected_set = set(selected)
            table: list[Mapping[str, Any]] = []
            for candidate, anchor_clock in candidate_rows:
                content_id = candidate.logical_content_id
                table.append(
                    {
                        "logical_content_id": content_id,
                        "expert_ranks": {
                            "recency": recency_rank[content_id],
                            "chain_anchor_recency": coverage_rank[content_id],
                        },
                        "clocks": {
                            "chain_anchor_recency": anchor_clock,
                        },
                        "proposed_by": {
                            "recency": content_id in recency_plan,
                            "chain_anchor_recency": (
                                content_id in coverage_plan
                            ),
                        },
                        "selected": content_id in selected_set,
                        "selected_expert": selected_expert,
                        "responsible_expert": responsible_expert.get(
                            content_id
                        ),
                    }
                )
            candidate_table = tuple(table)
        return VictimDecision(
            selected,
            candidate_scores=(
                {
                    content_id: 1.0 / (index + 1)
                    for index, content_id in enumerate(selected)
                }
                if self._diagnostic
                else {}
            ),
            reason=reason,
            policy_state_digest=self._compact_state_digest(compiled),
            candidate_table=candidate_table,
            last_applied_prefix_break_feedback=(
                self._last_applied_prefix_break_feedback
                if self._diagnostic
                else None
            ),
        )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            self._pending_projection = None
            if feedback.action in {"hit", "miss_insert"}:
                self._pending_access_event = None
                self._observe_pressure(
                    feedback.event_seq,
                    missed=feedback.action == "miss_insert",
                )
                self._pressure_episodes.observe(
                    pace_effective_pressure(
                        self._last_cpu_pressure,
                        self._recent_miss_pressure,
                    )
                )
            return

        if feedback.action == "evict":
            projection = self._pending_projection
            for content_id in feedback.logical_content_ids:
                self._shadows.censor(
                    content_id, reason="actual_eviction"
                )
            if (
                projection is not None
                and projection.event_seq == feedback.event_seq
                and feedback.fallback_reason is None
                and projection.selected == feedback.logical_content_ids
                and feedback.outcome == "logical_applied"
            ):
                selected_plan = set(
                    projection.proposals.for_expert(
                        projection.selected_expert
                    )
                )
                alternative_expert = next(
                    expert
                    for expert in PACE_EXPERTS
                    if expert != projection.selected_expert
                )
                alternative_plan = set(
                    projection.proposals.for_expert(alternative_expert)
                )
                for content_id in selected_plan - alternative_plan:
                    self._record_ghost(
                        content_id,
                        pressure=projection.pressure,
                        selected_expert=projection.selected_expert,
                        observation_step=feedback.event_seq,
                        episode_generation=projection.episode_generation,
                    )
                for content_id in alternative_plan - selected_plan:
                    self._shadows.record(
                        content_id,
                        expert=alternative_expert,
                        pressure=projection.pressure,
                        observation_step=feedback.event_seq,
                        episode_generation=projection.episode_generation,
                    )
            self._pending_projection = None
            return
        if feedback.action in {"hit", "miss_insert"}:
            pending_access = self._pending_access_event
            self._pending_access_event = None
            if (
                pending_access is None
                or pending_access.event_seq != feedback.event_seq
                or feedback.logical_content_ids
                != (pending_access.logical_content_id,)
            ):
                return
            access_role = (
                feedback.access_role
                if feedback.access_role is not None
                else PACE_ACCESS_UNKNOWN
            )
            if pending_access.chain_generation is not None:
                self._chain_anchor_recency.stage(
                    pending_access.chain_generation,
                    pending_access.logical_content_id,
                    token_start=pending_access.token_start,
                    access_role=access_role,
                )
            if feedback.action == "miss_insert":
                self._shadows.censor(
                    pending_access.logical_content_id,
                    reason="actual_eviction",
                )
            elif access_role == PACE_ACCESS_PREFIX_HIT:
                shadow = self._shadows.recall_prefix_hit(
                    pending_access.logical_content_id,
                    current_step=feedback.event_seq,
                )
                if (
                    shadow is not None
                    and pending_access.chain_generation is not None
                ):
                    self._chain_credit.stage_loss(
                        pending_access.chain_generation,
                        expert=str(shadow["expert"]),
                        feedback_scale=float(shadow["feedback_scale"]),
                        pressure=float(shadow["pressure"]),
                        eviction_episode_generation=int(
                            shadow["eviction_episode_generation"]
                        ),
                        source="resident_shadow",
                    )
            elif access_role == PACE_ACCESS_SCATTER_HIT:
                self._shadows.censor(
                    pending_access.logical_content_id,
                    reason="scatter_hit",
                )
            else:
                self._shadows.censor(
                    pending_access.logical_content_id,
                    reason="unknown",
                )
            self._observe_pressure(
                feedback.event_seq,
                missed=feedback.action == "miss_insert",
            )
            self._pressure_episodes.observe(
                pace_effective_pressure(
                    self._last_cpu_pressure,
                    self._recent_miss_pressure,
                )
            )
            for content_id in feedback.logical_content_ids:
                self._apply_ghost_recall(
                    content_id,
                    event_seq=feedback.event_seq,
                    prefix_break_recall=(
                        feedback.prefix_break_recall
                        if feedback.prefix_break_recall is not None
                        else PACE_PREFIX_BREAK_UNKNOWN
                    ),
                    chain_generation=(
                        pending_access.chain_generation
                        if pending_access.chain_generation is not None
                        else -1
                    ),
                )
            return

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        """Commit one request-chain transaction at its replay finish boundary."""

        pressure = pace_effective_pressure(
            self._last_cpu_pressure,
            self._recent_miss_pressure,
        )
        current_episode = self._pressure_episodes.observe(pressure)
        regime = self._pressure_episodes.current_regime
        if regime is None:
            raise ReplayError("Ghost-PACE pressure episode is uninitialized")
        commits = self._chain_credit.finish(
            generation,
            commit_allowed=commit_allowed,
            current_episode_generation=current_episode,
            current_regime=regime,
        )
        reset_regime = self._pressure_episodes.commit_pending_reset(
            commit_allowed=commit_allowed
        )
        if reset_regime is not None:
            self._learner.reset_fast(reset_regime)
            self._selector.reset_credit()
        applied: list[dict[str, Any]] = []
        for commit in commits:
            updated = self._learner.update(
                dict(zip(PACE_EXPERTS, commit.losses, strict=True)),
                pressure=commit.pressure,
                feedback_weight=commit.feedback_weight,
                update_fast=commit.update_fast,
                update_slow=commit.update_slow,
            )
            if not updated:
                continue
            self._set_last_applied_prefix_break_feedback({
                "feedback_class": commit.feedback_class,
                "feedback_scale": commit.feedback_weight,
            })
            applied.append(
                {
                    "feedback_class": commit.feedback_class,
                    "feedback_scale": commit.feedback_weight,
                    "update_fast": commit.update_fast,
                    "update_slow": commit.update_slow,
                    "source_count": commit.source_count,
                }
            )
        coverage_commits = self._chain_anchor_recency.finish(
            generation,
            commit_allowed=commit_allowed,
            step=event_seq,
        )
        if applied or reset_regime is not None:
            self._learner_state_sha256 = sha256_json(self._learner.snapshot())
        if (
            commits
            or coverage_commits
            or reset_regime is not None
            or not commit_allowed
        ):
            self._set_last_feedback({
                "event_seq": event_seq,
                "transaction_commit_allowed": commit_allowed,
                "fast_reset_regime": reset_regime,
                "transaction_updates": applied,
                "chain_anchor_recency_observations_committed": (
                    coverage_commits
                ),
            })


def create_policy(
    policy_name: str,
    *,
    cost_profile: Mapping[str, Any] | None = None,
    expected_model: str | None = None,
    alpha: float = 2.0,
    diagnostic: bool = False,
    diagnostic_event_seq: int | None = None,
    feedback_ledger: bool = False,
) -> (
    SIEVEPolicy
    | ByteAwareARCPolicy
    | ARCLRUWindowPolicy
    | ValueDensityPolicy
    | PrefixDensityPolicy
    | GhostPACEPolicy
    | GhostChainSurvivalPolicy
    | EvidenceGatedGhostChainSurvivalPolicy
):
    """Construct one non-oracle offline policy by stable name."""

    if not isinstance(feedback_ledger, bool):
        raise ReplayError("feedback_ledger must be boolean")
    if feedback_ledger:
        if policy_name == "ghost-pace.v4":
            raise ReplayError(
                "ghost-pace.v4 feedback ledger is frozen historical evidence"
            )
        if policy_name in {"pace", "ghost-pace", PACE_POLICY_ID}:
            raise ReplayError(
                "feedback_ledger is frozen with ghost-pace.v4 and unsupported by v12"
            )
        else:
            raise ReplayError("feedback_ledger is supported only by Ghost-PACE")

    if policy_name in {"sieve", "sieve-exact.v1"}:
        if cost_profile is not None:
            raise ReplayError("SIEVE does not accept a cost profile")
        return SIEVEPolicy()
    if policy_name == "arc-byte-aware.v1":
        if cost_profile is not None:
            raise ReplayError("legacy ARC does not accept a cost profile")
        return ByteAwareARCPolicy()
    if policy_name in {"arc", "arc-lru-window", "arc-lru-window.v2"}:
        if cost_profile is not None:
            raise ReplayError("ARC LRU-window does not accept a cost profile")
        return ARCLRUWindowPolicy()
    if policy_name in {
        "value-density",
        "value-density-v2",
        "lhd-inspired-value-density.v2",
    }:
        return ValueDensityPolicy(cost_profile, expected_model=expected_model)
    if policy_name in {
        "prefix-density",
        "prefix-density-v3",
        "lhd-inspired-prefix-density",
        "lhd-inspired-prefix-density.v3",
    }:
        return PrefixDensityPolicy(
            cost_profile,
            expected_model=expected_model,
            alpha=alpha,
        )
    if policy_name in {
        "ghost-pace.v1",
        "ghost-pace.v2",
        "ghost-pace.v3",
        "ghost-pace.v4",
        "ghost-pace.v5",
        "ghost-pace.v6",
        "ghost-pace.v7",
        "ghost-pace.v8",
        "ghost-pace.v9",
        "ghost-pace.v10",
        "ghost-pace.v11",
    }:
        raise ReplayError(
            f"{policy_name} is historical read-only and cannot be constructed"
        )
    if policy_name == "ghost-chain-survival.v1":
        if cost_profile is not None:
            raise ReplayError("Ghost chain survival does not accept a cost profile")
        return GhostChainSurvivalPolicy()
    if policy_name == EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID:
        if cost_profile is not None:
            raise ReplayError("Ghost chain survival does not accept a cost profile")
        return EvidenceGatedGhostChainSurvivalPolicy()
    if policy_name in {"pace", "ghost-pace", PACE_POLICY_ID}:
        if cost_profile is not None:
            raise ReplayError("Ghost-PACE does not accept a cost profile")
        return GhostPACEPolicy(
            diagnostic=diagnostic,
            diagnostic_event_seq=diagnostic_event_seq,
            feedback_ledger=feedback_ledger,
        )
    raise ReplayError(f"unsupported offline policy: {policy_name}")


__all__ = [
    "ARCLRUWindowPolicy",
    "ByteAwareARCPolicy",
    "GhostChainSurvivalPolicy",
    "EvidenceGatedGhostChainSurvivalPolicy",
    "GhostPACEPolicy",
    "PrefixDensityPolicy",
    "SIEVEPolicy",
    "ValueDensityPolicy",
    "create_policy",
]
