"""Deterministic offline-only replacement policies for policy replay.

These adapters deliberately depend only on the policy-visible replay
contracts.  They do not import the production offloading manager, SSD tier,
payload code, reference counts, or oracle labels.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .contracts import sha256_json, validate_cost_profile
from .replay import (
    EvictionContext,
    PolicyAccessEvent,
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
    queue: tuple[str, ...]
    visited: Mapping[str, bool]
    sizes: Mapping[str, int]
    hand: int
    selected: tuple[str, ...]


class SIEVEPolicy:
    """Exact SIEVE semantics over the replay engine's safe candidate window.

    Objects enter a FIFO queue.  A hit only sets the visited bit and never
    moves the object.  The hand scans from older to newer objects; visited
    candidates are cleared and skipped, while the first unvisited candidates
    are removed until enough bytes can be released.

    In bounded mode the adapter may observe a strict subset of residents.  It
    preserves its global hand order but can select and clear visited bits only
    for IDs supplied in ``EvictionContext.candidates``.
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

    def on_access(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        if content_id in self._visited:
            self._visited[content_id] = True
            return
        self._pending_access[content_id] = event

    @staticmethod
    def _normalize_hand(queue: list[str], hand: int) -> int:
        return 0 if not queue else hand % len(queue)

    def _project(self, context: EvictionContext) -> tuple[_SIEVEProjection, dict[str, int | None]]:
        queue = list(self._queue)
        visited = dict(self._visited)
        sizes = dict(self._sizes)
        hand = self._normalize_hand(queue, self._hand)
        candidate_by_id = {
            candidate.logical_content_id: candidate
            for candidate in context.candidates
        }
        eligible = set(candidate_by_id)
        selected: list[str] = []
        released = 0
        scan_steps = 0
        scan_rank: dict[str, int | None] = {
            candidate.logical_content_id: None
            for candidate in context.candidates
        }
        # One pass can clear every eligible visited bit and a second pass can
        # select those objects.  Extra selected objects account for variable
        # logical sizes.
        limit = max(1, len(queue) * 2 + len(eligible) + 1)
        while released < context.required_free_bytes and queue:
            if scan_steps >= limit:
                raise ReplayError("SIEVE scan could not satisfy the safe candidate window")
            hand = self._normalize_hand(queue, hand)
            content_id = queue[hand]
            scan_steps += 1
            if content_id not in eligible:
                hand = self._normalize_hand(queue, hand + 1)
                continue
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
                queue=tuple(queue),
                visited=visited,
                sizes=sizes,
                hand=hand,
                selected=tuple(selected),
            ),
            scan_rank,
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        projection, scan_rank = self._project(context)
        self._pending_projection = projection
        state = {
            "hand": projection.hand,
            "queue": [
                [content_id, projection.sizes[content_id]]
                for content_id in projection.queue
            ],
            "visited": [
                [content_id, bool(projection.visited.get(content_id, False))]
                for content_id in projection.queue
            ],
        }
        return VictimDecision(
            projection.selected,
            candidate_scores=scan_rank,
            reason=(
                "sieve_first_unvisited_bounded"
                if context.candidate_window_truncated
                else "sieve_first_unvisited"
            ),
            policy_state_digest=_state_digest(state),
        )

    def _remove_actual_victims(self, content_ids: tuple[str, ...]) -> None:
        victims = set(content_ids)
        if not victims:
            return
        original_hand_id = (
            self._queue[self._hand % len(self._queue)]
            if self._queue
            else None
        )
        self._queue = [
            content_id for content_id in self._queue if content_id not in victims
        ]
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
            self._pending_projection = None
            return
        if feedback.action == "evict":
            projection = self._pending_projection
            if (
                projection is not None
                and feedback.fallback_reason is None
                and feedback.logical_content_ids == projection.selected
            ):
                self._queue = list(projection.queue)
                self._visited = dict(projection.visited)
                self._sizes = dict(projection.sizes)
                self._hand = projection.hand
            else:
                self._remove_actual_victims(feedback.logical_content_ids)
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


class ByteAwareARCPolicy:
    """A deterministic byte-capacity ARC adaptation for logical KV blocks.

    T1/T2 contain resident IDs in LRU-to-MRU order.  B1/B2 retain only ghost
    metadata.  The adaptive target ``p`` and ghost capacities are measured in
    bytes, so this policy is explicitly not the equal-sized reference ARC.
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
        self._pending_access: dict[str, PolicyAccessEvent] = {}
        self._pending_ghost_hit: dict[str, str] = {}

    @staticmethod
    def _bytes(values: Mapping[str, int]) -> int:
        return sum(values.values())

    @staticmethod
    def _move_to_mru(values: OrderedDict[str, int], content_id: str) -> None:
        values.move_to_end(content_id)

    def on_access(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        if content_id in self._t1:
            size = self._t1.pop(content_id)
            self._t2[content_id] = size
            return
        if content_id in self._t2:
            self._move_to_mru(self._t2, content_id)
            return
        self._pending_access[content_id] = event
        if content_id in self._b1:
            self._pending_ghost_hit[content_id] = "b1"
            self._adapt_for_ghost_hit(content_id, event)
        elif content_id in self._b2:
            self._pending_ghost_hit[content_id] = "b2"
            self._adapt_for_ghost_hit(content_id, event)

    def _adapt_for_ghost_hit(self, content_id: str, event: PolicyAccessEvent) -> None:
        ghost = self._pending_ghost_hit.get(content_id)
        if ghost is None:
            return
        b1_bytes = max(1, self._bytes(self._b1))
        b2_bytes = max(1, self._bytes(self._b2))
        if ghost == "b1":
            delta = max(event.logical_bytes, event.logical_bytes * b2_bytes // b1_bytes)
            upper = self._capacity_bytes if self._capacity_bytes is not None else self._p_bytes + delta
            self._p_bytes = min(upper, self._p_bytes + delta)
        else:
            delta = max(event.logical_bytes, event.logical_bytes * b1_bytes // b2_bytes)
            self._p_bytes = max(0, self._p_bytes - delta)

    def _preferred_list(
        self,
        t1: Mapping[str, int],
        *,
        incoming_id: str | None,
    ) -> str:
        t1_bytes = self._bytes(t1)
        incoming_from_b2 = (
            incoming_id is not None
            and self._pending_ghost_hit.get(incoming_id) == "b2"
        )
        if t1 and (t1_bytes > self._p_bytes or (incoming_from_b2 and t1_bytes == self._p_bytes)):
            return "t1"
        return "t2"

    @staticmethod
    def _first_eligible(
        values: Mapping[str, int],
        eligible: set[str],
    ) -> str | None:
        return next((content_id for content_id in values if content_id in eligible), None)

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        candidate_by_id = {
            candidate.logical_content_id: candidate
            for candidate in context.candidates
        }
        eligible = set(candidate_by_id)
        incoming_id = next(reversed(self._pending_access), None)
        incoming = self._pending_access.get(incoming_id) if incoming_id is not None else None
        resident_bytes = self._bytes(self._t1) + self._bytes(self._t2)
        if incoming is not None:
            inferred_capacity = resident_bytes + incoming.logical_bytes - context.required_free_bytes
            if inferred_capacity > 0:
                self._capacity_bytes = inferred_capacity
                self._p_bytes = min(self._p_bytes, inferred_capacity)

        t1 = OrderedDict(self._t1)
        t2 = OrderedDict(self._t2)
        selected: list[str] = []
        ranks: dict[str, int | None] = {
            candidate.logical_content_id: None
            for candidate in context.candidates
        }
        released = 0
        rank = 0
        preferred_first: str | None = None
        while released < context.required_free_bytes:
            preferred = self._preferred_list(t1, incoming_id=incoming_id)
            if preferred_first is None:
                preferred_first = preferred
            primary = t1 if preferred == "t1" else t2
            secondary = t2 if preferred == "t1" else t1
            content_id = self._first_eligible(primary, eligible)
            if content_id is None:
                content_id = self._first_eligible(secondary, eligible)
            if content_id is None:
                raise ReplayError("ARC candidates cannot release the required bytes")
            rank += 1
            ranks[content_id] = rank
            selected.append(content_id)
            released += candidate_by_id[content_id].logical_bytes
            eligible.remove(content_id)
            t1.pop(content_id, None)
            t2.pop(content_id, None)

        state = {
            "b1": [list(item) for item in self._b1.items()],
            "b2": [list(item) for item in self._b2.items()],
            "p_bytes": self._p_bytes,
            "selected": selected,
            "t1": [list(item) for item in t1.items()],
            "t2": [list(item) for item in t2.items()],
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=ranks,
            reason=(
                f"arc_byte_aware_{preferred_first or 'candidate'}"
                + ("_bounded" if context.candidate_window_truncated else "")
            ),
            policy_state_digest=_state_digest(state),
        )

    def _trim_ghosts(self) -> None:
        if self._capacity_bytes is None:
            return
        while self._bytes(self._b1) + self._bytes(self._b2) > self._capacity_bytes:
            if self._b2 and (
                not self._b1 or self._bytes(self._b2) > self._p_bytes
            ):
                self._b2.popitem(last=False)
            elif self._b1:
                self._b1.popitem(last=False)
            else:
                break

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if not feedback.success:
            return
        if feedback.action == "evict":
            for content_id in feedback.logical_content_ids:
                if content_id in self._t1:
                    self._b1[content_id] = self._t1.pop(content_id)
                elif content_id in self._t2:
                    self._b2[content_id] = self._t2.pop(content_id)
            self._trim_ghosts()
            return
        if feedback.action != "miss_insert":
            return
        for content_id in feedback.logical_content_ids:
            event = self._pending_access.pop(content_id, None)
            if event is None:
                continue
            ghost = self._pending_ghost_hit.pop(content_id, None)
            self._b1.pop(content_id, None)
            self._b2.pop(content_id, None)
            if ghost is None:
                self._t1[content_id] = event.logical_bytes
            else:
                self._t2[content_id] = event.logical_bytes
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
                    action: dict(summary)
                    for action, summary in cost_profile["actions"].items()
                },
            }
            model = str(normalized["identity"]["model"])
            if expected_model is not None and model != expected_model:
                raise ReplayError(
                    "value-density cost profile model does not match access geometry"
                )
            self._cost_profile = normalized
            self._cost_profile_sha256 = sha256_json(normalized)
            value = normalized["actions"]["recompute"]["p50_us"]
            self._recompute_p50_us = None if value is None else float(value)

    def on_access(self, event: PolicyAccessEvent) -> None:
        content_id = event.logical_content_id
        previous = self._history.pop(content_id, None)
        if previous is None:
            count = 0
        else:
            count, last_event_seq = previous
            self._history_fingerprint ^= self._history_entry_fingerprint(
                content_id,
                count,
                last_event_seq,
            )
        current = (count + 1, event.event_seq)
        self._history[content_id] = current
        self._history_fingerprint ^= self._history_entry_fingerprint(
            content_id,
            current[0],
            current[1],
        )
        while len(self._history) > self._max_history:
            evicted_id, (evicted_count, evicted_last) = self._history.popitem(
                last=False
            )
            self._history_fingerprint ^= self._history_entry_fingerprint(
                evicted_id,
                evicted_count,
                evicted_last,
            )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        del feedback

    @staticmethod
    def _history_entry_fingerprint(
        content_id: str,
        count: int,
        last_event_seq: int,
    ) -> int:
        return int(
            sha256_json([content_id, count, last_event_seq]),
            16,
        )

    def _decayed_frequency(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
    ) -> float:
        """Discount stale frequency using only observations before this decision."""

        count, last_event_seq = self._history.get(
            candidate.logical_content_id,
            (candidate.access_count, candidate.last_access_event_seq),
        )
        age = max(1, event_seq - last_event_seq)
        return float(count) / ((age + 1.0) ** self._frequency_decay_power)

    def _score(
        self,
        candidate: ResidentCandidate,
        *,
        event_seq: int,
        decayed_frequency: float,
    ) -> float | None:
        if self._recompute_p50_us is None:
            return None
        age = max(1, event_seq - candidate.last_access_event_seq)
        reuse_probability = decayed_frequency / (
            decayed_frequency + 1.0
        )
        estimated_residence = float(age)
        return (
            reuse_probability
            * self._recompute_p50_us
            / (candidate.logical_bytes * estimated_residence)
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        decayed_frequencies = {
            candidate.logical_content_id: self._decayed_frequency(
                candidate,
                event_seq=context.event_seq,
            )
            for candidate in context.candidates
        }
        if self._recompute_p50_us is None:
            scores = {
                candidate.logical_content_id: None
                for candidate in context.candidates
            }
            ranked = [
                (
                    (
                        decayed_frequencies[candidate.logical_content_id],
                        candidate.last_access_event_seq,
                        candidate.logical_content_id,
                    ),
                    candidate,
                )
                for candidate in context.candidates
            ]
            reason = "value_density_cost_unavailable_decayed_frequency_recency"
        else:
            scores = {
                candidate.logical_content_id: self._score(
                    candidate,
                    event_seq=context.event_seq,
                    decayed_frequency=decayed_frequencies[
                        candidate.logical_content_id
                    ],
                )
                for candidate in context.candidates
            }
            ranked = [
                (
                    (
                        float(scores[candidate.logical_content_id]),
                        candidate.access_count,
                        candidate.last_access_event_seq,
                        candidate.logical_content_id,
                    ),
                    candidate,
                )
                for candidate in context.candidates
            ]
            reason = "value_density_lowest_first"
        heapq.heapify(ranked)
        selected: list[str] = []
        released = 0
        while ranked and released < context.required_free_bytes:
            _rank, candidate = heapq.heappop(ranked)
            selected.append(candidate.logical_content_id)
            released += candidate.logical_bytes
        if released < context.required_free_bytes:
            raise ReplayError(
                "value-density candidates cannot release the required bytes"
            )
        state = {
            "cost_profile_sha256": self._cost_profile_sha256,
            "frequency_decay_power": self._frequency_decay_power,
            "max_history": self._max_history,
            "history_summary": {
                "entry_count": len(self._history),
                "fingerprint_xor_sha256": (
                    f"{self._history_fingerprint:064x}"
                ),
                "oldest_content_id": next(iter(self._history), None),
                "newest_content_id": next(reversed(self._history), None),
            },
            "selected": selected,
        }
        return VictimDecision(
            tuple(selected),
            candidate_scores=scores,
            reason=reason + (
                "_bounded" if context.candidate_window_truncated else ""
            ),
            policy_state_digest=_state_digest(state),
        )


def create_policy(
    policy_name: str,
    *,
    cost_profile: Mapping[str, Any] | None = None,
    expected_model: str | None = None,
) -> SIEVEPolicy | ByteAwareARCPolicy | ValueDensityPolicy:
    """Construct one non-oracle offline policy by stable CLI name."""

    if policy_name == "sieve":
        if cost_profile is not None:
            raise ReplayError("SIEVE does not accept a cost profile")
        return SIEVEPolicy()
    if policy_name == "arc":
        if cost_profile is not None:
            raise ReplayError("ARC does not accept a cost profile")
        return ByteAwareARCPolicy()
    if policy_name == "value-density":
        return ValueDensityPolicy(
            cost_profile,
            expected_model=expected_model,
        )
    raise ReplayError(f"unsupported offline policy: {policy_name}")


__all__ = [
    "ByteAwareARCPolicy",
    "SIEVEPolicy",
    "ValueDensityPolicy",
    "create_policy",
]
