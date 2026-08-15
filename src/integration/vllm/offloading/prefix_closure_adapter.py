"""Production lifecycle bridge for bounded prefix-closure shadow telemetry."""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)

from src.saver.engine.prefix_closure import (
    CommittedPrefixIndex,
    PrefixGroup,
)


@dataclass
class _RequestGroup:
    position: int
    group_indices: set[int] = field(default_factory=set)


@dataclass
class _RequestState:
    groups: dict[bytes, _RequestGroup] = field(default_factory=dict)
    content_by_position: dict[int, bytes] = field(default_factory=dict)
    censor_reason: str | None = None


@dataclass
class _TierContentState:
    epoch: int
    ready_group_indices: set[int] = field(default_factory=set)
    state: str = "not_ready"


class PrefixClosureAdapter:
    """Own prefix chain, readiness-version, and shadow telemetry state.

    The adapter is scheduler-thread owned. SSD worker callbacks enter through a
    bounded queue and are applied by the scheduler thread before its next
    lifecycle operation or query. Overflow fails all tier epochs closed.
    """

    def __init__(
        self,
        *,
        block_tokens: int,
        logical_group_bytes: int,
        expected_group_count: int,
        metrics: Any | None,
    ) -> None:
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        if logical_group_bytes <= 0:
            raise ValueError("logical_group_bytes must be positive")
        if expected_group_count <= 0:
            raise ValueError("expected_group_count must be positive")
        self.block_tokens = int(block_tokens)
        self.logical_group_bytes = int(logical_group_bytes)
        self.expected_group_count = int(expected_group_count)
        self.metrics = metrics
        self.index = CommittedPrefixIndex()
        self.residency_versions: dict[tuple[str, bytes], int] = {}

        self._requests: dict[str, _RequestState] = {}
        self._request_table_overflow = False
        self._request_metadata_count = 0
        self._request_metadata_unavailable_reason: str | None = None
        self._tier_states: OrderedDict[tuple[str, bytes], _TierContentState] = (
            OrderedDict()
        )
        self._tier_epochs = {"gpu": 0, "cpu": 0, "ssd": 0}
        self._owner_thread_id = threading.get_ident()
        self._deferred_lock = threading.Lock()
        self._deferred_events: deque[tuple[str, OffloadKey, bool, str]] = deque()
        self._deferred_overflow = False
        self._pending_gpu_decisions: set[str] = set()
        self._gpu_access_staged: dict[
            str, OrderedDict[OffloadKey, int]
        ] = {}
        self._telemetry_observations = 0
        self._telemetry_counts = {
            "candidate_records": 0,
            "available_candidate_records": 0,
            "censored_batch_blocks": 0,
            "position_censored_records": 0,
            "generic_censored_records": 0,
            "actions": 0,
            "selected_applied_mismatches": 0,
            "commits": 0,
            "commit_failures": 0,
        }
        self._censor_reasons: Counter[str] = Counter()
        self._commit_failure_reasons: Counter[str] = Counter()
        self._successor_histograms: dict[str, Counter[int]] = {
            "successor_groups": Counter(),
            "successor_tokens": Counter(),
            "successor_bytes": Counter(),
        }

    def _request_state(self, request_id: str) -> _RequestState | None:
        if self._request_metadata_unavailable_reason is not None:
            return None
        request = self._requests.get(request_id)
        if request is not None:
            return request
        if len(self._requests) >= self.index.membership_capacity:
            self._request_table_overflow = True
            self._mark_request_metadata_unavailable(
                "request_table_capacity"
            )
            self._record_censor("request_table_capacity", position=True)
            return None
        request = _RequestState()
        self._requests[request_id] = request
        return request

    @staticmethod
    def content_id(key: OffloadKey) -> bytes:
        return bytes(get_offload_block_hash(key))

    def _record(self, event: str, **fields: Any) -> None:
        if self.metrics is not None:
            self.metrics.record(event, **fields)

    def _record_censor(
        self,
        reason: str,
        *,
        position: bool = False,
        generic: bool = False,
    ) -> None:
        self._telemetry_observations += 1
        if position:
            self._telemetry_counts["position_censored_records"] += 1
        if generic:
            self._telemetry_counts["generic_censored_records"] += 1
        self._censor_reasons[str(reason)] += 1

    def _record_commit(self, success: bool, reason: str) -> None:
        self._telemetry_observations += 1
        if success:
            self._telemetry_counts["commits"] += 1
            return
        self._telemetry_counts["commit_failures"] += 1
        if reason:
            self._commit_failure_reasons[str(reason)] += 1

    @staticmethod
    def _distribution(histogram: Counter[int]) -> dict[str, float | int | None]:
        count = sum(histogram.values())
        if not count:
            return {
                "count": 0,
                "mean": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
            }
        ordered = sorted(histogram.items())

        def value_at(rank: int) -> float:
            seen = 0
            for value, frequency in ordered:
                seen += frequency
                if rank < seen:
                    return float(value)
            return float(ordered[-1][0])

        def percentile(q: float) -> float:
            position = (count - 1) * q
            lower = int(position)
            upper = min(lower + 1, count - 1)
            lower_value = value_at(lower)
            upper_value = value_at(upper)
            return lower_value + (upper_value - lower_value) * (
                position - lower
            )

        return {
            "count": count,
            "mean": sum(value * frequency for value, frequency in ordered)
            / count,
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
            "max": float(ordered[-1][0]),
        }

    def telemetry_summary(self) -> dict[str, Any] | None:
        if not self._telemetry_observations:
            return None
        candidate_records = self._telemetry_counts["candidate_records"]
        available_records = self._telemetry_counts[
            "available_candidate_records"
        ]
        return {
            **self._telemetry_counts,
            "censored_candidate_records": (
                candidate_records - available_records
            ),
            "censor_reasons": dict(self._censor_reasons),
            "successor_distributions": {
                field: self._distribution(histogram)
                for field, histogram in self._successor_histograms.items()
            },
            "malformed_commit_records": 0,
            "commit_failure_reasons": dict(
                self._commit_failure_reasons
            ),
            "malformed_candidate_records": 0,
            "malformed_batch_records": 0,
        }

    def _fail_tiers_unknown(self, reason: str) -> None:
        for tier in self.index.tiers:
            self.index.mark_tier_epoch_unknown(tier)
        self._record_censor(reason, generic=True)

    def _mark_request_metadata_unavailable(self, reason: str) -> None:
        if self._request_metadata_unavailable_reason is not None:
            return
        self._request_metadata_unavailable_reason = str(reason)
        self._fail_tiers_unknown(str(reason))

    def _drain_deferred_events(self) -> None:
        with self._deferred_lock:
            pending = tuple(self._deferred_events)
            self._deferred_events.clear()
            overflow = self._deferred_overflow
            self._deferred_overflow = False
        if overflow:
            self._fail_tiers_unknown("deferred_event_capacity")
        for tier, key, ready, state in pending:
            self._apply_physical_event(tier, key, ready, state)

    def synchronize_physical_events(self) -> None:
        self._drain_deferred_events()

    def _apply_physical_event(
        self,
        tier: str,
        key: OffloadKey,
        ready: bool,
        state: str,
    ) -> None:
        tier_name = str(tier).lower()
        if tier_name not in self._tier_epochs:
            self._fail_tiers_unknown("invalid_lifecycle_tier")
            return
        try:
            content_id = self.content_id(key)
            group_index = int(get_offload_group_idx(key))
        except (TypeError, ValueError):
            self._fail_tiers_unknown("invalid_lifecycle_key")
            return
        if not 0 <= group_index < self.expected_group_count:
            self.index.mark_tier_epoch_unknown(tier_name)
            self._record_censor("invalid_group_index", generic=True)
            return

        state_key = (tier_name, content_id)
        content_state = self._tier_states.get(state_key)
        if content_state is None:
            capacity = self.index.membership_capacity * len(self.index.tiers)
            if len(self._tier_states) >= capacity:
                self._fail_tiers_unknown("residency_metadata_capacity")
                return
            content_state = _TierContentState(self._tier_epochs[tier_name])
            self._tier_states[state_key] = content_state
        else:
            self._tier_states.move_to_end(state_key)
        if content_state.epoch != self._tier_epochs[tier_name]:
            content_state.epoch = self._tier_epochs[tier_name]
            content_state.ready_group_indices.clear()
            content_state.state = "not_ready"
        if ready:
            content_state.ready_group_indices.add(group_index)
        else:
            content_state.ready_group_indices.discard(group_index)

        complete_ready = content_state.ready_group_indices == set(
            range(self.expected_group_count)
        )
        normalized_state = "ready" if complete_ready else str(state).lower()
        if not complete_ready and normalized_state not in {
            "not_ready",
            "pending",
            "failed",
            "cancelled",
            "canceled",
        }:
            normalized_state = "not_ready"
        content_state.state = normalized_state
        version = self.residency_versions.get(state_key, -1) + 1
        self.residency_versions[state_key] = version
        self.index.update_ready_state(
            tier_name,
            content_id,
            content_residency_version=version,
            ready=complete_ready,
            complete=complete_ready,
            state=normalized_state,
        )

    def publish_physical(
        self,
        tier: str,
        key: OffloadKey,
        *,
        ready: bool,
        state: str,
    ) -> None:
        if threading.get_ident() != self._owner_thread_id:
            with self._deferred_lock:
                capacity = self.index.membership_capacity * len(self.index.tiers)
                if len(self._deferred_events) >= capacity:
                    self._deferred_overflow = True
                else:
                    self._deferred_events.append(
                        (str(tier), key, bool(ready), str(state))
                    )
            return
        self._drain_deferred_events()
        self._apply_physical_event(tier, key, ready, state)

    def publish_many(
        self,
        tier: str,
        keys: Iterable[OffloadKey],
        *,
        ready: bool,
        state: str,
    ) -> None:
        for key in keys:
            self.publish_physical(tier, key, ready=ready, state=state)

    def observe_positions(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
        *,
        source: str,
    ) -> None:
        self._drain_deferred_events()
        request = self._request_state(request_id)
        if request is None:
            return
        if request.censor_reason is not None:
            return
        for raw_position, key in candidates:
            if (
                not isinstance(raw_position, int)
                or isinstance(raw_position, bool)
                or raw_position < 0
            ):
                request.censor_reason = "invalid_position"
                break
            position = int(raw_position)
            try:
                content_id = self.content_id(key)
                group_index = int(get_offload_group_idx(key))
            except (TypeError, ValueError):
                request.censor_reason = "invalid_key"
                break
            if not 0 <= group_index < self.expected_group_count:
                request.censor_reason = "invalid_group_index"
                break
            group = request.groups.get(content_id)
            occupied = request.content_by_position.get(position)
            if (group is not None and group.position != position) or (
                occupied is not None and occupied != content_id
            ):
                request.censor_reason = "position_conflict"
                break
            if group is None:
                if (
                    self._request_metadata_count
                    >= self.index.membership_capacity
                ):
                    request.censor_reason = "request_metadata_capacity"
                    self._mark_request_metadata_unavailable(
                        request.censor_reason
                    )
                    break
                group = _RequestGroup(position)
                request.groups[content_id] = group
                request.content_by_position[position] = content_id
                self._request_metadata_count += 1
            group.group_indices.add(group_index)
        if request.censor_reason is not None:
            self._record_censor(request.censor_reason, position=True)

    def observe_gpu_access(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        """Stage adapter-only positions without touching live policy state."""

        self.observe_positions(request_id, candidates, source="gpu_hook")
        request = self._requests.get(request_id)
        if (
            request is None
            or request.censor_reason is not None
            or self._request_metadata_unavailable_reason is not None
        ):
            return
        staged = self._gpu_access_staged.setdefault(
            request_id, OrderedDict()
        )
        for position, key in candidates:
            staged[key] = int(position)

    def complete_gpu_access(
        self,
        request_id: str,
        completed_blocks: int,
    ) -> None:
        """Publish readiness for completed adapter-only GPU observations."""

        self._drain_deferred_events()
        staged = self._gpu_access_staged.get(request_id)
        if staged is None or completed_blocks <= 0:
            return
        completed_positions = set(
            sorted(set(staged.values()))[: int(completed_blocks)]
        )
        completed = tuple(
            key
            for key, position in staged.items()
            if position in completed_positions
        )
        self.publish_many("gpu", completed, ready=True, state="ready")
        for key in completed:
            staged.pop(key, None)
        if not staged:
            self._gpu_access_staged.pop(request_id, None)

    def censor_request(
        self,
        request_id: str,
        *,
        reason: str,
        source: str,
    ) -> None:
        request = self._request_state(request_id)
        if request is None:
            return
        if request.censor_reason is None:
            request.censor_reason = str(reason)
            self._record_censor(request.censor_reason, position=True)

    def _replay_readiness(self, groups: Sequence[PrefixGroup]) -> None:
        expected_indices = set(range(self.expected_group_count))
        for group in groups:
            for tier in self.index.tiers:
                state_key = (tier, bytes(group.content_id))
                content_state = self._tier_states.get(state_key)
                version = self.residency_versions.get(state_key)
                if (
                    content_state is None
                    or version is None
                    or content_state.epoch != self._tier_epochs[tier]
                ):
                    continue
                complete_ready = content_state.ready_group_indices == expected_indices
                self.index.update_ready_state(
                    tier,
                    group.content_id,
                    content_residency_version=version,
                    ready=complete_ready,
                    complete=complete_ready,
                    state=("ready" if complete_ready else content_state.state),
                )

    def finish_request(
        self,
        request_id: str,
        *,
        commit_allowed: bool,
    ) -> None:
        self._drain_deferred_events()
        request = self._requests.pop(request_id, None)
        self._gpu_access_staged.pop(request_id, None)
        if request is None:
            return
        self._request_metadata_count -= len(request.groups)
        if self._request_metadata_unavailable_reason is not None:
            self._record_commit(
                False, self._request_metadata_unavailable_reason
            )
            return
        if not commit_allowed:
            self.index.commit_chain(
                (),
                clean=False,
                committed=False,
                request_id=request_id,
            )
            self._record_commit(False, "aborted")
            return
        if not request.groups:
            return
        if request.censor_reason is not None:
            self._record_commit(False, request.censor_reason)
            return
        ordered = sorted(request.groups.items(), key=lambda item: item[1].position)
        expected_indices = set(range(self.expected_group_count))
        positions = [group.position for _content, group in ordered]
        if positions != list(range(len(ordered))):
            reason = "position_gap"
        elif any(
            group.group_indices != expected_indices for _content, group in ordered
        ):
            reason = "incomplete_group"
        else:
            reason = ""
        if reason:
            self._record_commit(False, reason)
            return
        groups = tuple(
            PrefixGroup(
                content_id=content_id,
                position=group.position,
                token_count=self.block_tokens,
                byte_count=self.logical_group_bytes,
                expected_group_count=self.expected_group_count,
                group_indices=tuple(sorted(group.group_indices)),
            )
            for content_id, group in ordered
        )
        result = self.index.commit_chain(
            groups,
            clean=True,
            committed=True,
            request_id=request_id,
        )
        if result.committed:
            self._replay_readiness(groups)
        self._record_commit(result.committed, result.reason)

    def abort_request_start(self, request_id: str) -> None:
        request = self._requests.pop(request_id, None)
        if request is not None:
            self._request_metadata_count -= len(request.groups)
        self._gpu_access_staged.pop(request_id, None)

    def begin_gpu_reset(self) -> None:
        self._drain_deferred_events()
        self.index.mark_tier_epoch_unknown("gpu")
        self._record(
            "prefix_closure_gpu_reset",
            success=True,
            phase="begin",
        )

    def complete_gpu_reset(self) -> None:
        self._tier_epochs["gpu"] += 1
        self.index.reset_tier_epoch("gpu")
        self._record(
            "prefix_closure_gpu_reset",
            success=True,
            phase="complete",
        )

    def record_gpu_decision(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, int, OffloadKey | None]],
        selected_keys: Sequence[OffloadKey],
    ) -> None:
        self._drain_deferred_events()
        if (
            request_id in self._pending_gpu_decisions
            or len(self._pending_gpu_decisions) < self.index.membership_capacity
        ):
            self._pending_gpu_decisions.add(request_id)
        else:
            self._record_censor(
                "gpu_decision_table_capacity",
                generic=True,
            )
        geometry_supported = self.expected_group_count == 1
        if not geometry_supported:
            self._telemetry_observations += 1
            self._telemetry_counts["censored_batch_blocks"] += sum(
                key is not None for _handle, _block_id, key in candidates
            )
            self._censor_reasons["unsupported_group_geometry"] += 1
        observed: set[bytes] = set()
        for _handle, _block_id, key in candidates:
            if key is None:
                continue
            content_id = self.content_id(key)
            if content_id in observed:
                continue
            observed.add(content_id)
            externality = (
                self.index.closure_externality(content_id, "gpu")
                if geometry_supported
                and self._request_metadata_unavailable_reason is None
                else None
            )
            available = bool(externality is not None and externality.available)
            self._telemetry_observations += 1
            self._telemetry_counts["candidate_records"] += 1
            if available and externality is not None:
                self._telemetry_counts["available_candidate_records"] += 1
                self._successor_histograms["successor_groups"][
                    externality.successor_groups
                ] += 1
                self._successor_histograms["successor_tokens"][
                    externality.successor_tokens
                ] += 1
                self._successor_histograms["successor_bytes"][
                    externality.successor_bytes
                ] += 1
            else:
                reason = self._request_metadata_unavailable_reason or (
                    "unsupported_group_geometry"
                    if externality is None
                    else externality.reason
                )
                if reason:
                    self._censor_reasons[str(reason)] += 1

    def censor_gpu_candidates(
        self,
        request_id: str,
        *,
        candidate_count: int,
        reason: str,
    ) -> None:
        self._telemetry_observations += 1
        self._telemetry_counts["censored_batch_blocks"] += int(
            candidate_count
        )
        self._censor_reasons[str(reason)] += 1

    def close_gpu_decision(
        self,
        request_id: str,
        selected_keys: Sequence[OffloadKey],
        applied_keys: Sequence[OffloadKey],
    ) -> None:
        if request_id in self._pending_gpu_decisions:
            self._pending_gpu_decisions.remove(request_id)
            self._telemetry_observations += 1
            self._telemetry_counts["actions"] += 1
            if tuple(selected_keys) != tuple(applied_keys):
                self._telemetry_counts[
                    "selected_applied_mismatches"
                ] += 1

    def reset(self) -> None:
        self.index.reset()
        self.residency_versions.clear()
        self._requests.clear()
        self._request_table_overflow = False
        self._request_metadata_count = 0
        self._request_metadata_unavailable_reason = None
        self._tier_states.clear()
        self._tier_epochs.update({"gpu": 0, "cpu": 0, "ssd": 0})
        self._pending_gpu_decisions.clear()
        self._gpu_access_staged.clear()
        with self._deferred_lock:
            self._deferred_events.clear()
            self._deferred_overflow = False


__all__ = ["PrefixClosureAdapter"]
