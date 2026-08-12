"""Physical continuous-prefix reuse reduction."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.saver.engine.regret2 import (
    REGRET2_EXPERTS,
    Regret2Engine,
    Regret2Plan,
)
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
)


SCHEMA_VERSION = "saver.physical-prefix-reuse.v1"
EXTERNAL_SOURCES = {"cpu_primary", "ssd_promotion"}


def _invalid(request_id: str, reason: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "valid": False,
        "invalid_reasons": [reason],
        "eligible_tokens": None,
        "continuous_reused_tokens": None,
        "ordinary_reused_tokens": None,
        "first_gap_position": None,
        "gpu_local_prefix_tokens": None,
        "external_tokens": None,
        "phase": "",
    }


def _reduce_request(
    request: Mapping[str, Any], completion: Mapping[str, Any] | None
) -> dict[str, Any]:
    request_id = str(request.get("request_id") or "")
    block_tokens = int(request.get("block_tokens", 0) or 0)
    eligible_tokens = int(request.get("eligible_tokens", 0) or 0)
    gpu_tokens = int(request.get("gpu_local_prefix_tokens", 0) or 0)
    expected_groups = int(request.get("expected_kv_groups", 0) or 0)
    if (
        not request_id
        or block_tokens <= 0
        or eligible_tokens < 0
        or eligible_tokens % block_tokens
        or gpu_tokens < 0
        or gpu_tokens > eligible_tokens
        or gpu_tokens % block_tokens
        or expected_groups <= 0
    ):
        return _invalid(request_id, "request_geometry_invalid")
    if request.get("output_correct") is not True:
        return _invalid(request_id, "output_not_verified")

    eligible_blocks = eligible_tokens // block_tokens
    gpu_blocks = gpu_tokens // block_tokens
    external_positions: set[int] = set()
    if completion is not None:
        if (
            completion.get("request_id") != request_id
            or completion.get("success") is not True
            or completion.get("payload_complete") is not True
            or completion.get("gpu_load_completed") is not True
            or int(completion.get("expected_kv_groups", 0) or 0) != expected_groups
        ):
            return _invalid(request_id, "gpu_load_not_completed")
        by_position: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for pair in completion.get("key_position_pairs", []):
            if not isinstance(pair, Mapping):
                return _invalid(request_id, "key_position_pair_invalid")
            try:
                position = int(pair["logical_position"])
                group_index = int(pair["group_index"])
                source = str(pair["source"])
            except (KeyError, TypeError, ValueError):
                return _invalid(request_id, "key_position_pair_invalid")
            if position < 0 or group_index < 0 or source not in EXTERNAL_SOURCES:
                return _invalid(request_id, "key_position_pair_invalid")
            by_position[position].append(pair)
        expected = set(range(expected_groups))
        for position, group in by_position.items():
            if (
                position >= eligible_blocks
                or len(group) != expected_groups
                or {int(item["group_index"]) for item in group} != expected
                or len({item["source"] for item in group}) != 1
            ):
                return _invalid(request_id, "incomplete_or_mixed_kv_group")
            external_positions.add(position)

    first_gap = gpu_blocks
    while first_gap in external_positions:
        first_gap += 1
    external_tokens = len(external_positions) * block_tokens
    return {
        "request_id": request_id,
        "valid": True,
        "invalid_reasons": [],
        "eligible_tokens": eligible_tokens,
        "continuous_reused_tokens": min(first_gap, eligible_blocks) * block_tokens,
        "ordinary_reused_tokens": gpu_tokens + external_tokens,
        "first_gap_position": None if first_gap >= eligible_blocks else first_gap,
        "gpu_local_prefix_tokens": gpu_tokens,
        "external_tokens": external_tokens,
        "phase": str(request.get("phase") or "unknown"),
    }


def _aggregate(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = bool(items) and all(item["valid"] for item in items)
    eligible = sum(int(item["eligible_tokens"]) for item in items if item["valid"])
    continuous = sum(
        int(item["continuous_reused_tokens"]) for item in items if item["valid"]
    )
    ordinary = sum(
        int(item["ordinary_reused_tokens"]) for item in items if item["valid"]
    )
    return {
        "valid": valid,
        "request_count": len(items),
        "eligible_tokens": eligible if valid else None,
        "continuous_reused_tokens": continuous if valid else None,
        "continuous_reuse_rate": continuous / eligible if valid and eligible else None,
        "ordinary_reused_tokens": ordinary if valid else None,
        "ordinary_reuse_rate": ordinary / eligible if valid and eligible else None,
    }


def build_physical_prefix_reuse(
    *,
    requests: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reduce one native run from GPU-local and completed external loads."""
    completion_by_request: dict[str, Mapping[str, Any]] = {}
    duplicate_completions: set[str] = set()
    for item in completions:
        if not isinstance(item, Mapping):
            continue
        request_id = str(item.get("request_id") or "")
        if request_id in completion_by_request:
            duplicate_completions.add(request_id)
        completion_by_request[request_id] = item
    per_request = [
        _reduce_request(
            request,
            completion_by_request.get(str(request.get("request_id") or "")),
        )
        for request in requests
    ]
    for item in per_request:
        if item["request_id"] in duplicate_completions:
            phase = item["phase"]
            item.update(_invalid(item["request_id"], "duplicate_external_completion"))
            item["phase"] = phase
    aggregate = _aggregate(per_request)
    phases = {
        phase: _aggregate([item for item in per_request if item["phase"] == phase])
        for phase in dict.fromkeys(item["phase"] for item in per_request)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": aggregate["valid"],
        "invalid_reasons": [
            f"{item['request_id']}:{reason}"
            for item in per_request
            for reason in item["invalid_reasons"]
        ],
        "request_count": len(requests),
        "valid_request_count": sum(item["valid"] for item in per_request),
        "eligible_tokens": aggregate["eligible_tokens"],
        "continuous_reused_tokens": aggregate["continuous_reused_tokens"],
        "continuous_reuse_rate": aggregate["continuous_reuse_rate"],
        "ordinary_reused_tokens": aggregate["ordinary_reused_tokens"],
        "ordinary_reuse_rate": aggregate["ordinary_reuse_rate"],
        "by_phase": phases,
        "per_request": per_request,
    }


REPLAY_POLICIES = ("lru", "last-copy", "current-chain", "regret2", "oracle")
REPLAY_TIERS = ("gpu", "cpu", "ssd", "recompute")


@dataclass(frozen=True)
class OfflineReplayConfig:
    """Small logical replay geometry shared by all policy runs."""

    gpu_blocks: int = 160
    cpu_blocks: int = 192
    ssd_blocks: int = 224
    block_tokens: int = 16
    capacity_blocks: int | None = None
    regret2_feedback_semantics: str = "v2"

    def capacities(self) -> dict[str, int]:
        if self.capacity_blocks is not None:
            return {"gpu": int(self.capacity_blocks), "cpu": 0, "ssd": 0}
        return {
            "gpu": int(self.gpu_blocks),
            "cpu": int(self.cpu_blocks),
            "ssd": int(self.ssd_blocks),
        }


def _replay_event_rows(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    previous_time = -1
    for index, source in enumerate(events):
        row = dict(source)
        sequence = int(row.get("event_seq", index))
        if sequence != index:
            raise ValueError("replay event sequence must be contiguous")
        event_time = int(row.get("event_time_us", row.get("arrival_offset_us", index)))
        if event_time < previous_time:
            raise ValueError("replay event time must be monotonic")
        logical_id = str(row.get("logical_content_id") or row.get("content_id") or "")
        if not logical_id:
            raise ValueError("replay event needs a logical content id")
        token_count = int(row.get("token_count", row.get("block_tokens", 0)) or 0)
        if token_count <= 0:
            raise ValueError("replay event token count must be positive")
        row.update(
            {
                "event_seq": sequence,
                "event_time_us": event_time,
                "logical_content_id": logical_id,
                "token_count": token_count,
                "logical_bytes": int(row.get("logical_bytes", 1) or 1),
                "phase": str(row.get("phase") or "phase-0"),
                "window_id": str(row.get("window_id") or row.get("phase") or "phase-0"),
                "request_id": str(row.get("request_id") or f"request-{index}"),
                "request_index": int(row.get("request_index", index)),
            }
        )
        previous_time = event_time
        rows.append(row)
    return rows


def _window_contract(
    events: Sequence[Mapping[str, Any]],
    scored_windows: Sequence[Mapping[str, Any]] | None,
) -> dict[str, bool]:
    if scored_windows is None:
        return {
            str(row.get("window_id") or row.get("phase") or "phase-0"): True
            for row in events
        }
    return {
        str(window.get("window_id")): bool(window.get("score", True))
        for window in scored_windows
    }


def _new_source_counts() -> dict[str, dict[str, int]]:
    return {
        source: {"events": 0, "tokens": 0}
        for source in REPLAY_TIERS
    }


def _metric_snapshot(
    *,
    eligible_tokens: int,
    physical_tokens: int,
    recovery_tokens: int,
    recompute_tokens: int,
    sources: Mapping[str, Mapping[str, int]],
    continuous_sources: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    return {
        "eligible_tokens": eligible_tokens,
        "physical_reused_tokens": physical_tokens,
        "recovery_tokens": recovery_tokens,
        "recomputed_tokens": recompute_tokens,
        "R_phys": physical_tokens / eligible_tokens if eligible_tokens else None,
        "external_recovery_rate": (
            recovery_tokens / eligible_tokens if eligible_tokens else None
        ),
        "r_phys": physical_tokens / eligible_tokens if eligible_tokens else None,
        "tier_sources": {
            source: dict(values) for source, values in sources.items()
        },
        "continuous_tier_sources": {
            source: dict(values)
            for source, values in (continuous_sources or sources).items()
        },
    }


def _victim_sort_key(
    block: Mapping[str, Any],
    policy: str,
    future_positions: Mapping[str, Sequence[int]],
    event_seq: int,
) -> tuple[Any, ...]:
    content_id = str(block["logical_content_id"])
    if policy == "oracle":
        positions = future_positions.get(content_id, ())
        next_index = bisect_right(positions, event_seq)
        future = positions[next_index] if next_index < len(positions) else None
        return (
            -(future if future is not None else float("inf")),
            content_id,
        )
    if policy == "current-chain":
        return (int(block.get("access_count", 1)), int(block.get("last_access_event_seq", -1)), content_id)
    return (int(block.get("last_access_event_seq", -1)), content_id)


def _replay_policy_name(policy: str) -> str:
    aliases = {
        "last_copy": "last-copy",
        "current_chain": "current-chain",
        "belady": "oracle",
    }
    normalized = aliases.get(str(policy), str(policy))
    if normalized not in REPLAY_POLICIES:
        raise ValueError(f"unknown offline replay policy: {policy}")
    return normalized


def replay_event_stream(
    events: Sequence[Mapping[str, Any]],
    *,
    policy: str = "lru",
    config: OfflineReplayConfig | None = None,
    capacity_blocks: int | None = None,
    gpu_blocks: int | None = None,
    cpu_blocks: int | None = None,
    ssd_blocks: int | None = None,
    scored_windows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replay one immutable event stream through all offline policy choices.

    State is logical and tiered: GPU hits are local, CPU/SSD hits are
    physical recovery sources, and absent blocks are recompute.  The stream
    is never reshaped per policy, and scored windows only affect aggregation.
    """
    policy_name = _replay_policy_name(policy)
    if config is None:
        config = OfflineReplayConfig(
            gpu_blocks=160 if gpu_blocks is None else gpu_blocks,
            cpu_blocks=192 if cpu_blocks is None else cpu_blocks,
            ssd_blocks=224 if ssd_blocks is None else ssd_blocks,
            capacity_blocks=capacity_blocks,
        )
    rows = _replay_event_rows(events)
    capacities = config.capacities()
    if any(value < 0 for value in capacities.values()) or not capacities["gpu"]:
        raise ValueError("offline replay needs a positive GPU or single-tier capacity")
    score_by_window = _window_contract(rows, scored_windows)

    resident: dict[str, OrderedDict[str, dict[str, Any]]] = {
        tier: OrderedDict() for tier in ("gpu", "cpu", "ssd")
    }
    location: dict[str, str] = {}
    access_count: dict[str, int] = defaultdict(int)
    last_access: dict[str, int] = {}
    future_positions: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        future_positions[str(row["logical_content_id"])].append(int(row["event_seq"]))
    regret2_engine = Regret2Engine()
    regret2_candidates = ResidentCandidateIndex(("gpu", "cpu", "ssd"))
    decisions: list[dict[str, Any]] = []
    source_counts = _new_source_counts()
    scored_source_counts = _new_source_counts()
    continuous_source_counts = _new_source_counts()
    window_counts: dict[str, dict[str, Any]] = {}
    physical_tokens = recovery_tokens = recompute_tokens = eligible_tokens = 0
    ordinary_physical_tokens = ordinary_recovery_tokens = 0
    all_physical_tokens = all_recovery_tokens = all_recompute_tokens = 0
    first_scored_event_seq = next(
        (
            int(row["event_seq"])
            for row in rows
            if score_by_window.get(str(row["window_id"]), True)
        ),
        None,
    )
    pre_score_feedback_count = 0
    post_score_feedback_count = 0
    logical_hits = logical_misses = 0
    active_request_id: str | None = None
    active_request_contents: set[str] = set()
    request_prefix_open = True
    reuse_count: dict[str, int] = defaultdict(int)
    finished_owners: dict[str, int] = defaultdict(int)
    token_start: dict[str, int] = {}
    last_access_step: dict[str, int] = {}
    content_epoch: dict[str, int] = {}
    next_content_epoch = 0

    def fallback_snapshot(tier: str) -> tuple[str, float]:
        if tier == "gpu" and capacities["cpu"] > 0:
            return "cpu_primary", 0.25
        if tier in {"gpu", "cpu"} and capacities["ssd"] > 0:
            return "ssd_promotion", 0.65
        return "recompute", 1.0

    def replay_plan(
        expert: str, tier: str, plan: Any
    ) -> Regret2Plan:
        logical_ids = tuple(str(item) for item in plan.logical_content_ids)
        source, cost = fallback_snapshot(tier)
        return Regret2Plan(
            expert,
            tuple(content_bytes(content_id) for content_id in logical_ids),
            tuple(candidate.release_units for candidate in plan.candidates),
            tuple(content_epoch.get(content_id) for content_id in logical_ids),
            tuple(source for _content_id in logical_ids),
            tuple(cost for _content_id in logical_ids),
        )

    def content_bytes(content_id: str) -> bytes:
        return content_id.encode("utf-8")

    def resident_value(content_id: str) -> ResidentValue:
        return ResidentValue(
            reuse_count=reuse_count[content_id],
            request_seen_count=(
                finished_owners[content_id]
                + int(content_id in active_request_contents)
            ),
            token_start=token_start.get(content_id, 0),
            last_access_step=last_access_step.get(content_id, 0),
        )

    def finish_active_request(event_seq: int) -> None:
        nonlocal pre_score_feedback_count, post_score_feedback_count
        contents = tuple(active_request_contents)
        active_request_contents.clear()
        for content_id in contents:
            finished_owners[content_id] += 1
            tier = location.get(content_id)
            if tier is not None and policy_name == "regret2":
                regret2_candidates.refresh_member(
                    tier,
                    content_id,
                    0,
                    resident_value(content_id),
                )
        if policy_name != "regret2" or active_request_id is None:
            return
        commit = regret2_engine.finish_request(
            active_request_id,
            commit_allowed=True,
        )
        if first_scored_event_seq is None or event_seq < first_scored_event_seq:
            pre_score_feedback_count += commit.feedback_updates
        else:
            post_score_feedback_count += commit.feedback_updates

    def window_bucket(window_id: str) -> dict[str, Any]:
        if window_id not in window_counts:
            window_counts[window_id] = {
                "window_id": window_id,
                "score": score_by_window.get(window_id, True),
                "eligible_tokens": 0,
                "physical_reused_tokens": 0,
                "recovery_tokens": 0,
                "recomputed_tokens": 0,
                "tier_sources": _new_source_counts(),
                "continuous_tier_sources": _new_source_counts(),
            }
        return window_counts[window_id]

    def choose_victim(
        tier: str, event_seq: int, request_id: str
    ) -> tuple[str, str | None, dict[str, str], int | None, bool]:
        candidates = list(resident[tier].values())
        if not candidates:
            raise RuntimeError(f"no {tier} resident candidate for replay pressure")
        expert_choice: dict[str, str] = {}
        if policy_name == "regret2":
            indexed = regret2_candidates.plans(
                tier,
                1,
                lambda _candidate: True,
            )
            lru, reuse_prefix = indexed
            expert_choice = {
                REGRET2_EXPERTS[0]: str(lru.logical_content_ids[0]),
                REGRET2_EXPERTS[1]: str(
                    reuse_prefix.logical_content_ids[0]
                ),
            }
            if frozenset(lru.logical_content_ids) == frozenset(
                reuse_prefix.logical_content_ids
            ):
                return (
                    str(lru.logical_content_ids[0]),
                    None,
                    expert_choice,
                    None,
                    False,
                )
            plans = (
                replay_plan(REGRET2_EXPERTS[0], tier, lru),
                replay_plan(REGRET2_EXPERTS[1], tier, reuse_prefix),
            )
            decision = regret2_engine.select(tier, request_id, plans)
            return (
                decision.plan.logical_content_ids[0].decode("utf-8"),
                decision.expert,
                expert_choice,
                decision.token,
                True,
            )
        effective = "last-copy" if policy_name == "last-copy" else policy_name
        victim = min(
            candidates,
            key=lambda block: _victim_sort_key(block, effective, future_positions, event_seq),
        )
        return str(victim["logical_content_id"]), None, expert_choice, None, False

    def remove_block(tier: str, content_id: str) -> dict[str, Any]:
        block = resident[tier].pop(content_id)
        location.pop(content_id, None)
        if policy_name == "regret2":
            regret2_candidates.retire_member(
                tier,
                content_id,
                0,
                content_id,
            )
        return block

    def place_in_tier(block: dict[str, Any], tier: str, event_seq: int) -> None:
        del event_seq
        content_id = str(block["logical_content_id"])
        resident[tier][content_id] = block
        location[content_id] = tier
        if policy_name == "regret2":
            regret2_candidates.publish_member(
                tier,
                content_id,
                0,
                content_id,
                1,
                resident_value(content_id),
            )

    def touch_block(tier: str, content_id: str) -> None:
        if policy_name != "regret2":
            return
        regret2_candidates.refresh_member(
            tier,
            content_id,
            0,
            resident_value(content_id),
        )
        regret2_candidates.touch(tier, content_id)

    def make_room(tier: str, event_seq: int, request_id: str) -> bool:
        capacity = capacities[tier]
        if capacity <= 0:
            return False
        next_tier = {"gpu": "cpu", "cpu": "ssd", "ssd": None}[tier]
        while len(resident[tier]) >= capacity:
            (
                victim_id,
                chosen_expert,
                expert_choice,
                regret2_token,
                disagreement,
            ) = choose_victim(tier, event_seq, request_id)
            victim = remove_block(tier, victim_id)
            applied = None
            if regret2_token is not None:
                applied = regret2_engine.close_applied(
                    regret2_token,
                    (content_bytes(victim_id),),
                    (1,),
                )
            destination = None
            if next_tier is not None and make_room(
                next_tier,
                event_seq,
                request_id,
            ):
                destination = next_tier
                place_in_tier(victim, destination, event_seq)
            decisions.append(
                {
                    "event_seq": event_seq,
                    "request_id": request_id,
                    "tier": tier,
                    "selected_logical_ids": [victim_id],
                    "applied_logical_ids": [victim_id],
                    "action": "demote" if destination else "drop",
                    "destination": destination,
                    "policy": policy_name,
                    "chosen_expert": chosen_expert,
                    "expert_choice": expert_choice,
                    "learning_eligible": disagreement,
                    "regret2_token": regret2_token,
                    "regret2_applied": applied,
                }
            )
        return True

    def make_room_for_gpu(event_seq: int, request_id: str) -> None:
        if policy_name == "regret2":
            make_room("gpu", event_seq, request_id)
            return
        while len(resident["gpu"]) >= capacities["gpu"]:
            victim_id, _, _, _, _ = choose_victim(
                "gpu", event_seq, request_id
            )
            victim = remove_block("gpu", victim_id)
            destination = None
            if capacities["cpu"] > len(resident["cpu"]):
                destination = "cpu"
            else:
                while (
                    len(resident["cpu"]) >= capacities["cpu"]
                    and resident["cpu"]
                ):
                    cpu_id, _, _, _, _ = choose_victim(
                        "cpu", event_seq, request_id
                    )
                    cpu_block = remove_block("cpu", cpu_id)
                    if capacities["ssd"] > len(resident["ssd"]):
                        place_in_tier(cpu_block, "ssd", event_seq)
                    else:
                        decisions.append(
                            {
                                "event_seq": event_seq,
                                "tier": "ssd",
                                "selected_logical_ids": [cpu_id],
                                "action": "drop",
                                "policy": policy_name,
                            }
                        )
                if capacities["cpu"] > len(resident["cpu"]):
                    destination = "cpu"
            if destination is not None:
                place_in_tier(victim, destination, event_seq)
            decisions.append(
                {
                    "event_seq": event_seq,
                    "tier": "gpu",
                    "selected_logical_ids": [victim_id],
                    "action": "demote" if destination else "drop",
                    "destination": destination,
                    "policy": policy_name,
                    "chosen_expert": None,
                    "expert_choice": {},
                    "learning_eligible": False,
                }
            )

    for row in rows:
        event_seq = int(row["event_seq"])
        content_id = str(row["logical_content_id"])
        tokens = int(row["token_count"])
        window_id = str(row["window_id"])
        bucket = window_bucket(window_id)
        request_id = str(row["request_id"])
        if request_id != active_request_id:
            if active_request_id is not None:
                finish_active_request(event_seq - 1)
            active_request_id = request_id
            request_prefix_open = True
        active_request_contents.add(content_id)
        token_start[content_id] = int(row.get("token_start", 0) or 0)
        last_access_step[content_id] = int(row["request_index"])
        if access_count[content_id] > 0:
            reuse_count[content_id] += 1
        access_count[content_id] += 1
        if score_by_window.get(window_id, True):
            bucket["eligible_tokens"] += tokens
            eligible_tokens += tokens

        source = location.get(content_id)
        if policy_name == "regret2":
            feedback_source = {
                "gpu": "gpu_primary",
                "cpu": "cpu_primary",
                "ssd": "ssd_promotion",
                None: "recompute",
            }[source]
            if config.regret2_feedback_semantics == "v1":
                regret2_engine.observe_recall(
                    request_id,
                    content_bytes(content_id),
                    source=feedback_source,
                )
            else:
                regret2_engine.observe_access(
                    request_id,
                    content_bytes(content_id),
                    source=feedback_source,
                    cost={
                        "gpu_primary": 0.0,
                        "cpu_primary": 0.25,
                        "ssd_promotion": 0.65,
                        "recompute": 1.0,
                    }[feedback_source],
                    epoch=content_epoch.get(content_id),
                    access_tier=source or "gpu",
                )
        if source is None:
            next_content_epoch += 1
            content_epoch[content_id] = next_content_epoch
            logical_misses += 1
            all_recompute_tokens += tokens
            if score_by_window.get(window_id, True):
                recompute_tokens += tokens
            source_name = "recompute"
            make_room_for_gpu(event_seq, request_id)
            block = {
                "logical_content_id": content_id,
                "logical_bytes": int(row["logical_bytes"]),
                "token_count": tokens,
                "last_access_event_seq": event_seq,
                "access_count": 1,
            }
            place_in_tier(block, "gpu", event_seq)
        else:
            logical_hits += 1
            source_name = source
            all_physical_tokens += tokens
            if score_by_window.get(window_id, True):
                ordinary_physical_tokens += tokens
            if source in {"cpu", "ssd"}:
                all_recovery_tokens += tokens
                if score_by_window.get(window_id, True):
                    ordinary_recovery_tokens += tokens
                block = remove_block(source, content_id)
                make_room_for_gpu(event_seq, request_id)
                block["last_access_event_seq"] = event_seq
                block["access_count"] = access_count[content_id]
                place_in_tier(block, "gpu", event_seq)
            else:
                block = resident["gpu"][content_id]
                resident["gpu"].move_to_end(content_id)
                block["last_access_event_seq"] = event_seq
                block["access_count"] = access_count[content_id]
                touch_block("gpu", content_id)
        continuous_event = source_name != "recompute" and request_prefix_open
        if source_name == "recompute":
            request_prefix_open = False
        if score_by_window.get(window_id, True) and continuous_event:
            physical_tokens += tokens
            if source_name in {"cpu", "ssd"}:
                recovery_tokens += tokens
        last_access[content_id] = event_seq
        source_counts[source_name]["events"] += 1
        source_counts[source_name]["tokens"] += tokens
        if score_by_window.get(window_id, True):
            scored_source_counts[source_name]["events"] += 1
            scored_source_counts[source_name]["tokens"] += tokens
            if continuous_event or source_name == "recompute":
                continuous_source_counts[source_name]["events"] += 1
                continuous_source_counts[source_name]["tokens"] += tokens
        bucket["tier_sources"][source_name]["events"] += 1
        bucket["tier_sources"][source_name]["tokens"] += tokens
        if score_by_window.get(window_id, True):
            if continuous_event:
                bucket["physical_reused_tokens"] += tokens
            if continuous_event and source_name in {"cpu", "ssd"}:
                bucket["recovery_tokens"] += tokens
            if source_name == "recompute":
                bucket["recomputed_tokens"] += tokens
        if continuous_event:
            bucket["continuous_tier_sources"][source_name]["events"] += 1
            bucket["continuous_tier_sources"][source_name]["tokens"] += tokens

    if active_request_id is not None:
        finish_active_request(len(rows) - 1)

    # Store the source aliases used by native metrics next to tier names.
    source_counts["cpu_primary"] = dict(source_counts["cpu"])
    source_counts["ssd_promotion"] = dict(source_counts["ssd"])
    scored_source_counts["cpu_primary"] = dict(scored_source_counts["cpu"])
    scored_source_counts["ssd_promotion"] = dict(scored_source_counts["ssd"])
    continuous_source_counts["cpu_primary"] = dict(continuous_source_counts["cpu"])
    continuous_source_counts["ssd_promotion"] = dict(continuous_source_counts["ssd"])
    scored_metrics = _metric_snapshot(
        eligible_tokens=eligible_tokens,
        physical_tokens=physical_tokens,
        recovery_tokens=recovery_tokens,
        recompute_tokens=recompute_tokens,
        sources=scored_source_counts,
        continuous_sources=continuous_source_counts,
    )
    for bucket in window_counts.values():
        bucket_metrics = _metric_snapshot(
            eligible_tokens=int(bucket["eligible_tokens"]),
            physical_tokens=int(bucket["physical_reused_tokens"]),
            recovery_tokens=int(bucket["recovery_tokens"]),
            recompute_tokens=int(bucket["recomputed_tokens"]),
            sources=bucket["tier_sources"],
            continuous_sources=bucket["continuous_tier_sources"],
        )
        bucket.update(bucket_metrics)
    regret2_summary = regret2_engine.state_summary()
    feedback_count = sum(
        int(tier["feedback_updates"])
        for tier in regret2_summary["tiers"].values()
    )
    return {
        "schema_version": "saver.offline-replay.v1",
        "policy": policy_name,
        "event_count": len(rows),
        "request_count": len({str(row["request_id"]) for row in rows}),
        "logical_hits": logical_hits,
        "logical_misses": logical_misses,
        "decision_count": len(decisions),
        "decision_trace": decisions,
        "R_phys": scored_metrics["R_phys"],
        "external_recovery_rate": scored_metrics["external_recovery_rate"],
        "r_phys": scored_metrics["r_phys"],
        "eligible_tokens": eligible_tokens,
        "physical_reused_tokens": physical_tokens,
        "recovery_tokens": recovery_tokens,
        "recomputed_tokens": recompute_tokens,
        "ordinary_physical_reused_tokens": ordinary_physical_tokens,
        "ordinary_recovery_tokens": ordinary_recovery_tokens,
        "tier_sources": scored_source_counts,
        "scored_tier_sources": scored_source_counts,
        "continuous_tier_sources": continuous_source_counts,
        "all_event_tier_sources": source_counts,
        "all_event_metrics": {
            "physical_reused_tokens": all_physical_tokens,
            "recovery_tokens": all_recovery_tokens,
            "recomputed_tokens": all_recompute_tokens,
        },
        "scored_windows": list(window_counts.values()),
        "scored_metrics": scored_metrics,
        "final_resident_by_tier": {
            tier: list(resident[tier]) for tier in ("gpu", "cpu", "ssd")
        },
        "expert_disagreements": regret2_summary["disagreements"],
        "feedback_count": feedback_count,
        "pre_score_feedback_count": pre_score_feedback_count,
        "post_score_feedback_count": post_score_feedback_count,
        "expert_weights": (
            {
                tier: dict(zip(REGRET2_EXPERTS, state["weights"]))
                for tier, state in regret2_summary["tiers"].items()
            }
            if policy_name == "regret2"
            else {"last-copy": 1.0, "current-chain": 1.0}
        ),
        "regret2_state": regret2_summary,
        "regret2_feedback_semantics": (
            config.regret2_feedback_semantics
            if policy_name == "regret2"
            else None
        ),
        "regret2_cost_model": (
            "offline-fixed-gpu0-cpu0.25-ssd0.65-recompute1"
            if policy_name == "regret2"
            and config.regret2_feedback_semantics == "v2"
            else None
        ),
        "oracle": policy_name == "oracle",
    }


def replay_policies(
    events: Sequence[Mapping[str, Any]],
    *,
    policies: Sequence[str] = REPLAY_POLICIES,
    config: OfflineReplayConfig | None = None,
    scored_windows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run every requested policy over exactly the same event rows."""
    return {
        str(policy): replay_event_stream(
            events,
            policy=str(policy),
            config=config,
            scored_windows=scored_windows,
        )
        for policy in policies
    }


offline_replay = replay_event_stream


__all__ = [
    "OfflineReplayConfig",
    "REPLAY_POLICIES",
    "REPLAY_TIERS",
    "build_physical_prefix_reuse",
    "offline_replay",
    "replay_event_stream",
    "replay_policies",
]
