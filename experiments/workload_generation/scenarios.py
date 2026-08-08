"""Canonical growing and guardrail points used by native cache experiments."""

from __future__ import annotations

import random

from .model import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    TierCapacitySpec,
    WorkloadPointSpec,
)


BLOCK_TOKENS = 16
OUTPUT_TOKENS = 32
CAPACITY_PREFIX_BLOCKS = 240


def _pool(point_id: str, capacity_blocks: int = 455) -> ResourcePoolSpec:
    # block_bytes is one in the workload IR, so this is an abstract block budget.
    return ResourcePoolSpec(f"{point_id}-pool", capacity_blocks, ("model-a",))


def _flat_nodes(labels: tuple[str, ...], blocks: int = 240) -> tuple[ContentNode, ...]:
    return tuple(ContentNode(label, None, blocks) for label in labels)


def _flat_requests(
    point_id: str,
    scenario: str,
    phases: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[RequestSpec, ...]:
    rows: list[RequestSpec] = []
    for phase, leaves in phases:
        for leaf in leaves:
            rows.append(
                RequestSpec(
                    request_id=f"{point_id}-{len(rows):04d}",
                    timestamp=float(len(rows)),
                    leaf_id=leaf,
                    suffix_blocks=4,
                    output_tokens=OUTPUT_TOKENS,
                    phase=phase,
                    scenario=scenario,
                    tenant_id="-".join(leaf.split("-", 2)[:2]),
                )
            )
    return tuple(rows)


def _conversation_chain(
    session: str,
    turns: int,
    *,
    root_blocks: int = 48,
    extension_blocks: int = 16,
) -> tuple[ContentNode, ...]:
    nodes: list[ContentNode] = []
    parent: str | None = None
    for turn in range(1, turns + 1):
        node_id = f"{session}-turn-{turn:02d}"
        nodes.append(
            ContentNode(
                node_id,
                parent,
                root_blocks if turn == 1 else extension_blocks,
            )
        )
        parent = node_id
    return tuple(nodes)


def _append_growing_turn(
    rows: list[RequestSpec],
    *,
    point_id: str,
    scenario: str,
    session: str,
    turn: int,
    phase: str,
) -> None:
    rows.append(
        RequestSpec(
            request_id=f"{point_id}-{session}-turn-{turn:02d}",
            timestamp=float(len(rows)),
            leaf_id=f"{session}-turn-{turn:02d}",
            suffix_blocks=4,
            output_tokens=OUTPUT_TOKENS,
            phase=phase,
            scenario=scenario,
            tenant_id=session,
            parent_request_id=(
                f"{point_id}-{session}-turn-{turn - 1:02d}"
                if turn > 1
                else None
            ),
        )
    )


def _point(
    point_id: str,
    role: str,
    scenario: str,
    nodes: tuple[ContentNode, ...],
    requests: tuple[RequestSpec, ...],
    description: str,
    *,
    capacity_blocks: int = 455,
    tier_capacity: TierCapacitySpec | None = None,
) -> WorkloadPointSpec:
    result = WorkloadPointSpec(
        point_id,
        role,
        BLOCK_TOKENS,
        nodes,
        requests,
        _pool(point_id, capacity_blocks),
        description,
        tier_capacity,
    )
    result.validate()
    return result


def build_tier_growing_point() -> WorkloadPointSpec:
    point_id = "tier-growing-recall"
    scenario = "tier_growing"
    gpu_sessions = ("tier-gpu-a", "tier-gpu-b")
    cpu_sessions = ("tier-cpu-c", "tier-cpu-d")
    ssd_sessions = ("tier-ssd-e", "tier-ssd-f")
    turn_counts = {
        gpu_sessions[0]: 9,
        gpu_sessions[1]: 9,
        cpu_sessions[0]: 9,
        cpu_sessions[1]: 9,
        ssd_sessions[0]: 6,
        ssd_sessions[1]: 6,
    }
    nodes = tuple(
        node
        for session, turns in turn_counts.items()
        for node in _conversation_chain(
            session,
            turns,
            root_blocks=32,
            extension_blocks=8,
        )
    )
    rows: list[RequestSpec] = []

    def append_pair(
        sessions: tuple[str, str],
        *,
        turns: range,
        phase: str,
    ) -> None:
        for turn in turns:
            for session in sessions:
                _append_growing_turn(
                    rows,
                    point_id=point_id,
                    scenario=scenario,
                    session=session,
                    turn=turn,
                    phase=phase,
                )

    append_pair(
        gpu_sessions,
        turns=range(1, 6),
        phase="gpu-fit",
    )
    append_pair(
        cpu_sessions,
        turns=range(1, 10),
        phase="cpu-spill",
    )
    append_pair(
        ssd_sessions,
        turns=range(1, 7),
        phase="ssd-spill",
    )
    append_pair(
        gpu_sessions,
        turns=range(6, 10),
        phase="recall",
    )
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=160,
        ssd_blocks=256,
        expected_zone_by_phase=(
            ("gpu-fit", "gpu"),
            ("cpu-spill", "cpu"),
            ("ssd-spill", "ssd"),
            ("recall", "ssd"),
        ),
    )
    return _point(
        point_id,
        "adaptability",
        scenario,
        nodes,
        tuple(rows),
        "Growing pairs cross explicit nominal GPU, CPU, and SSD pressure zones.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
    )


def build_conversation_growing_point() -> WorkloadPointSpec:
    point_id = "conversation-growing-recall"
    nodes = (
        *_conversation_chain("session-a", 12),
        *_conversation_chain("session-b", 12),
        *_conversation_chain("session-c", 10),
    )
    rows: list[RequestSpec] = []

    def append(session: str, turn: int, phase: str) -> None:
        request_id = f"{point_id}-{session}-turn-{turn:02d}"
        rows.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(len(rows)),
                leaf_id=f"{session}-turn-{turn:02d}",
                suffix_blocks=4,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario="conversation_growing",
                tenant_id=session,
                parent_request_id=(
                    f"{point_id}-{session}-turn-{turn - 1:02d}" if turn > 1 else None
                ),
            )
        )

    for turn in range(1, 7):
        append("session-a", turn, "learn")
        append("session-b", turn, "learn")
    for turn in range(1, 11):
        append("session-c", turn, "shift")
    for turn in range(7, 13):
        append("session-a", turn, "recall")
        append("session-b", turn, "recall")
    return _point(
        point_id,
        "adaptability",
        "conversation_growing",
        tuple(nodes),
        tuple(rows),
        "Interleaved growing sessions, interfering session, then paused-session continuation.",
    )


def build_agent_branching_point() -> WorkloadPointSpec:
    point_id = "agent-branching-recall"
    nodes = (
        ContentNode("agent-root", None, 64),
        ContentNode("agent-search", "agent-root", 24),
        ContentNode("agent-deploy", "agent-root", 24),
        ContentNode("agent-search-failed", "agent-search", 20),
        ContentNode("agent-deploy-failed", "agent-deploy", 20),
        ContentNode("agent-search-retry", "agent-search-failed", 16),
        ContentNode("agent-deploy-retry", "agent-deploy-failed", 16),
        *_flat_nodes(tuple(f"tool-noise-{index}" for index in range(8)), 72),
    )
    specs = (
        ("root", "agent-root", "learn", None),
        ("search", "agent-search", "learn", "root"),
        ("deploy", "agent-deploy", "learn", "root"),
        ("search-failed", "agent-search-failed", "learn", "search"),
        ("deploy-failed", "agent-deploy-failed", "learn", "deploy"),
        *((f"noise-{index}", f"tool-noise-{index}", "shift", None) for index in range(8)),
        ("search-retry", "agent-search-retry", "recall", "search-failed"),
        ("deploy-retry", "agent-deploy-retry", "recall", "deploy-failed"),
    )
    rows = tuple(
        RequestSpec(
            request_id=f"{point_id}-{label}",
            timestamp=float(index),
            leaf_id=leaf,
            suffix_blocks=4,
            output_tokens=OUTPUT_TOKENS,
            phase=phase,
            scenario="agent_branching",
            tenant_id="agent",
            parent_request_id=(f"{point_id}-{parent}" if parent else None),
        )
        for index, (label, leaf, phase, parent) in enumerate(specs)
    )
    return _point(
        point_id,
        "adaptability",
        "agent_branching",
        nodes,
        rows,
        "Shared plan root with two tool branches, failures, pressure, and retries.",
    )


def build_low_stable_point() -> WorkloadPointSpec:
    point_id = "low-stable-long-prefix"
    leaf = "stable-prefix"
    return _point(
        point_id,
        "guardrail",
        "low_stable",
        _flat_nodes((leaf,), 192),
        _flat_requests(point_id, "low_stable", (("stable", (leaf,) * 12),)),
        "Low-pressure stable-prefix guardrail where chain should not regress LRU.",
        capacity_blocks=1024,
    )


def build_hot_cold_scan_point() -> WorkloadPointSpec:
    point_id = "hot-cold-scan"
    hot = ("hot-a", "hot-b")
    cold = tuple(f"cold-{index:02d}" for index in range(24))
    nodes = (
        *(
            node
            for session in hot
            for node in _conversation_chain(
                session,
                12,
                root_blocks=48,
                extension_blocks=8,
            )
        ),
        *_flat_nodes(cold, 80),
    )
    rows: list[RequestSpec] = []
    hot_turns = {session: 0 for session in hot}
    rng = random.Random(20260808)
    event_kinds = ["hot"] * 24 + ["cold"] * 24
    hot_schedule = [*hot] * 12
    cold_schedule = list(cold)
    rng.shuffle(event_kinds)
    rng.shuffle(hot_schedule)
    rng.shuffle(cold_schedule)
    hot_index = cold_index = 0
    for event_kind in event_kinds:
        if event_kind == "hot":
            session = hot_schedule[hot_index]
            hot_index += 1
            hot_turns[session] += 1
            _append_growing_turn(
                rows,
                point_id=point_id,
                scenario="hot_cold_scan",
                session=session,
                turn=hot_turns[session],
                phase="stable",
            )
        else:
            leaf = cold_schedule[cold_index]
            cold_index += 1
            rows.append(
                RequestSpec(
                    request_id=f"{point_id}-{leaf}",
                    timestamp=float(len(rows)),
                    leaf_id=leaf,
                    suffix_blocks=4,
                    output_tokens=OUTPUT_TOKENS,
                    phase="stable",
                    scenario="hot_cold_scan",
                    tenant_id="cold-scan",
                )
            )
    return _point(
        point_id,
        "guardrail",
        "hot_cold_scan",
        tuple(nodes),
        tuple(rows),
        "Two growing hot sessions mixed reproducibly with 24 one-shot cold prefixes.",
    )


def build_gradual_drift_point() -> WorkloadPointSpec:
    point_id = "gradual-drift"
    old = ("drift-old-a", "drift-old-b")
    new = ("drift-new-c", "drift-new-d")
    session_turns = {
        old[0]: 10,
        old[1]: 9,
        new[0]: 11,
        new[1]: 10,
    }
    nodes = tuple(
        node
        for session, turns in session_turns.items()
        for node in _conversation_chain(
            session,
            turns,
            root_blocks=64,
            extension_blocks=12,
        )
    )
    rows: list[RequestSpec] = []
    turns_seen = {session: 0 for session in session_turns}
    family_seen = {"old": 0, "new": 0}
    mixes = ((6, 2), (4, 4), (2, 6), (1, 7), (6, 2))
    names = ("learn", "transition-1", "transition-2", "shift", "recall")
    for phase, (old_count, new_count) in zip(names, mixes, strict=True):
        old_seen = new_seen = 0
        for _ in range(old_count + new_count):
            choose_old = old_seen < old_count and (
                new_seen >= new_count or old_seen / old_count <= new_seen / new_count
            )
            family = old if choose_old else new
            if choose_old:
                family_name = "old"
                old_seen += 1
            else:
                family_name = "new"
                new_seen += 1
            session = family[family_seen[family_name] % 2]
            family_seen[family_name] += 1
            turns_seen[session] += 1
            _append_growing_turn(
                rows,
                point_id=point_id,
                scenario="gradual_drift",
                session=session,
                turn=turns_seen[session],
                phase=phase,
            )
    return _point(
        point_id,
        "adaptability",
        "gradual_drift",
        nodes,
        tuple(rows),
        "Four growing sessions gradually migrate from old to new, then partially return.",
    )


def build_capacity_point(total_blocks: int) -> WorkloadPointSpec:
    """Build one learn/shift/recall member of the canonical capacity family."""
    if total_blocks < 960 or total_blocks % CAPACITY_PREFIX_BLOCKS:
        raise ValueError("capacity total blocks must be a multiple of 240 at least 960")
    prefix_count = total_blocks // CAPACITY_PREFIX_BLOCKS
    learn_count = (prefix_count + 1) // 2
    shift_count = prefix_count // 2
    point_id = f"canonical-capacity-{total_blocks}-blocks"
    learn = tuple(f"capacity-learn-{index}" for index in range(learn_count))
    shift = tuple(f"capacity-shift-{index}" for index in range(shift_count))

    def hot_cold_order(leaves: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            leaves[index]
            for cold in range(1, len(leaves))
            for index in (0, 0, cold, cold)
        )

    learn_order = hot_cold_order(learn)
    shift_order = hot_cold_order(shift)
    return _point(
        point_id,
        "adaptability",
        "canonical_capacity",
        _flat_nodes((*learn, *shift)),
        _flat_requests(
            point_id,
            "canonical_capacity",
            (
                ("learn", learn_order),
                ("shift", shift_order),
                ("recall", learn_order),
            ),
        ),
        (
            f"Learn/shift/recall capacity point with {prefix_count} unique prefixes "
            f"and {total_blocks} total unique prefix blocks."
        ),
    )


def build_native_workloads() -> tuple[WorkloadPointSpec, ...]:
    return (
        build_tier_growing_point(),
        build_conversation_growing_point(),
        build_agent_branching_point(),
        build_low_stable_point(),
        build_hot_cold_scan_point(),
        build_gradual_drift_point(),
    )


__all__ = [
    "BLOCK_TOKENS",
    "CAPACITY_PREFIX_BLOCKS",
    "build_capacity_point",
    "build_native_workloads",
]
