"""Canonical growing and guardrail points used by native cache experiments."""

from __future__ import annotations

import random
from dataclasses import replace

from .model import (
    CapacityExperimentSpec,
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    TierCapacitySpec,
    WorkloadPointSpec,
)


BLOCK_TOKENS = 16
OUTPUT_TOKENS = 32
CAPACITY_PREFIX_BLOCKS = 240


def _shared_pool(
    point_id: str,
    capacity_blocks: int,
    namespaces: tuple[str, ...],
) -> ResourcePoolSpec:
    return ResourcePoolSpec(f"{point_id}-pool", capacity_blocks, namespaces)


def _flat_nodes(labels: tuple[str, ...], blocks: int = 240) -> tuple[ContentNode, ...]:
    return tuple(ContentNode(label, None, blocks) for label in labels)


def _flat_requests(
    point_id: str,
    scenario: str,
    phases: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    suffix_blocks: int = 4,
    suffix_tokens: int | None = None,
) -> tuple[RequestSpec, ...]:
    rows: list[RequestSpec] = []
    for phase, leaves in phases:
        for leaf in leaves:
            rows.append(
                RequestSpec(
                    request_id=f"{point_id}-{len(rows):04d}",
                    timestamp=float(len(rows)),
                    leaf_id=leaf,
                    suffix_blocks=suffix_blocks,
                    output_tokens=OUTPUT_TOKENS,
                    phase=phase,
                    scenario=scenario,
                    tenant_id="-".join(leaf.split("-", 2)[:2]),
                    suffix_tokens=suffix_tokens,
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
    score_phases: tuple[str, ...] = (),
    output_probe: bool = True,
    output_probe_request_id: str | None = None,
    output_probe_expected_source: str | None = "gpu_local",
    dynamic_output_probe: bool = False,
    capacity_experiment: CapacityExperimentSpec | None = None,
    namespaces: tuple[str, ...] = ("model-a",),
    trace_kind: str = "canonical",
    session_count: int | None = None,
    epoch_count: int | None = None,
    scored_window_phases: tuple[str, ...] = (),
) -> WorkloadPointSpec:
    result = WorkloadPointSpec(
        point_id=point_id,
        role=role,
        block_tokens=BLOCK_TOKENS,
        nodes=nodes,
        requests=requests,
        resource_pool=_shared_pool(point_id, capacity_blocks, namespaces),
        description=description,
        tier_capacity=tier_capacity,
        score_phases=score_phases,
        output_probe=output_probe,
        output_probe_request_id=(
            None
            if dynamic_output_probe
            else output_probe_request_id
            or (requests[-1].request_id if output_probe else None)
        ),
        output_probe_expected_source=output_probe_expected_source,
        capacity_experiment=capacity_experiment,
        trace_kind=trace_kind,
        session_count=session_count,
        epoch_count=epoch_count,
        scored_window_phases=scored_window_phases,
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
            root_blocks=29 if session in cpu_sessions else 32,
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
        gpu_sessions,
        turns=range(6, 7),
        phase="cpu-recall",
    )
    append_pair(
        ssd_sessions,
        turns=range(1, 7),
        phase="ssd-spill",
    )
    append_pair(
        gpu_sessions,
        turns=range(7, 10),
        phase="recall",
    )
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=(
            ("gpu-fit", "gpu"),
            ("cpu-spill", "cpu"),
            ("cpu-recall", "cpu"),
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
        score_phases=("cpu-recall", "recall"),
        output_probe=True,
        output_probe_request_id=(
            "tier-growing-recall-tier-gpu-b-turn-09"
        ),
        output_probe_expected_source="any_reused",
    )


def build_conversation_growing_point() -> WorkloadPointSpec:
    point_id = "conversation-growing-recall"
    nodes = (
        *_conversation_chain(
            "session-a", 8, root_blocks=96, extension_blocks=4
        ),
        *_conversation_chain(
            "session-b", 8, root_blocks=96, extension_blocks=4
        ),
        *_conversation_chain(
            "session-c", 8, root_blocks=96, extension_blocks=4
        ),
    )
    rows: list[RequestSpec] = []

    def append(session: str, turn: int, phase: str) -> None:
        request_id = f"{point_id}-{session}-turn-{turn:02d}"
        rows.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(len(rows)),
                leaf_id=f"{session}-turn-{turn:02d}",
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario="conversation_growing",
                tenant_id=session,
                parent_request_id=(
                    f"{point_id}-{session}-turn-{turn - 1:02d}" if turn > 1 else None
                ),
            )
        )

    for turn in range(1, 8):
        append("session-a", turn, "learn")
        append("session-b", turn, "learn")
    for turn in range(1, 9):
        append("session-c", turn, "shift")
    append("session-a", 8, "recall")
    append("session-b", 8, "recall")
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=(
            ("learn", "cpu"),
            ("shift", "ssd"),
            ("recall", "ssd"),
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "conversation_growing",
        tuple(nodes),
        tuple(rows),
        "Interleaved growing sessions cross CPU pressure before an independent "
        "shift and paused-session continuation.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=("recall",),
        output_probe_request_id=(
            "conversation-growing-recall-session-b-turn-08"
        ),
        output_probe_expected_source="any_reused",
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
        *_flat_nodes(tuple(f"tool-noise-{index}" for index in range(8)), 48),
    )
    specs = (
        ("root", "agent-root", "learn", None),
        ("search", "agent-search", "learn", "root"),
        ("deploy", "agent-deploy", "learn", "root"),
        ("search-failed", "agent-search-failed", "learn", "search"),
        ("deploy-failed", "agent-deploy-failed", "learn", "deploy"),
        *(
            (f"noise-{index}", f"tool-noise-{index}", "pressure-1", None)
            for index in range(4)
        ),
        (
            "search-retry",
            "agent-search-retry",
            "feedback",
            "search-failed",
        ),
        *(
            (f"noise-{index}", f"tool-noise-{index}", "pressure-2", None)
            for index in range(4, 8)
        ),
        (
            "deploy-retry",
            "agent-deploy-retry",
            "recall",
            "deploy-failed",
        ),
    )
    rows = tuple(
        RequestSpec(
            request_id=f"{point_id}-{label}",
            timestamp=float(index),
            leaf_id=leaf,
            suffix_blocks=0,
            suffix_tokens=1,
            output_tokens=OUTPUT_TOKENS,
            phase=phase,
            scenario="agent_branching",
            tenant_id="agent",
            parent_request_id=(f"{point_id}-{parent}" if parent else None),
        )
        for index, (label, leaf, phase, parent) in enumerate(specs)
    )
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=(
            ("learn", "gpu"),
            ("pressure-1", "cpu"),
            ("feedback", "ssd"),
            ("pressure-2", "ssd"),
            ("recall", "ssd"),
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "agent_branching",
        nodes,
        rows,
        "Independent heldout with a shared plan root, two tool branches, "
        "pressure, and terminal retry barriers.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=("feedback", "recall"),
        output_probe_request_id="agent-branching-recall-deploy-retry",
        output_probe_expected_source="any_reused",
    )


def build_low_stable_point() -> WorkloadPointSpec:
    point_id = "low-stable-long-prefix"
    leaf = "stable-prefix"
    return _point(
        point_id,
        "guardrail",
        "low_stable",
        _flat_nodes((leaf,), 120),
        _flat_requests(
            point_id,
            "low_stable",
            (("stable", (leaf,) * 12),),
            suffix_blocks=0,
            suffix_tokens=1,
        ),
        "Low-pressure stable-prefix guardrail where chain should not regress LRU.",
        capacity_blocks=576,
        score_phases=("stable",),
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
        score_phases=("stable",),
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
        score_phases=("recall",),
    )


def build_high_stable_hot_cold_point() -> WorkloadPointSpec:
    point_id = "high-stable-hot-cold"
    hot = ("stable-hot-a", "stable-hot-b")
    cold = tuple(f"stable-cold-{index:02d}" for index in range(16))
    nodes = (*_flat_nodes(hot, 80), *_flat_nodes(cold, 24))
    leaves = tuple(
        leaf
        for index, cold_leaf in enumerate(cold)
        for leaf in (hot[index % 2], cold_leaf)
    )
    phases = (
        ("learn", leaves[:8]),
        ("pressure", leaves[8:24]),
        ("recall", leaves[24:]),
    )
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=(
            ("learn", "cpu"),
            ("pressure", "ssd"),
            ("recall", "ssd"),
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "high_stable_hot_cold",
        tuple(nodes),
        _flat_requests(
            point_id,
            "high_stable_hot_cold",
            phases,
            suffix_blocks=0,
            suffix_tokens=1,
        ),
        "Two fixed long hot prefixes remain reusable through a one-shot cold scan.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=("recall",),
        output_probe_request_id="high-stable-hot-cold-0030",
        output_probe_expected_source="any_reused",
    )


def build_rag_long_doc_point() -> WorkloadPointSpec:
    point_id = "rag-long-doc"
    hot = ("rag-hot-doc-a", "rag-hot-doc-b")
    cold = tuple(f"rag-cold-doc-{index:02d}" for index in range(12))
    phases = (
        ("learn", hot),
        ("shift", cold),
        ("recall", (hot[0], hot[1], hot[0], hot[1])),
    )
    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=(
            ("learn", "cpu"),
            ("shift", "ssd"),
            ("recall", "ssd"),
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "rag_long_doc",
        (*_flat_nodes(hot, 96), *_flat_nodes(cold, 30)),
        _flat_requests(
            point_id,
            "rag_long_doc",
            phases,
            suffix_blocks=0,
            suffix_tokens=1,
        ),
        "Stable long documents return after one-shot retrieval-document pressure.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=("recall",),
        output_probe_request_id="rag-long-doc-0017",
        output_probe_expected_source="any_reused",
    )


def build_multi_tenant_abrupt_recall_point() -> WorkloadPointSpec:
    point_id = "multi-tenant-abrupt-recall"
    learn = ("abrupt-a", "abrupt-b")
    shift = ("abrupt-c", "abrupt-d")

    def alternate(leaves: tuple[str, str]) -> tuple[str, ...]:
        return tuple(leaves[index % 2] for index in range(16))

    return _point(
        point_id,
        "calibration",
        "multi_tenant_abrupt_recall",
        _flat_nodes((*learn, *shift), 96),
        _flat_requests(
            point_id,
            "multi_tenant_abrupt_recall",
            (
                ("learn", alternate(learn)),
                ("shift", alternate(shift)),
                ("recall", alternate(learn)),
            ),
            suffix_blocks=0,
            suffix_tokens=1,
        ),
        "Equal-length A/B to C/D to A/B recall calibration under fixed tier pressure.",
        capacity_blocks=576,
        tier_capacity=TierCapacitySpec(
            gpu_blocks=160,
            cpu_blocks=192,
            ssd_blocks=224,
            expected_zone_by_phase=(
                ("learn", "cpu"),
                ("shift", "ssd"),
                ("recall", "ssd"),
            ),
        ),
        score_phases=("recall",),
        output_probe_request_id="multi-tenant-abrupt-recall-0047",
        output_probe_expected_source="any_reused",
    )


def build_agent_model_switch_point() -> WorkloadPointSpec:
    point_id = "agent-model-switch"
    nodes = (
        ContentNode("route-a-plan", None, 220, namespace="model-a"),
        ContentNode("route-b-plan", None, 220, namespace="model-b"),
        *tuple(
            ContentNode(
                f"route-b-noise-{index:02d}",
                None,
                96,
                namespace="model-b",
            )
            for index in range(6)
        ),
    )
    specs = (
        ("a-learn", "route-a-plan", "learn", "model-a"),
        ("b-learn", "route-b-plan", "shift", "model-b"),
        *(
            (
                f"b-noise-{index}",
                f"route-b-noise-{index:02d}",
                "shift",
                "model-b",
            )
            for index in range(6)
        ),
        ("a-recall", "route-a-plan", "recall", "model-a"),
        ("b-recall", "route-b-plan", "recall", "model-b"),
        ("a-rerecall", "route-a-plan", "recall", "model-a"),
    )
    requests = tuple(
        RequestSpec(
            request_id=f"{point_id}-{label}",
            timestamp=float(index),
            leaf_id=leaf,
            suffix_blocks=4,
            output_tokens=OUTPUT_TOKENS,
            phase=phase,
            scenario="agent_model_switch",
            tenant_id="agent",
            namespace=route,
            model_route=route,
        )
        for index, (label, leaf, phase, route) in enumerate(specs)
    )
    return _point(
        point_id,
        "adaptability",
        "agent_model_switch",
        nodes,
        requests,
        "One agent switches model routes under pressure and returns to each route.",
        score_phases=("recall",),
        namespaces=("model-a", "model-b"),
        output_probe_request_id="agent-model-switch-b-recall",
    )


def build_capacity_point(total_blocks: int) -> WorkloadPointSpec:
    """Build a fixed-shape member of the single-variable capacity family."""
    scored_root_count = 6
    if total_blocks < scored_root_count or total_blocks % scored_root_count:
        raise ValueError(
            "capacity scored blocks must be at least 6 and divide evenly across 6 roots"
        )
    blocks_per_root = total_blocks // scored_root_count
    point_id = f"canonical-capacity-{total_blocks}-blocks"
    learn = tuple(f"capacity-learn-{index}" for index in range(6))
    shift = tuple(f"capacity-shift-{index}" for index in range(6))
    order = (0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5)
    ordered_learn = tuple(learn[index] for index in order)
    ordered_shift = tuple(shift[index] for index in order)
    return _point(
        point_id,
        "adaptability",
        "canonical_capacity",
        _flat_nodes((*learn, *shift), blocks_per_root),
        _flat_requests(
            "canonical-capacity",
            "canonical_capacity",
            (
                ("learn", ordered_learn),
                ("shift", ordered_shift),
                ("recall", ordered_learn),
                ("reshift", ordered_shift),
                ("rerecall", ordered_learn),
            ),
            suffix_blocks=0,
            suffix_tokens=1,
        ),
        (
            f"Fixed 12-root, five-phase capacity point with {blocks_per_root} "
            f"blocks per root, {total_blocks} scored learn blocks, and "
            f"{total_blocks} independent shift-pressure blocks."
        ),
        score_phases=("recall", "rerecall"),
        output_probe=True,
        output_probe_expected_source="any_reused",
        dynamic_output_probe=True,
        capacity_experiment=CapacityExperimentSpec(
            total_blocks,
            invariant_id="fixed-6-score-roots-equal-pressure-5-phases-v4",
        ),
    )


def _build_active_kv_parent_chain_point(
    point_id: str,
    prefix_blocks: tuple[int, ...],
) -> WorkloadPointSpec:
    labels = (
        ("root", "middle", "target")
        if len(prefix_blocks) == 3
        else ("root", "child")
    )
    nodes: list[ContentNode] = []
    requests: list[RequestSpec] = []
    parent_node: str | None = None
    parent_request: str | None = None
    previous_blocks = 0
    for index, (label, total_blocks) in enumerate(
        zip(labels, prefix_blocks, strict=True)
    ):
        node_id = f"{point_id}-{label}-{total_blocks}"
        request_id = f"{point_id}-{label}"
        nodes.append(
            ContentNode(
                node_id,
                parent_node,
                total_blocks - previous_blocks,
            )
        )
        requests.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(index),
                leaf_id=node_id,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase="active-context",
                scenario="active_kv_parent_chain",
                tenant_id=point_id,
                parent_request_id=parent_request,
            )
        )
        parent_node = node_id
        parent_request = request_id
        previous_blocks = total_blocks
    return _point(
        point_id,
        "adaptability",
        "active_kv_parent_chain",
        tuple(nodes),
        tuple(requests),
        "Canonical parent chain for active-KV context streaming.",
        capacity_blocks=prefix_blocks[-1] + 4,
        score_phases=("active-context",),
        output_probe_request_id=requests[-1].request_id,
        output_probe_expected_source="active_cpu_stream",
    )


def _build_active_kv_shared_branch_point() -> WorkloadPointSpec:
    point_id = "active-kv-shared-branch"
    root_node = f"{point_id}-root-156"
    root_request = f"{point_id}-root"
    branch_nodes = tuple(f"{point_id}-branch-{name}-36" for name in ("a", "b"))
    nodes = (
        ContentNode(root_node, None, 156),
        *(ContentNode(node_id, root_node, 36) for node_id in branch_nodes),
    )
    requests = (
        RequestSpec(
            request_id=root_request,
            timestamp=0.0,
            leaf_id=root_node,
            suffix_blocks=0,
            suffix_tokens=1,
            output_tokens=OUTPUT_TOKENS,
            phase="active-context",
            scenario="active_kv_shared_branch",
            tenant_id=f"{point_id}-root",
        ),
        *(
            RequestSpec(
                request_id=f"{point_id}-branch-{name}",
                timestamp=1.0,
                leaf_id=node_id,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase="active-context",
                scenario="active_kv_shared_branch",
                tenant_id=f"{point_id}-{name}",
                parent_request_id=root_request,
            )
            for name, node_id in zip(("a", "b"), branch_nodes, strict=True)
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "active_kv_shared_branch",
        nodes,
        requests,
        "Two active siblings consume one shared CPU-resident parent prefix.",
        capacity_blocks=238,
        score_phases=("active-context",),
        output_probe_request_id=requests[-1].request_id,
        output_probe_expected_source="active_cpu_stream",
    )


def _build_active_kv_tier_growing_point() -> WorkloadPointSpec:
    point_id = "active-kv-tier-growing"
    scenario = "active_kv_tier_growing"
    baseline = build_tier_growing_point()

    def active_request_id(request_id: str | None) -> str | None:
        if request_id is None:
            return None
        return request_id.replace(baseline.point_id, point_id, 1)

    active_root = f"{point_id}-active-root-80"
    active_middle = f"{point_id}-active-middle-156"
    active_target = f"{point_id}-active-target-248"
    active_root_request = f"{point_id}-active-root"
    active_middle_request = f"{point_id}-active-middle"
    active_repeat_request = f"{point_id}-active-middle-repeat"
    active_target_request = f"{point_id}-active-target"
    active_requests = (
        RequestSpec(
            active_root_request,
            0.0,
            active_root,
            0,
            OUTPUT_TOKENS,
            "active-context",
            scenario,
            tenant_id=point_id,
            suffix_tokens=1,
        ),
        RequestSpec(
            active_middle_request,
            1.0,
            active_middle,
            0,
            OUTPUT_TOKENS,
            "active-context",
            scenario,
            tenant_id=point_id,
            parent_request_id=active_root_request,
            suffix_tokens=1,
        ),
        RequestSpec(
            active_repeat_request,
            2.0,
            active_middle,
            0,
            OUTPUT_TOKENS,
            "active-context",
            scenario,
            tenant_id=point_id,
            parent_request_id=active_root_request,
            depends_on_request_id=active_middle_request,
            suffix_tokens=1,
        ),
        RequestSpec(
            active_target_request,
            3.0,
            active_target,
            0,
            OUTPUT_TOKENS,
            "active-context",
            scenario,
            tenant_id=point_id,
            parent_request_id=active_repeat_request,
            suffix_tokens=1,
        ),
    )
    tier_requests = tuple(
        replace(
            request,
            request_id=active_request_id(request.request_id),
            timestamp=request.timestamp + len(active_requests),
            scenario=scenario,
            parent_request_id=active_request_id(request.parent_request_id),
        )
        for request in baseline.requests
    )
    return _point(
        point_id,
        "adaptability",
        scenario,
        (
            *baseline.nodes,
            ContentNode(active_root, None, 80),
            ContentNode(active_middle, active_root, 76),
            ContentNode(active_target, active_middle, 92),
        ),
        (*active_requests, *tier_requests),
        "Active owner prelude followed by the canonical tier-growing pressure trace.",
        capacity_blocks=576,
        score_phases=("active-context", "cpu-recall", "recall"),
        output_probe_request_id=active_target_request,
        output_probe_expected_source="active_cpu_stream",
    )


def build_active_kv_workloads() -> tuple[WorkloadPointSpec, ...]:
    return (
        _build_active_kv_parent_chain_point(
            "active-kv-long",
            (80, 160, 250),
        ),
        _build_active_kv_parent_chain_point(
            "active-kv-boundary",
            (80, 156),
        ),
        _build_active_kv_parent_chain_point(
            "active-kv-capacity",
            (100, 192, 284),
        ),
        _build_active_kv_shared_branch_point(),
        _build_active_kv_tier_growing_point(),
    )


def _regret2_schedule(session_count: int, epoch: int) -> tuple[int, ...]:
    """Return a deterministic hot/cold order without random trace state."""
    return tuple(
        sorted(
            range(session_count),
            key=lambda index: ((index * 7 + epoch * 11) % session_count, index),
        )
    )


def _build_regret2_point(
    point_id: str,
    *,
    request_count: int,
    session_count: int,
    epoch_count: int,
    base_blocks: int,
    extension_blocks: int,
    extra_per_epoch: int = 0,
    role: str = "adaptability",
) -> WorkloadPointSpec:
    """Build the small mechanism, smoke, formal, and extension traces.

    Epoch zero opens one root per session. Later epochs append one real child
    per session and optionally revisit a deterministic hot subset.  Revisit
    rows point at an existing leaf, so the materializer measures reuse from
    token LCP rather than from a scenario label.
    """
    if request_count <= 0 or session_count <= 0 or epoch_count <= 0:
        raise ValueError("regret2 trace dimensions must be positive")
    if request_count < session_count:
        raise ValueError("regret2 trace needs one root request per session")
    rows: list[RequestSpec] = []
    nodes: list[ContentNode] = []
    last_node: dict[int, str] = {}
    last_request: dict[int, str] = {}
    turns: dict[int, int] = {}

    def append_request(
        session: int,
        phase: str,
        *,
        new_node: bool,
        parent_request_id: str | None = None,
    ) -> None:
        turn = turns.get(session, 0) + 1 if new_node else turns.get(session, 1)
        request_id = f"{point_id}-e{phase.rsplit('-', 1)[-1]}-s{session:03d}-t{turn:02d}-{len(rows):04d}"
        if new_node:
            node_id = f"{point_id}-session-{session:03d}-turn-{turn:02d}"
            nodes.append(
                ContentNode(
                    node_id,
                    last_node.get(session),
                    base_blocks if turn == 1 else extension_blocks,
                    sharing_scope="content_shared",
                )
            )
            last_node[session] = node_id
            turns[session] = turn
            parent_request_id = last_request.get(session)
        else:
            node_id = last_node[session]
        rows.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(len(rows)),
                leaf_id=node_id,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario="regret2_long_trace",
                tenant_id=f"session-{session:03d}",
                parent_request_id=parent_request_id,
                epoch=int(phase.rsplit("-", 1)[-1]),
            )
        )
        last_request[session] = request_id

    for epoch in range(epoch_count):
        phase = f"epoch-{epoch}"
        target = session_count if epoch == 0 else session_count + extra_per_epoch
        remaining = request_count - len(rows)
        target = min(target, remaining)
        if target <= 0:
            break
        order = _regret2_schedule(session_count, epoch)
        if epoch == 0:
            for session in order[:target]:
                append_request(session, phase, new_node=True)
            continue
        base_count = min(session_count, target)
        for session in order[:base_count]:
            append_request(session, phase, new_node=True)
        for session in order[: target - base_count]:
            append_request(session, phase, new_node=False)

    if len(rows) != request_count:
        raise ValueError(
            f"regret2 trace schedule produced {len(rows)} requests, expected {request_count}"
        )
    score_phases = tuple(f"epoch-{epoch}" for epoch in range(1, epoch_count))
    node_by_id = {node.content_id: node for node in nodes}
    seen_nodes: set[str] = set()
    working_set_by_phase: dict[str, int] = {}

    def path_ids(leaf_id: str) -> tuple[str, ...]:
        path: list[str] = []
        current = leaf_id
        while current:
            path.append(current)
            current = node_by_id[current].parent_id or ""
        return tuple(reversed(path))

    for request in rows:
        for node_id in path_ids(request.leaf_id):
            seen_nodes.add(node_id)
        working_set_by_phase[request.phase] = sum(
            node_by_id[node_id].block_count for node_id in seen_nodes
        )

    def zone(blocks: int) -> str:
        if blocks <= 160:
            return "gpu"
        if blocks <= 352:
            return "cpu"
        return "ssd"

    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=tuple(
            (phase, zone(blocks)) for phase, blocks in working_set_by_phase.items()
        ),
    )
    return _point(
        point_id,
        role,
        "regret2_long_trace",
        tuple(nodes),
        tuple(rows),
        f"Deterministic regret2 trace with {request_count} requests, {session_count} sessions, and {epoch_count} epochs.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=score_phases,
        output_probe=False,
        output_probe_expected_source=None,
        trace_kind="regret2",
        session_count=session_count,
        epoch_count=epoch_count,
        scored_window_phases=score_phases,
    )


def build_regret2_mechanism_point() -> WorkloadPointSpec:
    return _build_regret2_point(
        "regret2-mechanism-16",
        request_count=16,
        session_count=4,
        epoch_count=4,
        base_blocks=6,
        extension_blocks=2,
    )


def build_regret2_smoke_point() -> WorkloadPointSpec:
    return _build_regret2_point(
        "regret2-smoke-64",
        request_count=64,
        session_count=16,
        epoch_count=4,
        base_blocks=6,
        extension_blocks=2,
        role="calibration",
    )


def build_regret2_long_trace_point() -> WorkloadPointSpec:
    point_id = "regret2-long-480"
    window_names = (
        "w00-warmup-stable",
        "w01-warmup-pressure-feedback",
        "w02-stable-recall",
        "w03-branch-expand",
        "w04-drift-old-working-set",
        "w05-pressure-scan",
        "w06-migration-new-working-set",
        "w07-pressure-branch",
        "w08-migration-return",
        "w09-stable-branch-recall",
    )
    nodes: list[ContentNode] = []
    requests: list[RequestSpec] = []
    roots: dict[int, str] = {}
    latest_request_by_node: dict[str, str] = {}
    branches: dict[tuple[str, int], str] = {}

    def append(
        session: int,
        window_index: int,
        *,
        node_id: str | None = None,
        branch: str | None = None,
        branch_blocks: int = 8,
    ) -> None:
        phase = f"epoch-{window_index // 2}"
        window = window_names[window_index]
        parent_request_id = None
        if session not in roots:
            node_id = f"{point_id}-session-{session:03d}-root"
            nodes.append(ContentNode(node_id, None, 12))
            roots[session] = node_id
        elif branch is not None:
            parent_id = roots[session]
            node_id = f"{point_id}-session-{session:03d}-{branch}"
            nodes.append(ContentNode(node_id, parent_id, branch_blocks))
            branches[(branch, session)] = node_id
            parent_request_id = latest_request_by_node[parent_id]
        elif node_id is None:
            node_id = roots[session]
        request_id = f"{point_id}-{window}-s{session:03d}-{len(requests):03d}"
        requests.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(len(requests)),
                leaf_id=node_id,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario=window.removeprefix(f"w{window_index:02d}-"),
                tenant_id=f"session-{session:03d}",
                parent_request_id=parent_request_id,
                epoch=window_index // 2,
                score_window=window,
            )
        )
        latest_request_by_node[node_id] = request_id

    for session in range(32):
        append(session, 0)
    for session in range(16):
        append(session, 0)

    for session in range(32, 64):
        append(session, 1)
    for session in range(16):
        append(session, 1)

    for _ in range(3):
        for session in range(16):
            append(session, 2)

    for session in range(16):
        append(session, 3, branch="branch-a", branch_blocks=4)
    for _ in range(2):
        for session in range(16):
            append(session, 3, node_id=branches[("branch-a", session)])

    for _ in range(3):
        for session in range(16, 32):
            append(session, 4)

    for session in range(32, 64):
        append(session, 5, branch="pressure-a")
    for session in range(32, 48):
        append(session, 5, node_id=branches[("pressure-a", session)])

    for _ in range(3):
        for session in range(32, 48):
            append(session, 6, node_id=branches[("pressure-a", session)])

    for session in range(16, 48):
        append(session, 7, branch="pressure-b")
    for session in range(32, 48):
        append(session, 7, node_id=branches[("pressure-b", session)])

    for _ in range(3):
        for session in range(16):
            append(session, 8)

    for _ in range(3):
        for session in range(16):
            append(session, 9, node_id=branches[("branch-a", session)])

    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=tuple(
            (f"epoch-{epoch}", "overflow") for epoch in range(5)
        ),
    )
    return _point(
        point_id,
        "adaptability",
        "regret2_long_trace",
        tuple(nodes),
        tuple(requests),
        "Ten contiguous analysis windows over five barrier epochs with warmup feedback, stable, branch, drift, pressure, and working-set migration.",
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=tuple(f"epoch-{epoch}" for epoch in range(1, 5)),
        output_probe=False,
        output_probe_expected_source=None,
        trace_kind="regret2",
        session_count=64,
        epoch_count=5,
        scored_window_phases=window_names[2:],
    )


def _build_regret2_windowed_point(
    point_id: str,
    *,
    phase_order: tuple[str, ...],
    scored_phase_order: tuple[str, ...] | None = None,
    nodes: list[ContentNode],
    requests: list[RequestSpec],
    session_count: int,
    description: str,
) -> WorkloadPointSpec:
    """Finish a deterministic ten-window regret2 qualification trace."""
    qualification_phases = scored_phase_order or phase_order
    if len(qualification_phases) != 10:
        raise ValueError("regret2 qualification traces need ten windows")
    if phase_order[:10] != qualification_phases:
        raise ValueError("regret2 qualification windows must lead the trace")
    phase_counts = {
        phase: sum(request.phase == phase for request in requests)
        for phase in qualification_phases
    }
    if phase_counts != {phase: 48 for phase in qualification_phases}:
        raise ValueError("each regret2 qualification window needs 48 requests")
    if list(dict.fromkeys(request.phase for request in requests)) != list(phase_order):
        raise ValueError("regret2 qualification windows must remain contiguous")

    node_by_id = {node.content_id: node for node in nodes}
    seen_nodes: set[str] = set()
    working_set_by_phase: dict[str, int] = {}
    for request in requests:
        current = request.leaf_id
        while current:
            seen_nodes.add(current)
            current = node_by_id[current].parent_id or ""
        working_set_by_phase[request.phase] = sum(
            node_by_id[node_id].block_count for node_id in seen_nodes
        )

    def zone(blocks: int) -> str:
        if blocks <= 160:
            return "gpu"
        if blocks <= 352:
            return "cpu"
        if blocks <= 576:
            return "ssd"
        return "overflow"

    tier_capacity = TierCapacitySpec(
        gpu_blocks=160,
        cpu_blocks=192,
        ssd_blocks=224,
        expected_zone_by_phase=tuple(
            (phase, zone(working_set_by_phase[phase])) for phase in phase_order
        ),
    )
    return _point(
        point_id,
        "adaptability",
        point_id.removeprefix("regret2-").removesuffix("-480").replace("-", "_"),
        tuple(nodes),
        tuple(requests),
        description,
        capacity_blocks=576,
        tier_capacity=tier_capacity,
        score_phases=qualification_phases[2:],
        output_probe=False,
        output_probe_expected_source=None,
        trace_kind="regret2",
        session_count=session_count,
        epoch_count=len(phase_order),
        scored_window_phases=qualification_phases[2:],
    )


def _build_regret2_scan_drift_point(
    point_id: str,
    *,
    observation_tail_requests: int = 0,
) -> WorkloadPointSpec:
    qualification_phases = (
        "old-hot-warm",
        "pressure",
        "old-recall",
        "scan-a",
        "old-new-36-12",
        "scan-b",
        "old-new-12-36",
        "new-stable",
        "return-36-12",
        "old-rerecall",
    )
    phase_order = qualification_phases
    nodes: list[ContentNode] = []
    leaves: dict[tuple[str, int], str] = {}

    def add_roots(kind: str, count: int, blocks: int) -> None:
        for index in range(count):
            leaf = f"{point_id}-{kind}-{index:03d}"
            nodes.append(ContentNode(leaf, None, blocks))
            leaves[(kind, index)] = leaf

    add_roots("old", 16, 12)
    add_roots("new", 16, 12)
    add_roots("pressure", 48, 8)
    add_roots("scan-a", 48, 8)
    add_roots("scan-b", 48, 8)
    requests: list[RequestSpec] = []

    def append(phase_index: int, kind: str, index: int) -> None:
        phase = phase_order[phase_index]
        tenant_kind = kind if kind in {"old", "new"} else "old"
        tenant_index = index if kind in {"old", "new"} else index % 16
        requests.append(
            RequestSpec(
                request_id=f"{point_id}-w{phase_index:02d}-{len(requests) % 48:02d}",
                timestamp=float(len(requests)),
                leaf_id=leaves[(kind, index)],
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario=phase,
                tenant_id=f"{tenant_kind}-{tenant_index:03d}",
                epoch=phase_index,
                score_window=phase,
            )
        )

    for repeat in range(3):
        for index in range(16):
            append(0, "old", index)
    for index in range(48):
        append(1, "pressure", index)
    for repeat in range(3):
        for index in range(16):
            append(2, "old", index)
    for index in range(48):
        append(3, "scan-a", index)
    for group in range(12):
        for offset in range(3):
            append(4, "old", (group * 3 + offset) % 16)
        append(4, "new", group)
    for index in range(48):
        append(5, "scan-b", index)
    for group in range(12):
        append(6, "old", group)
        for offset in range(3):
            append(6, "new", (group * 3 + offset) % 16)
    for repeat in range(3):
        for index in range(16):
            append(7, "new", index)
    for group in range(12):
        for offset in range(3):
            append(8, "old", (group * 3 + offset) % 16)
        append(8, "new", group)
    for repeat in range(3):
        for index in range(16):
            append(9, "old", index)

    if observation_tail_requests:
        cooldown_phase = "feedback-cooldown"
        phase_order += (cooldown_phase,)
        for offset in range(observation_tail_requests):
            old_index = offset % 16
            requests.append(
                RequestSpec(
                    request_id=f"{point_id}-cooldown-{offset:03d}",
                    timestamp=float(len(requests)),
                    leaf_id=leaves[("old", old_index)],
                    suffix_blocks=0,
                    suffix_tokens=1,
                    output_tokens=OUTPUT_TOKENS,
                    phase=cooldown_phase,
                    scenario=cooldown_phase,
                    tenant_id=f"old-{old_index:03d}",
                    epoch=10,
                    score_window=cooldown_phase,
                )
            )

    return _build_regret2_windowed_point(
        point_id,
        phase_order=phase_order,
        scored_phase_order=qualification_phases,
        nodes=nodes,
        requests=requests,
        session_count=32,
        description=(
            "Fixed-order old/new drift separated by independent pressure and scan roots."
        ),
    )


def build_regret2_scan_drift_point() -> WorkloadPointSpec:
    return _build_regret2_scan_drift_point("regret2-scan-drift-480")


def build_regret2_scan_drift_shadow_point() -> WorkloadPointSpec:
    """Add an unscored clean-serial tail so the final shadow actions mature."""

    return _build_regret2_scan_drift_point(
        "regret2-scan-drift-shadow-544",
        observation_tail_requests=64,
    )


def build_regret2_recovery_cost_contrast_point() -> WorkloadPointSpec:
    """Create repeated CPU-safe versus deep-backed GPU challenge slots."""

    point_id = "regret2-recovery-cost-contrast-shadow-544"
    qualification_phases = (
        "source-seed",
        "source-equalize",
        "source-seal",
        "source-mature",
        "challenge-a",
        "challenge-b",
        "challenge-c",
        "challenge-d",
        "challenge-e",
        "challenge-f",
    )
    cooldown_phase = "feedback-cooldown"
    phase_order = (*qualification_phases, cooldown_phase)
    nodes: list[ContentNode] = []
    cpu_candidates: list[str] = []
    deep_candidates: list[str] = []
    provenance: list[str] = []
    pressure: list[str] = []

    # Names are trace-audit identities only.  The policy sees opaque content
    # keys and real residency/cost observations, never these classes.
    for index in range(12):
        for kind, target in (("s", deep_candidates), ("c", cpu_candidates)):
            leaf = f"{point_id}-candidate-{kind}-{index:02d}"
            nodes.append(ContentNode(leaf, None, 8))
            target.append(leaf)
    for index in range(24):
        leaf = f"{point_id}-provenance-{index:02d}"
        nodes.append(ContentNode(leaf, None, 8))
        provenance.append(leaf)
    for index in range(32):
        leaf = f"{point_id}-pressure-{index:02d}"
        nodes.append(ContentNode(leaf, None, 8))
        pressure.append(leaf)

    requests: list[RequestSpec] = []

    def append(phase_index: int, leaf: str, ordinal: int) -> None:
        phase = phase_order[phase_index]
        requests.append(
            RequestSpec(
                request_id=f"{point_id}-w{phase_index:02d}-{ordinal:02d}",
                timestamp=float(len(requests)),
                leaf_id=leaf,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario=phase,
                tenant_id=leaf,
                epoch=phase_index,
                score_window=phase,
            )
        )

    # Seed 192 provenance blocks before the 96 deep and 96 CPU-safe candidate
    # blocks.  Candidate pairs always use S then C, preserving equal
    # reuse/seen evidence while making S older at a matched token offset.
    for ordinal, leaf in enumerate(provenance):
        append(0, leaf, ordinal)
    for index, (deep, cpu) in enumerate(zip(deep_candidates, cpu_candidates)):
        append(0, deep, 24 + index * 2)
        append(0, cpu, 25 + index * 2)

    # Equalize candidate evidence, then introduce 192 pressure blocks.
    for index, (deep, cpu) in enumerate(zip(deep_candidates, cpu_candidates)):
        append(1, deep, index * 2)
        append(1, cpu, index * 2 + 1)
    for ordinal, leaf in enumerate(pressure[:24]):
        append(1, leaf, 24 + ordinal)

    # Seal the remaining pressure footprint.  Repeating those eight roots
    # fills the 48-request window without changing the 640-block working set.
    for index, (deep, cpu) in enumerate(zip(deep_candidates, cpu_candidates)):
        append(2, deep, index * 2)
        append(2, cpu, index * 2 + 1)
    for repeat in range(3):
        for offset, leaf in enumerate(pressure[24:]):
            append(2, leaf, 24 + repeat * 8 + offset)

    # W3 matures physical source observations.  W4-W9 are six independent
    # scored windows with twelve declared S/C challenge slots apiece.  Two
    # pressure accesses after every pair immediately re-arm GPU pressure.
    for phase_index in range(3, 10):
        rotation = (phase_index - 3) * 2
        for slot in range(12):
            pair = (slot + phase_index - 3) % 12
            append(phase_index, deep_candidates[pair], slot * 4)
            append(phase_index, cpu_candidates[pair], slot * 4 + 1)
            append(
                phase_index,
                pressure[(rotation + slot * 2) % len(pressure)],
                slot * 4 + 2,
            )
            append(
                phase_index,
                pressure[(rotation + slot * 2 + 1) % len(pressure)],
                slot * 4 + 3,
            )

    for offset in range(64):
        requests.append(
            RequestSpec(
                request_id=f"{point_id}-cooldown-{offset:03d}",
                timestamp=float(len(requests)),
                leaf_id=(deep_candidates + cpu_candidates)[offset % 24],
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=cooldown_phase,
                scenario=cooldown_phase,
                tenant_id=(deep_candidates + cpu_candidates)[offset % 24],
                epoch=10,
                score_window=cooldown_phase,
            )
        )

    point = _build_regret2_windowed_point(
        point_id,
        phase_order=phase_order,
        scored_phase_order=qualification_phases,
        nodes=nodes,
        requests=requests,
        session_count=80,
        description=(
            "Matched S/C candidates and per-slot pressure repeatedly expose "
            "CPU-safe versus deep-backed recovery-cost choices."
        ),
    )
    point = replace(
        point,
        output_probe=True,
        output_probe_request_id=None,
        output_probe_expected_source="any_external",
    )
    point.validate()
    return point


def build_regret2_branch_tier_point() -> WorkloadPointSpec:
    point_id = "regret2-branch-tier-480"
    phase_order = (
        "agent-root-warmup",
        "tier-pressure",
        "branch-a",
        "branch-b-failure",
        "branch-a-recall",
        "ssd-pressure",
        "branch-b-retry",
        "tool-scan",
        "branch-a-return",
        "branch-b-return",
    )
    nodes: list[ContentNode] = []
    leaves: dict[tuple[str, int], str] = {}

    def add_node(kind: str, index: int, blocks: int, parent: str | None = None) -> None:
        leaf = f"{point_id}-{kind}-{index:03d}"
        nodes.append(ContentNode(leaf, parent, blocks))
        leaves[(kind, index)] = leaf

    for index in range(16):
        add_node("agent-root", index, 12)
        add_node("branch-a", index, 4, leaves[("agent-root", index)])
        add_node("branch-b", index, 4, leaves[("agent-root", index)])
        add_node("branch-b-failure", index, 8, leaves[("branch-b", index)])
        add_node("branch-b-retry", index, 8, leaves[("branch-b-failure", index)])
    for kind in ("tier-pressure", "ssd-pressure", "tool-scan"):
        for index in range(48):
            add_node(kind, index, 8)

    requests: list[RequestSpec] = []
    latest_request_by_leaf: dict[str, str] = {}

    def append(
        phase_index: int,
        kind: str,
        index: int,
        *,
        parent_kind: str | None = None,
    ) -> None:
        phase = phase_order[phase_index]
        leaf = leaves[(kind, index)]
        parent_request_id = (
            latest_request_by_leaf[leaves[(parent_kind, index)]]
            if parent_kind is not None
            else None
        )
        request_id = f"{point_id}-w{phase_index:02d}-{len(requests) % 48:02d}"
        requests.append(
            RequestSpec(
                request_id=request_id,
                timestamp=float(len(requests)),
                leaf_id=leaf,
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario=phase,
                tenant_id=f"agent-{index % 16:03d}",
                parent_request_id=parent_request_id,
                epoch=phase_index,
                score_window=phase,
            )
        )
        latest_request_by_leaf[leaf] = request_id

    for repeat in range(3):
        for index in range(16):
            append(0, "agent-root", index)
    for index in range(48):
        append(1, "tier-pressure", index)
    for repeat in range(3):
        for index in range(16):
            append(
                2,
                "branch-a",
                index,
                parent_kind="agent-root" if repeat == 0 else None,
            )
    for index in range(16):
        append(3, "branch-b", index, parent_kind="agent-root")
        append(3, "branch-b-failure", index, parent_kind="branch-b")
        append(3, "branch-b-failure", index)
    for repeat in range(3):
        for index in range(16):
            append(4, "branch-a", index)
    for index in range(48):
        append(5, "ssd-pressure", index)
    for repeat in range(3):
        for index in range(16):
            append(
                6,
                "branch-b-retry",
                index,
                parent_kind="branch-b-failure" if repeat == 0 else None,
            )
    for index in range(48):
        append(7, "tool-scan", index)
    for repeat in range(3):
        for index in range(16):
            append(8, "branch-a", index)
    for repeat in range(3):
        for index in range(16):
            append(9, "branch-b-retry", index)

    return _build_regret2_windowed_point(
        point_id,
        phase_order=phase_order,
        nodes=nodes,
        requests=requests,
        session_count=16,
        description=(
            "Growing agent branches with real request parents across tier and tool pressure."
        ),
    )


def build_regret2_stable_rag_point() -> WorkloadPointSpec:
    point_id = "regret2-stable-rag-480"
    phase_order = (
        "stable-hot-warmup",
        "cold-doc-pressure",
        "hot-recall",
        "retrieval-scan-a",
        "secondary-stable",
        "retrieval-scan-b",
        "hot-secondary-mix",
        "retrieval-scan-c",
        "hot-return",
        "hot-rerecall",
    )
    nodes: list[ContentNode] = []
    leaves: dict[tuple[str, int], str] = {}

    def add_roots(kind: str, count: int, blocks: int) -> None:
        for index in range(count):
            leaf = f"{point_id}-{kind}-{index:03d}"
            nodes.append(ContentNode(leaf, None, blocks))
            leaves[(kind, index)] = leaf

    add_roots("hot", 8, 12)
    add_roots("secondary", 8, 12)
    for kind in ("cold-doc", "retrieval-a", "retrieval-b", "retrieval-c"):
        add_roots(kind, 48, 8)
    requests: list[RequestSpec] = []

    def append(phase_index: int, kind: str, index: int) -> None:
        phase = phase_order[phase_index]
        if kind == "hot":
            tenant_index = index
        elif kind == "secondary":
            tenant_index = index + 8
        else:
            tenant_index = index % 16
        requests.append(
            RequestSpec(
                request_id=f"{point_id}-w{phase_index:02d}-{len(requests) % 48:02d}",
                timestamp=float(len(requests)),
                leaf_id=leaves[(kind, index)],
                suffix_blocks=0,
                suffix_tokens=1,
                output_tokens=OUTPUT_TOKENS,
                phase=phase,
                scenario=phase,
                tenant_id=f"stable-{tenant_index:03d}",
                epoch=phase_index,
                score_window=phase,
            )
        )

    for repeat in range(6):
        for index in range(8):
            append(0, "hot", index)
    for index in range(48):
        append(1, "cold-doc", index)
    for repeat in range(6):
        for index in range(8):
            append(2, "hot", index)
    for index in range(48):
        append(3, "retrieval-a", index)
    for repeat in range(6):
        for index in range(8):
            append(4, "secondary", index)
    for index in range(48):
        append(5, "retrieval-b", index)
    for repeat in range(3):
        for index in range(8):
            append(6, "hot", index)
            append(6, "secondary", index)
    for index in range(48):
        append(7, "retrieval-c", index)
    for repeat in range(6):
        for index in range(8):
            append(8, "hot", index)
    for repeat in range(6):
        for index in range(8):
            append(9, "hot", index)

    return _build_regret2_windowed_point(
        point_id,
        phase_order=phase_order,
        nodes=nodes,
        requests=requests,
        session_count=16,
        description=(
            "Stable hot and secondary roots separated by one-shot RAG retrieval scans."
        ),
    )


def build_regret2_extension_point() -> WorkloadPointSpec:
    return _build_regret2_point(
        "regret2-extension-800",
        request_count=800,
        session_count=100,
        epoch_count=5,
        base_blocks=1,
        extension_blocks=1,
        extra_per_epoch=75,
    )


def build_regret2_workloads() -> tuple[WorkloadPointSpec, ...]:
    """Return explicit-only regret2 traces in cheap-to-expensive order."""
    return (
        build_regret2_mechanism_point(),
        build_regret2_smoke_point(),
        build_regret2_long_trace_point(),
        build_regret2_scan_drift_point(),
        build_regret2_scan_drift_shadow_point(),
        build_regret2_recovery_cost_contrast_point(),
        build_regret2_branch_tier_point(),
        build_regret2_stable_rag_point(),
        build_regret2_extension_point(),
    )


def build_regret2_point(point_id: str) -> WorkloadPointSpec:
    points = {point.point_id: point for point in build_regret2_workloads()}
    aliases = {
        "regret2-mechanism": "regret2-mechanism-16",
        "regret2-smoke": "regret2-smoke-64",
        "regret2-long": "regret2-long-480",
        "regret2-scan-drift": "regret2-scan-drift-480",
        "regret2-scan-drift-shadow": "regret2-scan-drift-shadow-544",
        "regret2-recovery-cost-contrast": (
            "regret2-recovery-cost-contrast-shadow-544"
        ),
        "regret2-branch-tier": "regret2-branch-tier-480",
        "regret2-stable-rag": "regret2-stable-rag-480",
        "regret2-extension": "regret2-extension-800",
    }
    return points[aliases.get(point_id, point_id)]


# Short aliases keep the public workload API convenient for experiment code.
build_regret2_long_trace = build_regret2_long_trace_point


def build_native_workloads() -> tuple[WorkloadPointSpec, ...]:
    return (
        build_tier_growing_point(),
        build_conversation_growing_point(),
        build_agent_branching_point(),
        build_low_stable_point(),
        build_hot_cold_scan_point(),
        build_gradual_drift_point(),
        build_high_stable_hot_cold_point(),
        build_rag_long_doc_point(),
        build_multi_tenant_abrupt_recall_point(),
        build_agent_model_switch_point(),
    )


__all__ = [
    "BLOCK_TOKENS",
    "CAPACITY_PREFIX_BLOCKS",
    "build_active_kv_workloads",
    "build_capacity_point",
    "build_agent_model_switch_point",
    "build_high_stable_hot_cold_point",
    "build_multi_tenant_abrupt_recall_point",
    "build_native_workloads",
    "build_regret2_branch_tier_point",
    "build_regret2_extension_point",
    "build_regret2_long_trace",
    "build_regret2_long_trace_point",
    "build_regret2_mechanism_point",
    "build_regret2_point",
    "build_regret2_scan_drift_point",
    "build_regret2_scan_drift_shadow_point",
    "build_regret2_recovery_cost_contrast_point",
    "build_regret2_smoke_point",
    "build_regret2_stable_rag_point",
    "build_regret2_workloads",
    "build_rag_long_doc_point",
]
