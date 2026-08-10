"""Canonical growing and guardrail points used by native cache experiments."""

from __future__ import annotations

import random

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
PREEMPTION_STRESS_OUTPUT_TOKENS = 512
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
    score_phases: tuple[str, ...] = (),
    output_probe: bool = True,
    output_probe_request_id: str | None = None,
    output_probe_expected_source: str | None = "gpu_local",
    capacity_experiment: CapacityExperimentSpec | None = None,
    namespaces: tuple[str, ...] = ("model-a",),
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
            output_probe_request_id
            or (requests[-1].request_id if output_probe else None)
        ),
        output_probe_expected_source=output_probe_expected_source,
        capacity_experiment=capacity_experiment,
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
        score_phases=("recall",),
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
        score_phases=("recall",),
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
    nodes = (*_flat_nodes(hot, 192), *_flat_nodes(cold, 96))
    leaves = tuple(
        leaf
        for index, cold_leaf in enumerate(cold)
        for leaf in (hot[index % 2], cold_leaf)
    )
    return _point(
        point_id,
        "adaptability",
        "high_stable_hot_cold",
        tuple(nodes),
        _flat_requests(
            point_id,
            "high_stable_hot_cold",
            (("stable", leaves),),
        ),
        "Two fixed long hot prefixes remain reusable through a one-shot cold scan.",
        score_phases=("stable",),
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
    return _point(
        point_id,
        "adaptability",
        "rag_long_doc",
        (*_flat_nodes(hot, 240), *_flat_nodes(cold, 96)),
        _flat_requests(point_id, "rag_long_doc", phases),
        "Stable long documents return after one-shot retrieval-document pressure.",
        score_phases=("recall",),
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
        _flat_nodes((*learn, *shift), CAPACITY_PREFIX_BLOCKS),
        _flat_requests(
            point_id,
            "multi_tenant_abrupt_recall",
            (
                ("learn", alternate(learn)),
                ("shift", alternate(shift)),
                ("recall", alternate(learn)),
            ),
        ),
        "Equal-length A/B to C/D to A/B recall calibration under a 455-block pool.",
        score_phases=("recall",),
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


def _build_reused_branch_preemption_point(
    *,
    point_id: str,
    scenario: str,
    branch_prefix: str,
    root_blocks: tuple[int, ...],
    extension_blocks: tuple[int, ...],
    stress_output_tokens: tuple[int, ...],
    capacity_blocks: int,
    description: str,
) -> WorkloadPointSpec:
    """Build independent reused branches that overlap during long decode."""
    branch_count = len(root_blocks)
    if not (
        branch_count
        == len(extension_blocks)
        == len(stress_output_tokens)
    ):
        raise ValueError("preemption branch geometries must have equal lengths")
    nodes: list[ContentNode] = []
    requests: list[RequestSpec] = []

    for index, (root_count, child_count) in enumerate(
        zip(root_blocks, extension_blocks, strict=True)
    ):
        branch = f"{branch_prefix}-{index:02d}"
        root_id = f"{branch}-root"
        child_id = f"{branch}-long"
        warmup_id = f"{point_id}-{branch}-warmup"
        nodes.extend(
            (
                ContentNode(root_id, None, root_count),
                ContentNode(child_id, root_id, child_count),
            )
        )
        requests.append(
            RequestSpec(
                request_id=warmup_id,
                timestamp=float(len(requests)),
                leaf_id=root_id,
                suffix_blocks=4,
                output_tokens=OUTPUT_TOKENS,
                phase="warmup",
                scenario=scenario,
                tenant_id=branch,
            )
        )

    for index, output_tokens in enumerate(stress_output_tokens):
        branch = f"{branch_prefix}-{index:02d}"
        requests.append(
            RequestSpec(
                request_id=f"{point_id}-{branch}-stress",
                timestamp=float(len(requests)),
                leaf_id=f"{branch}-long",
                suffix_blocks=4,
                output_tokens=output_tokens,
                phase="stress",
                scenario=scenario,
                tenant_id=branch,
                parent_request_id=f"{point_id}-{branch}-warmup",
            )
        )

    return _point(
        point_id,
        "calibration",
        scenario,
        tuple(nodes),
        tuple(requests),
        description,
        capacity_blocks=capacity_blocks,
        score_phases=("stress",),
        output_probe_request_id=(
            f"{point_id}-{branch_prefix}-00-stress"
        ),
        output_probe_expected_source="any_reused",
    )


def build_request_preemption_stress_point() -> WorkloadPointSpec:
    """Concurrent conversation continuations with several sufficient victims."""
    branch_count = 8
    return _build_reused_branch_preemption_point(
        point_id="request-preemption-stress",
        scenario="request_preemption_conversation",
        branch_prefix="preempt-branch",
        root_blocks=(32,) * branch_count,
        extension_blocks=tuple(
            8 * (index + 1) for index in range(branch_count)
        ),
        stress_output_tokens=(PREEMPTION_STRESS_OUTPUT_TOKENS,) * branch_count,
        capacity_blocks=520,
        description=(
            "Eight active conversations resume together with increasing context "
            "costs; use 16 RPS and 520 GPU blocks so several victims can cover "
            "the projected shortfall alone."
        ),
    )


def build_rag_preemption_burst_point() -> WorkloadPointSpec:
    """Long-document RAG summaries with several large viable victims."""
    return _build_reused_branch_preemption_point(
        point_id="rag-preemption-burst",
        scenario="rag_preemption_burst",
        branch_prefix="rag-query",
        root_blocks=(72, 80, 88, 96, 104, 112),
        extension_blocks=(8, 8, 12, 12, 16, 16),
        stress_output_tokens=(384, 512, 384, 512, 384, 512),
        capacity_blocks=680,
        description=(
            "Six cached long documents receive simultaneous summary queries with "
            "mixed generation lengths; use 12 RPS and 680 GPU blocks."
        ),
    )


def build_agent_preemption_burst_point() -> WorkloadPointSpec:
    """Independent agent tasks whose combined deficit needs several victims."""
    return _build_reused_branch_preemption_point(
        point_id="agent-preemption-burst",
        scenario="agent_preemption_burst",
        branch_prefix="agent-task",
        root_blocks=(24,) * 10,
        extension_blocks=(8, 12, 16, 20, 24, 28, 32, 36, 40, 44),
        stress_output_tokens=(256, 384, 512, 640, 768) * 2,
        capacity_blocks=560,
        description=(
            "Ten independent agent tasks enter mixed 256-768-token planning "
            "bursts; use 20 RPS and 560 GPU blocks so no single victim is enough."
        ),
    )


def build_capacity_point(total_blocks: int) -> WorkloadPointSpec:
    """Build a fixed-shape member of the single-variable capacity family."""
    root_count = 12
    if total_blocks < 960 or total_blocks % root_count:
        raise ValueError("capacity total blocks must divide evenly across 12 roots")
    blocks_per_root = total_blocks // root_count
    point_id = f"canonical-capacity-{total_blocks}-blocks"
    learn = tuple(f"capacity-learn-{index}" for index in range(6))
    shift = tuple(f"capacity-shift-{index}" for index in range(6))
    order = (0, 1, 0, 2, 0, 3, 1, 4, 0, 5, 1, 2)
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
        ),
        (
            f"Fixed 12-root, five-phase capacity point with {blocks_per_root} "
            f"blocks per root and {total_blocks} total reusable blocks."
        ),
        score_phases=("recall", "rerecall"),
        output_probe=True,
        output_probe_request_id="canonical-capacity-0059",
        output_probe_expected_source="any_reused",
        capacity_experiment=CapacityExperimentSpec(total_blocks),
    )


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
        build_request_preemption_stress_point(),
        build_rag_preemption_burst_point(),
        build_agent_preemption_burst_point(),
    )


__all__ = [
    "BLOCK_TOKENS",
    "CAPACITY_PREFIX_BLOCKS",
    "PREEMPTION_STRESS_OUTPUT_TOKENS",
    "build_capacity_point",
    "build_agent_preemption_burst_point",
    "build_agent_model_switch_point",
    "build_high_stable_hot_cold_point",
    "build_multi_tenant_abrupt_recall_point",
    "build_native_workloads",
    "build_request_preemption_stress_point",
    "build_rag_preemption_burst_point",
    "build_rag_long_doc_point",
]
