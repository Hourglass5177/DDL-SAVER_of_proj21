"""Eight fixed workload points for DDL-SAVER policy qualification."""

from __future__ import annotations

from .contracts import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
    WorkloadSuiteSpec,
)


BLOCK_TOKENS = 16
DEFAULT_OUTPUT_TOKENS = 32


def _pool(point_id: str, capacity: int, *namespaces: str) -> ResourcePoolSpec:
    return ResourcePoolSpec(f"{point_id}-pool", capacity, tuple(namespaces))


def _flat_nodes(
    labels: tuple[str, ...],
    blocks: int,
    *,
    namespace: str = "model-a",
    block_bytes: int = 1,
) -> tuple[ContentNode, ...]:
    return tuple(
        ContentNode(label, None, blocks, namespace, "content_shared", block_bytes)
        for label in labels
    )


def _requests_for_sequence(
    point_id: str,
    scenario: str,
    sequence: list[tuple[str, str, str, str]],
    *,
    suffix_blocks: int = 4,
    namespace: str = "model-a",
) -> tuple[RequestSpec, ...]:
    return tuple(
        RequestSpec(
            request_id=f"{point_id}-{index:04d}",
            timestamp=float(index),
            leaf_id=leaf,
            suffix_blocks=suffix_blocks,
            output_tokens=DEFAULT_OUTPUT_TOKENS,
            phase=phase,
            scenario=scenario,
            tenant_id=tenant,
            namespace=namespace,
            model_route=namespace,
        )
        for index, (leaf, phase, tenant, namespace) in enumerate(sequence)
    )


def _low_stable() -> WorkloadPointSpec:
    point_id = "low-stable-long-prefix"
    sequence = [("stable-a", "stable", "shared", "model-a") for _ in range(32)]
    return WorkloadPointSpec(
        point_id,
        "guardrail",
        BLOCK_TOKENS,
        _flat_nodes(("stable-a",), 192),
        _requests_for_sequence(point_id, "low_stable", sequence),
        _pool(point_id, 2048, "model-a"),
        "Low-pressure stable long prefix and hard-LRU bypass guardrail.",
    )


def _high_stable() -> WorkloadPointSpec:
    point_id = "high-stable-hot-cold"
    nodes = _flat_nodes(("hot-a", "hot-b"), 240) + _flat_nodes(
        tuple(f"cold-{index:02d}" for index in range(8)), 72
    )
    pattern = ["hot-a", "hot-a", "hot-b", "hot-a", "hot-b", "cold"]
    sequence: list[tuple[str, str, str, str]] = []
    cold_index = 0
    for index in range(64):
        leaf = pattern[index % len(pattern)]
        if leaf == "cold":
            leaf = f"cold-{cold_index % 8:02d}"
            cold_index += 1
        sequence.append((leaf, "stable", "shared", "model-a"))
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "high_stable", sequence),
        _pool(point_id, 455, "model-a"),
        "Stable hot prefixes under deterministic cold-scan pollution.",
    )


def _abrupt_recall() -> WorkloadPointSpec:
    point_id = "multi-tenant-abrupt-recall"
    nodes = _flat_nodes(("tenant-0-a", "tenant-1-b", "tenant-0-c", "tenant-1-d"), 240)
    sequence: list[tuple[str, str, str, str]] = []
    for phase, leaves in (
        ("learn", ("tenant-0-a", "tenant-1-b")),
        ("shift", ("tenant-0-c", "tenant-1-d")),
        ("recall", ("tenant-0-a", "tenant-1-b")),
    ):
        for index in range(16):
            leaf = leaves[index % 2]
            sequence.append((leaf, phase, leaf.split("-", 2)[0] + "-" + leaf.split("-")[1], "model-a"))
    return WorkloadPointSpec(
        point_id,
        "calibration",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "multi_tenant", sequence),
        _pool(point_id, 455, "model-a"),
        "Two-tenant A/B to C/D to A/B abrupt drift and recall calibration.",
    )


def build_tier_aware_native_point() -> WorkloadPointSpec:
    """Native-only recall point whose hot set exceeds GPU and CPU together."""

    point_id = "native-tier-pressure-recall"
    learn = tuple(f"tenant-{index}-{label}" for index, label in enumerate("abcde"))
    shift = tuple(f"tenant-{index}-{label}" for index, label in enumerate("fghij"))
    nodes = _flat_nodes((*learn, *shift), 240)
    sequence: list[tuple[str, str, str, str]] = []
    for phase, leaves in (("learn", learn), ("shift", shift), ("recall", learn)):
        for index in range(16):
            leaf = leaves[index % len(leaves)]
            tenant = "-".join(leaf.split("-", 2)[:2])
            sequence.append((leaf, phase, tenant, "model-a"))
    point = WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "native_tier_pressure", sequence),
        _pool(point_id, 455, "model-a"),
        (
            "Five 240-block prefixes per phase force replacement across a "
            "727-block GPU APC and 455-block CPU primary without changing "
            "the 3904-token request geometry."
        ),
    )
    point.validate()
    return point


def build_tier_weighted_native_point() -> WorkloadPointSpec:
    """Native-only tier-pressure point with GPU-local service headroom."""

    point_id = "native-tier-weighted-recall"
    learn = tuple(f"tenant-{index}-{label}" for index, label in enumerate("abcde"))
    shift = tuple(f"tenant-{index}-{label}" for index, label in enumerate("fghij"))
    nodes = _flat_nodes((*learn, *shift), 240)
    # Six accesses to the primary hot prefix, four to the secondary hot
    # prefix, and two to each cold prefix.  The order deliberately revisits
    # the secondary prefix after it has left GPU so Ghost evidence exists
    # before the phase shift, while 10/16 requests remain GPU-local.
    order = (0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 4, 4, 1, 1)
    sequence: list[tuple[str, str, str, str]] = []
    for phase, leaves in (("learn", learn), ("shift", shift), ("recall", learn)):
        for leaf_index in order:
            leaf = leaves[leaf_index]
            tenant = "-".join(leaf.split("-", 2)[:2])
            sequence.append((leaf, phase, tenant, "model-a"))
    point = WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "native_tier_weighted", sequence),
        _pool(point_id, 455, "model-a"),
        (
            "Weighted five-prefix recall keeps the 1,200-block shared set "
            "above a 727-block GPU APC plus 455-block CPU primary while "
            "retaining GPU-local requests at the fixed 3 RPS arrival."
        ),
    )
    point.validate()
    return point


def _gradual_drift() -> WorkloadPointSpec:
    point_id = "gradual-drift"
    nodes = _flat_nodes(("drift-a", "drift-b", "drift-c", "drift-d"), 240)
    sequence: list[tuple[str, str, str, str]] = []
    for index in range(96):
        if index < 32:
            phase, old_share = "learn", 8 - index // 4
        elif index < 64:
            phase, old_share = "shift", max(0, 8 - (index - 32) // 4)
        else:
            phase, old_share = "recall", min(8, (index - 64) // 4 + 1)
        choose_old = index % 8 < old_share
        pair = ("drift-a", "drift-b") if choose_old else ("drift-c", "drift-d")
        sequence.append((pair[index % 2], phase, "shared", "model-a"))
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "gradual_drift", sequence),
        _pool(point_id, 455, "model-a"),
        "Gradual old/new hot-set migration followed by gradual recall.",
    )


def _rag() -> WorkloadPointSpec:
    point_id = "rag-long-doc"
    labels = ("doc-hot-a", "doc-hot-b", *(f"doc-cold-{i}" for i in range(4)))
    nodes = _flat_nodes(tuple(labels), 224)
    sequence: list[tuple[str, str, str, str]] = []
    for index in range(48):
        leaf = (
            f"doc-cold-{(index // 12) % 4}"
            if index % 12 == 11
            else "doc-hot-a" if index % 3 else "doc-hot-b"
        )
        phase = "learn" if index < 16 else "shift" if index < 32 else "recall"
        sequence.append((leaf, phase, "shared", "model-a"))
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "rag", sequence),
        _pool(point_id, 455, "model-a"),
        "Long-document hot reuse with sparse cold-document interference.",
    )


def _conversation() -> WorkloadPointSpec:
    point_id = "conversation-growing-prefix"
    nodes: list[ContentNode] = []
    for session in range(3):
        parent: str | None = None
        for turn in range(1, 17):
            node_id = f"session-{session}-turn-{turn:02d}"
            nodes.append(ContentNode(node_id, parent, 12 if turn > 1 else 48))
            parent = node_id
    sequence: list[tuple[str, str, str, str]] = []
    for index in range(48):
        if index < 32:
            session = index % 2
            turn = index // 2 + 1
            phase = "learn" if index < 16 else "shift"
        else:
            session = 2
            turn = index - 31
            phase = "recall"
        sequence.append((f"session-{session}-turn-{turn:02d}", phase, f"session-{session}", "model-a"))
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        tuple(nodes),
        _requests_for_sequence(point_id, "conversation", sequence),
        _pool(point_id, 455, "model-a"),
        "Growing conversation chains with an old-session return.",
    )


def _agent() -> WorkloadPointSpec:
    point_id = "agent-tool-branch"
    nodes = (
        ContentNode("agent-system", None, 96),
        ContentNode("agent-plan", "agent-system", 48),
        ContentNode("agent-search", "agent-plan", 96),
        ContentNode("agent-search-failed", "agent-search", 32),
        ContentNode("agent-search-retry", "agent-search-failed", 16),
        ContentNode("agent-deploy", "agent-plan", 96),
        ContentNode("agent-deploy-failed", "agent-deploy", 32),
        ContentNode("agent-deploy-retry", "agent-deploy-failed", 16),
    )
    cycle = (
        "agent-search",
        "agent-search-failed",
        "agent-search-retry",
        "agent-deploy",
        "agent-deploy-failed",
        "agent-deploy-retry",
    )
    sequence = [
        (cycle[index % len(cycle)], "learn" if index < 16 else "shift" if index < 32 else "recall", "agent", "model-a")
        for index in range(48)
    ]
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        _requests_for_sequence(point_id, "agent", sequence),
        _pool(point_id, 455, "model-a"),
        "Shared system prefix with tool branches, failures, retries and returns.",
    )


def _model_switch() -> WorkloadPointSpec:
    point_id = "agent-model-switch"
    nodes = (
        ContentNode("model-a-dialogue", None, 240, "model-a", "namespace_private", 1),
        ContentNode("model-b-dialogue", None, 216, "model-b", "namespace_private", 2),
    )
    sequence: list[tuple[str, str, str, str]] = []
    for index in range(48):
        if index < 16:
            namespace, phase = "model-a", "learn"
        elif index < 32:
            namespace, phase = "model-b", "shift"
        else:
            namespace = "model-a" if index < 40 or index % 2 == 0 else "model-b"
            phase = "recall"
        sequence.append((f"{namespace}-dialogue", phase, "agent", namespace))
    requests = tuple(
        RequestSpec(
            request_id=f"{point_id}-{index:04d}",
            timestamp=float(index),
            leaf_id=leaf,
            suffix_blocks=4,
            output_tokens=DEFAULT_OUTPUT_TOKENS,
            phase=phase,
            scenario="agent_model_switch",
            tenant_id=tenant,
            namespace=namespace,
            model_route=namespace,
        )
        for index, (leaf, phase, tenant, namespace) in enumerate(sequence)
    )
    return WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        nodes,
        requests,
        _pool(point_id, 640, "model-a", "model-b"),
        "A to B to A and A/B switching without cross-namespace KV reuse.",
    )


def build_policy_workload_suite() -> WorkloadSuiteSpec:
    suite = WorkloadSuiteSpec(
        "ddl-saver-policy-adaptability.v1",
        (
            _low_stable(),
            _high_stable(),
            _abrupt_recall(),
            _gradual_drift(),
            _rag(),
            _conversation(),
            _agent(),
            _model_switch(),
        ),
    )
    suite.validate()
    return suite


__all__ = [
    "BLOCK_TOKENS",
    "build_policy_workload_suite",
    "build_tier_aware_native_point",
    "build_tier_weighted_native_point",
]
