"""Canonical fixed points used by native cache experiments."""

from __future__ import annotations

from .model import ContentNode, RequestSpec, ResourcePoolSpec, WorkloadPointSpec


BLOCK_TOKENS = 16
OUTPUT_TOKENS = 32
CAPACITY_PREFIX_BLOCKS = 240


def _pool(point_id: str) -> ResourcePoolSpec:
    return ResourcePoolSpec(f"{point_id}-pool", 455, ("model-a",))


def _nodes(labels: tuple[str, ...]) -> tuple[ContentNode, ...]:
    return tuple(ContentNode(label, None, 240) for label in labels)


def _requests(
    point_id: str,
    scenario: str,
    phases: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
) -> tuple[RequestSpec, ...]:
    rows: list[RequestSpec] = []
    for phase, leaves, order in phases:
        for leaf_index in order:
            leaf = leaves[leaf_index]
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


def build_abrupt_recall_point() -> WorkloadPointSpec:
    point_id = "multi-tenant-abrupt-recall"
    learn = ("tenant-0-a", "tenant-1-b")
    shift = ("tenant-0-c", "tenant-1-d")
    alternating = tuple(index % 2 for index in range(16))
    point = WorkloadPointSpec(
        point_id,
        "calibration",
        BLOCK_TOKENS,
        _nodes((*learn, *shift)),
        _requests(
            point_id,
            "multi_tenant",
            (
                ("learn", learn, alternating),
                ("shift", shift, alternating),
                ("recall", learn, alternating),
            ),
        ),
        _pool(point_id),
        "A/B to C/D to A/B recall at the original 3904-token geometry.",
    )
    point.validate()
    return point


def build_tier_pressure_point() -> WorkloadPointSpec:
    point_id = "native-tier-pressure-recall"
    learn = tuple(f"tenant-{index}-{label}" for index, label in enumerate("abcde"))
    shift = tuple(f"tenant-{index}-{label}" for index, label in enumerate("fghij"))
    order = tuple(index % 5 for index in range(16))
    point = WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        _nodes((*learn, *shift)),
        _requests(
            point_id,
            "native_tier_pressure",
            (("learn", learn, order), ("shift", shift, order), ("recall", learn, order)),
        ),
        _pool(point_id),
        "Five-prefix phases exceed the combined GPU and CPU working set.",
    )
    point.validate()
    return point


def build_tier_weighted_point() -> WorkloadPointSpec:
    point_id = "native-tier-weighted-recall"
    learn = tuple(f"tenant-{index}-{label}" for index, label in enumerate("abcde"))
    shift = tuple(f"tenant-{index}-{label}" for index, label in enumerate("fghij"))
    order = (0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 4, 4, 1, 1)
    point = WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        _nodes((*learn, *shift)),
        _requests(
            point_id,
            "native_tier_weighted",
            (("learn", learn, order), ("shift", shift, order), ("recall", learn, order)),
        ),
        _pool(point_id),
        "Weighted tier-pressure recall with GPU-local service headroom.",
    )
    point.validate()
    return point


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

    def hot_cold_order(leaves: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(index for cold in range(1, len(leaves)) for index in (0, 0, cold, cold))

    learn_order = hot_cold_order(learn)
    shift_order = hot_cold_order(shift)
    point = WorkloadPointSpec(
        point_id,
        "adaptability",
        BLOCK_TOKENS,
        _nodes((*learn, *shift)),
        _requests(
            point_id,
            "canonical_capacity",
            (
                ("learn", learn, learn_order),
                ("shift", shift, shift_order),
                ("recall", learn, learn_order),
                ("reshift", shift, shift_order),
                ("rerecall", learn, learn_order),
            ),
        ),
        _pool(point_id),
        (
            f"Repeated-recall capacity point with {prefix_count} unique prefixes "
            f"and {total_blocks} total unique prefix blocks."
        ),
    )
    point.validate()
    return point


def build_native_workloads() -> tuple[WorkloadPointSpec, ...]:
    return (
        build_abrupt_recall_point(),
        build_tier_pressure_point(),
        build_tier_weighted_point(),
    )


__all__ = [
    "BLOCK_TOKENS",
    "CAPACITY_PREFIX_BLOCKS",
    "build_capacity_point",
    "build_native_workloads",
]
