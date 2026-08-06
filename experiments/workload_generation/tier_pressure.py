"""Cheap analysis-only pressure audit for one inclusive GPU/CPU cache pair."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    CHAIN_SURVIVAL_TAKEOVER_THRESHOLD,
)


def audit_two_tier_lru_pressure(
    rows: Sequence[Mapping[str, Any]],
    *,
    gpu_capacity_blocks: int,
    cpu_capacity_blocks: int,
) -> dict[str, Any]:
    """Estimate replacement and Ghost-feedback density without native claims.

    GPU and CPU are inclusive LRU stores.  A GPU eviction is admitted to CPU;
    a CPU eviction becomes a Ghost until a later access.  Output KV is omitted,
    so the audit understates rather than invents output-side pressure.
    """

    if gpu_capacity_blocks <= 0 or cpu_capacity_blocks <= 0:
        raise ValueError("tier capacities must be positive")
    if not rows:
        raise ValueError("tier pressure audit requires requests")

    gpu: OrderedDict[str, None] = OrderedDict()
    cpu: OrderedDict[str, None] = OrderedDict()
    ghosts: set[str] = set()
    phase_stats: dict[str, Counter[str]] = {}
    phase_frequency: dict[str, Counter[str]] = {}
    max_request_blocks = 0
    first_ghost_recall_request: int | None = None
    gpu_local_prefix_requests = 0
    non_gpu_local_prefix_requests = 0

    for row in rows:
        phase = str(row.get("phase", "unknown"))
        chunks = tuple(str(value) for value in row.get("chunk_hashes", ()))
        if not chunks:
            raise ValueError("tier pressure request has no chunk hashes")
        max_request_blocks = max(max_request_blocks, len(chunks))
        frequency = phase_frequency.setdefault(phase, Counter())
        frequency.update(chunks)

    for request_index, row in enumerate(rows):
        phase = str(row.get("phase", "unknown"))
        stats = phase_stats.setdefault(phase, Counter())
        chunks = tuple(str(value) for value in row["chunk_hashes"])
        shared_chunks = tuple(
            key for key in chunks if phase_frequency[phase][key] > 1
        )
        if shared_chunks and all(key in gpu for key in shared_chunks):
            gpu_local_prefix_requests += 1
            stats["gpu_local_prefix_requests"] += 1
        else:
            non_gpu_local_prefix_requests += 1
            stats["non_gpu_local_prefix_requests"] += 1
        request_cpu_evictions = 0
        request_ghost_recalls = 0
        for key in chunks:
            if key in ghosts:
                ghosts.remove(key)
                request_ghost_recalls += 1
                stats["ghost_recall_blocks"] += 1
                if first_ghost_recall_request is None:
                    first_ghost_recall_request = request_index
            if key in gpu:
                gpu.move_to_end(key)
                stats["gpu_hit_blocks"] += 1
                continue
            if key in cpu:
                cpu.move_to_end(key)
                stats["cpu_hit_blocks"] += 1
            else:
                stats["cold_blocks"] += 1
            gpu[key] = None
            gpu.move_to_end(key)
            while len(gpu) > gpu_capacity_blocks:
                demoted, _ = gpu.popitem(last=False)
                cpu[demoted] = None
                cpu.move_to_end(demoted)
                stats["gpu_eviction_blocks"] += 1
                while len(cpu) > cpu_capacity_blocks:
                    evicted, _ = cpu.popitem(last=False)
                    ghosts.add(evicted)
                    request_cpu_evictions += 1
                    stats["cpu_eviction_blocks"] += 1
        stats["request_count"] += 1
        if request_cpu_evictions:
            stats["cpu_eviction_requests"] += 1
        if request_ghost_recalls:
            stats["ghost_recall_requests"] += 1

    phases = list(phase_stats)
    shared_working_set_by_phase = {
        phase: sum(count > 1 for count in frequency.values())
        for phase, frequency in phase_frequency.items()
    }
    pre_recall_phases = [phase for phase in phases if phase != "recall"]
    pre_recall_evictions = sum(
        phase_stats[phase]["cpu_eviction_blocks"]
        for phase in pre_recall_phases
    )
    pre_recall_ghost_recalls = sum(
        phase_stats[phase]["ghost_recall_blocks"]
        for phase in pre_recall_phases
    )
    pre_recall_feedback_ratio = (
        pre_recall_ghost_recalls / pre_recall_evictions
        if pre_recall_evictions
        else 0.0
    )
    max_shared_working_set = max(shared_working_set_by_phase.values())
    combined_capacity = gpu_capacity_blocks + cpu_capacity_blocks
    gates = {
        "single_request_fits_gpu": max_request_blocks <= gpu_capacity_blocks,
        "shared_working_set_exceeds_gpu": (
            max_shared_working_set > gpu_capacity_blocks
        ),
        "shared_working_set_exceeds_combined_tiers": (
            max_shared_working_set > combined_capacity
        ),
        "pre_recall_evictions_cover_candidate_window": (
            pre_recall_evictions >= CHAIN_SURVIVAL_CANDIDATE_WINDOW
        ),
        "pre_recall_ghost_feedback_present": pre_recall_ghost_recalls > 0,
        "pre_recall_feedback_meets_takeover_threshold": (
            pre_recall_feedback_ratio >= CHAIN_SURVIVAL_TAKEOVER_THRESHOLD
        ),
    }
    return {
        "schema_version": "saver.two-tier-pressure-audit.v1",
        "claim_boundary": {
            "analysis_only": True,
            "native_physical_measurement": False,
            "output_kv_blocks_included": False,
            "cache_model": "inclusive_gpu_lru_then_cpu_lru",
        },
        "input": {
            "request_count": len(rows),
            "gpu_capacity_blocks": gpu_capacity_blocks,
            "cpu_capacity_blocks": cpu_capacity_blocks,
            "combined_capacity_blocks": combined_capacity,
            "max_request_blocks": max_request_blocks,
        },
        "shared_working_set_blocks_by_phase": shared_working_set_by_phase,
        "phase": {
            phase: dict(sorted(stats.items()))
            for phase, stats in phase_stats.items()
        },
        "pre_recall": {
            "cpu_eviction_blocks": pre_recall_evictions,
            "ghost_recall_blocks": pre_recall_ghost_recalls,
            "ghost_recall_per_cpu_eviction": pre_recall_feedback_ratio,
            "first_ghost_recall_request_index": first_ghost_recall_request,
        },
        "request_mix": {
            "gpu_local_prefix_requests": gpu_local_prefix_requests,
            "non_gpu_local_prefix_requests": non_gpu_local_prefix_requests,
            "non_gpu_local_fraction": (
                non_gpu_local_prefix_requests / len(rows)
            ),
        },
        "gates": {**gates, "go": all(gates.values())},
    }


def estimate_two_class_service_demand(
    audit: Mapping[str, Any],
    *,
    gpu_local_seconds: float,
    non_gpu_local_seconds: float,
    offered_rps: float,
    capacity_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Screen a request mix using observed native per-class service proxies.

    This is deliberately not a queue or throughput claim.  It only rejects
    obviously over-heavy sequences before paying for a native fixed point.
    """

    if min(gpu_local_seconds, non_gpu_local_seconds, offered_rps) <= 0:
        raise ValueError("service-demand inputs must be positive")
    if capacity_multiplier < 1.0:
        raise ValueError("capacity_multiplier must be at least one")
    heavy_fraction = float(audit["request_mix"]["non_gpu_local_fraction"])
    mean_seconds = (
        (1.0 - heavy_fraction) * gpu_local_seconds
        + heavy_fraction * non_gpu_local_seconds
    )
    projected_capacity_rps = 1.0 / mean_seconds
    required_capacity_rps = offered_rps * capacity_multiplier
    return {
        "schema_version": "saver.two-class-service-demand-proxy.v1",
        "claim_boundary": {
            "analysis_only": True,
            "native_throughput_measurement": False,
            "queue_model_included": False,
        },
        "input": {
            "gpu_local_seconds": gpu_local_seconds,
            "non_gpu_local_seconds": non_gpu_local_seconds,
            "offered_rps": offered_rps,
            "capacity_multiplier": capacity_multiplier,
            "non_gpu_local_fraction": heavy_fraction,
        },
        "weighted_service_seconds": mean_seconds,
        "projected_capacity_rps": projected_capacity_rps,
        "required_capacity_rps": required_capacity_rps,
        "screen_passed": projected_capacity_rps >= required_capacity_rps,
    }


__all__ = [
    "audit_two_tier_lru_pressure",
    "estimate_two_class_service_demand",
]
