"""Single-run Ghost-PACE v9 source hot-path rejection screen.

This is not a cache-quality, throughput, or native-performance benchmark.  It
measures only current-policy Python paths, does not rerun LRU, and first proves
that utility survives a large scheduler/event gap while fewer than 64 request
chain generations have finished.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import time

from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from experiments.policy_replay.policies import GhostPACEPolicy
from experiments.policy_replay.replay import (
    EvictionContext,
    PressureSnapshot,
    ResidentCandidate,
)
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.scoring.pace_learner import (
    PACE_ACCESS_PREFIX_HIT,
    PACE_ACCESS_SCATTER_HIT,
    PACE_POLICY_ID,
)


CANDIDATE_COUNT = 64
CORE_SAMPLES = int(os.environ.get("PACE_ROUGH_CORE_SAMPLES", "20000"))
ADAPTER_SAMPLES = int(
    os.environ.get("PACE_ROUGH_ADAPTER_SAMPLES", "10000")
)
WARMUP = int(os.environ.get("PACE_ROUGH_WARMUP", "2000"))
TRAIN_STEP = 1
QUERY_STEP = 4096
TRAIN_GENERATION = 1
PRESSURE = 1.0


def summarize(values: list[int]) -> dict[str, float | int]:
    ordered = sorted(values)
    count = len(ordered)
    return {
        "samples": count,
        "mean_us": statistics.fmean(ordered) / 1000.0,
        "p50_us": ordered[(count - 1) // 2] / 1000.0,
        "p95_us": ordered[max(0, (95 * count + 99) // 100 - 1)] / 1000.0,
        "max_us": ordered[-1] / 1000.0,
    }


def measure(fn, samples: int) -> dict[str, float | int]:
    for _ in range(WARMUP):
        fn()
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    values: list[int] = []
    try:
        for _ in range(samples):
            started = time.perf_counter_ns()
            fn()
            values.append(time.perf_counter_ns() - started)
    finally:
        if was_enabled:
            gc.enable()
    return summarize(values)


def train_engine_utility(
    engine: PACEEvictionEngine,
    prefix_key,
    scatter_key,
) -> None:
    for key, role in (
        (prefix_key, PACE_ACCESS_PREFIX_HIT),
        (scatter_key, PACE_ACCESS_SCATTER_HIT),
    ):
        engine.stage_access_role(
            key,
            access_role=role,
            observation_step=TRAIN_STEP,
            chain_generation=TRAIN_GENERATION,
        )
    engine.finish_feedback_chain(
        TRAIN_GENERATION,
        commit_allowed=True,
        current_pressure=PRESSURE,
    )


if GhostPACEPolicy.policy_id != PACE_POLICY_ID or PACE_POLICY_ID != "ghost-pace.v9":
    raise RuntimeError("source rough screen requires the current Ghost-PACE v9")

core_ids = [f"core-{index}" for index in range(CANDIDATE_COUNT)]
core_candidates = [(content_id, content_id) for content_id in core_ids]
engine = PACEEvictionEngine()
train_engine_utility(engine, core_ids[0], core_ids[1])


def core_pace():
    return engine.select_trusted_single_group_victim(
        core_candidates,
        candidate_count=CANDIDATE_COUNT,
        current_step=QUERY_STEP,
        pressure=PRESSURE,
    )[0]


keys = [
    bytes([index]) * 32 + (0).to_bytes(4, "big")
    for index in range(CANDIDATE_COUNT)
]
pace_coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="pace")
pace_coordinator.observe_request(keys, "source-rough", 16)
pace_coordinator.update_cpu_pressure(PRESSURE)
pace_coordinator._pace_recent_miss_pressure = PRESSURE
for index, key in enumerate(keys[:2]):
    pace_coordinator.eviction_engine.stage_access_role(
        pace_coordinator.content_id(key),
        access_role=(
            PACE_ACCESS_PREFIX_HIT if index == 0 else PACE_ACCESS_SCATTER_HIT
        ),
        observation_step=TRAIN_STEP,
        chain_generation=TRAIN_GENERATION,
    )
pace_coordinator.eviction_engine.finish_feedback_chain(
    TRAIN_GENERATION,
    commit_allowed=True,
    current_pressure=PRESSURE,
)
pace_coordinator._step = QUERY_STEP
pace_blocks = [(key, BlockStatus(index)) for index, key in enumerate(keys)]


def coordinator_pace():
    return pace_coordinator.rank_eviction_candidates(pace_blocks, 1)[0]


resident = tuple(
    ResidentCandidate(
        logical_content_id=f"replay-{index}",
        logical_bytes=64,
        token_count=16,
        expected_group_indices=(0,),
        last_access_event_seq=index,
        access_count=1,
    )
    for index in range(CANDIDATE_COUNT)
)
replay_policy = GhostPACEPolicy()
for index in range(2):
    replay_policy._prefix_utility.stage(
        TRAIN_GENERATION,
        f"replay-{index}",
        access_role=(
            PACE_ACCESS_PREFIX_HIT if index == 0 else PACE_ACCESS_SCATTER_HIT
        ),
    )
replay_policy._prefix_utility.finish(
    TRAIN_GENERATION,
    commit_allowed=True,
    step=TRAIN_STEP,
)
replay_context = EvictionContext(
    decision_seq=0,
    event_seq=QUERY_STEP,
    required_free_bytes=64,
    capacity_bytes=CANDIDATE_COUNT * 64,
    replay_mode="logical_production_bounded",
    resident_set_hash="pace-v9-source-rough",
    candidates=resident,
    candidate_window_truncated=False,
    pressure_snapshot=PressureSnapshot(
        cpu_pressure=PRESSURE,
        ssd_pressure=None,
        pending_ssd_jobs=None,
        pending_ssd_read_jobs=None,
        pending_ssd_write_jobs=None,
        pending_ssd_write_bytes=None,
        max_pending_ssd_write_jobs=None,
        max_pending_ssd_write_bytes=None,
        resident_bytes=CANDIDATE_COUNT * 64,
        capacity_bytes=CANDIDATE_COUNT * 64,
        source="source_rough_fixed_pressure",
        scope="decision_pre_insert_logical_resident",
    ),
)


def replay_pace():
    return replay_policy.select_victims(replay_context).logical_content_ids[0]


semantic_precheck = {
    "core": [core_pace(), core_pace()],
    "production_coordinator": [
        coordinator_pace().hex(),
        coordinator_pace().hex(),
    ],
    "logical_replay": [replay_pace(), replay_pace()],
}
expected_precheck = {
    "core": [core_ids[1], core_ids[0]],
    "production_coordinator": [keys[1].hex(), keys[0].hex()],
    "logical_replay": ["replay-1", "replay-0"],
}
clock_precheck = {
    "train_step": TRAIN_STEP,
    "query_step": QUERY_STEP,
    "event_step_gap": QUERY_STEP - TRAIN_STEP,
    "finished_generation": TRAIN_GENERATION,
    "core_generation_clock": engine.prefix_utility.snapshot()[
        "generation_clock"
    ],
    "production_generation_clock": (
        pace_coordinator.eviction_engine.prefix_utility.snapshot()[
            "generation_clock"
        ]
    ),
    "replay_generation_clock": replay_policy._prefix_utility.snapshot()[
        "generation_clock"
    ],
}
if semantic_precheck != expected_precheck:
    raise RuntimeError("Ghost-PACE v9 source semantic precheck failed")
if clock_precheck["event_step_gap"] < 4095:
    raise RuntimeError("Ghost-PACE v9 source event gap is too small")
if any(
    clock_precheck[name] != TRAIN_GENERATION
    for name in (
        "core_generation_clock",
        "production_generation_clock",
        "replay_generation_clock",
    )
):
    raise RuntimeError("Ghost-PACE v9 request-chain clock precheck failed")

result = {
    "contract": "ddl-saver.pace-v9-source-rough.v1",
    "policy_id": PACE_POLICY_ID,
    "candidate_count": CANDIDATE_COUNT,
    "required_victims": 1,
    "pressure": PRESSURE,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "gc_disabled_during_measurement": True,
    "lru_rerun": False,
    "semantic_precheck": semantic_precheck,
    "expected_semantic_precheck": expected_precheck,
    "clock_precheck": clock_precheck,
    "metrics": {
        "core_select": measure(core_pace, CORE_SAMPLES),
        "production_coordinator": measure(
            coordinator_pace, ADAPTER_SAMPLES
        ),
        "logical_replay": measure(replay_pace, ADAPTER_SAMPLES),
    },
    "fallback_counts": {
        "core": engine.snapshot(PRESSURE)["fallback_count"],
        "production_coordinator": pace_coordinator.eviction_engine.snapshot(
            PRESSURE
        )["fallback_count"],
    },
}
print(json.dumps(result, sort_keys=True, separators=(",", ":")))
