import gc
import json
import os
import subprocess
import time

from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from experiments.policy_replay.policies import GhostPACEPolicy
from experiments.policy_replay.replay import (
    EvictionContext,
    LRUPolicy,
    PressureSnapshot,
    ResidentCandidate,
)
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.storage.base import Tier


CANDIDATE_COUNT = 64
CORE_SAMPLES = 30_000
ADAPTER_SAMPLES = 10_000
WARMUP = 2_000
STEP = 128
PRESSURE = 1.0

if GhostPACEPolicy.policy_id not in {"ghost-pace.v1", "ghost-pace.v2"}:
    raise RuntimeError(
        "pace_source_pair_20260804.py is historical v1/v2 evidence and "
        "cannot benchmark the current policy identity"
    )


def summarize(values):
    ordered = sorted(values)
    count = len(ordered)
    return {
        "samples": count,
        "mean_us": sum(ordered) / count / 1000.0,
        "p50_us": ordered[(count - 1) // 2] / 1000.0,
        "p95_us": ordered[max(0, (95 * count + 99) // 100 - 1)] / 1000.0,
        "max_us": ordered[-1] / 1000.0,
    }


def measure(fn, samples):
    for _ in range(WARMUP):
        fn()
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    values = []
    try:
        for _ in range(samples):
            started = time.perf_counter_ns()
            fn()
            values.append(time.perf_counter_ns() - started)
    finally:
        if was_enabled:
            gc.enable()
    return summarize(values)


engine = PACEEvictionEngine()
core_candidates = []
compile_state = getattr(engine, "compile_candidate_state", None)
for index in range(CANDIDATE_COUNT):
    physical_key = f"core-{index}"
    raw = {
        "access_count": 1 + index % 4,
        "reuse_count": index % 4,
        "token_start": index * 16,
        "token_count": 16,
        "shared_prefix_degree": index % 3,
        "dependent_count": CANDIDATE_COUNT - index - 1,
        "is_complete": index % 5 == 0,
    }
    metadata = {
        "last_access_step": index,
        "logical_content_id": physical_key,
        "group_index": 0,
        "expected_kv_groups": 1,
    }
    if callable(compile_state):
        metadata.update(compile_state(raw))
    else:
        metadata.update(raw)
    core_candidates.append((physical_key, metadata))


def core_lru():
    return core_candidates[0][0]


def core_pace():
    return engine.select_victims(
        core_candidates,
        1,
        Tier.CPU,
        current_step=STEP,
        pressure=PRESSURE,
    )[0]


keys = [
    bytes([index]) * 32 + (0).to_bytes(4, "big")
    for index in range(CANDIDATE_COUNT)
]
pace_coordinator = SAVERPolicyCoordinator(
    block_tokens=16,
    policy_mode="pace",
)
pace_coordinator.observe_request(keys, "source-pair", 16)
pace_coordinator.update_cpu_pressure(PRESSURE)
pace_coordinator._pace_recent_miss_pressure = PRESSURE
pace_blocks = [
    (key, BlockStatus(index)) for index, key in enumerate(keys)
]

lru_coordinator = SAVERPolicyCoordinator(
    block_tokens=16,
    policy_mode="lru",
)
lru_blocks = [
    (key, BlockStatus(index)) for index, key in enumerate(keys)
]


def coordinator_lru():
    return lru_coordinator.rank_eviction_candidates(lru_blocks, 1)[0]


def coordinator_pace():
    return pace_coordinator.rank_eviction_candidates(pace_blocks, 1)[0]


resident = tuple(
    ResidentCandidate(
        logical_content_id=f"replay-{index}",
        logical_bytes=64,
        token_count=16,
        expected_group_indices=(0,),
        last_access_event_seq=index,
        access_count=1 + index % 4,
    )
    for index in range(CANDIDATE_COUNT)
)
pressure_snapshot = PressureSnapshot(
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
    source="paired_source_microbenchmark",
    scope="logical_replay",
)
context = EvictionContext(
    decision_seq=0,
    event_seq=STEP,
    required_free_bytes=64,
    capacity_bytes=CANDIDATE_COUNT * 64,
    replay_mode="logical_production_bounded",
    resident_set_hash="paired-source-resident",
    candidates=resident,
    candidate_window_truncated=False,
    pressure_snapshot=pressure_snapshot,
)
lru_policy = LRUPolicy()
pace_policy = GhostPACEPolicy()


def replay_lru():
    return lru_policy.select_victims(context).logical_content_ids[0]


def replay_pace():
    return pace_policy.select_victims(context).logical_content_ids[0]


cases = (
    ("core_lru", core_lru, CORE_SAMPLES),
    ("core_pace", core_pace, CORE_SAMPLES),
    ("coordinator_lru", coordinator_lru, ADAPTER_SAMPLES),
    ("coordinator_pace", coordinator_pace, ADAPTER_SAMPLES),
    ("replay_lru", replay_lru, ADAPTER_SAMPLES),
    ("replay_pace", replay_pace, ADAPTER_SAMPLES),
)
results = {
    name: measure(fn, samples)
    for name, fn, samples in cases
}
results["identity"] = {
    "benchmark_contract": "pace-source-64-v1v2-paired-2026-08-04",
    "commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "policy_id": GhostPACEPolicy.policy_id,
    "selection_contract": PACEEvictionEngine.selection_contract,
    "candidate_count": CANDIDATE_COUNT,
    "requested_victims": 1,
    "kv_groups": 1,
    "pressure": PRESSURE,
    "core_samples": CORE_SAMPLES,
    "adapter_and_replay_samples": ADAPTER_SAMPLES,
    "warmup": WARMUP,
    "gc_disabled_during_samples": True,
    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    "affinity": sorted(os.sched_getaffinity(0)),
}
print(json.dumps(results, sort_keys=True, separators=(",", ":")))
